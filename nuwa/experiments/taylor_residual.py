"""Compensation-aware ("residual") Taylor score for MLP neurons.

OFP removes neuron j and refits FC2 by least squares on the calibration rows. With only
j removed, the optimal refit is B = W_{-j} + w_j beta_j^T, where beta_j regresses h_j on
the other neurons. The MLP output then changes by -r_j w_j^T on *any* input, with

    r_j = h_j - H_{-j} beta_j          (the part of h_j the other neurons cannot carry)

so the first-order pose-loss change of "remove j and refit" is -sum_t r_tj d_tj, where
d = dL/dh is the gradient at the GELU output. The score is

    score_j = mean_crop | sum_t r_tj d_tj |

compared with plain Taylor = mean_crop | sum_t h_tj d_tj |. All residuals come from one
matrix product: R = H Q with Q = S^-1 diag(1 / [S^-1]_jj) and S the calibration Gram
matrix, damped exactly as nuwa.method.ranking (eigenvalue floor rcond^2 * lambda_max).
"""
import numpy as np


def residual_projectors(feature_paths, damp=None):
    """Q = S^-1 diag(1/[S^-1]_jj) per block from stored calibration features [crops, tokens, width]."""
    from ..method import ranking

    projectors, info = [], []
    for path in feature_paths:
        features = np.load(path, mmap_mode="r")
        try:
            stats = ranking.feature_stats(features)
        finally:
            features._mmap.close()
        used = ranking.default_damp(stats["rows"], stats["width"]) if damp is None else float(damp)
        inverse, floor = ranking._damped_inverse(stats["gram"], used, ranking.lambda_max(stats))
        diagonal = np.diag(inverse)
        projectors.append(inverse / diagonal[None, :])
        info.append({"width": stats["width"], "calibration_rows": stats["rows"], "damp": used,
                     "unique_mean": float(np.mean(1.0 / (diagonal * (np.diag(stats["gram"]) + floor))))})
    return projectors, info


def residual_rows(activations, projector):
    """Residual activations R = H Q for rows of H (NumPy reference)."""
    return np.asarray(activations, dtype=np.float64) @ projector


def collect_residual_taylor_scores(model, batches, projectors, expected_count=None,
                                   forward=None, loss_fn=None, residual_device=None):
    """Plain and residual Taylor scores in one backward pass per crop.

    Mirrors nuwa.experiments.taylor: eval mode, frozen weights, a unit channel gate on every
    GELU output, batch size 1, abs per crop before averaging. The per-token gradient d is
    read from the gated activation; the gate gradient itself is used as a correctness check
    (it must equal sum_t h_tj d_tj).
    """
    import time
    import torch

    if forward is None or loss_fn is None:
        from nuwa.model.vit import forward_heatmaps, heatmap_task_loss
        forward = forward or forward_heatmaps
        loss_fn = loss_fn or heatmap_task_loss
    blocks = list(model.backbone.blocks)
    widths = [int(block.mlp.fc2.weight.shape[1]) for block in blocks]
    if len(projectors) != len(blocks) or any(q.shape != (w, w) for q, w in zip(projectors, widths)):
        raise ValueError("One square projector per MLP block, matching its width, is required.")
    parameters = list(model.parameters())
    device = parameters[0].device
    residual_device = torch.device(residual_device) if residual_device else device
    q_tensors = [torch.as_tensor(q, dtype=torch.float64, device=residual_device) for q in projectors]
    original_flags = [p.requires_grad for p in parameters]
    original_modes = [(module, module.training) for module in model.modules()]
    handles, gates = [], []
    stash = [dict() for _ in blocks]
    plain_sums = [np.zeros(w) for w in widths]
    residual_sums = [np.zeros(w) for w in widths]
    worst_gate_mismatch, count, loss_sum = 0.0, 0, 0.0
    started = time.perf_counter()
    try:
        model.eval()
        for parameter in parameters:
            parameter.requires_grad_(False)
        with torch.enable_grad():
            for index, block in enumerate(blocks):
                gate = torch.ones(widths[index], device=device, dtype=block.mlp.fc2.weight.dtype,
                                  requires_grad=True)
                gates.append(gate)

                def apply_gate(module, inputs, output, index=index):
                    if output.ndim != 3 or output.shape[0] != 1 or output.shape[-1] != widths[index]:
                        raise ValueError("GELU output must be [1, tokens, width].")
                    stash[index]["h"] = output.detach()
                    gated = output * gates[index].view(1, 1, -1)
                    gated.register_hook(lambda grad, index=index: stash[index].__setitem__("d", grad.detach()))
                    return gated

                handles.append(block.mlp.act.register_forward_hook(apply_gate))
            for batch in batches:
                data = {name: batch[name].to(device) for name in ("img", "target", "target_weight")}
                if data["img"].shape[0] != 1:
                    raise ValueError("Residual Taylor needs batch size 1.")
                for entry in stash:
                    entry.clear()
                heatmaps = forward(model, data["img"])
                loss = loss_fn(model, heatmaps, data["target"], data["target_weight"])
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite pose loss.")
                gate_gradients = torch.autograd.grad(loss, gates)
                for index, gate_gradient in enumerate(gate_gradients):
                    if "h" not in stash[index] or "d" not in stash[index]:
                        raise RuntimeError("Block {} did not record activations and gradients.".format(index))
                    h = stash[index]["h"][0].to(residual_device, torch.float64)
                    d = stash[index]["d"][0].to(residual_device, torch.float64)
                    plain = (h * d).sum(dim=0)
                    reference = gate_gradient.detach().to(residual_device, torch.float64)
                    scale = reference.abs().max().clamp_min(1e-30)
                    worst_gate_mismatch = max(worst_gate_mismatch, float((plain - reference).abs().max() / scale))
                    residual = ((h @ q_tensors[index]) * d).sum(dim=0)
                    plain_sums[index] += plain.abs().cpu().numpy()
                    residual_sums[index] += residual.abs().cpu().numpy()
                count += 1
                loss_sum += float(loss.detach())
                if count == 1 or count % 50 == 0 or count == expected_count:
                    print("Residual Taylor: {}/{}".format(count, expected_count or "?"), flush=True)
                del heatmaps, loss, gate_gradients
        if count == 0:
            raise ValueError("No crops to score.")
        if expected_count is not None and count != expected_count:
            raise ValueError("Expected {} crops, scored {}.".format(expected_count, count))
        if worst_gate_mismatch > 1e-3:
            raise RuntimeError("sum_t h*d disagrees with the gate gradient (relative {:.2e}).".format(
                worst_gate_mismatch))
        plain = [total / count for total in plain_sums]
        residual = [total / count for total in residual_sums]
        if any(not np.isfinite(s).all() for s in plain + residual):
            raise RuntimeError("Non-finite scores.")
        metadata = {"importance": "taylor_resid",
                    "ranking": "mean_crop(abs(sum_t residual_h * dL/dh))",
                    "ranking_crops": count, "batch_size": 1, "mean_pose_loss": loss_sum / count,
                    "gate_gradient_max_relative_mismatch": worst_gate_mismatch,
                    "elapsed_seconds": time.perf_counter() - started}
        return residual, plain, metadata
    finally:
        for handle in handles:
            handle.remove()
        for parameter, flag in zip(parameters, original_flags):
            parameter.requires_grad_(flag)
        for module, mode in original_modes:
            module.train(mode)
