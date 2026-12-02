"""Label-free MLP neuron rankings derived from the OFP least-squares objective.

OFP removes hidden neurons R of an MLP, keeps J, and refits fc2 so that

    H_J B^T  ~  Y = H W2^T          (H: post-GELU calibration rows, W2: fc2 weight)

All scores below are computed from the same calibration rows that the real
least-squares uses (the stored post-GELU features), need no labels and no
backward pass, and follow the convention of ``prune_mlps``: the *lowest* score
is removed first.

kind                  meaning
--------------------  ---------------------------------------------------------
crop_abs_mean         E_i |mean_t h_ij|      NuWa's rule restricted to calibration crops
abs_mean / mean       |mu_j| / mu_j          token-level mean over all rows
mean_abs              E|h_j|
var_total             Var(h_j) over all rows
var_crop              Var_i(mean_t h_ij)     variance of the per-crop token mean
second_moment  (A1)   E[h_j^2] = mu^2 + var  squared 2-norm of the neuron column
fc2_energy     (A2)   E[h_j^2] * ||W2[:, j]||^2   error of dropping j with no refit
obs            (A3)   ||W2[:, j]||^2 / [S^-1]_jj  error of dropping j *with* optimal
                      refit (Optimal-Brain-Surgeon form; S = H^T H), one shot
obs_iter       (A4)   greedy elimination with the OBS update; exact greedy solution
                      of the refit objective, removal order encoded as the score
unique                1 - R_j^2 = 1 / ([S^-1]_jj S_jj)   share of h_j that the other neurons
                      cannot reproduce linearly (0 = exact duplicate, 1 = orthogonal)
incoming_x_unique     incoming score (e.g. Taylor) * (1 - R_j^2): task importance discounted
                      by what the FC2 refit can recover. Needs the incoming scores, so it is
                      available through ``score_blocks`` only.

Identity used throughout: A3 = A2 * (1 - R_j^2), i.e. obs = fc2_energy * unique.

``damp`` regularises S before inversion. The default mimics the spectral cut of
the real ``pinv`` (singular values below rcond*sigma_max are dropped, i.e.
eigenvalues of S below rcond^2 * lambda_max), because NuWa's pinv is a
truncation, not an exact least-squares solve.
"""

import numpy as np

KINDS = ("crop_abs_mean", "abs_mean", "mean", "mean_abs", "var_total", "var_crop",
         "second_moment", "fc2_energy", "obs", "obs_iter", "unique", "incoming_x_unique")
NEEDS_INCOMING = ("incoming_x_unique",)
NEEDS_N_REMOVE = ("obs_iter",)


def feature_stats(features, chunk_crops=8):
    """Sufficient statistics of calibration features of shape [crops, tokens, width]."""
    crops, tokens, width = features.shape
    gram = np.zeros((width, width), dtype=np.float64)
    s1 = np.zeros(width)
    s1abs = np.zeros(width)
    crop_mean = np.zeros((crops, width))
    for start in range(0, crops, chunk_crops):
        block = np.asarray(features[start:start + chunk_crops], dtype=np.float64)
        crop_mean[start:start + len(block)] = block.mean(axis=1)
        flat = block.reshape(-1, width)
        gram += flat.T @ flat
        s1 += flat.sum(axis=0)
        s1abs += np.abs(flat).sum(axis=0)
    return {"rows": crops * tokens, "crops": crops, "tokens": tokens, "width": width,
            "gram": gram, "s1": s1, "s1abs": s1abs, "crop_mean": crop_mean}


def default_damp(rows, width):
    """Relative eigenvalue floor matching np.linalg.pinv(rcond=max(shape)*eps32)."""
    rcond = max(rows, width) * np.finfo(np.float32).eps
    return float(rcond ** 2)


def spectrum_report(stats, damp=None):
    """Eigen-spectrum diagnostics of the calibration Gram matrix (also caches lambda_max)."""
    gram = stats["gram"]
    eig = np.linalg.eigvalsh(gram)
    stats["lambda_max"] = float(eig[-1])
    damp = default_damp(stats["rows"], stats["width"]) if damp is None else damp
    floor = damp * eig[-1]
    diag = np.diag(gram)
    with np.errstate(over="ignore", divide="ignore"):
        condition = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    return {"lambda_max": float(eig[-1]), "lambda_min": float(eig[0]),
            "relative_floor": float(damp), "below_floor": int((eig < floor).sum()),
            "condition_number": condition,
            "near_dead_neurons": int((diag <= 1e-12 * diag.max()).sum())}


def lambda_max(stats):
    if "lambda_max" not in stats:
        stats["lambda_max"] = float(np.linalg.eigvalsh(stats["gram"])[-1])
    return stats["lambda_max"]


def _damped_inverse(gram, damp, lam_max=None):
    width = gram.shape[0]
    lam_max = float(np.linalg.eigvalsh(gram)[-1]) if lam_max is None else lam_max
    floor = damp * lam_max
    inverse = np.linalg.inv(gram + floor * np.eye(width))
    return (inverse + inverse.T) / 2, floor


def obs_elimination(gram, w2, n_remove, damp, lam_max=None):
    """Greedy OBS elimination. Returns (order, cumulative_sse).

    At every step remove the neuron whose deletion raises the refit squared error
    least, then update the optimal weights B and S^-1 exactly (rank-one updates).
    """
    width = gram.shape[0]
    inverse, _ = _damped_inverse(gram, damp, lam_max)
    weights = np.array(w2, dtype=np.float64)                 # [out, width]; optimum for the full set
    alive = np.ones(width, dtype=bool)
    order, total = [], []
    running = 0.0
    for _ in range(n_remove):
        live = np.flatnonzero(alive)
        cost = (weights[:, live] ** 2).sum(axis=0) / np.diag(inverse)[live]
        pick = int(np.argmin(cost))
        j = int(live[pick])
        running += float(cost[pick])
        order.append(j)
        total.append(running)
        pivot = inverse[j, j]
        row = inverse[j, :].copy()
        weights -= np.outer(weights[:, j] / pivot, row)
        inverse -= np.outer(inverse[:, j], row) / pivot
        alive[j] = False
    return np.array(order, dtype=np.int64), np.array(total)


def ls_sse(gram, w2, kept, damp, lam_max=None):
    """Squared error of the optimal refit on the calibration rows for a kept set.

    SSE = tr(W_R G_RR W_R^T) - tr(M^T G_JJ^-1 M),  M = G_JR W_R^T (exact LS, damped).
    """
    width = gram.shape[0]
    kept = np.asarray(kept, dtype=np.int64)
    removed = np.setdiff1d(np.arange(width), kept)
    if removed.size == 0:
        return 0.0
    w = np.asarray(w2, dtype=np.float64)
    wr = w[:, removed]
    g_jj = gram[np.ix_(kept, kept)]
    lam_max = float(np.linalg.eigvalsh(gram)[-1]) if lam_max is None else lam_max
    floor = damp * lam_max
    m = gram[np.ix_(kept, removed)] @ wr.T
    z = np.linalg.solve(g_jj + floor * np.eye(len(kept)), m)
    return float(np.einsum("oj,jk,ok->", wr, gram[np.ix_(removed, removed)], wr) - np.einsum("jo,jo->", m, z))


def rank_scores(stats, w2, kind, n_remove=None, damp=None):
    """Return (score vector [width], info dict). Higher score = keep."""
    if kind not in KINDS:
        raise ValueError("Unknown ranking {!r}; choose from {}".format(kind, KINDS))
    if kind in NEEDS_INCOMING:
        raise ValueError("{} combines the incoming scores; use score_blocks".format(kind))
    rows, width = stats["rows"], stats["width"]
    w = np.asarray(w2, dtype=np.float64)
    if w.shape[1] != width:
        raise ValueError("fc2 weight width {} does not match features {}".format(w.shape[1], width))
    damp = default_damp(rows, width) if damp is None else float(damp)
    diag = np.diag(stats["gram"])
    column_energy = (w ** 2).sum(axis=0)
    info = {"ranking": kind, "damp": damp}
    mean = stats["s1"] / rows
    if kind == "crop_abs_mean":
        score = np.abs(stats["crop_mean"]).mean(axis=0)
    elif kind == "abs_mean":
        score = np.abs(mean)
    elif kind == "mean":
        score = mean
    elif kind == "mean_abs":
        score = stats["s1abs"] / rows
    elif kind == "var_total":
        score = diag / rows - mean ** 2
    elif kind == "var_crop":
        score = stats["crop_mean"].var(axis=0)
    elif kind == "second_moment":
        score = diag / rows
    elif kind == "fc2_energy":
        score = diag * column_energy
    elif kind == "obs":
        inverse, _ = _damped_inverse(stats["gram"], damp, lambda_max(stats))
        score = column_energy / np.diag(inverse)
    elif kind == "unique":
        inverse, floor = _damped_inverse(stats["gram"], damp, lambda_max(stats))
        # Schur complement of the damped Gram over its diagonal: lies in (0, 1]
        score = np.clip(1.0 / (np.diag(inverse) * (diag + floor)), 0.0, 1.0)
    else:  # obs_iter
        if n_remove is None:
            raise ValueError("obs_iter needs the number of neurons to remove")
        order, sse = obs_elimination(stats["gram"], w, int(n_remove), damp, lambda_max(stats))
        score = np.full(width, float(n_remove))
        score[order] = np.arange(len(order), dtype=np.float64)
        info["greedy_predicted_sse"] = float(sse[-1]) if len(sse) else 0.0
    return score, info


def blend(first, second, lam):
    """(1-lam)*rank(first) + lam*rank(second), ranks normalised to [0, 1] within the layer."""
    def rank01(x):
        order = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
        return order / max(len(x) - 1, 1)
    return (1.0 - lam) * rank01(first) + lam * rank01(second)


def kept_set(score, n_remove):
    """Indices kept when the n_remove lowest scores are dropped (as prune_mlps does)."""
    removed = np.argsort(score, kind="stable")[:n_remove]
    mask = np.ones(len(score), dtype=bool)
    mask[removed] = False
    return np.flatnonzero(mask)


def score_blocks(fc2_weights, feature_paths, targets, nuwa_scores, kind,
                 blend_with=None, blend_lambda=0.5, damp=None):
    """Scores for every MLP block from the stored calibration features.

    fc2_weights   list of [out, width] arrays (the weights the real OFP will refit)
    feature_paths list of .npy paths holding post-GELU features [crops, tokens, width]
    targets       retained width per block;  nuwa_scores: the original hook scores
    kind          'nuwa' (keep the original scores) or one of KINDS
    blend_with    optional second kind: score = (1-blend_lambda)*rank(kind) + blend_lambda*rank(blend_with)

    Returns (scores, report). The report records, per block, the LS squared error that the
    chosen selection leaves on the calibration rows (``sse_selected``) next to that of NuWa's
    own selection (``sse_nuwa``): lower means a better fit of the objective OFP optimises.
    """
    scores, report = [], []
    for index, (w2, path, target, original) in enumerate(zip(fc2_weights, feature_paths, targets, nuwa_scores)):
        width = int(np.asarray(w2).shape[1])
        n_remove = width - int(target)
        entry = {"block": index, "width": width, "target": int(target), "ranking": kind}
        if n_remove <= 0 or path is None:
            scores.append(np.asarray(original))
            entry["note"] = "nothing to rank"
            report.append(entry)
            continue
        features = np.load(path, mmap_mode="r")
        try:
            stats = feature_stats(features)
        finally:
            features._mmap.close()
        w2 = np.asarray(w2, dtype=np.float64)
        used_damp = default_damp(stats["rows"], width) if damp is None else float(damp)
        entry.update(spectrum_report(stats, used_damp))
        lam = lambda_max(stats)

        def one(name):
            if name == "nuwa":
                return np.asarray(original, dtype=np.float64), {}
            if name == "incoming_x_unique":
                incoming = np.asarray(original, dtype=np.float64)
                if (incoming < 0).any():
                    raise ValueError("incoming_x_unique needs nonnegative incoming scores")
                unique, info = rank_scores(stats, w2, "unique", damp=used_damp)
                return incoming * unique, dict(info, ranking=name,
                                               unique_mean=float(unique.mean()), unique_min=float(unique.min()))
            return rank_scores(stats, w2, name, n_remove=n_remove, damp=used_damp)

        first, info = one(kind)
        entry.update({k: v for k, v in info.items() if k != "ranking"})
        if blend_with:
            second, _ = one(blend_with)
            first = blend(first, second, blend_lambda)
            entry.update({"blend_with": blend_with, "blend_lambda": float(blend_lambda)})
        scores.append(first)
        entry["n_remove"] = n_remove
        entry["calibration_rows"] = stats["rows"]
        entry["sse_selected"] = ls_sse(stats["gram"], w2, kept_set(first, n_remove), used_damp, lam)
        entry["sse_nuwa"] = ls_sse(stats["gram"], w2, kept_set(np.asarray(original, dtype=np.float64), n_remove),
                                   used_damp, lam)
        report.append(entry)
    return scores, report
