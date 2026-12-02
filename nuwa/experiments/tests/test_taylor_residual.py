"""Residual Taylor: closed-form identities (NumPy) and the loss derivative (PyTorch, skipped without it)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .. import taylor_residual as tr
from ...method import ranking


def write_features(directory, name, rows, crops=40, tokens=6):
    path = Path(directory) / name
    array = np.lib.format.open_memmap(str(path), mode="w+", dtype=np.float32,
                                      shape=(crops, tokens, rows.shape[1]))
    array[:] = rows[:crops * tokens].reshape(crops, tokens, -1)
    array.flush()
    del array
    return path


def correlated(rows, width, seed):
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(width, width)) * 0.4 + np.eye(width)
    return (rng.normal(size=(rows, width)) @ mixing + rng.normal(size=width)).astype(np.float32)


class ResidualIdentityChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nuwa_resid_")
        self.addCleanup(self.tmp.cleanup)
        self.width = 10
        self.calibration = correlated(240, self.width, seed=1)
        self.path = write_features(self.tmp.name, "block_00.npy", self.calibration)
        (self.q,), (self.info,) = tr.residual_projectors([self.path], damp=1e-13)
        self.h = self.calibration.astype(np.float64)

    def test_residual_rows_are_regression_residuals_on_calibration_rows(self):
        residuals = tr.residual_rows(self.h, self.q)
        for j in range(self.width):
            others = np.delete(self.h, j, axis=1)
            beta, *_ = np.linalg.lstsq(others, self.h[:, j], rcond=None)
            np.testing.assert_allclose(residuals[:, j], self.h[:, j] - others @ beta, atol=1e-6)

    def test_residual_energy_matches_a3(self):
        residuals = tr.residual_rows(self.h, self.q)
        w = np.random.default_rng(3).normal(size=(4, self.width))
        stats = ranking.feature_stats(np.load(self.path, mmap_mode="r"))
        a3, _ = ranking.rank_scores(stats, w, "obs", damp=1e-13)
        np.testing.assert_allclose(a3, (w ** 2).sum(0) * (residuals ** 2).sum(0), rtol=1e-6)

    def test_refit_changes_any_input_by_minus_residual_times_column(self):
        """Removing j and refitting FC2 on calibration rows changes the output of NEW rows by -r_j w_j^T."""
        rng = np.random.default_rng(4)
        w = rng.normal(size=(5, self.width))
        new_rows = correlated(30, self.width, seed=9).astype(np.float64)
        residual_new = tr.residual_rows(new_rows, self.q)
        for j in range(self.width):
            kept = [k for k in range(self.width) if k != j]
            refit, *_ = np.linalg.lstsq(self.h[:, kept], self.h @ w.T, rcond=None)
            change = new_rows[:, kept] @ refit - new_rows @ w.T
            np.testing.assert_allclose(change, -np.outer(residual_new[:, j], w[:, j]), atol=1e-6)

    def test_duplicate_neuron_has_zero_residual(self):
        h = np.concatenate([self.calibration, 3.0 * self.calibration[:, :1]], axis=1)
        path = write_features(self.tmp.name, "block_dup.npy", h)
        (q,), _ = tr.residual_projectors([path])
        residual = tr.residual_rows(h.astype(np.float64), q)
        self.assertLess(np.abs(residual[:, 0]).max(), 1e-3 * np.abs(residual[:, 1:-1]).max())
        self.assertLess(np.abs(residual[:, -1]).max(), 1e-3 * np.abs(residual[:, 1:-1]).max())


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed here")
class ResidualTaylorTorchChecks(unittest.TestCase):
    """Tiny pre-norm-free ViT stand-in, float64: scores against finite differences."""

    def build(self):
        import torch
        from torch import nn

        torch.manual_seed(0)
        tokens, channels, hidden, joints = 7, 5, 9, 3

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1, self.act, self.fc2 = nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels)

            def forward(self, x):
                return self.fc2(self.act(self.fc1(x)))

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = MLP()

            def forward(self, x):
                return x + self.mlp(x)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.blocks = nn.ModuleList([Block(), Block()])
                self.head = nn.Linear(channels, joints)

        model = Model().double()

        def forward(m, img):
            x = img
            for block in m.backbone.blocks:
                x = block(x)
            return m.head(x).permute(0, 2, 1).unsqueeze(-1)            # [1, joints, tokens, 1]

        def loss_fn(m, heatmaps, target, weight):
            return (((heatmaps - target) ** 2) * weight).mean()

        def batch(seed):
            g = torch.Generator().manual_seed(seed)
            return {"img": torch.randn(1, tokens, channels, generator=g, dtype=torch.float64),
                    "target": torch.randn(1, joints, tokens, 1, generator=g, dtype=torch.float64),
                    "target_weight": torch.rand(1, joints, 1, 1, generator=g, dtype=torch.float64)}

        return model, forward, loss_fn, batch, tokens

    def calibration_projectors(self, model, forward, batch, directory):
        import torch
        captured = {i: [] for i in range(len(model.backbone.blocks))}
        handles = [block.mlp.act.register_forward_hook(
            lambda module, inputs, output, i=i: captured[i].append(output.detach()[0].numpy()))
            for i, block in enumerate(model.backbone.blocks)]
        with torch.no_grad():
            for seed in range(100, 140):
                forward(model, batch(seed)["img"])
        for handle in handles:
            handle.remove()
        paths = [write_features(directory, "b{}.npy".format(i), np.concatenate(rows), crops=40,
                                tokens=rows[0].shape[0]) for i, rows in captured.items()]
        return tr.residual_projectors(paths, damp=1e-14)[0]

    def test_plain_and_residual_scores_match_finite_differences(self):
        import torch
        model, forward, loss_fn, batch, tokens = self.build()
        with tempfile.TemporaryDirectory() as directory:
            projectors = self.calibration_projectors(model, forward, batch, directory)
        crop = batch(7)
        residual, plain, meta = tr.collect_residual_taylor_scores(model, [crop], projectors, expected_count=1,
                                                                  forward=forward, loss_fn=loss_fn)
        self.assertLess(meta["gate_gradient_max_relative_mismatch"], 1e-10)
        for index, block in enumerate(model.backbone.blocks):
            with torch.no_grad():
                captured = {}
                handle = block.mlp.act.register_forward_hook(
                    lambda module, inputs, output: captured.__setitem__("h", output.detach()[0]))
                forward(model, crop["img"])
                handle.remove()
            h = captured["h"].numpy()
            r = tr.residual_rows(h, projectors[index])
            w2 = block.mlp.fc2.weight.detach().numpy()
            for j in range(w2.shape[1]):
                for vector, expected in ((h[:, j], plain[index][j]), (r[:, j], residual[index][j])):
                    delta = torch.as_tensor(-np.outer(vector, w2[:, j]))[None]

                    def shifted(eps):
                        hook = block.mlp.register_forward_hook(lambda m, i, out: out + eps * delta)
                        with torch.no_grad():
                            value = float(loss_fn(model, forward(model, crop["img"]), crop["target"],
                                                  crop["target_weight"]))
                        hook.remove()
                        return value

                    eps = 1e-6
                    slope = (shifted(eps) - shifted(-eps)) / (2 * eps)
                    self.assertAlmostEqual(abs(slope), expected, delta=1e-6 * max(1.0, expected))

    def test_restores_model_state(self):
        model, forward, loss_fn, batch, _ = self.build()
        model.train()
        flags = [p.requires_grad for p in model.parameters()]
        with tempfile.TemporaryDirectory() as directory:
            projectors = self.calibration_projectors(model, forward, batch, directory)
        tr.collect_residual_taylor_scores(model, [batch(1), batch(2)], projectors, expected_count=2,
                                          forward=forward, loss_fn=loss_fn)
        self.assertTrue(model.training)
        self.assertEqual([p.requires_grad for p in model.parameters()], flags)
        self.assertFalse(any(block.mlp.act._forward_hooks for block in model.backbone.blocks))


if __name__ == "__main__":
    unittest.main()
