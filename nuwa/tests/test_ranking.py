"""Rankings derived from the OFP least-squares objective, verified by explicit refits."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..method import ranking


def make_problem(rows=240, width=12, out=5, seed=0):
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(width, width)) * 0.4 + np.eye(width)
    h = rng.normal(size=(rows, width)) @ mixing + rng.normal(size=width)      # correlated, nonzero mean
    h = h.astype(np.float32)
    w = rng.normal(size=(out, width))
    return h, w


def stats_of(h, tokens=6):
    crops = h.shape[0] // tokens
    return ranking.feature_stats(h[:crops * tokens].reshape(crops, tokens, -1), chunk_crops=7)


def refit_sse(h, w, kept):
    """Explicit optimal refit: min_B ||H_J B^T - H W^T||_F^2, returned as the residual."""
    h64 = h.astype(np.float64)
    target = h64 @ w.T
    solution, *_ = np.linalg.lstsq(h64[:, kept], target, rcond=None)
    return float(((h64[:, kept] @ solution - target) ** 2).sum())


class RankingChecks(unittest.TestCase):
    def test_statistics_match_direct_computation(self):
        h, _ = make_problem(rows=246)
        s = stats_of(h)                                     # 41 crops, chunk 7 does not divide it
        flat = h.astype(np.float64)
        self.assertEqual(s["rows"], 246)
        np.testing.assert_allclose(s["gram"], flat.T @ flat, rtol=1e-12)
        np.testing.assert_allclose(s["s1"], flat.sum(0), rtol=1e-12)
        np.testing.assert_allclose(s["s1abs"], np.abs(flat).sum(0), rtol=1e-12)
        np.testing.assert_allclose(s["crop_mean"], flat.reshape(41, 6, -1).mean(1), rtol=1e-12)

    def test_simple_scores(self):
        h, w = make_problem()
        s = stats_of(h)
        flat = h.astype(np.float64)
        mean = flat.mean(0)
        for kind, expected in (("mean", mean), ("abs_mean", np.abs(mean)),
                               ("mean_abs", np.abs(flat).mean(0)),
                               ("var_total", flat.var(0)), ("second_moment", (flat ** 2).mean(0)),
                               ("var_crop", flat.reshape(40, 6, -1).mean(1).var(0)),
                               ("crop_abs_mean", np.abs(flat.reshape(40, 6, -1).mean(1)).mean(0))):
            score, _ = ranking.rank_scores(s, w, kind)
            np.testing.assert_allclose(score, expected, rtol=1e-10, err_msg=kind)
        # second moment = mean^2 + variance
        np.testing.assert_allclose(ranking.rank_scores(s, w, "second_moment")[0],
                                   mean ** 2 + flat.var(0), rtol=1e-10)

    def test_fc2_energy_is_the_error_of_dropping_without_refit(self):
        h, w = make_problem()
        s = stats_of(h)
        flat = h[:s["rows"]].astype(np.float64)
        score, _ = ranking.rank_scores(s, w, "fc2_energy")
        for j in range(h.shape[1]):
            direct = float(((flat[:, [j]] @ w[:, [j]].T) ** 2).sum())
            self.assertAlmostEqual(score[j], direct, delta=1e-9 * max(direct, 1))

    def test_obs_equals_explicit_single_neuron_refit(self):
        h, w = make_problem()
        s = stats_of(h)
        flat = h[:s["rows"]]
        score, _ = ranking.rank_scores(s, w, "obs", damp=1e-13)
        for j in range(h.shape[1]):
            kept = [k for k in range(h.shape[1]) if k != j]
            self.assertAlmostEqual(score[j], refit_sse(flat, w, kept), delta=1e-6 * max(score[j], 1))

    def test_ls_sse_equals_explicit_refit_for_any_kept_set(self):
        h, w = make_problem()
        s = stats_of(h)
        flat = h[:s["rows"]]
        rng = np.random.default_rng(3)
        for _ in range(5):
            kept = np.sort(rng.choice(h.shape[1], size=7, replace=False))
            self.assertAlmostEqual(ranking.ls_sse(s["gram"], w, kept, 1e-13), refit_sse(flat, w, kept),
                                   delta=1e-6)

    def test_iterative_obs_is_the_exact_greedy_refit_solution(self):
        h, w = make_problem()
        s = stats_of(h)
        flat = h[:s["rows"]]
        n_remove = 6
        order, cumulative = ranking.obs_elimination(s["gram"], w, n_remove, damp=1e-13)
        # brute-force greedy: at every step refit with every candidate removed and keep the best
        alive = list(range(h.shape[1]))
        for step in range(n_remove):
            costs = {j: refit_sse(flat, w, [k for k in alive if k != j]) for j in alive}
            best = min(costs, key=costs.get)
            self.assertEqual(order[step], best, "step {}".format(step))
            self.assertAlmostEqual(cumulative[step], costs[best], delta=1e-6 * max(costs[best], 1))
            alive.remove(best)

    def test_iterative_score_encodes_the_removal_order(self):
        h, w = make_problem()
        s = stats_of(h)
        score, info = ranking.rank_scores(s, w, "obs_iter", n_remove=5, damp=1e-13)
        order, _ = ranking.obs_elimination(s["gram"], w, 5, damp=1e-13)
        removed = np.argsort(score, kind="stable")[:5]
        self.assertEqual(list(removed), list(order))
        self.assertEqual(sorted(set(ranking.kept_set(score, 5)) | set(order)), list(range(h.shape[1])))
        self.assertAlmostEqual(info["greedy_predicted_sse"],
                               ranking.ls_sse(s["gram"], w, ranking.kept_set(score, 5), 1e-13), delta=1e-6)

    def test_greedy_never_worse_than_one_shot_on_its_own_objective(self):
        h, w = make_problem(width=20, out=6, seed=5)
        s = stats_of(h)
        n_remove, damp = 9, 1e-12
        sse = {}
        for kind in ("obs", "obs_iter", "second_moment", "fc2_energy", "var_total", "abs_mean"):
            score, _ = ranking.rank_scores(s, w, kind, n_remove=n_remove, damp=damp)
            sse[kind] = ranking.ls_sse(s["gram"], w, ranking.kept_set(score, n_remove), damp)
        self.assertLessEqual(sse["obs_iter"], min(sse.values()) + 1e-9)

    def test_unique_is_one_minus_uncentred_r_squared(self):
        h, w = make_problem()
        s = stats_of(h)
        flat = h[:s["rows"]].astype(np.float64)
        score, _ = ranking.rank_scores(s, w, "unique", damp=1e-13)
        for j in range(h.shape[1]):
            others = np.delete(flat, j, axis=1)
            coef, *_ = np.linalg.lstsq(others, flat[:, j], rcond=None)
            residual = flat[:, j] - others @ coef
            self.assertAlmostEqual(score[j], residual @ residual / (flat[:, j] @ flat[:, j]), delta=1e-7)
        self.assertTrue(((score > 0) & (score <= 1)).all())

    def test_obs_factorises_into_fc2_energy_times_unique(self):
        h, w = make_problem()
        s = stats_of(h)
        obs = ranking.rank_scores(s, w, "obs", damp=1e-13)[0]
        product = ranking.rank_scores(s, w, "fc2_energy")[0] * ranking.rank_scores(s, w, "unique", damp=1e-13)[0]
        np.testing.assert_allclose(obs, product, rtol=1e-6)

    def test_duplicate_neuron_has_no_unique_part(self):
        h, w = make_problem()
        h = np.concatenate([h, 2.0 * h[:, :1]], axis=1)           # neuron 12 duplicates neuron 0
        w = np.concatenate([w, w[:, :1]], axis=1)
        s = stats_of(h)
        unique, _ = ranking.rank_scores(s, w, "unique")
        # the shared nonzero mean makes every uncentred R^2 large, so compare relatively
        self.assertLess(max(unique[0], unique[-1]), 1e-3 * unique[1:-1].min())

    def test_combined_kind_is_not_standalone(self):
        h, w = make_problem()
        with self.assertRaises(ValueError):
            ranking.rank_scores(stats_of(h), w, "incoming_x_unique")

    def test_spectrum_report_handles_singular_gram_and_counts_dead_neurons(self):
        h, w = make_problem()
        h = np.concatenate([h, np.zeros((h.shape[0], 2), dtype=h.dtype)], axis=1)   # two dead neurons
        report = ranking.spectrum_report(stats_of(h))                                # must not warn
        self.assertEqual(report["near_dead_neurons"], 2)
        self.assertGreater(report["condition_number"], 1e12)
        self.assertGreaterEqual(report["below_floor"], 2)

    def test_default_damp_matches_pinv_cutoff(self):
        rcond = 24576 * np.finfo(np.float32).eps
        self.assertAlmostEqual(ranking.default_damp(24576, 1552), rcond ** 2, delta=1e-18)
        self.assertAlmostEqual(rcond, 0.00293, places=5)        # value recorded in ofp_report.json

    def test_blend_is_a_rank_mixture(self):
        a, b = np.array([3.0, 1.0, 2.0]), np.array([1.0, 3.0, 2.0])
        np.testing.assert_allclose(ranking.blend(a, b, 0.0), [1.0, 0.0, 0.5])
        np.testing.assert_allclose(ranking.blend(a, b, 1.0), [0.0, 1.0, 0.5])
        np.testing.assert_allclose(ranking.blend(a, b, 0.5), [0.5, 0.5, 0.5])

    def test_rejects_bad_inputs(self):
        h, w = make_problem()
        s = stats_of(h)
        with self.assertRaises(ValueError):
            ranking.rank_scores(s, w, "nonsense")
        with self.assertRaises(ValueError):
            ranking.rank_scores(s, w, "obs_iter")               # needs n_remove
        with self.assertRaises(ValueError):
            ranking.rank_scores(s, w[:, :-1], "obs")


class BlockScoringChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nuwa_rank_")
        self.addCleanup(self.temporary.cleanup)
        rng = np.random.default_rng(11)
        self.widths, self.paths, self.weights, self.originals, self.targets = [24, 32], [], [], [], []
        for index, width in enumerate(self.widths):
            h, w = make_problem(rows=288, width=width, out=7, seed=20 + index)
            path = Path(self.temporary.name) / "block_{:02d}.npy".format(index)
            array = np.lib.format.open_memmap(str(path), mode="w+", dtype=np.float32, shape=(48, 6, width))
            array[:] = h.reshape(48, 6, width)
            array.flush()
            del array
            self.paths.append(path)
            self.weights.append(w.astype(np.float32))
            flat = h.astype(np.float64).reshape(48, 6, width)
            self.originals.append(np.abs(flat.sum(axis=1)).sum(axis=0).astype(np.float32))   # NuWa's score
            self.targets.append(width - 10)

    def score(self, kind, **kwargs):
        return ranking.score_blocks(self.weights, self.paths, self.targets, self.originals, kind, **kwargs)

    def test_nuwa_passthrough_keeps_the_original_scores_bitwise(self):
        scores, report = self.score("nuwa")
        for got, expected in zip(scores, self.originals):
            np.testing.assert_array_equal(np.asarray(got, dtype=np.float32), expected)
        for entry in report:
            self.assertAlmostEqual(entry["sse_selected"], entry["sse_nuwa"], delta=1e-9)

    def test_every_kind_returns_finite_scores_of_the_block_width(self):
        for kind in ranking.KINDS:
            scores, report = self.score(kind)
            for score, width, entry in zip(scores, self.widths, report):
                self.assertEqual(score.shape, (width,), kind)
                self.assertTrue(np.isfinite(score).all(), kind)
                self.assertGreaterEqual(entry["sse_selected"], -1e-9)
                self.assertIn("below_floor", entry)

    def test_greedy_selection_never_leaves_more_error_than_nuwa(self):
        _, report = self.score("obs_iter", damp=1e-12)
        for entry in report:
            self.assertLessEqual(entry["sse_selected"], entry["sse_nuwa"] + 1e-9)
            self.assertAlmostEqual(entry["sse_selected"], entry["greedy_predicted_sse"],
                                   delta=1e-6 * max(entry["sse_selected"], 1))

    def test_incoming_times_unique(self):
        scores, report = self.score("incoming_x_unique", damp=1e-12)
        for index, (score, entry) in enumerate(zip(scores, report)):
            features = np.load(self.paths[index], mmap_mode="r")
            stats = ranking.feature_stats(features)
            del features
            unique, _ = ranking.rank_scores(stats, self.weights[index], "unique", damp=1e-12)
            np.testing.assert_allclose(score, self.originals[index].astype(np.float64) * unique, rtol=1e-10)
            self.assertEqual(entry["ranking"], "incoming_x_unique")
            self.assertLessEqual(entry["unique_min"], entry["unique_mean"])

    def test_incoming_x_unique_rejects_negative_incoming_scores(self):
        negative = [-np.abs(score) - 1.0 for score in self.originals]
        with self.assertRaises(ValueError):
            ranking.score_blocks(self.weights, self.paths, self.targets, negative, "incoming_x_unique")

    def test_blend_reduces_to_its_ends(self):
        first, _ = self.score("abs_mean")
        second, _ = self.score("var_total")
        for lam, reference in ((0.0, first), (1.0, second)):
            blended, _ = self.score("abs_mean", blend_with="var_total", blend_lambda=lam)
            for got, expected in zip(blended, reference):
                np.testing.assert_allclose(got, ranking.blend(expected, expected, 0.0))

    def test_nothing_to_rank_when_no_neuron_is_removed(self):
        scores, report = ranking.score_blocks(self.weights, self.paths, self.widths, self.originals, "obs")
        for got, expected, entry in zip(scores, self.originals, report):
            np.testing.assert_array_equal(got, expected)
            self.assertEqual(entry["note"], "nothing to rank")


if __name__ == "__main__":
    unittest.main()
