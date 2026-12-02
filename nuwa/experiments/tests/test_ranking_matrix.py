"""Ranking-matrix routing, Taylor reuse and failure behaviour without GPU or model weights."""
import types
import unittest

import numpy as np

from . import test_workflow as workflow_fixture
from .. import common, improve, run_ranking_matrix as matrix


class RankingMatrixChecks(unittest.TestCase):
    def setUp(self):
        self.fixture = workflow_fixture.WorkflowChecks(methodName="runTest")
        self.fixture.setUp()
        self.root = self.fixture.root
        self.reference = self.fixture.anchor(self.root / "input")
        self.settings = dict(improve.DEFAULTS, checkpoint=str(self.fixture.base),
                             config=str(self.fixture.config), data_root=str(self.fixture.data), device="cpu")
        self.taylor_computations = 0
        self.model_hash = "post-attention-model"
        self.backend_calls = []

    def tearDown(self):
        self.fixture.tearDown()

    def factory(self, fixed, importance, shared, feature_dir):
        def collector(cfg, model, args, species, split_id, token_counts, directory, train_loader=None):
            if importance == "taylor":
                self.taylor_computations += 1
                scores = [np.array([3.0, 1.0, 2.0])]
                extra = {"importance": "taylor", "ranking_crops": 187, "elapsed_seconds": 9.0}
            else:
                scores = [np.array([1.0, 2.0, 3.0])]
                extra = {"importance": "activation"}
            return scores, ["features.npy"], dict(extra, scoring_model_sha256=self.model_hash)
        return collector

    def backend(self, command, collector, compensation, fixed):
        scores, _, metadata = collector(None, None, types.SimpleNamespace(strategy="optimize"), None, 1, [], None)
        self.backend_calls.append((command, compensation, metadata["importance"], scores[0].tolist(),
                                   metadata.get("taylor_scores_reused")))
        out = common.path(command[command.index("--out-dir") + 1])
        out.mkdir(parents=True)
        (out / "edge.pth").write_bytes(b"protocol fixture, not model weights")
        (out / "activation_scores.npz").write_bytes(b"fixture")
        common.write_json(out / "ofp_report.json", {})

    def evaluator(self, command):
        out = common.path(command[command.index("--out-dir") + 1])
        out.mkdir(parents=True)
        common.write_json(out / "comparison.json", {"status": "complete"})

    def run_matrix(self, name, **kwargs):
        self.residual_computations = 0
        crops = lambda settings: dict(self.fixture.crops(settings), ranking_batches=[])
        return matrix.execute(self.settings, self.reference, self.root / name, backend=self.backend,
                              crop_collector=crops, collector_factory=self.factory,
                              evaluator=self.evaluator, residual_scorer=self.residual_scorer([3.0, 1.0, 2.0]),
                              projector_builder=lambda paths: ([np.eye(3)], [{"width": 3}]), **kwargs)

    def test_plan_adds_ranking_options_and_one_comparison(self):
        result = matrix.execute(self.settings, self.reference, self.root / "plan", dry_run=True, evaluate=True,
                                blend_lambda=0.25)
        commands = result["commands"]
        self.assertEqual(len(commands), len(matrix.DEFAULT_VARIANTS) + 1)
        for label, command in zip(matrix.DEFAULT_VARIANTS, commands):
            self.assertEqual(command[0], "prune")
            self.assertEqual(command[command.index("--ranking") + 1], matrix.VARIANTS[label][1])
            self.assertTrue(command[command.index("--out-dir") + 1].endswith(label))
            self.assertEqual(command[command.index("--strategy") + 1], "optimize")
        blend = commands[matrix.DEFAULT_VARIANTS.index("taylor_obs")]
        self.assertEqual(blend[blend.index("--blend-with") + 1], "obs")
        self.assertEqual(blend[blend.index("--blend-lambda") + 1], "0.25")
        compare = commands[-1]
        self.assertEqual(compare[0], "compare")
        edges = compare[compare.index("--edge") + 1:compare.index("--out-dir")]
        self.assertEqual([edge.split("=")[0] for edge in edges], list(matrix.DEFAULT_VARIANTS))
        self.assertFalse((self.root / "plan").exists())

    def test_taylor_is_computed_once_and_reused_with_the_same_features(self):
        result = self.run_matrix("full", evaluate=True)
        self.assertTrue(result["completed"])
        self.assertEqual(self.taylor_computations, 1)
        self.assertEqual(self.residual_computations, 1)
        by_label = dict(zip(matrix.DEFAULT_VARIANTS, self.backend_calls))
        for label, (command, compensation, importance, scores, reused) in by_label.items():
            expected_importance, _, _, expected_compensation = matrix.VARIANTS[label]
            self.assertEqual(importance, expected_importance, label)
            self.assertEqual(compensation, expected_compensation, label)
            expected_scores = {"taylor": [3.0, 1.0, 2.0], "taylor_resid": [5.0, 6.0, 7.0]}.get(importance, [1.0, 2.0, 3.0])
            self.assertEqual(scores, expected_scores, label)
        self.assertFalse(by_label["taylor"][4])
        self.assertTrue(by_label["taylor_obs"][4])
        self.assertTrue(by_label["taylor_unique"][4])
        unique = by_label["taylor_unique"][0]
        self.assertEqual(unique[unique.index("--ranking") + 1], "incoming_x_unique")
        self.assertTrue(by_label["taylor_seq"][4])
        for label in matrix.DEFAULT_VARIANTS:
            report = common.read_json(self.root / "full" / label / "ofp_report.json")
            self.assertEqual(report["variant"], label)
            self.assertEqual(report["compensation"], matrix.VARIANTS[label][3])
            renamed = (self.root / "full" / label / "taylor_scores.npz").is_file()
            self.assertEqual(renamed, matrix.VARIANTS[label][0] == "taylor", label)
        self.assertEqual(common.read_json(self.root / "full" / "state.json")["status"], "complete")

    def test_cached_taylor_scores_refuse_a_different_model(self):
        calls = {"n": 0}
        original = self.backend

        def backend(command, collector, compensation, fixed):
            calls["n"] += 1
            if calls["n"] == 2:
                self.model_hash = "a different post-attention model"
            return original(command, collector, compensation, fixed)

        with self.assertRaises(ValueError):
            matrix.execute(self.settings, self.reference, self.root / "mismatch", ["taylor", "taylor_obs"],
                           backend=backend, crop_collector=self.fixture.crops, collector_factory=self.factory)

    def test_rejects_bad_requests(self):
        for labels in (["nonsense"], [], ["obs", "obs"]):
            with self.assertRaises(ValueError):
                self.run_matrix("bad", labels=labels)
        with self.assertRaises(ValueError):
            self.run_matrix("bad_lambda", blend_lambda=1.5)
        with self.assertRaises(ValueError):
            matrix.execute(dict(self.settings, strategy="prune"), self.reference, self.root / "bad_strategy",
                           dry_run=True)

    def metrics_evaluator(self, command):
        out = common.path(command[command.index("--out-dir") + 1])
        out.mkdir(parents=True)
        common.write_json(out / "metrics.json", {"AP": 0.5})
        self.evaluated.append(command[command.index("--checkpoint") + 1])

    def test_base_mode_plan_starts_from_the_checkpoint_and_evaluates_each_model(self):
        base = str(self.fixture.base)
        commands = matrix.execute(self.settings, None, self.root / "base_plan", dry_run=True, evaluate=True,
                                  base_checkpoint=base)["commands"]
        count = len(matrix.DEFAULT_VARIANTS)
        for command in commands[:count]:
            self.assertEqual(command[0], "prune")
            self.assertNotIn("--anchor", command)
            self.assertEqual(command[command.index("--base-checkpoint") + 1], base)
        evaluations = commands[count:]
        self.assertEqual([c[0] for c in evaluations], ["evaluate"] * (count + 1))
        self.assertEqual(evaluations[0][evaluations[0].index("--checkpoint") + 1], base)
        self.assertTrue(evaluations[0][evaluations[0].index("--out-dir") + 1].endswith("baseline"))
        for command in evaluations:
            self.assertEqual(command[command.index("--split") + 1], "val")
            self.assertIn("--species", command)

    def test_base_mode_runs_and_requires_metrics(self):
        self.evaluated = []
        result = matrix.execute(self.settings, None, self.root / "base_run", ["activation", "obs", "taylor_unique"],
                                evaluate=True, base_checkpoint=str(self.fixture.base), backend=self.backend,
                                crop_collector=self.fixture.crops, collector_factory=self.factory,
                                evaluator=self.metrics_evaluator)
        self.assertTrue(result["completed"])
        self.assertEqual(len(self.evaluated), 4)
        reference = common.read_json(self.root / "base_run" / "input_reference.json")
        self.assertEqual(reference["kind"], "base_checkpoint")
        self.assertFalse(reference["skp"])
        settings = common.read_json(self.root / "base_run" / "experiment_settings.json")
        self.assertIn("no SKP", settings["start"])
        self.evaluated = []
        with self.assertRaises(RuntimeError):
            matrix.execute(self.settings, None, self.root / "base_missing", ["obs"], evaluate=True,
                           base_checkpoint=str(self.fixture.base), backend=self.backend,
                           crop_collector=self.fixture.crops, collector_factory=self.factory,
                           evaluator=lambda command: None)

    def test_exactly_one_starting_point(self):
        with self.assertRaises(ValueError):
            matrix.execute(self.settings, None, self.root / "none", dry_run=True)
        with self.assertRaises(ValueError):
            matrix.execute(self.settings, self.reference, self.root / "both", dry_run=True,
                           base_checkpoint=str(self.fixture.base))

    def residual_scorer(self, plain):
        def scorer(model, batches, projectors, expected_count=None):
            self.residual_computations += 1
            self.assertEqual(len(projectors), 1)
            return [np.array([5.0, 6.0, 7.0])], [np.array(plain, dtype=np.float64)], {"elapsed_seconds": 1.0}
        return scorer

    def run_residual(self, name, labels, plain):
        self.residual_computations = 0
        crops = lambda settings: dict(self.fixture.crops(settings), ranking_batches=[])
        return matrix.execute(self.settings, self.reference, self.root / name, labels, backend=self.backend,
                              crop_collector=crops, collector_factory=self.factory,
                              residual_scorer=self.residual_scorer(plain),
                              projector_builder=lambda paths: ([np.eye(3)], [{"width": 3}]))

    def test_residual_variant_is_computed_once_and_checked_against_taylor(self):
        self.run_residual("resid", ["taylor", "taylor_resid"], plain=[3.0, 1.0, 2.0])
        self.assertEqual(self.residual_computations, 1)
        self.assertEqual(self.taylor_computations, 1)
        _, compensation, importance, scores, _ = self.backend_calls[-1]
        self.assertEqual((importance, compensation, scores), ("taylor_resid", "global", [5.0, 6.0, 7.0]))
        out = self.root / "resid" / "taylor_resid"
        self.assertTrue((out / "taylor_resid_scores.npz").is_file())
        self.assertEqual(common.read_json(out / "ofp_report.json")["variant"], "taylor_resid")

    def test_residual_pass_must_reproduce_the_reference_taylor(self):
        with self.assertRaises(RuntimeError):
            self.run_residual("resid_bad", ["taylor", "taylor_resid"], plain=[3.0, 1.0, 9.0])

    def test_residual_without_reference_taylor_still_runs(self):
        self.run_residual("resid_alone", ["taylor_resid"], plain=[0.0, 0.0, 0.0])
        self.assertEqual(self.taylor_computations, 0)
        self.assertEqual(self.residual_computations, 1)

    def test_subset_without_taylor_never_computes_it(self):
        self.run_matrix("subset", labels=["activation", "obs", "obs_seq"])
        self.assertEqual(self.taylor_computations, 0)
        self.assertEqual([call[1] for call in self.backend_calls], ["global", "global", "sequential"])


if __name__ == "__main__":
    unittest.main()
