"""Checks for the evaluation and reporting tools (no GPU, mmpose or dataset needed).

Run from the project root:  python -m unittest discover -s tools/tests -v
"""
import io
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

import ap10k_eval as A  # noqa: E402
import compression_cost  # noqa: E402

SPECIES = [(5, "dog"), (9, "fox")]


def synthetic(folder, seed=0, images=40, noise=None):
    """Two-species AP-10K-style GT, result_keypoints.json and predictions.pkl per model."""
    rng = np.random.default_rng(seed)
    noise = noise or {"base": 3.0, "worse": 9.0}
    imgs, anns, aid = [], [], 1
    for i in range(1, images + 1):
        imgs.append({"id": i, "file_name": "{:06d}.jpg".format(i), "width": 640, "height": 480})
        for k in range(1 if i % 5 else 2):
            cat = SPECIES[(i + k) % 2][0]
            x, y, w, h = rng.uniform(20, 300), rng.uniform(20, 200), rng.uniform(80, 200), rng.uniform(60, 150)
            kp = []
            for _ in range(17):
                kp += [x + rng.uniform(0, w), y + rng.uniform(0, h), 2]
            anns.append({"id": aid, "image_id": i, "category_id": cat, "bbox": [x, y, w, h], "area": w * h,
                         "keypoints": kp, "num_keypoints": 17, "iscrowd": 0})
            aid += 1
    cats = [{"id": c, "name": n, "keypoints": ["k{}".format(j) for j in range(17)], "skeleton": [[1, 2]]}
            for c, n in SPECIES]
    gt = {"images": imgs, "annotations": anns, "categories": cats}
    (folder / "gt.json").write_text(json.dumps(gt))
    by_img = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)
    for model, sd in noise.items():
        out = folder / model
        out.mkdir()
        res, pkl = [], []
        for i, group in by_img.items():
            for k, a in enumerate(group):
                kp = np.array(a["keypoints"], float).reshape(17, 3)
                kp[:, :2] += rng.normal(0, sd, (17, 2))
                kp[:, 2] = 1.0
                res.append({"image_id": i, "category_id": a["category_id"], "keypoints": kp.ravel().tolist(),
                            "score": 1.0})
                x, y, w, h = a["bbox"]
                pkl.append({"image_paths": ["/x/data/ap-10k/data/{:06d}.jpg".format(i)], "preds": kp[None],
                            "boxes": np.array([[x + w / 2, y + h / 2, w / 200, h / 200, a["area"], 1.0]]),
                            "bbox_ids": [k]})
        (out / "result_keypoints.json").write_text(json.dumps(res))
        with open(out / "predictions.pkl", "wb") as f:
            pickle.dump(pkl, f)
    return gt


class MacroAP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.gt_data = synthetic(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def ap(self, gt_path, model, pooled=False):
        gt = A.GroundTruth(gt_path)
        dets = A.detections_from_json(self.dir / model / "result_keypoints.json")
        return A.accumulate(A.per_image(gt, dets, pooled), gt.image_ids)[0]

    def test_macro_is_mean_of_single_species_ap(self):
        singles = []
        for cat, _ in SPECIES:
            sub = dict(self.gt_data, annotations=[a for a in self.gt_data["annotations"] if a["category_id"] == cat])
            path = self.dir / "gt_{}.json".format(cat)
            path.write_text(json.dumps(sub))
            gt = A.GroundTruth(path)
            dets = [d for d in A.detections_from_json(self.dir / "worse" / "result_keypoints.json")
                    if d["category_id"] == cat]
            singles.append(A.accumulate(A.per_image(gt, dets), gt.image_ids)[0])
        self.assertAlmostEqual(self.ap(self.dir / "gt.json", "worse"), float(np.mean(singles)), places=12)

    def test_single_species_macro_equals_pooled(self):
        sub = dict(self.gt_data, annotations=[a for a in self.gt_data["annotations"] if a["category_id"] == 5])
        path = self.dir / "gt_dog.json"
        path.write_text(json.dumps(sub))
        res = [d for d in json.loads((self.dir / "worse" / "result_keypoints.json").read_text())
               if d["category_id"] == 5]
        (self.dir / "worse" / "result_keypoints.json").write_text(json.dumps(res))
        self.assertAlmostEqual(self.ap(path, "worse"), self.ap(path, "worse", pooled=True), places=12)

    def test_pkl_replay_matches_json(self):
        gt = A.GroundTruth(self.dir / "gt.json")
        kept, everything = A.detections_from_pkl(self.dir / "base" / "predictions.pkl", gt)
        self.assertEqual(len(everything), len(self.gt_data["annotations"]))
        self.assertTrue(all(e["category_id"] is not None for e in everything))
        replay = A.accumulate(A.per_image(gt, kept), gt.image_ids)[0]
        self.assertGreater(replay, self.ap(self.dir / "gt.json", "worse"))

    def test_analyze_eval_reports_species(self):
        cmd = [sys.executable, str(TOOLS / "analyze_eval.py"), "--gt", str(self.dir / "gt.json"),
               "--models", "base=" + str(self.dir / "base"), "worse=" + str(self.dir / "worse"),
               "--reference", "worse", "--boot", "50"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        for header in ("Per-species AP", "Per-species paired bootstrap of delta AP",
                       "Per-species paired bootstrap of mean own-crop OKS difference"):
            self.assertIn(header, out)
        self.assertIn("base - worse [dog]", out)


class CompressionCost(unittest.TestCase):
    def test_standalone_times(self):
        reports = {"activation": (400, 300, None, False, None), "taylor": (900, 820, 800, True, False),
                   "obs": (160, 20, None, True, None), "taylor_obs": (170, 25, 800, True, True)}
        with tempfile.TemporaryDirectory() as tmp:
            for label, (total, collect, taylor, reused, t_reused) in reports.items():
                (Path(tmp) / label).mkdir()
                cal = {"collector_seconds": collect, "calibration_features_reused": reused}
                if taylor is not None:
                    cal.update(elapsed_seconds=taylor, taylor_scores_reused=t_reused)
                (Path(tmp) / label / "ofp_report.json").write_text(json.dumps(
                    {"variant_seconds": total, "calibration": cal, "final_profile": {"pose_macs": 1.1e10}}))
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                compression_cost.family(tmp)
            out = buffer.getvalue()
        self.assertIn("F=300.0  B=100.0  T=800.0  R=40.0", out)
        self.assertIn("taylor_obs        1240.0", out)


if __name__ == "__main__":
    unittest.main()
