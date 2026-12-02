"""Statistical analysis of AP-10K evaluation outputs (no GPU, no mmpose needed).

usage:
  python analyze_eval.py --gt data/ap-10k/annotations/species/horse/ap10k-val-split1.json \
      --models baseline=outputs/horse_base/comparison/evaluation/baseline \
               skp_anchor=outputs/horse_base/comparison/evaluation/skp_anchor \
               nuwa=outputs/horse_base/comparison/evaluation/nuwa \
      [--steps-dir outputs/horse_base/anchor/eval] [--reference baseline]

Each model folder needs result_keypoints.json (post-NMS) and, for the NMS and
per-instance analysis, predictions.pkl (pre-NMS).
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ap10k_eval import (GroundTruth, accumulate, coco_oks, detections_from_json,
                        detections_from_pkl, per_image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="NAME=FOLDER")
    ap.add_argument("--steps-dir", help="anchor/eval folder with step_XXXXXX subfolders")
    ap.add_argument("--reference", default="baseline")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gt = GroundTruth(args.gt)
    ids = gt.image_ids
    folders = dict(m.split("=", 1) for m in args.models)
    names = list(folders)
    cache, own = {}, {}
    print("== AP (official path) and NMS diagnostics")
    for m, f in folders.items():
        f = Path(f)
        cache[m] = per_image(gt, detections_from_json(f / "result_keypoints.json"))
        ap_, ar_ = accumulate(cache[m], ids)
        line = "{:<14} AP {:6.2f}  AR {:6.2f}".format(m, 100 * ap_, 100 * ar_)
        if (f / "predictions.pkl").is_file():
            kept, ents = detections_from_pkl(f / "predictions.pkl", gt)
            check = accumulate(per_image(gt, kept), ids)[0]
            nonms = accumulate(per_image(gt, ents), ids)[0]
            oks = []
            for e in ents:
                ann = gt.crop_ann[e["image_id"]][e["bbox_id"]]
                o = coco_oks(ann, e["keypoints"])
                oks.append(o)
                own[(m, ann["id"])] = (o, e["kept"], e["image_id"])
            dropped = [(k[1], v[2]) for k, v in own.items() if k[0] == m and not v[1]]
            line += "  | replay {:6.2f}  no-NMS {:6.2f}  mean own-crop OKS {:.4f}  NMS-dropped {}".format(
                100 * check, 100 * nonms, np.mean(oks), dropped)
        print(line)

    print("\n== Leave-one-image-out AP (images whose removal moves any model by >1.0 point)")
    full = {m: accumulate(cache[m], ids)[0] for m in names}
    for i in ids:
        rest = [j for j in ids if j != i]
        loo = {m: accumulate(cache[m], rest)[0] for m in names}
        if max(abs(loo[m] - full[m]) for m in names) > 0.01:
            print("  without", i, {m: round(100 * loo[m], 2) for m in names})

    if args.reference in names and len(names) > 1:
        print("\n== Paired image-clustered bootstrap of delta AP (B={})".format(args.boot))
        rng = np.random.default_rng(args.seed)
        others = [m for m in names if m != args.reference]
        deltas = {m: [] for m in others}
        for _ in range(args.boot):
            s = list(rng.choice(ids, len(ids), replace=True))
            r = accumulate(cache[args.reference], s)[0]
            for m in others:
                deltas[m].append(100 * (accumulate(cache[m], s)[0] - r))
        for m in others:
            x = np.array(deltas[m])
            print("  {} - {}: obs {:+.2f}  95% CI [{:+.2f}, {:+.2f}]  P(delta<=0) {:.3f}".format(
                m, args.reference, 100 * (full[m] - full[args.reference]),
                *np.percentile(x, [2.5, 97.5]), (x <= 0).mean()))
            
    if args.reference in names and any(k[0] == args.reference for k in own):
        print("\n== Paired image-clustered bootstrap of mean own-crop OKS difference (B={})".format(args.boot))
        rng = np.random.default_rng(args.seed + 2)
        ref = args.reference
        for m in [n for n in names if n != ref and any(k[0] == n for k in own)]:
            per_img = {img: [own[(m, a["id"])][0] - own[(ref, a["id"])][0] for a in gt.crop_ann[img]] for img in ids}
            observed = np.mean([d for v in per_img.values() for d in v])
            boots = [np.mean([d for img in rng.choice(ids, len(ids), replace=True) for d in per_img[img]])
                     for _ in range(args.boot)]
            print("  {} - {}: mean OKS diff {:+.4f}  95% CI [{:+.4f}, {:+.4f}]  P(diff<=0) {:.3f}".format(
                m, ref, observed, *np.percentile(boots, [2.5, 97.5]), float(np.mean(np.array(boots) <= 0))))
            
    if args.steps_dir:
        print("\n== SKP checkpoint selection (split-half optimism)")
        steps = sorted(int(p.name.split("_")[1]) for p in Path(args.steps_dir).glob("step_*"))
        C = {s: per_image(gt, detections_from_json(
            Path(args.steps_dir) / "step_{:06d}".format(s) / "result_keypoints.json")) for s in steps}
        rng = np.random.default_rng(args.seed + 1)
        arr, half = np.array(ids), len(ids) // 2
        gin, gout, chosen = [], [], []
        for _ in range(5000):
            p = rng.permutation(arr)
            A, B = list(p[:half]), list(p[half:])
            s_star = max(steps, key=lambda s: accumulate(C[s], A)[0])
            chosen.append(s_star)
            gin.append(100 * (accumulate(C[s_star], A)[0] - accumulate(C[steps[0]], A)[0]))
            gout.append(100 * (accumulate(C[s_star], B)[0] - accumulate(C[steps[0]], B)[0]))
        print("  chosen-step frequency:", sorted(Counter(chosen).items()))
        print("  gain vs step 0, in-sample half : {:+.2f}".format(np.mean(gin)))
        print("  gain vs step 0, held-out half  : {:+.2f}  95% [{:+.2f}, {:+.2f}]".format(
            np.mean(gout), *np.percentile(gout, [2.5, 97.5])))
        print("  selection optimism            : {:+.2f}".format(np.mean(gin) - np.mean(gout)))


if __name__ == "__main__":
    main()
