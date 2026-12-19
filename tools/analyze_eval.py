"""Statistical analysis of AP-10K evaluation outputs (no GPU, no mmpose needed).

usage:
  python analyze_eval.py --gt data/ap-10k/annotations/species/horse/ap10k-val-split1.json \
      --models baseline=outputs/horse_base/comparison/evaluation/baseline \
               skp_anchor=outputs/horse_base/comparison/evaluation/skp_anchor \
               nuwa=outputs/horse_base/comparison/evaluation/nuwa \
      [--steps-dir outputs/horse_base/anchor/eval] [--reference baseline]

Each model folder needs result_keypoints.json (post-NMS) and, for the NMS and
per-instance analysis, predictions.pkl (pre-NMS).

AP is the official multi-species AP: computed per species and averaged with equal
weight (xtcocotools COCOeval, useCats=1). --pooled restores the earlier
all-species-as-one AP (identical for a single species). With more than one
species, per-species AP / own-crop OKS and their paired bootstrap CIs are added.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ap10k_eval import (GroundTruth, accumulate, coco_oks, detections_from_json,
                        detections_from_pkl, per_category, per_image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="NAME=FOLDER")
    ap.add_argument("--steps-dir", help="anchor/eval folder with step_XXXXXX subfolders")
    ap.add_argument("--reference", default="baseline")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pooled", action="store_true", help="Pool all species into one AP (pre-fix behaviour)")
    args = ap.parse_args()

    gt = GroundTruth(args.gt)
    ids = gt.image_ids
    folders = dict(m.split("=", 1) for m in args.models)
    names = list(folders)
    cache, own = {}, {}
    print("== AP (official path) and NMS diagnostics")
    for m, f in folders.items():
        f = Path(f)
        cache[m] = per_image(gt, detections_from_json(f / "result_keypoints.json"), args.pooled)
        ap_, ar_ = accumulate(cache[m], ids)
        line = "{:<14} AP {:6.2f}  AR {:6.2f}".format(m, 100 * ap_, 100 * ar_)
        if (f / "predictions.pkl").is_file():
            kept, ents = detections_from_pkl(f / "predictions.pkl", gt)
            check = accumulate(per_image(gt, kept, args.pooled), ids)[0]
            nonms = accumulate(per_image(gt, ents, args.pooled), ids)[0]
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

    species = sorted({c for m in names for i in ids for c in cache[m][i] if c is not None},
                     key=lambda c: gt.cat_names.get(c, str(c)))
    pcs = {m: per_category(cache[m], ids) for m in names}
    species = [c for c in species if any(c in pcs[m] for m in names)]
    count = {c: sum(a.get("category_id") == c for i in ids for a in gt.crop_ann[i]) for c in species}
    if len(species) > 1:
        print("\n== Per-species AP (official per-category AP) | animals")
        print("  {:<14}".format("model") + "".join("{:>14}".format(
            "{} ({})".format(gt.cat_names.get(c, c)[:9], count[c])) for c in species))
        for m in names:
            print("  {:<14}".format(m) + "".join(
                "{:>14.2f}".format(100 * pcs[m][c][0]) if c in pcs[m] else "{:>14}".format("-") for c in species))
        if own:
            print("\n== Per-species mean own-crop OKS")
            for m in [n for n in names if any(k[0] == n for k in own)]:
                row = []
                for c in species:
                    v = [own[(m, a["id"])][0] for i in ids for a in gt.crop_ann[i]
                         if a.get("category_id") == c and (m, a["id"]) in own]
                    row.append("{:>14.4f}".format(np.mean(v)) if v else "{:>14}".format("-"))
                print("  {:<14}".format(m) + "".join(row))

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
        sp_deltas = {(m, c): [] for m in others for c in species}
        for _ in range(args.boot):
            s = list(rng.choice(ids, len(ids), replace=True))
            pr = per_category(cache[args.reference], s)
            r = np.mean([v[0] for v in pr.values()])
            for m in others:
                pm = per_category(cache[m], s)
                deltas[m].append(100 * (np.mean([v[0] for v in pm.values()]) - r))
                for c in species:
                    sp_deltas[(m, c)].append(100 * (pm[c][0] - pr[c][0]) if c in pm and c in pr else np.nan)
        for m in others:
            x = np.array(deltas[m])
            print("  {} - {}: obs {:+.2f}  95% CI [{:+.2f}, {:+.2f}]  P(delta<=0) {:.3f}".format(
                m, args.reference, 100 * (full[m] - full[args.reference]),
                *np.percentile(x, [2.5, 97.5]), (x <= 0).mean()))
        if len(species) > 1:
            print("\n== Per-species paired bootstrap of delta AP (same resamples)")
            for m in others:
                for c in species:
                    x = np.array(sp_deltas[(m, c)])
                    x = x[~np.isnan(x)]
                    if c not in pcs[m] or c not in pcs[args.reference] or not len(x):
                        continue
                    print("  {} - {} [{}]: obs {:+.2f}  95% CI [{:+.2f}, {:+.2f}]  P(delta<=0) {:.3f}".format(
                        m, args.reference, gt.cat_names.get(c, c),
                        100 * (pcs[m][c][0] - pcs[args.reference][c][0]),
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
        if len(species) > 1:
            print("\n== Per-species paired bootstrap of mean own-crop OKS difference")
            for m in [n for n in names if n != ref and any(k[0] == n for k in own)]:
                for c in species:
                    per_img = {img: [own[(m, a["id"])][0] - own[(ref, a["id"])][0] for a in gt.crop_ann[img]
                                     if a.get("category_id") == c] for img in ids}
                    imgs = [img for img in ids if per_img[img]]
                    if not imgs:
                        continue
                    sums = np.array([sum(per_img[i]) for i in imgs])
                    cnts = np.array([len(per_img[i]) for i in imgs])
                    pick = rng.integers(0, len(imgs), size=(args.boot, len(imgs)))
                    boots = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
                    print("  {} - {} [{}]: mean OKS diff {:+.4f}  95% CI [{:+.4f}, {:+.4f}]  P(diff<=0) {:.3f}".format(
                        m, ref, gt.cat_names.get(c, c), sums.sum() / cnts.sum(),
                        *np.percentile(boots, [2.5, 97.5]), float(np.mean(boots <= 0))))
            
    if args.steps_dir:
        print("\n== SKP checkpoint selection (split-half optimism)")
        steps = sorted(int(p.name.split("_")[1]) for p in Path(args.steps_dir).glob("step_*"))
        C = {s: per_image(gt, detections_from_json(
            Path(args.steps_dir) / "step_{:06d}".format(s) / "result_keypoints.json"), args.pooled) for s in steps}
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
