"""Qualitative examples for the report, chosen by a fixed rule rather than by hand.

For every test animal with at least --min-visible labelled keypoints, the own-crop OKS of
each model is computed (before NMS). Per family and per case, the animal with the largest
gap is shown:
  recovered : min(OKS_taylor, OKS_A3) - OKS_activation   (both criteria fix an activation failure)
  taylor    : OKS_taylor - OKS_A3                        (Taylor better than A3)
  a3        : OKS_A3 - OKS_taylor                        (A3 better than Taylor)
Each row shows the baseline, activation, Taylor and A3 predictions on the same crop; hollow
white circles are the ground truth. Needs predictions.pkl in every model folder and the images
under <data-root>/data.

usage (from the project root):
  python tools/qualitative.py ^
    --family Canidae data/ap-10k/annotations/species/dog__fox__wolf/ap10k-test-split1.json outputs/final/canidae/evaluation_test ^
    --family Bovidae data/ap-10k/annotations/species/antelope__argali_sheep__bison__buffalo__cow__sheep/ap10k-test-split1.json outputs/final/bovidae/evaluation_test ^
    --cases recovered taylor --out outputs/final/fig_qualitative
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ap10k_eval import GroundTruth, coco_oks, detections_from_pkl

TITLES = {"baseline": "Baseline", "activation": "NuWa-OFP", "taylor": "Taylor", "obs": "A3",
          "taylor_obs": "Taylor+A3"}
COLORS = {"baseline": "#e24d8b", "activation": "#b0b0b0", "taylor": "#257de0", "obs": "#f47230",
          "taylor_obs": "#00b894"}
CASES = {"recovered": "Both criteria recover", "taylor": "Taylor > A3", "a3": "A3 > Taylor"}


def own_predictions(gt, folder):
    _, entries = detections_from_pkl(Path(folder) / "predictions.pkl", gt)
    out = {}
    for e in entries:
        ann = gt.crop_ann[e["image_id"]][e["bbox_id"]]
        out[ann["id"]] = (ann, e["keypoints"], coco_oks(ann, e["keypoints"]))
    return out


def gap(case, oks):
    if case == "recovered":
        return min(oks["taylor"], oks["obs"]) - oks["activation"]
    if case == "taylor":
        return oks["taylor"] - oks["obs"]
    return oks["obs"] - oks["taylor"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs=3, action="append", required=True, metavar=("NAME", "GT", "EVAL_DIR"))
    ap.add_argument("--data-root", default="data/ap-10k")
    ap.add_argument("--models", nargs="+", default=["baseline", "activation", "taylor", "obs"])
    ap.add_argument("--cases", nargs="+", choices=tuple(CASES), default=["recovered", "taylor"])
    ap.add_argument("--min-visible", type=int, default=10)
    ap.add_argument("--min-area", type=float, default=96 * 96, help="Skip very small animals (pixels^2)")
    ap.add_argument("--out", default="fig_qualitative")
    args = ap.parse_args()
    for needed in ("activation", "taylor", "obs"):
        if needed not in args.models:
            raise SystemExit("--models must include activation, taylor and obs")

    rows = []
    for fam, gt_path, folder in args.family:
        gt = GroundTruth(gt_path)
        meta = json.loads(Path(gt_path).read_text(encoding="utf-8"))
        skeleton = meta["categories"][0].get("skeleton", [])
        preds = {m: own_predictions(gt, Path(folder) / m) for m in args.models}
        candidates = []
        for aid, (ann, _, _) in preds["baseline" if "baseline" in preds else "activation"].items():
            visible = int((np.asarray(ann["keypoints"]).reshape(-1, 3)[:, 2] > 0).sum())
            if visible >= args.min_visible and ann["area"] >= args.min_area:
                candidates.append(aid)
        used = set()
        for case in args.cases:
            ranked = sorted(candidates, key=lambda a: -gap(case, {m: preds[m][a][2] for m in args.models}))
            pick = next(a for a in ranked if a not in used)
            used.add(pick)
            ann = preds[args.models[0]][pick][0]
            oks = {m: preds[m][pick][2] for m in args.models}
            rows.append({"family": fam, "case": case, "ann": ann, "skeleton": skeleton,
                         "image": Path(args.data_root) / "data" / gt.images[ann["image_id"]]["file_name"],
                         "species": gt.cat_names.get(ann["category_id"], ""),
                         "preds": {m: preds[m][pick][1] for m in args.models}, "oks": oks})
            print("{:<8} {:<10} ann {:>6} image {:>6} {:<13} ".format(
                fam, case, ann["id"], ann["image_id"], rows[-1]["species"])
                + "  ".join("{} {:.3f}".format(m, v) for m, v in oks.items()))
    draw(rows, args.models, Path(args.out))


def draw(rows, models, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    halo = [pe.Stroke(linewidth=3.0, foreground="black", alpha=0.55), pe.Normal()]

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(rows), len(models), figsize=(6.9, 1.6 * len(rows) + 0.2),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.12}, squeeze=False)
    for r, row in enumerate(rows):
        img = mpimg.imread(str(row["image"]))
        x, y, w, h = row["ann"]["bbox"]
        pad = 0.12 * max(w, h)
        x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
        x1, y1 = min(img.shape[1], int(x + w + pad)), min(img.shape[0], int(y + h + pad))
        crop = img[y0:y1, x0:x1]
        g = np.asarray(row["ann"]["keypoints"], dtype=float).reshape(-1, 3)
        vis = g[:, 2] > 0
        for c, m in enumerate(models):
            ax = axes[r, c]
            ax.imshow(crop, extent=(x0, x1, y1, y0))
            p = row["preds"][m]
            for a, b in row["skeleton"]:
                a, b = a - 1, b - 1
                if vis[a] and vis[b]:
                    ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=COLORS.get(m, "#444"),
                            linewidth=1.8, solid_capstyle="round", path_effects=halo)
            ax.scatter(p[vis, 0], p[vis, 1], s=10, color=COLORS.get(m, "#444"), edgecolors="black",
                       linewidths=0.5, zorder=3)
            ax.scatter(g[vis, 0], g[vis, 1], s=9, facecolors="none", edgecolors="white", linewidths=0.6, zorder=4)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.03, 0.04, "OKS {:.2f}".format(row["oks"][m]), transform=ax.transAxes, fontsize=6.5,
                    color="white", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
            if r == 0:
                ax.set_title(TITLES.get(m, m), fontsize=7.5)
            if c == 0:
                ax.set_ylabel("{}: {}\n{}".format(row["family"], row["species"], CASES[row["case"]]), fontsize=7)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
