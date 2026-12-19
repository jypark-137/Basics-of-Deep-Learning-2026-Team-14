"""Per-keypoint accuracy of pruned models relative to the unpruned baseline (report figure).

For each test animal and each keypoint labelled visible, the OKS term of that keypoint,
exp(-d^2 / (2 s^2 k^2)), is computed from the animal's own-crop prediction (before NMS).
The figure shows, per keypoint, the mean paired difference from the baseline with a 95%
image-clustered bootstrap CI. Needs predictions.pkl in every model folder.

usage (from the project root):
  python tools/keypoint_similarity.py ^
    --family Canidae data/ap-10k/annotations/species/dog__fox__wolf/ap10k-test-split1.json outputs/final/canidae/evaluation_test ^
    --family Bovidae data/ap-10k/annotations/species/antelope__argali_sheep__bison__buffalo__cow__sheep/ap10k-test-split1.json outputs/final/bovidae/evaluation_test ^
    --out outputs/final/fig_keypoints
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ap10k_eval import VARS, GroundTruth, detections_from_pkl

STYLE = {"activation": ("NuWa-OFP", "#8a8a8a", "o"), "taylor": ("Taylor", "#257de0", "s"),
         "obs": ("A3", "#f47230", "^"), "taylor_obs": ("Taylor+A3", "#00b894", "v")}


def keypoint_terms(gt, folder):
    """{ann_id: (image_id, per-keypoint similarity with NaN where the GT keypoint is not visible)}"""
    _, entries = detections_from_pkl(Path(folder) / "predictions.pkl", gt)
    out = {}
    for e in entries:
        ann = gt.crop_ann[e["image_id"]][e["bbox_id"]]
        g = np.asarray(ann["keypoints"], dtype=float).reshape(-1, 3)
        d2 = ((e["keypoints"][:, :2] - g[:, :2]) ** 2).sum(axis=1)
        sim = np.exp(-d2 / VARS / (ann["area"] + np.spacing(1)) / 2)
        sim[g[:, 2] <= 0] = np.nan
        out[ann["id"]] = (e["image_id"], sim)
    return out


def paired(base, other, boot, rng):
    """Mean per-keypoint difference other - base with an image-clustered bootstrap CI."""
    ids = sorted(base)
    images = sorted({base[a][0] for a in ids})
    index = {img: i for i, img in enumerate(images)}
    k = len(next(iter(base.values()))[1])
    sums, counts = np.zeros((len(images), k)), np.zeros((len(images), k))
    for a in ids:
        diff = other[a][1] - base[a][1]
        ok = ~np.isnan(diff)
        sums[index[base[a][0]], ok] += diff[ok]
        counts[index[base[a][0]], ok] += 1
    mean = sums.sum(0) / np.maximum(counts.sum(0), 1)
    pick = rng.integers(0, len(images), size=(boot, len(images)))
    bs = sums[pick].sum(1) / np.maximum(counts[pick].sum(1), 1)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return mean, lo, hi, counts.sum(0).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs=3, action="append", required=True, metavar=("NAME", "GT", "EVAL_DIR"))
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--methods", nargs="+", default=["activation", "taylor", "obs", "taylor_obs"])
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fig_keypoints")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    results, names = {}, None
    rows = []
    for fam, gt_path, folder in args.family:
        gt = GroundTruth(gt_path)
        names = json.loads(Path(gt_path).read_text(encoding="utf-8"))["categories"][0]["keypoints"]
        base = keypoint_terms(gt, Path(folder) / args.baseline)
        for m in args.methods:
            other = keypoint_terms(gt, Path(folder) / m)
            if set(other) != set(base):
                raise ValueError("{} {}: animals differ from the baseline".format(fam, m))
            mean, lo, hi, n = paired(base, other, args.boot, rng)
            abs_mean = np.nanmean(np.stack([other[a][1] for a in other]), axis=0)
            results[(fam, m)] = (mean, lo, hi)
            for j, name in enumerate(names):
                rows.append([fam, name, m, n[j], round(float(abs_mean[j]), 4), round(float(mean[j]), 4),
                             round(float(lo[j]), 4), round(float(hi[j]), 4)])
        base_mean = np.nanmean(np.stack([base[a][1] for a in base]), axis=0)
        for j, name in enumerate(names):
            rows.append([fam, name, args.baseline, "", round(float(base_mean[j]), 4), "", "", ""])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "keypoint", "method", "n_visible", "mean_similarity",
                    "delta_vs_baseline", "ci_lo", "ci_hi"])
        w.writerows(rows)
    plot(results, names, [f[0] for f in args.family], args.methods, out)
    print("wrote", out.with_suffix(".csv"), out.with_suffix(".pdf"), out.with_suffix(".png"))


def plot(results, names, families, methods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#666666",
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    labels = [n.replace("_", " ") for n in names]
    fig, axes = plt.subplots(len(families), 1, figsize=(6.9, 1.55 * len(families) + 0.55), sharex=True,
                             gridspec_kw={"hspace": 0.3})
    axes = np.atleast_1d(axes)
    width = 0.72
    offsets = np.linspace(-width / 2, width / 2, len(methods)) if len(methods) > 1 else [0.0]
    x = np.arange(len(names))
    for ax, fam in zip(axes, families):
        ax.axhline(0, color="#666666", linewidth=0.8, zorder=1)
        for off, m in zip(offsets, methods):
            label, color, marker = STYLE.get(m, (m, "#444444", "o"))
            mean, lo, hi = results[(fam, m)]
            ax.vlines(x + off, lo, hi, color=color, linewidth=1.3, zorder=2)
            ax.plot(x + off, mean, linestyle="", marker=marker, color=color, markersize=3.8,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax.set_ylabel(r"$\Delta$ keypoint OKS term" + "\nvs. baseline")
        ax.set_title(fam, loc="left", fontweight="bold")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)
        ax.set_axisbelow(True)
        for b in x[:-1]:
            ax.axvline(b + 0.5, color="#f0f0f0", linewidth=0.6, zorder=0)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=40, ha="right")
    axes[-1].set_xlim(-0.6, len(names) - 0.4)
    styles = [STYLE.get(m, (m, "#444444", "o")) for m in methods]
    handles = [Line2D([], [], marker=mk, color=c, linestyle="", markersize=5, label=lb) for lb, c, mk in styles]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
