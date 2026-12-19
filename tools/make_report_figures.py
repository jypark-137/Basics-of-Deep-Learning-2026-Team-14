"""Report figures from the final AP-10K test results (Canidae, Bovidae; split 1).

All numbers are copied from analyze_eval.py outputs (official per-species-mean AP,
image-clustered paired bootstrap, B=20,000) and compression_cost.py outputs.
Run:  python tools/make_report_figures.py   ->  fig_delta.pdf, fig_species.pdf, fig_cost.pdf (+ .png)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
    "xtick.color": "#444444", "ytick.color": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
STYLE = {  # method -> (label, color, marker); color follows the method in every figure
    "baseline": ("Baseline (unpruned)", INK, "D"),
    "activation": ("NuWa-OFP", "#8a8a8a", "o"),
    "taylor": ("Taylor", "#257de0", "s"),
    "obs": ("A3", "#f47230", "^"),
    "taylor_obs": ("Taylor+A3", "#00b894", "v"),
}
FAMILIES = ("Canidae", "Bovidae")

# ---------------------------------------------------------------- test results
AP = {
    "Canidae": {"baseline": 79.22, "activation": 65.79, "taylor": 74.87, "obs": 73.38, "taylor_obs": 75.02},
    "Bovidae": {"baseline": 83.65, "activation": 75.00, "taylor": 81.32, "obs": 81.07, "taylor_obs": 81.46},
}
# (observed, lo, hi) delta AP
VS_ACT = {
    "Canidae": {"baseline": (13.43, 10.55, 15.99), "taylor": (9.08, 7.01, 11.06),
                "obs": (7.59, 5.25, 9.85), "taylor_obs": (9.23, 6.92, 11.38)},
    "Bovidae": {"baseline": (8.65, 6.73, 10.51), "taylor": (6.32, 4.79, 7.80),
                "obs": (6.07, 4.48, 7.66), "taylor_obs": (6.46, 4.92, 7.94)},
}
VS_TAYLOR = {
    "Canidae": {"baseline": (4.35, 2.75, 5.86), "obs": (-1.50, -2.92, 0.01), "taylor_obs": (0.14, -0.87, 1.17)},
    "Bovidae": {"baseline": (2.34, 1.19, 3.48), "obs": (-0.24, -1.10, 0.59), "taylor_obs": (0.14, -0.51, 0.84)},
}
SPECIES = {  # species: (n test animals, AP per method)
    "Canidae": {
        "dog": (225, [78.97, 63.60, 74.07, 70.92, 73.16]),
        "fox": (43, [80.06, 70.39, 75.49, 75.53, 77.50]),
        "wolf": (54, [78.64, 63.39, 75.07, 73.69, 74.39]),
    },
    "Bovidae": {
        "antelope": (75, [89.30, 82.27, 88.29, 87.65, 89.21]),
        "argali sheep": (20, [89.54, 88.66, 90.93, 91.78, 90.66]),
        "bison": (67, [76.36, 64.82, 73.16, 71.98, 72.60]),
        "buffalo": (74, [88.07, 77.81, 84.07, 83.88, 84.37]),
        "cow": (64, [80.83, 66.44, 76.23, 76.41, 75.95]),
        "sheep": (97, [77.83, 70.00, 75.23, 74.73, 75.97]),
    },
}
METHOD_ORDER = ["baseline", "activation", "taylor", "obs", "taylor_obs"]
# compression stages (s): F features, B shared OFP, T Taylor scoring, R A3 ranking
STAGES = {"Canidae": {"F": 41.7, "B": 296.7, "T": 55.3, "R": 356.4},
          "Bovidae": {"F": 46.7, "B": 188.8, "T": 62.3, "R": 193.9}}
RECIPES = {"activation": "FB", "taylor": "FTB", "obs": "FRB", "taylor_obs": "FTRB"}


def clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(name + ".png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def forest(ax, table, methods, xlabel, title):
    rows, labels, y = [], [], 0
    ticks = []
    for fam in FAMILIES:
        ax.text(-0.02, y, fam, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.5, fontweight="bold", color=INK)
        y += 1
        for m in methods:
            rows.append((y, fam, m))
            ticks.append(y)
            labels.append(STYLE[m][0].replace(" (unpruned)", ""))
            y += 1
        y += 0.5
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    for yy, fam, m in rows:
        obs, lo, hi = table[fam][m]
        _, color, marker = STYLE[m]
        ax.plot([lo, hi], [yy, yy], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(obs, yy, marker=marker, color=color, markersize=5.5, markeredgecolor="white",
                markeredgewidth=0.8, zorder=3)
        ax.text(hi, yy, "  {:+.2f}".format(obs).replace("-", "\u2212"), va="center", ha="left", fontsize=6.5, color=INK)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.3, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", color=INK)
    clean(ax)


def fig_delta():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55), gridspec_kw={"wspace": 0.55})
    forest(axes[0], VS_ACT, ["baseline", "taylor", "obs", "taylor_obs"],
           r"$\Delta$AP vs. NuWa-OFP", "(a) Gain over NuWa-OFP")
    axes[0].set_xlim(-0.5, 19.5)
    forest(axes[1], VS_TAYLOR, ["baseline", "obs", "taylor_obs"],
           r"$\Delta$AP vs. Taylor", "(b) Difference from Taylor")
    axes[1].set_xlim(-3.5, 7.5)
    save(fig, "fig_delta")


def fig_species():
    widths = [len(SPECIES[f]) for f in FAMILIES]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), sharey=True,
                             gridspec_kw={"width_ratios": widths, "wspace": 0.08})
    offsets = {"activation": -0.27, "taylor": -0.09, "obs": 0.09, "taylor_obs": 0.27}
    for ax, fam in zip(axes, FAMILIES):
        names = list(SPECIES[fam])
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        for x, sp in enumerate(names):
            n, aps = SPECIES[fam][sp]
            base = aps[0]
            for m in ("activation", "taylor", "obs", "taylor_obs"):
                _, color, marker = STYLE[m]
                d = aps[METHOD_ORDER.index(m)] - base
                xx = x + offsets[m]
                ax.plot([xx, xx], [0, d], color=color, linewidth=1.4, alpha=0.55, zorder=2,
                        solid_capstyle="round")
                ax.plot(xx, d, marker=marker, color=color, markersize=5, markeredgecolor="white",
                        markeredgewidth=0.7, zorder=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["{}\n($n$={})".format(s, SPECIES[fam][s][0]) for s in names])
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_title(fam, color=INK, fontweight="bold")
        ax.tick_params(axis="x", length=0)
        clean(ax, "y")
    axes[0].set_ylabel(r"AP $-$ baseline AP (test)")
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker=STYLE[m][2], color=STYLE[m][1], linestyle="", markersize=5,
                      label=STYLE[m][0]) for m in ("activation", "taylor", "obs", "taylor_obs")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig_species")


def fig_cost():
    stage_style = {"F": ("Feature collection (forward)", "#b5b5b5"),
                   "B": ("Shared OFP (attention SVD, FC2 refit)", "#d9d9d9"),
                   "T": ("Taylor scoring (forward+backward)", STYLE["taylor"][1]),
                   "R": ("A3 ranking (Gram, damped inverse)", STYLE["obs"][1])}
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 2.6), sharex=True, gridspec_kw={"hspace": 0.45})
    methods = ["activation", "taylor", "obs", "taylor_obs"]
    for ax, fam in zip(axes, FAMILIES):
        for i, m in enumerate(methods):
            left = 0.0
            for k in "FBTR":
                if k not in RECIPES[m]:
                    continue
                w = STAGES[fam][k]
                ax.barh(i, w, left=left, height=0.62, color=stage_style[k][1],
                        edgecolor="white", linewidth=1.0)
                left += w
            ax.text(left + 8, i, "{:.0f} s".format(left), va="center", fontsize=6.5, color=INK)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([STYLE[m][0] for m in methods])
        ax.invert_yaxis()
        ax.set_title(fam, loc="left", color=INK, fontweight="bold")
        ax.tick_params(axis="y", length=0)
        clean(ax)
    axes[-1].set_xlabel("Compression wall-clock time (s), single run, RTX 4050 Laptop")
    axes[-1].set_xlim(0, 820)
    handles = [plt.Rectangle((0, 0), 1, 1, color=stage_style[k][1], label=stage_style[k][0]) for k in "FBTR"]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.17),
               handlelength=1.2, columnspacing=1.0)
    save(fig, "fig_cost")


if __name__ == "__main__":
    fig_delta()
    fig_species()
    fig_cost()
    print("wrote fig_delta, fig_species, fig_cost (.pdf, .png)")
