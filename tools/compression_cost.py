"""Wall-clock cost of the compression stage for each ranking variant (no GPU needed).

usage:
  python tools/compression_cost.py outputs/final/canidae [outputs/final/bovidae ...]

Reads <family>/<variant>/ofp_report.json written by run_ranking_matrix.
The matrix reuses work between variants (activation/calibration features are
collected once; Taylor scores are computed once), so the raw per-variant times
are not comparable. This script splits them into stages and rebuilds the time
each method would take when run alone:

  F  activation + calibration feature collection (forward passes)  = activation collector time
  B  shared OFP stages (attention SVD, budget, FC2 refit)           = activation total - F
  T  Taylor scoring (forward + backward)                            = taylor collector Taylor time
  R  A3 ranking (Gram, damped inverse, scores)                      = (obs total - obs collector) - B

  standalone: activation = F + B, taylor = F + T + B, obs = F + R + B, taylor_obs = F + T + R + B
Single measurements on one machine; differences under a few seconds are noise.
"""
import json
import sys
from pathlib import Path

VARIANTS = ("activation", "taylor", "obs", "taylor_obs")


def load(folder, label):
    path = Path(folder) / label / "ofp_report.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    cal = report.get("calibration") or {}
    return {
        "total": report.get("variant_seconds"),
        "collector": cal.get("collector_seconds"),
        "taylor": cal.get("elapsed_seconds"),
        "features_reused": cal.get("calibration_features_reused"),
        "taylor_reused": cal.get("taylor_scores_reused"),
        "macs": (report.get("final_profile") or {}).get("pose_macs"),
    }


def fmt(value):
    return "{:8.1f}".format(value) if isinstance(value, (int, float)) else "       -"


def family(folder):
    rows = {label: load(folder, label) for label in VARIANTS}
    print("\n== {} ==".format(folder))
    print("{:<11} {:>8} {:>9} {:>8}  {:<15} {:<12} {}".format(
        "variant", "total_s", "collect_s", "taylor_s", "features_reused", "taylor_reused", "pose GMACs"))
    for label, row in rows.items():
        if row is None:
            print("{:<11} (missing)".format(label))
            continue
        macs = "{:.4f}".format(row["macs"] / 1e9) if row["macs"] else "-"
        print("{:<11} {} {} {}  {:<15} {:<12} {}".format(
            label, fmt(row["total"]), fmt(row["collector"]), fmt(row["taylor"]),
            str(row["features_reused"]), str(row["taylor_reused"]), macs))

    act, tay, obs = rows["activation"], rows["taylor"], rows["obs"]
    if not act or act["features_reused"] or act["total"] is None or act["collector"] is None:
        print("Cannot decompose: the activation variant must run first and collect features itself.")
        return
    stages = {"F": act["collector"], "B": act["total"] - act["collector"]}
    if tay and tay["taylor"] is not None and not tay["taylor_reused"]:
        stages["T"] = tay["taylor"]
    if obs and obs["total"] is not None and obs["collector"] is not None:
        stages["R"] = obs["total"] - obs["collector"] - stages["B"]
    print("\nstages (s): " + "  ".join("{}={:.1f}".format(k, v) for k, v in stages.items()))

    recipes = {"activation": "FB", "taylor": "FTB", "obs": "FRB", "taylor_obs": "FTRB"}
    print("{:<11} {:>12} {:>14}".format("variant", "standalone_s", "vs activation"))
    base = stages["F"] + stages["B"]
    for label, recipe in recipes.items():
        if all(k in stages for k in recipe):
            total = sum(stages[k] for k in recipe)
            print("{:<11} {:>12.1f} {:>13.2f}x".format(label, total, total / base))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for folder in sys.argv[1:]:
        family(folder)
