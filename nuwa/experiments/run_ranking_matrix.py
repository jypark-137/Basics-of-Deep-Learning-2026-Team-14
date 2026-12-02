"""Same-protocol comparison of MLP neuron rankings on one anchor.

Every variant shares the anchor, the attention SVD, the MLP widths, one set of seeded,
augmented train crops (``collect_stable_crops``), the calibration features and the FC2
least squares. Only the neuron selection, and optionally the sequential FC2 compensation,
differ. Taylor scores are computed once and reused by every Taylor-based variant.

Requires the label-free rankings (``nuwa/method/ranking.py`` wired in by
``apply_ranking_edits.py``), which add ``--ranking/--blend-with/--blend-lambda`` to prune.

Variants (label: importance source, ranking applied on top, blend, FC2 compensation):
  activation     NuWa activation score                          global   (= original OFP)
  taylor         pose-loss Taylor score                         global
  obs            A3 = ||W2[:,j]||^2 / [S^-1]_jj (label-free)    global
  taylor_obs     rank blend of Taylor and A3                    global
  taylor_unique  Taylor * (1 - R_j^2): heuristic product (no hyperparameter)       global
  taylor_resid   residual Taylor: mean_crop |sum_t r_tj dL/dh_tj| with r_j the part of
                 h_j the other neurons cannot carry, i.e. the first-order loss change
                 of "remove j and refit FC2" (nuwa.experiments.taylor_residual)  global
  obs_seq        A3 selection                                   sequential (current prefix)
  taylor_seq     Taylor selection                               sequential (= combined method)

Start from an SKP anchor (--reference) or directly from the unpruned checkpoint
(--base-checkpoint with --species; no SKP). Without an anchor, --evaluate runs
``evaluate`` per model on validation instead of ``compare``.

usage:
  python -m nuwa.experiments.run_ranking_matrix --reference outputs/horse_base/reference_laptop.json
      --out-dir outputs/matrix/horse_skp --evaluate
  python -m nuwa.experiments.run_ranking_matrix --base-checkpoint outputs/horse_base/comparison/models/baseline.pth
      --species horse --out-dir outputs/matrix/horse_noskp --evaluate
"""
import argparse
from contextlib import nullcontext
import gc
import tempfile
import time

from .common import (load_settings, new_output, path, portable, read_json, run_guarded,
                     source_hashes, write_json)
from .improve import DEFAULTS, commands
from .references import apply_reference, resolve_reference

VARIANTS = {
    "activation": ("activation", "nuwa", None, "global"),
    "taylor": ("taylor", "nuwa", None, "global"),
    "obs": ("activation", "obs", None, "global"),
    "taylor_obs": ("taylor", "nuwa", "obs", "global"),
    "taylor_unique": ("taylor", "incoming_x_unique", None, "global"),
    "taylor_resid": ("taylor_resid", "nuwa", None, "global"),
    "obs_seq": ("activation", "obs", None, "sequential"),
    "taylor_seq": ("taylor", "nuwa", None, "sequential"),
}
DEFAULT_VARIANTS = tuple(VARIANTS)
TAYLOR_KEYS = ("importance", "ranking", "ranking_crops", "mean_pose_loss", "gate_updates",
               "elapsed_seconds")


def plan(settings, output, labels, blend_lambda=0.5, evaluate=False, base_checkpoint=None):
    """Prune commands (one per label) and, optionally, the evaluation commands."""
    if base_checkpoint:
        paired = commands(dict(settings, anchor=base_checkpoint), output)
        template = list(paired[0])
        template[template.index("--anchor")] = "--base-checkpoint"
    else:
        paired = commands(settings, output)
        template = paired[0]
    result = []
    for label in labels:
        importance, ranking, blend, _ = VARIANTS[label]
        command = list(template)
        command[command.index("--out-dir") + 1] = str(path(output) / label)
        command += ["--ranking", ranking]
        if blend:
            command += ["--blend-with", blend, "--blend-lambda", str(blend_lambda)]
        result.append(command)
    if evaluate and base_checkpoint:
        out = path(output)
        shared = ["--config", str(path(settings["config"])), "--data-root", str(path(settings["data_root"])),
                  "--species", *settings["species"], "--split", "val", "--split-id", str(settings["split_id"]),
                  "--device", settings["device"], "--threads", str(settings["threads"])]
        models = [("baseline", str(path(base_checkpoint)))]
        models += [(label, str(out / label / "edge.pth")) for label in labels]
        result += [["evaluate", "--checkpoint", checkpoint, *shared, "--out-dir", str(out / "evaluation" / label)]
                   for label, checkpoint in models]
    elif evaluate:
        comparison = list(paired[-1])
        start = comparison.index("--edge") + 1
        end = comparison.index("--out-dir", start)
        comparison[start:end] = [label + "=" + str(path(output) / label / "edge.pth") for label in labels]
        result.append(comparison)
    return result


def caching_collector(factory, fixed, importance, shared, feature_dir, taylor_cache):
    """Collector that computes Taylor scores once and reuses them for later Taylor variants."""
    import numpy as np

    base = factory(fixed, importance, shared, feature_dir)
    if importance != "taylor":
        return base
    feeder = factory(fixed, "activation", shared, feature_dir)

    def collector(*args, **kwargs):
        if taylor_cache:
            _, paths, metadata = feeder(*args, **kwargs)
            if metadata.get("scoring_model_sha256") != taylor_cache["model"]:
                raise ValueError("Cached Taylor scores came from a different post-attention model.")
            metadata = dict(metadata, **taylor_cache["metadata"])
            metadata.update(importance="taylor", taylor_scores_reused=True)
            return [np.array(score, copy=True) for score in taylor_cache["scores"]], paths, metadata
        scores, paths, metadata = base(*args, **kwargs)
        taylor_cache.update(
            scores=[np.array(score, copy=True) for score in scores],
            model=metadata.get("scoring_model_sha256"),
            metadata={key: metadata[key] for key in TAYLOR_KEYS if key in metadata},
        )
        return scores, paths, dict(metadata, taylor_scores_reused=False)

    return collector


def residual_collector(factory, fixed, shared, feature_dir, taylor_cache, residual_cache,
                       scorer=None, projector_builder=None):
    """Residual Taylor scores, computed once; cross-checked against plain Taylor when cached."""
    import numpy as np
    if scorer is None or projector_builder is None:
        from .taylor_residual import collect_residual_taylor_scores, residual_projectors
        scorer = scorer or collect_residual_taylor_scores
        projector_builder = projector_builder or residual_projectors
    feeder = factory(fixed, "activation", shared, feature_dir)

    def collector(cfg, model, *args, **kwargs):
        _, paths, metadata = feeder(cfg, model, *args, **kwargs)
        model_hash = metadata.get("scoring_model_sha256")
        if not residual_cache:
            projectors, projector_info = projector_builder(paths)
            residual, plain, info = scorer(model, fixed["ranking_batches"], projectors,
                                           expected_count=fixed["metadata"]["ranking_crops"])
            mismatch = None
            if taylor_cache:
                if taylor_cache["model"] != model_hash:
                    raise ValueError("Cached Taylor scores came from a different post-attention model.")
                mismatch = max(float(np.max(np.abs(np.asarray(p, dtype=np.float64) - reference))
                                     / max(float(np.max(np.abs(reference))), 1e-30))
                               for p, reference in zip(plain, taylor_cache["scores"]))
                if mismatch > 1e-3:
                    raise RuntimeError("Plain Taylor from the residual pass disagrees with the reference "
                                       "Taylor scores (relative {:.2e}).".format(mismatch))
            residual_cache.update(scores=[np.array(r, copy=True) for r in residual], model=model_hash,
                                  metadata=dict(info, projector_blocks=projector_info,
                                                plain_vs_reference_taylor_max_relative_diff=mismatch))
        elif residual_cache["model"] != model_hash:
            raise ValueError("Cached residual Taylor scores came from a different post-attention model.")
        metadata = dict(metadata, **residual_cache["metadata"])
        metadata["importance"] = "taylor_resid"
        return [np.array(r, copy=True) for r in residual_cache["scores"]], paths, metadata

    return collector


def default_backend(command, collector, compensation, fixed):
    from .ofp import run_main_with_collector
    if compensation == "sequential":
        from .sequential_backend import sequential_pruning
        context = sequential_pruning(fixed)
    else:
        context = nullcontext()
    with context:
        return run_main_with_collector(command, collector)


def default_evaluator(command):
    from .common import call_main
    return call_main(command)


def base_reference(base_checkpoint, settings):
    import hashlib
    file = path(base_checkpoint)
    if not file.is_file():
        raise FileNotFoundError("Base checkpoint not found: " + str(file))
    digest = hashlib.sha256()
    with open(file, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"kind": "base_checkpoint", "checkpoint": portable(file), "checkpoint_sha256": digest.hexdigest(),
            "species": list(settings["species"]), "split_id": settings["split_id"], "skp": False}


def execute(settings, reference_value, output, labels=DEFAULT_VARIANTS, blend_lambda=0.5,
            evaluate=False, dry_run=False, backend=None, crop_collector=None,
            collector_factory=None, evaluator=None, base_checkpoint=None,
            residual_scorer=None, projector_builder=None):
    labels = list(labels)
    unknown = [label for label in labels if label not in VARIANTS]
    if unknown or not labels or len(set(labels)) != len(labels):
        raise ValueError("Choose distinct variants from: " + ", ".join(VARIANTS))
    if settings["strategy"] != "optimize":
        raise ValueError("The ranking matrix keeps NuWa's FC2 least squares (strategy=optimize).")
    if not 0.0 <= blend_lambda <= 1.0:
        raise ValueError("blend_lambda must lie in [0, 1].")
    if (reference_value is None) == (base_checkpoint is None):
        raise ValueError("Give exactly one of an anchor reference or a base checkpoint.")
    if base_checkpoint:
        reference = base_reference(base_checkpoint, settings)
        settings = dict(settings, checkpoint=str(path(base_checkpoint)), anchor=None)
    else:
        reference = resolve_reference(reference_value, settings)
        settings = apply_reference(settings, reference)
    planned = plan(settings, output, labels, blend_lambda, evaluate, base_checkpoint)
    if dry_run:
        from .common import print_commands
        print("Ranking matrix:", ", ".join(labels), "| blend lambda:", blend_lambda)
        print_commands(planned)
        return {"variants": labels, "commands": planned}
    backend = backend or default_backend
    evaluator = evaluator or default_evaluator
    if crop_collector is None:
        from .run_single import collect_stable_crops as crop_collector
    if collector_factory is None:
        from .ofp import make_ofp_feature_collector as collector_factory
    output = new_output(output)
    write_json(output / "input_reference.json", reference)
    write_json(output / "experiment_settings.json", {
        "settings": settings, "variants": {label: VARIANTS[label] for label in labels},
        "blend_lambda": blend_lambda, "evaluation_requested": evaluate,
        "start": "base_checkpoint (no SKP)" if base_checkpoint else "SKP anchor",
        "source_sha256": source_hashes(), "implementation": "ranking_matrix_v1",
    })

    def operation():
        fixed = crop_collector(settings)
        if fixed["metadata"].get("source_split") != "train":
            raise ValueError("Only train crops are allowed for ranking and calibration.")
        write_json(output / "fixed_crops_metadata.json", fixed["metadata"])
        shared, taylor_cache, residual_cache, timings = {}, {}, {}, {}
        with tempfile.TemporaryDirectory(prefix="nuwa_matrix_features_") as work:
            for label, command in zip(labels, planned):
                importance, ranking, blend, compensation = VARIANTS[label]
                print("\n=== {} | importance {} | ranking {}{} | FC2 {} ===".format(
                    label, importance, ranking, " + " + blend if blend else "", compensation), flush=True)
                if importance == "taylor_resid":
                    collector = residual_collector(collector_factory, fixed, shared, work, taylor_cache,
                                                   residual_cache, residual_scorer, projector_builder)
                else:
                    collector = caching_collector(collector_factory, fixed, importance, shared, work, taylor_cache)
                started = time.perf_counter()
                backend(command, collector, compensation, fixed)
                timings[label] = time.perf_counter() - started
                checkpoint = output / label / "edge.pth"
                if not checkpoint.is_file():
                    raise RuntimeError("Pruning did not produce " + str(checkpoint))
                report_file = checkpoint.parent / "ofp_report.json"
                report = read_json(report_file)
                report.update(variant=label, importance=importance, ranking_kind=ranking,
                              blend_with=blend, blend_lambda=blend_lambda if blend else None,
                              compensation=compensation, variant_seconds=timings[label])
                write_json(report_file, report)
                incoming = checkpoint.parent / "activation_scores.npz"
                if importance.startswith("taylor") and incoming.is_file():
                    incoming.rename(checkpoint.parent / (importance + "_scores.npz"))
        del fixed
        gc.collect()
        if evaluate and base_checkpoint:
            for command in planned[len(labels):]:
                evaluator(command)
                metrics = path(command[command.index("--out-dir") + 1]) / "metrics.json"
                if not metrics.is_file():
                    raise RuntimeError("Evaluation did not produce " + str(metrics))
        elif evaluate:
            evaluator(planned[-1])
            if read_json(output / "comparison" / "comparison.json").get("status") != "complete":
                raise RuntimeError("Requested evaluation is incomplete.")
        result = {"completed": True, "variants": labels, "variant_seconds": timings,
                  "taylor_reused": len([l for l in labels if VARIANTS[l][0] == "taylor"]) > 1,
                  "checkpoints": {l: portable(output / l / "edge.pth") for l in labels},
                  "evaluation": (portable(output / "evaluation") if base_checkpoint else
                                 portable(output / "comparison" / "comparison.md")) if evaluate else None}
        write_json(output / "experiment_result.json", result)
        return result

    return run_guarded(output, operation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--reference", help="SKP anchor: folder, anchor.pth or anchor_reference.json")
    start.add_argument("--base-checkpoint", help="Unpruned checkpoint; OFP without SKP (needs --species)")
    parser.add_argument("--species", nargs="+", help="Required with --base-checkpoint")
    parser.add_argument("--split-id", type=int, choices=(1, 2, 3))
    parser.add_argument("--settings", help="Optional OFP settings JSON; species/split follow the anchor")
    parser.add_argument("--out-dir", required=True, help="New output folder; existing folders are rejected")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(DEFAULT_VARIANTS))
    parser.add_argument("--blend-lambda", type=float, default=0.5, help="Weight of A3 in taylor_obs")
    parser.add_argument("--device")
    parser.add_argument("--pruning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--calibration-samples", type=int)
    parser.add_argument("--evaluate", action="store_true", help="Compare baseline/anchor/all variants on validation")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = load_settings(args.settings, DEFAULTS)
    for key in ("device", "pruning_rate", "seed", "calibration_samples", "split_id"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if args.base_checkpoint:
        if not args.species:
            parser.error("--base-checkpoint needs --species")
        from ..species import normalize_species
        settings["species"] = list(normalize_species(args.species))
    elif args.species:
        parser.error("--species follows the anchor; use it only with --base-checkpoint")
    if settings["seed"] < 0 or not 0 < settings["pruning_rate"] < 1:
        parser.error("seed must be nonnegative and pruning-rate must lie in (0, 1)")
    return execute(settings, args.reference, args.out_dir, args.variants, args.blend_lambda,
                   evaluate=args.evaluate, dry_run=args.dry_run, base_checkpoint=args.base_checkpoint)


if __name__ == "__main__":
    main()
