# CLI Usage Guide

This guide covers extended CLI workflows beyond the report experiments in [README.md](README.md): selecting custom species groups, choosing neuron-ranking criteria, running full SKP + OFP derivation with optional fine-tuning, reusing checkpoints, and running pose inference on photos and videos.

Before starting, complete [SETUP.md](SETUP.md) and run commands from the project root (the folder containing `main.py`).

---

## 1. Choose Target Species

List all available AP-10K species, then prepare annotations for a single species, a custom group, or the full dataset:

```console
python main.py prepare --list
python main.py prepare --species dog
python main.py prepare --species dog fox wolf
python main.py prepare --species antelope "argali sheep" bison buffalo cow sheep
```

- Species names are case-insensitive and order-independent; quote names containing spaces (e.g., `"brown bear"`, `"argali sheep"`).
- Use `--species all` for all 54 AP-10K species.
- `prepare` creates train and validation annotation subsets under `data/ap-10k/annotations/species/<slug>/` while reusing the original images.
- To create a held-out **test** subset for a species group (used by `evaluate --split test`), run:

```console
python tools/make_species_test_split.py --species dog fox wolf
```

- Subsequent commands automatically inherit the species list and split recorded inside a checkpoint when `--species` is omitted.

---

## 2. Retraining-Free Pruning (`prune`)

Use `main.py prune` to compress ViTPose-B directly from the pretrained checkpoint (`--base-checkpoint`, without SKP) or from an exported SKP anchor (`--anchor`).

### Neuron-ranking criteria (`--ranking`)

| Method | Option | Ranking signal | Labels / Backprop |
| --- | --- | --- | :---: |
| **NuWa-OFP** *(default)* | `--ranking nuwa` | Aggregated post-GELU activation magnitude | No / No |
| **Taylor** | `--ranking taylor` | First-order pose-loss sensitivity via scalar gates | Yes / Yes |
| **A3 (OBS)** | `--ranking obs` | Refit-aware FC2 reconstruction error $`\lVert w_j \rVert_2^2 / [S^{-1}]_{jj}`$ | No / No |
| **Taylor+A3** | `--ranking taylor --blend-with obs --blend-lambda 0.5` | Equal-weight per-block rank blend | Yes / Yes |

### Prune directly from the pretrained model (NeuWa report setting)

```console
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --pruning-rate 0.4 --ranking taylor --out-dir outputs/canidae_taylor
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --pruning-rate 0.4 --ranking obs --out-dir outputs/canidae_a3
```

### Prune from an existing SKP anchor

```console
python main.py prune --anchor outputs/dog_full/anchor/anchor.pth --pruning-rate 0.4 --ranking nuwa   --out-dir outputs/dog_nuwa
python main.py prune --anchor outputs/dog_full/anchor/anchor.pth --pruning-rate 0.4 --ranking taylor --out-dir outputs/dog_taylor
python main.py prune --anchor outputs/dog_full/anchor/anchor.pth --pruning-rate 0.4 --ranking obs    --out-dir outputs/dog_a3
```

Each `prune` run writes its compressed model to `<out-dir>/edge.pth` and its structural report to `<out-dir>/ofp_report.json`. Evaluate it with:

```console
python main.py evaluate --checkpoint outputs/canidae_taylor/edge.pth
```

To run multiple ranking criteria back-to-back on identical cached calibration crops and features, use `python -m nuwa.experiments.run_ranking_matrix --help`.

---

## 3. Full NuWa Pipeline: SKP + OFP + Comparison (`derive`)

The `derive` command runs the complete two-stage NuWa pipeline—learning SKP neuron masks (10,000 updates by default), exporting an anchor model, applying OFP, and comparing the baseline, anchor, and pruned models:

```console
python main.py derive --species dog --pruning-rate 0.4 --ranking taylor --out-dir outputs/dog_derive
```

### Optional fine-tuning and learning-rate scheduling

By default, `derive` is retraining-free and uses constant peak learning rates (`--mask-lr 1e-3`, `--beta-lr 0.1`, `--learning-rate 1e-4` when fine-tuning). You can enable warmup + cosine decay and optional post-pruning fine-tuning:

```console
python main.py derive --species dog --pruning-rate 0.4 --lr-scheduler cosine --warmup-steps 100 --min-lr-ratio 0.1 --retrain --finetune-steps 1000 --out-dir outputs/dog_finetuned
```

### Output directory layout (`derive`)

| File | Description |
| --- | --- |
| `anchor/anchor.pth` | Purified anchor model exported after SKP mask learning |
| `anchor/best_masks.pth` | Best learned SKP masks (selected by validation AP) |
| `ofp/edge.pth` | Final compressed model after OFP |
| `finetune/best.pth` | Fine-tuned model *(only when `--retrain` is enabled)* |
| `comparison/comparison.md` | Side-by-side accuracy, parameter count, MACs, and latency report *(also saved as CSV/JSON)* |

### Reusing anchors and resuming interrupted runs

```console
# Reuse an existing anchor at a different pruning rate (skips SKP)
python main.py derive --anchor outputs/dog_derive/anchor/anchor.pth --pruning-rate 0.6 --out-dir outputs/dog_60

# Export a standalone anchor from saved SKP masks
python main.py anchor --masks outputs/dog_derive/anchor/best_masks.pth --out-dir outputs/dog_anchor

# Resume a pipeline in the same output folder (reuses verified completed stages)
python main.py derive --species dog --pruning-rate 0.4 --out-dir outputs/dog_derive --resume
```

---

## 4. Pose Inference on Photos and Videos

`predict-image` and `predict-video` work with **any** checkpoint produced or used by this project: the pretrained baseline, an SKP `anchor.pth`, a pruned `edge.pth`, or a fine-tuned `best.pth`.

### Photos (`predict-image`)

```console
# Single photo
python main.py predict-image --input path/to/dog.jpg --checkpoint outputs/canidae_taylor/edge.pth --out outputs/vis_dog.jpg

# Directory of photos
python main.py predict-image --input path/to/photos --checkpoint outputs/canidae_taylor/edge.pth --out-dir outputs/vis_photos

# AP-10K / COCO JSON with ground-truth bounding boxes
python main.py predict-image --json-file data/ap-10k/annotations/species/dog__fox__wolf/ap10k-val-split1.json --checkpoint outputs/canidae_taylor/edge.pth --out-dir outputs/vis_val --max-images 10
```

### Videos (`predict-video`)

```console
python main.py predict-video --input path/to/video.mp4 --checkpoint outputs/canidae_taylor/edge.pth --out outputs/vis_video.mp4
```

### Common inference options

By default, inference treats the full frame as one bounding box (requiring no external detector weights). Customize detection or rendering with:

| Option | Purpose |
| --- | --- |
| `--detector torchvision --det-class dog` | Auto-detect animals (`animal`, `dog`, `cat`, `horse`, `cow`, `sheep`, `all`, …) |
| `--bbox X1 Y1 X2 Y2` | Explicit bounding box in pixels (repeatable for multiple animals) |
| `--kpt-thr 0.3 --radius 4 --thickness 1` | Keypoint confidence threshold and skeleton drawing size |
| `--no-flip-test` | Disable flip testing for faster video inference |
| `--stride 2 --max-frames 100` | Video preview: process every 2nd frame, up to 100 frames |
| `--save-json` | Save predicted boxes and 17 `[x, y, score]` keypoints as JSON |
| `--show` | Display live preview window (press `q` to quit) |

---

## 5. Command Reference

| Command | Purpose |
| --- | --- |
| `derive` | Full pipeline: learn/reuse SKP anchor, apply OFP, and compare models |
| `anchor` | Learn SKP masks and export an anchor, or export saved masks |
| `prune` | Apply OFP from a pretrained baseline or an SKP anchor |
| `evaluate` | Run official AP-10K validation or test evaluation |
| `profile` | Measure matrix MACs, parameter count, and forward latency |
| `compare` | Benchmark and compare baseline, anchor, and pruned checkpoints |
| `ablate` | Run controlled pruning-rate and strategy ablations |
| `train` | Optionally fine-tune model weights with the pose loss |
| `prepare` | Filter AP-10K train/val annotations for selected species |
| `predict-image` | Predict and visualize animal poses on images or COCO/AP-10K JSON |
| `predict-video` | Predict and visualize animal poses on video files |
| `check-model` | Verify checkpoint loading, heatmaps, and pose-loss gradients |
| `self-test` | Run unit and numerical checks without a dataset or checkpoint |

Run `python main.py <command> --help` for full options on any subcommand, and add `--verbose` for detailed diagnostics.
