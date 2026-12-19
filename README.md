# NeuWa: Improving Neuron Selection in Retraining-Free ViT Pruning for Animal Pose Estimation

**NeuWa** extends **NuWa**'s retraining-free, class-specific Vision Transformer pruning framework from image classification to **animal pose estimation**, deriving compact, family-specific **ViTPose-B** models on **AP-10K** (keeping all 17 keypoints, on CPU or NVIDIA GPU).

At a **40% reduction in matrix MACs** (18.52 → 11.11 GMACs; 90.0M → 52.5M parameters), NuWa's optimization-based fast pruning (**NuWa-OFP**, applied without SKP) drops test AP by **13.43 points on Canidae** and **8.65 points on Bovidae** due to an **objective mismatch** in its activation-based MLP neuron selection: OFP refits FC2 by least squares to reconstruct block outputs, yet selects neurons solely by aggregated activation magnitude—ignoring both a neuron's downstream FC2 norm and its linear redundancy with remaining neurons.

Keeping attention SVD truncation, per-block MLP widths, calibration crops (128 training crops = 24,576 token features/block), and least-squares FC2 refitting fixed, **NeuWa** replaces activation-based ranking with two criteria:

| Criterion | CLI Option | Labels / Backprop | Idea |
| --- | --- | :---: | --- |
| **NuWa-OFP** *(baseline)* | `--ranking nuwa` | No / No | Aggregated post-GELU activation magnitude |
| **Taylor** | `--ranking taylor` | Yes / Yes | First-order pose-loss sensitivity via shared per-neuron scalar gates |
| **A3** *(OBS)* | `--ranking obs` | No / No | Exact single-neuron FC2 refit error $\|w_j\|_2^2 / [S^{-1}]_{jj}$ from the damped Gram matrix $S = H^\top H$ |
| **Taylor+A3** | `--ranking taylor --blend-with obs --blend-lambda 0.5` | Yes / Yes | Per-block rank blend ($\lambda = 0.5$) |

---

## Main Results (AP-10K Split 1, Test Set, 40% MAC Reduction)

All pruned models reduce ViTPose-B from **18.52 → 11.11 GMACs** and **90.0M → 52.5M parameters** without retraining or SKP. AP and AR follow the official AP-10K protocol (equal-weight mean over per-species AP); OKS is mean own-crop OKS before NMS. Brackets show 95% confidence intervals from an image-clustered paired bootstrap ($B = 20{,}000$).

| Family | Method | GMACs | AP | AR | OKS | $\Delta$AP vs. NuWa-OFP |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Canidae** *(dog, fox, wolf; n=322)* | Baseline (unpruned) | 18.52 | 79.22 | 81.50 | 0.880 | +13.43 [10.55, 15.99] |
| | NuWa-OFP | 11.11 | 65.79 | 68.83 | 0.797 | — |
| | **Taylor** | 11.11 | **74.87** | 77.53 | **0.854** | **+9.08 [7.01, 11.06]** *(68% recovered)* |
| | **A3** | 11.11 | **73.38** | 76.24 | **0.844** | **+7.59 [5.25, 9.85]** *(57% recovered)* |
| | Taylor+A3 | 11.11 | 75.02 | 77.53 | 0.852 | +9.23 [6.92, 11.38] |
| **Bovidae** *(6 species; n=397)* | Baseline (unpruned) | 18.52 | 83.65 | 85.92 | 0.898 | +8.65 [6.73, 10.51] |
| | NuWa-OFP | 11.11 | 75.00 | 77.89 | 0.846 | — |
| | **Taylor** | 11.11 | **81.32** | 84.01 | **0.885** | **+6.32 [4.79, 7.80]** *(73% recovered)* |
| | **A3** | 11.11 | **81.07** | 83.68 | **0.882** | **+6.07 [4.48, 7.66]** *(70% recovered)* |
| | Taylor+A3 | 11.11 | 81.46 | 84.15 | 0.888 | +6.46 [4.92, 7.94] |

**Key takeaways:**
- Replacing only MLP neuron selection recovers **57–73%** of NuWa-OFP's accuracy loss at **zero additional inference cost**.
- **Taylor** is the strongest single criterion when labels are available; **A3** needs neither labels nor backpropagation and is statistically indistinguishable from Taylor on Bovidae (−0.24 AP, CI [−1.10, 0.59]), trailing mainly on dogs (−3.15 AP).
- Blending the two rankings (**Taylor+A3**) yields no significant gain over Taylor (+0.14 AP in both families), so we treat Taylor and A3 as alternatives rather than complements.

---

## Setup

Follow **[SETUP.md](SETUP.md)** to install the pinned environment (`Python 3.9`, `PyTorch 1.11`, `mmcv-full==1.4.8`, `mmpose==0.24.0 --no-deps`) and place the AP-10K dataset and ViTPose-B checkpoint:

| Input / Output | Default Location |
| --- | --- |
| AP-10K dataset | `data/ap-10k/` |
| Pretrained ViTPose-B checkpoint | `checkpoints/split_base/ap10k.pth` |
| Model configs | [configs/ViTPose_base_ap10k_256x192.py](configs/ViTPose_base_ap10k_256x192.py) *(and [Small](configs/ViTPose_small_ap10k_256x192.py))* |
| Generated runs & outputs | `outputs/` |

Verify the environment without needing a dataset or checkpoint, then verify model loading:

```console
python main.py self-test
python main.py check-model
```

---

## Quick Start

Run all commands from the project root (the folder containing `main.py`).

### 1. Prepare a target species or family

```console
python main.py prepare --species dog fox wolf
```

Use `python main.py prepare --list` to see all AP-10K species. Quote multi-word names (e.g., `"argali sheep"`).

### 2. Prune ViTPose-B (no retraining, no SKP)

```console
# NuWa-OFP (activation baseline)
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --pruning-rate 0.4 --ranking nuwa --out-dir outputs/canidae_nuwa

# Taylor (task-aware, requires labels)
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --pruning-rate 0.4 --ranking taylor --out-dir outputs/canidae_taylor

# A3 (label-free, refit-aligned OBS)
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --pruning-rate 0.4 --ranking obs --out-dir outputs/canidae_a3

# Taylor+A3 rank blend (lambda = 0.5)
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --pruning-rate 0.4 --ranking taylor --blend-with obs --blend-lambda 0.5 --out-dir outputs/canidae_blend
```

Each run writes its pruned checkpoint to `<out-dir>/edge.pth` and structural report to `<out-dir>/ofp_report.json`. To run the full NuWa pipeline including SKP mask learning (`derive`) or optional post-pruning fine-tuning (`--retrain`), see **[GUIDE.md](GUIDE.md)**.

### 3. Evaluate, profile, or run inference

```console
# Official AP-10K evaluation (inherits species and split from checkpoint)
python main.py evaluate --checkpoint outputs/canidae_taylor/edge.pth

# Measure MACs, parameters, and forward latency
python main.py profile --checkpoint outputs/canidae_taylor/edge.pth

# Predict and visualize poses on images or videos
python main.py predict-image --input path/to/dog.jpg --checkpoint outputs/canidae_taylor/edge.pth --out outputs/vis_dog.jpg
python main.py predict-video --input path/to/dog.mp4 --checkpoint outputs/canidae_taylor/edge.pth --out outputs/vis_dog.mp4
```

---

## Reproducing the Report Experiments

The controlled family-level comparison in the report shares identical calibration crops, attention SVD, per-block MLP widths, and FC2 refit across all four criteria via `nuwa.experiments.run_ranking_matrix`, followed by a single held-out test evaluation and paired bootstrap analysis.

### 1. Prepare family train/val and test splits (AP-10K split 1)

```console
python main.py prepare --species dog fox wolf
python main.py prepare --species antelope "argali sheep" bison buffalo cow sheep
python tools/make_species_test_split.py --species dog fox wolf
python tools/make_species_test_split.py --species antelope "argali sheep" bison buffalo cow sheep
```

### 2. Run the controlled 4-method compression comparison

```console
python -m nuwa.experiments.run_ranking_matrix --base-checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --variants activation taylor obs taylor_obs --out-dir outputs/final/canidae --evaluate
python -m nuwa.experiments.run_ranking_matrix --base-checkpoint checkpoints/split_base/ap10k.pth --species antelope "argali sheep" bison buffalo cow sheep --variants activation taylor obs taylor_obs --out-dir outputs/final/bovidae --evaluate
```

### 3. Evaluate on the held-out test split

```console
# Example for Canidae (repeat for Bovidae with its 6 species and outputs/final/bovidae)
python main.py evaluate --checkpoint checkpoints/split_base/ap10k.pth --species dog fox wolf --split test --out-dir outputs/final/canidae/evaluation_test/baseline
python main.py evaluate --checkpoint outputs/final/canidae/activation/edge.pth --species dog fox wolf --split test --out-dir outputs/final/canidae/evaluation_test/activation
python main.py evaluate --checkpoint outputs/final/canidae/taylor/edge.pth --species dog fox wolf --split test --out-dir outputs/final/canidae/evaluation_test/taylor
python main.py evaluate --checkpoint outputs/final/canidae/obs/edge.pth --species dog fox wolf --split test --out-dir outputs/final/canidae/evaluation_test/obs
python main.py evaluate --checkpoint outputs/final/canidae/taylor_obs/edge.pth --species dog fox wolf --split test --out-dir outputs/final/canidae/evaluation_test/taylor_obs
```

### 4. Statistical analysis, cost breakdown, and report figures

```console
# Tables 1–3: Official AP/AR, own-crop OKS, per-species AP, and paired bootstrap CIs (B = 20,000)
python tools/analyze_eval.py --gt data/ap-10k/annotations/species/dog__fox__wolf/ap10k-test-split1.json --models baseline=outputs/final/canidae/evaluation_test/baseline activation=outputs/final/canidae/evaluation_test/activation taylor=outputs/final/canidae/evaluation_test/taylor obs=outputs/final/canidae/evaluation_test/obs taylor_obs=outputs/final/canidae/evaluation_test/taylor_obs --reference activation

# Figure 2: Stage-level wall-clock compression cost
python tools/compression_cost.py outputs/final/canidae outputs/final/bovidae

# Figure 3: Per-keypoint OKS term relative to baseline
python tools/keypoint_similarity.py --family Canidae data/ap-10k/annotations/species/dog__fox__wolf/ap10k-test-split1.json outputs/final/canidae/evaluation_test --family Bovidae data/ap-10k/annotations/species/antelope__argali_sheep__bison__buffalo__cow__sheep/ap10k-test-split1.json outputs/final/bovidae/evaluation_test --out outputs/final/fig_keypoints

# Figure 4: Fixed-rule qualitative test examples
python tools/qualitative.py --family Canidae data/ap-10k/annotations/species/dog__fox__wolf/ap10k-test-split1.json outputs/final/canidae/evaluation_test --family Bovidae data/ap-10k/annotations/species/antelope__argali_sheep__bison__buffalo__cow__sheep/ap10k-test-split1.json outputs/final/bovidae/evaluation_test --cases recovered taylor --out outputs/final/fig_qualitative

# Figures 1–2: Plot final report summary figures
python tools/make_report_figures.py
```

---

## Repository Structure

```text
.
├── main.py                  # Unified CLI entry point (python main.py --help)
├── device_utils.py          # Shared CPU / CUDA device selection
├── configs/                 # Self-contained AP-10K ViTPose-B and ViTPose-S configs
├── nuwa/
│   ├── method/              # NuWa SKP/OFP pruning, A3 ranking (ranking.py), calibration
│   ├── model/               # Standalone ViT backbone (vit_backbone.py), checkpoints, ViT helpers
│   ├── engine/              # Official AP-10K evaluation, fine-tuning, photo/video inference
│   ├── data/ & dataset/     # AP-10K species subset preparation and data loaders
│   ├── experiments/         # Pose-loss Taylor scoring (taylor.py) and controlled matrix runner
│   ├── utils/               # MACs/latency profiling, comparison reports, I/O
│   └── tests/               # Core numerical, ranking, device, inference, and checkpoint tests
├── tools/                   # Test-split builder, paired bootstrap analysis, cost & figure scripts
├── SETUP.md                 # Environment, dataset, and checkpoint installation guide
└── GUIDE.md                 # Extended CLI usage (SKP derive, fine-tuning, photo/video inference)
```

### Running all unit tests

```console
python main.py self-test
python -m unittest discover -s nuwa/experiments/tests -t .
python -m unittest discover -s tools
```

---

## Acknowledgments

This project builds on **NuWa** (Wei et al., CVPR 2026), [ViTPose / ViTPose++](https://github.com/ViTAE-Transformer/ViTPose) (Xu et al., NeurIPS 2022 / TPAMI 2024), [AP-10K](https://github.com/AlexTheBad/AP-10K) (Yu et al., NeurIPS 2021), [MMPose](https://github.com/open-mmlab/mmpose), and the structured OBS formulation from [ZipLM](https://github.com/IST-DASLab/ZipLM) (Kurtić et al., NeurIPS 2023).
