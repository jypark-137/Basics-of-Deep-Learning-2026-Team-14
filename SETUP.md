# Setup Guide

This guide walks you through setting up a fresh Python environment, downloading the AP-10K dataset and pretrained ViTPose-B weights, and running a quick verification on 64-bit Windows or Linux (x86-64).

Run all commands from the project root (the folder containing `main.py`). The commands below work in both PowerShell and Bash. If your environment is already configured, activate it and skip to [2. Verify the environment](#2-verify-the-environment).

---

## 1. Install Dependencies

NeuWa uses PyTorch 1.11 and MMPose 0.24.0 (`mmcv-full==1.4.8`). Use the pinned versions below for a clean installation, and choose **one** PyTorch/MMCV build: **CPU** or **NVIDIA GPU (CUDA 11.3)**.

| Component | Version |
| --- | --- |
| Python | 3.9 |
| PyTorch / torchvision | `1.11.0` / `0.12.0` |
| MMCV | `mmcv-full==1.4.8` |
| MMPose | `mmpose==0.24.0` *(installed via PyPI with `--no-deps`)* |
| NumPy / SciPy | `1.23.5` / `1.10.1` |
| timm / einops | `0.4.9` / `0.6.1` |

> **Note:** ViTPose's plain `ViT` backbone is registered automatically from [nuwa/model/vit_backbone.py](nuwa/model/vit_backbone.py), and self-contained AP-10K model configs live in `configs/`. `mmpose==0.24.0` requires MMCV 1.3.8–1.5.0; MMCV 2.x and MMPose 1.x use incompatible APIs.

### Option A: CPU installation

```console
conda create -n neuwa_cpu python=3.9 -y
conda activate neuwa_cpu
python -m pip install "pip==24.0" "setuptools==65.5.1" "wheel==0.43.0" "numpy==1.23.5" "opencv-python==4.8.1.78"
python -m pip install "torch==1.11.0+cpu" "torchvision==0.12.0+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install "mmcv-full==1.4.8" --only-binary=mmcv-full --find-links https://download.openmmlab.com/mmcv/dist/cpu/torch1.11.0/index.html
```

### Option B: NVIDIA GPU installation (CUDA 11.3)

First confirm that your GPU driver is accessible:

```console
nvidia-smi
```

*(If you are running on a shared GPU cluster, preserve the scheduler's `CUDA_VISIBLE_DEVICES` setting; the first visible device is addressed as `cuda:0`.)*

```console
conda create -n neuwa_gpu python=3.9 -y
conda activate neuwa_gpu
python -m pip install "pip==24.0" "setuptools==65.5.1" "wheel==0.43.0" "numpy==1.23.5" "opencv-python==4.8.1.78"
python -m pip install "torch==1.11.0+cu113" "torchvision==0.12.0+cu113" --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install "mmcv-full==1.4.8" --only-binary=mmcv-full --find-links https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
```

These commands use the official [PyTorch 1.11](https://pytorch.org/get-started/previous-versions/#v1110) and [MMCV 1.4.8](https://mmcv.readthedocs.io/en/v1.4.8/get_started/installation.html) prebuilt wheels. A compatible NVIDIA driver is required; a standalone CUDA toolkit (`nvcc`) is not needed.

### Shared dependencies

Run these commands in the environment you created above:

```console
python -m pip install "scipy==1.10.1" "Pillow==11.3.0" "matplotlib==3.9.4"
python -m pip install "timm==0.4.9" "einops==0.6.1" "xtcocotools==1.14.3" "json-tricks==3.17.3" "munkres==1.14.4"
python -m pip install "addict==2.4.0" "PyYAML==6.0.3" "yapf==0.43.0"
python -m pip check
python -m pip install --no-deps "mmpose==0.24.0"
```

`mmpose==0.24.0` is installed with `--no-deps` because all required runtime dependencies are already pinned above, while its optional legacy `chumpy` dependency is unused for 2D pose estimation and fails under modern pip build isolation. Keep only one MMCV distribution (`mmcv-full`) installed. Apex is not required.

---

## 2. Verify the Environment

Confirm that the packages, `mmpose`, and the registered `ViT` backbone load cleanly, then run the built-in self-test (no dataset or checkpoint required):

```console
python -c "import torch, mmcv, mmpose; from nuwa.model.vit_backbone import ensure_vit_backbone; print('torch:', torch.__version__); print('mmcv:', mmcv.__version__); print('mmpose:', mmpose.__version__); print('ViT registered:', ensure_vit_backbone())"
python main.py self-test
```

`self-test` should end with `Checks passed (...)`. Add `--verbose` for detailed test output.

If you installed the GPU build, also verify CUDA visibility:

```console
python -c "import torch; print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA is unavailable in this environment'"
```

Expect `CUDA runtime: 11.3` and `CUDA available: True`.

---

## 3. Download the Dataset and Checkpoint

Datasets and pretrained weights are excluded from Git. Place them in the following layout:

```text
project-root/
  main.py
  configs/                       # AP-10K ViTPose model configs
  nuwa/
  tools/
  checkpoints/
    split_base/
      ap10k.pth                  # Pretrained AP-10K ViTPose-B weights
  data/
    ap-10k/
      annotations/
        ap10k-train-split1.json
        ap10k-val-split1.json
        ap10k-test-split1.json   # Required for held-out test evaluation
      data/
        ...                      # AP-10K images matching annotation file_name paths
  outputs/                       # Created automatically by commands
```

### AP-10K Dataset

Download the images and official annotations from the [AP-10K repository](https://github.com/AlexTheBad/AP-10K#download), preserving the original IDs and splits. Split 1 is the default (matching the publicly released ViTPose++ weights). To use a different dataset path, pass `--data-root path/to/ap-10k` to `prepare` and subsequent commands.

### Pretrained ViTPose-B Checkpoint

Use `checkpoints/split_base/ap10k.pth` with the default [ViTPose-B AP-10K config](configs/ViTPose_base_ap10k_256x192.py) (768 embedding dim, 12 blocks, 12 heads, 17 keypoints).

If you downloaded the official multi-task **ViTPose++-B** checkpoint (`vitpose-plus-base.pth`) from the [ViTPose repository](https://github.com/ViTAE-Transformer/ViTPose), place it at `checkpoints/vitpose-plus-base.pth` and extract the AP-10K task weights:

```console
python tools/model_split.py --source checkpoints/vitpose-plus-base.pth --target checkpoints/split_base --tasks ap10k
```

This writes `checkpoints/split_base/ap10k.pth`. Omit `--tasks` to export all tasks.

---

## 4. Check Model Loading & Prepare a Species

```console
python main.py check-model
python main.py prepare --species dog
```

Commands automatically select CUDA when available and fall back to CPU otherwise. Pass `--device cpu` to force CPU execution or `--device cuda:0` to require a specific GPU.

`prepare` writes filtered train/validation annotations to `data/ap-10k/annotations/species/<slug>/` without duplicating images. Use `python main.py prepare --list` to list all available species.

---

## 5. Run a Quick Smoke Test

Verify the end-to-end pipeline with a short smoke test:

```console
python main.py derive --species dog --pruning-rate 0.1 --smoke-test --out-dir outputs/dog_smoke
```

This runs 10 mask updates, prunes with 2 training crops, verifies checkpoint reload equivalence, and skips AP evaluation. Smoke checkpoints verify execution only—not accuracy.

Once this succeeds, see **[README.md](README.md#quick-start)** to run the NeuWa pruning experiments and reproduce the report, or **[GUIDE.md](GUIDE.md)** for full CLI options, SKP derivation, fine-tuning, and photo/video inference.

---

## Troubleshooting

Add `--verbose` to any failing command for full diagnostic output.

| Issue | Suggested fix |
| --- | --- |
| Wrong Python environment | Run `python -c "import sys; print(sys.executable)"` and activate the intended conda environment. |
| CUDA unavailable | Check `nvidia-smi`, verify the `+cu113` PyTorch build, and preserve `CUDA_VISIBLE_DEVICES`. Use `--device cpu` to run on CPU. |
| No matching MMCV wheel | Ensure Python 3.9 on 64-bit Windows/Linux and use the wheel index matching your PyTorch build (`cpu` or `cu113`). |
| `mmcv._ext`, DLL, or symbol error | Confirm PyTorch 1.11 + `mmcv-full==1.4.8` compatibility and ensure only one MMCV package is installed. |
| NumPy ABI error in `xtcocotools` | Verify `numpy==1.23.5` and `xtcocotools==1.14.3` in the active environment. |
| Missing `libGL.so.1` or `libgthread-2.0.so.0` (Linux) | Install `libgl1` and `libglib2.0-0`, or replace `opencv-python` with `opencv-python-headless==4.8.1.78`. |
| Dataset or species subset not found | Check the `data/ap-10k/` layout, pass consistent `--data-root` values, and run `prepare` for the selected species and split. |
| Checkpoint shape or key mismatch | Pair each checkpoint with its matching `--config` (e.g., `configs/ViTPose_small_ap10k_256x192.py` for ViTPose-S). Export mask-only files via `main.py anchor` before loading them as models. |
| CUDA out of memory | Keep `--batch-size 1` (the default) and ensure no other processes occupy GPU memory. |
| Output directory already exists | Pass a new `--out-dir` for a fresh run, or add `--resume` to reuse verified completed stages. |
