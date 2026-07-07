# Urban Elements Re-ID Challenge 2026

This repository contains a PyTorch training and inference pipeline for the [Urban Elements Re-ID Challenge 2026](https://www.kaggle.com/competitions/urban-elements-re-id-challenge-2026).

## Project Structure

```text
.
├── train.py                         # main training entrypoint
├── update.py                        # test inference and Kaggle submission generation
├── local_val.py                     # local validation and checkpoint comparison
├── eda.py                           # dataset EDA and diagnostic plots
├── build_ocr_cache.py               # OCR cache for speed-limit post-processing
├── config/
│   ├── UrbanElementsReID_train.yml  # training configuration
│   └── UrbanElementsReID_test.yml   # inference/submission configuration
├── scripts/
│   ├── run.sh                       # minimal training wrapper
│   ├── infer.sh                     # inference wrapper with pipe-separated jobs
│   ├── setup/setup.sh               # creates the pat conda environment
│   ├── s3/pull_data.sh              # pulls data/checkpoints/weights from S3
│   └── validation/compare_checkpoints.sh  # local validation sweep runner
├── data/                            # datasets, dataloaders, transforms, samplers
├── model/                           # model construction and backbones
├── processor/                       # training and inference loops
├── loss/                            # loss functions
├── solver/                          # optimizers and schedulers
└── utils/                           # metrics, reranking, logging, post-processing
```

## Prerequisites

Before running the scripts, make sure you have:

- A Linux/macOS shell, WSL, Git Bash, or another Bash-compatible shell.
- Conda installed and available in your shell.
- An NVIDIA GPU with CUDA support for training/inference.

## Setup

Create the conda environment and install dependencies:

```bash
bash scripts/setup/setup.sh
conda activate pat
```

The repository expects the dataset and pretrained/checkpoint files to be available from the repo root. The common layout is:

```text
Urban2026/
models/
vit_large_patch16_224_augreg_in21k.pth
```

If configured for your S3 bucket, data can be pulled with:

```bash
conda activate pat
bash scripts/s3/pull_data.sh
```

## Utility Scripts

Use `eda.py` when you want to inspect the dataset composition before training or explain changes in the data distribution. It prints summary statistics and saves plots such as class balance, camera distribution, c004 coverage, and score progression.

```bash
python eda.py
```

Use `build_ocr_cache.py` before inference if you want to enable the speed-limit OCR filter. It scans traffic sign images, extracts speed numbers with EasyOCR, and writes a JSON cache consumed by `local_val.py` and `update.py`.

```bash
python build_ocr_cache.py
```

Use `scripts/validation/compare_checkpoints.sh` after training when you have multiple checkpoints or inference settings to compare locally. Edit the `JOBS` array in the script, then run it to produce a summary table and per-run logs under `models/local_val_logs/`.

```bash
bash scripts/validation/compare_checkpoints.sh
```

## Training

Run training from the repository root:

```bash
conda activate pat
bash scripts/run.sh
```

Checkpoints and logs are written under `models/model/` by default.

## Inference

Run the default inference job:

```bash
conda activate pat
bash scripts/infer.sh
```

Download the default/best checkpoint: [best_phase10new_ep25_uam_merged.pth](https://drive.google.com/file/d/1Ve81lwATf-sBVEjW_CpB1CbyVJQh03P-/view?usp=sharing)

Place it at:

```text
models/model/best_phase10new_ep25_uam_merged.pth
```

To pass all inference parameters explicitly:

```bash
bash scripts/infer.sh "models/model/best_phase10new_ep25_uam_merged.pth | best_phase10new_ep25_uam_merged_joint | 2 | caj | 320,192 | 320,192 | 3 | 30 | 5 | 0.10 | | | | | | | | | joint | | | | | | | "
```

Inference outputs are written to:

```text
models/submissions/<label>.txt
models/submissions/<label>_submission.csv
qf.npy
gf.npy
```
