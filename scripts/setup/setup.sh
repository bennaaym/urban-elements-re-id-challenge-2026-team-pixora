#!/bin/bash
# Install all dependencies for the PAT Re-ID codebase
# Usage: bash setup.sh

set -e  # exit on any error

echo "==> Creating conda environment 'pat' (Python 3.8)..."
conda create -n pat python=3.8 -y
eval "$(conda shell.bash hook)"
conda activate pat

echo "==> Installing PyTorch with CUDA 12.1 (RTX 4090 compatible)..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing project dependencies..."
pip install einops
pip install timm
pip install scikit-image
pip install opencv-python
pip install tensorboard
pip install yacs
pip install scipy
pip install matplotlib
pip install easyocr

echo "==> Verifying GPU availability..."
python -c "
import torch
print(f'PyTorch version : {torch.__version__}')
print(f'CUDA available  : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU             : {torch.cuda.get_device_name(0)}')
    print(f'VRAM            : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo "==> Setup complete. Activate with: conda activate pat"