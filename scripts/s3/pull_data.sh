#!/bin/bash
# Usage: bash pull_data.sh s3://your-bucket/path/
# Example: bash pull_data.sh s3://my-reid-bucket/dl1-challenge/

set -e

S3_BASE=${1:-"s3://bennaaym-dl1-challenge"}

echo "==> Installing AWS CLI if not present..."
if ! command -v aws &> /dev/null; then
    pip install awscli -q
fi

echo "==> Pulling Urban2026 dataset from ${S3_BASE}/Urban2026/ ..."
aws s3 sync "${S3_BASE}/data/Urban2026/" ./Urban2026/

echo "==> Pulling model checkpoints from ${S3_BASE}/models/ ..."
aws s3 sync "${S3_BASE}/models/" ./models/


echo "==> Pulling pretrained ViT-L weights ..."
wget https://huggingface.co/timm/vit_large_patch16_224.augreg_in21k/resolve/main/pytorch_model.bin \
     -O vit_large_patch16_224_augreg_in21k.pth

echo "==> Done. Contents:"
echo "  Urban2026/: $(find Urban2026 -name '*.jpg' | wc -l) images"
echo "  models/:    $(find models -name '*.pth' | wc -l) checkpoints"