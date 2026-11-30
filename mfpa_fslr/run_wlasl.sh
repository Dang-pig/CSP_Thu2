#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")"

WLASL_RAW="/home/iec/disk2/cuongpd/dangheo/Datasign/paper/data/WLASL/raw"
DEVICE="${1:-cuda}"

# Preprocess WLASL and build the local train/validation/test protocol.
python_path="/home/iec/disk2/cuongpd/miniconda3/envs/dung36838/bin/python"
"$python_path" scripts/prepare_dataset.py \
  --config configs/train_wlasl_3w1s.yaml \
  --dataset-root "$WLASL_RAW" \
  --workers 4

configs=(
  configs/train_wlasl_3w1s.yaml
  configs/train_wlasl_3w3s.yaml
  configs/train_wlasl_5w1s.yaml
  configs/train_wlasl_5w5s.yaml
  configs/train_wlasl_7w1s.yaml
  configs/train_wlasl_7w5s.yaml
  configs/train_wlasl_10w1s.yaml
  configs/train_wlasl_10w5s.yaml
  configs/train_wlasl_20w1s.yaml
  configs/train_wlasl_20w5s.yaml
)

for config in "${configs[@]}"; do
  echo "===== Training $config ====="
  bash scripts/run_conda.sh train --config "$config" --device "$DEVICE"
done
