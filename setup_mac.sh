#!/bin/bash
# Yeni bir Mac'te (Apple Silicon) TimeDistill ortamını kurar ve ETTh1'i indirir.
# Gerekli: uv (brew install uv)
set -e
cd "$(dirname "$0")/candidates/TimeDistill"
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
mkdir -p dataset/ETT-small
curl -L -o dataset/ETT-small/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
curl -L -o dataset/ETT-small/ETTm1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv
echo "Hazır. Örnek: cd candidates/TimeDistill && ./td_run.sh 96"
