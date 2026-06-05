#!/bin/bash
# Run on the SEAS cluster after SSH-ing in.
# Assumes ~/xai-ids/.venv already exists with PyTorch installed.

set -e

cd ~/xai-ids
source .venv/bin/activate

mkdir -p data/raw data/processed
mkdir -p artifacts/models artifacts/predictions artifacts/xai artifacts/metrics

pip install numpy pandas pyarrow pyyaml scikit-learn xgboost imbalanced-learn
pip install shap lime
pip install joblib matplotlib seaborn tqdm

echo "Installed core packages:"
pip list | grep -E "torch|numpy|pandas|scikit|xgboost|shap|lime"
echo "Setup complete. Transfer project files from local next."
