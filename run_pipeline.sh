#!/usr/bin/env bash
# Rebuild everything from raw hands to figures. Run from the project root, with the environment active.
# Add SKIP_DOWNLOAD=1 if data/raw already exists. Takes about 15 to 30 minutes, plus the download.
set -euo pipefail
PYTHON="${PYTHON:-python}"

mkdir -p data/raw data/interim data/processed models results/tables results/figures results/predictions

if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
  "$PYTHON" -m src.download_data --sample all
fi

for sample in final pluribus; do
  "$PYTHON" -m src.parse_hands --sample "$sample"
  "$PYTHON" -m src.label_bluffs --sample "$sample"
  "$PYTHON" -m src.feature_engineering --sample "$sample"
done
"$PYTHON" -m src.split_data
"$PYTHON" -m src.data_validation --sample final
"$PYTHON" -m src.data_validation --sample pluribus
"$PYTHON" -m src.train_baselines
"$PYTHON" -m src.train_logistic
"$PYTHON" -m src.train_random_forest
"$PYTHON" -m src.train_neural_network
"$PYTHON" -m src.evaluate
"$PYTHON" -m src.label_control
"$PYTHON" -m src.check_shuffled_labels
"$PYTHON" -m src.run_experiments --stage validation
"$PYTHON" -m src.run_experiments --stage test --allow-rerun
"$PYTHON" -m src.make_figures
"$PYTHON" -m src.save_primary_model
"$PYTHON" -m pytest tests -q
