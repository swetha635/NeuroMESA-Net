#!/usr/bin/env bash
# Full experimental pipeline (after scripts/prepare_cohorts.py has written data/manifests/).
set -euo pipefail
CONFIG=${1:-configs/default.yaml}

python scripts/make_folds.py            --config "$CONFIG"
python scripts/train_cv.py              --config "$CONFIG" --monitor
python scripts/run_baselines.py         --config "$CONFIG"
python scripts/run_ablations.py         --config "$CONFIG"
python scripts/run_shortcut_control.py  --config "$CONFIG"
python scripts/run_confounding.py       --config "$CONFIG"
python scripts/run_significance.py      --config "$CONFIG"
python scripts/train_full.py            --config "$CONFIG"
python scripts/evaluate_external.py     --model-dir outputs/final_model --external data/manifests/external_OASIS3.csv
python scripts/run_explanations.py      --config "$CONFIG" --run outputs/runs/main
python scripts/benchmark_speed.py       --config "$CONFIG"
