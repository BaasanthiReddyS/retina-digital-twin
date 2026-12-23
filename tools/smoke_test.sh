#!/usr/bin/env bash
# End-to-end run on fake data (CPU). Checks that every phase executes; the numbers are meaningless.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:-smoke}
python tools/make_synthetic_data.py --out "$D"
IO=(--olives "$D/OLIVES" --labels "$D/labels" --work "$D/outputs")
python scripts/phase0_audit.py "${IO[@]}"
python scripts/phase1_segmentation.py "${IO[@]}" --duke "$D/duke" --encoder resnet18 --no-pretrained \
    --train-steps 120 --ft-steps 20 --n-pseudo 120 --batch 4 --crop-w 128 --workers 0
python scripts/phase2_biomarkers.py "${IO[@]}"
python scripts/phase3_train.py "${IO[@]}" --epochs 15 --ensemble 2
python scripts/phase3b_evaluate.py "${IO[@]}" --epochs 8 --ensemble 1
python scripts/phase4_simulate.py "${IO[@]}" --video-every 13
