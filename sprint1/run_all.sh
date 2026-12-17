#!/usr/bin/env bash
# SafeRoute Sprint 1 model pipeline. Run from the repo root (~/Saferoute) with the venv active:
#   bash sprint1/run_all.sh
# Each step can also be run on its own; see the top of each script.
set -euo pipefail
python sprint1/00_check_env.py
python sprint1/10_retrain.py                 # 320 and 416, about 40 epochs each on the RTX 4060
python sprint1/20_export.py                  # FP32 ONNX 640 / 416 / 320, opset 17
python sprint1/30_parity.py                  # 30 test images per size, pass = min IoU >= 0.99
python sprint1/40_eval.py --split val        # pick 320 or 416 from this table
python sprint1/50_handoff.py                 # handoff/sprint1_models.zip for Ledda
python sprint1/70_sample_dataset.py          # handoff/Group01_Sprint1_sample_dataset.zip (group deliverable 3)
echo "Done. Run sprint1/60_calib_manifest.py after the Pi footage (task 1.8) is in data/raw/pi_frames."
