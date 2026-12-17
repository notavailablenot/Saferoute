#!/usr/bin/env bash
# Guided run for Hembrador's Sprint 1 desktop recording (individual deliverable 1).
# Start the screen recording first, then in WSL type these two lines yourself (so the activation is on camera):
#   cd ~/Saferoute && source .venv/bin/activate
#   bash sprint1/demo.sh
# Each part prints a heading and the command, waits for Enter, then runs it. Talk over it as you go.
# Run the retrain (10_retrain.py) BEFORE recording: it takes a while. Part 3 shows its results.
# Options:  --no-pause   run straight through (for a practice run)
set -uo pipefail
PAUSE=1; [ "${1:-}" = "--no-pause" ] && PAUSE=0
cd "$(dirname "$0")/.."
B=$'\e[1;36m'; Y=$'\e[1;33m'; N=$'\e[0m'
part() { echo; echo "${B}==== $1 ====${N}"; }
run() { echo "${Y}\$ $*${N}"; [ $PAUSE = 1 ] && read -rp "(Enter to run)" _; eval "$@"; }

part "1. Environment: WSL, uv and the project venv"
run 'uname -a; lsb_release -ds 2>/dev/null || cat /etc/os-release | head -1'
run 'echo "venv: $VIRTUAL_ENV"; which python; python --version; uv --version'
run 'uv pip list 2>/dev/null | grep -iE "^(ultralytics|torch|onnx|onnxruntime|onnxslim|fastapi|opencv)" '
run 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null || echo "no GPU visible"'
run 'git branch --show-current; git log --oneline -5'

part "2. Data and models check"
run 'python sprint1/00_check_env.py'

part "3. Retrain results at 320 and 416 (task 1.5, run before recording)"
run 'for f in reports/sprint1/train_*.json; do echo "--- $f"; python -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if k not in (\"base_sha256\",\"out_sha256\")})" "$f"; done'
run 'ls -lh models/detector_yolo11n_*.pt'

part "4. FP32 ONNX export, 640 / 416 / 320 (task 1.6)"
run 'python sprint1/20_export.py 2>&1 | grep -E "^\[|written|ERROR|Error"'

part "5. Parity checks: PyTorch vs ONNX Runtime, 30 test photos each (task 1.6)"
run 'python sprint1/30_parity.py 2>&1 | grep -E "^\[|summary|written"'

part "6. Accuracy on the validation split: which size to keep"
run 'python sprint1/40_eval.py --split val 2>&1 | grep -vE "done in"'

part "7. Testing and debugging: the API with the 320 model"
echo "Before the patch, DetectorEngine always used 640, so a 320 model failed inside the API."
run 'git diff --stat main -- saferoute/vision 2>/dev/null || git diff --stat -- saferoute/vision'
run 'python -m pytest -q 2>&1 | tail -2'
run 'SAFEROUTE_DET_MODEL=models/detector_yolo11n_320.onnx SAFEROUTE_ORT_THREADS=4 SAFEROUTE_DB_URL=sqlite:////tmp/sr_demo.db uvicorn saferoute.api.main:app --port 8010 > /tmp/sr_demo_api.log 2>&1 & echo $! > /tmp/sr_demo_api.pid; sleep 6'
run 'curl -s http://127.0.0.1:8010/health | python -m json.tool | grep -E "status|detector_path|detector_provider"'
run 'IMG=$(ls data/processed/signs_v0/images/test/* | head -1); curl -s -F "file=@$IMG" http://127.0.0.1:8010/detect/image | python -c "import json,sys; d=json.load(sys.stdin); print(len(d[\"detections\"]), \"detections\", d[\"timings\"])"'
run 'kill $(cat /tmp/sr_demo_api.pid) && echo "API stopped"'

part "8. Hand-off for Ledda and the calibration manifest"
run 'python sprint1/50_handoff.py'
run 'python sprint1/60_calib_manifest.py 2>&1 | tail -4'
echo; echo "${B}Done. Stop the recording.${N}"
