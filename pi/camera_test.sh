#!/usr/bin/env bash
# Camera Module 3 test (schedule task 1.4, owner Avengoza). Run ON the Pi.
# Saves test images in ~/saferoute/camera_test/ for the report.
set -euo pipefail
OUT=~/saferoute/camera_test; mkdir -p "$OUT"; cd "$OUT"
echo "== cameras found =="; rpicam-hello --list-cameras
echo "== 5 s preview (shows on an attached screen; over SSH it just runs) =="; rpicam-hello -t 5000 || true
echo "== still image =="; rpicam-still -t 2000 --width 1920 --height 1080 -o still_1080p.jpg && ls -l still_1080p.jpg
echo "== autofocus still (Camera Module 3 has autofocus) =="; rpicam-still -t 2000 --autofocus-mode auto -o still_af.jpg || true
echo "== 10 s test clip 1280x720 30 fps =="; rpicam-vid -t 10000 --width 1280 --height 720 --framerate 30 --codec libav -o clip_10s.mp4 && ls -l clip_10s.mp4
echo "== Picamera2 from Python =="
~/saferoute/.venv/bin/python - <<'PY'
import time
from picamera2 import Picamera2
cam = Picamera2()
cam.configure(cam.create_video_configuration(main={"size": (1280, 720), "format": "RGB888"}))
cam.start(); time.sleep(1)
t = time.perf_counter(); n = 0
while time.perf_counter() - t < 5:
    f = cam.capture_array(); n += 1
cam.stop()
print(f"Picamera2 OK: frame {f.shape}, {n / 5:.1f} FPS captured over 5 s")
PY
echo "Done. Files in $OUT"
