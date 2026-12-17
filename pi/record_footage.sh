#!/usr/bin/env bash
# Record the ~10 minute Pi footage for the calibration set (schedule task 1.8, owners Hembrador and Avengoza).
#   bash record_footage.sh 01        -> ~/saferoute/footage/drive_01.mp4 (10 min, 1280x720, 30 fps)
#   bash record_footage.sh 02 300    -> 5 minutes
# Mount the camera where it will sit in the car, facing the road. Passenger holds or mounts it; the driver only drives.
set -euo pipefail
ID=${1:-01}; SECS=${2:-600}
OUT=~/saferoute/footage; mkdir -p "$OUT"
FILE="$OUT/drive_${ID}.mp4"
echo "Recording $SECS s to $FILE (starts in 3 s)"; sleep 3
rpicam-vid -t $((SECS * 1000)) --width 1280 --height 720 --framerate 30 --autofocus-mode continuous \
  --codec libav -o "$FILE" -n
ls -lh "$FILE"
echo "Copy to the PC:  scp $(whoami)@saferoute-pi.local:$FILE ~/Saferoute/data/raw/pi_footage/"
