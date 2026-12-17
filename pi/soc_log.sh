#!/usr/bin/env bash
# Log Pi temperature, ARM clock, throttle flags and memory once a second (tasks 1.3 and 1.9).
#   bash soc_log.sh idle 300                 # 5 min idle log -> results/soc_idle.csv
#   bash soc_log.sh bench 0 saferoute-api    # until Ctrl+C, also logs that container's memory
#   bash soc_log.sh native 0 uvicorn         # or the memory of a native process matching "uvicorn"
# throttled=0x0 means no under-voltage and no throttling. Anything else: note it in the report.
set -uo pipefail
TAG=${1:-idle}; SECS=${2:-300}; TARGET=${3:-}
mkdir -p results; OUT="results/soc_${TAG}.csv"
echo "time,temp_c,arm_mhz,throttled,sys_mem_used_mb,target_mem_mb" > "$OUT"
echo "logging to $OUT (Ctrl+C to stop)"
i=0
while [ "$SECS" -eq 0 ] || [ "$i" -lt "$SECS" ]; do
  T=$(vcgencmd measure_temp | sed -E "s/temp=([0-9.]+).*/\1/")
  C=$(( $(vcgencmd measure_clock arm | cut -d= -f2) / 1000000 ))
  H=$(vcgencmd get_throttled | cut -d= -f2)
  M=$(free -m | awk '/Mem:/ {print $3}')
  R=""
  if [ -n "$TARGET" ]; then
    if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$TARGET"; then
      R=$(docker stats --no-stream --format '{{.MemUsage}}' "$TARGET" | awk '{print $1}')
    else
      P=$(pgrep -f "$TARGET" | head -1)
      [ -n "$P" ] && R=$(( $(ps -o rss= -p "$P") / 1024 ))
    fi
  fi
  echo "$(date +%H:%M:%S),$T,$C,$H,$M,$R" | tee -a "$OUT"
  sleep 1; i=$((i + 1))
done
