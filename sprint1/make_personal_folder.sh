#!/usr/bin/env bash
# Builds Hembrador's personal Sprint 1 folder (individual deliverables) from the repo root:
#   bash sprint1/make_personal_folder.sh
# Output: handoff/Group01_Sprint1_HembradorJ/ with the contribution log, an environment report and
# empty folders for the recording and screenshots. Drop your files in, then upload the folder to Drive.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=handoff/Group01_Sprint1_HembradorJ
mkdir -p "$OUT/01_desktop_recording" "$OUT/02_environment_screenshots" "$OUT/03_github_screenshots"
python sprint1/make_contribution_log.py "$@" && cp reports/sprint1/Group01_Sprint1_HembradorJ_Contribution_Log.md "$OUT/"
{
  echo "# Environment report, $(date '+%Y-%m-%d %H:%M')"
  echo "## System"; uname -a; (lsb_release -ds 2>/dev/null || head -1 /etc/os-release)
  echo "## Python and uv"; echo "venv: ${VIRTUAL_ENV:-none}"; python --version; uv --version 2>/dev/null
  echo "## GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null || echo "no GPU visible"
  echo "## Installed packages"; uv pip list 2>/dev/null || pip list
  echo "## Repo"; git remote -v | head -1; echo "branch: $(git branch --show-current)"; git log --oneline -10
  echo "## Sprint 1 result files"; ls -l reports/sprint1/ models/detector_yolo11n_*.onnx 2>/dev/null
} > "$OUT/environment_report.txt" 2>&1
cat > "$OUT/README.txt" <<'TXT'
Put these in before uploading:
01_desktop_recording/      Group01_Sprint1_HembradorJ_Recording.mp4 (made with sprint1/demo.sh)
02_environment_screenshots/ 01_vscode_repo.png, 02_uv_pip_list.png, 03_nvidia_smi.png, 04_reports_folder.png
03_github_screenshots/     01_commits_list.png, 02_commit_detail.png, 03_contributors_graph.png
Then open Group01_Sprint1_HembradorJ_Contribution_Log.md and replace every [FILL].
Delete this README.txt before submitting.
TXT
echo "Personal folder ready: $OUT"; ls -R "$OUT"
