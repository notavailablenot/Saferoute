#!/usr/bin/env bash
# Raspberry Pi 4 setup for SafeRoute Edge (schedule tasks 1.1 and 1.2, owner Avengoza).
# Run ON the Pi, after flashing Raspberry Pi OS (64-bit) with Raspberry Pi Imager:
#   bash setup_pi.sh            all steps
#   bash setup_pi.sh 3          start from step 3 (e.g. after the reboot in step 2)
# Each step prints what it did. Take a screenshot of each "OK" block for the report.
set -euo pipefail
START=${1:-1}
step() { echo; echo "===== STEP $1: $2 ====="; }
ok() { echo "OK  $*"; }

if [ "$START" -le 1 ]; then
  step 1 "Check this is the 64-bit OS on a Pi 4"
  cat /proc/device-tree/model; echo
  ARCH=$(uname -m); echo "uname -m: $ARCH"
  [ "$ARCH" = "aarch64" ] || { echo "Not 64-bit (aarch64). Re-flash with Raspberry Pi OS (64-bit)."; exit 1; }
  . /etc/os-release; echo "OS: $PRETTY_NAME"
  free -h | head -2; df -h / | tail -1
  ok "64-bit OS"
fi

if [ "$START" -le 2 ]; then
  step 2 "Update packages and firmware, set hostname saferoute-pi"
  sudo apt-get update
  sudo apt-get -y full-upgrade
  sudo apt-get install -y git curl ca-certificates python3-venv python3-picamera2 rpicam-apps htop
  sudo rpi-eeprom-update || true          # shows the bootloader version; -a applies an update
  if [ "$(hostname)" != "saferoute-pi" ]; then
    sudo hostnamectl set-hostname saferoute-pi
    sudo sed -i "s/127.0.1.1.*/127.0.1.1\tsaferoute-pi/" /etc/hosts
    echo "Hostname changed. Reboot now (sudo reboot), then run: bash setup_pi.sh 3"
    exit 0
  fi
  ok "packages updated, hostname $(hostname)"
fi

if [ "$START" -le 3 ]; then
  step 3 "SSH with keys"
  sudo systemctl enable --now ssh
  mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
  echo "On EACH laptop (Hembrador, Avengoza, Ledda) run:  ssh-copy-id $(whoami)@saferoute-pi.local"
  echo "Then test:  ssh $(whoami)@saferoute-pi.local hostname"
  echo "Keys currently allowed: $(grep -c . ~/.ssh/authorized_keys || true)"
  echo "IP address: $(hostname -I)"
  ok "ssh service running"
fi

if [ "$START" -le 4 ]; then
  step 4 "Install uv (Python package manager)"
  if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  uv --version
  ok "uv installed"
fi

if [ "$START" -le 5 ]; then
  step 5 "Install Docker Engine and the Compose plugin (Docker's own Debian repository)"
  if ! command -v docker >/dev/null; then
    . /etc/os-release
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $VERSION_CODENAME stable" \
      | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    sudo usermod -aG docker "$USER"
    echo "Added $USER to the docker group. Log out and back in (or reboot), then run: bash setup_pi.sh 6"
    exit 0
  fi
  docker --version; docker compose version
  ok "docker installed"
fi

if [ "$START" -le 6 ]; then
  step 6 "arm64 Docker smoke test"
  docker run --rm hello-world | head -3
  docker run --rm python:3.12-slim python -c "import platform; print('container arch:', platform.machine())"
  ok "docker runs arm64 images"
fi

if [ "$START" -le 7 ]; then
  step 7 "Python env with ONNX Runtime, then load a model"
  export PATH="$HOME/.local/bin:$PATH"
  mkdir -p ~/saferoute && cd ~/saferoute
  # --system-site-packages lets this venv see python3-picamera2 from apt
  [ -d .venv ] || uv venv --python /usr/bin/python3 --system-site-packages .venv
  uv pip install --python .venv/bin/python onnxruntime numpy opencv-python-headless httpx
  .venv/bin/python - <<'PY'
import glob, platform, time
import numpy as np, onnxruntime as ort
print("python", platform.python_version(), "| onnxruntime", ort.__version__, "|", ort.get_available_providers())
models = sorted(glob.glob("models/*.onnx"))
if not models:
    print("No models yet in ~/saferoute/models. Copy sprint1_models/* there, then re-run step 7.")
for m in models:
    s = ort.InferenceSession(m, providers=["CPUExecutionProvider"])
    i = s.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in i.shape]
    x = np.random.rand(*shape).astype(np.float32)
    t = time.perf_counter(); y = s.run(None, {i.name: x})[0]
    print(f"OK  {m}: input {i.shape} -> output {list(y.shape)} in {(time.perf_counter()-t)*1000:.1f} ms")
PY
  ok "ONNX Runtime validated"
fi
echo; echo "All steps done. Next: bash camera_test.sh"
