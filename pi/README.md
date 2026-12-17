# SafeRoute Edge Sprint 1: Raspberry Pi scripts (Avengoza and Ledda)

Copy this pi/ folder to the Pi as ~/saferoute/pi. Run everything on the Pi over SSH unless it says "on your laptop".
Take a screenshot of each step's output; the report's Hardware Setup and Validation sections need them.

## Avengoza: tasks 1.1 to 1.4

1. Flash **Raspberry Pi OS (64-bit)** with Raspberry Pi Imager. In its settings, set the user, Wi-Fi and "Enable SSH".
2. Copy the folder and run the setup in steps (it stops twice and tells you to reboot or log out):
   ```bash
   scp -r pi <user>@raspberrypi.local:~/saferoute/       # on your laptop, first time only
   ssh <user>@raspberrypi.local
   cd ~/saferoute/pi && bash setup_pi.sh                 # steps 1-2, then: sudo reboot
   ssh <user>@saferoute-pi.local
   cd ~/saferoute/pi && bash setup_pi.sh 3               # steps 3-5, then log out and back in
   cd ~/saferoute/pi && bash setup_pi.sh 6               # Docker smoke test and ONNX Runtime check
   ```
3. Heatsink and fan (1.3): fit them, then log 5 minutes at idle. If you have a USB power meter, note its reading too.
   ```bash
   bash soc_log.sh idle 300
   ```
4. Camera (1.4): `bash camera_test.sh`. Then the capture client against the API (after step 6 below is running):
   ```bash
   ~/saferoute/.venv/bin/python capture_client.py --source picam --url http://127.0.0.1:8000 --seconds 30
   ```
5. Footage (1.8, with Hembrador): `bash record_footage.sh 01` records 10 minutes. Send the file to Hembrador.

## Ledda: tasks 1.7 and 1.9

6. Put the models on the Pi. Unzip `sprint1_models.zip` from Hembrador into ~/saferoute/models, then check them:
   ```bash
   cd ~/saferoute && unzip sprint1_models.zip && mv sprint1_models models
   cd models && sha256sum *.onnx            # must match manifest.json
   cd ~/saferoute/pi && bash setup_pi.sh 7  # loads every model once
   ```
7. In-process FP32 baselines (1.9): every model, 3 vs 4 threads, 20 warm-up + 200 timed. Keep a second SSH window running `bash soc_log.sh bench 0`.
   ```bash
   ~/saferoute/.venv/bin/python bench_onnx_pi.py --models ~/saferoute/models --images "~/saferoute/models/sample/*.jpg"
   ```
8. API on the Pi with Docker (needs the patched repo from Hembrador's branch):
   ```bash
   cd ~ && git clone https://github.com/notavailablenot/Saferoute.git && cd Saferoute
   git checkout sprint1-models
   cp ~/saferoute/models/detector_yolo11n_320.onnx ~/saferoute/models/detector_yolo11n_416.onnx models/
   cp ~/saferoute/pi/docker-compose.pi.yml .
   DET=detector_yolo11n_320.onnx THREADS=4 docker compose -f docker-compose.yml -f docker-compose.pi.yml up -d --build
   docker compose ps                          # wait for "healthy"
   curl -s http://127.0.0.1:8000/health       # screenshot this
   docker image ls saferoute-api              # image size, target 300 MB or less
   ```
9. Client benchmark (1.7), **on your laptop**, from the repo with its venv, on the same Wi-Fi as the Pi:
   ```bash
   python scripts/benchmark.py api --url http://saferoute-pi.local:8001 --warmup 20 --n 200 \
          --images "path/to/sprint1_models/sample/*.jpg" --tag pi_320_t4
   ```
   While it runs, on the Pi: `bash soc_log.sh api_320_t4 0 saferoute-api` (logs container memory).
   Repeat with `THREADS=3` (tag `pi_320_t3`) and with `DET=detector_yolo11n_416.onnx` (tag `pi_416_t4`).
   Restart the container between runs: `docker compose -f docker-compose.yml -f docker-compose.pi.yml up -d`.
10. Make the FP32 baseline table (the Sprint 1 exit gate), **on your laptop**:
    ```bash
    scp <user>@saferoute-pi.local:~/saferoute/pi/results/onnx_fp32_saferoute-pi.json reports/
    python path/to/pi/bench_summary.py reports/onnx_fp32_saferoute-pi.json reports/benchmark_api_pi_*.json
    ```
    Paste the tables into the report's Benchmarks section.

## Targets (from the proposal)
Mean 100 ms or less, P95 150 ms or less, 10 FPS or more, container memory 512 MB or less, image 300 MB or less.
`throttled=0x0` in the logs means no under-voltage or throttling.
