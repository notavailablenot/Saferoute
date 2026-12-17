# SafeRoute Edge Sprint 1: model scripts (Hembrador, tasks 1.5, 1.6, 1.8)

These scripts do the retrain at 320 and 416, the FP32 ONNX exports, the parity checks, the
accuracy table, the hand-off zip for Ledda, the calibration manifest and the sample dataset.
They were tested end to end on a small sample dataset, so the commands below work as written.
Run everything in WSL, from the repo root, with the repo's venv active.

## 0. Put the files in the repo

```bash
cd ~/Saferoute
git checkout main && git pull
git checkout -b sprint1-models
unzip -o /mnt/c/Users/jezre/Downloads/SafeRoute_Sprint1_Package.zip -d /tmp/sr1
cp -r /tmp/sr1/SafeRoute_Sprint1_Package/sprint1 .
echo "handoff/" >> .gitignore
```

## 1. Patch the detector engine (needed for the 320 and 416 models)

The API builds `DetectorEngine` without an image size, so it always used 640. The patch makes it
read the size from the ONNX file and adds `SAFEROUTE_ORT_THREADS` (3 or 4 on the Pi).

```bash
git apply sprint1/detector_engine_img_size.patch
source .venv/bin/activate
uv pip install pytest onnxslim
python -m pytest -q          # expect: 22 passed, 1 skipped
```

## 2. Check the environment and data

```bash
python sprint1/00_check_env.py
```

Every line should say OK, with 705 / 147 / 159 images and `CUDA=yes`.

If the data is missing, rebuild it from the Roboflow export (same seed, same split as CPE178P):

```bash
python scripts/import_roboflow.py --src data/raw/ph_public_v0 --dst data/processed/signs_v0
```

## 3. Run the steps (or `bash sprint1/run_all.sh` for all of them)

| Step | Command | What you get |
|---|---|---|
| Retrain (1.5) | `python sprint1/10_retrain.py --device 0` | models/detector_yolo11n_320.pt and _416.pt, reports/sprint1/train_*.json |
| Export (1.6) | `python sprint1/20_export.py` | models/detector_yolo11n_640/416/320.onnx, reports/sprint1/export.json |
| Parity (1.6) | `python sprint1/30_parity.py` | reports/sprint1/parity_*.json, PASS when min IoU is 0.99 or more |
| Accuracy | `python sprint1/40_eval.py --split val` | the table that picks 320 or 416 |
| Hand-off | `python sprint1/50_handoff.py` | handoff/sprint1_models.zip, send this to Ledda |
| Sample data | `python sprint1/70_sample_dataset.py` | handoff/Group01_Sprint1_sample_dataset.zip |
| Calibration (1.8) | see below | calib/calib_manifest.csv |

To show what the retrain gained, also score the Lab 6 file (640 weights re-exported at 320):

```bash
cp /mnt/c/Users/jezre/Documents/CPE179P/lab6/saferoute/detector_yolo11n_320.onnx models/lab6_reexport_320.onnx
python sprint1/40_eval.py --split val --extra models/lab6_reexport_320.onnx:320
```

Run `--split test` only once, at the end, for the final numbers in the report.

## 4. Calibration manifest (after Avengoza records the Pi footage)

```bash
mkdir -p data/raw/pi_footage
scp <user>@saferoute-pi.local:~/saferoute/footage/drive_01.mp4 data/raw/pi_footage/
python scripts/extract_frames.py --video data/raw/pi_footage/drive_01.mp4 --out data/raw/pi_frames --interval 1.0
python sprint1/60_calib_manifest.py
```

Expect `"complete": true` with 200 train images, 100 Pi frames and 500 crops.

## 5. Commit and push (you do this)

```bash
git add sprint1 saferoute/vision models/detector_yolo11n_320.onnx models/detector_yolo11n_416.onnx \
        models/detector_yolo11n_320.pt models/detector_yolo11n_416.pt reports/sprint1 calib/calib_manifest.csv .gitignore
git commit -m "Sprint 1: retrain YOLO11n at 320 and 416, FP32 ONNX exports, parity, calibration manifest"
git push -u origin sprint1-models
```

Then open a pull request on GitHub so Avengoza (repo owner) can review and merge it.

## Notes
- The Lab 6 `detector_yolo11n_320.onnx` is the 640 model re-exported at 320, not a retrain. Use the new files.
- Do not use the Lab 6 `*_int8.onnx` files for accuracy: they were calibrated on random data. INT8 is Sprint 2.
- The 640 ONNX is the CPE178P file, copied unchanged, so its parity result (30/30) still holds.

## 6. Your individual deliverables

See docs/Group01_Sprint1_HembradorJ_Individual_Guide.docx for the full checklist.

```bash
bash sprint1/demo.sh --no-pause     # practice run
bash sprint1/demo.sh                # the real run, while you record the screen
bash sprint1/make_personal_folder.sh --author <your GitHub email>
```

The last command builds handoff/Group01_Sprint1_HembradorJ/ with your contribution log (filled from
your result files and commits), an environment report, and folders for the recording and screenshots.
