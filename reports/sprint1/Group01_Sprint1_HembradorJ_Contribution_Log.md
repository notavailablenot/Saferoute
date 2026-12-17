# Sprint 1 Individual Contribution Log: Jezreel Mari M. Hembrador

- **Group:** CPE179P Group 01, SafeRoute Edge
- **Role:** Data and Optimization Lead (model retraining, ONNX export, calibration data)
- **Sprint:** 1 (Week 8, 14 to 18 December 2026)
- **Log generated:** 2026-12-17 from the result files in the repo

## Tasks

| Task (schedule) | Status | Evidence | Hours |
|---|---|---|---|
| 1.5 Retrain YOLO11n at 320 and 416 | Done | reports/sprint1/train_320.json, train_416.json | ~3 |
| 1.6 FP32 ONNX export (640, 416, 320) with parity | Done | reports/sprint1/export.json, parity_*.json | ~3 |
| 1.8 Pi footage and calibration manifest (with Avengoza) | Not done yet | calib/calib_manifest.csv, calib_summary.json | ~1.5 |
| Support 1.7: model hand-off to Ledda | Done | handoff/sprint1_models.zip | ~1 |
| Group deliverable 3: sample dataset | Done | handoff/Group01_Sprint1_sample_dataset.zip | ~1.5 |
| DetectorEngine fix so the API can serve 320 and 416 models | Done | saferoute/vision/detector_engine.py, classifier_engine.py | ~2.5 |
| Raspberry Pi scripts added to the repo (pi/) | Done | pi/ | ~0.5 |
| Code review video: joining the three parts | [FILL] | Group01_Sprint1_CodeReview.mp4 | [FILL] |

## Results

- **Retrain 320:** 40 epochs from the CPE178P 640 weights, 4.1 min. Validation precision 0.9131, recall 0.8085, mAP@0.5 0.8937, mAP@0.5:0.95 0.7462.
- **Retrain 416:** up to 40 epochs from the CPE178P 640 weights; early stopping (patience 15) ended it after 16 epochs, best weights from epoch 1, 1.7 min. Validation precision 0.8676, recall 0.8641, mAP@0.5 0.892, mAP@0.5:0.95 0.7129.
- Parity measured with ONNX Runtime on the CPU for all three sizes (see reports/sprint1/parity_notes.md; an earlier GPU run gave 640 a min IoU of 0.970 on one box).
- **Parity 640:** PASS on 30 test photos (38 boxes): same box count 30/30, min IoU 1.0, our pre/post-processing within 0.05 px.
- **Parity 416:** PASS on 30 test photos (42 boxes): same box count 30/30, min IoU 1.0, our pre/post-processing within 0.05 px.
- **Parity 320:** PASS on 30 test photos (38 boxes): same box count 30/30, min IoU 1.0, our pre/post-processing within 0.05 px.

Accuracy on the validation split (confidence 0.35):

| Model | Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | PC ms |
|---|---|---|---|---|---|---|
| detector_yolo11n_640.onnx | 640 | 0.8736 | 0.8736 | 0.9422 | 0.8037 | 104.96 |
| detector_yolo11n_416.onnx | 416 | 0.7277 | 0.8956 | 0.8947 | 0.7249 | 38.47 |
| detector_yolo11n_320.onnx | 320 | 0.8191 | 0.8462 | 0.8942 | 0.7463 | 18.49 |
| lab6_reexport_320.onnx | 320 | 0.8882 | 0.7857 | 0.8761 | 0.7084 | 26.58 |

Accuracy on the test split (159 images, 185 signs, confidence 0.35, ONNX Runtime on the CPU):

| Model | Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | PC ms |
|---|---|---|---|---|---|---|
| detector_yolo11n_640.onnx | 640 | 0.822 | 0.8486 | 0.8924 | 0.7719 | 37.26 |
| detector_yolo11n_416.onnx | 416 | 0.7162 | 0.8595 | 0.8488 | 0.694 | 15.08 |
| detector_yolo11n_320.onnx | 320 | 0.8154 | 0.8595 | 0.8891 | 0.7424 | 9.79 |

The test split was held out and run once, at the end, after the validation results above.

- **Calibration set:** 200 PauloLab train images, 0 Pi frames, 500 classifier crops, seed 42.

## Problems and how I solved them

- The Lab 6 320 detector was the 640-trained model re-exported at 320, not a retrain. I retrained at 320 and 416 from the CPE178P weights and compared them on the same split.
- The API's DetectorEngine always letterboxed to 640, so a 320 model could not be served. I changed it to read the input size from the ONNX file and added a thread-count setting; the repo tests still pass.
- The Lab 6 INT8 models were calibrated on random data, so I did not use them and built a real calibration manifest for Sprint 2.
- The first parity run used the GPU provider and 640 failed on one small box (IoU 0.970). I re-ran it on the CPU, which is what the Pi uses, and all three sizes passed.

## Commits

- 3f54e52 2026-12-18 Fix docs: 12 classes, and 23 passed as the expected test result
- 001637b 2026-12-18 Add Sprint 1 test-split evaluation (CPU)
- fa24917 2026-12-18 Add Raspberry Pi scripts from the Sprint 1 package
- a40bc1f 2026-12-17 Add retrained YOLO11n detectors at 320 and 416 (FP32 ONNX and weights)
- bc18ccc 2026-12-17 Add Sprint 1 contribution log (Hembrador)
- 78c1f58 2026-12-17 Add Sprint 1 results and partial calibration manifest
- 862a5e3 2026-12-17 Add Sprint 1 model scripts (tasks 1.5, 1.6, 1.8)
- 50ed3ab 2026-12-17 Read detector input size from the ONNX file; add SAFEROUTE_ORT_THREADS

## AI use

Claude (Anthropic) helped read the course files and draft the Sprint 1 scripts, the DetectorEngine fix and the documents. Claude Code ran the retrain, export, parity, eval and commits on my PC at my request. The same use is listed in the group AI Use Disclosure Form.

## Next sprint

- INT8 static quantization (QDQ) of the chosen detector and the classifier with the calibration manifest.
- Accuracy drop check (2 points or less) and Pi latency against the FP32 baseline.
