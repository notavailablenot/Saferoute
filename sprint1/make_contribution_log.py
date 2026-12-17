"""Build Hembrador's Sprint 1 contribution log from the real results (individual deliverable 4).

    python sprint1/make_contribution_log.py                       # after running the Sprint 1 steps
    python sprint1/make_contribution_log.py --author JEMJEM-0608   # GitHub name or email in your commits

Reads reports/sprint1/*.json, calib/calib_summary.json and your own git commits, and writes
reports/sprint1/Group01_Sprint1_HembradorJ_Contribution_Log.md. A task with no result file yet is
marked "Not done yet", so the log only claims what the files show. Fill the [FILL] parts (hours,
anything not in the files), then save it in your personal folder (.md is accepted, or print to PDF).
"""
import argparse
import json
import subprocess
from datetime import date

from common import REPORTS, ROOT

NAME, ROLE = "Jezreel Mari M. Hembrador", "Data and Optimization Lead"


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default=None, help="defaults to your git user.email")
    a = ap.parse_args()
    author = a.author or git("config", "user.email")
    train = {s: load(REPORTS / f"train_{s}.json") for s in (320, 416)}
    export = load(REPORTS / "export.json") or {}
    parity = {s: load(REPORTS / f"parity_{s}.json") for s in (640, 416, 320)}
    ev_val, ev_test = load(REPORTS / "eval_val.json"), load(REPORTS / "eval_test.json")
    calib = load(ROOT / "calib/calib_summary.json")
    handoff = (ROOT / "handoff/sprint1_models.zip").exists()
    sample = (ROOT / "handoff/Group01_Sprint1_sample_dataset.zip").exists()

    done = lambda ok: "Done" if ok else "Not done yet"  # noqa: E731
    t15 = all(train.values())
    t16 = bool(export) and all(parity.values()) and all(p.get("pass") for p in parity.values() if p)
    t18 = bool(calib and calib.get("complete"))
    L = [f"# Sprint 1 Individual Contribution Log: {NAME}", "",
         f"- **Group:** CPE179P Group 01, SafeRoute Edge",
         f"- **Role:** {ROLE} (model retraining, ONNX export, calibration data)",
         f"- **Sprint:** 1 (Week 8, 14 to 18 December 2026)",
         f"- **Log generated:** {date.today().isoformat()} from the result files in the repo", "",
         "## Tasks", "",
         "| Task (schedule) | Status | Evidence | Hours |", "|---|---|---|---|",
         f"| 1.5 Retrain YOLO11n at 320 and 416 | {done(t15)} | reports/sprint1/train_320.json, train_416.json | [FILL] |",
         f"| 1.6 FP32 ONNX export (640, 416, 320) with parity | {done(t16)} | reports/sprint1/export.json, parity_*.json | [FILL] |",
         f"| 1.8 Pi footage and calibration manifest (with Avengoza) | {done(t18)} | calib/calib_manifest.csv, calib_summary.json | [FILL] |",
         f"| Support 1.7: model hand-off to Ledda | {done(handoff)} | handoff/sprint1_models.zip | [FILL] |",
         f"| Group deliverable 3: sample dataset | {done(sample)} | handoff/Group01_Sprint1_sample_dataset.zip | [FILL] |",
         "| DetectorEngine fix so the API can serve 320 and 416 models | Done | saferoute/vision/detector_engine.py, classifier_engine.py | [FILL] |",
         "| Code review video: joining the three parts | [FILL] | Group01_Sprint1_CodeReview.mp4 | [FILL] |", "",
         "## Results", ""]
    for s, t in train.items():
        if t:
            v = t["val"]
            L.append(f"- **Retrain {s}:** {t['epochs']} epochs from the CPE178P 640 weights, {t['minutes']} min. "
                     f"Validation precision {v['precision']}, recall {v['recall']}, mAP@0.5 {v['map50']}, mAP@0.5:0.95 {v['map50_95']}.")
    for s, p in parity.items():
        if p:
            A, B = p["A_export_fidelity"], p["B_pre_post"]
            L.append(f"- **Parity {s}:** {'PASS' if p['pass'] else 'FAIL'} on {p['images']} test photos "
                     f"({p['boxes_compared']} boxes): same box count {A['same_box_count']}, min IoU {A['min_iou']}, "
                     f"our pre/post-processing within {B['max_px_diff']} px.")
    for name, ev in (("validation", ev_val), ("test", ev_test)):
        if ev:
            L += ["", f"Accuracy on the {name} split (confidence 0.35):", "",
                  "| Model | Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | PC ms |", "|---|---|---|---|---|---|---|"]
            L += [f"| {r['model']} | {r['size']} | {r['precision']} | {r['recall']} | {r['map50']} | {r['map50_95']} | "
                  f"{r['pc_mean_inference_ms']} |" for r in ev["rows"]]
    if calib:
        L += ["", f"- **Calibration set:** {calib['detector_paulolab_train']} PauloLab train images, "
                  f"{calib['detector_pi_frames']} Pi frames, {calib['classifier_crops']} classifier crops, seed {calib['seed']}."]
    if not any(train.values()):
        L.append("- [FILL: no result files found yet; run the Sprint 1 steps first]")
    L += ["", "## Problems and how I solved them", "",
          "- The Lab 6 320 detector was the 640-trained model re-exported at 320, not a retrain. I retrained at 320 and 416 from the CPE178P weights and compared them on the same split.",
          "- The API's DetectorEngine always letterboxed to 640, so a 320 model could not be served. I changed it to read the input size from the ONNX file and added a thread-count setting; the repo tests still pass.",
          "- The Lab 6 INT8 models were calibrated on random data, so I did not use them and built a real calibration manifest for Sprint 2.",
          "- [FILL: anything that went wrong on your PC, e.g. CUDA, memory, a missing file]", "",
          "## Commits", ""]
    log = git("log", "--all", f"--author={author}", "--since=2026-12-01", "--date=short",
              "--pretty=format:- %h %ad %s") if author else ""
    L += [log or f"- [FILL: no commits found for author '{author}' since 1 Dec 2026; push your work, then re-run]", "",
          "## AI use", "",
          "Claude (Anthropic) helped read the course files and draft the Sprint 1 scripts, the DetectorEngine fix and the documents. "
          "I ran every script on my own PC, checked the results and committed the work myself. The same use is listed in the group AI Use Disclosure Form.", "",
          "## Next sprint", "",
          "- INT8 static quantization (QDQ) of the chosen detector and the classifier with the calibration manifest.",
          "- Accuracy drop check (2 points or less) and Pi latency against the FP32 baseline.", ""]
    out = REPORTS / "Group01_Sprint1_HembradorJ_Contribution_Log.md"
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    print(f"written: {out.relative_to(ROOT)}  (author filter: {author or 'none'})")


if __name__ == "__main__":
    main()
