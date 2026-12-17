"""Step 4: accuracy of each FP32 ONNX detector, so the group can pick 320 or 416 for Sprint 2.

    python sprint1/40_eval.py                      # validation split (use this while deciding)
    python sprint1/40_eval.py --split test         # held-out test split: run ONCE, at the end
    python sprint1/40_eval.py --extra models/detector_yolo11n_320_reexport.onnx:320

Uses the repo's own DetectorEngine and detection_report (same metric code as CPE178P's
evaluate.py), conf 0.001 for mAP and the operating confidence 0.35 for P / R / F1.
--extra adds any other ONNX at a given size, e.g. the Lab 6 re-export of the 640-trained
weights at 320, to show what the retrain gained.
Output: reports/sprint1/eval_<split>.json and a table.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from common import DATA, ROOT, det_onnx, images, save_json, sha256


def yolo_gt(label: Path, w: int, h: int) -> np.ndarray:
    rows = []
    if label.exists():
        for line in label.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                _, cx, cy, bw, bh = map(float, p[:5])
                rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(rows, float).reshape(-1, 4)


def evaluate(path: Path, size: int, split: str, op_conf: float) -> dict:
    from saferoute.evaluation.metrics import detection_report
    from saferoute.vision.detector_engine import DetectorEngine

    det = DetectorEngine(path, conf=0.001, iou=0.7, img_size=size, max_det=300)
    preds, gts, ms = [], [], []
    for p in images(split):
        img = cv2.imread(str(p))
        dets, t = det.detect(img)
        ms.append(t)
        preds.append((np.array([d["box"] for d in dets], float).reshape(-1, 4),
                      np.array([d["det_conf"] for d in dets], float)))
        gts.append(yolo_gt(DATA / "labels" / split / (p.stem + ".txt"), img.shape[1], img.shape[0]))
    rep = detection_report(preds, gts, op_conf=op_conf)
    rep.update(model=path.name, size=size, sha256=sha256(path), provider=det.provider,
               pc_mean_inference_ms=round(float(np.mean(ms)), 2))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 416, 320])
    ap.add_argument("--extra", nargs="*", default=[], help="path.onnx:size")
    ap.add_argument("--op-conf", type=float, default=0.35)
    a = ap.parse_args()
    jobs = [(det_onnx(s), s) for s in a.sizes]
    jobs += [(ROOT / e.rsplit(":", 1)[0], int(e.rsplit(":", 1)[1])) for e in a.extra]
    missing = [p for p, _ in jobs if not p.exists()]
    for p in missing:
        print(f"SKIPPED: {p.name} not found")
    jobs = [(p, s) for p, s in jobs if p.exists()]
    if not jobs:
        raise SystemExit("no models to evaluate; run sprint1/20_export.py first")
    rows = []
    for path, size in jobs:
        t0 = time.time()
        r = evaluate(path, size, a.split, a.op_conf)
        rows.append(r)
        print(f"  {path.name}: done in {time.time() - t0:.0f} s")
    print(f"\n{a.split} split ({rows[0]['images']} images, {rows[0]['instances']} signs), conf {a.op_conf}")
    print(f"{'model':<36}{'size':>5}{'P':>7}{'R':>7}{'F1':>7}{'mAP50':>8}{'mAP50-95':>10}{'PC ms':>8}")
    for r in rows:
        print(f"{r['model']:<36}{r['size']:>5}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}"
              f"{r['map50']:>8.3f}{r['map50_95']:>10.3f}{r['pc_mean_inference_ms']:>8.1f}")
    save_json(f"eval_{a.split}.json", {"split": a.split, "rows": rows})


if __name__ == "__main__":
    main()
