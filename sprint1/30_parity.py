"""Step 3 (schedule task 1.6, part 2): FP32 parity checks for each exported detector.

    python sprint1/30_parity.py                  # 640, 416 and 320, 30 images each
    python sprint1/30_parity.py --sizes 320 --n 30

Two checks per size, on the first N test photos (images only; labels are not read):
  A. Export fidelity (the proposal's gate): the SAME letterboxed tensor goes through the PyTorch
     weights and through ONNX Runtime. Raw outputs are compared, then both are decoded with the
     same DetectorEngine post-processing. Pass = same box count on every image and min IoU >= 0.99.
  B. Our pre/post-processing at the new size: Ultralytics running the ONNX file vs our
     DetectorEngine(img_size=S) on the original photo. Pass = same count and every box within 1 px.
Output: reports/sprint1/parity_<size>.json and a summary line per size.
"""
import argparse

import cv2
import numpy as np

from common import det_onnx, det_pt, images, save_json, sha256


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(ref, ours):
    """Greedy best-IoU match of each ref box; returns (same_count, ious, max_px_diff)."""
    ious, px = [], 0.0
    for rb in ref:
        best = max(ours, key=lambda o: iou(rb, o), default=None)
        if best is None:
            ious.append(0.0)
            continue
        ious.append(iou(rb, best))
        px = max(px, float(np.max(np.abs(np.asarray(rb) - np.asarray(best)))))
    return len(ref) == len(ours), ious, px


def check(size, n):
    import torch
    from ultralytics import YOLO

    from saferoute.vision.detector_engine import DetectorEngine

    onnx_path, pt_path = det_onnx(size), det_pt(size)
    eng = DetectorEngine(onnx_path, conf=0.25, iou=0.7, img_size=size)   # Ultralytics predict defaults
    net = YOLO(str(pt_path)).model.float().eval()
    torch_ul_onnx = YOLO(str(onnx_path), task="detect")
    imgs = images("test")[:n] or images("val")[:n]
    assert imgs, "no images found; run sprint1/00_check_env.py"
    A = {"same": 0, "ious": [], "raw_max_abs": 0.0}
    B = {"same": 0, "ious": [], "px": 0.0}
    for p in imgs:
        img = cv2.imread(str(p))
        x, r, pad = eng.preprocess(img)
        ort_raw = eng.session.run(None, {eng.input_name: x})[0]
        with torch.no_grad():
            y = net(torch.from_numpy(x))
        pt_raw = (y[0] if isinstance(y, (list, tuple)) else y).numpy()
        A["raw_max_abs"] = max(A["raw_max_abs"], float(np.max(np.abs(pt_raw - ort_raw))))
        ref = [d["box"] for d in eng.postprocess(pt_raw, r, pad, img.shape)]
        got = [d["box"] for d in eng.postprocess(ort_raw, r, pad, img.shape)]
        same, ious, _ = match(ref, got)
        A["same"] += same
        A["ious"] += ious
        ul = torch_ul_onnx.predict(img, conf=0.25, iou=0.7, imgsz=size, verbose=False)[0]
        ref_b = ul.boxes.xyxy.cpu().numpy().tolist()
        got_b = [d["box"] for d in eng.detect(img)[0]]
        same, ious, px = match(ref_b, got_b)
        B["same"] += same
        B["ious"] += ious
        B["px"] = max(B["px"], px)
    n_img = len(imgs)
    minA = round(min(A["ious"], default=1.0), 4)
    minB = round(min(B["ious"], default=1.0), 4)
    rep = {"size": size, "onnx": onnx_path.name, "onnx_sha256": sha256(onnx_path), "pt": pt_path.name,
           "images": n_img, "boxes_compared": len(A["ious"]),
           "A_export_fidelity": {"same_box_count": f"{A['same']}/{n_img}", "min_iou": minA,
                                 "mean_iou": round(float(np.mean(A["ious"])) if A["ious"] else 1.0, 4),
                                 "raw_output_max_abs_diff": round(A["raw_max_abs"], 5),
                                 "pass": A["same"] == n_img and minA >= 0.99},
           "B_pre_post": {"same_box_count": f"{B['same']}/{n_img}", "min_iou": minB,
                          "max_px_diff": round(B["px"], 3), "pass": B["same"] == n_img and B["px"] <= 1.0}}
    rep["pass"] = rep["A_export_fidelity"]["pass"] and rep["B_pre_post"]["pass"]
    print(f"[{size}] A: {rep['A_export_fidelity']}\n[{size}] B: {rep['B_pre_post']}\n[{size}] "
          f"{'PASS' if rep['pass'] else 'FAIL'}")
    save_json(f"parity_{size}.json", rep)
    return rep["pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 416, 320])
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    results = {}
    for s in a.sizes:
        if not det_onnx(s).exists() or not det_pt(s).exists():
            print(f"[{s}] SKIPPED: {det_onnx(s).name} or {det_pt(s).name} not found; run 10_retrain / 20_export first")
            continue
        results[s] = check(s, a.n)
    print("summary:", ", ".join(f"{s}: {'PASS' if ok else 'FAIL'}" for s, ok in results.items()))


if __name__ == "__main__":
    main()
