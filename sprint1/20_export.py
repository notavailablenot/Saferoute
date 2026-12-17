"""Step 2 (schedule task 1.6, part 1): export the FP32 ONNX detectors at 640, 416 and 320.

    python sprint1/20_export.py
    python sprint1/20_export.py --sizes 320     # one size

* 640: the CPE178P weights. models/detector_yolo11n.onnx already passed parity in CPE178P,
  so it is copied unchanged to models/detector_yolo11n_640.onnx (same SHA-256, same baseline).
* 416 / 320: the retrained weights from step 1, exported with the CPE178P settings:
  opset 17, static input 1 x 3 x S x S, simplified, one self-contained file, onnx.checker.
The classifier (models/baseline_cnn.onnx, 64 x 64) is already FP32 ONNX and is reused as is.
Output: models/detector_yolo11n_<size>.onnx and reports/sprint1/export.json
"""
import argparse
import shutil

import onnx

from common import BASE_ONNX, CLS_ONNX, ROOT, det_onnx, det_pt, save_json, sha256


def describe(path):
    m = onnx.load(str(path))
    io = lambda v: {"name": v.name, "shape": [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]}
    return {"file": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path),
            "opset": max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")),
            "inputs": [io(v) for v in m.graph.input], "outputs": [io(v) for v in m.graph.output]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 416, 320])
    a = ap.parse_args()
    from ultralytics import YOLO

    rep = {}
    for size in a.sizes:
        out = det_onnx(size)
        if size == 640:
            shutil.copy(BASE_ONNX, out)
        else:
            pt = det_pt(size)
            if not pt.exists():
                print(f"[{size}] SKIPPED: {pt.name} not found; run sprint1/10_retrain.py --sizes {size} first")
                continue
            exported = YOLO(str(pt)).export(format="onnx", imgsz=size, opset=17, simplify=True,
                                            dynamic=False, batch=1)
            onnx.save(onnx.load(str(exported)), str(out))   # merge any external .data into one file
        onnx.checker.check_model(str(out))
        rep[f"detector_{size}"] = describe(out)
        print(f"[{size}] {out.name}  {out.stat().st_size / 1e6:.2f} MB  input {rep[f'detector_{size}']['inputs'][0]['shape']}")
    rep["classifier_64"] = describe(CLS_ONNX)
    save_json("export.json", rep)


if __name__ == "__main__":
    main()
