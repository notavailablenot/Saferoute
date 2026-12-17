"""Step 1 (schedule task 1.5): fine-tune the CPE178P YOLO11n detector at 320 and 416 input.

    python sprint1/10_retrain.py                 # both sizes, 40 epochs each (RTX 4060: a few min each)
    python sprint1/10_retrain.py --sizes 320     # one size
    python sprint1/10_retrain.py --epochs 1 --sizes 320   # quick smoke test

Starts from models/detector_yolo11n.pt (already trained at 640 on PauloLab v2), so this is a
fine-tune on the SAME 705 / 147 / 159 split, not training from scratch. Same seed (42) and batch
(16) as CPE178P. The test split is NOT touched here; step 4 evaluates it once.
Output: models/detector_yolo11n_<size>.pt and reports/sprint1/train_<size>.json
"""
import argparse
import shutil
import time

from common import BASE_PT, DATA_YAML, ROOT, SIZES, det_pt, save_json, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for the GPU, cpu to force CPU (default: auto)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    from ultralytics import YOLO

    assert DATA_YAML.exists(), f"missing {DATA_YAML}; run sprint1/00_check_env.py"
    for size in a.sizes:
        t0 = time.time()
        model = YOLO(str(BASE_PT))
        kw = dict(data=str(DATA_YAML), imgsz=size, epochs=a.epochs, batch=a.batch, seed=42,
                  deterministic=True, patience=15, workers=a.workers, project=str(ROOT / "runs/sprint1"),
                  name=f"det_{size}", exist_ok=True, plots=True, verbose=False)
        if a.device is not None:
            kw["device"] = a.device
        model.train(**kw)
        best = ROOT / "runs/sprint1" / f"det_{size}" / "weights/best.pt"
        out = det_pt(size)
        shutil.copy(best, out)
        val = YOLO(str(out)).val(data=str(DATA_YAML), split="val", imgsz=size, batch=a.batch,
                                 plots=False, verbose=False)
        rep = {"size": size, "base_weights": str(BASE_PT.relative_to(ROOT)), "base_sha256": sha256(BASE_PT),
               "epochs": a.epochs, "batch": a.batch, "seed": 42, "out": str(out.relative_to(ROOT)),
               "out_sha256": sha256(out), "minutes": round((time.time() - t0) / 60, 1),
               "val": {"precision": round(float(val.box.mp), 4), "recall": round(float(val.box.mr), 4),
                       "map50": round(float(val.box.map50), 4), "map50_95": round(float(val.box.map), 4)}}
        print(f"[{size}] val mAP@0.5={rep['val']['map50']}  mAP@0.5:0.95={rep['val']['map50_95']}  -> {out.name}")
        save_json(f"train_{size}.json", rep)


if __name__ == "__main__":
    main()
