"""Step 5: package the FP32 models for Ledda's Pi benchmarks (and Sprint 2 quantization).

    python sprint1/50_handoff.py

Copies the 640 / 416 / 320 detectors, the classifier and 20 test photos into handoff/sprint1_models/, writes
manifest.json (SHA-256, input/output names and shapes, preprocessing, val metrics, parity
result) and a short README, then zips it to handoff/sprint1_models.zip.
"""
import json
import shutil
import zipfile
from datetime import datetime, timezone

from common import CLS_ONNX, REPORTS, ROOT, det_onnx, images, sha256

OUT = ROOT / "handoff/sprint1_models"
PRE_DET = ("BGR frame -> letterbox to S x S keeping aspect ratio, grey 114 padding, centered -> "
           "RGB -> CHW float32 / 255. Output (1, 5, N): cx, cy, w, h in letterboxed pixels, then "
           "sign score. Post-processing: conf filter, NMS IoU 0.5, undo padding and scale.")
PRE_CLS = ("RGB crop -> resize 64 x 64 -> float32 / 255 -> ImageNet mean/std -> CHW. Output "
           "(1, 12) logits in configs/classes.yaml order.")


def io_of(path):
    import onnx
    m = onnx.load(str(path))
    dims = lambda t: [d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim]  # noqa: E731
    init = {i.name for i in m.graph.initializer}
    return {"inputs": [{"name": i.name, "shape": dims(i)} for i in m.graph.input if i.name not in init],
            "outputs": [{"name": o.name, "shape": dims(o)} for o in m.graph.output],
            "opset": max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))}


def load(name):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ev = load("eval_val.json")
    metrics = {r["model"]: r for r in (ev or {}).get("rows", [])}
    entries = []
    for s in (640, 416, 320):
        src = det_onnx(s)
        if not src.exists():
            print(f"skip {src.name} (not exported yet)")
            continue
        shutil.copy2(src, OUT / src.name)
        par = load(f"parity_{s}.json") or {}
        m = metrics.get(src.name, {})
        entries.append({"file": src.name, "role": "detector", "input_size": s, "precision": "FP32",
                        "bytes": src.stat().st_size, "sha256": sha256(src), **io_of(src),
                        "preprocessing": PRE_DET.replace("S x S", f"{s} x {s}"),
                        "trained_at": 640 if s == 640 else s,
                        "val_metrics": {k: m.get(k) for k in ("precision", "recall", "f1", "map50", "map50_95")} if m else None,
                        "parity_pass": par.get("pass"),
                        "parity_min_iou": (par.get("A_export_fidelity") or {}).get("min_iou")})
    shutil.copy2(CLS_ONNX, OUT / CLS_ONNX.name)
    shutil.copy2(ROOT / "configs/classes.yaml", OUT / "classes.yaml")
    (OUT / "sample").mkdir()
    for p in images("test")[:20]:          # real photos for the Pi benchmarks and the API test
        shutil.copy2(p, OUT / "sample" / p.name)
    entries.append({"file": CLS_ONNX.name, "role": "classifier", "input_size": 64, "precision": "FP32",
                    "bytes": CLS_ONNX.stat().st_size, "sha256": sha256(CLS_ONNX), **io_of(CLS_ONNX),
                    "preprocessing": PRE_CLS, "val_metrics": {"macro_f1_test_cpe178p": 0.948}})
    manifest = {"project": "SafeRoute Edge, CPE179P Group 01", "sprint": 1,
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "runtime": "onnxruntime CPUExecutionProvider", "models": entries,
                "note": "FP32 only. INT8 (static QDQ, real calibration set) is Sprint 2. Do not use "
                        "the Lab 6 *_int8.onnx files: they were calibrated on random data."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (OUT / "README.md").write_text(
        "# SafeRoute Sprint 1 FP32 models\n\n"
        "Copy this folder to the Pi as ~/saferoute/models (or into the repo's models/ folder).\n"
        "Check the SHA-256 values against manifest.json with: sha256sum *.onnx\n\n"
        "| File | Input | Use |\n|---|---|---|\n"
        + "".join(f"| {e['file']} | {e['input_size']} | {e['role']} |\n" for e in entries)
        + "\nsample/ holds 20 test photos for the benchmarks (--images \"~/saferoute/models/sample/*.jpg\").\n"
          "\nRun the benchmarks with pi/bench_onnx_pi.py (in-process) and scripts/benchmark.py api "
          "(LAN client). The API picks the input size from the model, so set "
          "SAFEROUTE_DET_MODEL to the file you want and SAFEROUTE_ORT_THREADS to 3 or 4.\n")
    z = OUT.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, f"sprint1_models/{p.relative_to(OUT).as_posix()}")
    print(f"written: {z.relative_to(ROOT)} ({z.stat().st_size / 1e6:.1f} MB), {len(entries)} models")


if __name__ == "__main__":
    main()
