"""FP32 ONNX baselines on the Raspberry Pi 4 (schedule task 1.9, owner Ledda, support Avengoza).

    python bench_onnx_pi.py --models ~/saferoute/models --images "~/saferoute/sample/*.jpg"
    python bench_onnx_pi.py --models ~/saferoute/models --threads 3 4 --warmup 20 --n 200

For every detector_yolo11n_*.onnx and baseline_cnn.onnx in --models, and for each thread count,
it runs 20 warm-up + 200 timed inferences in a fresh process, so peak memory is per model.
It records mean / P50 / P95 / P99 latency, FPS, peak RSS, SoC temperature before and after,
the ARM clock and the throttle flags. Needs only onnxruntime, numpy and opencv-python-headless.
Output: results/onnx_fp32_<hostname>.json and a table you can paste into the report.
Leave the Pi idle while it runs (no browser, no other benchmark).
"""
import argparse
import glob
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


def soc():
    """Temperature (C), ARM clock (MHz) and throttle flags; None off the Pi."""
    t = None
    try:
        t = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except Exception:
        pass
    clk = sh(["vcgencmd", "measure_clock", "arm"])
    thr = sh(["vcgencmd", "get_throttled"])
    return {"temp_c": t, "arm_mhz": round(int(clk.split("=")[1]) / 1e6) if clk and "=" in clk else None,
            "throttled": thr.split("=")[1] if thr and "=" in thr else None}


def letterbox(img, size):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def inputs_for(path, size, pattern, k=20):
    """Real photos if --images matches, else fixed random frames (latency barely depends on content)."""
    import cv2
    files = sorted(glob.glob(os.path.expanduser(pattern)))[:k] if pattern else []
    rng = np.random.default_rng(0)
    imgs = [cv2.imread(f) for f in files] or [rng.integers(0, 255, (720, 1280, 3), np.uint8) for _ in range(k)]
    out = []
    for im in imgs:
        if "baseline_cnn" in path.name:
            x = cv2.resize(im, (size, size))[:, :, ::-1].astype(np.float32) / 255.0
            x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            out.append(np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32))
        else:
            x = letterbox(im, size)[:, :, ::-1].transpose(2, 0, 1)
            out.append(np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0)
    return out, ("real" if files else "random")


def one(path, threads, a):
    """Runs in its own process; prints one JSON line."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000
    inp = sess.get_inputs()[0]
    size = inp.shape[-1] if isinstance(inp.shape[-1], int) else 640
    xs, kind = inputs_for(path, size, a.images)
    before = soc()
    for i in range(a.warmup):
        sess.run(None, {inp.name: xs[i % len(xs)]})
    ms = []
    for i in range(a.n):
        t = time.perf_counter()
        sess.run(None, {inp.name: xs[i % len(xs)]})
        ms.append((time.perf_counter() - t) * 1000)
    after = soc()
    m = np.asarray(ms)
    print(json.dumps({
        "model": path.name, "input_size": size, "threads": threads, "inputs": kind,
        "bytes": path.stat().st_size, "load_ms": round(load_ms, 1), "warmup": a.warmup, "n": a.n,
        "mean_ms": round(float(m.mean()), 2), "p50_ms": round(float(np.percentile(m, 50)), 2),
        "p95_ms": round(float(np.percentile(m, 95)), 2), "p99_ms": round(float(np.percentile(m, 99)), 2),
        "max_ms": round(float(m.max()), 2), "fps": round(1000 / float(m.mean()), 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "soc_before": before, "soc_after": after}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="~/saferoute/models")
    ap.add_argument("--images", default="", help='glob of real photos, e.g. "~/saferoute/sample/*.jpg"')
    ap.add_argument("--threads", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cooldown", type=int, default=30, help="seconds idle between runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--one-threads", type=int, default=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        return one(Path(a.one), a.one_threads, a)
    mdir = Path(os.path.expanduser(a.models))
    models = sorted(mdir.glob("detector_yolo11n_*.onnx"), key=lambda p: p.name) + sorted(mdir.glob("baseline_cnn.onnx"))
    models = [m for m in models if "int8" not in m.name]   # FP32 only in Sprint 1
    if not models:
        sys.exit(f"no ONNX models in {mdir}")
    import onnxruntime as ort
    rep = {"host": socket.gethostname(), "machine": platform.machine(), "os": platform.platform(),
           "python": platform.python_version(), "onnxruntime": ort.__version__,
           "cpu_count": os.cpu_count(), "model_name": sh(["cat", "/proc/device-tree/model"]),
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "idle_soc": soc(), "runs": []}
    print(f"{len(models)} models x threads {a.threads}; idle SoC {rep['idle_soc']}")
    for m in models:
        for t in a.threads:
            if rep["runs"]:
                time.sleep(a.cooldown)
            cmd = [sys.executable, __file__, "--one", str(m), "--one-threads", str(t), "--images", a.images,
                   "--warmup", str(a.warmup), "--n", str(a.n)]
            line = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()[-1]
            r = json.loads(line)
            rep["runs"].append(r)
            print(f"{r['model']:<30} t={t}  mean {r['mean_ms']:7.1f}  P50 {r['p50_ms']:7.1f}  "
                  f"P95 {r['p95_ms']:7.1f} ms  {r['fps']:5.1f} FPS  RSS {r['peak_rss_mb']:6.1f} MB  "
                  f"temp {r['soc_after']['temp_c']}  thr {r['soc_after']['throttled']}")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    f = out / f"onnx_fp32_{rep['host']}.json"
    f.write_text(json.dumps(rep, indent=2))
    print(f"\nwritten: {f}")
    print("\n| Model | Size | Threads | Mean ms | P50 ms | P95 ms | FPS | Peak RSS MB | Temp after C |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rep["runs"]:
        print(f"| {r['model']} | {r['input_size']} | {r['threads']} | {r['mean_ms']} | {r['p50_ms']} | "
              f"{r['p95_ms']} | {r['fps']} | {r['peak_rss_mb']} | {r['soc_after']['temp_c']} |")


if __name__ == "__main__":
    main()
