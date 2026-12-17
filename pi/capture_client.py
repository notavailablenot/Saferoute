"""Camera capture client prototype (schedule task 1.4, owner Avengoza, support Hembrador).

Grabs frames, JPEG-encodes them and POSTs each one to the SafeRoute API's /detect/image.
Prints the detections and timings and writes a CSV log for the report.

    # on the Pi, against the API on the same Pi
    python capture_client.py --source picam --url http://127.0.0.1:8000 --seconds 30
    # from a laptop on the same Wi-Fi, against the Pi
    python capture_client.py --source drive_01.mp4 --url http://saferoute-pi.local:8000 --seconds 30

--source picam   Camera Module 3 through Picamera2 (make the venv with --system-site-packages)
--source 0       a USB webcam through OpenCV
--source <file>  a recorded video, e.g. the task 1.8 footage
Needs: numpy, opencv-python-headless, httpx (and python3-picamera2 from apt for picam).
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import httpx
import numpy as np


def frames(source, width, height):
    if source == "picam":
        from picamera2 import Picamera2   # apt: python3-picamera2
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"}))
        cam.start()
        time.sleep(1.0)                    # let auto exposure settle
        try:
            while True:
                yield cam.capture_array()   # RGB888 in Picamera2 is BGR byte order, as OpenCV expects
        finally:
            cam.stop()
    else:
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {source}")
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="picam")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--log", default="results/capture_client_log.csv")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.url, timeout=10)
    h = c.get("/health").json()
    print("health:", h.get("status"), "| detector:", h.get("detector_provider"), h.get("detector_reason", ""))
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    rows, t_end = [], time.time() + a.seconds
    for i, f in enumerate(frames(a.source, a.width, a.height)):
        if time.time() > t_end:
            break
        t0 = time.perf_counter()
        blob = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, a.quality])[1].tobytes()
        r = c.post("/detect/image", files={"file": ("frame.jpg", blob, "image/jpeg")})
        rt = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        body = r.json()
        t = body.get("timings", {})
        dets = body.get("detections", body.get("signs", []))
        rows.append({"frame": i, "round_trip_ms": round(rt, 1), "api_ms": t.get("api_ms"),
                     "pipeline_ms": t.get("pipeline_ms"), "n_detections": len(dets)})
        labels = ", ".join(str(d.get("label", d.get("class_name", "sign"))) for d in dets[:3])
        print(f"frame {i:4d}  round trip {rt:6.1f} ms  pipeline {t.get('pipeline_ms')} ms  {len(dets)} det  {labels}")
    if not rows:
        raise SystemExit("no frames captured")
    with open(a.log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rt = np.array([r["round_trip_ms"] for r in rows])
    print(f"\n{len(rows)} frames, round trip mean {rt.mean():.1f} ms, P95 {np.percentile(rt, 95):.1f} ms, "
          f"{1000 / rt.mean():.1f} FPS sequential. Log: {a.log}")


if __name__ == "__main__":
    main()
