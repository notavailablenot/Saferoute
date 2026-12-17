"""Step 6 (schedule task 1.8): calibration manifest for Sprint 2's INT8 quantization.

    # 1. pull frames from the Pi footage (repo script, drops near-duplicates with perceptual hash)
    python scripts/extract_frames.py --video data/raw/pi_footage/drive_01.mp4 --out data/raw/pi_frames --interval 1.0
    # 2. build the manifest
    python sprint1/60_calib_manifest.py --pi-frames data/raw/pi_frames

Detector set: 200 PauloLab TRAIN images + 100 Pi Camera Module 3 frames (300 total).
Classifier set: 500 crops from data/processed/crops/train, spread evenly over the 12 classes.
Only the train split is used, so val and test stay clean. Seed 42, so the list is repeatable.
Output: calib/calib_manifest.csv (set, source, class, path, sha256) and calib/calib_summary.json.
If fewer than 100 Pi frames exist yet, it uses what is there and says so.
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from common import IMG_EXT, ROOT, images, sha256


def pick_crops(root: Path, n: int, rng: random.Random):
    by_cls = {d.name: sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
              for d in sorted(root.iterdir()) if d.is_dir()}
    by_cls = {k: v for k, v in by_cls.items() if v}
    for v in by_cls.values():
        rng.shuffle(v)
    picked, i = [], 0
    while len(picked) < n and any(i < len(v) for v in by_cls.values()):   # round robin = stratified
        for c, v in by_cls.items():
            if i < len(v) and len(picked) < n:
                picked.append((c, v[i]))
        i += 1
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi-frames", type=Path, default=ROOT / "data/raw/pi_frames")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-pi", type=int, default=100)
    ap.add_argument("--n-crops", type=int, default=500)
    ap.add_argument("--crops", type=Path, default=ROOT / "data/processed/crops/train")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    train = images("train")
    rng.shuffle(train)
    rows += [("detector", "paulolab_train", "", p) for p in train[: a.n_train]]
    pi_dir = a.pi_frames if a.pi_frames.is_absolute() else ROOT / a.pi_frames
    pi = sorted(p for p in pi_dir.glob("*") if p.suffix.lower() in IMG_EXT) if pi_dir.exists() else []
    if len(pi) > a.n_pi:   # spread evenly over the drive instead of taking the first minute
        step = len(pi) / a.n_pi
        pi = [pi[int(i * step)] for i in range(a.n_pi)]
    rows += [("detector", "pi_camera_module_3", "", p) for p in pi]
    crops_dir = a.crops if a.crops.is_absolute() else ROOT / a.crops
    crops = pick_crops(crops_dir, a.n_crops, rng) if crops_dir.exists() else []
    rows += [("classifier", "crops_train", c, p) for c, p in crops]
    out = ROOT / "calib"
    out.mkdir(exist_ok=True)
    with open(out / "calib_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "source", "class", "path", "sha256"])
        for s, src, c, p in rows:
            w.writerow([s, src, c, p.relative_to(ROOT).as_posix(), sha256(p)])
    summary = {"seed": a.seed, "detector_paulolab_train": min(a.n_train, len(train)),
               "detector_pi_frames": len(pi), "classifier_crops": len(crops),
               "classifier_per_class": dict(Counter(c for c, _ in crops)),
               "complete": len(pi) >= a.n_pi and len(crops) >= a.n_crops and len(train) >= a.n_train}
    (out / "calib_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if len(pi) < a.n_pi:
        print(f"NOTE: only {len(pi)} Pi frames found in {pi_dir}; re-run after task 1.8 footage.")
    print(f"written: calib/calib_manifest.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
