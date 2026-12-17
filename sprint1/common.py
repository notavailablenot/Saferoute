"""Shared paths and helpers for the SafeRoute Edge Sprint 1 model scripts (CPE179P, Group 01).

Put this sprint1/ folder in the root of the SafeRoute repo (~/Saferoute) and run every script
from the repo root with the venv active, e.g.  python sprint1/10_retrain.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repo root (~/Saferoute)
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/processed/signs_v0"              # PauloLab v2, 705 / 147 / 159 (CPE178P split)
DATA_YAML = DATA / "data.yaml"
BASE_PT = ROOT / "models/detector_yolo11n.pt"        # CPE178P detector, trained at 640 (mAP@0.5 0.892)
BASE_ONNX = ROOT / "models/detector_yolo11n.onnx"    # its 640 FP32 ONNX (parity 30/30 in CPE178P)
CLS_ONNX = ROOT / "models/baseline_cnn.onnx"         # 12-class classifier, 64 x 64, FP32
MODELS = ROOT / "models"
REPORTS = ROOT / "reports/sprint1"
SIZES = (320, 416)                                   # retrain sizes from the proposal (Sec. 4.4)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def det_pt(size: int) -> Path:
    return BASE_PT if size == 640 else MODELS / f"detector_yolo11n_{size}.pt"


def det_onnx(size: int) -> Path:
    return MODELS / f"detector_yolo11n_{size}.onnx"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def images(split: str) -> list[Path]:
    d = DATA / "images" / split
    return sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT)


def save_json(name: str, obj) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / name
    out.write_text(json.dumps(obj, indent=2))
    print(f"written: {out.relative_to(ROOT)}")
    return out
