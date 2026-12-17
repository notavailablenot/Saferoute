"""Step 0: check that the data, the CPE178P weights and the training environment are in place.

    python sprint1/00_check_env.py

Nothing is changed. Fix anything marked MISSING before step 1.
"""
import platform

from common import BASE_ONNX, BASE_PT, CLS_ONNX, DATA_YAML, images, sha256

ok = True


def line(label, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'OK     ' if good else 'MISSING'}  {label:<34} {detail}")


line("data.yaml", DATA_YAML.exists(), str(DATA_YAML))
for split, expect in (("train", 705), ("val", 147), ("test", 159)):
    n = len(images(split)) if DATA_YAML.exists() else 0
    line(f"{split} images (expect {expect})", n == expect, str(n))
for p in (BASE_PT, BASE_ONNX, CLS_ONNX):
    line(p.name, p.exists(), sha256(p)[:16] + "..." if p.exists() else "")

try:
    import torch
    import ultralytics
    cuda = torch.cuda.is_available()
    line("ultralytics", True, ultralytics.__version__)
    line("torch", True, f"{torch.__version__}  CUDA={'yes ' + torch.cuda.get_device_name(0) if cuda else 'no (CPU training is slow)'}")
except ImportError as e:
    line("ultralytics / torch", False, str(e))
for mod in ("onnx", "onnxruntime", "cv2", "yaml"):
    try:
        m = __import__(mod)
        line(mod, True, getattr(m, "__version__", ""))
    except ImportError:
        line(mod, False, "pip install -r requirements-train.txt")
print("python", platform.python_version())
print("\nREADY for step 1" if ok else "\nFix the MISSING lines first (see sprint1/README.md, 'If the data is missing').")
