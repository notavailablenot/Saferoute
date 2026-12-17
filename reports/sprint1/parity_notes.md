# Sprint 1 parity notes

The parity_640.json, parity_416.json and parity_320.json files in this folder were measured with
ONNX Runtime on the CPU (CPUExecutionProvider, GPU hidden with `CUDA_VISIBLE_DEVICES=""`), so all
three sizes are measured the same way, and the same way the Pi runs them. Command:

    CUDA_VISIBLE_DEVICES="" python sprint1/30_parity.py

## CPU results (recorded in the JSON files)

| Size | Same box count | Min IoU (A) | Raw max abs diff | Pre/post max px (B) | Result |
|---|---|---|---|---|---|
| 640 | 30/30 | 1.0 | 0.00223 | 0.05 | PASS |
| 416 | 30/30 | 1.0 | 0.0013 | 0.05 | PASS |
| 320 | 30/30 | 1.0 | 0.00104 | 0.05 | PASS |

## Earlier GPU run (CUDAExecutionProvider, RTX 4060)

The first run used the default provider, which picks CUDA on this PC:

| Size | Same box count | Min IoU (A) | Mean IoU | Raw max abs diff | Result |
|---|---|---|---|---|---|
| 640 | 30/30 | **0.970** | 0.9992 | 2.004 | FAIL (min IoU < 0.99) |
| 416 | 30/30 | 0.9958 | 0.9998 | 1.223 | PASS |
| 320 | 30/30 | 0.9956 | 0.9997 | 1.485 | PASS |

The 640 failure was a single box in one photo (Placa14_D2_JPG.jpg, a sign about 86 x 48 px),
0.6 px off from the PyTorch box, which gives IoU 0.970. The same box matches exactly (IoU 1.0) with the CPU provider,
so the gap comes from the GPU's floating-point arithmetic in ONNX Runtime's CUDA provider, not
from the export. The 640 ONNX is the CPE178P file, copied unchanged.
