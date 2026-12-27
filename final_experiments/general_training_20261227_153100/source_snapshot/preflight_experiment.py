from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "runs" / "segment" / "runs" / "mtctc" / "yolo11s_seg_gpu" / "weights" / "best.pt"

REQUIRED = [
    "numpy", "cv2", "mujoco", "mujoco_menagerie", "ultralytics",
    "torch", "openevolve", "imageio", "imageio_ffmpeg", "dotenv",
]

print("MTCTC final-experiment preflight")
print("Python:", sys.version.replace("\n", " "))
print("Platform:", platform.platform())
print("Project root:", ROOT)
print("GROQ_API_KEY present:", bool(os.getenv("GROQ_API_KEY")))
print("Compromised .env removed:", not (ROOT / ".env").exists())
print("YOLO model exists:", MODEL.is_file(), MODEL)
failures = []
for name in REQUIRED:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "available")
        print(f"[OK] {name}: {version}")
    except Exception as exc:
        failures.append(name)
        print(f"[MISSING] {name}: {type(exc).__name__}: {exc}")

try:
    import torch
    print("CUDA available:", bool(torch.cuda.is_available()))
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))
except Exception:
    pass

if not os.getenv("GROQ_API_KEY"):
    failures.append("GROQ_API_KEY environment variable")
if (ROOT / ".env").exists():
    failures.append("remove the old .env file containing a compromised API key")
if not MODEL.is_file():
    failures.append("YOLO model weights")
if failures:
    print("\nPREFLIGHT FAILED:", ", ".join(dict.fromkeys(failures)))
    raise SystemExit(2)
print("\nPREFLIGHT PASSED")
