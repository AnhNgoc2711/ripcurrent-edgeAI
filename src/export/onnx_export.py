"""
Export a trained YOLO-seg best.pt to ONNX for CPU edge deployment.

Also prints/saves model parameters, FLOPs, and file size — the
first 3 of the 6 inference metrics used in the paper.

Usage:
    python -m src.export.onnx_export \\
        --weights experiments/<date>_<model>/weights/best.pt \\
        --name    yolov8n_seg_baseline

Output:
    models/onnx/<name>_640_op12.onnx

Run from project root  ripcurr/
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR     = PROJECT_ROOT / "models" / "onnx"
IMGSZ        = 640
OPSET        = 12


def export(weights: str, name: str) -> dict:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)

    # Params: direct PyTorch count — works across all Ultralytics versions
    params = sum(p.numel() for p in model.model.parameters())

    # GFLOPs: model.info() return signature changed in newer Ultralytics;
    # suppress stdout, try verbose=True, fall back to 0.0
    import contextlib, io
    gflops = 0.0
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            info = model.info(verbose=True)
        if isinstance(info, (tuple, list)) and len(info) >= 2:
            gflops = float(info[1])
    except Exception:
        pass

    # Export — Ultralytics writes alongside the .pt file
    onnx_path = model.export(
        format="onnx",
        imgsz=IMGSZ,
        opset=OPSET,
        simplify=True,
        dynamic=False,
    )

    dst = ONNX_DIR / f"{name}_{IMGSZ}_op{OPSET}.onnx"
    shutil.move(str(onnx_path), dst)

    size_mb = os.path.getsize(dst) / 1e6

    metrics = {
        "model":      name,
        "params":     int(params),
        "gflops":     round(float(gflops), 2),
        "size_mb":    round(size_mb, 2),
        "onnx_path":  str(dst),
    }

    print(f"\nONNX export complete:")
    print(f"  Parameters : {params:,}")
    print(f"  GFLOPs     : {gflops:.2f}")
    print(f"  Size       : {size_mb:.2f} MB")
    print(f"  Saved      → {dst}")

    # Persist model-level metrics alongside the ONNX file
    meta_path = dst.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO-seg → ONNX")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--name",    required=True, help="Model name prefix for output file")
    args = parser.parse_args()

    export(args.weights, args.name)
