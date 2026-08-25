"""
CPU inference benchmark using ONNX Runtime.

Đo TOÀN BỘ pipeline trên CPU cho mỗi model:

  v8n / v11n:  raw_inference + NMS  (end-to-end, thực tế cần cả hai bước)
  v26n:        raw_inference chỉ    (NMS-free — đây là điểm mấu chốt của paper)

6 chỉ số trong paper:
  1. params        — từ <model>.json (viết bởi onnx_export.py)
  2. gflops        — từ <model>.json
  3. size_mb       — kích thước file .onnx
  4. latency_ms    — pipeline hoàn chỉnh (raw [+ NMS nếu cần])
  5. fps           — 1000 / latency_ms
  6. latency_jitter_ms — std dev độ trễ

Thêm 3 cột metadata để làm rõ câu chuyện kiến trúc:
  nms_free         — True nếu không cần NMS post-processing
  raw_latency_ms   — raw inference (không NMS), để so sánh apples-to-apples
  nms_latency_ms   — thời gian NMS riêng (0 nếu nms_free)

Usage:
    python scripts/benchmark_inference.py \\
        --onnx \\
            models/onnx/yolov8n_seg_baseline_640_op12.onnx \\
            models/onnx/yolo11n_seg_baseline_640_op12.onnx \\
            models/onnx/yolo26n_seg_baseline_640_op12.onnx \\
        --nms-free yolo26n_seg_baseline_640_op12 \\
        --output benchmarks/inference_comparison.csv

Chạy từ project root  ripcurr/
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

WARMUP = 20
RUNS   = 200
IMGSZ  = 640

# NMS config (áp dụng cho v8n / v11n ONNX output)
NMS_CONF_THRESHOLD = 0.25
NMS_IOU_THRESHOLD  = 0.45
NMS_MAX_DET        = 300


def _load_model_meta(onnx_path: Path) -> dict:
    meta_path = onnx_path.with_suffix(".json")
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return {}


def _run_nms_cpu(raw_output: np.ndarray) -> float:
    """
    Đo thời gian NMS trên output thô của ONNX v8n/v11n.

    YOLO v8n/v11n ONNX (không có nms=True khi export) trả về tensor shape:
        [1, 4+1+num_classes+mask_coeffs, num_anchors]
    Ở đây chỉ đo overhead NMS — không cần kết quả chính xác.

    Dùng numpy-based NMS đơn giản để tránh dependency thêm.
    """
    t0 = time.perf_counter()

    # Transpose về [num_anchors, features]
    preds = raw_output[0].T  # [num_anchors, 4+scores+...]

    # Lấy confidence score (cột 4 trở đi, max theo class)
    scores = preds[:, 4:].max(axis=1)

    # Lọc theo conf threshold
    mask = scores > NMS_CONF_THRESHOLD
    filtered = preds[mask]
    filtered_scores = scores[mask]

    if len(filtered) > 0:
        # Boxes (cx, cy, w, h) → (x1, y1, x2, y2)
        cx = filtered[:, 0]; cy = filtered[:, 1]
        w  = filtered[:, 2]; h  = filtered[:, 3]
        x1 = cx - w / 2;    y1 = cy - h / 2
        x2 = cx + w / 2;    y2 = cy + h / 2
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # Greedy NMS bằng numpy (không dùng torchvision để giữ CPU-only)
        order = filtered_scores.argsort()[::-1]
        keep = []
        while order.size > 0 and len(keep) < NMS_MAX_DET:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            # IoU với box đầu tiên
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i    = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_rest = ((boxes[rest, 2] - boxes[rest, 0]) *
                         (boxes[rest, 3] - boxes[rest, 1]))
            iou = inter / (area_i + area_rest - inter + 1e-6)
            order = rest[iou <= NMS_IOU_THRESHOLD]

    return (time.perf_counter() - t0) * 1000.0  # ms


def _detect_nms_free(onnx_path: Path, nms_free_names: set[str]) -> bool:
    """
    Xác định model có NMS-free không dựa trên tên file hoặc output shape.
    YOLO26 NMS-free output shape: [1, num_detections, 6] (box + conf + class)
    YOLO v8/v11 raw output shape: [1, features, num_anchors] (cần NMS)
    """
    # Kiểm tra theo tên (ưu tiên)
    stem = onnx_path.stem
    for name in nms_free_names:
        if name in stem:
            return True

    # Fallback: kiểm tra output shape
    try:
        sess = ort.InferenceSession(str(onnx_path),
                                    providers=["CPUExecutionProvider"])
        out_shape = sess.get_outputs()[0].shape
        # NMS-free: output có 3 dims và dim[-1] nhỏ (e.g., 4+1+1=6 hoặc tương tự)
        if len(out_shape) == 3 and isinstance(out_shape[2], int) and out_shape[2] < 50:
            return True
    except Exception:
        pass

    return False


def benchmark_one(onnx_path: str, is_nms_free: bool) -> dict:
    path = Path(onnx_path)
    meta = _load_model_meta(path)

    sess_opts = ort.SessionOptions()
    sess_opts.inter_op_num_threads = 0
    sess_opts.intra_op_num_threads = 0

    session = ort.InferenceSession(
        str(path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    dummy = np.random.rand(1, 3, IMGSZ, IMGSZ).astype(np.float32)

    # Warmup
    for _ in range(WARMUP):
        session.run(None, {input_name: dummy})

    # Timed runs: đo raw inference và NMS riêng biệt
    raw_latencies:   list[float] = []
    nms_latencies:   list[float] = []
    total_latencies: list[float] = []

    for _ in range(RUNS):
        # Raw inference
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: dummy})
        raw_ms = (time.perf_counter() - t0) * 1000.0
        raw_latencies.append(raw_ms)

        if is_nms_free:
            # NMS-free: không có bước post-processing
            nms_ms   = 0.0
            total_ms = raw_ms
        else:
            # v8n / v11n: đo NMS overhead thực tế
            nms_ms   = _run_nms_cpu(outputs[0])
            total_ms = raw_ms + nms_ms

        nms_latencies.append(nms_ms)
        total_latencies.append(total_ms)

    raw_arr   = np.array(raw_latencies)
    total_arr = np.array(total_latencies)
    nms_arr   = np.array(nms_latencies)

    size_mb = os.path.getsize(path) / 1e6

    # latency_ms = total pipeline (số chính trong paper)
    mean_total = float(np.mean(total_arr))

    return {
        "model":              path.stem,
        "nms_free":           is_nms_free,
        "params":             meta.get("params",  "N/A"),
        "gflops":             meta.get("gflops",  "N/A"),
        "size_mb":            round(size_mb, 2),
        "latency_ms":         round(mean_total, 2),          # total pipeline
        "fps":                round(1000.0 / mean_total, 2),
        "latency_jitter_ms":  round(float(np.std(total_arr)), 2),
        "raw_latency_ms":     round(float(np.mean(raw_arr)), 2),   # raw only
        "nms_latency_ms":     round(float(np.mean(nms_arr)), 2),   # NMS overhead
    }


def run_benchmark(onnx_paths: list[str], nms_free_names: set[str],
                  output: str) -> None:
    rows = []
    for p in onnx_paths:
        path = Path(p)
        is_nms_free = _detect_nms_free(path, nms_free_names)
        label = "NMS-free" if is_nms_free else "needs NMS"
        print(f"Benchmarking {path.name}  [{label}] ...")
        row = benchmark_one(p, is_nms_free)
        rows.append(row)
        print(
            f"  Raw={row['raw_latency_ms']} ms  "
            f"NMS={row['nms_latency_ms']} ms  "
            f"Total={row['latency_ms']} ms  "
            f"FPS={row['fps']}  "
            f"Jitter={row['latency_jitter_ms']} ms"
        )

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "model", "nms_free", "params", "gflops", "size_mb",
        "latency_ms", "fps", "latency_jitter_ms",
        "raw_latency_ms", "nms_latency_ms",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nInference benchmark → {output_path}")

    # In tóm tắt so sánh để dễ đọc
    print("\n── Tóm tắt Pipeline CPU (paper-ready) ──────────────────────────")
    print(f"{'Model':<40} {'NMS-free':<10} {'Raw ms':>8} {'NMS ms':>8} {'Total ms':>10} {'FPS':>7}")
    print("─" * 85)
    for r in rows:
        nms_tag = "✓" if r["nms_free"] else "✗"
        print(
            f"{r['model']:<40} {nms_tag:<10} "
            f"{r['raw_latency_ms']:>8.1f} "
            f"{r['nms_latency_ms']:>8.1f} "
            f"{r['latency_ms']:>10.1f} "
            f"{r['fps']:>7.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CPU inference benchmark — full pipeline (raw + NMS) via ONNX Runtime"
    )
    parser.add_argument("--onnx", nargs="+", required=True,
                        help="Đường dẫn các file ONNX cần benchmark")
    parser.add_argument("--nms-free", nargs="*", default=[],
                        metavar="NAME",
                        help=(
                            "Tên (hoặc substring) của các model NMS-free. "
                            "Ví dụ: --nms-free yolo26n_seg_baseline yolo26n_seg_finetune"
                        ))
    parser.add_argument("--output", default="benchmarks/inference_comparison.csv")
    args = parser.parse_args()

    run_benchmark(args.onnx, set(args.nms_free), args.output)
