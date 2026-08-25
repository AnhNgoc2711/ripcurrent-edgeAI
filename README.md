# RipCurr

So sánh **YOLOv8n-Seg / YOLO11n-Seg / YOLO26n-Seg** trên [RipVIS](https://ripvis.github.io/) (CVPR 2025) — phân đoạn dòng rip, hướng tới chạy trên CPU và NPU biên.

YOLO26n-Seg **NMS-free**: chính xác hơn và nhanh hơn hai baseline khi huấn luyện cùng điều kiện.

## Thiết bị

| Vai trò | Phần cứng |
|---|---|
| Huấn luyện | GPU NVIDIA |
| Benchmark CPU | AMD Ryzen 9 9950X (ONNX Runtime, FP32, 640×640) |
| Biên | Raspberry Pi 5 (CPU ARM) |
| NPU | Raspberry Pi 5 + Hailo-8 AI Kit (INT8) |

## Độ chính xác (RipVIS, conf=0.25)

| Model | Precision | Recall | F2 | AP@50 |
|---|---:|---:|---:|---:|
| YOLOv8n-Seg | 0.572 | 0.512 | 0.523 | 0.450 |
| YOLO11n-Seg | 0.652 | 0.466 | 0.495 | 0.434 |
| **YOLO26n-Seg** | **0.671** | **0.531** | **0.554** | **0.480** |

## Hiệu năng

| Model | Desktop CPU | RPi5 CPU | RPi5 + Hailo-8 |
|---|---|---|---|
| YOLOv8n-Seg | 60.7 ms / 16.5 FPS | 328 ms / 3.0 FPS | **5.1 ms / 196 FPS** |
| YOLO11n-Seg | 61.5 ms / 16.3 FPS | 327 ms / 3.1 FPS | 8.7 ms / 115 FPS |
| **YOLO26n-Seg** | **27.6 ms / 36.3 FPS** | **195 ms / 5.1 FPS** | 10.1 ms / 99 FPS |

- **CPU-only** → YOLO26n-Seg (bỏ NMS, nhanh ~2.2× trên desktop, ~1.7× trên Pi 5).
- **Có Hailo-8** → YOLOv8n-Seg (196 FPS). Cả ba model đều ≥ 99 FPS.

Biểu đồ: `benchmarks/accuracy_comparison.png`, `benchmarks/inference_comparison.png`.

## Chạy

Python ≥ 3.10. Đặt RipVIS vào `data/ripvis/`. GPU khuyến nghị khi train.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install torch torchvision   # chọn CUDA phù hợp
pip install -e . -r requirements.txt
```

Windows nếu `pycocotools` lỗi compiler: `pip install pycocotools-windows`.

```bash
# Kiểm tra pipeline
python -m src.training.train \
    --config configs/train/yolov8n_seg_baseline.yaml \
    --extra-config configs/train/_smoke_test.yaml

# Train 3 baseline
python -m src.training.train --config configs/train/yolov8n_seg_baseline.yaml
python -m src.training.train --config configs/train/yolo11n_seg_baseline.yaml
python -m src.training.train --config configs/train/yolo26n_seg_baseline.yaml

# Đánh giá (thay YYYYMMDD bằng thư mục trong experiments/)
python -m src.evaluation.predict \
    --weights experiments/YYYYMMDD_yolo26n_seg_baseline/weights/best.pt \
    --output  experiments/YYYYMMDD_yolo26n_seg_baseline/predictions_val.json

python -m src.evaluation.accuracy_report \
    --experiments experiments/YYYYMMDD_yolov8n_seg_baseline \
                  experiments/YYYYMMDD_yolo11n_seg_baseline \
                  experiments/YYYYMMDD_yolo26n_seg_baseline \
    --output benchmarks/accuracy_comparison.csv

# Xuất ONNX + đo CPU
python -m src.export.onnx_export \
    --weights experiments/YYYYMMDD_yolo26n_seg_baseline/weights/best.pt \
    --name yolo26n_seg_baseline

python scripts/benchmark_inference.py \
    --onnx models/onnx/yolo26n_seg_baseline_640_op12.onnx \
    --output benchmarks/inference_comparison.csv
```

Notebook: `notebooks/training_analysis.ipynb`. Dataset RipVIS: **CC BY-NC 4.0**.
