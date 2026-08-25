# RipCurrent — Cấu trúc dự án

AI VTOL UAV phát hiện rip current (dòng chảy xa bờ) trên các bãi biển Việt Nam.
Bài toán: instance/semantic segmentation, chạy on-device trên Raspberry Pi 5 (AI Kit) và Qualcomm QCS5430.

```
ripcurr/
├── data/           # Dataset (RipVIS, dữ liệu tự thu) — KHÔNG commit vào git
├── configs/        # File cấu hình dataset / model / training / export
├── src/            # Mã nguồn lõi (data pipeline, train, eval, export)
├── scripts/        # Script tiện ích chạy một lần (tải data, convert label, ...)
├── notebooks/      # Jupyter notebook: EDA, prototype, visualize
├── experiments/    # Kết quả các lần train: checkpoint, log — KHÔNG commit
├── models/         # Model đã export/optimize cho edge (ONNX, TFLite, HEF, QNN)
├── deploy/         # Code inference chạy trên thiết bị edge
│   ├── rpi5/       #   Raspberry Pi 5 + AI Kit (Hailo)
│   └── qcs5430/    #   Qualcomm QCS5430 SoC
├── benchmarks/     # Kết quả đo accuracy & latency, bảng so sánh model
└── docs/           # Tài liệu, ghi chú paper, link demo
```

## Phần nào làm việc ở folder nào

| Công việc | Folder |
|---|---|
| Chuẩn bị dữ liệu, convert COCO↔YOLO, sample frame từ video | `src/` (logic) + `scripts/` (CLI) → output vào `data/` |
| Khám phá dữ liệu, vẽ mask, thống kê instance | `notebooks/` |
| Thêm một model mới vào benchmark (YOLO-seg, Mask R-CNN, SparseInst, SAM2, PIDNet, ...) | `configs/` (hyperparam) + `src/` (wrapper train/eval) |
| Train model | chạy từ `src/`, đọc `configs/`, ghi kết quả vào `experiments/<run_name>/` |
| Đánh giá accuracy (AP50, AP[50:95], F1, F2 theo protocol RipVIS) | `src/` + script eval chính thức trong `scripts/ripvis_eval/`, kết quả vào `benchmarks/` |
| Export model sang ONNX → TFLite / Hailo HEF / Qualcomm QNN | `src/` (code export), artifact lưu vào `models/<format>/` |
| Code inference + đo latency trên Raspberry Pi 5 | `deploy/rpi5/` |
| Code inference + đo latency trên QCS5430 | `deploy/qcs5430/` |
| Tổng hợp bảng trade-off accuracy vs. tốc độ vs. số tham số (0.1M–44M) | `benchmarks/` |
| Ghi chú nghiên cứu, hướng dẫn, link demo video | `docs/` |

## Chi tiết từng folder

### `data/`
Dataset RipVIS v1.8.4 (CVPR 2025) sau khi tải và sắp xếp lại:

```
data/ripvis/
├── train/
│   ├── images/             # 14.616 frame đã sample (RipVIS paper)
│   ├── labels/             # 9.623 label YOLO (.txt, polygon) — frame nền không có .txt
│   ├── additional_data/    # Dữ liệu bổ sung từ Dumitriu et al. (CVPRW 2023)
│   │   ├── images/         #   3.773 ảnh (2.466 có nhãn, còn lại là nền)
│   │   └── labels/         #   2.466 label YOLO
│   └── coco_annotations/   # train.json / train_with_additional_data.json / additional_train_data.json
├── val/
│   ├── images/             # 4.349 frame
│   ├── labels/             # 2.861 label YOLO
│   └── coco_annotations/   # val.json
└── test/
    ├── images/             # 31.960 frame trích từ 36 video test theo danh sách chính thức
    └── coco_annotations/   # test_without_annotations.json (KHÔNG có nhãn)
```

Lưu ý quan trọng:
- **Test set không có nhãn công khai** — chấm điểm qua server Codabench của RipVIS. Mọi đánh giá nội bộ (chọn model, ablation) làm trên **val**.
- Tên file: `RipVIS-<video>_<frame>.jpg` (video 3 chữ số, frame 5 chữ số, 0-based); `RipVIS-NR-*` = video không có rip current (negative).
- License **CC BY-NC 4.0** — chỉ dùng phi thương mại, phải ghi nguồn (cite RipVIS CVPR 2025), không redistribute toàn bộ dataset.
- Dữ liệu bay thực tế tự thu ở biển Việt Nam sau này đặt vào `data/<tên_nguồn>/` riêng, không trộn vào `data/ripvis/`.

### `configs/`
Mỗi model / thí nghiệm một file YAML: đường dẫn data, hyperparameter, image size, augmentation, config export (độ phân giải input, quantization INT8, calibration set). Giữ config tách khỏi code để benchmark hàng loạt model chỉ bằng đổi file config.

### `src/`
Package Python chính (cài `pip install -e .`). Gợi ý module con khi code lớn dần: `src/data` (dataset, convert, augment), `src/training` (wrapper cho từng họ model), `src/evaluation` (metric thống nhất AP/F1/F2), `src/export` (ONNX/TFLite/HEF/QNN), `src/utils`.

### `scripts/`
Script chạy một lần hoặc theo đợt: tải dataset, chuẩn bị/convert data, trích frame, đẩy model lên thiết bị. `scripts/ripvis_eval/` chứa 2 script đánh giá chính thức của RipVIS (`compute_coco_ap.py`, `compute_pr_f1_f2.py`) — dùng đúng protocol này khi báo cáo kết quả.

### `notebooks/`
EDA và prototype; đánh số thứ tự (`01_eda_ripvis.ipynb`, ...). Code nào dùng lại ≥2 lần thì chuyển vào `src/`.

### `experiments/`
Mỗi lần train một thư mục `experiments/<ngày>_<model>_<ghi chú>/` chứa checkpoint, log (TensorBoard/W&B), config snapshot, prediction mẫu. Gitignore toàn bộ; chỉ kết quả tổng hợp mới đưa sang `benchmarks/`.

### `models/`
Artifact cuối cùng cho edge, chia theo format: `models/onnx/`, `models/hailo/` (.hef cho Pi 5 AI Kit), `models/qnn/` (context binary/DLC cho QCS5430), `models/tflite/`. Đặt tên kèm nguồn gốc: `yolo11n-seg_640_int8.hef`.

### `deploy/`
Code chạy trên thiết bị thật, tách riêng vì dependency khác hẳn máy train:
- `deploy/rpi5/` — pipeline HailoRT, đọc camera/stream, đo FPS/latency/nhiệt.
- `deploy/qcs5430/` — runtime QNN/SNPE tương ứng.

### `benchmarks/`
Nơi tổng hợp số liệu cuối: bảng accuracy trên val (AP50, AP[50:95], F1, F2), bảng latency/FPS/power trên từng thiết bị, biểu đồ trade-off accuracy–efficiency theo số tham số. Đây là nguồn số liệu cho paper/báo cáo.

### `docs/`
Ghi chú nghiên cứu, quyết định thiết kế, hướng dẫn setup thiết bị, link demo video.
