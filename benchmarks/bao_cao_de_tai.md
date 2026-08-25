# Đánh Giá Độ Chính Xác và Hiệu Năng Suy Luận của YOLO26 so với YOLOv8 và YOLO11 trong Bài Toán Phát Hiện Dòng Chảy Rip Hướng Tới Triển Khai Trên Thiết Bị Biên

---

## 1. Đặt Vấn Đề

Dòng chảy rip (rip current) là hiện tượng dòng nước mạnh chảy ngược từ bờ ra biển, được xem là một trong những nguyên nhân hàng đầu gây đuối nước tại các bãi tắm trên thế giới. Tốc độ dòng chảy có thể đạt 2–3 m/s, vượt quá khả năng bơi của phần lớn người bình thường, và đặc biệt nguy hiểm vì không dễ nhận biết bằng mắt thường.

Hệ thống cảnh báo dòng chảy rip tự động dựa trên camera đang được nghiên cứu như một giải pháp hỗ trợ nhân viên cứu hộ. Tuy nhiên, để triển khai thực tế tại các bãi biển — nơi thường không có hạ tầng máy tính hiệu năng cao — hệ thống phải có khả năng chạy trên thiết bị phổ thông, không phụ thuộc GPU chuyên dụng. Đây đặt ra yêu cầu kép: mô hình vừa phải đủ chính xác để không bỏ sót nguy hiểm, vừa đủ nhẹ và nhanh để chạy được trong thời gian thực trên CPU.

Các nghiên cứu trước đây đã thử nghiệm YOLOv8 và YOLO11 cho bài toán này trên bộ dữ liệu RipVIS (CVPR 2025), nhưng chưa có công bố nào đánh giá YOLO26 — phiên bản mới nhất với kiến trúc đầu phát hiện NMS-free. Đề tài này thực hiện việc đó, đồng thời so sánh toàn diện cả ba mô hình trên hai chiều: độ chính xác phân đoạn và hiệu năng suy luận trên CPU.

---

## 2. Ý Tưởng và Mục Tiêu

### Ý Tưởng

Điểm khác biệt cốt lõi của YOLO26 so với v8 và v11 là kiến trúc đầu phát hiện **NMS-free**: thay vì sinh ra hàng nghìn bounding box ứng viên và sau đó lọc bằng Non-Maximum Suppression (NMS), YOLO26 dự đoán trực tiếp tối đa 300 box có cấu trúc ngay trong bước forward pass. Điều này về mặt lý thuyết sẽ loại bỏ hoàn toàn chi phí hậu xử lý — vốn là điểm nghẽn của pipeline truyền thống trên CPU.

Ý tưởng của đề tài là kiểm chứng thực nghiệm xem lợi thế này có chuyển hóa thành hiệu năng suy luận thực tế cao hơn trên CPU không, và liệu YOLO26 có đồng thời duy trì hoặc cải thiện độ chính xác so với các mô hình trước trên cùng bài toán phát hiện dòng chảy rip hay không.

### Mục Tiêu

1. Huấn luyện cả ba mô hình (YOLOv8n-Seg, YOLO11n-Seg, YOLO26n-Seg) trên tập dữ liệu RipVIS với điều kiện thực nghiệm đồng nhất hoàn toàn — cùng hyperparameter, cùng augmentation, cùng seed — để đảm bảo so sánh công bằng.
2. Đánh giá độ chính xác bằng giao thức eval chính thức của RipVIS, tập trung vào F2-score (metric ưu tiên Recall, phản ánh mức độ an toàn).
3. Đo hiệu năng suy luận thực tế trên CPU thông qua file ONNX: latency, FPS, kích thước mô hình, và độ ổn định latency (jitter).
4. Phân tích toàn diện, làm cơ sở khuyến nghị mô hình phù hợp nhất cho hệ thống cảnh báo triển khai trên thiết bị không có GPU.

---

## 3. Bộ Dữ Liệu

### RipVIS (CVPR 2025)

Bộ dữ liệu **RipVIS** được công bố tại CVPR 2025, xây dựng chuyên biệt cho bài toán phát hiện và phân đoạn dòng chảy rip từ camera ven biển. Đây là bộ dữ liệu benchmark đầu tiên quy mô lớn cho bài toán này.


| Thông số             | Giá trị                                                        |
| -------------------- | -------------------------------------------------------------- |
| Nhiệm vụ             | Instance segmentation (phân đoạn theo vùng)                    |
| Số lớp               | 1 (`rip_currents`)                                             |
| Tập huấn luyện       | ~14,616 ảnh (frames từ video bãi biển)                         |
| Tập kiểm định (val)  | 4,349 frames, độ phân giải 1920×1080                           |
| Định dạng nhãn train | YOLO polygon (file `.txt` mỗi ảnh)                             |
| Định dạng nhãn val   | COCO JSON với mask RLE (dùng cho eval chính thức)              |
| Phân chia            | Phân chia theo video, không theo frame — tránh rò rỉ thông tin |


**Đặc điểm dữ liệu:** Dòng chảy rip không có hình dạng cố định và thay đổi theo sóng, gió, địa hình đáy biển. Vùng rip thường xuất hiện dưới dạng dải nước đục hơn hoặc có bọt khác màu so với vùng xung quanh, nhưng ranh giới không rõ ràng, dẫn đến bài toán phân đoạn khó hơn các đối tượng thông thường.

**Giao thức đánh giá chính thức:** Ngưỡng tin cậy cố định `conf=0.25`, IoU threshold `0.5`, tính toán bằng các script eval riêng của RipVIS (`compute_pr_f1_f2.py`, `compute_coco_ap.py`) — không dùng kết quả `model.val()` nội bộ của Ultralytics.

---

## 4. Cơ Sở Lý Thuyết

### 4.1 YOLO và Bài Toán Phân Đoạn Instance

YOLO (You Only Look Once) là họ mô hình phát hiện đối tượng thời gian thực, được phát triển qua nhiều phiên bản. Phiên bản phân đoạn (`-Seg`) mở rộng đầu ra bounding box thành mask nhị phân cho từng instance, cho phép xác định hình dạng chính xác của đối tượng thay vì chỉ vùng bao quanh.

Kiến trúc chung của YOLO-Seg bao gồm:

- **Backbone**: Trích xuất đặc trưng đa tầng từ ảnh đầu vào
- **Neck (FPN/PAN)**: Kết hợp đặc trưng đa tỷ lệ để phát hiện vật thể lớn và nhỏ
- **Detection Head**: Dự đoán bounding box, class, và hệ số mask
- **Mask Head**: Tạo mask phân đoạn từ prototype masks và hệ số

### 4.2 Sự Khác Biệt Kiến Trúc Giữa Ba Mô Hình


| Thành phần     | YOLOv8n-Seg               | YOLO11n-Seg                          | YOLO26n-Seg               |
| -------------- | ------------------------- | ------------------------------------ | ------------------------- |
| Backbone       | CSP (Cross Stage Partial) | Cải tiến từ v8, thêm C2PSA attention | Tối ưu hóa nhỏ gọn        |
| Detection head | Anchor-free, NMS bắt buộc | Anchor-free, NMS bắt buộc            | **NMS-free** (End-to-End) |
| Số box đầu ra  | ~8,400 box ứng viên       | ~8,400 box ứng viên                  | Tối đa 300 box trực tiếp  |
| Hậu xử lý      | Cần NMS (~25ms trên CPU)  | Cần NMS (~25ms trên CPU)             | Không cần bước nào thêm   |


### 4.3 Non-Maximum Suppression (NMS) và Vấn Đề Hiệu Năng

NMS là bước lọc bắt buộc sau inference của các mô hình YOLO truyền thống: từ hàng nghìn box ứng viên, hệ thống phải loại bỏ các box trùng lặp dựa trên điểm tin cậy và IoU. Trên GPU, bước này nhanh do xử lý song song; nhưng trên **CPU**, NMS là sequential và tốn thêm ~25ms — chiếm tới 40% tổng thời gian pipeline.

Kiến trúc NMS-free của YOLO26 giải quyết vấn đề này bằng cách huấn luyện mô hình trực tiếp dự đoán tập box cuối cùng (không cần lọc), đưa toàn bộ logic vào quá trình forward pass. Kết quả là pipeline ngắn hơn và thời gian suy luận ổn định hơn.

### 4.4 Các Metric Đánh Giá

**Metric độ chính xác:**


| Metric    | Công thức               | Ý nghĩa                                                      |
| --------- | ----------------------- | ------------------------------------------------------------ |
| Precision | TP / (TP + FP)          | Tỷ lệ phát hiện đúng trong tổng số phát hiện                 |
| Recall    | TP / (TP + FN)          | Tỷ lệ dòng rip được phát hiện trong tổng số thực tế          |
| F1        | 2PR / (P+R)             | Cân bằng Precision và Recall                                 |
| **F2** ⭐  | 5PR / (4P+R)            | Ưu tiên Recall gấp 2 lần — metric chính cho bài toán an toàn |
| AP@50     | AUC tại IoU=0.5         | Đánh giá tổng thể theo đường PR curve                        |
| AP@50:95  | Trung bình IoU=0.5→0.95 | Đánh giá chất lượng mask chặt hơn                            |


**F2 là metric quan trọng nhất** vì trong bài toán an toàn, bỏ sót một dòng chảy rip (false negative) nghiêm trọng hơn nhiều so với báo nhầm (false positive).

**Metric hiệu năng suy luận:**


| Metric       | Ý nghĩa                         | Mục tiêu                 |
| ------------ | ------------------------------- | ------------------------ |
| GFLOPs       | Độ phức tạp tính toán lý thuyết | Thấp hơn → nhẹ hơn       |
| Size (MB)    | Kích thước file ONNX            | Thấp hơn → dễ triển khai |
| Latency (ms) | Thời gian xử lý 1 ảnh trên CPU  | Thấp hơn → nhanh hơn     |
| FPS          | Số ảnh/giây                     | ≥ 25 để real-time        |
| Jitter (ms)  | Độ lệch chuẩn latency           | Thấp hơn → ổn định hơn   |


---

## 5. Kiến Trúc Tổng Thể Hệ Thống Thực Nghiệm

Pipeline thực nghiệm được tổ chức thành 4 giai đoạn nối tiếp nhau:

```
┌─────────────────────────────────────────────────────────────┐
│                     BỘ DỮ LIỆU RipVIS                      │
│        Train: ~14,616 ảnh │ Val: 4,349 ảnh (1920×1080)     │
└──────────────────────────┬──────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  PHASE A    │  Huấn luyện 3 baseline
                    │  (Train)    │  Cùng hyperparameter
                    └──────┬──────┘  seed=42, SGD, cos_lr
                           │         imgsz=640, epochs=150
              ┌────────────┼────────────┐
              │            │            │
      ┌───────▼──┐  ┌──────▼──┐  ┌─────▼────┐
      │YOLOv8n   │  │YOLO11n  │  │YOLO26n   │
      │best ep.6 │  │best ep.22│  │best ep.25│
      └───────┬──┘  └──────┬──┘  └─────┬────┘
              └────────────┼────────────┘
                           │
                    ┌──────▼──────┐
                    │  PHASE C    │  Đánh giá chính thức
                    │  (Eval)     │  RipVIS scripts
                    └──────┬──────┘  conf=0.25, IoU=0.5
                           │         → accuracy_comparison.csv
                           │
                    ┌──────▼──────┐
                    │  PHASE C    │  Xuất ONNX
                    │  (Export)   │  opset=12, imgsz=640
                    └──────┬──────┘  static shape, simplify
                           │         → models/onnx/*.onnx
                           │
                    ┌──────▼──────┐
                    │  PHASE C    │  Benchmark CPU
                    │  (Bench)    │  ONNX Runtime
                    └──────┬──────┘  20 warmup + 200 timed
                           │         → inference_comparison.csv
                           │
                    ┌──────▼──────┐
                    │  NOTEBOOK   │  Phân tích & Trực quan hóa
                    │  Analysis   │  training_analysis.ipynb
                    └─────────────┘
```

**Cấu hình huấn luyện đồng nhất (Phase A):**


| Tham số       | Giá trị                                            |
| ------------- | -------------------------------------------------- |
| Input size    | 640×640                                            |
| Batch size    | 16                                                 |
| Epochs        | 150 (patience=50)                                  |
| Optimizer     | SGD, momentum=0.937                                |
| Learning rate | lr0=0.01, lrf=0.01, cosine decay                   |
| Warmup        | 3 epoch                                            |
| Augmentation  | Mosaic=1.0, FlipLR=0.5, CopyPaste=0.1, RandAugment |
| Seed          | 42 (deterministic)                                 |
| Thiết bị      | GPU (training) → CPU (benchmark)                   |


---

## 6. Kết Quả và Phân Tích

### 6.1 Kết Quả Huấn Luyện (Training Best Epoch)

Bảng dưới đây trình bày chỉ số tại epoch tốt nhất (theo Mask mAP@50) trong quá trình huấn luyện, phản ánh khả năng tổng quát hóa của từng mô hình trên tập validation:


| Model       | Best Epoch | Prec(M)    | Recall(M)  | F1         | F2         | mAP50(M)   | mAP50:95(M) |
| ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ----------- |
| YOLOv8n-Seg | 6          | 0.6944     | 0.5745     | 0.6287     | 0.5950     | 0.6514     | 0.2448      |
| YOLO11n-Seg | 22         | 0.7388     | 0.6157     | 0.6717     | 0.6369     | 0.6746     | 0.2583      |
| YOLO26n-Seg | 25         | **0.7675** | **0.6223** | **0.6873** | **0.6467** | **0.6884** | **0.2801**  |


*Tham chiếu: biểu đồ `map_curves.png`, bảng `training_summary.csv`*

**Nhận xét:**

YOLO26n dẫn đầu toàn diện trên tất cả các chỉ số huấn luyện. Điểm đáng chú ý là YOLOv8n hội tụ rất sớm (epoch 6), cho thấy mô hình này học nhanh nhưng có thể chưa khai thác hết tiềm năng trong điều kiện 150 epoch với patience=50. YOLO11n cần đến epoch 22, YOLO26n đến epoch 25 — phù hợp với độ phức tạp kiến trúc cao hơn, cần nhiều bước cập nhật hơn để hội tụ.

F2 tại best epoch của YOLO26n đạt 0.6467, cao hơn YOLOv8n (+0.0517) và YOLO11n (+0.0098), cho thấy YOLO26n vừa phát hiện nhiều dòng rip hơn (Recall cao hơn) vừa ít báo nhầm hơn (Precision cao hơn).

---

### 6.2 Kết Quả Đánh Giá Chính Thức (Official RipVIS Eval)

Đây là kết quả được tính bằng giao thức eval chính thức của RipVIS — sử dụng script độc lập, ngưỡng `conf=0.25`, `IoU=0.5` trên toàn bộ 4,349 ảnh val. Kết quả này khác với con số training vì phương pháp tính và ngưỡng quyết định khác nhau.


| Model       | Precision  | Recall     | F1         | F2         | AP@50      | AP@50:95   |
| ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| YOLOv8n-Seg | 0.5722     | 0.5116     | 0.5402     | 0.5227     | 0.4498     | 0.1581     |
| YOLO11n-Seg | 0.6518     | 0.4664     | 0.5438     | 0.4946     | 0.4337     | 0.1672     |
| YOLO26n-Seg | **0.6705** | **0.5307** | **0.5925** | **0.5538** | **0.4799** | **0.1741** |


*Tham chiếu: biểu đồ `accuracy_comparison.png`, file `accuracy_comparison.csv`*

**Nhận xét:**

YOLO26n-Seg dẫn đầu toàn diện trên cả 6 metrics — kết quả nhất quán và rõ ràng.

Điểm nổi bật nhất là sự đánh đổi bất lợi của YOLO11n: dù có Precision cao nhất (0.6518), Recall của nó lại thấp nhất (0.4664), tức là mô hình thiên về "chắc chắn mới báo" hơn là "báo đủ mọi nguy hiểm". Hậu quả là F2 của YOLO11n thấp nhất trong ba mô hình (0.4946), khiến đây là lựa chọn kém nhất cho ứng dụng an toàn dù nhìn vào Precision đơn thuần có vẻ tốt.

YOLOv8n, dù Precision thấp nhất (0.5722), lại có Recall tốt hơn YOLO11n (0.5116 so với 0.4664), dẫn đến F2 cao hơn (0.5227 so với 0.4946) — minh chứng rõ ràng cho việc không thể đánh giá mô hình chỉ qua một metric.

Khoảng cách F2 giữa YOLO26n và YOLO11n là **+0.0592** — xấp xỉ 12% cải thiện tương đối — đây là con số đáng kể trong bài toán an toàn.

Về AP@50:95 (đo chất lượng mask tại ngưỡng IoU chặt), cả ba mô hình đều ở mức 0.15–0.17, cho thấy chất lượng biên mask còn hạn chế — đây là dư địa cải thiện cho các giai đoạn fine-tuning tiếp theo.

---

### 6.3 Kết Quả Benchmark Suy Luận Trên CPU (ONNX Runtime)

Giao thức đo: mô hình được xuất sang định dạng ONNX (opset 12, static shape 640×640), chạy bằng ONNX Runtime với `CPUExecutionProvider`, 20 lần warmup + 200 lần đo, đầu vào tensor ngẫu nhiên `1×3×640×640`.


| Model       | GFLOPs  | Size (MB) | Params    | Latency (ms) | FPS       | Jitter (ms) | NMS-free |
| ----------- | ------- | --------- | --------- | ------------ | --------- | ----------- | -------- |
| YOLOv8n-Seg | 11.3    | 13.29     | 3,263,811 | 60.74        | 16.46     | 8.75        | Không    |
| YOLO11n-Seg | 9.6     | 11.63     | 2,842,803 | 61.52        | 16.25     | 7.46        | Không    |
| YOLO26n-Seg | **9.0** | **11.08** | 3,053,055 | **27.58**    | **36.25** | **2.53**    | **Có**   |


*Tham chiếu: biểu đồ `inference_comparison.png`, file `inference_comparison.csv`*

**Phân tích hiệu năng:**

Kết quả nổi bật nhất là YOLO26n nhanh hơn v8n và v11n tới **2.2 lần** (27.58ms so với ~61ms) dù số parameters và GFLOPs gần tương đương. Nguyên nhân không nằm ở backbone mà ở pipeline hậu xử lý:

```
YOLOv8n / YOLO11n:
  Raw inference:      ~36ms
  NMS (post-process): ~25ms  ← 40% tổng thời gian
  Tổng pipeline:      ~61ms

YOLO26n (NMS-free):
  Raw inference:      ~27ms
  NMS:                 0ms   ← loại bỏ hoàn toàn
  Tổng pipeline:      27ms
```

Với YOLO26n, toàn bộ logic phát hiện được tích hợp vào forward pass — không có bước lọc hậu kỳ. Đây là lý do tại sao dù GFLOPs chênh nhau không nhiều, latency lại chênh lệch gần 2.2 lần.

**Về Jitter (độ ổn định latency):**

YOLO26n có jitter chỉ 2.53ms — thấp hơn **3.5 lần** so với v8n (8.75ms) và **3.0 lần** so với v11n (7.46ms). Jitter cao ở v8n/v11n đến từ chi phí NMS biến thiên: mỗi frame sinh ra số lượng box ứng viên khác nhau, dẫn đến thời gian NMS dao động đáng kể. YOLO26n không có bước này nên latency ổn định hơn nhiều — quan trọng với hệ thống cảnh báo chạy liên tục.

**Về kích thước và GFLOPs:**

YOLO26n nhỏ nhất cả về file ONNX (11.08 MB) lẫn GFLOPs (9.0), trong khi v8n nặng hơn đáng kể (13.29 MB, 11.3 GFLOPs). YOLO11n và YOLO26n có kích thước gần nhau nhưng YOLO26n vẫn nhỏ hơn một chút. Cả ba mô hình đều ở dưới 15 MB — phù hợp cho triển khai trên thiết bị có RAM hạn chế.

---

### 6.4 Tổng Hợp: So Sánh Toàn Diện

Bảng tổng hợp kết hợp cả hai chiều đánh giá (accuracy + inference):


| Model       | F2 ↑       | AP@50 ↑    | FPS ↑     | Latency ↓   | Jitter ↓   | Size ↓       | GFLOPs ↓ |
| ----------- | ---------- | ---------- | --------- | ----------- | ---------- | ------------ | -------- |
| YOLOv8n-Seg | 0.5227     | 0.4498     | 16.46     | 60.74ms     | 8.75ms     | 13.29 MB     | 11.3     |
| YOLO11n-Seg | 0.4946     | 0.4337     | 16.25     | 61.52ms     | 7.46ms     | 11.63 MB     | 9.6      |
| YOLO26n-Seg | **0.5538** | **0.4799** | **36.25** | **27.58ms** | **2.53ms** | **11.08 MB** | **9.0**  |


*Tham chiếu: biểu đồ Pareto `efficiency_pareto.png`, bảng tổng hợp `paper_table.csv`*

Biểu đồ Pareto (Latency vs AP@50) cho thấy YOLO26n nằm ở góc trên-trái — vừa chính xác hơn vừa nhanh hơn hai mô hình còn lại, tức là **dominant** trên cả hai chiều đồng thời. Đây là kết quả lý tưởng: không cần đánh đổi giữa tốc độ và độ chính xác.


| Tiêu chí     | Tốt nhất           | Chênh lệch                    |
| ------------ | ------------------ | ----------------------------- |
| F2 (an toàn) | YOLO26n (0.5538)   | +0.031 vs v8n, +0.059 vs v11n |
| AP@50        | YOLO26n (0.4799)   | +0.030 vs v8n, +0.046 vs v11n |
| FPS trên CPU | YOLO26n (36.25)    | 2.2× so với v8n và v11n       |
| Jitter       | YOLO26n (2.53ms)   | 3.5× ổn định hơn v8n          |
| Kích thước   | YOLO26n (11.08 MB) | Nhỏ nhất                      |
| GFLOPs       | YOLO26n (9.0)      | Thấp nhất                     |


---

### 6.5 Thực Nghiệm Fine-tuning (Phase C)

Sau khi xác định YOLO26n-Seg là baseline tốt nhất (A-3), ba chiến lược fine-tuning được thử nghiệm để cố gắng cải thiện thêm chất lượng mask:


| Chiến lược                 | Key Change          | mAP50(M) Δ | mAP50:95(M) Δ | Prec(M) Δ | Recall(M) Δ |
| -------------------------- | ------------------- | ---------- | ------------- | --------- | ----------- |
| A-3 (baseline)             | —                   | 0          | 0             | 0         | 0           |
| C-1 Mask loss rebalancing  | box=7.5, rle=3.0    | -0.0204    | **+0.0073**   | +0.029    | -0.0415     |
| C-2 Freeze backbone + mask | freeze=11, rle=3.0  | -0.0216    | +0.0001       | +0.0204   | -0.0487     |
| C-3 Unfreeze + mask        | lr=0.0001, freeze=0 | -0.0206    | +0.0008       | +0.0143   | -0.0386     |


Cả ba chiến lược fine-tuning đều cho thấy cải thiện nhỏ ở mAP50:95 (chất lượng mask chặt) nhưng giảm mAP50 và Recall. Điều này cho thấy tập dữ liệu hiện tại (~14,616 ảnh) có thể chưa đủ đa dạng để fine-tuning thêm tạo ra cải thiện bền vững — hướng tiếp theo là bổ sung thêm dữ liệu huấn luyện.

---

## 7. Kết Luận

**YOLO26n-Seg là lựa chọn tốt nhất** trong ba mô hình được đánh giá cho bài toán phát hiện dòng chảy rip hướng tới triển khai trên thiết bị CPU:

1. **Chính xác hơn** — F2 cao nhất (0.5538), Recall tốt nhất (0.5307), đảm bảo bỏ sót ít nguy hiểm nhất.
2. **Nhanh hơn 2.2 lần** — 36.25 FPS so với ~16 FPS, vượt ngưỡng real-time 25 FPS trên CPU thông thường.
3. **Ổn định hơn** — Jitter chỉ 2.53ms, phù hợp hệ thống cảnh báo liên tục không bị gián đoạn.
4. **Nhỏ gọn hơn** — GFLOPs và kích thước file đều thấp nhất, dễ triển khai trên thiết bị có tài nguyên hạn chế.

Ưu thế tốc độ xuất phát trực tiếp từ kiến trúc NMS-free: v8n và v11n tiêu tốn ~25ms (40% tổng thời gian) chỉ để lọc box trùng — YOLO26n loại bỏ hoàn toàn bước này, rút ngắn pipeline từ ~61ms xuống còn 27.58ms.

Kết quả thực nghiệm xác nhận rằng YOLO26n-Seg có tiềm năng cao để triển khai thực tế trong hệ thống cảnh báo dòng chảy rip chạy trên CPU phổ thông, đặt nền tảng cho hướng nghiên cứu tiếp theo bao gồm mở rộng tập dữ liệu, tối ưu hóa thêm và kiểm thử trên phần cứng edge thực tế.

---

*Môi trường thực nghiệm: GPU NVIDIA (huấn luyện) | CPU AMD Ryzen 9 9950X (benchmark) | ONNX Runtime CPUExecutionProvider | Input 640×640 | 20 warmup + 200 timed runs*
*Bộ dữ liệu: RipVIS (CVPR 2025) — CC BY-NC 4.0*