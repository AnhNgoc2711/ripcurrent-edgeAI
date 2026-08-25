# Đánh Giá Hiệu Năng Suy Luận Trên CPU cho Bài Toán Phát Hiện Dòng Chảy Rip: Nền Tảng Triển Khai Tại Thiết Bị Biên

## 1. Tổng Quan

Báo cáo này đánh giá khả năng **suy luận thực tế trên CPU** của ba kiến trúc YOLO nhỏ gọn được huấn luyện trên tập dữ liệu **RipVIS** (phân đoạn dòng chảy rip current). Mục tiêu không chỉ là so sánh độ chính xác mà còn xác định model nào phù hợp nhất để triển khai trên **thiết bị xử lý tại biên (edge devices)** — nơi không có GPU chuyên dụng và tài nguyên tính toán bị giới hạn.


| Model           | Kiến trúc                                      |
| --------------- | ---------------------------------------------- |
| **YOLOv8n-Seg** | Backbone CSP, đầu phân đoạn cổ điển            |
| **YOLO11n-Seg** | Kiến trúc cải tiến từ v8, thêm C2PSA attention |
| **YOLO26n-Seg** | NMS-free head — không cần bước lọc hậu kỳ      |


Tất cả được đánh giá trên **CPU (AMD Ryzen 9 9950X)** với ảnh đầu vào 640×640 thông qua ONNX Runtime.

---

## 2. Giải Thích Các Thông Số Đánh Giá

### 2.1 Thông Số Độ Chính Xác


| Thông số       | Công thức                   | Ý nghĩa                                                             | Ưu tiên cao khi                            |
| -------------- | --------------------------- | ------------------------------------------------------------------- | ------------------------------------------ |
| **Precision**  | TP / (TP + FP)              | Trong số vùng model phát hiện là rip, bao nhiêu % thực sự đúng      | Muốn giảm báo động giả                     |
| **Recall**     | TP / (TP + FN)              | Trong số rip thực sự có trong ảnh, model phát hiện được bao nhiêu % | Muốn giảm bỏ sót nguy hiểm                 |
| **F1-Score**   | 2PR / (P + R)               | Trung bình điều hòa giữa Precision và Recall, cân bằng hai chiều    | Precision và Recall quan trọng ngang nhau  |
| **F2-Score** ⭐ | 5PR / (4P + R)              | Giống F1 nhưng ưu tiên Recall gấp đôi Precision                     | Bỏ sót nghiêm trọng hơn báo nhầm           |
| **AP@50**      | AUC tại IoU=0.5             | Diện tích dưới đường Precision-Recall ở ngưỡng phát hiện vừa phải   | Đánh giá tổng thể khả năng phát hiện       |
| **AP@50:95**   | AUC trung bình IoU=0.5→0.95 | Đánh giá chất lượng định vị mask chặt hơn                           | Quan trọng khi cần phân đoạn chính xác cao |


> **Lưu ý:** F2 là thông số quan trọng nhất cho bài toán an toàn — bỏ sót một dòng chảy rip nguy hiểm (false negative) nghiêm trọng hơn nhiều so với cảnh báo nhầm (false positive).

### 2.2 Thông Số Hiệu Năng Suy Luận CPU


| Thông số    | Đơn vị        | Ý nghĩa                                                                                         | Mục tiêu                    |
| ----------- | ------------- | ----------------------------------------------------------------------------------------------- | --------------------------- |
| **GFLOPs**  | Giga FLOP/ảnh | Số phép tính lý thuyết cần xử lý 1 ảnh — đo độ phức tạp kiến trúc, độc lập phần cứng            | Càng thấp càng nhẹ          |
| **Size**    | MB            | Kích thước file ONNX — ảnh hưởng đến RAM cần thiết khi triển khai                               | Càng nhỏ càng dễ triển khai |
| **Latency** | ms/ảnh        | Thời gian xử lý toàn bộ pipeline 1 ảnh (inference + NMS nếu có) — con số thực tế khi triển khai | Càng thấp càng tốt          |
| **FPS**     | ảnh/giây      | Số ảnh xử lý được trong 1 giây = 1000 / latency                                                 | ≥ 25 để real-time           |
| **Jitter**  | ms            | Độ lệch chuẩn latency qua 200 lần đo — đo tính ổn định                                          | Càng thấp càng ổn định      |


---

## 3. Kết Quả Đánh Giá Chính Thức (Official RipVIS Eval)

Tham chiếu: biểu đồ Section 7 — accuracy_comparison.png


| Model       | Precision | Recall | F1     | F2     | AP@50  | AP@50:95 |
| ----------- | --------- | ------ | ------ | ------ | ------ | -------- |
| YOLOv8n-Seg | 0.5722    | 0.5116 | 0.5402 | 0.5227 | 0.4498 | 0.1581   |
| YOLO11n-Seg | 0.6518    | 0.4664 | 0.5438 | 0.4946 | 0.4337 | 0.1672   |
| YOLO26n-Seg | 0.6705    | 0.5307 | 0.5925 | 0.5538 | 0.4799 | 0.1741   |


**Nhận xét:**

YOLO26n-Seg dẫn đầu trên cả 6 metrics, tuy nhiên mức chênh lệch không đồng đều giữa các thông số cho thấy từng model có điểm mạnh yếu riêng biệt.

Về **Precision**, cả ba model đều ở mức chấp nhận được (0.57–0.67), nhưng có xu hướng đánh đổi rõ ràng với Recall: YOLO11n-Seg đạt Precision cao nhất (0.6518) nhưng đổi lại Recall thấp nhất (0.4664) — tức là model thiên về "chắc chắn mới báo" hơn là "báo đủ mọi nguy hiểm". Trong bài toán an toàn, đây là hướng đánh đổi bất lợi.

Về **Recall**, YOLO26n-Seg đạt 0.5307, cao hơn YOLOv8n (0.5116) và vượt trội so với YOLO11n (0.4664). Khoảng cách Recall giữa YOLO11n và hai model còn lại (~0.05–0.07) là đáng kể — tương đương với việc YOLO11n bỏ sót thêm khoảng 1 trong 15 dòng chảy rip so với YOLO26n.

Về **F2**, thông số phản ánh đúng nhất tầm quan trọng của Recall trong bài toán an toàn: YOLO26n đạt 0.5538, cao hơn YOLOv8n +0.031 và YOLO11n +0.059. Đặc biệt, dù YOLO11n có Precision cao hơn YOLOv8n, F2 của nó lại thấp nhất (0.4946) — cho thấy Recall kém đã kéo tụt F2 đáng kể.

Về **AP@50 và AP@50:95**, YOLO26n dẫn đầu (0.4799 / 0.1741), nhưng ba model đều ở mức AP@50:95 thấp (0.15–0.17). Đây là chỉ số phản ánh chất lượng phân đoạn mask tại ngưỡng IoU chặt — cho thấy cả ba model còn dư địa cải thiện về độ chính xác biên mask, có thể bổ sung qua fine-tuning thêm dữ liệu.

---

## 4. Kết Quả Tốc Độ Suy Luận Trên CPU

Tham chiếu: biểu đồ Section 8 — inference_comparison.png, Section 9 — efficiency_pareto.png


| Model       | GFLOPs | Size (MB) | Latency (ms) | FPS   | Jitter (ms) | NMS-free |
| ----------- | ------ | --------- | ------------ | ----- | ----------- | -------- |
| YOLOv8n-Seg | 11.3   | 13.29     | 60.74        | 16.46 | 8.75        | Không    |
| YOLO11n-Seg | 9.6    | 11.63     | 61.52        | 16.25 | 7.46        | Không    |
| YOLO26n-Seg | 9.0    | 11.08     | 27.58        | 36.25 | 2.53        | Có       |


**Phân tích chi tiết:**

Kết quả đáng chú ý nhất là YOLO26n nhanh hơn v8n/v11n tới **2.2 lần** (27.58ms vs ~61ms) dù ba model có số lượng params và GFLOPs gần tương đương. Nguyên nhân không nằm ở sức mạnh tính toán backbone mà ở **kiến trúc đầu ra**.

YOLOv8n và YOLO11n sử dụng đầu phát hiện truyền thống: sau khi backbone chạy xong (~36ms), hệ thống phải thực hiện thêm bước **Non-Maximum Suppression (NMS)** để lọc bỏ các bounding box trùng lặp. Trên CPU, bước NMS này tốn thêm ~25ms — chiếm tới **40% tổng thời gian xử lý**. Đây là chi phí hậu kỳ bắt buộc của kiến trúc truyền thống.

YOLO26n thiết kế lại đầu ra theo hướng NMS-free: thay vì sinh ra 8,400 box ứng viên rồi lọc lại, model trực tiếp dự đoán tối đa 300 box có cấu trúc ngay trong quá trình forward pass. Kết quả là **toàn bộ pipeline chỉ mất 27.58ms**, không có thêm bước nào sau đó.

**Jitter** là chỉ số thể hiện mức độ ổn định của latency theo thời gian — quan trọng với hệ thống cảnh báo chạy liên tục. Jitter cao đồng nghĩa với việc latency dao động lớn giữa các frame, có thể gây ra những khoảnh khắc xử lý chậm đột ngột. YOLO26n có jitter chỉ **2.53ms**, thấp hơn 3.5× so với v8n (8.75ms) và 3× so với v11n (7.46ms). Với v8n/v11n, jitter cao chủ yếu đến từ bước NMS — chi phí NMS dao động tùy thuộc vào số lượng box được sinh ra mỗi frame, trong khi YOLO26n không có bước này nên latency ổn định hơn nhiều.

**GFLOPs và kích thước** của YOLO26n cũng nhỏ nhất trong ba model (9.0 GFLOPs, 11.08 MB), cho thấy kiến trúc được thiết kế nhỏ gọn và tối ưu hơn, phù hợp với mục tiêu triển khai trên thiết bị có tài nguyên hạn chế.

---

## 5. Tổng Hợp: Bức Tranh Toàn Cảnh

Tham chiếu: biểu đồ Section 9 — Efficiency Pareto Plot

Biểu đồ Pareto (Latency vs AP@50) cho thấy YOLO26n nằm ở góc trên-trái — đồng thời chính xác hơn VÀ nhanh hơn, tức là dominant hai model còn lại trên cả hai chiều.


| Tiêu chí     | Tốt nhất                                |
| ------------ | --------------------------------------- |
| F2 (an toàn) | YOLO26n (+0.031 vs v8n, +0.059 vs v11n) |
| FPS CPU      | YOLO26n (36.2 vs ~16 của hai model kia) |
| Jitter       | YOLO26n (2.53ms vs 7-9ms)               |
| Kích thước   | YOLO26n (11.08 MB)                      |
| GFLOPs       | YOLO26n (9.0)                           |


---

## 6. Kết Luận

**YOLO26n-Seg là lựa chọn tối ưu** cho bài toán phát hiện dòng chảy rip trên CPU theo mọi tiêu chí:

1. **Chính xác hơn** — F2 cao nhất (0.5538), Recall tốt nhất (0.5307) → bỏ sót ít nguy hiểm nhất.
2. **Nhanh hơn 2.2×** — 36.2 FPS vs ~16 FPS, đạt ngưỡng real-time trên CPU thông thường.
3. **Ổn định hơn** — Jitter chỉ 2.53ms, phù hợp hệ thống cảnh báo liên tục.
4. **Nhỏ gọn hơn** — GFLOPs và size đều thấp nhất, dễ triển khai trên thiết bị biên.

Ưu thế tốc độ của YOLO26n đến từ thiết kế NMS-free: các model v8n/v11n mất ~25ms (40% tổng thời gian) chỉ để lọc box trùng — YOLO26n loại bỏ hoàn toàn bước này thông qua kiến trúc đầu ra có cấu trúc sẵn.

---

