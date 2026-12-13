# Kế hoạch đồ án: Adversarial SQLi Detection

> **Mục tiêu:** xây dựng và demo hệ thống phát hiện SQL Injection (SQLi) dùng Character-Level CNN kết hợp Reinforcement Learning (RL - Học tăng cường) để xử lý payload bị che giấu (obfuscated).

## 1. Thông tin đồ án

| Mục | Nội dung |
|---|---|
| Học phần | [Điền tên học phần] |
| Giảng viên | [Điền tên giảng viên] |
| Người thực hiện | Phước · [MSSV] |
| Thời hạn | [Ngày nộp/báo cáo] |

## 2. Đầu ra bắt buộc

- [x] Mã nguồn chạy được từ đầu đến cuối.
- [x] Dataset đã được mô tả và chia train/validation/test.
- [x] Baseline và Character-Level CNN có metric Accuracy, Precision, Recall, F1.
- [ ] Tập SQLi bị obfuscate dùng trong kiểm thử offline.
- [x] Mô-đun RL de-obfuscation bản rút gọn.
- [x] Demo nhập payload và hiển thị kết quả/confidence/action RL.
- [x] Slide thuyết trình.
- [x] Báo cáo PDF/Word ngắn.
- [x] Video demo dự phòng.

## 3. Quy tắc chung

- Chỉ dùng dữ liệu công khai và môi trường offline; không thử payload trên hệ thống bên ngoài.
- Chuẩn dữ liệu thống nhất: `payload,label`, với `0 = benign`, `1 = SQLi`.
- Không đưa dataset thô, model checkpoint, kết quả dung lượng lớn lên Git.
- Thực hiện đồ án trên nhánh `main`.
- Cuối ngày rà soát kết quả, metric, vướng mắc và việc hôm sau.

## 4. Checklist theo trình tự thực hiện

### Giai đoạn A - Khởi động (Ngày 1)

**Mục tiêu:** có repository, dữ liệu chuẩn và baseline đầu tiên.

- [ ] Điền thông tin đồ án ở phần 1.
- [x] Thiết lập repository cục bộ để làm việc trên nhánh `main`.
- [x] Thu thập dữ liệu benign và SQLi công khai.
- [x] Làm sạch dữ liệu và xuất `train.csv`, `val.csv`, `test.csv`.
- [x] Tạo baseline TF-IDF character n-gram + Logistic Regression.
- [x] Ghi metric baseline vào [bảng kết quả Ngày 1](DAY1_RESULTS.md).
- [x] Ghi lại định dạng dữ liệu `payload,label` và quy ước nhãn.

**Điều kiện hoàn thành:** chạy được baseline và có ít nhất Accuracy, Recall, F1.

### Giai đoạn B - Character-Level CNN (Ngày 2-3)

**Mục tiêu:** có mô hình phát hiện SQLi chính.

- [x] Tạo character vocabulary và hàm padding/truncation, ban đầu dùng `max_length = 200`.
- [x] Xây Character-Level CNN: Embedding, Conv1D đa tỉ lệ `[1, 3, 5, 7, 9]`, pooling, classifier.
- [x] Train CLCNN và lưu cấu hình thí nghiệm.
- [x] Đánh giá trên test set: Accuracy, Precision, Recall, F1, confusion matrix.
- [x] So sánh baseline và CLCNN bằng một bảng/biểu đồ.
- [x] Xuất hàm `predict(payload)` trả về nhãn và confidence SQLi.

**Điều kiện hoàn thành:** CLCNN chạy được và confidence được sử dụng được bởi các module khác.

### Giai đoạn C - Adversarial test set (Ngày 3-4)

**Mục tiêu:** chứng minh obfuscation làm detector khó phát hiện hơn.

- [ ] Viết phép biến đổi offline: chuẩn hóa case, whitespace, comment, URL encoding/decoding, toán tử tương đương.
- [ ] Sinh các phiên bản obfuscate của SQLi trong test set.
- [ ] Lưu metadata: payload gốc, payload biến đổi, loại biến đổi, số bước, nhãn.
- [x] Chạy CLCNN trên adversarial test set.
- [ ] Vẽ Recall theo từng loại obfuscation và theo số mutation.

**Điều kiện hoàn thành:** có ít nhất một trường hợp CLCNN kém hơn trên dữ liệu obfuscate so với test set chuẩn.

### Giai đoạn D - RL de-obfuscation (Ngày 4-5)

**Mục tiêu:** hiện thực bản rút gọn của RL phòng thủ.

- [x] State: confidence/logit hoặc hidden feature của CLCNN.
- [ ] Action: `remove_comments`, `url_decode`, `normalize_case`, `normalize_whitespace`, `replace_operator`, `skip`.
- [x] Reward: tăng nếu confidence SQLi tăng; thưởng khi nhận diện đúng; phạt action không hiệu quả và vòng lặp quá dài.
- [x] RL chỉ chạy khi confidence của CLCNN thuộc khoảng bất định, ví dụ `[0.4, 0.6]`.
- [x] Giới hạn một episode tối đa 5 action.
- [x] So sánh Recall của CLCNN và CLCNN+RL trên adversarial test set.

**Điều kiện hoàn thành:** demo được ít nhất một payload mà RL đưa confidence SQLi theo hướng đúng hoặc ghi nhận trung thực trường hợp RL chưa cải thiện.

### Giai đoạn E - Hoàn thiện và demo (Ngày 6)

**Mục tiêu:** có sản phẩm trình diễn ổn định.

- [x] Làm UI bằng Streamlit hoặc API bằng FastAPI.
- [x] Demo hiển thị payload, nhãn, confidence CLCNN, RL có được gọi không, action đã dùng, kết quả cuối và latency.
- [x] Thử fine-tune FGM một epoch trên trọng số embedding. [Metric trước/sau](../finetune_metrics.json).
- [x] Chạy ít nhất 1.000 request để đo latency trung bình và P95 nếu có thể.
- [x] Lưu ảnh biểu đồ và bảng kết quả vào `docs/`.
- [x] Quay video demo dự phòng dài 3-5 phút.

Xem [bàn giao Ngày 6](DAY6_RESULTS.md) để mở báo cáo, slide, video và nhật ký kiểm thử.

**Điều kiện hoàn thành:** người không viết code vẫn chạy được demo bằng README.

### Giai đoạn F - Báo cáo và bảo vệ (Ngày 7)

**Mục tiêu:** bảo vệ được toàn bộ quyết định kỹ thuật và kết quả.

- [x] Hoàn thành slide theo thứ tự: vấn đề → mục tiêu → phương pháp → dataset → kết quả → demo → giới hạn → kết luận.
- [x] Hoàn thành báo cáo 8-12 trang.
- [x] Chuẩn bị phần trình bày và câu hỏi cho từng phần của đồ án.
- [ ] Chạy thử demo trên máy dùng để báo cáo.
- [ ] Chuẩn bị video demo, source code và PDF trên USB/cloud.

## 5. Các phần công việc

| Vai trò | Công việc | Bàn giao |
|---|---|---|
| Data & baseline | Dataset, cleaning, split, baseline, thống kê | CSV chuẩn + bảng baseline |
| CNN | CLCNN, training, confidence, evaluation | Model + script train/evaluate |
| RL & adversarial | Obfuscation offline, environment, DQN/RL, reward | Tập adversarial + RL module |
| Demo & report | UI/API, tích hợp, biểu đồ, report, slide | Demo hoàn chỉnh + tài liệu |

## 6. Bảng kết quả phải có

| Mô hình | Test chuẩn: Accuracy | Precision | Recall | F1 | Recall adversarial | Latency trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 99,90% | 100% | 99,72% | 99,86% | Chưa đo | Chưa đo |
| CLCNN | 100% | 100% | 100% | 100% | 22,00% | 3,89 ms với cổng, 0 lượt RL |
| CLCNN + RL Ngày 5 | 100% | 100% | 100% | 100% | 24,67% | Chưa đo riêng lượt có RL |
| CLCNN + luật cố định trong vùng bất định | 100% | 100% | 100% | 100% | 34,00% | Chưa đo |
| CLCNN sau fine-tune FGM | 100% | 100% | 100% | 100% | Chưa đo | Chưa đo |

## 7. Kịch bản demo

1. Nhập benign request: hệ thống dự đoán benign.
2. Nhập SQLi bình thường: CLCNN dự đoán SQLi với confidence cao.
3. Nhập SQLi obfuscate trong tập dữ liệu demo: CLCNN cho confidence bất định hoặc dự đoán sai.
4. Kích hoạt RL: UI hiển thị action de-obfuscation và prediction cuối.
5. Mở bảng/biểu đồ so sánh Recall trước và sau RL.

Xem [kịch bản bảo vệ đã diễn tập bằng phần mềm](../BAO_VE.md). Các mục chưa đánh dấu ở giai đoạn C phản ánh kế hoạch ban đầu. Bản bàn giao có bảng kết quả Ngày 5 theo nhóm kỹ thuật; thiếu các tệp mẫu và log gốc cần để kiểm tra lại từng lượt.

## 8. Checklist trước khi nộp

- [x] `README.md` hướng dẫn cài đặt và chạy demo.
- [ ] Không có secrets, dataset thô, checkpoint hoặc file tạm trong Git.
- [ ] Model và demo chạy lại được từ một máy sạch.
- [ ] Tất cả biểu đồ có tiêu đề, đơn vị và nhãn rõ ràng.
- [x] Bảng kết quả có mô tả dataset/test condition.
- [x] Slide không khẳng định kết quả chưa đo được.
- [ ] Giải thích được pipeline từ input đến output.
- [ ] Có backup source, báo cáo, slide và video demo.
