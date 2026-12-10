# Kết quả và bàn giao Ngày 4

## TV2 và TV3 — Giao diện CNN và môi trường chuẩn hóa

`NormalizationEnvironment` dùng hàm `CNNPredictor.predict` hiện có. Mỗi instance xử lý một đầu vào. Người gọi chọn thao tác theo `observation`, gồm nhãn CNN, điểm softmax lớp SQLi và số thao tác còn lại. Confidence được dùng trực tiếp để theo dõi thay đổi qua từng bước. Điểm này chưa được hiệu chỉnh thành xác suất.

| Thành phần | Quy ước |
|---|---|
| Điều kiện vào lượt | Confidence ban đầu thuộc `[0.4, 0.6]`, tính cả hai đầu mút. Ngoài vùng này, `stop_reason` là `outside_uncertainty_band`. |
| Thao tác | `url_decode`, `remove_comments`, `normalize_case`, `normalize_whitespace`, `skip`. Chuẩn hóa URL hoặc SQLite cần ngữ cảnh do nguồn cung cấp. URL được giải mã tối đa một lần trong một lượt. |
| Reward | Confidence SQLi sau bước trừ confidence trước bước nếu văn bản thay đổi. Thao tác bị bỏ qua vì thiếu ngữ cảnh hoặc giữ nguyên văn bản nhận `-0.01`. Lệnh `skip` kết thúc lượt với reward bằng 0. |
| Giới hạn | Tối đa 5 thao tác. `step(action)` trả văn bản và dự đoán trước/sau, reward và lý do dừng nếu lượt kết thúc. |

```mermaid
flowchart TD
    A["Form nhập giá trị HTTP"] --> B["CNN trả nhãn và confidence"]
    B --> C["Demo hiển thị kết quả và vị trí so với vùng 40–60%"]
    B --> D["Giao diện môi trường kiểm tra confidence ban đầu"]
    D -->|Trong vùng| E["Môi trường áp dụng thao tác do bên gọi chọn"]
    D -->|Ngoài vùng| F["Kết thúc lượt, giữ dự đoán CNN"]
    G["Mẫu benign SQLite có ngữ cảnh và chuỗi thao tác cố định"] --> E
    E --> H["CNN chấm lại khi văn bản thay đổi"]
    H --> I["Ghi văn bản, confidence và reward trước/sau"]
    I -->|Còn lượt| E
    I -->|Skip hoặc đủ 5 thao tác| J["Kết thúc lượt"]
```

## TV1 — Phân bố confidence và mẫu demo

Checkpoint `results/cnn/best.pt` được kiểm tra trên toàn bộ `data/processed/test.csv`.

| Nhãn thực | Số mẫu | Dưới 40% | Từ 40% đến 60% | Trên 60% | Confidence trung vị |
|---|---:|---:|---:|---:|---:|
| Benign | 3.861 | 3.861 | 0 | 0 | 0,014% |
| SQLi | 2.171 | 0 | 0 | 2.171 | 99,999% |

Có **0 ca SQLi bị bỏ sót** và **0 mẫu rơi vào vùng bất định** trên tập test chuẩn. Mã mẫu dưới đây là số thứ tự bản ghi trong CSV, bắt đầu từ 1 và bỏ dòng tiêu đề.

| Mục đích | Bản ghi | Nhãn thực | Nhãn CNN | Confidence SQLi |
|---|---:|---|---|---:|
| Benign điển hình, gần trung vị của lớp | 2.560 | Benign | Benign | 0,014% |
| Benign gần ngưỡng 50% nhất | 2.119 | Benign | Benign | 25,38% |
| SQLi điển hình, gần trung vị của lớp | 1.130 | SQLi | SQLi | 99,999% |
| SQLi gần ngưỡng 50% nhất | 1.736 | SQLi | SQLi | 79,35% |

## TV4 — Nhật ký trên Streamlit

Mở **Nhật ký chuẩn hóa phòng thủ** và chọn **Chạy mẫu đối chứng**. Demo chạy bốn thao tác cố định trên mẫu benign SQLite, kết thúc bằng `skip` và hiển thị văn bản trước/sau, trạng thái, confidence và reward từng bước. Mẫu đối chứng được chạy trực tiếp để kiểm tra môi trường và giao diện khi tập test chuẩn có 0 mẫu trong vùng bất định.

Mẫu đối chứng giữ nhãn dự đoán **Benign**, trong khi confidence SQLi tăng từ **0,9942%** lên **10,2522%**. Vì reward chỉ đo thay đổi confidence, reward dương trên mẫu này cho thấy cần kiểm tra cả cảnh báo nhầm khi đánh giá agent ở Ngày 5.

## Chạy lại và kiểm tra

```powershell
.\.venv\Scripts\python -m src.evaluation.evaluate_confidence
.\.venv\Scripts\python -m src.evaluation.check_normalization
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Báo cáo chi tiết nằm ở `results/day4_confidence.json`. Cả 10 bài kiểm thử tự động đều đạt. Streamlit AppTest đã kiểm tra form nhập, nút hiển thị hai mẫu có nhãn và nhật ký bốn thao tác. Việc huấn luyện agent và so sánh Recall thuộc Ngày 5.

## Bàn giao cho Ngày 5

Clone `main`, cài môi trường và [tái tạo ba CSV chuẩn](../data/DATASET.md#tái-tạo-dữ-liệu-từ-bản-clone-mới). Checkpoint [`results/cnn/best.pt`](../results/cnn/best.pt) là bản dùng cho báo cáo Ngày 4. Giữ cố định checkpoint khi so sánh CNN gốc, CNN với chuỗi chuẩn hóa cố định và CNN với policy. Các báo cáo có sẵn trong [`results/day4/`](../results/day4/).

| Tập CNN | Số mẫu | Benign trong vùng 40–60% | SQLi trong vùng 40–60% | SQLi bị bỏ sót |
|---|---:|---:|---:|---:|
| Train | 18.093 | 0 | 2 | 2 |
| Validation | 6.031 | 1 | 0 | 2 |
| Test chuẩn | 6.032 | 0 | 0 | 0 |

`in_band_cases` liệt kê ba ca để kiểm tra luồng kích hoạt. Số bản ghi bắt đầu từ 1 và bỏ qua dòng tiêu đề. Tập validation đã được dùng để chọn checkpoint CNN. Tập test chuẩn dùng để báo cáo mốc CNN. Báo cáo `split_audit.json` ghi nhận 0 chuỗi gốc trùng giữa các tập, nhưng vẫn có đầu vào CNN trùng nhau sau mã hóa hoặc cắt ngắn.

### Dữ liệu còn thiếu cho T14

T14 cần hai tập dữ liệu offline có nhãn (huấn luyện policy và đánh giá độc lập), với đủ mẫu benign và SQLi thực sự mở lượt ở ngưỡng 40–60%. TV1/TV2 cần bàn giao nhãn đã xác minh, nguồn hoặc nhóm nguồn, và ngữ cảnh URL/SQLite nếu nguồn xác nhận. Có thể dùng cấu trúc CSV `payload,label,source_id,url_encoded,sqlite_text`, với `label` là 0 hoặc 1 và hai cờ ngữ cảnh là 0 hoặc 1. Chia theo nhóm nguồn trước khi huấn luyện, kiểm tra trùng cả chuỗi gốc lẫn đầu vào CNN, rồi ghi số mẫu kích hoạt và số SQLi bị bỏ sót theo từng tập. Giữ các mẫu ngoài vùng để đo hiệu quả toàn luồng.

Với dữ liệu hiện tại, bảng số liệu đủ để kiểm tra ghép nối và báo cáo mốc. Chưa có dữ liệu phù hợp để kết luận về Recall hoặc cảnh báo nhầm của policy trên tập đánh giá độc lập. Bộ `benign_controls.json` gồm 12 mẫu đối chứng có ngữ cảnh, dùng cho kiểm tra chuẩn hóa.

### Tạo lại báo cáo bàn giao

```powershell
foreach ($split in 'train', 'val', 'test') {
    .\.venv\Scripts\python -m src.evaluation.evaluate_confidence --test "data/processed/$split.csv" --output "results/day4/confidence_$split.json"
}
.\.venv\Scripts\python -m src.data.audit_splits --output results/day4/split_audit.json
.\.venv\Scripts\python -m src.evaluation.check_normalization --output results/day4/benign_controls.json
.\.venv\Scripts\python -m src.evaluation.evaluate_cnn --output results/day4/cnn_test_metrics.json
```
