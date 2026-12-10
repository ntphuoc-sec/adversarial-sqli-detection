# Kết quả và bàn giao Ngày 2

| Vai trò | Bàn giao |
|---|---|
| TV1 · Data & Evaluation | Kiểm tra phân bố nhãn, trùng lặp giữa các tập và trùng đầu vào sau mã hóa CNN. Dùng chung hàm Accuracy, Precision, Recall và F1 khi huấn luyện và đánh giá. |
| TV2 · Lead ML & Repository | Vocabulary xây từ train, padding hoặc cắt ở 200 ký tự, CNN với kernel `[1, 3, 5, 7, 9]` và lệnh huấn luyện. |
| TV3 · Adversarial & RL | Chuẩn hóa phòng thủ offline với metadata thao tác và nhãn gốc. [Mã chuẩn hóa](../src/data/normalize_input.py) · [Quy tắc chuẩn hóa](DAY1_ACTIONS.md) |
| TV4 · Integration & Report | Form Streamlit nhận tham số HTTP và hiển thị nhãn cùng confidence CNN. [Cách chạy demo](../README.md#kiểm-tra-dữ-liệu-và-demo-cnn-ngày-2) |

Phần TV3 trong Ngày 2 dùng dữ liệu đầu vào đã có và chuẩn hóa để phân tích phòng thủ. Phương án này thay cho đầu việc tạo payload che giấu trong lịch ban đầu. Metadata ghi tên và trạng thái của mỗi thao tác. Mô hình CNN hiện vẫn dự đoán trực tiếp trên chuỗi nhập vào demo.

## Minh chứng chuẩn hóa của TV3

Ví dụ dùng `SQLITE_DEMO_CONTROL`, một mẫu benign có sẵn trong [bộ đối chứng](../src/evaluation/check_normalization.py). Mẫu có ngữ cảnh SQLite, nên gọi `normalize_for_detection` với `label=0` và `sqlite_text=True`. Kết quả tuần tự hóa dưới đây giữ nguyên văn bản trong `payload` và nhãn benign trong `label`. Văn bản phân tích được lưu riêng ở `normalized_payload`, còn `steps` ghi tên và trạng thái của từng thao tác.

```json
{
  "payload": "SELECT 'Fresh  bread' /* menu note */ FROM Catalog",
  "label": 0,
  "normalized_payload": "select 'Fresh  bread' from Catalog",
  "steps": [
    {"action": "url_decode", "status": "skipped"},
    {"action": "remove_comments", "status": "changed"},
    {"action": "normalize_case", "status": "changed"},
    {"action": "normalize_whitespace", "status": "changed"}
  ]
}
```

`url_decode` được bỏ qua vì mẫu chỉ có ngữ cảnh SQLite. Khoảng trắng bên ngoài vùng trích dẫn được chuẩn hóa, còn hai dấu cách trong `'Fresh  bread'` được giữ nguyên.

## Kiểm tra dữ liệu

| Tập | Benign | SQLi | Tổng |
|---|---:|---:|---:|
| Train | 11.582 | 6.511 | 18.093 |
| Validation | 3.861 | 2.170 | 6.031 |
| Test | 3.861 | 2.171 | 6.032 |

| Cặp tập | Chuỗi gốc trùng | Dãy ID ký tự trùng sau mã hóa CNN |
|---|---:|---:|
| Train và validation | 0 | 23 |
| Train và test | 0 | 32 |
| Validation và test | 0 | 10 |

Cột cuối đếm số **dãy ID khác nhau** xuất hiện ở cả hai tập sau khi mã hóa với vocabulary của train và chiều dài 200. Các chuỗi gốc khác nhau vẫn có thể có cùng đầu vào CNN. Vì vậy, khi diễn giải metric cần lưu ý các trường hợp trùng ở cấp đầu vào mô hình.

Để đối chiếu, lọc 48 dòng test có dãy ID trùng với train hoặc validation. Checkpoint CNN hiện có phân loại đúng cả 5.984 dòng test còn lại, gồm 3.861 benign và 2.123 SQLi. Kết quả vẫn thuộc cùng một nguồn dữ liệu. Metric đối chiếu nằm tại `results/day2_cnn_disjoint_test_metrics.json`.

## Huấn luyện CNN

Lượt kiểm chứng chạy một epoch với batch size 64 và seed 42. Trên validation, Accuracy đạt 99,93%, Precision SQLi đạt 100%, Recall SQLi đạt 99,82% và F1 SQLi đạt 99,91%. Script đã xuất checkpoint và log huấn luyện vào thư mục kiểm chứng riêng.

## Kiểm thử

[Bộ kiểm thử chuẩn hóa](../tests/test_normalize_input.py) đạt **4/4 bài** khi chạy lại. Các ca kiểm tra việc giữ nhãn gốc và nội dung trích dẫn, giải mã một lượt, bỏ qua đầu vào thiếu ngữ cảnh hoặc sai định dạng, và ghi `unchanged` khi đầu vào hợp lệ được giữ nguyên. Mẫu metadata lưu tại `results/day2_normalization_samples.json`.

Kiểm thử form Streamlit xác nhận đầu vào rỗng có thông báo và đầu vào hợp lệ hiển thị đúng nhãn cùng confidence từ `CNNPredictor`.

## Chạy lại

```powershell
.\.venv\Scripts\python -m src.data.audit_splits
.\.venv\Scripts\python -m src.models.train_cnn --epochs 1 --batch-size 64 --output-dir results/cnn-day2
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Lượt huấn luyện kiểm chứng dùng thư mục riêng. Demo mặc định đọc checkpoint tại `results/cnn/best.pt`.
