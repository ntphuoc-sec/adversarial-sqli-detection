# Adversarial SQLi Detection

Đồ án nghiên cứu phát hiện SQL Injection bằng Character-Level CNN và đánh giá khả năng nhận diện payload bị che giấu. Các thử nghiệm sử dụng dữ liệu công khai trong môi trường offline.

## Phương pháp

- Baseline: character TF-IDF và Logistic Regression.
- CNN: embedding ký tự, Conv1D đa kích thước và phân loại nhị phân.
- Chuẩn hóa phòng thủ: môi trường từng bước dùng lại bộ chuẩn hóa có ngữ cảnh và ghi nhận thay đổi confidence của CNN.

Dữ liệu gồm `payload,label`, với `0` là benign và `1` là SQLi. Vocabulary chỉ xây dựng từ tập train; chuỗi được cắt hoặc padding tới 200 ký tự mặc định. Checkpoint được chọn theo F1 trên validation.

## Cài đặt và sử dụng

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Ba tập dữ liệu chuẩn có sẵn trong `data/processed/`. Để huấn luyện lại, chạy:

```powershell
.\.venv\Scripts\python -m src.models.train_baseline
.\.venv\Scripts\python -m src.models.train_cnn --epochs 5 --batch-size 64
.\.venv\Scripts\python -m src.evaluation.evaluate_cnn
```

Sử dụng mô hình đã huấn luyện:

```python
from src.models.predict_cnn import CNNPredictor
predictor = CNNPredictor('results/cnn/best.pt')
print(predictor.predict("' OR 1=1 --"))
```

Kết quả gồm `label` và `sqli_confidence`, là điểm softmax của lớp SQLi, chưa được hiệu chỉnh xác suất.

## Demo baseline Ngày 1

Sau khi chạy `src.models.train_baseline`, dùng các lệnh dưới đây để tạo dashboard và mở file HTML trên trình duyệt.

```powershell
.\.venv\Scripts\python -m app.day1_demo
Invoke-Item results/day1_demo.html
```

Dashboard đọc metric và ma trận nhầm lẫn của lần huấn luyện baseline gần nhất trong `results/`. Xem [bàn giao Ngày 1](docs/DAY1_RESULTS.md) để kiểm tra dữ liệu, kết quả và tài liệu từng vai trò.

## Kiểm tra dữ liệu và demo CNN Ngày 2

Sau khi chuẩn bị dữ liệu và huấn luyện CNN, chạy kiểm tra dữ liệu và mở ứng dụng Streamlit cục bộ.

```powershell
.\.venv\Scripts\python -m src.data.audit_splits
.\.venv\Scripts\python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Kiểm tra dữ liệu ghi số mẫu theo nhãn và số giá trị trùng giữa các tập vào `results/day2_data_audit.json`. Demo đọc `results/cnn/best.pt`, nhận giá trị tham số HTTP và hiển thị nhãn dự đoán cùng confidence SQLi. Xem [bàn giao Ngày 2](docs/DAY2_RESULTS.md).

## Đánh giá CNN Ngày 3

```powershell
.\.venv\Scripts\python -m src.evaluation.evaluate_cnn --figure results/cnn/test_confusion_matrix.png
.\.venv\Scripts\python -m src.evaluation.check_normalization
```

Trong demo, chọn **Kiểm tra hai mẫu có nhãn từ tập test** để xem nhãn thực, nhãn dự đoán và confidence CNN. Chuẩn bị `data/processed/test.csv` để dùng chức năng này. Xem [bàn giao Ngày 3](docs/DAY3_RESULTS.md).

## Môi trường RL và demo Ngày 4

Để bắt đầu Ngày 5 từ bản clone mới, dùng checkpoint CNN tại `results/cnn/best.pt` và ba tập chuẩn trong `data/processed/`. Xem [bàn giao Ngày 4](docs/DAY4_RESULTS.md#bàn-giao-cho-ngày-5) để biết các báo cáo đã có và phần dữ liệu còn thiếu cho T14.

```powershell
.\.venv\Scripts\python -m src.evaluation.evaluate_confidence
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Trong **Nhật ký chuẩn hóa phòng thủ**, chọn **Chạy mẫu đối chứng** để xem văn bản trước/sau, các thao tác và reward của một lượt chuẩn hóa cố định. Lệnh đánh giá ghi phân bố confidence, chỉ số mẫu demo, ca bỏ sót và nhật ký đối chứng vào `results/day4_confidence.json`.

Để xem bảng so sánh và action log của agent trong **Nhật ký action agent RL**, tạo tập adversarial và chạy đánh giá policy:

```powershell
.\.venv\Scripts\python -m src.rl.build_adversarial_set
.\.venv\Scripts\python -m src.rl.train_policy
```

Demo đọc `results/day5_rl_eval.json`, hiển thị so sánh CNN gốc / CNN + skip / CNN + agent, payload trước/sau, confidence và reward từng bước. Episode `1-017` được chọn mặc định nếu có; nếu chưa tạo kết quả, giao diện hiển thị hướng dẫn chạy lệnh.

`NormalizationEnvironment` nhận `CNNPredictor.predict`, đầu vào và ngữ cảnh URL/SQLite nếu nguồn dữ liệu xác nhận. Lượt thông thường mở khi confidence ban đầu thuộc `[0.4, 0.6]`. Đọc `observation` và `stop_reason` trước khi gọi `step(action)`. Mỗi bước trả về một `Transition` gồm trạng thái, văn bản trước/sau, reward và lý do dừng. Xem [đặc tả và bàn giao Ngày 4](docs/DAY4_RESULTS.md).

## Cấu trúc

`src/data/` xử lý dữ liệu. `src/models/` chứa mô hình. `src/evaluation/` đánh giá mô hình. `src/rl/` chứa môi trường chuẩn hóa phòng thủ. `app/` chứa demo. Git lưu ba tập CSV chuẩn, checkpoint CNN và các báo cáo bàn giao trong `results/day4/`. Xem [nguồn và cách tái tạo dữ liệu](data/DATASET.md).
