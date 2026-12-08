# Adversarial SQLi Detection

Đồ án nghiên cứu phát hiện SQL Injection bằng Character-Level CNN và đánh giá khả năng nhận diện payload bị che giấu. Các thử nghiệm sử dụng dữ liệu công khai trong môi trường offline.

## Phương pháp

- Baseline: character TF-IDF và Logistic Regression.
- CNN: embedding ký tự, Conv1D đa kích thước và phân loại nhị phân.
- Các thành phần obfuscation, reinforcement learning và demo đang được phát triển.

Dữ liệu gồm `payload,label`, với `0` là benign và `1` là SQLi. Vocabulary chỉ xây dựng từ tập train; chuỗi được cắt hoặc padding tới 200 ký tự mặc định. Checkpoint được chọn theo F1 trên validation.

## Cài đặt và sử dụng

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Tải dữ liệu theo [data/DATASET.md](data/DATASET.md), sau đó chạy:

```powershell
.\.venv\Scripts\python -m src.data.prepare_dataset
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

## Cấu trúc

`src/data/` xử lý dữ liệu. `src/models/` chứa mô hình. `src/evaluation/` đánh giá mô hình. `app/` chứa demo. `src/attacks/` và `src/rl/` dành cho các thành phần đang phát triển. Dataset, checkpoint và kết quả sinh cục bộ được lưu ngoài Git.
