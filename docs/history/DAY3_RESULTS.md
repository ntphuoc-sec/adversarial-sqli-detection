# Kết quả và bàn giao Ngày 3

## TV2 · Character-Level CNN

`CNNPredictor.predict(payload)` trả nhãn `0` cho benign hoặc `1` cho SQLi, cùng `sqli_confidence` là điểm softmax của lớp SQLi chưa được hiệu chỉnh xác suất. API giữ nguyên cách gọi từ demo và script đánh giá.

Checkpoint dùng seed 42, batch size 64, learning rate 0,001, đầu vào tối đa 200 ký tự, embedding 32, 64 kênh cho mỗi kernel `[1, 3, 5, 7, 9]` và dropout 0,2. Sau 5 epoch, F1 validation cao nhất là 99,95% và giữ nguyên từ epoch 2 đến epoch 5. Script lưu epoch 2, lần đầu đạt mức F1 đó.

Lần huấn luyện lại trong `results/cnn-day3/` cho cùng vocabulary, cấu hình, epoch được chọn, F1 validation và metric test như checkpoint đang dùng.

## TV1 · So sánh trên tập test chuẩn

Tập test có 6.032 mẫu, gồm 3.861 benign và 2.171 SQLi. Precision, Recall và F1 tính cho lớp SQLi.

| Mô hình | Accuracy | Precision SQLi | Recall SQLi | F1 SQLi |
|---|---:|---:|---:|---:|
| Character TF-IDF + Logistic Regression | 99,90% | 100,00% | 99,72% | 99,86% |
| Character-Level CNN | 100,00% | 100,00% | 100,00% | 100,00% |

Ma trận nhầm lẫn CNN có thứ tự hàng và cột `Benign, SQLi`, với hàng là nhãn thực và cột là nhãn dự đoán. Ma trận `[[3861, 0], [0, 2171]]` được lưu tại `results/cnn/test_confusion_matrix.png`. Kết quả test sau khi lọc đầu vào trùng với train hoặc validation được ghi trong [bàn giao Ngày 2](DAY2_RESULTS.md#kiểm-tra-dữ-liệu).

## TV3 · Đối chứng chuẩn hóa phòng thủ

Đầu việc tạo payload che giấu trong lịch ban đầu được thay bằng đánh giá chuẩn hóa trên 12 mẫu benign đối chứng. Mỗi mẫu có ngữ cảnh ghi trước, gồm văn bản URL, văn bản SQLite dùng làm dữ liệu minh họa hoặc văn bản thường. Script ghi chuỗi gốc, chuỗi chuẩn hóa, nhãn, trạng thái thao tác và dự đoán trước/sau vào `results/day3_normalization_controls.json`.

| Nhóm đối chứng | Số mẫu | Cảnh báo nhầm trước | Cảnh báo nhầm sau |
|---|---:|---:|---:|
| Văn bản URL | 5 | 0 | 0 |
| Văn bản SQLite | 4 | 0 | 0 |
| Văn bản thường | 3 | 0 | 0 |

Ba nhóm đối chứng chỉ chứa mẫu benign nên kết quả đo cảnh báo nhầm. Recall SQLi trong bảng trên được đo riêng trên tập test chuẩn. Cả hai phép đo có phạm vi giới hạn ở các tập đã nêu.

## TV4 · Demo

Form Streamlit hỗ trợ nhập giá trị tham số HTTP và kiểm tra hai mẫu có nhãn từ tập test cục bộ. Nút kiểm tra hiển thị nhãn thực, nhãn dự đoán và confidence SQLi cho cả hai lớp. Ảnh demo lưu tại `results/day3_cnn_demo.png`.

Cả 5 kiểm thử tự động đều đạt. Kiểm thử form và kiểm tra trực tiếp trên trình duyệt đều hiển thị đúng kết quả cho hai mẫu có nhãn.

## Chạy lại

```powershell
.\.venv\Scripts\python -m src.models.train_cnn --epochs 5 --batch-size 64 --output-dir results/cnn-day3
.\.venv\Scripts\python -m src.evaluation.evaluate_cnn --figure results/cnn/test_confusion_matrix.png
.\.venv\Scripts\python -m src.evaluation.check_normalization
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Script đánh giá và demo mặc định đọc checkpoint đã có tại `results/cnn/best.pt`. Để đánh giá checkpoint chạy lại, truyền `--checkpoint results/cnn-day3/best.pt --output results/cnn-day3/test_metrics.json` cho script đánh giá.
