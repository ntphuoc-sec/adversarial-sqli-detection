# Báo cáo ngày 3: Character-Level CNN

## Công việc đã thực hiện

- Hoàn thiện giao diện `CNNPredictor`: nạp checkpoint và vocabulary, nhận một chuỗi payload và trả về `label` cùng `sqli_confidence` để các mô-đun khác tái sử dụng. Nhãn 0 là benign, 1 là SQLi; confidence là điểm softmax của lớp SQLi, chưa được hiệu chỉnh xác suất.
- Viết script đánh giá checkpoint trên tập test, xuất Accuracy, Precision, Recall, F1 và confusion matrix vào `results/cnn/test_metrics.json`.
- Kiểm thử đầu vào dài, ký tự chưa có trong vocabulary, tính ổn định của kết quả ở chế độ inference và từ chối đầu vào không phải chuỗi.
- Cập nhật README giới thiệu dự án và cách chạy các thành phần hiện có.

## Cấu hình mô hình

Checkpoint hiện có được chọn ở epoch 2 theo F1 validation, từ lần huấn luyện 5 epoch. Cấu hình: seed 42, batch size 64, learning rate 0.001, chiều dài tối đa 200, embedding 32, 64 kênh cho mỗi kernel `[1, 3, 5, 7, 9]`, dropout 0.2. F1 validation của checkpoint là 0.9995. Đây là thông tin đọc từ checkpoint và lịch sử đã có; ngày 3 không huấn luyện lại mô hình.

## Kết quả trên test chuẩn

Tập test gồm 6.032 mẫu: 3.861 benign và 2.171 SQLi. Các chỉ số Precision, Recall và F1 trong bảng tính cho lớp SQLi.

| Mô hình | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9990 | 1.0000 | 0.9972 | 0.9986 |
| Character-Level CNN | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Confusion matrix CNN (hàng là nhãn thực, cột là dự đoán; thứ tự benign, SQLi): `[[3861, 0], [0, 2171]]`. Kết quả baseline lấy từ `results/baseline_metrics.json`; kết quả CNN được tính bằng script đánh giá trên checkpoint và tập test hiện có.

## Kiểm tra và giới hạn

Chạy `python -m unittest discover -s tests -v`: 1 kiểm thử đạt. Chạy `python -m src.evaluation.evaluate_cnn`: đánh giá thành công 6.032 mẫu.

Điểm số trên một phép chia ngẫu nhiên từ cùng một nguồn không chứng minh khả năng tổng quát hóa hoặc chống obfuscation; các chuỗi khác nhau vẫn có thể rất giống nhau. Chưa có bộ adversarial hoặc mô-đun tạo biến đổi trong repository, nên chưa thể báo cáo Recall theo kiểu biến đổi. Việc tạo và đánh giá tập đó thuộc đầu việc chính của thành viên 3 và cần phối hợp tiếp. Điểm confidence chưa được kiểm tra hiệu chỉnh; không nên diễn giải như xác suất rủi ro thực tế.

## Chạy lại

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m src.evaluation.evaluate_cnn
```

Cần chuẩn bị dữ liệu và checkpoint như hướng dẫn trong README. Các kết quả và checkpoint lưu cục bộ, không được theo dõi trong Git.
