# Kết quả và bàn giao Ngày 1

Phước thực hiện cả bốn phần công việc trên nhánh `main`.

| Vai trò | Bàn giao |
|---|---|
| TV1 · Data & Evaluation | Nguồn dữ liệu, thống kê hai nhãn và kiểm tra trùng lặp giữa các tập. [Nguồn và phương pháp](../data/DATASET.md) |
| TV2 · Lead ML & Repository | Pipeline chuẩn bị dữ liệu, huấn luyện baseline và thiết lập nhánh `main`. |
| TV3 · Adversarial & RL | Danh mục thao tác chuẩn hóa phòng thủ offline, gồm đầu vào, đầu ra và điều kiện bỏ qua. [Danh mục thao tác](DAY1_ACTIONS.md) |
| TV4 · Integration & Report | Dashboard baseline offline và khung tài liệu. [Demo](../README.md#demo-baseline-ngày-1) · [Báo cáo](report/OUTLINE.md) · [Slide](slides/OUTLINE.md) |

## Dataset

Từ 31.067 dòng gốc của HttpParamsDataset, pipeline giữ các giá trị thuộc lớp benign (`norm`) hoặc SQLi (`sqli`). Sau khi làm sạch, dataset còn 30.156 mẫu. File CSV dùng hai cột `payload,label`, với `0` là benign và `1` là SQLi.

| Tập | Tổng số | Benign | SQLi |
|---|---:|---:|---:|
| Train | 18,093 | 11,582 | 6,511 |
| Validation | 6,031 | 3,861 | 2,170 |
| Test | 6,032 | 3,861 | 2,171 |

Pipeline chia phân tầng với seed `42` sau khi loại chuỗi rỗng, chuỗi trùng và chuỗi có nhãn mâu thuẫn. Kiểm tra trực tiếp trên ba CSV tái tạo cho thấy cả ba cặp train/validation, train/test và validation/test đều có 0 chuỗi trùng y hệt. Các tệp tái tạo khớp từng byte với ba CSV hiện có.

## Baseline

Baseline dùng Character TF-IDF (n-gram ký tự độ dài 2–5) và Logistic Regression với trọng số cân bằng theo lớp.

| Split | Accuracy | SQLi Precision | SQLi Recall | SQLi F1 |
|---|---:|---:|---:|---:|
| Validation | 0.9993 | 1.0000 | 0.9982 | 0.9991 |
| Test | 0.9990 | 1.0000 | 0.9972 | 0.9986 |

Baseline chạy lại từ một bản clone cục bộ cho kết quả khớp với lần trước. Trong 6.032 mẫu test, mô hình bỏ sót 6 mẫu SQLi và có 0 cảnh báo nhầm trên mẫu benign. Script huấn luyện lưu ma trận nhầm lẫn tại `results/baseline_confusion_matrix.png`.

## Phạm vi kết quả

Các điểm số đo trên những tập chia ngẫu nhiên từ cùng một nguồn. Khả năng phát hiện chuỗi SQLi bị che giấu cần được đánh giá trong thí nghiệm riêng.
