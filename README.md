Phát hiện SQL Injection bằng CLCNN và học tăng cường

Đồ án đánh giá bộ phân loại SQLi trên dữ liệu ngoại tuyến. [Kết quả Table II](outputs/phase4/TABLE_II.md) so sánh năm mô hình trên 40.000 mẫu test từ bộ dữ liệu tái dựng. Các thí nghiệm có dữ liệu và cấu hình khác với bài báo.

## Chạy trên Windows

Dùng Python 3.9 64-bit và mở PowerShell tại thư mục gốc.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest discover -s tests
.\run_demo.cmd
```

Xem [hướng dẫn kỹ thuật](TECHNICAL.md) để kiểm tra môi trường và sử dụng từng tab. Có thể dùng các checkpoint đi kèm ngay sau khi cài đặt. Để huấn luyện lại, cần chuẩn bị dữ liệu theo hướng dẫn từng giai đoạn.

## Bản đồ thí nghiệm

| Phạm vi | Phương pháp | Kết quả |
|---|---|---|
| Giai đoạn 1–2 | [Dữ liệu, CLCNN và Confidence Penalty](docs/CLCNN_PHASE12.md) | [Hình 6 và ma trận nhầm lẫn](outputs/phase12/RESULTS.md) |
| Giai đoạn 3 | [Double DQN](docs/PHASE3.md) | [Chỉ số](outputs/phase3/metrics.json) |
| Giai đoạn 4 | [ANN, LSTM và TextCNN](docs/PHASE4.md) | [Từng lần chạy](outputs/phase4/runs.csv) |
| Giai đoạn 5 | [Hiệu chỉnh BatchNorm và đánh giá Double DQN](docs/PHASE5.md) | [So sánh ba seed](outputs/phase5/comparison.png) |
| CNN gốc | [Q-learning Ngày 5](docs/history/DAY5_RESULTS.md) | [Nhật ký đánh giá](results/day5_rl_eval.json) |

Tab **Phân loại** dùng CNN gốc. Chọn **Điền mẫu benign Ngày 5** rồi **Phân loại** để kiểm tra policy trên mẫu 0-008. Tập đánh giá Ngày 5 gồm 300 mẫu từ validation. Tab **Double DQN** dùng bộ dữ liệu tái dựng và có thể chuyển giữa giai đoạn 3 và 5.

## Cấu trúc dự án

- `src/data/`, `src/models/`, `src/rl/` và `src/evaluation/` chứa mã xử lý dữ liệu, mô hình, học tăng cường và đánh giá.
- `app/` chứa giao diện Streamlit và các tài nguyên đối chứng. `tests/` kiểm tra mô hình, số liệu và giao diện.
- [Dữ liệu](data/DATASET.md) và `results/` phục vụ CNN gốc. `outputs/phase*/` lưu kết quả của các giai đoạn tái hiện.
- `scripts/` chứa công cụ đóng gói tùy chọn.
- [Kế hoạch và giới hạn](docs/KE_HOACH_HOAN_THIEN.md) theo dõi các mục còn thiếu. [Nhật ký nhóm](docs/history/) ghi lại các phiên bản trước.
