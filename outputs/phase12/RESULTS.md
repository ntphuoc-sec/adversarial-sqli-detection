# Kết quả kiểm chứng CLCNN

Mỗi cấu hình dùng seed 42. Chọn epoch theo F1 validation cao nhất, ưu tiên epoch sớm khi bằng điểm. Các chỉ số sau cột F1 validation đều đo trên test. Vùng bất định gồm cả hai biên 40% và 60%.

## Tập tổng hợp tái dựng · 200.000 dòng

| λ | Epoch | F1 validation | Accuracy | Precision | Recall | F1 test | Báo nhầm | Bỏ sót | Vùng bất định |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1 | 83.621% | 84.315% | 71.983% | 99.525% | 83.542% | 6198 | 76 | 4,871 (12.18%) |
| 0.3 | 1 | 80.861% | 81.157% | 68.084% | 99.569% | 80.870% | 7468 | 69 | 6,234 (15.58%) |

Đổi từ λ = 0 sang 0,3 sửa đúng 395 mẫu và làm sai thêm 1,658 mẫu. Hai cấu hình cùng sai 5,879 mẫu.

[Phân bố điểm](aggregate/figure6.png) · [Ma trận nhầm lẫn](aggregate/confusion.png) · [Nhật ký](aggregate/history.json) · [Chỉ số](aggregate/metrics.json)

### Phép đo bổ sung sau hiệu chỉnh BatchNorm

Đây là phân tích bổ sung sau khi đã xem kết quả chính. Thống kê lớp BatchNorm ở đầu phân loại được tính lại từ 4.096 dòng train khi tắt dropout. Không thay trọng số đã học. Tập test đã dùng lại nên cần xác nhận trên dữ liệu độc lập.

| λ | F1 validation | F1 test | Precision | Recall | Báo nhầm | Bỏ sót | Vùng bất định |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 99.174% | 99.167% | 99.785% | 98.556% | 34 | 231 | 20 |
| 0.3 | 99.189% | 99.179% | 99.779% | 98.587% | 35 | 226 | 41 |

## HttpParamsDataset · 30.156 dòng

| λ | Epoch | F1 validation | Accuracy | Precision | Recall | F1 test | Báo nhầm | Bỏ sót | Vùng bất định |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 4 | 97.954% | 98.475% | 100.000% | 95.762% | 97.835% | 0 | 92 | 137 (2.27%) |
| 0.3 | 5 | 98.194% | 98.840% | 100.000% | 96.776% | 98.361% | 0 | 70 | 137 (2.27%) |

Đổi từ λ = 0 sang 0,3 sửa đúng 30 mẫu và làm sai thêm 8 mẫu. Hai cấu hình cùng sai 62 mẫu.

[Phân bố điểm](http/figure6.png) · [Ma trận nhầm lẫn](http/confusion.png) · [Nhật ký](http/history.json) · [Chỉ số](http/metrics.json)

Không so sánh trực tiếp điểm của hai tập vì dữ liệu và số epoch khác nhau. Lượt nằm trong vùng bất định chỉ là ứng viên cho RL. Chưa chạy RL trên các checkpoint này.

[Nguồn và mã kiểm tra](corpus/manifest.json)
