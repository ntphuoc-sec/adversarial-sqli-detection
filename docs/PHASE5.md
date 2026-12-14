# Giai đoạn 5 · Hiệu chỉnh BatchNorm và kiểm chứng Double DQN

Trên tập test tái dựng, F1 trung bình tăng **12,174 điểm phần trăm** khi cập nhật thống kê BatchNorm ở đầu phân loại. Sau đó Double DQN làm F1 trung bình giảm 0,00078 điểm phần trăm. Với ba seed, chưa có bằng chứng RL giúp tăng F1 ổn định. Nên dùng CLCNN đã hiệu chỉnh làm đối chứng chính ở giai đoạn 6.

## Kết quả trên cùng 40.000 mẫu test

| Seed | F1 ban đầu | F1 hiệu chỉnh | F1 thêm DDQN | Mẫu trong vùng RL trước → sau hiệu chỉnh | RL sửa đúng / sai thêm |
|---|---:|---:|---:|---:|---:|
| 42 | 80,870% | 99,179% | 99,177% | 6.234 → 41 | 7 / 8 |
| 43 | 80,976% | 99,183% | 99,205% | 7.063 → 31 | 8 / 1 |
| 44 | 99,104% | 99,110% | 99,088% | 104 → 49 | 5 / 12 |
| Trung bình ± độ lệch chuẩn mẫu | 86,983 ± 10,497% | 99,157 ± 0,041% | 99,157 ± 0,061% | | |

[Số liệu đầy đủ](../outputs/phase5/summary.json) · [Biểu đồ](../outputs/phase5/comparison.png) · [Đối chứng Attention](../outputs/phase5/sensitivity.json)

Mỗi lần chạy dùng cùng 24.000 mẫu benign và 16.000 mẫu SQLi. Các lượt của ba seed không phải 120.000 mẫu độc lập. Ở seed 42, sau hiệu chỉnh, số báo nhầm giảm từ 7.468 xuống 35 nhưng số bỏ sót tăng từ 69 lên 226. Khi thêm RL, báo nhầm tăng lên 43 và bỏ sót giảm còn 219. Đánh giá triển khai cần cân nhắc cả hai loại lỗi.

Hai phép chuẩn hóa cố định cho F1 trung bình 99,151%. Số nhãn khác nhau giữa luật này và DDQN lần lượt là 2, 0 và 3. Tập test chỉ có 31–49 mẫu mỗi lần chạy nằm trong vùng điểm 40–60%. Các kết quả này chưa cho phép suy rộng sang nguồn dữ liệu mới hoặc khẳng định vượt bài báo.

## Thiết kế thực nghiệm

1. Giữ kiến trúc CLCNN và λ = 0,3. Dùng checkpoint epoch 1 của seed 42 từ giai đoạn 2, được chọn theo F1 validation. Huấn luyện mới seed 43 và 44 trong một epoch với cùng 120.000 mẫu, AdamW, batch 64, learning rate 0,0002. Đây là đối chiếu tại cùng epoch, chưa khảo sát hội tụ dài hạn.
2. Dropout trong các nhánh thay đổi phân bố đặc trưng trước lớp phân loại giữa lúc học và suy luận. Để kiểm tra sự lệch thống kê, tắt dropout, lấy 4.096 mẫu train cố định bằng seed 42 và ước lượng lại trung bình, phương sai của `classifier.1`. Kiểm tra từng tensor xác nhận chỉ hai bộ đệm này thay đổi. Mức cải thiện giữa các seed khác nhau đáng kể, chưa thể quy mọi nguyên nhân cho dropout.
3. Tính lại đặc trưng, huấn luyện DDQN riêng cho từng checkpoint trong 6 epoch. Mỗi seed có 69–103 mẫu train đủ điều kiện thực hiện thao tác. Với hai lần cập nhật mỗi epoch, mạng đích được đồng bộ sau hai lần cập nhật thay vì chờ 50 lần. Chọn F1 validation cao nhất, ưu tiên epoch sớm nhất khi hòa. Giữ ba hành động của phiên bản rút gọn ở giai đoạn 3.
4. Nạp lại checkpoint, kiểm tra mã SHA-256 của dữ liệu và policy, tính lại chỉ số validation và test, đối chiếu dự đoán trực tiếp trên 169, 159 và 177 lượt. Đo thời gian trong `checks.json` chỉ phục vụ kiểm tra kỹ thuật.

## Attention và Confidence Penalty

Trên 4.096 mẫu validation cố định, dùng seed 42 cho trọng số và seed 43 để lấy mẫu. Bỏ qua Channel Attention bằng phép đồng nhất hoặc giữ nguyên, sau đó hiệu chỉnh BatchNorm cho từng cấu hình.

| λ | F1 khi bỏ qua Attention | F1 khi giữ Attention | Mẫu trong vùng RL khi giữ Attention |
|---|---:|---:|---:|
| 0 | 97,362% | 99,190% | 2 |
| 0,3 | 95,972% | 99,252% | 4 |

Các mô hình đều đã học với Attention. Phép thử này đo độ nhạy khi suy luận. Thí nghiệm huấn luyện độc lập bốn cấu hình còn thuộc giai đoạn 7. Số mẫu trong vùng RL rất nhỏ nên chưa thể kết luận λ = 0,3 tốt hơn.

## Tái lập

Mở tab **Double DQN** và chọn seed để chạy các checkpoint có sẵn. Xem [chuẩn bị dữ liệu](CLCNN_PHASE12.md) nếu muốn chạy lại. Cần ba CSV khớp SHA-256 trong `outputs/phase12/corpus` và hai checkpoint giai đoạn 2. Dùng thư mục mới để tách kết quả khỏi lần chạy đã lưu.

```powershell
.\.venv\Scripts\python -m src.models.train_phase5 --out tmp/repeat5 --cache tmp/repeat5-cache
.\.venv\Scripts\python -m src.evaluation.phase5_attention --out tmp/repeat5
.\.venv\Scripts\python -m src.evaluation.phase5_summary --out tmp/repeat5 --cache tmp/repeat5-cache
.\.venv\Scripts\python -m unittest discover -s tests
```
