# Giai đoạn 6 · Đối chiếu kết quả phòng thủ

Double DQN chỉ nhận **0,1008%** mẫu test trung bình mỗi seed. Độ chính xác toàn tập tăng ở seed 43 và giảm ở hai seed còn lại. Chênh lệch trung bình là **−0,00083 ± 0,01756 điểm phần trăm** (độ lệch chuẩn mẫu giữa ba seed). Chưa có bằng chứng cải thiện ổn định.

## Phạm vi đối chiếu

Các bảng phân nhánh bên dưới dùng [kết quả giai đoạn 5](PHASE5.md). Thí nghiệm đối kháng dùng checkpoint riêng và có [bảng kết quả độc lập với phần phân nhánh](../RESULTS.md#huấn-luyện-đối-kháng).

| Mục | Bằng chứng hiện có | Giới hạn |
|---|---|---|
| Table III–IV | F1 chuẩn của CLCNN hiệu chỉnh và DDQN trong báo cáo giai đoạn 5 | Thiếu tập đánh giá có nhãn theo từng điều kiện tương ứng |
| Figure 7–8 | [Ba vòng AdvSQLi(R)-style nội bộ](ADVERSARIAL_TRAINING.md) | Dùng backend mutation offline và 20.000 dòng train mỗi vòng, chưa phải implementation AdvSQLi của tác giả |
| Đánh giá bổ sung cho Bảng III–IV | [Bốn nhóm biến thể](../outputs/adversarial_benchmark/table_iii_iv_local.json) | Đo trước và sau vòng 2, dùng chung nguồn validation với phần huấn luyện |
| Table V–VI | Hai bảng nội bộ dưới đây | Dùng tập test tái dựng và CLCNN đã hiệu chỉnh |
| Figure 9 | Phân bố ba hành động trong nhật ký | Chỉ mô tả tập hành động của nhóm |

## Phân nhánh trên 40.000 mẫu mỗi seed

CLCNN chuyển mẫu có điểm từ 0,4 đến 0,6, kể cả hai biên, cho RL. Hai cột cuối chia các mẫu vào RL thành hai nhóm loại trừ nhau.

| Seed | Xử lý trực tiếp | Vào RL | Tỷ lệ vào RL | Chỉ skip | Có chuẩn hóa |
|---|---:|---:|---:|---:|---:|
| 42 | 39.959 | 41 | 0,1025% | 11 | 30 |
| 43 | 39.969 | 31 | 0,0775% | 8 | 23 |
| 44 | 39.951 | 49 | 0,1225% | 12 | 37 |

## Độ chính xác trước và sau Double DQN

Mỗi cặp dùng cùng ID mẫu trong một seed. Điểm lớn hơn 0,5 cho nhãn dương. Nhóm vào RL có thể khác nhau giữa các seed dù tập test chung giống nhau.

| Seed | Toàn tập trước → sau | Riêng nhóm vào RL trước → sau | Sửa đúng | Sai thêm | Chênh lệch toàn tập (điểm %) |
|---|---:|---:|---:|---:|---:|
| 42 | 99,3475% → 99,3450% | 60,98% → 58,54% | 7 | 8 | −0,0025 |
| 43 | 99,3500% → 99,3675% | 45,16% → 67,74% | 8 | 1 | +0,0175 |
| 44 | 99,2925% → 99,2750% | 61,22% → 46,94% | 5 | 12 | −0,0175 |

Ở seed 43, thêm 7 dự đoán đúng trên 31 mẫu làm độ chính xác trong nhóm tăng 22,58 điểm phần trăm. Trên toàn tập, 7 dự đoán này chỉ chiếm 0,0175 điểm phần trăm.

## Phân bố quyết định

![Số quyết định theo seed](../outputs/phase6/actions.png)

Seed 42 có 42 quyết định trên 41 mẫu. Một mẫu có thêm bước skip sau chuẩn hóa nên có 12 lượt skip nhưng chỉ 11 mẫu chỉ dùng skip.

## Tái lập từ nhật ký

Từ thư mục gốc, chạy các lệnh sau để tạo lại [số liệu](../outputs/phase6/summary.json) và biểu đồ.

```powershell
.\.venv\Scripts\python -m src.evaluation.phase6
.\.venv\Scripts\python -m unittest discover -s tests
```

Chương trình đọc config.json, metrics.json và test_episodes.jsonl trong từng thư mục ddqn của giai đoạn 5. Chương trình đối chiếu mã tập test đã ghi, kiểm tra ID, đếm lại quyết định, FP, FN và các lần đổi đúng/sai trong nhóm RL. Với phần ngoài RL chỉ có số tổng hợp để kiểm tra. Các mã checkpoint lấy từ cấu hình và kết quả đã lưu. Giai đoạn này không huấn luyện hay chạy lại suy luận.
