# Giai đoạn 7 · Attention có làm thay đổi tác động của Confidence Penalty?

**Chưa thấy tương tác ổn định.** Trên 6.032 mẫu test, chỉ seed 43 có chênh lệch, tương ứng một mẫu. Tương tác trung bình là **+0,00553 ± 0,00957 điểm phần trăm** (độ lệch chuẩn mẫu giữa ba seed). Mỗi lượt chỉ có từ 0 đến 4 mẫu trong vùng RL nên thí nghiệm khó phát hiện khác biệt nhỏ.

## Số mẫu trong vùng RL

| Seed | A | B | C | D | C−A | D−B | Tương tác (điểm %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 43 | 4 | 1 | 4 | 2 | 0 | +1 | +0,01658 |
| 44 | 2 | 0 | 2 | 0 | 0 | 0 | 0 |

![Đối chiếu từng seed trên tập test](../outputs/phase7/interaction.png)

## Trung bình trên ba seed

| Cấu hình | Vào vùng RL | F1 | Recall | FPR | Độ trễ TB / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|
| A | 0,0332% | 99,9923% | 99,9846% | 0% | 3,72 / 2,96 / 8,56 |
| B | 0,0055% | 100% | 100% | 0% | 7,98 / 6,59 / 17,18 |
| C | 0,0332% | 99,9923% | 99,9846% | 0% | 3,05 / 2,71 / 5,45 |
| D | 0,0111% | 100% | 100% | 0% | 4,97 / 4,61 / 10,54 |

Ở seed 44, A và C mỗi cấu hình bỏ sót một mẫu. Mười lượt còn lại phân loại đúng toàn bộ tập test này. Các seed dùng lại cùng dữ liệu, nên không thể coi 12 lượt là 12 tập đánh giá độc lập.

P50 và P95 trong bảng là trung bình các phân vị đo riêng từng seed. Thời gian huấn luyện D dao động từ 38 đến 112 giây. Độ trễ suy luận cũng biến động mạnh giữa các lượt. B và D dùng cùng kiến trúc khi suy luận, nên chưa thể quy chênh lệch tốc độ cho penalty.

## Thiết kế thí nghiệm

Trên HttpParamsDataset, nhóm thay đổi hai yếu tố trong khi giữ nguyên dữ liệu và ngân sách huấn luyện. Attention trong thí nghiệm là ChannelGate ở năm nhánh tích chập. Spatial Attention chỉ nằm trên nhánh đặc trưng chuỗi và không tham gia tính điểm phân loại.

| Cấu hình | Channel Attention | λ |
|---|---|---:|
| A | Tắt | 0 |
| B | Bật | 0 |
| C | Tắt | 0,3 |
| D | Bật | 0,3 |

Với mỗi seed, gọi g là phần trăm mẫu có điểm từ 0,4 đến 0,6, tính cả hai biên. Hiệu ứng của penalty khi tắt Attention là g(C) − g(A), khi bật là g(D) − g(B). Lấy hiệu ứng khi bật trừ hiệu ứng khi tắt để đo tương tác theo điểm phần trăm. Giá trị dương nghĩa là penalty làm tỷ lệ vào vùng RL tăng nhiều hơn hoặc giảm ít hơn khi bật Attention.

Chỉ đo số mẫu đủ điều kiện vào RL. Thí nghiệm không chạy policy DDQN hay đánh giá mức cải thiện sau RL. Nhãn dự đoán là dương khi điểm lớn hơn 0,5. FPR là số báo nhầm chia cho 3.861 mẫu âm.

## Quy trình

1. Dùng [bộ chia của giai đoạn 1–2](../outputs/phase12/http/data_check.json) gồm 18.093 mẫu train, 6.031 validation và 6.032 test. Có 32 chuỗi mã hóa xuất hiện ở cả train và test, nên cần thận trọng khi suy rộng.
2. Huấn luyện riêng A–D cho từng seed 42, 43, 44. Khởi tạo đủ mô hình rồi thay ChannelGate bằng Identity trước khi học A và C. Cách này giữ nguyên trọng số chung ban đầu và thứ tự mẫu giữa bốn cấu hình trong cùng seed.
3. Dùng AdamW, learning rate 0,0002, weight decay 0,01 và batch 64. Giữ hàm loss của [giai đoạn 1–2](CLCNN_PHASE12.md). Cố định checkpoint cuối epoch 1 cho cả 12 lượt. Không chọn cấu hình theo điểm test. Ngân sách ngắn này chưa cho biết kết quả khi hội tụ.
4. Tắt dropout, hiệu chỉnh BatchNorm ở đầu phân loại trên cùng 4.096 mẫu train lấy không hoàn lại với seed 42. Lưu checkpoint sau hiệu chỉnh và số đo validation. Tải lại từng checkpoint để chấm test.
5. Đo trên CPU bốn luồng với batch 1. Sau 20 lượt làm nóng, đo một lượt trên từng mẫu trong cùng 256 mẫu test lấy không hoàn lại với seed 42. Chỉ tính từ tensor đã mã hóa đến softmax. Độ trễ phụ thuộc tải máy.

## Tái lập

[Cấu hình](../outputs/phase7/config.json) · [Nhật ký và mã checkpoint](../outputs/phase7/history.json) · [Kết quả từng lượt](../outputs/phase7/summary.json) · [Điểm theo dòng test](../outputs/phase7/scores.npz)

Để đánh giá lại checkpoint đã lưu, chạy từ thư mục gốc.

```powershell
.\.venv\Scripts\python -m src.evaluation.phase7 --out tmp/phase7-eval
.\.venv\Scripts\python -m unittest discover -s tests
```

Để huấn luyện lại, chọn thư mục mới cho lần chạy.

```powershell
.\.venv\Scripts\python -m src.models.train_phase7 --out tmp/repeat7
.\.venv\Scripts\python -m src.evaluation.phase7 --source tmp/repeat7 --out tmp/repeat7
```

Trong scores.npz, row đánh số từ 1 theo thứ tự bản ghi test, label chứa nhãn thật và timing_rows chứa ID dùng để đo độ trễ. Mỗi mảng như 42_A lưu điểm lớp dương cho toàn bộ tập test.
