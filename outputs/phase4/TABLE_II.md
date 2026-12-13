# Đối chiếu Table II · 40.000 mẫu test

Chỉ số trung bình của mỗi mô hình trên bộ dữ liệu tái dựng. Dấu ± là độ lệch chuẩn mẫu giữa các seed. Chênh lệch F1 tính bằng điểm phần trăm so với bảng II, trang 6916 của [Yu và cộng sự](https://doi.org/10.1109/TDSC.2026.3669652).

| Mô hình | Lần chạy | Accuracy | Precision | Recall | F1 | F1 bài báo | Chênh lệch |
|---|---:|---:|---:|---:|---:|---:|---:|
| ANN | 3 | 98.504 ± 0.069% | 99.122 ± 0.359% | 97.123 ± 0.495% | 98.111 ± 0.094% | 91.57% | +6.541 |
| LSTM | 3 | 97.725 ± 0.259% | 99.049 ± 0.319% | 95.229 ± 0.942% | 97.099 ± 0.349% | 96.46% | +0.639 |
| TextCNN | 3 | 98.297 ± 0.025% | 99.646 ± 0.086% | 96.083 ± 0.067% | 97.832 ± 0.031% | 96.46% | +1.372 |
| CLCNN | 1 | 81.157% | 68.084% | 99.569% | 80.870% | 96.61% | -15.740 |
| CLCNN + RL | 1 | 81.275% | 68.221% | 99.569% | 80.967% | 96.42% | -15.453 |

CLCNN dùng λ = 0,3 trước hiệu chỉnh BatchNorm. CLCNN + RL dùng Double DQN rút gọn với cùng checkpoint. Hai dòng này dùng lại seed 42, chưa đo biến thiên giữa các seed.

Cùng tập test không có nghĩa là cùng dữ liệu hoặc cấu hình với bài báo. Không dùng chênh lệch này để kết luận mô hình vượt tác giả. Ba WAF chưa được tái hiện.

[Từng lần chạy](runs.csv) · [Ma trận nhầm lẫn](confusion.png) · [Đường học](validation.png)
