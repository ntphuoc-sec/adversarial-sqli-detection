# Kết quả thực nghiệm của nhóm G05

[Trang dự án](README.md) · [Dữ liệu](#dữ-liệu) · [Phân loại](#phân-loại) · [Double DQN](#double-dqn) · [Huấn luyện đối kháng](#huấn-luyện-đối-kháng) · [Thí nghiệm mở rộng](#thí-nghiệm-mở-rộng) · [Hiệu năng](#hiệu-năng)

**Hiệu chỉnh BatchNorm giúp cải thiện F1 trung bình 12,174 điểm phần trăm.** Khi thêm Double DQN vào CLCNN đã hiệu chỉnh, F1 trung bình thay đổi −0,00078 điểm phần trăm. Chỉ seed 43 cải thiện. Kết quả trên ba seed chưa cho thấy lợi ích ổn định của RL.

## Dữ liệu

| Tập dữ liệu | Train | Validation | Test | Mục đích |
|---|---:|---:|---:|---|
| [Tập tái dựng](outputs/phase12/corpus/manifest.json) | 120.000 | 40.000 | 40.000 | CLCNN, mô hình đối chứng, Double DQN |
| [HttpParamsDataset](data/DATASET.md) | 18.093 | 6.031 | 6.032 | CNN gốc, Q-learning, FGM, thí nghiệm mở rộng |

Tập tái dựng có 24.000 benign và 16.000 SQLi trong test. Nhóm không tìm thấy chuỗi mã hóa trùng giữa các tập sau khi giới hạn ở 200 ký tự. Tuy nhiên, 50.994/120.000 mẫu train dài hơn giới hạn này. Các tập dùng chung nguồn nên kết quả chưa đo khả năng khái quát sang nguồn mới. Với bộ nhỏ, 48 dòng test trùng biểu diễn với train hoặc validation. Sau khi loại chúng, CNN gốc vẫn đúng 5.984/5.984 mẫu.

[Quy trình làm sạch và chia dữ liệu](docs/CLCNN_PHASE12.md) · [Kiểm tra cấu hình và SHA-256 nội bộ](outputs/paper_parity.json)

SQLi là lớp dương. Precision đo tỷ lệ dự đoán SQLi đúng trong số cảnh báo. Recall đo tỷ lệ SQLi phát hiện được. F1 là trung bình điều hòa của hai tỷ lệ này. FP là số báo nhầm, FN là số bỏ sót. Dấu ± chỉ độ lệch chuẩn mẫu giữa các seed, không phải khoảng tin cậy.

## Phân loại

### Năm mô hình trên cùng 40.000 mẫu test

| Mô hình | Lần chạy | Accuracy | Precision | Recall | F1 | F1 bài báo |
|---|---:|---:|---:|---:|---:|---:|
| ANN | 3 | 98,504 ± 0,069% | 99,122 ± 0,359% | 97,123 ± 0,495% | 98,111 ± 0,094% | 91,57% |
| LSTM | 3 | 97,725 ± 0,259% | 99,049 ± 0,319% | 95,229 ± 0,942% | 97,099 ± 0,349% | 96,46% |
| TextCNN | 3 | 98,297 ± 0,025% | 99,646 ± 0,086% | 96,083 ± 0,067% | 97,832 ± 0,031% | 96,46% |
| CLCNN | 1 | 81,157% | 68,084% | 99,569% | 80,870% | 96,61% |
| CLCNN + RL | 1 | 81,275% | 68,221% | 99,569% | 80,967% | 96,42% |

Cột cuối trích [Bảng II của bài báo](outputs/phase4/TABLE_II.md). Hai dòng CLCNN dùng seed 42 trước hiệu chỉnh BatchNorm. Ba mô hình còn lại dùng seed 42–44. Cách chia dữ liệu và cấu hình khác tác giả nên không thể xếp hạng trực tiếp với bài báo. Ba hệ thống WAF nằm ngoài phép so sánh này.

[Chỉ số từng lần chạy](outputs/phase4/runs.csv) · [Ma trận nhầm lẫn](outputs/phase4/confusion.png) · [Cấu hình](docs/PHASE4.md)

### Confidence Penalty ở seed 42

| Dữ liệu | λ | Epoch đã chọn | F1 test | FP | FN | Mẫu trong vùng RL |
|---|---:|---:|---:|---:|---:|---:|
| Tái dựng | 0 | 1 | 83,542% | 6.198 | 76 | 4.871 |
| Tái dựng | 0,3 | 1 | 80,870% | 7.468 | 69 | 6.234 |
| HttpParamsDataset | 0 | 4 | 97,835% | 0 | 92 | 137 |
| HttpParamsDataset | 0,3 | 5 | 98,361% | 0 | 70 | 137 |

Nhóm chọn epoch có F1 validation cao nhất, ưu tiên epoch sớm nếu bằng điểm. Trên tập tái dựng, tăng λ đưa thêm 1.363 mẫu vào vùng 40–60% nhưng F1 giảm 2,672 điểm phần trăm. [Kết quả đầy đủ và Hình 6](outputs/phase12/RESULTS.md)

## Double DQN

Nhóm tính lại thống kê BatchNorm ở đầu phân loại trên 4.096 mẫu train khi tắt dropout, giữ nguyên trọng số. Sau đó nhóm học chính sách 3 hành động, tối đa 2 bước. Mã tham chiếu có 13 hành động. Các seed dùng lại cùng 40.000 mẫu test.

| Phương pháp | F1 trung bình ± độ lệch chuẩn |
|---|---:|
| CLCNN ban đầu | 86,9834 ± 10,4969% |
| CLCNN sau hiệu chỉnh | 99,1574 ± 0,0409% |
| Sau hiệu chỉnh + chuẩn hóa cố định | 99,1514 ± 0,0650% |
| Sau hiệu chỉnh + Double DQN | 99,1566 ± 0,0607% |

| Seed | F1 ban đầu | F1 sau hiệu chỉnh | F1 thêm Double DQN | Mẫu vào RL | Sửa đúng | Sai thêm |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 80,870% | 99,179% | 99,177% | 41 | 7 | 8 |
| 43 | 80,976% | 99,183% | 99,205% | 31 | 8 | 1 |
| 44 | 99,104% | 99,110% | 99,088% | 49 | 5 | 12 |

Ở seed 42, hiệu chỉnh giảm FP từ 7.468 xuống 35 nhưng tăng FN từ 69 lên 226. Sau khi thêm RL, FP là 43 và FN là 219. Việc hiệu chỉnh diễn ra sau khi nhóm xem kết quả ban đầu, nên cần xác nhận trên tập độc lập.

| Seed | Toàn tập trước → sau | Riêng nhóm vào RL trước → sau | Sửa đúng | Sai thêm | Chênh lệch toàn tập (điểm %) |
|---|---:|---:|---:|---:|---:|
| 42 | 99,3475% → 99,3450% | 60,98% → 58,54% | 7 | 8 | −0,0025 |
| 43 | 99,3500% → 99,3675% | 45,16% → 67,74% | 8 | 1 | +0,0175 |
| 44 | 99,2925% → 99,2750% | 61,22% → 46,94% | 5 | 12 | −0,0175 |

[Nhật ký tổng hợp](outputs/phase5/summary.json) · [Phân nhánh và Hình 9](docs/PHASE6.md) · [Huấn luyện tác tử](docs/PHASE3.md)

![So sánh F1 qua ba seed](outputs/phase5/comparison.png)

## Huấn luyện đối kháng

### CLCNN qua ba vòng

Nhóm bắt đầu từ CLCNN chưa hiệu chỉnh ở seed 42. Mỗi vòng dùng 20.000 dòng train chuẩn và học một epoch. Vòng 1 và 2 lấy mẫu lặp để bổ sung 10.000 dòng mỗi vòng. Vòng 3 chỉ có dữ liệu chuẩn. Các chỉ số phân loại dưới đây dùng cùng 40.000 mẫu test chuẩn.

| Vòng | Biến thể nhận ra sau học | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 81,157% | 68,084% | 99,569% | 80,870% | 7468 | 69 |
| 1 | 20/21 | 78,895% | 65,509% | 99,763% | 79,086% | 8404 | 38 |
| 2 | 2/2 | 98,885% | 98,298% | 98,925% | 98,611% | 274 | 172 |
| 3 | — | 82,823% | 70,096% | 99,506% | 82,251% | 6792 | 79 |

**2/2 là kết quả đo lại trên hai mẫu vừa học.** Vòng 2 có F1 test chuẩn cao nhất trong ba vòng. Đây là quan sát sau thực nghiệm. Vòng 3 không có biến thể mới để tính Recall đối kháng.

[Nhật ký và cấu hình](outputs/adversarial_training/summary.json) · [Hình 7 nội bộ](outputs/adversarial_training/figure7_recall.png) · [Hình 8 nội bộ](outputs/adversarial_training/figure8_f1.png)

### Đánh giá bổ sung tại vòng 2

| Nhóm trong nhật ký | Số mẫu | Nhận ra trước | Nhận ra sau | Recall sau |
|---|---:|---:|---:|---:|
| author_reference | 20 | 0 | 12 | 60% |
| all_local | 25 | 0 | 17 | 68% |
| surface | 25 | 0 | 15 | 60% |
| semantic | 1 | 0 | 1 | 100% |

Mức ban đầu bằng 0 do chỉ chọn các mẫu mô hình ban đầu bỏ sót. Bốn nhóm dùng chung 64 mẫu nguồn từ validation với thí nghiệm huấn luyện. Không cộng các hàng hoặc suy rộng từ nhóm chỉ có một mẫu. [Phép đo nội bộ](outputs/adversarial_benchmark/table_iii_iv_local.json) chưa tương đương Bảng III–IV của tác giả.

### CNN gốc và Q-learning

Trên 300 mẫu khó lấy từ validation của CNN gốc, mỗi lớp có 150 mẫu. Phép đo này tách biệt với CLCNN và Double DQN.

| Phương pháp | Phát hiện SQLi | Recall | Báo nhầm | Tỷ lệ báo nhầm |
|---|---:|---:|---:|---:|
| CNN gốc | 33 | 22,00% | 49 | 32,67% |
| CNN + Q-learning | 37 | 24,67% | 33 | 22,00% |
| CNN + chuẩn hóa cố định | 51 | 34,00% | 13 | 8,67% |

Theo [kiểm định McNemar có hiệu chỉnh liên tục](docs/history/DAY5_TV1.md), Q-learning giảm báo nhầm so với CNN gốc (p = 0,0004). Mức tăng Recall chưa có ý nghĩa ở ngưỡng 5% (p = 0,134). Chuẩn hóa cố định cho kết quả tốt nhất trên cả hai chỉ số.

Trong [thí nghiệm FGM riêng](docs/finetune_metrics.json), trước và sau một epoch tinh chỉnh trên 18.093 mẫu, F1 validation đều đạt 99,954% và F1 test chuẩn đạt 100%. Chưa thể kết luận về độ bền đối kháng từ hai chỉ số này.

## Thí nghiệm mở rộng

Nhóm kiểm tra liệu Attention có thay đổi tác động của Confidence Penalty lên tỷ lệ mẫu vào vùng RL. Bốn cấu hình chạy một epoch trên mỗi seed 42–44, tổng cộng 12 lượt, cùng 6.032 mẫu test HttpParamsDataset.

| Cấu hình | Vào vùng RL | F1 | Recall | FPR | Độ trễ TB / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|
| A · Tắt, λ = 0 | 0,0332% | 99,9923% | 99,9846% | 0% | 3,72 / 2,96 / 8,56 |
| B · Bật, λ = 0 | 0,0055% | 100% | 100% | 0% | 7,98 / 6,59 / 17,18 |
| C · Tắt, λ = 0,3 | 0,0332% | 99,9923% | 99,9846% | 0% | 3,05 / 2,71 / 5,45 |
| D · Bật, λ = 0,3 | 0,0111% | 100% | 100% | 0% | 4,97 / 4,61 / 10,54 |

Chênh lệch tương tác (D−B)−(C−A) trung bình là +0,00553 ± 0,00957 điểm phần trăm. Chỉ seed 43 có chênh lệch, tương ứng một mẫu. Mỗi lượt có tối đa bốn mẫu vào vùng RL nên chưa đủ bằng chứng về tương tác ổn định. [Thiết kế và kết quả từng seed](docs/PHASE7.md)

## Hiệu năng

### Năm mô hình trên cùng 512 mẫu

Seed 42, bốn luồng CPU, 20 lượt làm nóng, mỗi mô hình chạy trong tiến trình riêng. Các checkpoint theo Bảng II. Thời gian CPU cộng dồn trên các luồng. RAM tính theo bộ nhớ thường trú trung bình của cả tiến trình, gồm Python và PyTorch.

| Mô hình | TB (ms/mẫu) | P95 (ms) | CPU (ms/mẫu) | RAM (MiB) |
|---|---:|---:|---:|---:|
| ANN | 0,15 | 0,22 | 0,58 | 240,8 |
| LSTM | 2,49 | 3,03 | 3,02 | 244,9 |
| TextCNN | 0,94 | 1,58 | 1,22 | 244,7 |
| CLCNN | 4,56 | 8,00 | 4,79 | 244,6 |
| CLCNN + Double DQN | 5,63 | 10,31 | 5,95 | 246,7 |

[Thời gian từng lượt, ID mẫu và mã băm checkpoint](outputs/phase8/resources.json)

### Độ trễ sau hiệu chỉnh, tách theo nhánh

| Seed | Nhánh | Số dòng test | Lượt đo | TB (ms) | P50 (ms) | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| 42 | Trực tiếp | 256 | 1.280 | 1,71 | 1,64 | 2,13 |
| 42 | Có RL | 41 | 205 | 4,97 | 5,19 | 6,34 |
| 43 | Trực tiếp | 256 | 1.280 | 1,69 | 1,62 | 2,10 |
| 43 | Có RL | 31 | 155 | 4,90 | 5,15 | 6,04 |
| 44 | Trực tiếp | 256 | 1.280 | 1,87 | 1,67 | 2,91 |
| 44 | Có RL | 49 | 245 | 5,64 | 5,34 | 9,60 |

[Phép đo theo nhánh](docs/PHASE8.md) lặp năm lần trên mỗi mẫu. Mỗi seed dùng 256 mẫu trực tiếp và toàn bộ mẫu vào RL. Quy trình và checkpoint khác bảng 512 mẫu. Cả hai phép đo đều chạy ngoại tuyến, chưa đánh giá dịch vụ dưới tải đồng thời.
