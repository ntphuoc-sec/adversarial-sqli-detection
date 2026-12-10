# Báo cáo Ngày 5 — TV3

| Nhiệm vụ | Tiến độ trên `tv3` |
|---|---|
| **T14 · Huấn luyện RL de-obfuscation** | Đã hoàn thành đầu ra thí nghiệm cục bộ. Có policy huấn luyện với checkpoint CNN thật, kết quả đánh giá và nhật ký từng lượt. Workbook vẫn ghi **Đang làm**. |
| **T15 · So sánh CLCNN và CLCNN+RL** | Đã có bảng trước/sau và kiểm định trên cùng tập đánh giá. Còn thiếu biểu đồ so sánh để bàn giao. |
| **T16 · Tích hợp RL vào demo** | Streamlit đã hiển thị nhật ký chuẩn hóa trên mẫu benign. Còn thiếu lượt do policy đã học điều khiển. |

## 1. Mốc CNN trên dữ liệu chuẩn

Môi trường mở lượt khi điểm SQLi ban đầu thuộc khoảng **40–60%**, tính cả hai đầu mút. Confidence là điểm softmax của lớp SQLi và chưa được hiệu chỉnh thành xác suất.

| Tập chuẩn | Tổng mẫu | Benign trong vùng | SQLi trong vùng | SQLi bị bỏ sót |
|---|---:|---:|---:|---:|
| Train | 18.093 | 0 | 1 | 2 |
| Validation | 6.031 | 1 | 0 | 2 |
| Test | 6.032 | 0 | 0 | 0 |

CNN đạt **100% Accuracy, Precision, Recall và F1** trên 6.032 mẫu test chuẩn. Vì không có mẫu nào trong vùng kích hoạt, CNN+RL sẽ giữ dự đoán của CNN trên tập này theo điều kiện hiện tại. Đây là kết quả CNN và kiểm tra điều kiện kích hoạt, nên phần đánh giá tác động của agent dùng tập được mô tả bên dưới.

## 2. Huấn luyện và đánh giá policy với CNN thật

Policy Q-learning được huấn luyện trong **60 epoch** trên 300 mẫu có nhãn, gồm 150 benign và 150 SQLi. Tập đánh giá có 300 mẫu khác với cùng phân bố nhãn. Các mẫu gốc của tập huấn luyện policy thuộc `data/processed/train.csv`, còn các mẫu gốc của tập đánh giá thuộc `data/processed/val.csv`. Kiểm tra hai tệp JSON xác nhận 300 mẫu của mỗi tập có mặt trong CSV nguồn tương ứng và không có chuỗi gốc hoặc chuỗi đầu vào trùng giữa hai tập. ID được đánh số lại trong mỗi tập.

Hai tập dữ liệu, policy và báo cáo đánh giá ghi cùng mã MD5 với checkpoint cục bộ `results/cnn/best.pt`. Bảng Q lưu **60 trạng thái**. Mã hiện tại bổ sung đặc trưng đầu vào vào state, điều chỉnh cách chia khoảng confidence và thêm điểm thưởng khi một bước chuẩn hóa đưa confidence về phía nhãn đúng trong lúc mô hình vẫn dự đoán sai. Script đánh giá cũng đếm mỗi mẫu tối đa một lần trong từng nhóm phân tích.

Tệp policy ghi `episodes_trained: 0` vì biến đếm trong mã hiện tại chưa được tăng. Nhật ký lý do dừng ghi **18.000 lượt huấn luyện kết thúc**, bằng 300 mẫu × 60 epoch. Reward dùng để học policy có thành phần dựa trên nhãn thật. Reward trong bản ghi từng bước đánh giá là giá trị do môi trường trả về.

### So sánh trên 300 mẫu đánh giá

| Chỉ số | CNN trước RL | CNN + policy | Thay đổi |
|---|---:|---:|---:|
| Recall SQLi (150 mẫu) | 43/150 · 28,67% | 51/150 · 34,00% | +5,33 điểm phần trăm |
| Cảnh báo nhầm benign (150 mẫu) | 50/150 · 33,33% | 18/150 · 12,00% | −21,33 điểm phần trăm |
| Confidence SQLi trung bình trên mẫu SQLi | 47,01% | 50,24% | +3,23 điểm phần trăm |
| Confidence SQLi trung bình trên mẫu benign | 47,86% | 37,23% | −10,63 điểm phần trăm |

Cả **300/300** lượt đánh giá đều được kích hoạt và kết thúc bằng `skip`. Trong đó, **201 lượt** chỉ chọn `skip`, **97 lượt** chọn một thao tác chuẩn hóa và **2 lượt** chọn hai thao tác chuẩn hóa trước khi dừng. Có **99/300 lượt (33%)** chọn ít nhất một thao tác chuẩn hóa, trong đó **43 lượt** thực sự làm thay đổi văn bản. Nhật ký có **401 bước**, tính cả thao tác dừng, trung bình **1,337 bước/lượt**.

### Kiểm định cặp trước và sau

Kiểm định McNemar có hiệu chỉnh liên tục dùng nhãn dự đoán trước và sau trên cùng mẫu. Bảng dưới đây được tính lại từ nhật ký đánh giá.

| Chỉ số | Từ sai sang đúng | Từ đúng sang sai | χ² | p-value |
|---|---:|---:|---:|---:|
| Recall SQLi | 9 | 1 | 4,9000 | 0,026857 |
| Cảnh báo nhầm benign | 32 | 0 | 30,0312 | ≈ 4,25 × 10⁻⁸ |

Hai kết quả có p-value dưới 0,05 theo phép kiểm định đã dùng. Với benign, quan sát **0 cảnh báo nhầm mới** chỉ áp dụng cho 150 mẫu trong lần đánh giá này. Tệp thống kê làm tròn p-value benign thành `0.0` ở sáu chữ số thập phân.

### Phạm vi kết quả

- Tập đánh giá được giữ riêng khi huấn luyện **policy**. CSV nguồn là `val.csv`, đã dùng để chọn checkpoint **CNN**. Mức cải thiện vì vậy được báo cáo trên tập đánh giá nội bộ này và cần được kiểm chứng trên dữ liệu độc lập với cả CNN lẫn policy.
- Cả 300 mẫu đánh giá đều thuộc vùng kích hoạt, còn tập test chuẩn có 0 mẫu trong vùng. Hai tập cho biết hành vi ở hai điều kiện lấy mẫu khác nhau.
- Bảng T15 so sánh dự đoán trước và sau policy trên cùng 300 mẫu. Nhật ký hiện có hai phương án này. Phương án chuẩn hóa theo chuỗi cố định mới được kiểm tra riêng trên mẫu benign của demo.
- Các tệp dữ liệu thí nghiệm và kết quả JSON được `.gitignore` loại khỏi Git. Bằng chứng cho T14 hiện nằm trong các đầu ra cục bộ của checkout này.

## 3. Kiểm thử và demo

- Bài thử ban đầu với predictor giả lập dùng để kiểm chứng vòng học và lưu/nạp bảng Q. Lượt kiểm tra nhỏ với CNN thật có 40 mẫu đánh giá và được lưu riêng trong `results/day5_rl_eval_smoke.json`. Bảng kết quả ở trên dùng lượt đầy đủ 300 mẫu.
- Demo Streamlit phát lại một chuỗi chuẩn hóa cố định trên mẫu benign có ngữ cảnh SQLite. Ảnh và nhật ký lưu được ghi nhận confidence SQLi từ **1,1253%** lên **9,7955%**, với nhãn benign ở cả hai đầu. Bộ 12 mẫu benign đối chứng ghi **0 cảnh báo nhầm trước và sau**. [Ảnh demo](images/day5_demo_result_1.png)
- Lần rà soát này chạy lại **10/10 unit test**, kiểm tra bảng nhật ký Streamlit bằng AppTest và đối chiếu kết quả McNemar với JSON lưu. Số liệu huấn luyện và đánh giá được kiểm tra từ đầu ra đã lưu.
- Nhánh có thêm [script thống kê](../src/rl/significance_test.py) và [tiện ích chọn thiết bị](../src/utils/device.py). Tiện ích chọn thiết bị chưa được nối vào lệnh huấn luyện hoặc đánh giá hiện tại.

## 4. Tệp đối chiếu

| Nội dung | Tệp cục bộ |
|---|---|
| Tập huấn luyện và tập đánh giá policy | `data/adversarial/train.json`, `data/adversarial/test.json` |
| Policy, cấu hình chạy và tổng hợp huấn luyện | `results/day5_rl_policy.json` |
| Metric trước/sau và nhật ký từng lượt | `results/day5_rl_eval.json` |
| Kiểm định McNemar | `results/day5_rl_significance.json` |
| Kết quả CNN chuẩn và phân bố confidence | `results/cnn/test_metrics.json`, `results/day4_confidence.json`, `results/day5_train_confidence.json`, `results/day5_val_confidence.json` |
| Đối chứng chuẩn hóa benign | `results/day3_normalization_controls.json` |

Xem [bàn giao Ngày 4](DAY4_RESULTS.md) để đối chiếu giao diện môi trường và điều kiện dừng. Xem [timeline](../outputs/timeline-7-ngay/timeline_phan_cong_7_ngay.xlsx) để đối chiếu tiêu chí bàn giao T14–T16.
