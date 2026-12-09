# Báo cáo Ngày 5 — TV3

**T14 — Đang làm.** Đã xác nhận điều kiện kích hoạt trên ba tập dữ liệu và chạy demo một lượt chuẩn hóa phòng thủ. Đầu ra còn thiếu là agent đã huấn luyện và kết quả đánh giá policy trên dữ liệu độc lập.

## 1. Kết quả CNN và số lượt có thể kích hoạt

Đánh giá dùng checkpoint `results/cnn/best.pt`. Môi trường mở lượt khi điểm SQLi ban đầu nằm trong khoảng **40–60%**, tính cả hai đầu mút. Confidence là điểm softmax của lớp SQLi, chưa hiệu chỉnh thành xác suất.

| Tập | Tổng số mẫu | Benign trong vùng | SQLi trong vùng | SQLi bị bỏ sót |
|---|---:|---:|---:|---:|
| Train | 18.093 | 0 | 1 | 2 |
| Validation | 6.031 | 1 | 0 | 2 |
| Test chuẩn | 6.032 | 0 | 0 | 0 |

- **Train** có một ca SQLi bị bỏ sót ở **44,89%**, nằm trong vùng kích hoạt. Ca bỏ sót còn lại có điểm **13,76%**.
- **Validation** có một ca benign trong vùng kích hoạt ở **43,91%**. Hai ca SQLi bị bỏ sót có điểm **5,35%** và **8,27%**, đều dưới ngưỡng 40%.
- **Test chuẩn** có 3.861 mẫu benign và 2.171 mẫu SQLi. CNN dự đoán đúng cả 6.032 mẫu. Accuracy, Precision, Recall và F1 đều đạt **100% trên tập này**. Với điều kiện kích hoạt hiện tại, pipeline có agent sẽ giữ nguyên dự đoán CNN trên tập test này vì có **0 lượt** được mở.

Một lượt đủ điều kiện trong tập train chỉ phù hợp để kiểm tra luồng xử lý. Cần thêm dữ liệu có nhãn và có ngữ cảnh để huấn luyện policy và đánh giá tác động lên Recall, trong khi giữ lại tập đánh giá độc lập.

## 2. Demo chuẩn hóa phòng thủ trên Streamlit

![Nhật ký chuẩn hóa phòng thủ](images/day5_demo_result_1.png)

Trong **Nhật ký chuẩn hóa phòng thủ**, nút **Chạy mẫu đối chứng** phát lại một chuỗi thao tác cố định trên mẫu benign có ngữ cảnh SQLite. Lượt đối chứng được chạy trực tiếp để kiểm tra giao diện và nhật ký. Điểm ban đầu của mẫu nằm ngoài vùng kích hoạt thông thường.

| Thao tác | Trạng thái | Confidence trước | Confidence sau | Reward |
|---|---|---:|---:|---:|
| `remove_comments` | Đầu vào thay đổi | 1,1253% | 0,1017% | −0,010235 |
| `normalize_case` | Đầu vào thay đổi | 0,1017% | 6,3811% | +0,062794 |
| `normalize_whitespace` | Đầu vào thay đổi | 6,3811% | 9,7955% | +0,034144 |
| `skip` | Kết thúc lượt | 9,7955% | 9,7955% | 0,000000 |

Mẫu vẫn được CNN phân loại là benign. Điểm SQLi tăng **8,6702 điểm phần trăm**. Hai bước có reward dương trên mẫu benign, vì vậy cần theo dõi cảnh báo nhầm cùng với reward khi đánh giá policy. Lý do dừng được ghi là `skip`.

Bộ đối chứng chuẩn hóa gồm **12 mẫu benign** có **0 cảnh báo nhầm trước và 0 cảnh báo nhầm sau**. Bộ kiểm thử tự động ghi nhận **10/10 bài đạt**.

## 3. Phần còn lại của Ngày 5

1. **T14 — TV3:** Dùng `skip` ngay và chuỗi chuẩn hóa cố định làm hai mốc so sánh. Dùng ca train đủ điều kiện để kiểm tra luồng xử lý và giữ ca benign ở validation để kiểm tra cảnh báo nhầm. Sau khi có đủ dữ liệu phù hợp, huấn luyện policy với checkpoint CNN cố định và lưu nhật ký thao tác, nhãn dự đoán, điểm trước/sau, reward và lý do dừng.
2. **T15 — phối hợp TV1:** Bàn giao bảng so sánh CNN gốc, CNN với chuỗi cố định và CNN với agent. Ghi Recall SQLi, số cảnh báo nhầm và số lượt thực sự được kích hoạt cho mỗi phương án. Kết quả trên test chuẩn hiện chỉ là mốc CNN với điều kiện kích hoạt hiện tại.
3. **T16 — phối hợp TV4:** Dùng ảnh demo đã chụp và bảng thao tác ở trên để bàn giao luồng hiển thị. Khi có policy, bổ sung nhật ký một lượt do agent điều khiển cho phần tích hợp.

## 4. Cách chạy lại

Chạy từ thư mục gốc của repo trong CMD sau khi kích hoạt `.venv`.

```cmd
python -m src.evaluation.evaluate_cnn
python -m src.evaluation.evaluate_confidence
python -m src.evaluation.evaluate_confidence --test data/processed/train.csv --output results/day5_train_confidence.json
python -m src.evaluation.evaluate_confidence --test data/processed/val.csv --output results/day5_val_confidence.json
python -m src.evaluation.check_normalization
python -m unittest discover -s tests -v
python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Nguồn số liệu cục bộ gồm `results/cnn/test_metrics.json`, `results/day4_confidence.json`, `results/day5_train_confidence.json`, `results/day5_val_confidence.json` và `results/day3_normalization_controls.json`. Phần demo đối chiếu thêm với ảnh Streamlit của TV3. Xem [bàn giao Ngày 4](DAY4_RESULTS.md) để tra giao diện môi trường và điều kiện dừng.
