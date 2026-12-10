# Báo cáo Ngày 5 — TV3

**T14 — Đang làm.** Đã xác nhận điều kiện kích hoạt, chạy demo chuẩn hóa phòng thủ và kiểm chứng vòng học, lưu, nạp policy bằng predictor giả lập. Còn thiếu policy huấn luyện với CNN thật và kết quả đánh giá trên dữ liệu độc lập.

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

### Kiểm tra hai lượt `skip` với điều kiện kích hoạt bình thường

Cả hai mẫu đều tự mở lượt ở ngưỡng 40–60%. Sau một bước `skip`, confidence và nhãn dự đoán giữ nguyên.

| Tập | Nhãn thật | CNN trước → sau | Confidence trước → sau | Số bước | Lý do dừng cuối |
|---|---|---|---|---:|---|
| Train | SQLi (`1`) | Benign (`0`) → Benign (`0`) | 44,8910% → 44,8910% | 1 | `skip` |
| Validation | Benign (`0`) | Benign (`0`) → Benign (`0`) | 43,9149% → 43,9149% | 1 | `skip` |

Ca train vẫn bị bỏ sót khi chọn `skip`. Ca validation giữ nguyên nhãn benign và là mốc để so sánh cảnh báo nhầm khi thử policy đã học.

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

### Kiểm thử vòng học bằng predictor giả lập

Script `src/rl/train_policy.py` đã chạy vòng học, lưu bảng Q vào `results/day5_policy_smoke.json` và nạp lại policy để kiểm tra hai ca. File JSON ghi phạm vi `simulated`.

| Ca giả lập | Thao tác sau khi nạp lại policy | Nhãn cuối | Lý do dừng |
|---|---|---:|---|
| `benign_control` | `skip` | 0 | `skip` |
| `simulated_miss` | `normalize_whitespace` → `skip` | 1 | `skip` |

Hai ca cho kết quả đúng kỳ vọng. Bài thử xác nhận vòng học và việc lưu, nạp policy. Kết quả huấn luyện với CNN thật và các chỉ số Recall, cảnh báo nhầm trên tập đánh giá riêng vẫn đang chờ dữ liệu phù hợp.

## 3. Phần còn lại của Ngày 5

1. **T14 — TV3:** Đã kiểm tra `skip` trên một ca train và một ca validation đủ điều kiện, đồng thời xác nhận policy giả lập nạp lại được. Sau khi có đủ dữ liệu phù hợp, huấn luyện policy với checkpoint CNN cố định và lưu nhật ký thao tác, nhãn dự đoán, điểm trước/sau, reward và lý do dừng. Dùng `skip` ngay và chuỗi chuẩn hóa cố định làm hai mốc so sánh.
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
python -m src.rl.train_policy
python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Nguồn số liệu cục bộ gồm `results/cnn/test_metrics.json`, `results/day4_confidence.json`, `results/day5_train_confidence.json`, `results/day5_val_confidence.json` và `results/day3_normalization_controls.json`. Phần demo đối chiếu thêm với ảnh Streamlit của TV3. Xem [bàn giao Ngày 4](DAY4_RESULTS.md) để tra giao diện môi trường và điều kiện dừng.
