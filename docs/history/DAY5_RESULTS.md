# Báo cáo Ngày 5 — TV3

> Cập nhật 10/12/2026 (TV1): chạy lại toàn bộ số liệu bằng checkpoint chung `results/cnn/best.pt` trên `main` và sửa các nhận xét theo số mới. Code của T14 giữ nguyên.

**T14 — Hoàn thành.** Đã huấn luyện Q-learning 5 action trên tập adversarial tổng hợp sinh từ `train.csv`, đánh giá trên tập độc lập sinh từ `val.csv`. Policy nạp lại được, có nhật ký action/reward, kết quả định lượng trước/sau trên Recall SQLi và cảnh báo nhầm benign. Theo kiểm định McNemar, mức giảm cảnh báo nhầm có ý nghĩa thống kê, còn mức tăng Recall thì chưa.

## 1. Kết quả CNN và số lượt có thể kích hoạt

Đánh giá dùng checkpoint `results/cnn/best.pt`. Môi trường mở lượt khi điểm SQLi ban đầu nằm trong khoảng **40–60%**, tính cả hai đầu mút. Confidence là điểm softmax của lớp SQLi, chưa hiệu chỉnh thành xác suất.

| Tập | Tổng số mẫu | Benign trong vùng | SQLi trong vùng | SQLi bị bỏ sót |
|---|---:|---:|---:|---:|
| Train | 18.093 | 0 | 2 | 2 |
| Validation | 6.031 | 1 | 0 | 2 |
| Test chuẩn | 6.032 | 0 | 0 | 0 |

- **Train** có hai ca SQLi trong vùng kích hoạt: một ca bị bỏ sót ở **42,58%** và một ca được phát hiện đúng ở **55,31%**. Ca bỏ sót còn lại có điểm **2,47%**.
- **Validation** có một ca benign trong vùng kích hoạt ở **41,80%**. Hai ca SQLi bị bỏ sót có điểm **4,74%** và **8,46%**, đều dưới ngưỡng 40%.
- **Test chuẩn** có 3.861 mẫu benign và 2.171 mẫu SQLi. CNN dự đoán đúng cả 6.032 mẫu. Accuracy, Precision, Recall và F1 đều đạt **100% trên tập này**. Với điều kiện kích hoạt hiện tại, pipeline có agent sẽ giữ nguyên dự đoán CNN trên tập test này vì có **0 lượt** được mở.

Số mẫu tự nhiên rơi vào vùng kích hoạt quá ít để huấn luyện và đánh giá policy. Vì vậy mục 3 sinh thêm tập adversarial tổng hợp từ `train.csv` (train) và `val.csv` (test), giữ nguyên `test.csv` chuẩn làm mốc CNN.

### Kiểm tra hai lượt `skip` với điều kiện kích hoạt bình thường

Cả hai mẫu đều tự mở lượt ở ngưỡng 40–60%. Sau một bước `skip`, confidence và nhãn dự đoán giữ nguyên.

| Tập | Nhãn thật | CNN trước → sau | Confidence trước → sau | Số bước | Lý do dừng cuối |
|---|---|---|---|---|---|
| Train | SQLi (`1`) | Benign (`0`) → Benign (`0`) | 42,5808% → 42,5808% | 1 | `skip` |
| Validation | Benign (`0`) | Benign (`0`) → Benign (`0`) | 41,7972% → 41,7972% | 1 | `skip` |

Hai lượt này là mốc baseline: `skip` không cải thiện recall SQLi, không giảm cảnh báo nhầm benign.

## 2. Demo chuẩn hóa phòng thủ trên Streamlit

![Nhật ký chuẩn hóa phòng thủ](../images/day5_demo_result_1.png)

Trong **Nhật ký chuẩn hóa phòng thủ**, nút **Chạy mẫu đối chứng** phát lại một chuỗi thao tác cố định trên mẫu benign có ngữ cảnh SQLite. Lượt đối chứng được chạy trực tiếp để kiểm tra giao diện và nhật ký. Điểm ban đầu của mẫu nằm ngoài vùng kích hoạt thông thường.

| Thao tác | Trạng thái | Confidence trước | Confidence sau | Reward |
|---|---|---:|---:|---:|
| `remove_comments` | Đầu vào thay đổi | 0,9942% | 0,0839% | −0,009103 |
| `normalize_case` | Đầu vào thay đổi | 0,0839% | 8,0112% | +0,079274 |
| `normalize_whitespace` | Đầu vào thay đổi | 8,0112% | 10,2522% | +0,022410 |
| `skip` | Kết thúc lượt | 10,2522% | 10,2522% | 0,000000 |

Mẫu vẫn được CNN phân loại là benign. Điểm SQLi tăng **9,2580 điểm phần trăm**. Hai bước có reward dương trên mẫu benign, vì vậy cần theo dõi cảnh báo nhầm cùng với reward khi đánh giá policy. Lý do dừng được ghi là `skip`.

Bộ đối chứng chuẩn hóa gồm **12 mẫu benign** có **0 cảnh báo nhầm trước và 0 cảnh báo nhầm sau**. Bộ kiểm thử tự động ghi nhận **10/10 bài đạt** sau khi bổ sung policy học với CNN thật.

## 3. Huấn luyện RL de-obfuscation với CNN thật (T14)

### 3.1. Thiết kế tập adversarial

Script `src/rl/build_adversarial_set.py` sinh hai tập **disjoint**:

- **Train** (`data/adversarial/train.json`): 300 mẫu, 150 benign + 150 SQLi, sinh từ `data/processed/train.csv`.
- **Test** (`data/adversarial/test.json`): 300 mẫu, 150 benign + 150 SQLi, sinh từ `data/processed/val.csv`.

Phương pháp: hill-climbing obfuscation (chèn comment, đổi case từ khóa, thêm whitespace, URL-encode) để đưa payload CNN đang phân loại đúng và tự tin vào vùng bất định [0,4 – 0,6]. Tập sinh bằng `best.pt` với seed 42; `test.csv` chuẩn không bị đụng.

| Tập | Nguồn | Số mẫu | Benign | SQLi | Success rate benign / SQLi |
|---|---|---:|---:|---:|---|
| Train | `train.csv` | 300 | 150 | 150 | 67,87% / 86,21% |
| Test | `val.csv` | 300 | 150 | 150 | 60,48% / 83,33% |

### 3.2. Cấu hình agent

- Thuật toán: Q-learning dạng bảng, ε-greedy.
- Action: 5 (`url_decode`, `remove_comments`, `normalize_case`, `normalize_whitespace`, `skip`), khớp `NORMALIZATION_ACTIONS` + `skip`.
- State: `(nhãn CNN, 5 bin confidence trong [0,4 – 0,6], số action còn lại, obfuscation class chính)` — obfuscation class gộp 4 kiểu theo ưu tiên `comment > url > whitespace > case > clean` để giữ state space nhỏ.
- Reward: `correct_after − correct_before − 0,01·[action ≠ skip] + 0,5·Δconfidence` khi mẫu còn sai nhưng confidence tiến về phía đúng (dense shaping).
- Siêu tham số: α = 0,3, γ = 0,9, ε từ 0,3 giảm còn 0,05 theo epoch, 60 epoch.
- Train: 18.000 episode (60 × 300 mẫu), 63 state.

### 3.3. Kết quả tổng trên tập test độc lập (N = 300)

| Chỉ số | Trước RL | Sau RL | Δ |
|---|---:|---:|---:|
| Recall SQLi (N=150) | 22,00% | **24,67%** | **+2,67 đ%** |
| False positive benign (N=150) | 32,67% | **22,00%** | **−10,67 đ%** |
| Avg confidence SQLi | 46,31% | **47,82%** | +1,51 đ% |
| Avg confidence benign | 47,85% | **38,22%** | −9,63 đ% |
| Episode có action (không thuần skip) | — | 119/300 | 39,7% |

Cả hai chỉ số đều tốt hơn, nhưng mức tăng Recall nhỏ (4 mẫu).

### 3.4. Ý nghĩa thống kê (McNemar test, paired)

McNemar dùng vì mỗi mẫu test sinh hai quan sát phụ thuộc (trước/sau RL). `b` = số mẫu được sửa đúng, `c` = số mẫu bị làm hỏng. Test có continuity correction, χ² 1 bậc tự do.

| Test | b (sửa đúng) | c (làm hỏng) | χ² | p-value |
|---|---:|---:|---:|---:|
| Recall SQLi | 4 | 0 | 2,250 | 0,134 |
| FPR benign | 17 | 1 | 12,500 | **0,0004** |

- **Mức tăng Recall chưa có ý nghĩa** ở α = 0,05: chỉ 4 mẫu được sửa đúng, không mẫu nào bị làm hỏng.
- **FPR giảm có ý nghĩa** (p = 0,0004): 17 mẫu benign được sửa đúng, 1 mẫu bị làm hỏng.

### 3.5. Phân tích theo kiểu obfuscation

| Technique | N SQLi | Recall trước | Recall sau | Δ Recall | N benign | FPR trước | FPR sau |
|---|---:|---:|---:|---:|---:|---:|---:|
| `insert_comment` | 133 | 20,30% | 20,30% | 0 | 149 | 32,89% | 22,15% |
| `add_whitespace` | 127 | 22,83% | 24,41% | +1,58 đ% | 146 | 32,88% | 21,92% |
| `percent_encode` | 142 | 19,01% | 21,83% | +2,82 đ% | 56 | 23,21% | 23,21% |
| `randomize_case` | 39 | 33,33% | 35,90% | +2,57 đ% | 1 | 0% | 0% |

- Một mẫu thường có nhiều kiểu biến đổi cùng lúc, nên các nhóm chồng lên nhau và không tách được tác dụng riêng của từng kiểu.
- `url_decode` chỉ được chọn 4 lần, đều trên mẫu SQLi, và cả 4 mẫu từ bỏ sót thành phát hiện đúng.
- `percent_encode` không giảm FPR; agent không chọn `url_decode` trên mẫu benign nào.
- `normalize_case` không được chọn lần nào khi đánh giá.

### 3.6. Baseline so sánh (bàn giao T15)

Trên cùng tập adversarial test (N = 300):

| Phương án | Recall SQLi | FPR benign | Avg steps | Action distribution |
|---|---:|---:|---:|---|
| CNN gốc (không chuẩn hóa) | 22,00% | 32,67% | 0 | — |
| CNN + skip (baseline cố định) | 22,00% | 32,67% | 1,000 | skip 100% |
| **CNN + agent RL** | **24,67%** | **22,00%** | 1,397 | remove_comments 98, normalize_whitespace 17, url_decode 4, skip 300 |

Chuỗi chuẩn hóa cố định 4 thao tác đạt Recall 34,00% và FPR 8,67% trên cùng tập, tốt hơn agent hiện tại (xem [DAY5_TV1.md](DAY5_TV1.md)).

Trên **test chuẩn** (`data/processed/test.csv`): cả ba phương án cho kết quả **giống hệt** (accuracy 100%, 0 episode mở) vì điều kiện kích hoạt [0,4 – 0,6] không kích hoạt trên mẫu tự tin. Đây là tính chất mong muốn: pipeline không can thiệp khi CNN đã chắc chắn đúng.

### 3.7. Giới hạn

1. **`stop_reason` 100% `skip`.** Agent chưa học được chuỗi 2+ action; cải thiện recall đến từ đơn action. Cần mở rộng state phân biệt "đã áp action X" để học chain, hoặc dùng DQN.
2. **Tập eval sinh từ `val.csv`.** Độc lập với RL (agent chưa thấy khi train), nhưng **không độc lập với CNN** (val đã dùng chọn checkpoint). Kết quả phản ánh đúng hiệu năng trong nội bộ pipeline, không phải benchmark độc lập với CNN toàn cục.
3. **`randomize_case` chưa đánh giá được.** Chỉ 1 mẫu benign trong tập; cần bổ sung để kết luận riêng technique này.
4. **Band [0,4 – 0,6] hẹp.** Trên test chuẩn 0 episode mở; kết quả T15 trên test chuẩn giống hệt 3 phương án. Khác biệt chỉ xuất hiện trên tập adversarial tổng hợp.

### 3.8. Nghịch lý off-distribution

FPR giảm 10,67 đ% trong khi Recall chỉ tăng 2,67 đ%. Giải thích khả dĩ, chưa kiểm chứng: Benign bị obfuscate chủ yếu bằng **nhiễu bề mặt** (comment, whitespace) — chuẩn hóa xóa nhiễu, CNN tự tin hơn vào benign. SQLi bị obfuscate trên chính **pattern** — CNN đã học "có comment là SQLi", chuẩn hóa xóa comment làm mất một phần tín hiệu (off-distribution shift). Chuỗi cố định vẫn nâng Recall lên 34,00%, nên chuẩn hóa còn dư địa mà agent chưa khai thác; phần còn lại có thể thử **adversarial training** (T17).

## 4. Bàn giao T15 và T16

1. **T15 — phối hợp TV1.** Bảng 3.6 là số liệu so sánh CNN gốc / CNN + skip / CNN + agent trên tập adversarial test. Kèm 3.4 (McNemar) làm kiểm định ý nghĩa. Kết quả trên test chuẩn hiện là mốc CNN với điều kiện kích hoạt hiện tại (0 lượt mở → 3 phương án giống hệt).
2. **T16 — phối hợp TV4.** Dùng ảnh demo mục 2 và bảng 3.3 / 3.6 để tích hợp luồng hiển thị action log RL vào UI. Có thể dùng một episode mẫu từ `results/day5_rl_eval.json` (ví dụ mẫu `1-041`: `url_decode` rồi `skip`, điểm SQLi từ 40,74% lên 99,999%) làm ca demo agent thật.

## 5. Cách chạy lại

Chạy từ thư mục gốc của repo trong CMD sau khi kích hoạt `.venv`.

```cmd
python -m src.evaluation.evaluate_cnn
python -m src.evaluation.evaluate_confidence
python -m src.evaluation.evaluate_confidence --test data/processed/train.csv --output results/day5_train_confidence.json
python -m src.evaluation.evaluate_confidence --test data/processed/val.csv --output results/day5_val_confidence.json
python -m src.evaluation.check_normalization
python -m unittest discover -s tests -v
python -m src.rl.build_adversarial_set
python -m src.rl.train_policy
python -m src.rl.significance_test
python -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## 6. Demo RL trên giao diện

Giao diện Streamlit hiển thị kết quả trước/sau RL, phân bố action và nhật ký thao tác theo từng episode. Dữ liệu được đọc từ `results/day5_rl_eval.json`; checkpoint `best.pt` được dùng để dự đoán payload. Khi demo, nên chọn episode có action chuẩn hóa để thấy sự thay đổi rõ hơn.
