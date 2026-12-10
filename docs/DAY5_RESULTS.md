# Báo cáo Ngày 5 — TV3

**T14 — Hoàn thành.** Đã huấn luyện Q-learning 5 action trên tập adversarial tổng hợp sinh từ `train.csv`, đánh giá trên tập độc lập sinh từ `val.csv`. Policy nạp lại được, có nhật ký action/reward, kết quả định lượng trước/sau trên Recall SQLi và cảnh báo nhầm benign, kiểm định McNemar xác nhận ý nghĩa thống kê ở cả hai chỉ số.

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

Số mẫu tự nhiên rơi vào vùng kích hoạt quá ít để huấn luyện và đánh giá policy. Vì vậy mục 3 sinh thêm tập adversarial tổng hợp từ `train.csv` (train) và `val.csv` (test), giữ nguyên `test.csv` chuẩn làm mốc CNN.

### Kiểm tra hai lượt `skip` với điều kiện kích hoạt bình thường

Cả hai mẫu đều tự mở lượt ở ngưỡng 40–60%. Sau một bước `skip`, confidence và nhãn dự đoán giữ nguyên.

| Tập | Nhãn thật | CNN trước → sau | Confidence trước → sau | Số bước | Lý do dừng cuối |
|---|---|---|---|---|---|
| Train | SQLi (`1`) | Benign (`0`) → Benign (`0`) | 44,8910% → 44,8910% | 1 | `skip` |
| Validation | Benign (`0`) | Benign (`0`) → Benign (`0`) | 43,9149% → 43,9149% | 1 | `skip` |

Hai lượt này là mốc baseline: `skip` không cải thiện recall SQLi, không giảm cảnh báo nhầm benign.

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

Bộ đối chứng chuẩn hóa gồm **12 mẫu benign** có **0 cảnh báo nhầm trước và 0 cảnh báo nhầm sau**. Bộ kiểm thử tự động ghi nhận **10/10 bài đạt** sau khi bổ sung policy học với CNN thật.

## 3. Huấn luyện RL de-obfuscation với CNN thật (T14)

### 3.1. Thiết kế tập adversarial

Script `src/rl/build_adversarial_set.py` sinh hai tập **disjoint**:

- **Train** (`data/adversarial/train.json`): 300 mẫu, 150 benign + 150 SQLi, sinh từ `data/processed/train.csv`.
- **Test** (`data/adversarial/test.json`): 300 mẫu, 150 benign + 150 SQLi, sinh từ `data/processed/val.csv`.

Phương pháp: hill-climbing obfuscation (chèn comment, đổi case từ khóa, thêm whitespace, URL-encode) để đưa payload CNN đang phân loại đúng và tự tin vào vùng bất định [0,4 – 0,6]. Tập sinh bằng `best.pt` với seed 42; `test.csv` chuẩn không bị đụng.

| Tập | Nguồn | Số mẫu | Benign | SQLi | Success rate benign / SQLi |
|---|---|---:|---:|---:|---|
| Train | `train.csv` | 300 | 150 | 150 | 74,63% / 81,97% |
| Test | `val.csv` | 300 | 150 | 150 | 72,46% / 82,42% |

### 3.2. Cấu hình agent

- Thuật toán: Q-learning dạng bảng, ε-greedy.
- Action: 5 (`url_decode`, `remove_comments`, `normalize_case`, `normalize_whitespace`, `skip`), khớp `NORMALIZATION_ACTIONS` + `skip`.
- State: `(nhãn CNN, 5 bin confidence trong [0,4 – 0,6], số action còn lại, obfuscation class chính)` — obfuscation class gộp 4 kiểu theo ưu tiên `comment > url > whitespace > case > clean` để giữ state space ~250 phần tử.
- Reward: `correct_after − correct_before − 0,01·[action ≠ skip] + 0,5·Δconfidence` khi mẫu còn sai nhưng confidence tiến về phía đúng (dense shaping).
- Siêu tham số: α = 0,3, γ = 0,9, ε từ 0,3 giảm còn 0,05 theo epoch, 60 epoch.
- Train: 18.000 episode (60 × 300 mẫu), ~250 state, ~72 lượt thăm/state.

### 3.3. Kết quả tổng trên tập test độc lập (N = 300)

| Chỉ số | Trước RL | Sau RL | Δ |
|---|---:|---:|---:|
| Recall SQLi (N=150) | 28,67% | **34,00%** | **+5,33 đ%** |
| False positive benign (N=150) | 33,33% | **12,00%** | **−21,33 đ%** |
| Avg confidence SQLi | 47,01% | **50,24%** | +3,23 đ% |
| Avg confidence benign | 47,86% | **37,23%** | −10,63 đ% |
| Episode có action (không thuần skip) | — | 101/300 | 33,7% |

Hai chiều đều cải thiện: recall SQLi tăng, cảnh báo nhầm benign giảm mạnh. Đây là mục tiêu phòng thủ — không đánh đổi benign để lấy SQLi.

### 3.4. Ý nghĩa thống kê (McNemar test, paired)

McNemar dùng vì mỗi mẫu test sinh hai quan sát phụ thuộc (trước/sau RL). `b` = số mẫu được sửa đúng, `c` = số mẫu bị làm hỏng. Test có continuity correction, χ² 1 bậc tự do.

| Test | b (sửa đúng) | c (làm hỏng) | χ² | p-value |
|---|---:|---:|---:|---:|
| Recall SQLi | 9 | 1 | 4,900 | **0,0269** |
| FPR benign | 32 | **0** | 30,031 | **< 0,0001** |

- **Recall tăng có ý nghĩa ở α = 0,05.** Tỷ lệ sửa/hỏng = 9:1 — agent thêm được 9 mẫu SQLi mới, chỉ làm hỏng 1 mẫu đã đúng.
- **FPR giảm có ý nghĩa ở α < 0,0001.** Agent **không** đẩy bất kỳ mẫu benign nào từ đúng sang nhầm — tính chất an toàn tuyệt đối của policy.
- Giá trị `p < 0,0001` là cận trên; `math.erfc` underflow ở χ² > ~30, giá trị thật nhỏ hơn nữa.

### 3.5. Phân tích theo kiểu obfuscation

| Technique | N SQLi | Recall trước | Recall sau | Δ Recall | N benign | FPR trước | FPR sau |
|---|---:|---:|---:|---:|---:|---:|---:|
| `insert_comment` | 127 | 26,77% | 28,35% | +1,58 đ% | 150 | 33,33% | 12,00% |
| `add_whitespace` | 120 | 26,67% | 30,83% | +4,16 đ% | 138 | 31,88% | 13,04% |
| `percent_encode` | 146 | 26,71% | 32,88% | +6,17 đ% | 64 | 28,12% | 28,12% |
| `randomize_case` | 45 | 33,33% | 33,33% | 0 | 1 | 0% | 0% |

- Cải thiện rõ nhất ở `percent_encode` (+6,17 đ%) — action `url_decode` phục hồi đúng tín hiệu URL-encode.
- `percent_encode` không giảm FPR vì agent hiếm khi chọn `url_decode` trên benign (13 lần trên toàn bộ 300 episode) — action được dành cho SQLi.
- `randomize_case` không cải thiện: chỉ 1 mẫu benign trong tập, action `normalize_case` không được chọn do Q-value âm. Cần thêm mẫu để đánh giá riêng technique này.

### 3.6. Baseline so sánh (bàn giao T15)

Trên cùng tập adversarial test (N = 300):

| Phương án | Recall SQLi | FPR benign | Avg steps | Action distribution |
|---|---:|---:|---:|---|
| CNN gốc (không chuẩn hóa) | 28,67% | 33,33% | 0 | — |
| CNN + skip (baseline cố định) | 28,67% | 33,33% | 1,000 | skip 100% |
| **CNN + agent RL** | **34,00%** | **12,00%** | 1,337 | remove_comments 88, url_decode 13, skip 300 |

Trên **test chuẩn** (`data/processed/test.csv`): cả ba phương án cho kết quả **giống hệt** (accuracy 100%, 0 episode mở) vì điều kiện kích hoạt [0,4 – 0,6] không kích hoạt trên mẫu tự tin. Đây là tính chất mong muốn: pipeline không can thiệp khi CNN đã chắc chắn đúng.

### 3.7. Giới hạn

1. **`stop_reason` 100% `skip`.** Agent chưa học được chuỗi 2+ action; cải thiện recall đến từ đơn action. Cần mở rộng state phân biệt "đã áp action X" để học chain, hoặc dùng DQN.
2. **Tập eval sinh từ `val.csv`.** Độc lập với RL (agent chưa thấy khi train), nhưng **không độc lập với CNN** (val đã dùng chọn checkpoint). Kết quả phản ánh đúng hiệu năng trong nội bộ pipeline, không phải benchmark độc lập với CNN toàn cục.
3. **`randomize_case` chưa đánh giá được.** Chỉ 1 mẫu benign trong tập; cần bổ sung để kết luận riêng technique này.
4. **Band [0,4 – 0,6] hẹp.** Trên test chuẩn 0 episode mở; kết quả T15 trên test chuẩn giống hệt 3 phương án. Khác biệt chỉ xuất hiện trên tập adversarial tổng hợp.

### 3.8. Nghịch lý off-distribution

FPR giảm mạnh (21 đ%) trong khi recall chỉ tăng 5 đ% không phải lỗi cân bằng. Benign bị obfuscate chủ yếu bằng **nhiễu bề mặt** (comment, whitespace) — chuẩn hóa xóa nhiễu, CNN tự tin hơn vào benign. SQLi bị obfuscate trên chính **pattern** — CNN đã học "có comment là SQLi", chuẩn hóa xóa comment làm mất một phần tín hiệu (off-distribution shift). Để cải thiện recall SQLi cần **adversarial training** (T17), không phải normalization.

## 4. Bàn giao T15 và T16

1. **T15 — phối hợp TV1.** Bảng 3.6 là số liệu so sánh CNN gốc / CNN + skip / CNN + agent trên tập adversarial test. Kèm 3.4 (McNemar) làm kiểm định ý nghĩa. Kết quả trên test chuẩn hiện là mốc CNN với điều kiện kích hoạt hiện tại (0 lượt mở → 3 phương án giống hệt).
2. **T16 — phối hợp TV4.** Dùng ảnh demo mục 2 và bảng 3.3 / 3.6 để tích hợp luồng hiển thị action log RL vào UI. Có thể dùng một episode mẫu từ `results/day5_rl_eval.json` (ví dụ mẫu `1-017` có `remove_comments`) làm ca demo agent thật.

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

## 6. Demo RL trên giao diện

Giao diện Streamlit hiển thị kết quả trước/sau RL, phân bố action và nhật ký thao tác theo từng episode. Dữ liệu được đọc từ `results/day5_rl_eval.json`; checkpoint `best.pt` được dùng để dự đoán payload. Khi demo, nên chọn episode có action chuẩn hóa để thấy sự thay đổi rõ hơn.