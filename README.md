# Phát hiện SQL Injection bằng CLCNN và Double DQN

**Bản demo hoàn thiện** · Streamlit · Python 3.9 · PyTorch CPU · 7 tab · 68 kiểm thử

[Chạy demo](#chạy-trên-windows) · [Kịch bản 3 phút](TECHNICAL.md) · [Kết quả](#kết-quả-chính) · [Phạm vi đối kháng](#huấn-luyện-và-đánh-giá-đối-kháng) · [Tài liệu thực nghiệm](#bản-đồ-thí-nghiệm)

Khi mô hình phân loại một tham số HTTP còn phân vân, học tăng cường có giúp sửa quyết định sai không? Đồ án kiểm chứng câu hỏi này bằng bộ phân loại ký tự CLCNN và tác tử Double DQN. Ứng dụng chạy ngoại tuyến, trả nhãn **Benign** hoặc **SQLi** và hiển thị từng quyết định. Ứng dụng không thực thi truy vấn.

Nhóm tái hiện các thành phần chính của [Yu và cộng sự, IEEE TDSC 2026](https://doi.org/10.1109/TDSC.2026.3669652) dựa trên [mã nguồn tham chiếu](https://github.com/lkdxqe/Adversarial-SQLi-Detection/tree/9f4a193b2ff3909c15dcdcf0d9603792983da543). Nhóm dùng dữ liệu tái dựng, triển khai phiên bản RL rút gọn và bổ sung thí nghiệm Attention × Confidence Penalty.

![Giao diện Double DQN trên mẫu 1272, seed 42. Điểm SQLi tăng từ 49,89% lên 93,83% và nhãn cuối khớp nhãn thật.](docs/images/demo-double-dqn.png)

*Mẫu 1272 minh họa một lần sửa đúng. Với cùng seed, RL cũng làm sai thêm 8 mẫu. Cần xem kết quả trên toàn tập để đánh giá hiệu quả.*

## Chạy trên Windows

Tải kho mã bằng **Code → Download ZIP** rồi giải nén, hoặc dùng Git. Mở PowerShell ở thư mục chứa `run_demo.cmd`. Cần Python 3.9 64-bit và kết nối mạng khi cài thư viện lần đầu. Các checkpoint và mẫu demo đã có trong kho.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\run_demo.cmd
```

Các lần sau, nhấp đúp `run_demo.cmd`. Trình duyệt mở địa chỉ cục bộ. Nhấn Ctrl+C trong cửa sổ chạy ứng dụng để dừng.

### Thử ba tình huống trong một phút

1. Giữ **Seed 42** trong **Double DQN**. Chọn **Trực tiếp · Benign** rồi bấm **Chạy mẫu có nhãn** để xem trường hợp CLCNN tự quyết định.
2. Chọn **RL sửa đúng**, bấm chạy lại rồi so sánh điểm ban đầu, thao tác, nhãn cuối và nhãn thật. Thử **RL làm sai thêm** để thấy trường hợp báo nhầm.
3. Mở **Phân nhánh và độ trễ** để đối chiếu với 40.000 mẫu test. Bấm **Xóa dữ liệu phiên** ở tab đầu khi kết thúc.

Các mẫu có nhãn chạy trực tiếp trên mã ký tự đã lưu. Nhãn thật chỉ dùng để đánh giá sau dự đoán. Có thể nhập văn bản riêng, chẳng hạn `laptop`, ở biểu mẫu bên dưới.

## Cách hệ thống ra quyết định

CLCNN mã hóa tối đa 200 ký tự đầu. Khi điểm SQLi nằm trong khoảng **40–60%**, kể cả hai biên, Double DQN có tối đa hai quyết định. Tác tử có thể giữ nguyên, chuẩn hóa hoa/thường hoặc gộp khoảng trắng. Ngoài khoảng này, CLCNN quyết định trực tiếp. Điểm cuối trên **50%** cho nhãn SQLi. Điểm softmax chưa được hiệu chỉnh thành xác suất rủi ro.

| Tab | Nội dung có thể kiểm chứng |
|---|---|
| Double DQN | Chạy trực tiếp, đổi checkpoint, xem điểm từng bước và đối chiếu nhật ký |
| Phân nhánh và độ trễ | Số mẫu vào RL, ca sửa đúng và sai thêm, độ trễ P50 và P95 |
| Attention × λ | Chạy bốn cấu hình trên cùng đầu vào và so sánh ba seed |
| Table II | Accuracy, Precision, Recall và F1 của năm mô hình |
| CNN gốc | CNN, Q-learning, đối chứng Ngày 5 và lịch sử phiên |
| Đối chiếu bài báo | Phương pháp, câu hỏi RQ1–RQ5 và giới hạn tái hiện |
| Tài nguyên | Độ trễ, CPU và bộ nhớ của năm mô hình trong năm tiến trình riêng |

## Kết quả chính

**Phần lớn mức tăng F1 đến từ hiệu chỉnh BatchNorm.** Trên [tập tái dựng 200.000 mẫu](docs/CLCNN_PHASE12.md), nhóm dùng 120.000 mẫu huấn luyện, 40.000 mẫu validation và 40.000 mẫu test. Bảng dưới so sánh trên cùng tập test.

| Seed | F1 ban đầu | F1 sau hiệu chỉnh | F1 thêm Double DQN | Mẫu vào RL | Sửa đúng | Sai thêm |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 80,870% | 99,179% | 99,177% | 41 | 7 | 8 |
| 43 | 80,976% | 99,183% | 99,205% | 31 | 8 | 1 |
| 44 | 99,104% | 99,110% | 99,088% | 49 | 5 | 12 |

Double DQN cải thiện F1 ở seed 43 và làm giảm nhẹ ở hai seed còn lại. [Kết quả ba seed](docs/PHASE5.md) chưa cho thấy lợi ích ổn định của RL. [Table II](outputs/phase4/TABLE_II.md) dùng CLCNN trước hiệu chỉnh, nên F1 khác với checkpoint mặc định trong demo.

**Thí nghiệm mở rộng.** Nhóm kiểm tra liệu Attention có thay đổi tác động của Confidence Penalty lên tỷ lệ mẫu vào vùng RL. Trên 6.032 mẫu test của HttpParamsDataset, [12 lần chạy](docs/PHASE7.md) chỉ ghi nhận chênh lệch tương tác ở seed 43, tương ứng một mẫu. Chưa đủ bằng chứng kết luận có tương tác ổn định.

<details>
<summary>Hiệu năng của năm mô hình trên cùng 512 mẫu</summary>

![Bảng đo thời gian, CPU và bộ nhớ từng tiến trình trên Windows](docs/images/demo-resources.png)

Mỗi mô hình dùng checkpoint Table II với seed 42, bốn luồng CPU và 20 lượt làm nóng. [Số đo gốc](outputs/phase8/resources.json) bao gồm chi phí tiền xử lý và suy luận. RAM tính cả Python và PyTorch. [Độ trễ theo nhánh](docs/PHASE8.md) dùng checkpoint sau hiệu chỉnh và quy trình đo riêng.

</details>

## Huấn luyện và đánh giá đối kháng

Nhóm đã thực hiện hai thí nghiệm riêng trên **CNN gốc**.

- **Huấn luyện FGM.** Nhóm [tinh chỉnh trọng số embedding](src/models/robust_finetune.py) trong một epoch trên 18.093 mẫu. [Kết quả trước và sau](docs/finetune_metrics.json) đều đạt F1 validation 99,954% và F1 test chuẩn 100%. Các kết quả này chưa chứng minh mô hình bền hơn trên dữ liệu đối kháng.
- **Đánh giá Q-learning.** Trên [300 mẫu khó Ngày 5](docs/history/DAY5_TV1.md) gồm 150 mẫu mỗi lớp, số mẫu SQLi được phát hiện tăng từ 33 lên 37 và số báo nhầm giảm từ 49 xuống 33. Đây là phép so sánh CNN với Q-learning trên dữ liệu lấy từ validation, không đo tác động của FGM.

**Huấn luyện đối kháng nhiều vòng.** Nhóm đã chạy ba vòng `AdvSQLi(R)`-style trên CLCNN, với 10 attempts × 10 mutations, 10.000 adversarial oversample mỗi vòng và lưu checkpoint từng vòng. [Cấu hình, kết quả và lệnh tái chạy](docs/ADVERSARIAL_TRAINING.md) ghi rõ đây là backend biến đổi offline của nhóm. Kết quả cải thiện Recall trên attack đã tìm thấy nhưng làm F1 clean dao động, nên chưa được gọi là tái hiện chính xác Table IV hoặc Hình 7–8 của tác giả. Các phân tích phân nhánh, hành động RL và hiệu năng là [đối chiếu nội bộ](docs/PHASE6.md). Chưa đánh giá ứng dụng như một WAF trong môi trường sản xuất.

**Kiểm tra parity và benchmark mutation.** `src/evaluation/paper_parity.py` xác nhận manifest, SHA-256 của ba split và kích thước kiến trúc CLCNN; `src/evaluation/adversarial_benchmark.py` chạy bốn nhóm mutation (author-reference, surface, semantic, all-local) trước/sau checkpoint `round_02.pt`. Kết quả nằm trong `outputs/paper_parity.json` và `outputs/adversarial_benchmark/`. Đây là bằng chứng tái hiện nội bộ, không thay thế các log AdvSQLi/WAF bên ngoài chưa được công bố kèm mã tác giả.

## Kiểm thử và đóng gói

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python scripts/package_demo.py
.\.venv\Scripts\python -m src.evaluation.paper_parity
.\.venv\Scripts\python -m src.evaluation.adversarial_benchmark
```

Lệnh thứ hai tạo `outputs/SQLi-Phase8-Demo.zip` và kiểm thử bản giải nén trước khi lưu. Để huấn luyện lại, chuẩn bị dữ liệu theo từng giai đoạn bên dưới.

## Bản đồ thí nghiệm

| Phạm vi | Phương pháp | Kết quả |
|---|---|---|
| Giai đoạn 1–2 | [Dữ liệu, CLCNN và Confidence Penalty](docs/CLCNN_PHASE12.md) | [Hình 6 và ma trận nhầm lẫn](outputs/phase12/RESULTS.md) |
| Giai đoạn 3 | [Double DQN](docs/PHASE3.md) | [Chỉ số](outputs/phase3/metrics.json) |
| Giai đoạn 4 | [ANN, LSTM và TextCNN](docs/PHASE4.md) | [Từng lần chạy](outputs/phase4/runs.csv) |
| Giai đoạn 5 | [Hiệu chỉnh BatchNorm và đánh giá Double DQN](docs/PHASE5.md) | [So sánh ba seed](outputs/phase5/comparison.png) |
| Giai đoạn 6 | [Đối chiếu Table III–VI và Figure 7–9](docs/PHASE6.md) | [Phân bố quyết định RL](outputs/phase6/actions.png) |
| Giai đoạn 7 | [Attention × Confidence Penalty](docs/PHASE7.md) | [So sánh bốn cấu hình trên ba seed](outputs/phase7/interaction.png) |
| Giai đoạn 8 | [Demo và độ trễ theo nhánh](docs/PHASE8.md) | [Số đo CPU](outputs/phase8/latency.json) |
| CNN gốc | [Q-learning Ngày 5](docs/history/DAY5_RESULTS.md) | [Nhật ký đánh giá](results/day5_rl_eval.json) |

Tab **Double DQN** mở đầu với cặp mô hình đã hiệu chỉnh seed 42. Xem quyết định trên mẫu có nhãn tại **Phân nhánh và độ trễ**. Tab **Attention × λ** chạy bốn cấu hình trên cùng đầu vào. Để dùng lại mẫu 0-008, vào **CNN gốc → Phân loại** và chọn **Điền mẫu benign Ngày 5**.

## Cấu trúc dự án

- `src/data/`, `src/models/`, `src/rl/` và `src/evaluation/` chứa mã xử lý dữ liệu, mô hình, học tăng cường và đánh giá.
- `app/` chứa giao diện Streamlit và các tài nguyên đối chứng. `tests/` kiểm tra mô hình, số liệu và giao diện.
- [Dữ liệu](data/DATASET.md) và `results/` phục vụ CNN gốc. `outputs/phase*/` lưu kết quả của các giai đoạn tái hiện.
- `scripts/` chứa công cụ đóng gói tùy chọn.
- [Kế hoạch và giới hạn](docs/KE_HOACH_HOAN_THIEN.md) theo dõi các mục còn thiếu. [Nhật ký nhóm](docs/history/) ghi lại các phiên bản trước.
