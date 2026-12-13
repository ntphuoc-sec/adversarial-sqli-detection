# Giai đoạn 3 · CLCNN và Double DQN

Mở `run_demo.cmd`, chọn tab **Double DQN**, nhập một giá trị và nhấn **Chạy CLCNN + Double DQN**. Tab đầu giữ mô hình Q-learning cũ. Hai checkpoint không dùng chung policy.

## Thiết kế

- Dùng checkpoint [CLCNN λ = 0,3](../outputs/phase12/aggregate/lambda_0.3.pt) trên tập tái dựng 200.000 dòng. Chọn bản trước hiệu chỉnh BatchNorm để đối chiếu thí nghiệm chính giai đoạn 2. Không dùng số F1 của bản hiệu chỉnh làm mốc cho agent này.
- Đóng băng CLCNN. Lấy trung bình theo kênh từng nhánh thành chuỗi 200 × 5 trước spatial attention. Q-network có spatial attention được học riêng, RNN hai tầng với 16 đơn vị ẩn, lấy trung bình theo thời gian và ánh xạ tuyến tính thành ba giá trị Q.
- Khi điểm thuộc [0,4; 0,6], agent chọn giữ nguyên, chuẩn hóa hoa/thường ASCII hoặc gộp khoảng trắng ASCII lặp. Chỉ thay đổi biểu diễn nội bộ của 200 ký tự, không ghi đè văn bản. Không suy đoán ngữ cảnh URL hoặc SQLite khi dữ liệu thiếu metadata. Hai phép chuẩn hóa không lặp lại, loại lựa chọn không làm thay đổi đầu vào. Dừng nếu chọn skip, hết thao tác hợp lệ hoặc ra khỏi vùng bất định.
- Trong huấn luyện, reward bằng exp(Δ) − 1, với Δ là chênh lệch điểm của **nhãn đúng** sau và trước bước xử lý. Hệ số tỷ lệ chọn bằng 1. Nhãn thật không tham gia chọn hành động hoặc dừng khi suy luận.
- Mạng online chọn hành động kế tiếp, mạng target đánh giá nó. Đồng bộ mỗi 50 cập nhật. Bộ nhớ ưu tiên 8.192 chuyển tiếp, α = 0,6, β tăng từ 0,4 lên 1, ε giảm từ 0,6 xuống 0,05, γ = 0,9. Adam 0,001, batch 64, seed 42. Mỗi bước tối ưu dùng một batch ưu tiên có trọng số hiệu chỉnh. Xem [cấu hình](../outputs/phase3/config.json).

Đây là bản tái hiện rút gọn kiến trúc phòng thủ trên dữ liệu chuẩn. Tập hành động, cách gộp đầu ra RNN, điều kiện dừng và lịch học là lựa chọn của nhóm. Không tái tạo các vòng adversarial training của bài báo.

## Kết quả thực đo

Trong 120.000 mẫu train, 18.801 mẫu mở cổng RL, 14.522 mẫu có ít nhất một lựa chọn thay đổi đầu vào và 119 trong số này là SQLi. Huấn luyện 6 epoch, 87.132 lượt và 1.362 lần cập nhật. F1 validation của agent giữ nguyên 80,939% qua 6 epoch. Chọn epoch 1 theo quy tắc lấy epoch sớm nhất khi bằng điểm. Loss giảm và reward tăng trong quá trình giảm khám phá chưa chứng minh agent cải thiện sau epoch đầu.

| Trên 40.000 mẫu test | Accuracy | Precision | Recall | F1 | Báo nhầm | Bỏ sót |
|---|---:|---:|---:|---:|---:|---:|
| CLCNN | 81,158% | 68,084% | 99,569% | 80,870% | 7.468 | 69 |
| CLCNN + cả hai phép cố định | 75,325% | 61,890% | 99,713% | 76,375% | 9.824 | 46 |
| CLCNN + chỉ gộp khoảng trắng | 81,275% | 68,221% | 99,569% | 80,967% | 7.421 | 69 |
| CLCNN + Double DQN | 81,275% | 68,221% | 99,569% | 80,967% | 7.421 | 69 |

Trong 6.234 lượt mở cổng chỉ có 53 SQLi. Agent gộp khoảng trắng ở 145 lượt, giữ nguyên ngay ở 6.089 lượt. Tổng 6.316 bước, gồm 6.171 bước skip do có lượt gồm hai bước. Agent sửa đúng 51 mẫu và làm sai thêm 4 mẫu. Độ chính xác trong vùng tăng từ 55,81% lên 56,56%. Luật gộp khoảng trắng bổ sung sau khi quan sát nhật ký cho cùng quyết định trên toàn bộ tập test. Chưa thấy lợi ích riêng của Double DQN so với luật này hoặc cải thiện Recall. Mô hình còn nhiều báo nhầm và chưa thích hợp để dùng chặn yêu cầu thực tế.

Đã kiểm tra 401 lượt suy luận trực tiếp, gồm toàn bộ 145 lượt thay đổi, 128 lượt skip và 128 lượt ngoài vùng. Nhãn, chuỗi hành động và điểm số khớp đánh giá theo batch với dung sai điểm 0,0001.

[Biểu đồ](../outputs/phase3/training.png) · [Lịch sử học](../outputs/phase3/history.json) · [Chỉ số](../outputs/phase3/metrics.json) · [Đối chứng](../outputs/phase3/checks.json) · [Nhật ký theo số dòng, không chứa văn bản](../outputs/phase3/test_episodes.jsonl)

## Tái lập từ thư mục dự án

Để chạy demo chỉ cần cài môi trường và các checkpoint đi kèm. Để huấn luyện lại cần thêm ba CSV vào `outputs/phase12/corpus` có mã SHA-256 khớp checkpoint. Bản ZIP demo không kèm ba CSV này. Lệnh sau dùng thư mục mới, giữ nguyên lần chạy chính.

```powershell
.\.venv\Scripts\python -m src.rl.phase3_data --cache tmp/phase3/replay2
.\.venv\Scripts\python -m src.rl.train_phase3 --cache tmp/phase3/replay2 --out outputs/phase3-rerun
.\.venv\Scripts\python -m src.evaluation.check_phase3 --cache tmp/phase3/replay2 --out outputs/phase3-rerun
.\.venv\Scripts\python -m src.evaluation.plot_phase3 outputs/phase3-rerun
.\.venv\Scripts\python -m unittest discover -s tests -v
```
