# Giai đoạn 4 · Đối chiếu các mô hình học máy trong Table II

Mở `run_demo.cmd`, vào tab **Table II**. Chọn tên mô hình để xem kết quả từng seed hoặc tải CSV. Tab **So sánh mô hình** của bản demo cũ sử dụng bộ dữ liệu nhỏ và có mục tiêu khác.

[Bảng tổng hợp](../outputs/phase4/TABLE_II.md) · [Từng lần chạy](../outputs/phase4/runs.csv) · [Đường học](../outputs/phase4/validation.png) · [Ma trận nhầm lẫn](../outputs/phase4/confusion.png)

## Phương pháp

Mục IV.B, trang 6916 của [Yu và cộng sự, 2026](https://doi.org/10.1109/TDSC.2026.3669652) mô tả ANN dùng thống kê và hai mô hình còn lại xử lý nội dung. Kiến trúc chi tiết, cách tách token và siêu tham số dưới đây là lựa chọn tái dựng của nhóm. Không có cơ sở khẳng định chúng giống hệt cấu hình của tác giả.

| Baseline | Đầu vào và mô hình |
|---|---|
| ANN | 95 tần suất ký tự ASCII in được, một tần suất ký tự khác và độ dài tương đối. Hai lớp ẩn 128 và 64, ReLU, dropout 0,2. |
| LSTM | Embedding 32, một lớp LSTM có 32 đơn vị ẩn, lấy đầu ra tại token thật cuối cùng, dropout 0,3. |
| TextCNN | Embedding 32, ba nhánh Conv1d độ rộng 3, 4, 5 với 32 kênh mỗi nhánh, ReLU, max pooling, dropout 0,3. |

Cả ba đọc tối đa 200 ký tự. Hai mô hình chuỗi nhóm chữ cái ASCII, chữ số, dấu cách và các ký tự còn lại, giữ tối đa 64 token. Từ vựng lấy 4.094 token phổ biến nhất ở train. Chỉ số 0 dùng làm đệm và 1 cho token chưa thấy. Giới hạn token có thể làm mô hình bỏ qua một phần chuỗi dù chưa đủ 200 ký tự.

Các baseline dùng 120.000 dòng train, 40.000 validation và 40.000 test của giai đoạn 2. Huấn luyện trên CPU với Adam, learning rate 0,001, batch 256, cross-entropy, 3 epoch và các seed 42, 43, 44. Dùng cùng thứ tự xáo trộn theo seed giữa các kiến trúc. Chọn F1 validation cao nhất, nếu bằng nhau ưu tiên epoch sớm. Chỉ tính điểm test của ba baseline sau khi đã chọn đủ chín checkpoint.

## Cách đọc kết quả

Trên 40.000 mẫu test, ANN có F1 trung bình cao nhất trong ba baseline mới (98,111%). Trung bình mỗi lần chạy, ANN báo nhầm 138 mẫu và bỏ sót khoảng 460 mẫu. TextCNN giảm báo nhầm xuống khoảng 55 nhưng bỏ sót khoảng 627 mẫu. LSTM có F1 dao động lớn nhất trong ba mô hình (độ lệch chuẩn 0,349 điểm phần trăm).

CLCNN + RL có Recall cao nhất trong bảng cùng với CLCNN (99,569%), song báo nhầm 7.421/24.000 mẫu benign. Đây là nguyên nhân trực tiếp làm Precision và F1 thấp. Cả chín checkpoint baseline đều được chọn ở epoch 3, cũng là epoch cuối. Chưa thể kết luận các mô hình đã hội tụ. Để kiểm tra độ ổn định của thứ hạng cần thêm dữ liệu độc lập và các lần chạy CLCNN với seed khác.

- Lớp dương là SQLi. Mỗi ma trận có hàng là nhãn thật, cột là nhãn dự đoán, theo thứ tự benign và SQLi.
- Bảng ghi trung bình và độ lệch chuẩn mẫu của từng chỉ số qua ba lần chạy. Các seed dùng chung tập test, độ lệch này đo biến thiên do huấn luyện, không phải khoảng tin cậy trên dữ liệu mới.
- Để đối chiếu, hai dòng của giai đoạn trước sử dụng cùng dữ liệu, CLCNN λ = 0,3 và Double DQN trước hiệu chỉnh BatchNorm. Chỉ có seed 42. Không trộn kết quả hậu kiểm BatchNorm hoặc Logistic Regression trên HttpParamsDataset vào bảng này.
- Khác biệt với bài báo có thể đến từ tập dữ liệu tái dựng, cách cắt chuỗi, đặc trưng, ngân sách huấn luyện và cấu hình. Không dùng chênh lệch để tuyên bố vượt tác giả. Ba WAF trong Table II nằm ngoài ba baseline học máy của giai đoạn này.

## Chạy lại

Gói demo chứa checkpoint, dự đoán theo thứ tự dòng, biểu đồ và chỉ số. Tái huấn luyện cần thư mục dự án đầy đủ, gồm CSV ở `outputs/phase12/corpus` và kết quả giai đoạn 2–3 để đối chiếu. Lệnh sau giữ nguyên thư mục lần chạy chính.

```powershell
.\.venv\Scripts\python -m src.models.train_phase4 --out outputs/phase4-rerun
.\.venv\Scripts\python -m src.evaluation.table_ii --out outputs/phase4-rerun
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Script đối chiếu kiểm tra SHA-256 của từng tập và checkpoint, tính lại chỉ số từ dự đoán đã lưu, ghép các lượt Double DQN với đầu ra CLCNN theo số dòng. Mỗi checkpoint được nạp lại và đối chiếu điểm trên cùng 128 dòng test chọn ngẫu nhiên với seed 42. Tệp `predictions.npz` lưu nhãn và điểm từng dòng của chín mô hình, không kèm văn bản đầu vào.
