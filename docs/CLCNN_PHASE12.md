# CLCNN · Dữ liệu và huấn luyện giai đoạn 1–2

[Kết quả hai lần chạy](../outputs/phase12/RESULTS.md) · [Nguồn và SHA-256](../outputs/phase12/corpus/manifest.json) · [Kiểm tra tập tổng hợp](../outputs/phase12/aggregate/data_check.json)

## Phạm vi

Thực nghiệm ngoại tuyến đối chiếu thay đổi hàm mất mát theo phương trình (13) và phân bố điểm theo Hình 6. Mục tiêu là kiểm tra tác động trên hai tập dữ liệu với cùng điểm khởi tạo cho hai nhánh trong mỗi lần chạy. Không thay checkpoint đang phục vụ Streamlit. Chưa dùng nhánh RL để ra quyết định.

- Bài báo [Yu và cộng sự, IEEE TDSC 2026](https://doi.org/10.1109/TDSC.2026.3669652), trang 6912–6913 và 6916–6918.
- Phiên bản tham chiếu [9f4a193](https://github.com/lkdxqe/Adversarial-SQLi-Detection/tree/9f4a193b2ff3909c15dcdcf0d9603792983da543). Đã đối chiếu model_cnn.py, data_utils.py, config.py, 0CLCNN_train.py và quy trình gộp, chia dữ liệu. Không chạy mã tải từ kho tác giả.
- Máy thử dùng i7-13620H, RAM khoảng 16 GB, RTX 3050 Laptop 4 GB. Python 3.9.13, PyTorch 2.2.2+cpu. Các phép huấn luyện chạy CPU.

## Chuẩn bị dữ liệu

1. Mốc HttpParamsDataset sử dụng 30.156 dòng. Đã tái tạo cả ba tệp từ bản thô 31.067 dòng và so khớp SHA-256. Có 32 đầu vào mã hóa chung giữa train và test. Giữ nguyên để đối chiếu với lịch sử.
2. Tập tổng hợp được tái dựng ở quy mô 200.000 dòng. Kho tác giả công bố mã xử lý và nguồn tải nhưng không có ba CSV cuối tại các đường dẫn đầu ra. Không có mã băm của tập gốc để chứng minh tương đương từng dòng.
3. Dữ liệu đầu vào ở `data/raw/phase12/`. Xem trường inputs trong manifest để biết tên, URL và mã băm. Bốn ZIP từ Kaggle được giữ nguyên. Sáu tệp văn bản từ CNN-SQL dùng commit 450b3f9. Hai CSV từ SQL-data trùng byte với tệp đã có trong ZIP nên không tính hai lần. Nguồn kholoodsalah từ chối tải (HTTP 403). Không dùng bộ dữ liệu mà tác giả đánh dấu đã bỏ trong script gộp.
4. Đối với tập hỗn hợp chỉ nhận nhãn rõ ràng benign hoặc SQLi. CSIC chỉ góp các trường nội dung và truy vấn của yêu cầu bình thường vì lớp bất thường chứa nhiều loại khác nhau. Các tệp chia sẵn của CNN-SQL được gộp lại trước khi chia mới. Do đó không coi kết quả là đánh giá độc lập theo nguồn.
5. Từ 365.623 dòng ứng viên, loại 57.011 dòng không hợp lệ hoặc rỗng sau mã hóa, 8.648 dòng thuộc nhóm nhãn mâu thuẫn và 91.305 bản lặp. Sau khi so theo đúng 200 mã ký tự, còn 122.158 benign và 86.501 SQLi. Lấy không hoàn lại 120.000 benign và 80.000 SQLi với seed 1, chia phân tầng seed 42. Tác giả lấy mẫu theo tệp và chia không phân tầng. Kiểm tra độc lập không phát hiện giao nhau giữa ba tập theo chuỗi mã hóa. Điều này không loại trừ các mẫu gần giống về ngữ nghĩa.

| Tập | Benign | SQLi | Tổng | Dài hơn 200 ký tự |
|---|---:|---:|---:|---:|
| Train | 72.000 | 48.000 | 120.000 | 50.994 |
| Validation | 24.000 | 16.000 | 40.000 | 16.986 |
| Test | 24.000 | 16.000 | 40.000 | 17.196 |

## Đối chiếu kiến trúc và cấu hình

| Thành phần | Lựa chọn ở lần chạy này |
|---|---|
| Mã ký tự | Theo mô tả bài báo, 95 ký tự ASCII in được dùng chỉ số 1–95. Dùng 0 cho ký tự khác và padding. Mã công khai trừ 32 nên dấu cách nhận 0. |
| Bộ lọc | Embedding 32, chiều dài 200, 5 nhánh 1/3/5/7/9, 64 kênh mỗi nhánh. Conv1d có padding đối xứng tương đương Conv2d phủ hết chiều embedding. |
| Phân loại | BatchNorm, ReLU, dropout 0,5, attention từng kênh, max pooling, 320 → 64 → 2. |
| Đặc trưng chuỗi | Average pooling và spatial attention theo Hình 4, đầu ra B × 200 × 5. Kernel 7 là lựa chọn triển khai. Nhánh spatial nằm ngoài loss phân loại, trọng số spatial chưa được huấn luyện. Chỉ sử dụng cho thí nghiệm chuỗi sau khi huấn luyện. |
| Loss | Bám theo mã công khai, áp dụng CrossEntropyLoss lên xác suất softmax và cộng λ nhân trung bình xác suất lớp cao nhất. Khác quy ước PyTorch thường dùng logits. Hai nhánh chỉ đổi λ. |
| Tối ưu | AdamW, weight decay 0,01. Chạy nhanh với batch 64, lr 0,0002, seed 42. Mặc định trong config.py của tác giả là batch 16, lr 0,00005 và 30 epoch. |
| Chọn checkpoint | F1 validation cao nhất mỗi cấu hình. Nếu bằng nhau chọn epoch sớm hơn. Test được đánh giá sau khi đã chọn xong cả hai. |

## Chạy lại từ thư mục dự án

Sử dụng môi trường trong TECHNICAL.md. Chuẩn bị các tệp gốc theo manifest. Chạy lệnh tạo dữ liệu trong bản sao nếu cần giữ nguyên tệp đã sinh. Thư mục huấn luyện mới phải chưa tồn tại. Các đường dẫn bên dưới dùng hậu tố rerun để không đè lên checkpoint đã đo.

```powershell
.\.venv\Scripts\python -m src.data.paper_data
.\.venv\Scripts\python -m src.evaluation.check_paper_data
.\.venv\Scripts\python -m src.models.train_paper --out outputs/phase12/http-rerun --threads 4 --epochs 5
.\.venv\Scripts\python -m src.models.train_paper --data outputs/phase12/corpus --out outputs/phase12/aggregate-rerun --threads 5 --epochs 3
.\.venv\Scripts\python -m src.evaluation.paper_figures outputs/phase12/http-rerun
.\.venv\Scripts\python -m src.evaluation.paper_figures outputs/phase12/aggregate-rerun
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Các thư mục gốc `http` và `aggregate` chứa config, lịch sử, hai tệp .pt, metrics, ma trận nhầm lẫn, phân bố điểm và điểm test theo thứ tự dòng. Lệnh `python -m src.evaluation.phase12_summary` kiểm tra các kết quả gốc và cập nhật bảng đối chiếu. Không dùng checkpoint mới kèm policy của CNN cũ. Quy tắc Git cho phép lưu kết quả hai giai đoạn này, loại dữ liệu thô, ba CSV tổng hợp và ZIP cục bộ.

## Phạm vi kết luận

Phép kiểm tra riêng `python -m src.evaluation.paper_bn_check outputs/phase12/aggregate` đo F1 validation trước và sau khi ước lượng lại trung bình và phương sai của BatchNorm trong bộ phân loại. Chỉ dùng 4.096 mẫu train chọn với seed 42, tắt dropout, giữ nguyên tham số và không cập nhật tệp .pt. Đây là phân tích sau khi quan sát dao động validation, không thay thế kết quả chính.

Để tạo hai checkpoint dẫn xuất và số đo test bổ sung như gói bàn giao, thêm `--candidates` vào lệnh trên. Các bản hiệu chỉnh nằm trong thư mục con `calibrated/`. Khi chạy lại trên bản đã có số đo bổ sung, luôn dùng `--candidates` để lưu đủ cả hai phần. Đây là phép đo thăm dò vì đã xem kết quả chính trước khi quyết định thực hiện.

So sánh từng cặp trong cùng tập. Không gộp số liệu hai tập. Lần chạy này dùng một seed, thời lượng rút gọn và tập dữ liệu tái dựng. Số mẫu trong vùng 40–60% là số ứng viên chuyển sang RL. Chưa có bằng chứng cho thấy RL cải thiện Recall từ phép đo này. Các thực nghiệm về Double DQN, baseline khác, huấn luyện nhiều seed và tích hợp giao diện thuộc giai đoạn sau.
