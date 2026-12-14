# Chạy bộ phân loại SQLi ngoại tuyến

Trong tab **Double DQN**, chọn **Cặp mô hình** để chuyển giữa giai đoạn 3 và ba lần chạy giai đoạn 5. Bấm **Chạy CLCNN + Double DQN** sau khi đổi mô hình. [Cấu hình và đối chứng giai đoạn 5](docs/PHASE5.md) nằm trong kho dự án.

Tab **Table II** hiển thị ba baseline học máy và đối chiếu với CLCNN, Double DQN trên cùng tập test. Xem [cấu hình và cách đọc số liệu](docs/PHASE4.md).

Tab đầu **Double DQN** mặc định dùng seed 42 đã hiệu chỉnh. Nhập `laptop` rồi bấm **Chạy CLCNN + Double DQN**. Đổi cặp mô hình sẽ xóa kết quả cũ.

Mở **Phân nhánh và độ trễ** để đối chiếu mẫu có nhãn từ nhật ký đã lưu. Trong **Attention × λ**, chọn seed và nhập cùng một giá trị để chạy bốn checkpoint. Xem [kịch bản và số đo](docs/PHASE8.md).

## Cài đặt trên Windows

Giải nén toàn bộ thư mục. Mở PowerShell tại thư mục chứa `run_demo.cmd`. Cấu hình đã kiểm thử dùng Python 3.9.13 64-bit trên CPU. Cần mạng để tải thư viện lần đầu.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m unittest discover -s tests -v
.\run_demo.cmd
```

Sau khi cài xong, có thể nhấp đúp `run_demo.cmd`. Trình duyệt mở địa chỉ cục bộ do Streamlit thông báo. Nhấn Ctrl+C để dừng.

## Thử đối chứng trong tab CNN gốc

1. Chọn **Phân loại**, nhập `laptop` và nhấn **Phân loại**. Chỉ bật các ô ngữ cảnh khi biết rõ nguồn đầu vào.
2. Bấm **Điền mẫu benign Ngày 5** rồi **Phân loại**. Mẫu 0-008 minh họa một cảnh báo nhầm được sửa từ SQLi sang benign. Nếu policy Ngày 5 không khả dụng, nút **Điền mẫu benign để thử RL** dùng policy demo dự phòng. Nút **Chạy agent RL trên mẫu danh mục** chạy policy đối chứng riêng.
3. Mở **Kiểm tra đối chứng** để kiểm tra hai lớp dữ liệu và thao tác chuẩn hóa cố định. **Nhật ký RL** tách kết quả demo khỏi biểu đồ lịch sử Ngày 5. **Lịch sử phiên** giữ 20 lượt gần nhất. **Xóa phiên CNN gốc** xóa dữ liệu của phần này. Nút **Xóa dữ liệu phiên** trong tab Double DQN xóa đầu vào và kết quả của cả ba phần.
4. Mở **So sánh mô hình** để xem hoặc tải số liệu JSON. Ứng dụng kiểm tra SHA-256 của các tệp dùng để đo trước khi hiển thị.

## Tái lập kết quả

Chạy tại thư mục gốc. Lệnh dưới đây huấn luyện lại baseline, kiểm tra dữ liệu, đánh giá hai checkpoint và hai phương pháp chuẩn hóa, sau đó ghi lại `app/assets/verification.json`. Độ trễ tùy máy.

```powershell
.\.venv\Scripts\python -m src.evaluation.verify_demo
```

Mỗi phương pháp được đo trên CPU một luồng với 20 lượt làm nóng và 1.000 lượt đo mỗi nhóm. Thứ tự phương pháp được xáo trộn mỗi lượt. Nhóm test lấy ngẫu nhiên không lặp. Nhóm kích hoạt RL lặp lại 4 mẫu benign, chỉ dùng để đo tốc độ. Thời gian không gồm khởi động, giao diện hoặc mạng.

Nếu muốn huấn luyện lại các thành phần, hãy dùng một bản sao vì các lệnh sau ghi đè tệp cùng tên. Chỉ thay checkpoint chính khi đã sẵn sàng huấn luyện lại cả hai policy và FGM. Checkpoint khác có thể làm thay đổi số mẫu trong vùng 40–60%.

```powershell
.\.venv\Scripts\python -m src.models.robust_finetune
.\.venv\Scripts\python -m src.rl.train_demo_policy
.\.venv\Scripts\python -m src.rl.train_offline_demo
.\.venv\Scripts\python -m src.evaluation.verify_demo
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Để thử huấn luyện CNN riêng mà vẫn giữ mô hình demo, dùng `python -m src.models.train_cnn --output-dir results/experiment` trong môi trường đã kích hoạt.

## Phạm vi dữ liệu

Dữ liệu chuẩn và giấy phép ở `data/`. Nhãn 0 là benign, nhãn 1 là SQLi. Mô hình xử lý tối đa 200 ký tự. Điểm softmax chưa được hiệu chỉnh xác suất. Ứng dụng phân loại văn bản, không thực thi truy vấn.

Policy demo học từ 5 mẫu benign và 2 mẫu SQLi trong vùng bất định. Tập test chuẩn không kích hoạt RL. 56 mẫu đối chứng chỉ đánh giá báo nhầm. Không suy rộng thành mức tăng Recall SQLi.

Gói chứa bốn tệp Ngày 5 từ commit `2608bd9` trong `data/adversarial/` và `results/day5_rl_*.json`. Q-learning dùng 300 mẫu huấn luyện. Nhật ký lưu kết quả trên 300 mẫu từ tập validation của CNN gốc, chia đều hai lớp. Số SQLi phát hiện tăng từ 33 lên 37 và cảnh báo nhầm giảm từ 49 xuống 33. Đây là kết quả đã lưu, tách biệt với Table II và Double DQN.
