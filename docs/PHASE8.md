# Giai đoạn 8 · Demo và thời gian xử lý

## Kịch bản trình diễn

Xem [kịch bản ba phút](../TECHNICAL.md). Ứng dụng kèm 16 mẫu mã hóa từ tập test cho ba seed. Chạy mẫu có nhãn gọi lại CLCNN và policy trên mã ký tự, sau đó đối chiếu nhật ký nếu có RL. Chỉ seed 42 có ca hai bước. Thời gian từng mẫu mã hóa không bao gồm bước mã hóa. Trên Windows, số đo RAM là working set toàn tiến trình sau 50 lượt, CPU là thời gian xử lý cộng các luồng chia cho 50. Số đo này tách riêng với bảng độ trễ bên dưới.

Trong kho đầy đủ có CSV, dùng `python -m scripts.demo_cases` để tạo lại bộ mẫu. Bản ZIP đã kèm mẫu và không cần CSV.

1. Mở `run_demo.cmd`. Tab **Double DQN** mặc định dùng seed 42 đã hiệu chỉnh BatchNorm, là seed đầu tiên trong ba lần chạy. Nhập `laptop`, bấm **Chạy CLCNN + Double DQN** và đọc nhãn, điểm và thời gian. Mô hình đọc tối đa 200 ký tự. Chỉ mẫu có điểm ban đầu từ 40% đến 60% mới gọi RL.
2. Trong **Phân nhánh và độ trễ**, mở **Xem quyết định trên mẫu có nhãn**. Chọn một ca sửa đúng và một ca sai thêm để so sánh. Phần này đọc nhật ký test giai đoạn 5. Nhãn thật chỉ dùng để chấm kết quả. Số quyết định có thể lớn hơn số mẫu do một mẫu có thể đi qua hai bước.
3. Mở **Attention × λ**, chọn seed và nhập `laptop`. Bấm **So sánh 4 cấu hình** để chạy A–D trực tiếp. Bảng phía trên là kết quả toàn tập test HttpParamsDataset, bảng phía dưới là dự đoán cho một đầu vào. Không so sánh trực tiếp với bộ dữ liệu tái dựng của Double DQN.
4. Mở **Table II** để giải thích các mô hình đối chứng. Dùng **CNN gốc** nếu cần minh họa Q-learning Ngày 5. Quay lại **Double DQN** và bấm **Xóa dữ liệu phiên** để xóa đầu vào và kết quả.

## Độ trễ CPU theo nhánh

Phép đo riêng trong tab **Tài nguyên** dùng [512 dòng test](../outputs/phase8/resources.json) lấy không hoàn lại bằng seed 42. Mỗi mô hình Table II dùng checkpoint seed 42 trong một tiến trình Windows mới với bốn luồng và 20 lượt làm nóng. Đo từng lượt từ văn bản đến điểm dự đoán. P95 là giá trị thứ 487 sau khi sắp xếp tăng dần. CPU tính tổng thời gian tiến trình trong vòng đo chia cho 512. Cứ 16 lượt lấy một mẫu working set và private bytes bằng GetProcessMemoryInfo rồi tính trung bình 32 lần. Mỗi tiến trình gồm cả thư viện và trình thông dịch. Đây là phép đo cục bộ một lần, không bao gồm mạng, máy chủ hoặc tải đồng thời. Trong kho đầy đủ có CSV, chạy `python -m src.evaluation.demo_resources` trên Windows để đo lại.

Bảng dưới đây dùng checkpoint **sau hiệu chỉnh** với giao thức khác tab Tài nguyên.

| Seed | Nhánh | Số dòng test | Lượt đo | TB (ms) | P50 (ms) | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| 42 | Trực tiếp | 256 | 1.280 | 1,71 | 1,64 | 2,13 |
| 42 | Có RL | 41 | 205 | 4,97 | 5,19 | 6,34 |
| 43 | Trực tiếp | 256 | 1.280 | 1,69 | 1,62 | 2,10 |
| 43 | Có RL | 31 | 155 | 4,90 | 5,15 | 6,04 |
| 44 | Trực tiếp | 256 | 1.280 | 1,87 | 1,67 | 2,91 |
| 44 | Có RL | 49 | 245 | 5,64 | 5,34 | 9,60 |

Windows, Python 3.9.13, PyTorch 2.2.2+cpu, CPU Intel Family 6 Model 186, bốn luồng. Sau 20 lượt làm nóng mỗi seed, đo từng yêu cầu, trộn thứ tự qua năm vòng. Dùng toàn bộ mẫu vào RL và lấy ngẫu nhiên 256 dòng ngoài vùng RL không hoàn lại với seed 42. Kiểm tra nhánh thực tế ở từng lượt. Mỗi dòng được đo năm lần, các lượt lặp không phải mẫu độc lập.

Thời gian bao gồm mã hóa, CLCNN, quyết định RL nếu có và trả nhãn. Loại trừ tải checkpoint, đọc đĩa và giao diện. P95 là ngưỡng mà khoảng 95% lượt đo không vượt quá. Tỷ trọng RL trong phép đo cao hơn tỷ trọng trong tập test nên không lấy trung bình gộp làm độ trễ triển khai. Số đo phụ thuộc máy và tải nền.

## Tái lập trong kho dự án

[Số đo gốc theo ID](../outputs/phase8/latency.json) · [Phân nhánh](PHASE6.md) · [Thí nghiệm bốn cấu hình](PHASE7.md)

Để đo lại cần tệp test.csv của bộ tái dựng trong outputs/phase12/corpus. Bản ZIP dùng số đo đã lưu và không cần bộ CSV này để chạy demo. Lệnh đóng gói chạy kiểm thử trên bản giải nén với cùng trình thông dịch Python.

```powershell
.\.venv\Scripts\python -m src.evaluation.phase8 --out tmp/repeat8
.\.venv\Scripts\python scripts/package_demo.py
```
