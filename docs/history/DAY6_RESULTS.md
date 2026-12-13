# Bàn giao Ngày 6

Ngày 12/12/2026, nhóm chốt bản demo trên nền commit `8a09e48`. Bảng phân công ghi T17–T19 cho Ngày 6. Báo cáo và slide dùng kết quả chất lượng đã công bố với checkpoint chung ở Ngày 5. Chỉ các số đo độ trễ và kiểm tra giao diện dưới đây được chạy mới.

| Nhiệm vụ | Kết quả bàn giao |
|---|---|
| T17 · TV2 và TV3 | Chốt giới hạn theo tiêu chí “kết quả trước/sau training hoặc giới hạn rõ ràng”. Bản làm việc thiếu hai tập adversarial đã cố định của Ngày 5. Chưa fine-tune, chưa có metric sau huấn luyện. |
| T18 · TV1 và TV4 | Đo 1.000 lượt suy luận, kiểm tra các nhánh xử lý lỗi và diễn tập qua Chrome với Streamlit chạy trên localhost. |
| T19 · TV4 cùng nhóm | Báo cáo 8 trang (b?n c?c b?), 9 slide PowerPoint (b?n c?c b?), [biểu đồ thao tác](../images/day6_actions.png) và video diễn tập 3 phút 41 giây, có phụ đề tiếng Việt (b?n c?c b?). |

## Kết quả độ trễ

| Đường xử lý | Lượt đo | Trung bình | P50 | P95 | Lượt mở cổng RL |
|---|---:|---:|---:|---:|---:|
| Mã hóa → CNN → kiểm tra vùng bất định | 1.000 | 3,89 ms | 3,38 ms | 7,22 ms | 0 |

CPU Intel, một luồng PyTorch, Python 3.9.13 và PyTorch 2.2.2+cpu. Lấy 1.020 mẫu khác nhau từ test theo seed 42, làm nóng bằng 20 mẫu đầu. Đo từng yêu cầu tuần tự sau khi nạp checkpoint. Cả 1.000 kết quả khớp nhãn. Phép đo bao gồm xử lý phía mô hình và kiểm tra ngưỡng. Chi phí mạng, dựng UI, khởi động và thực thi một lượt policy cần phép đo riêng. [Số liệu máy đọc được](../day6_latency.json)

```powershell
.\.venv\Scripts\python -m src.evaluation.benchmark_latency
.\.venv\Scripts\python -m unittest discover -s tests -v
```

## Nhật ký kiểm tra và diễn tập

| Kiểm tra | Kết quả quan sát |
|---|---|
| Bộ unit test của dự án | 10/10 đạt, bao phủ chuẩn hóa, giao diện dự đoán và môi trường RL. |
| Biểu mẫu trống và giá trị `laptop` | Chrome hiển thị cảnh báo khi trống. Với giá trị hợp lệ, giao diện trả điểm CNN, lý do bỏ qua RL, nhãn cuối và thời gian xử lý. |
| Hai mẫu có nhãn | Streamlit hiển thị nhãn thật, nhãn dự đoán và điểm của cả hai lớp. |
| Mẫu benign đối chứng | Giao diện hiển thị văn bản và nhật ký từng thao tác của chuỗi chuẩn hóa cố định. |
| Thiếu log đánh giá | Phần RL hiển thị biểu đồ từ kết quả Ngày 5 và ghi rõ nguồn. |
| Log JSON hỏng | AppTest kiểm tra cảnh báo và xác nhận vẫn phân loại được `laptop`. |
| Điểm trong vùng bất định | Dùng mẫu benign thứ 2.026 của validation (41,80%). AppTest xác nhận cả hai trường hợp thiếu policy và sai mã checkpoint đều giữ kết quả CNN. Với policy kiểm thử có bảng Q rỗng và đúng mã checkpoint, giao diện ghi nhận `skip`. |

Policy kiểm thử chỉ xác minh việc kết nối giao diện với môi trường RL. Bản làm việc thiếu policy đã học và log episode chi tiết của Ngày 5, nên video dùng đối chứng trực tiếp và biểu đồ đã lưu. [Hướng dẫn chạy demo](../../TECHNICAL.md)

## Phân tích thao tác và lỗi

Trong 300 episode tổng hợp, agent chọn 419 thao tác. Có 300 lần `skip`, 98 lần `remove_comments`, 17 lần `normalize_whitespace`, 4 lần `url_decode` và 0 lần `normalize_case`. Có 119 lượt thực hiện một thao tác chuẩn hóa rồi dừng. [Biểu đồ phân bố](../images/day6_actions.png)

- **Ca sửa đúng.** Episode 1-041 trong báo cáo Ngày 5 tăng từ 40,74% lên 99,999% sau giải mã và dừng. CNN chuyển sang nhãn SQLi đúng.
- **Ca bỏ sót.** Một SQLi thật ở validation có điểm ban đầu 4,74%. Cổng 40–60% giữ dự đoán benign vì điểm quá thấp để kích hoạt RL.
- **Kết quả tổng hợp.** RL phát hiện 37/150 SQLi, so với 33 của CNN và 51 của luật cố định. Số cảnh báo nhầm tương ứng là 33, 49 và 13 trên 150 benign. Mức giảm báo nhầm của RL so với CNN có p = 0,0004. Mức tăng recall có p = 0,134. Tập khó được chọn theo chính CNN đang đánh giá và sinh từ validation đã dùng chọn checkpoint. [Bảng đối chiếu và kiểm định](DAY5_TV1.md)
