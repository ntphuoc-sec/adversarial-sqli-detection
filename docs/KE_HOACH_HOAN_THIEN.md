# Kế hoạch hoàn thiện đồ án CLCNN + RL

**Cập nhật giai đoạn 8** · [Đã tích hợp demo và đo độ trễ CPU theo nhánh](PHASE8.md). Cần thử trên máy bảo vệ thực tế và cập nhật tài liệu trình chiếu.

**Cập nhật giai đoạn 7** · [Đã huấn luyện và đánh giá 12 lượt trên HttpParamsDataset](PHASE7.md). Chỉ seed 43 có chênh lệch tương tác, tương ứng một mẫu. Chưa đủ bằng chứng về tác động ổn định.

**Cập nhật giai đoạn 6** · [Đã kiểm tra nhật ký test của ba seed](PHASE6.md). Có kết quả nội bộ cho Table V–VI và Figure 9. Chưa đủ dữ liệu theo điều kiện và vòng cho Table III–IV và Figure 7–8.

**Cập nhật giai đoạn 5** · [Hiệu chỉnh BatchNorm và đánh giá riêng tác động của Double DQN](PHASE5.md) trên ba seed. Giữ nguyên Table II của giai đoạn 4 để đối chiếu.

**Cập nhật giai đoạn 4** · Đã chạy ANN, LSTM và TextCNN với ba seed trên bộ 200.000 mẫu. [Đối chiếu Table II](../outputs/phase4/TABLE_II.md) gồm năm dòng học máy. Xem [cấu hình và giới hạn](PHASE4.md) trước khi so sánh với số liệu tác giả.

**Cập nhật giai đoạn 3** · Đã chạy [Double DQN phòng thủ với ba hành động](PHASE3.md), kiểm thử suy luận và tích hợp tab riêng. Trên tập test chuẩn, kết quả trùng với luật chỉ gộp khoảng trắng. Phạm vi thực nghiệm rút gọn được ghi trong tài liệu kỹ thuật.

**Cập nhật giai đoạn 1–2** · Đã tái dựng 200.000 mẫu, kiểm tra trùng sau mã hóa, huấn luyện cặp CLCNN λ = 0 và 0,3 trên hai tập, xuất Hình 6 và ma trận nhầm lẫn. [Phương pháp và giới hạn](CLCNN_PHASE12.md) · [Kết quả](../outputs/phase12/RESULTS.md). Đã chạy nhanh một seed. Phần học đặc trưng spatial cho RL thuộc giai đoạn sau.

Mục tiêu là tái hiện và giải thích các thí nghiệm phòng thủ của Yu và cộng sự (2026), chỉ rõ sai khác, sau đó kiểm tra một giả thuyết mới. Kế hoạch dự kiến 14 ngày làm việc cho 4 thành viên. Điều chỉnh sau khi đo thời gian huấn luyện ngày 2. Đây là lịch đề xuất, chưa có ngày nộp được xác nhận.

## Căn cứ chấm điểm

| Điểm | Bằng chứng cần chuẩn bị |
|---|---|
| 5 — Tái hiện, demo, biện luận | Bảng đối chiếu với bài báo, cấu hình, log, checkpoint, kết quả lặp, demo chạy được và phân tích cả trường hợp thất bại |
| 3 — Phương pháp | Mỗi người giải thích được một mẫu qua toàn bộ hệ thống, công thức loss, trạng thái RL, reward, cách đánh giá và khác biệt với tác giả |
| 1 — Ngữ cảnh và trình bày | Giải thích chi phí bỏ sót và báo nhầm, giới hạn ứng dụng, diễn tập có bấm giờ |
| 1 — Mở rộng | Một câu hỏi mới, đối chứng công bằng, dữ liệu và kết luận có thể kiểm tra |

## Điểm xuất phát

- [x] Có [hướng dẫn kỹ thuật](../TECHNICAL.md), CNN rút gọn, Q-learning dạng bảng, FGM, luật cố định, Streamlit và [số đo hiện có](../app/assets/verification.json).
- [x] Đã khôi phục hai tập 300 mẫu, policy và nhật ký Ngày 5 từ commit `2608bd9`. Đây là thí nghiệm nội bộ, độc lập với giai đoạn 5.
- [ ] Chưa xác nhận bộ dữ liệu cuối cùng, cách chia và checkpoint chính xác của tác giả. Ghi rõ phần nào dùng dữ liệu thay thế.

## Lịch và điều kiện nghiệm thu

| Ngày | Phụ trách đề xuất | Công việc | Điều kiện chuyển bước |
|---|---|---|---|
| 1 | Cả nhóm | Giữ nguyên bản hiện tại. Đối chiếu PDF, mã tác giả và mã nhóm. Chốt với thầy phạm vi các mục chưa có dữ liệu, nhất là Table III–IV và các WAF | Mỗi bảng, hình có người phụ trách, nguồn, trạng thái, lý do nếu thiếu |
| 2 | TV1 + TV2 | Kiểm kê nguồn, giấy phép, nhãn, tỷ lệ chia, trùng trước/sau mã hóa. Chạy thử một epoch để ước lượng chi phí | Có danh sách tệp, SHA-256, seed, số mẫu mỗi lớp và ngân sách chạy. Tách rõ dữ liệu 30.156 mẫu với mục tiêu 200.000 mẫu của tác giả |
| 3–4 | TV2 | Đối chiếu mã hóa ASCII, padding, channel/spatial attention, hai nhánh đặc trưng và công thức (13). Giữ CNN cũ làm đối chứng | Kiểm thử kích thước tensor, lưu/nạp checkpoint, so sánh λ = 0 và 0,3 trên validation theo Figure 6 |
| 3–5 | TV1 | Chạy baseline ANN, LSTM, TextCNN trên cùng cách chia. Giữ Logistic Regression làm mốc riêng | Có cấu hình và từng dòng kết quả cho Table II. Ghi riêng các baseline chưa tái hiện |
| 3–6 | TV3 | Đối chiếu RNN hai lớp, Double DQN, mạng mục tiêu, bộ nhớ ưu tiên và reward với Algorithm 1. Kiểm tra giao diện đặc trưng với TV2 | Kiểm thử trạng thái, dừng, lưu/nạp và suy luận không dùng nhãn thật. Nếu thiếu mẫu huấn luyện phù hợp, ghi rõ giới hạn |
| 3–6 | TV4 | Chuẩn bị nơi lưu kết quả và bộ kiểm thử giao diện. Tách bản cũ, bản tái hiện, bản mở rộng | Giao diện ghi đúng phiên bản, nguồn số liệu và lý do bỏ qua RL. Không hiển thị kết quả cũ dưới tên mô hình mới |
| 7–8 | TV1–TV3 | Chạy thí nghiệm chuẩn và đánh giá vai trò RL. Dùng seed 42, 43, 44 khi phù hợp, giữ nguyên tập test. Chốt cấu hình bằng validation | Lưu từng lần chạy, trung bình, độ lệch chuẩn, FP/FN, tỷ lệ gọi RL, số ca sửa đúng và làm sai. Nếu không có lượt RL thì ghi không đủ dữ liệu để đánh giá nhánh này |
| 9 | TV1 + TV3 | Kiểm tra dữ liệu đánh giá có sẵn cho Table III–VI và Figure 7–9. Đối chiếu các kết quả phòng thủ có thể kiểm chứng | Tách số tác giả công bố, số tự chạy và mục chưa tái hiện. Chỉ so sánh trực tiếp khi tập dữ liệu và cách đo tương ứng |
| 10 | TV2 + TV3 | Thí nghiệm mở rộng về tác động của Attention và Confidence Penalty trên HttpParamsDataset | Hoàn thành ma trận 2×2 bên dưới với cùng dữ liệu, seed, ngân sách và cách chọn checkpoint |
| 11 | TV1 + TV4 | Tích hợp checkpoint đã kiểm tra. Đo độ trễ CPU sau làm nóng, tách lượt có và không có RL | Có P50, P95, trung bình, số mẫu độc lập, số lượt lặp và cấu hình máy. Trình diễn được bằng dữ liệu có nhãn |
| 12 | Cả nhóm | Kiểm thử bản giải nén, kiểm tra đường dẫn, thư viện, phiên bản, sao lưu và thử trên máy bảo vệ | Chạy được từ hướng dẫn, lưu kết quả test, có bản dự phòng. Phân biệt kiểm thử ở môi trường thứ hai và máy tính khác |
| 13–14 | Cả nhóm | Sau khi khóa kết quả mới làm báo cáo, slide, video và diễn tập | Số liệu khớp log. Mỗi người trình bày được phương pháp, một hạn chế và một kết quả thực nghiệm |

## Bảng theo dõi thực nghiệm

| Mục bài báo | Bằng chứng cần có | Trạng thái ban đầu |
|---|---|---|
| Table II | Accuracy, Precision, Recall, F1 của từng mô hình và sai khác với tác giả | Một phần, khác dữ liệu |
| Figure 6 | Hai phân bố confidence cùng cách chia, có và không có penalty | [Đã chạy trên dữ liệu tái dựng](../outputs/phase12/RESULTS.md) |
| Table III–IV, Figure 7–8 | Kết quả phòng thủ theo điều kiện và từng vòng, F1 chuẩn đi kèm | Chưa tái hiện, phụ thuộc dữ liệu và phạm vi được chấp nhận |
| Table V–VI, Figure 9 | Tỷ lệ xử lý từng nhánh, độ chính xác có và không RL trên cùng mẫu, phân bố thao tác | [Đã đối chiếu ba seed trên tập tái dựng](PHASE6.md), chưa tương đương bài báo |
| RQ5 | Độ trễ, tài nguyên và cấu hình đo | [Độ trễ theo nhánh, CPU và bộ nhớ của 5 mô hình trong các tiến trình riêng](PHASE8.md). Chưa đo qua dịch vụ như bài báo |

Mỗi lần chạy lưu mã phiên bản, cấu hình, seed, mã dữ liệu, mã checkpoint, thời gian, chỉ số và kết quả theo ID mẫu. Giữ một bản sao ngoài thư mục bị Git bỏ qua. Không chọn lần chạy đẹp nhất để đại diện cho cả thí nghiệm.

## Thực nghiệm mở rộng đã chạy ở giai đoạn 7

Giả thuyết cần kiểm tra là ảnh hưởng của Confidence Penalty đến tỷ lệ gọi RL có thay đổi khi bật Attention hay không.

| Biến thể | Attention | λ |
|---|---|---|
| A | Tắt | 0 |
| B | Bật | 0 |
| C | Tắt | 0,3 |
| D | Bật | 0,3 |

Giữ các thành phần còn lại giống nhau. So sánh chênh lệch D−B với C−A cho từng seed. Đo thêm F1, Recall, FPR và độ trễ. Tận dụng các lần chạy đã có nếu cấu hình khớp. Tỷ lệ gọi RL cao hơn tự nó không chứng minh chất lượng tốt hơn.

## Khi thời gian hoặc dữ liệu hạn chế

Ưu tiên kết quả kiểm chứng được của mô hình chính, giải thích phương pháp, demo ổn định và bảng sai khác. Hoãn trang trí giao diện và các mở rộng thứ hai. Nếu thiếu dữ liệu cho thí nghiệm chính, xin thầy xác nhận phạm vi thay thế sớm. Không tự coi phần thay thế là đã đạt đủ tiêu chí.
