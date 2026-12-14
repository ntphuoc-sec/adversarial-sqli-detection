# Kịch bản bảo vệ và phân vai

Mở slide (bản cục bộ), báo cáo (bản cục bộ) và giao diện Streamlit trước khi trình bày. Video dự phòng (bản cục bộ) có phụ đề tiếng Việt, chạy được offline. Các mốc dưới đây dành cho bài trình bày 8 phút. Vai TV1–TV4 theo bảng phân công của nhóm.

| Thời gian | Slide · người nói | Lời dẫn và thao tác |
|---|---|---|
| 0:00–0:35 | 1 · TV4 | “Đồ án nhận một giá trị tham số HTTP và dự đoán benign hoặc SQLi. Câu hỏi của nhóm là khi CNN phân vân, chuẩn hóa có sửa được quyết định sai không?” |
| 0:35–1:20 | 2 · TV1 | Nêu nguồn HttpParamsDataset, ba tập 18.093 / 6.031 / 6.032. Giải thích vì sao còn 48 dòng trùng biểu diễn sau bước cắt chuỗi. |
| 1:20–2:00 | 3 · TV2 | Trình bày baseline, embedding, năm kernel và điểm softmax của CNN. Chuyển sang TV3 bằng câu “Chỉ khi điểm ban đầu nằm trong khoảng 40–60%, agent mới được chọn thao tác.” |
| 2:00–2:55 | 4–5 · TV1 | Trên test chuẩn, CNN đúng 6.032/6.032 và không mở cổng. Trên 300 mẫu khó, đọc hai cột recall và báo nhầm. Luật cố định dẫn đầu cả hai cột. |
| 2:55–3:45 | 6 · TV3 | Nêu 119/300 lượt có chuẩn hóa. Giải thích một ca được sửa và một ca điểm quá thấp khiến cổng bỏ qua RL. |
| 3:45–5:35 | 7–8 · TV4 | Nhập `laptop`, bấm **Phân loại**, đọc nhãn cuối. Bấm **Chạy agent RL trên mẫu danh mục**. Chỉ vào văn bản trước/sau, hai bước và điểm 57,07% → 1,27%. Nêu rõ nhãn thực là benign. Nếu dùng video, mở đoạn có phụ đề số 04. |
| 5:35–6:25 | 9 · TV1 | Giải thích 20 lượt làm nóng, 1.000 lượt đo tuần tự, trung bình 3,89 ms và P95 7,22 ms. Toàn bộ mẫu bỏ qua RL nên phép đo chỉ bao phủ đường CNN và cổng. |
| 6:25–7:25 | 10 · TV2 | Trình bày fine-tune FGM một epoch. F1 validation 99,954% và F1 test chuẩn 100% ở cả hai checkpoint. Chưa có phép đo trước/sau trên cùng 300 mẫu khó. |
| 7:25–8:00 | 10 · TV4 | “Trên tập khó, RL giảm báo nhầm. Chuỗi cố định vẫn phát hiện nhiều SQLi hơn. Cần một tập độc lập ngoài nguồn để biết kết quả khái quát đến đâu.” Chuyển sang Q&A. |

## Câu hỏi dự kiến

| Phụ trách | Câu hỏi | Trả lời ngắn |
|---|---|---|
| TV1 | Có rò rỉ dữ liệu không? | Không có chuỗi gốc trùng giữa các tập. Sau mã hóa có 48 dòng test trùng biểu diễn với train hoặc validation. Kiểm tra loại các dòng này vẫn đúng 5.984/5.984. Các mẫu vẫn cùng nguồn. |
| TV2 | Vì sao cần baseline? | TF-IDF ký tự và Logistic Regression bỏ sót 6/2.171 SQLi ở test chuẩn, báo nhầm 0. Baseline cho biết phần cải thiện thêm của CNN trên cùng điều kiện. |
| TV3 | State, action và reward là gì? | State dùng nhãn CNN, khoảng điểm, số bước còn lại và dạng văn bản. Action gồm bốn thao tác chuẩn hóa và skip. Khi học, nhãn thật dùng để thưởng sửa đúng và phạt làm hỏng. Khi chạy demo, agent đọc trạng thái và bảng Q. |
| TV3 | Vì sao log giảm điểm SQLi lại có reward âm trên mẫu benign? | Reward của môi trường trong log là biến thiên điểm SQLi. Reward phục vụ huấn luyện dùng thêm nhãn thật. Trên benign, giảm điểm từ 57,07% về 1,27% sửa được cảnh báo nhầm. |
| TV1 | RL tăng recall có đáng kể không? | Trên 150 SQLi khó, số phát hiện tăng 33 lên 37; McNemar cho p = 0,134. Trên 150 benign, số báo nhầm giảm 49 xuống 33 với p = 0,0004. |
| TV3 | Tại sao demo dùng policy danh mục? | Policy và log gốc Ngày 5 chưa có trong bản bàn giao. Policy danh mục được huấn luyện lại bằng Q-learning trên đối chứng benign, có checkpoint và log tái hiện được. Bài thử này kiểm tra giảm báo nhầm, không đo recall SQLi. |
| TV2 | FGM thay đổi gì? | Trong huấn luyện, thêm nhiễu tạm vào trọng số embedding theo gradient, tính thêm loss, khôi phục trọng số rồi mới cập nhật. Kết quả hiện có chưa cho thấy lợi ích trên test chuẩn. |
| TV4 | Có sử dụng được như WAF thực tế không? | Đây là bộ phân loại offline trên giá trị tham số. Dự án chưa đánh giá lưu lượng sản xuất, hiệu chỉnh xác suất hoặc P95 đầu cuối dưới tải đồng thời. |

## Chứng cứ để mở khi có câu hỏi

- [Kiểm tra chia tập](../results/day4/split_audit.json) và [ma trận nhầm lẫn CNN](../results/day4/cnn_test_metrics.json).
- [So sánh CNN, RL và luật cố định](history/DAY5_TV1.md), [phân bố thao tác](images/day6_actions.png) và [phép đo độ trễ](day6_latency.json).
- [Policy và episode demo](../app/assets/catalog_policy.json) và [kết quả fine-tune](finetune_metrics.json).
