# Báo cáo Ngày 5 — TV1 (T15: so sánh CLCNN và CLCNN+RL)

Checkpoint dùng chung: `results/cnn/best.pt` trên `main`. Tập đánh giá: `data/adversarial/test.json`, 300 mẫu tổng hợp từ `val.csv` (150 SQLi, 150 benign), tất cả có confidence CNN ban đầu trong vùng 40–60%.

## Kết quả

| Phương án | Recall SQLi | Báo nhầm benign |
|---|---:|---:|
| CNN gốc | 22,00% | 32,67% |
| CNN + agent RL | 24,67% | 22,00% |
| CNN + chuẩn hóa cố định (4 thao tác) | **34,00%** | **8,67%** |

![So sánh ba phương án](../images/day5_comparison.png)

## Kiểm định McNemar (cặp, có hiệu chỉnh liên tục)

`b` là số mẫu đổi từ sai sang đúng, `c` là số mẫu đổi từ đúng sang sai.

| So sánh | Recall: b / c, p | Báo nhầm: b / c, p |
|---|---|---|
| CNN → agent RL | 4 / 0, p = 0,134 | 17 / 1, p = 0,0004 |
| CNN → cố định | 18 / 0, p < 0,001 | 36 / 0, p < 0,001 |
| Agent RL → cố định | 14 / 0, p < 0,001 | 20 / 0, p < 0,001 |

## Phân tích

- Agent RL giảm báo nhầm có ý nghĩa thống kê. Mức tăng Recall (+2,67 điểm phần trăm, 4 mẫu) **chưa có ý nghĩa** ở α = 0,05.
- Chuỗi chuẩn hóa cố định tốt hơn agent ở cả hai chỉ số. Với agent hiện tại, chưa có lý do dùng RL thay cho luật cố định.
- Giải thích khả dĩ (chưa kiểm chứng): agent thường chỉ áp một thao tác rồi `skip`, nên không tận dụng được chuỗi nhiều thao tác.
- Đánh đổi: luật cố định đơn giản và không cần huấn luyện, nhưng cần biết đúng ngữ cảnh URL/SQLite của đầu vào.
- Kể cả phương án tốt nhất vẫn bỏ sót 66% SQLi trong tập này. Chuẩn hóa không đủ, nên thử adversarial training (T17).

Trên test chuẩn (6.032 mẫu), CNN đạt 100% và không mẫu nào rơi vào vùng 40–60%, nên agent không được kích hoạt.

## Giới hạn

- Mẫu được tạo bằng cách tìm biến đổi đẩy chính CNN này vào vùng bất định, nên các tỉ lệ không đại diện cho lưu lượng thật.
- Tập sinh từ `val.csv`, đã dùng để chọn checkpoint CNN.
- Ngữ cảnh URL/SQLite được gán sẵn khi sinh mẫu.
- Kết quả RL nhạy với checkpoint: một bản CNN tự huấn luyện lại cho Recall 28,67% → 34,00% và báo nhầm 33,33% → 12,00% trên tập sinh theo bản đó.
- `DAY5_RESULTS.md` đã được cập nhật theo checkpoint chung nên số CNN gốc và agent RL khớp với bảng trên.

## Chạy lại

```powershell
.\.venv\Scripts\python -m src.rl.build_adversarial_set
.\.venv\Scripts\python -m src.rl.train_policy
.\.venv\Scripts\python -m src.evaluation.compare_rl
```
