# Huấn luyện đối kháng nhiều vòng

Đây là thực nghiệm tái hiện theo giao thức `AdvSQLi(R)` mô tả trong bài báo. Mỗi vòng tạo mutation ngẫu nhiên với tối đa 10 attempts và 10 mutation mỗi attempt. Mutation đầu tiên làm điểm SQLi của CLCNN xuống dưới 50% được thêm vào tập adversarial. Nhóm oversample 10.000 dòng adversarial, ghép với tập train sạch, fine-tune CLCNN một epoch rồi lặp lại.

## Phạm vi của lần chạy

- Checkpoint bắt đầu là `outputs/phase12/aggregate/lambda_0.3.pt`.
- Dữ liệu train, validation và test là bộ tái dựng 200.000 dòng trong `outputs/phase12/corpus/`.
- Mỗi vòng dùng 20.000 dòng đầu của tập train sạch vì phép huấn luyện toàn bộ 120.000 dòng vượt quá thời gian kiểm thử CPU của máy bàn giao.
- Nguồn attack là 64 mẫu SQLi khó nhất trong validation nhưng vẫn được CLCNN nhận diện đúng trước khi mutation.
- Bộ biến đổi offline của nhóm gồm chèn hoặc viết lại comment, đổi hoa thường, thay khoảng trắng, percent encoding, tách keyword bằng comment, đổi toán tử và xáo số. Đây là backend tái hiện cục bộ. Không ghi nhận kết quả này là chạy implementation AdvSQLi bên ngoài của tác giả.

## Kết quả

| Vòng | Attack tìm được | Recall attack trước → sau | F1 clean trước → sau | Bỏ sót clean sau | Báo nhầm clean sau |
|---:|---:|---:|---:|---:|---:|
| 0 | — | — | — | 69 | 7.468 |
| 1 | 21 | 0% → 95,24% | 80,87% → 79,09% | 38 | 8.404 |
| 2 | 2 | 0% → 100% | 79,09% → 98,61% | 172 | 274 |
| 3 | 0 | — | 98,61% → 82,25% | 79 | 6.792 |

Kết quả cho thấy huấn luyện đối kháng cải thiện khả năng nhận diện các mutation đã tìm thấy, nhưng có trade-off rõ trên tập sạch. Vòng 3 không sinh thêm bypass trong pool đã chọn, nên việc tiếp tục fine-tune không nên được xem là cải thiện. Đây là bằng chứng giới hạn, không phải tuyên bố tái hiện số liệu Table IV của bài báo.

## Tái chạy

```powershell
.\.venv\Scripts\python -m src.evaluation.adversarial_training `
  --out outputs/adversarial_training `
  --rounds 3 --attempts 10 --max-mutations 10 `
  --source-limit 64 --train-limit 20000 --oversample 10000 `
  --epochs 1 --batch 64 --threads 5
.\.venv\Scripts\python -m src.evaluation.plot_adversarial_training
```

Kết quả gốc nằm trong `outputs/adversarial_training/`. Hình `figure7_recall.png` và `figure8_f1.png` là hình tái hiện nội bộ theo cùng cách đọc với Hình 7–8. Các tệp `round_01_attacks.json` và checkpoint từng vòng cho phép kiểm tra lại từng mutation.
