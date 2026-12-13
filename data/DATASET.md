# Day 1 dataset provenance

## Source

- **Name:** HttpParamsDataset
- **Repository:** https://github.com/Morzeux/HttpParamsDataset
- **File used:** `payload_full.csv` at commit `5bfa1d5f2043e539d4d0ac7a5111686eb7c34a98`
- **SHA-256:** `a4e62ba13435ad3dd583c5790db2175629020fc41c56e1b26baa02a9ae45f03d`
- **Accessed:** 2026-12-03
- **License:** [MIT](LICENSE.HttpParamsDataset)

## Task construction

The source contains benign HTTP parameter values (`norm`) and several attack categories. Day 1 keeps only:

- `norm` -> label `0` (benign)
- `sqli` -> label `1` (SQL injection)

Other categories are excluded from the binary detection task.

## Ba tập dữ liệu chuẩn

Ba file có sẵn sau khi clone `main`. `train.csv` là đầu vào mặc định của script huấn luyện CNN, `val.csv` dùng để chọn checkpoint và `test.csv` dùng để đánh giá CNN.

| Tập | Số mẫu | SHA-256 |
|---|---:|---|
| [`train.csv`](processed/train.csv) | 18.093 | `e2ab426d55dc02ea58521ede2dda93f6de80bf339277d73daff44b1ffd79c6c5` |
| [`val.csv`](processed/val.csv) | 6.031 | `4a05a4a439e2bdda88a9b20f8c8b9fe89ad3b14e8c047ae5e99ce44c85253dee` |
| [`test.csv`](processed/test.csv) | 6.032 | `204c8c325fda2d3785ed5da0d764076f208f92984ff8f737ec2d5b67948d28af` |

## Tái tạo dữ liệu từ nguồn

Cài môi trường theo [README](../README.md#cài-đặt-và-sử-dụng), rồi chạy trong PowerShell từ thư mục gốc repo.

```powershell
.\.venv\Scripts\python -m pip install pandas==2.2.3 scikit-learn==1.6.1
$source = 'https://raw.githubusercontent.com/Morzeux/HttpParamsDataset/5bfa1d5f2043e539d4d0ac7a5111686eb7c34a98/payload_full.csv'
$destination = 'data/raw/http_params_payload_full.csv'
curl.exe --fail --location --output $destination $source
if ($LASTEXITCODE -ne 0) { throw 'Không tải được HttpParamsDataset.' }
$expected = 'a4e62ba13435ad3dd583c5790db2175629020fc41c56e1b26baa02a9ae45f03d'
if ((Get-FileHash -Algorithm SHA256 $destination).Hash -ne $expected) {
    throw 'SHA-256 của dữ liệu nguồn không khớp.'
}
.\.venv\Scripts\python -m src.data.prepare_dataset --output-dir tmp/recreated-data --report tmp/recreated-data/summary.json
```

Script dùng seed 42, tỷ lệ 60/20/20 và chia theo nhãn. Lệnh trên ghi bản tái tạo vào `tmp/recreated-data/`. Bản bàn giao dùng pandas 2.2.3, scikit-learn 1.6.1 và xuống dòng CRLF.

Xem [bàn giao Ngày 4](../docs/history/DAY4_RESULTS.md#bàn-giao-cho-ngày-5) để biết phạm vi sử dụng của ba tập chuẩn và yêu cầu dữ liệu T14.
