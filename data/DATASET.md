# Day 1 dataset provenance

## Source

- **Name:** HttpParamsDataset
- **Repository:** https://github.com/Morzeux/HttpParamsDataset
- **File used:** `payload_full.csv` at commit `5bfa1d5f2043e539d4d0ac7a5111686eb7c34a98`
- **SHA-256:** `a4e62ba13435ad3dd583c5790db2175629020fc41c56e1b26baa02a9ae45f03d`
- **Accessed:** 2026-12-03
- **License:** MIT (as published in the source repository)

## Task construction

The source contains benign HTTP parameter values (`norm`) and several attack categories. Day 1 keeps only:

- `norm` -> label `0` (benign)
- `sqli` -> label `1` (SQL injection)

Other categories are excluded from the binary detection task.

## Tái tạo dữ liệu từ bản clone mới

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
.\.venv\Scripts\python -m src.data.prepare_dataset
```

Script dùng seed 42, tỷ lệ 60/20/20 và chia theo nhãn. Kết quả trong `data/processed/` là `train.csv` (18.093 mẫu), `val.csv` (6.031 mẫu) và `test.csv` (6.032 mẫu). Bản bàn giao dùng pandas 2.2.3 và scikit-learn 1.6.1.

Xem [bàn giao Ngày 4](../docs/DAY4_RESULTS.md#bàn-giao-cho-ngày-5) để biết phạm vi sử dụng của ba tập chuẩn và yêu cầu dữ liệu T14.
