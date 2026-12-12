# T18 - Latency va ra soat loi demo

Tap du lieu: `data\processed\test.csv` (500 mau).

## Latency tren tap test chuan

| Chi so | Gia tri |
|---|---:|
| So mau | 500 |
| Trung binh (ms) | 0.5667 |
| Median (ms) | 0.5632 |
| Do lech chuan (ms) | 0.0638 |
| Min (ms) | 0.2892 |
| P95 (ms) | 0.6532 |
| P99 (ms) | 0.7819 |
| Max (ms) | 1.0389 |

## Ket qua tren cac case bien (edge cases)

| Case | Do dai payload | Latency (ms) | Nhan | Confidence SQLi |
|---|---:|---:|---|---:|
| empty_string | 0 | 0.6841 | 0 | 0.325787 |
| whitespace_only | 3 | 0.5855 | 1 | 0.758375 |
| very_long_201_chars | 201 | 0.5902 | 0 | 0.001115 |
| very_long_1000_chars | 990 | 0.5824 | 1 | 0.785467 |
| unicode_basic | 45 | 0.5759 | 0 | 0.001421 |
| unicode_emoji | 19 | 0.5693 | 1 | 0.911064 |
| sql_comment_obfuscated | 26 | 0.566 | 1 | 0.594801 |
| url_encoded | 25 | 0.5697 | 0 | 0.000364 |
| null_byte_like | 15 | 0.5714 | 0 | 0.002250 |
| mixed_special_chars | 26 | 0.6085 | 0 | 0.058957 |

## Loi phat hien (0)

Khong phat hien loi nao trong lan chay nay.
