# Day 1 dataset provenance

## Source

- **Name:** HttpParamsDataset
- **Repository:** https://github.com/Morzeux/HttpParamsDataset
- **File used:** `payload_full.csv`
- **Accessed:** 2026-12-03
- **License:** MIT (as published in the source repository)

## Task construction

The source contains benign HTTP parameter values (`norm`) and several attack categories. Day 1 keeps only:

- `norm` -> label `0` (benign)
- `sqli` -> label `1` (SQL injection)

Other categories are intentionally excluded so the initial model answers the binary SQLi-detection question. Raw and processed CSV files are ignored by Git; each teammate must download the source and run the preparation script locally.
