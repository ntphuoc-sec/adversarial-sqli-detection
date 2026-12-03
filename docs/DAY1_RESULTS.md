# Day 1 results - dataset and baseline

## Dataset

The Day 1 binary dataset was prepared from `HttpParamsDataset` as described in [DATASET.md](../data/DATASET.md). Only benign (`norm`) and SQL injection (`sqli`) values were retained.

| Split | Total | Benign | SQLi |
|---|---:|---:|---:|
| Train | 18,093 | 11,582 | 6,511 |
| Validation | 6,031 | 3,861 | 2,170 |
| Test | 6,032 | 3,861 | 2,171 |

The split uses stratification and fixed random seed `42`. Empty, conflicting-label, and duplicate payloads are removed before splitting to avoid exact-string leakage across splits.

## Baseline

**Model:** Character TF-IDF (character 2-5 grams) + Logistic Regression with balanced class weights.

| Split | Accuracy | SQLi Precision | SQLi Recall | SQLi F1 |
|---|---:|---:|---:|---:|
| Validation | 0.9993 | 1.0000 | 0.9982 | 0.9991 |
| Test | 0.9990 | 1.0000 | 0.9972 | 0.9986 |

## Interpretation and limitation

These scores are an initial reproducible baseline on a random split from one public source. They do **not** demonstrate resistance to adversarial or obfuscated SQLi. The next experiments must evaluate a Character-Level CNN on a separately generated obfuscation set and report the resulting Recall change.
