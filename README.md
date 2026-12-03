# Adversarial SQLi Detection

Course project: detect SQL Injection payloads with a Character-Level CNN and a reinforcement-learning de-obfuscation module.

## Team workflow

- Work on a feature branch: `feature/data`, `feature/cnn`, `feature/rl`, or `feature/demo`.
- Do not commit raw datasets, trained checkpoints, or generated results.
- Record experiment settings and metrics in `results/` or the project report.

## Repository layout

```text
data/          # Local datasets: raw, processed, adversarial
src/data/      # Loading and preprocessing
src/models/    # Character-Level CNN
src/attacks/   # Safe offline obfuscation transformations
src/rl/        # Reinforcement Learning de-obfuscation agent
src/evaluation/# Metrics and charts
app/           # Streamlit/FastAPI demonstration app
docs/          # Report, slides and diagrams
tests/         # Automated tests
results/       # Ignored local experiment output
```

## Initial milestone

1. Create `data/processed/train.csv`, `val.csv`, and `test.csv` with columns `payload,label`.
2. Train a baseline classifier and record Accuracy, Precision, Recall, and F1.
3. Implement and evaluate the Character-Level CNN.

## Day 1: reproduce the dataset and baseline

1. Create a local environment and install the Day 1 dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python -m pip install pandas scikit-learn matplotlib joblib
   ```
2. Download the source described in [data/DATASET.md](data/DATASET.md) into `data/raw/`.
3. Prepare the binary SQLi dataset:

   ```powershell
   .\.venv\Scripts\python -m src.data.prepare_dataset
   ```

4. Train and evaluate the baseline:

   ```powershell
   .\.venv\Scripts\python -m src.models.train_baseline
   ```

The scripts write local experiment outputs to `results/`. They are deliberately excluded from Git.
