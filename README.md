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
