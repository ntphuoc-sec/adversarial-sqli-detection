"""Bundle the local classifier and verify the extracted copy using this interpreter."""
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = """
run_demo.cmd requirements.txt
src/evaluation/demo_resources.py outputs/phase8/resources.json
src/evaluation/adversarial_training.py src/evaluation/plot_adversarial_training.py
src/evaluation/adversarial_benchmark.py src/evaluation/paper_parity.py
outputs/paper_parity.json
outputs/adversarial_training/config.json outputs/adversarial_training/history.json outputs/adversarial_training/summary.json
outputs/adversarial_training/figure7_recall.png outputs/adversarial_training/figure8_f1.png
outputs/adversarial_benchmark/table_iii_iv_local.json outputs/adversarial_benchmark/figure7_attack_suites.png outputs/adversarial_benchmark/figure8_clean_f1.png
docs/ADVERSARIAL_TRAINING.md
app/live_cases.py app/paper_demo.py app/assets/demo_cases.json
outputs/phase12/aggregate/figure6.png outputs/phase12/aggregate/confusion.png
app/phase8_demo.py docs/PHASE5.md docs/PHASE6.md docs/PHASE7.md docs/PHASE8.md
src/evaluation/phase6.py src/evaluation/phase7.py src/evaluation/phase8.py src/models/train_phase7.py
outputs/phase12/http/config.json outputs/phase12/http/data_check.json
outputs/phase6/actions.png outputs/phase6/summary.json outputs/phase8/latency.json
outputs/phase7/config.json outputs/phase7/history.json outputs/phase7/summary.json
outputs/phase7/scores.npz outputs/phase7/interaction.png
src/evaluation/phase5_attention.py src/evaluation/phase5_summary.py
src/evaluation/paper_bn_check.py src/models/train_phase5.py
outputs/phase5/summary.json outputs/phase5/comparison.png outputs/phase5/sensitivity.json
app/phase4_demo.py docs/PHASE4.md src/models/phase4.py src/models/train_phase4.py
src/evaluation/table_ii.py outputs/phase4/config.json outputs/phase4/metrics.json
outputs/phase4/comparison.json outputs/phase4/runs.csv outputs/phase4/TABLE_II.md
outputs/phase4/validation.png outputs/phase4/confusion.png outputs/phase4/predictions.npz
app/phase3_demo.py docs/PHASE3.md
src/rl/double_dqn.py src/rl/phase3_data.py src/rl/train_phase3.py src/rl/phase3_predict.py
src/evaluation/check_phase3.py src/evaluation/plot_phase3.py
outputs/phase12/aggregate/lambda_0.3.pt
outputs/phase3/best.pt outputs/phase3/checks.json outputs/phase3/config.json
outputs/phase3/metrics.json outputs/phase3/history.json outputs/phase3/training.png
outputs/phase3/test_episodes.jsonl
app/cnn_demo.py app/demo_inference.py
app/assets/catalog_policy.json app/assets/offline_policy.json app/assets/verification.json
data/DATASET.md data/LICENSE.HttpParamsDataset
data/processed/train.csv data/processed/val.csv data/processed/test.csv
results/cnn/best.pt results/robust/candidate.pt
results/day5_rl_policy.json results/day5_rl_eval.json
data/adversarial/train.json data/adversarial/test.json
docs/images/day5_comparison.png
src/__init__.py src/data/__init__.py src/data/char_dataset.py src/data/audit_splits.py
src/data/normalize_input.py src/data/prepare_dataset.py
src/evaluation/__init__.py src/evaluation/check_normalization.py
src/evaluation/verify_demo.py src/evaluation/metrics.py src/evaluation/evaluate_cnn.py
src/models/__init__.py src/models/train_baseline.py src/models/train_cnn.py
src/models/char_cnn.py src/models/predict_cnn.py src/models/robust_finetune.py
src/data/paper_data.py src/models/paper_cnn.py src/models/train_paper.py
src/evaluation/paper_figures.py
src/rl/__init__.py src/rl/environment.py src/rl/build_adversarial_set.py src/rl/author_actions.py src/rl/train_policy.py
src/rl/train_demo_policy.py src/rl/train_offline_demo.py
""".split()


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as work:
        archive = Path(work) / "SQLi-Phase8-Demo.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            bundle.write(ROOT / "TECHNICAL.md", "README.md")
            for name in FILES:
                bundle.write(ROOT / name, name)
            for seed in (42, 43, 44):
                for cell in "ABCD":
                    name = f"outputs/phase7/{seed}_{cell}.pt"
                    bundle.write(ROOT / name, name)
                for file in ("calibrated.pt", "ddqn/best.pt", "ddqn/metrics.json", "ddqn/checks.json",
                             "ddqn/config.json", "ddqn/test_episodes.jsonl"):
                    name = f"outputs/phase5/{seed}/{file}"
                    bundle.write(ROOT / name, name)
            for model in ("ANN", "LSTM", "TextCNN"):
                for seed in (42, 43, 44):
                    for ext in ("json", "pt"):
                        name = f"outputs/phase4/runs/{model}_{seed}.{ext}"
                        bundle.write(ROOT/name, name)
            for file in sorted((ROOT / "outputs/adversarial_training").glob("round_*.pt")):
                bundle.write(file, f"outputs/adversarial_training/{file.name}")
            for file in sorted((ROOT / "outputs/adversarial_training").glob("round_*_attacks.json")):
                bundle.write(file, f"outputs/adversarial_training/{file.name}")
            for file in sorted((ROOT / "outputs/adversarial_benchmark").glob("*_attacks.json")):
                bundle.write(file, f"outputs/adversarial_benchmark/{file.name}")
            for test in sorted((ROOT / "tests").glob("test_*.py")):
                bundle.write(test, test.relative_to(ROOT))
        clean = Path(work) / "extracted"
        with ZipFile(archive) as bundle:
            bundle.extractall(clean)
        subprocess.run([sys.executable, "-E", "-m", "unittest", "discover", "-s", "tests", "-v"],
                       cwd=clean, check=True)
        print(archive.replace(out / archive.name))


if __name__ == "__main__":
    main()
