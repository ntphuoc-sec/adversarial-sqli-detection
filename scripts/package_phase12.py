"""Create a portable evidence bundle without raw third-party datasets."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase12"
SOURCES = """
requirements.txt docs/CLCNN_PHASE12.md tests/test_paper_cnn.py
src/__init__.py src/data/__init__.py src/models/__init__.py src/evaluation/__init__.py
src/data/char_dataset.py src/data/paper_data.py src/data/prepare_dataset.py
src/models/paper_cnn.py src/models/train_paper.py src/evaluation/metrics.py
src/evaluation/check_paper_data.py src/evaluation/paper_bn_check.py
src/evaluation/paper_figures.py src/evaluation/phase12_summary.py
outputs/phase12/RESULTS.md outputs/phase12/corpus/manifest.json
""".split()
ARTIFACTS = """
config.json history.json data_check.json metrics.json paired.json
lambda_0.0.pt lambda_0.3.pt lambda_0.0_bn_check.json lambda_0.3_bn_check.json
test_scores.npz figure6.png confusion.png
""".split()


def main():
    files = [ROOT / name for name in SOURCES]
    for run in ("aggregate", "http"):
        folder = OUT / run
        files.extend(folder/name for name in ARTIFACTS)
        metrics = json.loads((folder/"metrics.json").read_text())
        for key in metrics:
            bn = json.loads((folder/f"{key}_bn_check.json").read_text())
            if bn["checkpoint_sha256"] != metrics[key]["sha256"]:
                raise ValueError(f"Stale diagnostic in {folder}")
            if "calibrated_sha256" in bn:
                candidate = folder/"calibrated"/f"{key}.pt"
                if hashlib.sha256(candidate.read_bytes()).hexdigest() != bn["calibrated_sha256"]:
                    raise ValueError("Calibration checksum mismatch")
                files.append(candidate)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        archive = Path(tmp)/"CLCNN-phase12.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            z.writestr("README.md", "# CLCNN\n\n[Kết quả](outputs/phase12/RESULTS.md) · "
                       "[Phương pháp](docs/CLCNN_PHASE12.md)\n\n"
                       "Không kèm dữ liệu thô. Cài requirements.txt bằng Python 3.9, "
                       "chạy python -m unittest discover -s tests rồi "
                       "python -m src.evaluation.phase12_summary để kiểm tra số liệu.\n")
            for f in files:
                z.write(f, f.relative_to(ROOT))
            z.writestr("SHA256SUMS", "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
                for p in files))
        target = Path(tmp)/"clean"
        with ZipFile(archive) as z:
            z.extractall(target)
        for args in [["unittest","discover","-s","tests"], ["src.evaluation.phase12_summary"]]:
            subprocess.run([sys.executable, "-m", *args], cwd=target, check=True)
        print(archive.replace(OUT/archive.name))


if __name__ == "__main__":
    main()
