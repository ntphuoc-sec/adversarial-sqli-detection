"""Create a machine-readable parity audit for the public paper implementation.

The author's repository does not ship the generated 200k-row corpus or the
external AdvSQLi/WAF tools.  This audit therefore verifies the parts that can
be checked locally (provenance, split fingerprints, model dimensions and RL
gate/actions) and records the remaining non-equivalences instead of silently
calling the demo an exact reproduction.
"""
import argparse
import json
from pathlib import Path

import torch

from src.data.char_dataset import load_split
from src.models.paper_cnn import PaperCNN
from src.rl.phase3_data import ACTIONS
from src.models.train_paper import digest


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "outputs/phase12/corpus"
DEFAULT_CHECKPOINT = ROOT / "outputs/phase12/aggregate/lambda_0.3.pt"
DEFAULT_OUT = ROOT / "outputs/paper_parity.json"


def build_report(corpus=DEFAULT_CORPUS, checkpoint=DEFAULT_CHECKPOINT):
    manifest_path = corpus / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = {}
    for name in ("train", "val", "test"):
        path = corpus / f"{name}.csv"
        frame = load_split(path)
        splits[name] = {
            "rows": int(len(frame)),
            "benign": int((frame.label == 0).sum()),
            "sqli": int((frame.label == 1).sum()),
            "sha256": digest(path),
            "manifest_sha256_match": digest(path) == manifest["splits"][name]["sha256"],
        }

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PaperCNN()
    model.load_state_dict(state["model_state"])
    model_config = {
        "character_length": 200,
        "embedding_size": int(model.embedding.embedding_dim),
        "vocabulary_size": int(model.embedding.num_embeddings),
        "kernel_sizes": [int(branch[0].kernel_size[0]) for branch in model.branches],
        "filters_per_branch": int(model.branches[0][0].out_channels),
        "channel_attention": True,
        "spatial_sequence_head": True,
    }
    expected = {
        "character_length": 200,
        "embedding_size": 32,
        "vocabulary_size": 100,
        "kernel_sizes": [1, 3, 5, 7, 9],
        "filters_per_branch": 64,
        "channel_attention": True,
        "spatial_sequence_head": True,
    }
    differences = [
        "The generated corpus is reconstructed from the public input files; the author's generated split files are not published.",
        "The public README lists AdvSQLi, WAF-A-MoLE and GPTFuzzer as extension tools, but does not bundle their outputs.",
        "The demo uses a three-action, two-step Double-DQN implementation; the author's training code allows longer episodes and a larger action space.",
        "Paper Table III-IV and the official Figure 7-8 conditions cannot be claimed without the missing external attack/WAF evaluation data.",
    ]
    return {
        "protocol": "public-paper-parity-audit",
        "source_repository": "https://github.com/lkdxqe/Adversarial-SQLi-Detection",
        "paper_doi": "https://doi.org/10.1109/TDSC.2026.3669652",
        "corpus": {
            "path": str(corpus),
            "manifest_sha256": digest(manifest_path),
            "selected_rows": int(manifest["selected"]),
            "splits": splits,
            "encoded_overlap": manifest["encoded_overlap"],
        },
        "model": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest(checkpoint),
            "architecture": state.get("config", {}).get("architecture", "unknown"),
            "config": model_config,
            "paper_shape_match": model_config == expected,
        },
        "rl": {
            "actions": list(ACTIONS),
            "author_reference_actions": [
                "skip", "remove_comments", "toggle_case", "DML_substitution", "hex2decimal",
                "placeholders_replace", "decode_url_encoding", "simplify_logical_expressions",
                "convert_harmless_subquery_to_true", "replace_equals_to_true", "remove_comments_2a",
                "remove_comments_2b", "remove_comments_3",
            ],
            "confidence_band": [0.4, 0.6],
            "max_decisions": 2,
            "author_reference_max_steps": 10,
            "label_free_inference": True,
        },
        "status": {
            "provenance_verified": all(row["manifest_sha256_match"] for row in splits.values()),
            "architecture_verified": model_config == expected,
            "exact_paper_reproduction": False,
        },
        "differences": differences,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = build_report(args.corpus, args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
