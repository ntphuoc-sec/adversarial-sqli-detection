"""Build a synthetic adversarial set for T14 by obfuscating confident CNN
predictions until they fall inside the RL uncertainty band.

For every candidate payload the CNN already classifies correctly and
confidently (far from the band), we apply random, reversible obfuscations
(comment insertion, case mixing, extra whitespace, percent-encoding) in a
hill-climbing search until the CNN's SQLi confidence lands in [0.4, 0.6], or
we give up after a fixed search budget. This gives the RL agent an actual
"attacked" input to de-obfuscate, instead of the 1-2 naturally occurring
in-band samples found by evaluate_confidence.py.

Train and test sets are built from disjoint sources (train.csv vs val.csv)
so the agent is evaluated on inputs it never trained on. The standard
test.csv split used for the CNN itself is left untouched.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Optional
from urllib.parse import quote

from src.data.char_dataset import load_split
from src.data.normalize_input import is_sqlite_keyword, tokenize_sqlite
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import is_uncertain


MAX_SEARCH_STEPS = 40
BACKTRACK_PROBABILITY = 0.15  # chấp nhận một bước kém hơn để thoát kẹt cục bộ


@dataclass(frozen=True)
class AdversarialSample:
    id: str
    payload: str
    true_label: int
    sqlite_text: bool
    url_encoded: bool
    original_payload: str
    original_confidence: float
    obfuscated_confidence: float
    techniques: tuple[str, ...]


def _editable_boundaries(tokens: list[tuple[str, str]]) -> list[int]:
    return [i for i, (kind, _) in enumerate(tokens) if kind not in ("quoted", "unclosed")]


def _insert_comment(text: str, rng: Random) -> str:
    tokens = tokenize_sqlite(text)
    boundaries = _editable_boundaries(tokens)
    if not boundaries:
        return text
    position = rng.choice(boundaries)
    comment = f"/*{rng.choice(['x', '1', 'zz', 'a1'])}*/"
    pieces = [piece for _, piece in tokens]
    pieces.insert(position, comment)
    return "".join(pieces)


def _randomize_case(text: str, rng: Random) -> str:
    tokens = tokenize_sqlite(text)
    word_positions = [
        i for i, (kind, word) in enumerate(tokens)
        if kind == "word" and is_sqlite_keyword(word)
    ]
    if not word_positions:
        return text
    position = rng.choice(word_positions)
    kind, word = tokens[position]
    mixed = "".join(char.upper() if rng.random() < 0.5 else char.lower() for char in word)
    tokens[position] = (kind, mixed)
    return "".join(piece for _, piece in tokens)


def _add_whitespace(text: str, rng: Random) -> str:
    tokens = tokenize_sqlite(text)
    boundaries = _editable_boundaries(tokens)
    if not boundaries:
        return text
    position = rng.choice(boundaries)
    extra = rng.choice([" ", "  ", "\t"])
    pieces = [piece for _, piece in tokens]
    pieces.insert(position, extra)
    return "".join(pieces)


def _percent_encode(text: str) -> str:
    return quote(text, safe="")


def _search_band_confidence(
    payload: str, predict, rng: Random, max_search_steps: int = MAX_SEARCH_STEPS,
) -> Optional[tuple[str, float, float, tuple[str, ...], bool]]:
    """Hill-climb toward confidence 0.5. Returns None if the budget runs out."""
    current_text = payload
    current_conf = predict(payload)["sqli_confidence"]
    original_conf = current_conf
    encoded = False
    history: list[str] = []

    for _ in range(max_search_steps):
        if is_uncertain(current_conf):
            return current_text, original_conf, current_conf, tuple(history), encoded

        moves = ["insert_comment", "randomize_case", "add_whitespace", "percent_encode"]
        if encoded:
            moves = ["insert_comment", "randomize_case", "add_whitespace"]

        move = rng.choice(moves)
        if move == "insert_comment":
            candidate_text = _insert_comment(current_text, rng)
        elif move == "randomize_case":
            candidate_text = _randomize_case(current_text, rng)
        elif move == "add_whitespace":
            candidate_text = _add_whitespace(current_text, rng)
        else:
            candidate_text = _percent_encode(current_text)

        if candidate_text == current_text:
            continue

        candidate_conf = predict(candidate_text)["sqli_confidence"]
        closer_to_band = abs(candidate_conf - 0.5) < abs(current_conf - 0.5)
        if closer_to_band or is_uncertain(candidate_conf) or rng.random() < BACKTRACK_PROBABILITY:
            current_text, current_conf = candidate_text, candidate_conf
            history.append(move)
            if move == "percent_encode":
                encoded = True

    if is_uncertain(current_conf) and history:
        return current_text, original_conf, current_conf, tuple(history), encoded
    return None


def build_set(
    source_path: Path, predictor: CNNPredictor, per_label: int,
    max_candidates: int, rng: Random, max_search_steps: int,
) -> tuple[list[AdversarialSample], dict]:
    frame = load_split(source_path)
    payloads_by_label: dict[int, list[str]] = {0: [], 1: []}
    for row in frame.itertuples(index=False):
        payloads_by_label[int(row.label)].append(row.payload)

    samples: list[AdversarialSample] = []
    technique_counter: Counter = Counter()
    found_per_label: dict[int, int] = {0: 0, 1: 0}
    scanned_per_label: dict[int, int] = {0: 0, 1: 0}
    moves_total = 0

    for label, payloads in payloads_by_label.items():
        shuffled = list(payloads)
        rng.shuffle(shuffled)
        found = 0
        scanned = 0
        for payload in shuffled:
            if found >= per_label or scanned >= max_candidates:
                break
            scanned += 1
            original = predictor.predict(payload)
            if original["label"] != label or is_uncertain(original["sqli_confidence"]):
                continue

            result = _search_band_confidence(
                payload, predictor.predict, rng, max_search_steps=max_search_steps)
            if result is None:
                continue
            obfuscated_payload, original_conf, obfuscated_conf, techniques, encoded = result
            if not techniques:
                # Không chấp nhận mẫu không có biến đổi nào (không thể xảy ra khi
                # vì mẫu ban đầu đã ra khỏi band, nhưng giữ để an toàn).
                continue
            found += 1
            moves_total += len(techniques)
            technique_counter.update(techniques)
            samples.append(AdversarialSample(
                id=f"{label}-{found:03d}",
                payload=obfuscated_payload,
                true_label=label,
                sqlite_text=True,
                url_encoded=encoded,
                original_payload=payload,
                original_confidence=original_conf,
                obfuscated_confidence=obfuscated_conf,
                techniques=techniques,
            ))
        found_per_label[label] = found
        scanned_per_label[label] = scanned
        if found < per_label:
            print(
                f"[canh bao] nhan {label}: chi tim duoc {found}/{per_label} mau "
                f"sau khi quet {scanned} dong cua {source_path}."
            )

    stats = {
        "technique_distribution": dict(technique_counter),
        "avg_search_moves": round(moves_total / max(1, len(samples)), 2),
        "found_per_label": {str(k): v for k, v in found_per_label.items()},
        "scanned_per_label": {str(k): v for k, v in scanned_per_label.items()},
        "success_rate": {
            str(label): round(found_per_label[label] / max(1, scanned_per_label[label]), 4)
            for label in (0, 1)
        },
    }
    return samples, stats


def _file_md5(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--train-source", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--test-source", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument("--per-label", type=int, default=150,
                         help="So mau moi nhan can tim cho moi tap (mac dinh 150 -> 300 mau/tap)")
    parser.add_argument("--max-candidates", type=int, default=1500,
                         help="So dong toi da duoc quet moi nhan truoc khi bo cuoc")
    parser.add_argument("--max-search-steps", type=int, default=MAX_SEARCH_STEPS)
    parser.add_argument("--output-dir", type=Path, default=Path("data/adversarial"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = Random(args.seed)
    predictor = CNNPredictor(args.checkpoint)
    checkpoint_md5 = _file_md5(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, source in (("train", args.train_source), ("test", args.test_source)):
        samples, stats = build_set(
            source, predictor, args.per_label, args.max_candidates,
            rng, args.max_search_steps,
        )
        output_path = args.output_dir / f"{split_name}.json"
        output_path.write_text(json.dumps({
            "source": str(source),
            "checkpoint": str(args.checkpoint),
            "checkpoint_md5": checkpoint_md5,
            "per_label_target": args.per_label,
            "max_candidates": args.max_candidates,
            "max_search_steps": args.max_search_steps,
            "seed": args.seed,
            "stats": stats,
            "samples": [asdict(sample) for sample in samples],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        by_label = {0: 0, 1: 0}
        for sample in samples:
            by_label[sample.true_label] += 1
        print(
            f"{split_name}: {len(samples)} mau (benign={by_label[0]}, sqli={by_label[1]}) "
            f"-> {output_path}"
        )
        print(f"  techniques: {stats['technique_distribution']}")
        print(f"  success_rate: {stats['success_rate']}")


if __name__ == "__main__":
    main()