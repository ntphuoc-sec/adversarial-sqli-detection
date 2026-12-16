"""Multi-round AdvSQLi(R)-style training for the reconstructed CLCNN.

The paper uses AdvSQLi(R) with ten attempts and at most ten random mutations
per attempt. This module keeps that protocol, while using the project's
offline, syntax-preserving mutation operators because the external AdvSQLi
implementation is not bundled with the repository.
"""
import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.char_dataset import load_split
from src.models.paper_cnn import PaperCNN, encode, objective
from src.models.train_paper import digest, write
from src.rl.build_adversarial_set import (
    _add_whitespace,
    _insert_comment,
    _percent_encode,
    _randomize_case,
)
from src.rl.author_actions import ACTION_FUNCTIONS


DEFAULT_CHECKPOINT = Path("outputs/phase12/aggregate/lambda_0.3.pt")
DEFAULT_DATA = Path("outputs/phase12/corpus")
DEFAULT_OUT = Path("outputs/adversarial_training")
MUTATION_OPERATORS = ("insert_comment", "randomize_case", "add_whitespace", "percent_encode",
                      "keyword_split", "comment_rewrite", "operator_swap", "number_shuffle",
                      "whitespace_substitute")


@dataclass(frozen=True)
class Attack:
    source: int
    payload: str
    original: str
    label: int
    attempts: int
    mutations: int
    operators: tuple[str, ...]
    score_before: float
    score_after: float


def _score(model, payload):
    return _score_many(model, [payload])[0]


@torch.inference_mode()
def _score_many(model, payloads):
    if not payloads:
        return []
    x = torch.tensor([encode(s) for s in payloads])
    values = []
    for block in x.split(1024):
        values.extend(model(block).softmax(1)[:, 1].tolist())
    return [float(value) for value in values]


def mutate(text, rng, operators=MUTATION_OPERATORS):
    name = rng.choice(operators)
    if name in ACTION_FUNCTIONS:
        return name, ACTION_FUNCTIONS[name](text)
    if name == "insert_comment":
        return name, _insert_comment(text, rng)
    if name == "randomize_case":
        return name, _randomize_case(text, rng)
    if name == "add_whitespace":
        return name, _add_whitespace(text, rng)
    if name == "keyword_split":
        return name, _keyword_split(text, rng)
    if name == "comment_rewrite":
        return name, _comment_rewrite(text, rng)
    if name == "operator_swap":
        return name, _operator_swap(text, rng)
    if name == "number_shuffle":
        return name, _number_shuffle(text, rng)
    if name == "whitespace_substitute":
        return name, _whitespace_substitute(text, rng)
    return name, _percent_encode(text)


_KEYWORDS = ("SELECT", "UNION", "WHERE", "FROM", "INSERT", "UPDATE", "DELETE", "OR", "AND")


def _keyword_split(text, rng):
    choices = [word for word in _KEYWORDS if re.search(rf"\b{word}\b", text, flags=re.I)]
    if not choices:
        return text
    word = rng.choice(choices)
    match = re.search(rf"\b{word}\b", text, flags=re.I)
    value = match.group(0)
    point = max(1, len(value) // 2)
    replacement = value[:point] + "/**/" + value[point:]
    return text[:match.start()] + replacement + text[match.end():]


def _comment_rewrite(text, rng):
    if "/*" in text and "*/" in text:
        return re.sub(r"/\*.*?\*/", f"/*{rng.choice(['x', 'a1', 'zz'])}*/", text, count=1,
                      flags=re.S)
    return _insert_comment(text, rng)


def _operator_swap(text, rng):
    if re.search(r"\blike\b", text, flags=re.I):
        return re.sub(r"\blike\b", "=", text, count=1, flags=re.I)
    if "=" in text:
        return text.replace("=", " LIKE ", 1)
    return text


def _number_shuffle(text, rng):
    match = re.search(r"\b(\d+)\s*=\s*\1\b", text)
    if match:
        value = str(rng.randint(1, 9999))
        return text[:match.start()] + f"{value}={value}" + text[match.end():]
    return text


def _whitespace_substitute(text, rng):
    positions = [i for i, char in enumerate(text) if char == " "]
    if not positions:
        return text
    chars = list(text)
    for i in rng.sample(positions, k=min(len(positions), rng.randint(1, 3))):
        chars[i] = rng.choice(["\t", "\r", "\n"])
    return "".join(chars)


def generate_attacks(model, payloads, seed, attempts=10, max_mutations=10,
                     operators=MUTATION_OPERATORS):
    """Generate first-bypass samples for each payload using AdvSQLi(R) cadence."""
    if attempts < 1 or max_mutations < 1:
        raise ValueError("attempts and max_mutations must be positive")
    rng = Random(seed)
    originals = [original for _, original in payloads]
    initial_scores = _score_many(model, originals)
    pending = [i for i, score in enumerate(initial_scores) if score >= .5]
    candidates = []
    for i in pending:
        original = payloads[i][1]
        for attempt in range(1, attempts + 1):
            current, operator_history = original, []
            for step in range(1, max_mutations + 1):
                name, current = mutate(current, rng, operators)
                operator_history.append(name)
                candidates.append((i, attempt, step, current, tuple(operator_history)))
    scores = _score_many(model, [row[3] for row in candidates])
    attacks = []
    seen = set()
    for row, score in zip(candidates, scores):
        i, attempt, step, candidate, operators = row
        if i in seen or score >= .5:
            continue
        source, original = payloads[i]
        attacks.append(Attack(source, candidate, original, 1, attempt, step,
                               operators, initial_scores[i], score))
        seen.add(i)
    return attacks


def _load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PaperCNN()
    model.load_state_dict(state["model_state"])
    return model.eval(), state


def _train_round(model, clean_x, clean_y, attacks, oversample, seed, epochs, batch, lr, penalty):
    rng = torch.Generator().manual_seed(seed)
    adv_x = torch.tensor([encode(a.payload) for a in attacks], dtype=torch.long)
    adv_y = torch.ones(len(adv_x), dtype=torch.long)
    if len(adv_x):
        pick = torch.randint(len(adv_x), (oversample,), generator=rng)
        x = torch.cat((clean_x, adv_x[pick]))
        y = torch.cat((clean_y, adv_y[pick]))
    else:
        x, y = clean_x, clean_y
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True,
                        generator=rng, num_workers=0)
    losses = []
    for _ in range(epochs):
        for ids, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(ids), labels, penalty)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
    model.eval()
    return dict(loss=sum(losses) / max(1, len(losses)), rows=len(x), batches=len(losses))


@torch.inference_mode()
def evaluate(model, frame):
    x = torch.tensor([encode(s) for s in frame.payload.tolist()])
    y = torch.tensor(frame.label.tolist())
    scores = torch.cat([model(b).softmax(1)[:, 1] for b in x.split(1024)])
    pred = (scores > .5).long()
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return dict(total=len(y), accuracy=(tp + tn) / len(y), precision=precision,
                recall=recall, f1=f1, fp=fp, fn=fn, tn=tn, tp=tp)


def attack_recall(model, attacks):
    if not attacks:
        return None
    return sum(score >= .5 for score in _score_many(model, [a.payload for a in attacks])) / len(attacks)


def run(args):
    if args.rounds < 1 or args.source_limit < 1 or args.oversample < 1:
        raise ValueError("rounds, source-limit and oversample must be positive")
    torch.set_num_threads(args.threads)
    data = {name: load_split(args.data / f"{name}.csv") for name in ("train", "val", "test")}
    model, state = _load_model(args.checkpoint)
    all_sources = [(i + 1, row.payload) for i, row in enumerate(data["val"].itertuples(index=False))
                   if int(row.label) == 1]
    source_scores = _score_many(model, [payload for _, payload in all_sources])
    ranked = sorted(zip(source_scores, all_sources), key=lambda pair: pair[0])
    source = [pair[1] for pair in ranked if pair[0] >= .5][:args.source_limit]
    clean = data["train"]
    if args.train_limit:
        clean = clean.iloc[:args.train_limit].copy()
    eval_frame = data["test"] if not args.eval_limit else data["test"].iloc[:args.eval_limit].copy()
    clean_x = torch.tensor([encode(s) for s in clean.payload.tolist()])
    clean_y = torch.tensor(clean.label.tolist())
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(protocol="AdvSQLi(R)-style local reproduction", paper_attempts=args.attempts,
                  paper_max_mutations=args.max_mutations, rounds=args.rounds,
                  oversample=args.oversample, seed=args.seed, threads=args.threads,
                  batch=args.batch, epochs_per_round=args.epochs, lr=args.lr,
                  confidence_threshold=.5, mutation_operators=list(MUTATION_OPERATORS),
                  checkpoint=str(args.checkpoint),
                  checkpoint_sha256=digest(args.checkpoint),
                  data_sha256={k: digest(args.data / f"{k}.csv") for k in data},
                  source_count=len(source), source_selection="lowest correctly classified SQLi scores from validation",
                  train_count=len(clean),
                  evaluation_count=len(eval_frame),
                  note="The paper uses the external AdvSQLi implementation. This run uses the bundled offline mutation operators and must be reported as a reproduction-style experiment.")
    write(args.out / "config.json", config)
    history = []
    for round_id in range(1, args.rounds + 1):
        start = perf_counter()
        attacks = generate_attacks(model, source, args.seed + round_id,
                                    args.attempts, args.max_mutations)
        before_attack = attack_recall(model, attacks)
        before_clean = evaluate(model, eval_frame)
        training = _train_round(model, clean_x, clean_y, attacks, args.oversample,
                                args.seed + round_id, args.epochs, args.batch, args.lr, args.penalty)
        after_attack = attack_recall(model, attacks)
        after_clean = evaluate(model, eval_frame)
        round_path = args.out / f"round_{round_id:02d}.pt"
        torch.save(dict(config=config, round=round_id, model_state=model.state_dict()), round_path)
        row = dict(round=round_id, attacks=len(attacks), attack_attempts=sum(a.attempts for a in attacks),
                   attack_mutations=sum(a.mutations for a in attacks), attack_recall_before=before_attack,
                   attack_recall_after=after_attack, clean_before=before_clean, clean_after=after_clean,
                   training=training, seconds=round(perf_counter() - start, 2),
                   checkpoint_sha256=digest(round_path), attacks_sha256=hashlib.sha256(
                       json.dumps([asdict(a) for a in attacks], sort_keys=True).encode()).hexdigest())
        history.append(row)
        write(args.out / f"round_{round_id:02d}_attacks.json", dict(round=round_id, samples=[asdict(a) for a in attacks]))
        write(args.out / "history.json", history)
        print(json.dumps(row), flush=True)
    write(args.out / "summary.json", dict(config=config, history=history,
                                           final_clean=evaluate(model, eval_frame)))
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--max-mutations", type=int, default=10)
    parser.add_argument("--source-limit", type=int, default=256)
    parser.add_argument("--train-limit", type=int, default=0,
                        help="Rows from clean train set, 0 means all rows")
    parser.add_argument("--eval-limit", type=int, default=0,
                        help="Rows from clean test set, 0 means all rows")
    parser.add_argument("--oversample", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--penalty", type=float, default=0.3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
