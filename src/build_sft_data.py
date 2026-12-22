#!/usr/bin/env python
"""
src/build_sft_data.py — Curate the bilingual Urdu/English SFT dataset.

Sources
-------
Urdu:    large-traversaal/urdu-instruct  (Traversaal "Alif" corpus)
         51,686 NATIVE-Urdu instructions over 7 categories (generation,
         translation, qa, classification, ethics, sentiment, reasoning).
         Chosen over machine-translated alternatives (e.g. yahma alpaca_urdu)
         because native Urdu has correct register/idiom, and the category mix
         covers the brief's eval tasks (QA, translation, generation).
English: tatsu-lab/alpaca  (52,002 English instructions)

Output
------
    data/sft/sft_train.jsonl
    data/sft/sft_val.jsonl
    data/sft/sft_stats.json

Each row: {"messages": [{"role":"user","content":...},
                        {"role":"assistant","content":...}],
           "lang": "urdu"|"english", "category": ...}

The system prompt is added later by sft.py (kept out of the data so it can be
changed without re-curating).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
A1_DIR = REPO_ROOT / "Assignment1_UrduBPE"
sys.path.insert(0, str(A1_DIR))
from normalize import normalize  # noqa: E402  (Assignment-1 Urdu normalizer)

URDU_REPO = "large-traversaal/urdu-instruct"
EN_REPO = "tatsu-lab/alpaca"

_MULTI_NL = re.compile(r"\n{3,}")
_MULTI_SP = re.compile(r"[^\S\n]+")


def clean_urdu(text: str) -> str:
    return _MULTI_SP.sub(" ", _MULTI_NL.sub("\n\n", normalize(text.strip()))).strip()


def clean_english(text: str) -> str:
    return _MULTI_SP.sub(" ", _MULTI_NL.sub("\n\n", text.strip())).strip()


def is_valid(instruction: str, output: str, lang: str, min_len: int = 5) -> bool:
    """Drop empty / degenerate / too-short examples."""
    if not instruction or not output:
        return False
    if len(instruction.strip()) < min_len or len(output.strip()) < min_len:
        return False
    # a response that is just the instruction repeated is useless
    if output.strip() == instruction.strip():
        return False
    return True


def load_urdu(limit: int, seed: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(URDU_REPO, split="train")
    rng = random.Random(seed)
    rows = []
    for r in ds:
        instr = clean_urdu(r.get("instruction", ""))
        out = clean_urdu(r.get("output", ""))
        if is_valid(instr, out, "urdu"):
            rows.append({"messages": [{"role": "user", "content": instr},
                                      {"role": "assistant", "content": out}],
                         "lang": "urdu", "category": r.get("category", "")})
        if limit and len(rows) >= limit:
            break
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


def load_english(limit: int, seed: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(EN_REPO, split="train")
    rng = random.Random(seed)
    rows = []
    for r in ds:
        instr = r.get("instruction", "").strip()
        inp = r.get("input", "").strip()
        out = clean_english(r.get("output", ""))
        # alpaca's optional "input" becomes part of the user turn
        user = f"{instr}\n\n{inp}" if inp else instr
        user = clean_english(user)
        if is_valid(user, out, "english"):
            rows.append({"messages": [{"role": "user", "content": user},
                                      {"role": "assistant", "content": out}],
                         "lang": "english", "category": "alpaca"})
        if limit and len(rows) >= limit:
            break
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu-count", type=int, default=30000)
    ap.add_argument("--english-count", type=int, default=30000)
    ap.add_argument("--val-fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "sft"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"loading urdu  ({URDU_REPO}) ...")
    urdu = load_urdu(args.urdu_count, args.seed)
    print(f"  kept {len(urdu):,} urdu examples")
    print(f"loading english ({EN_REPO}) ...")
    english = load_english(args.english_count, args.seed)
    print(f"  kept {len(english):,} english examples")

    # interleave then shuffle so languages are mixed through training
    mixed = urdu + english
    random.Random(args.seed).shuffle(mixed)

    n_val = int(len(mixed) * args.val_fraction)
    val, train = mixed[:n_val], mixed[n_val:]

    def dump(rows, path):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(train, out / "sft_train.jsonl")
    dump(val, out / "sft_val.jsonl")

    stats = {
        "urdu_repo": URDU_REPO, "english_repo": EN_REPO,
        "train": len(train), "val": len(val),
        "train_lang": dict(Counter(r["lang"] for r in train)),
        "val_lang": dict(Counter(r["lang"] for r in val)),
        "urdu_categories": dict(Counter(r["category"] for r in urdu)),
        "avg_user_chars": round(sum(len(r["messages"][0]["content"]) for r in train) / len(train), 1),
        "avg_asst_chars": round(sum(len(r["messages"][1]["content"]) for r in train) / len(train), 1),
    }
    (out / "sft_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()