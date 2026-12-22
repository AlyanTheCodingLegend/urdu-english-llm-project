#!/usr/bin/env python
"""
src/graft_tokenizer.py

Fold the Assignment-1 Urdu byte-level BPE into Qwen2.5's tokenizer.

Why
---
Qwen2.5's stock tokenizer spends ~2.5x more tokens on Urdu than the
Assignment-1 BPE (measured in experiments/). Grafting the most frequent Urdu
merges onto Qwen's BPE buys ~1.7x better Urdu compression, which converts
directly into more Urdu training signal inside a fixed compute budget.

How
---
Both tokenizers are byte-level BPE. The Assignment-1 vocab stores raw bytes;
Qwen's stores the GPT-2 byte-alphabet representation (space -> 'U+0120', etc.).
We map each Assignment-1 merge through byte_to_unicode() and append it to
Qwen's merge list, skipping any merge whose components are not already in the
vocab (those ancestors were non-Urdu and got skipped earlier).

English tokenization is provably unchanged: the new merges are only reachable
from byte sequences that Qwen's own merges never produce, and they are appended
at the end of the merge list so they carry the lowest priority. verify() checks
this empirically rather than trusting the argument.

Usage
-----
    python src/graft_tokenizer.py --n-tokens 10000 --out data/tokenizer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
A1_DIR = REPO_ROOT / "Assignment1_UrduBPE"
sys.path.insert(0, str(A1_DIR))

from bpe import BPETokenizer  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

QWEN_REPO = "Qwen/Qwen2.5-0.5B"
A1_TOKENIZER = A1_DIR / "tokenizer.json"

# probes used by verify(): urdu, code-switch, english, numbers, code
PROBES = {
    "urdu_news": (
        "چیف جسٹس نے سانحہ ماڈل ٹاؤن متاثرین کو انصاف میں تاخیر کا نوٹس لے لیا۔ "
        "لاہور میں میڈیا سے بات کرتے ہوئے انہوں نے کہا کہ انصاف ملے گا۔"
    ),
    "urdu_poetry": "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\nبہت نکلے مرے ارمان لیکن پھر بھی کم نکلے",
    "code_switch": "میں نے کل نیا laptop خریدا اور اس میں Python اور VS Code install کیا۔",
    "numbers_urdu": "10 اکتوبر 2026 کو قیمت 1,250,000 روپے اور 3.5 فیصد اضافہ ہوا۔",
    "english": (
        "The quick brown fox jumps over the lazy dog. In 2026, machine learning models "
        "such as Qwen2.5-0.5B are trained on trillions of tokens. "
        "`def f(x): return x**2 + 1`  # code\n"
        "Email: alyan.memon@gmail.com  URL: https://huggingface.co/Qwen  3.14159\n"
        "She said: \"it's done.\" Don't, couldn't, they'll. café, naïve, 東京, 😀"
    ),
    # pure latin, no arabic script anywhere: this is the probe that must not move
    "latin_only": (
        "The price was 1,250,000 rupees and 3.5 percent inflation. "
        "Order 6,412 shipped on 2026-10-10. x = 3.14159; y = f(2) + 1\n"
        "Don't, couldn't, they'll, it's. café, naïve, résumé, 東京, 😀\n"
        "```python\ndef f(x): return x**2 + 1  # comment\n```\n"
    ),
}

# probes containing no Arabic-script characters at all -> their tokenization must
# be bit-identical before and after the graft
LATIN_PROBES = ("english", "latin_only")


def byte_to_unicode() -> dict[int, str]:
    """GPT-2 / HF tokenizers byte->alphabet mapping. Identical to the one used
    by the `tokenizers` crate, which is why Qwen's vocab contains all 256 of
    these characters as single-token entries."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = byte_to_unicode()


def to_alpha(raw: bytes) -> str:
    """raw utf-8 bytes -> byte-alphabet string, the representation Qwen's BPE uses."""
    return "".join(B2U[b] for b in raw)


def is_urdu(raw: bytes) -> bool:
    """True if the bytes decode as text containing Arabic-script characters.
    Intermediate BPE tokens can be invalid utf-8 (they split multi-byte chars),
    so a decode failure means 'not a urdu token', not an error."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return any("\u0600" <= c <= "\u06FF" or "\u0750" <= c <= "\u077F" for c in text)


def graft(qw: dict, a1: BPETokenizer, n_target: int) -> tuple[dict, dict]:
    """Return (new_tokenizer_json, report). Modifies nothing in place."""
    vocab = dict(qw["model"]["vocab"])
    merges = list(qw["model"]["merges"])

    added_ids = {a["id"] for a in qw.get("added_tokens", [])}
    next_id = max(max(vocab.values()), max(added_ids) if added_ids else -1) + 1

    stats = {"scanned": 0, "added": 0, "dup": 0, "missing_component": 0, "not_urdu": 0}
    added_tokens: list[str] = []

    for a, b in a1.merges:
        if stats["added"] >= n_target:
            break
        stats["scanned"] += 1
        sa, sb = to_alpha(a1.vocab[a]), to_alpha(a1.vocab[b])

        # a merge is only legal if both of its pieces already exist as tokens
        if sa not in vocab or sb not in vocab:
            stats["missing_component"] += 1
            continue
        if not is_urdu(a1.vocab[a] + a1.vocab[b]):
            stats["not_urdu"] += 1
            continue

        token = sa + sb
        if token in vocab:
            stats["dup"] += 1
            continue

        vocab[token] = next_id
        merges.append(f"{sa} {sb}")
        added_tokens.append(token)
        next_id += 1
        stats["added"] += 1

    if stats["added"] < n_target:
        print(f"warning: only {stats['added']} of {n_target} requested merges were addable")

    out = json.loads(json.dumps(qw))  # deep copy, leave the input untouched
    out["model"]["vocab"] = vocab
    out["model"]["merges"] = merges

    report = {
        "base_vocab": len(qw["model"]["vocab"]),
        "grafted_vocab": len(vocab),
        "base_merges": len(qw["model"]["merges"]),
        "grafted_merges": len(merges),
        "requested": n_target,
        **stats,
        "first_id": next_id - stats["added"],
        "last_id": next_id - 1,
    }
    return out, report


def compression(tok: Tokenizer, sample: str) -> float:
    return len(tok.encode(sample).ids) / max(1, len(sample))


def verify(base: Tokenizer, grafted: Tokenizer, grafted_json: dict, sample: str) -> dict:
    """Empirical safety checks. Everything here must pass before we train."""
    checks = {}

    # 1. pure-latin text must tokenize to exactly the same ids
    identical = True
    for name in LATIN_PROBES:
        text = PROBES[name]
        if base.encode(text).ids != grafted.encode(text).ids:
            identical = False
            print(f"  !! latin tokenization changed for probe '{name}'")
    checks["latin_identical"] = identical

    # 2. lossless round-trip on every probe
    bad = [name for name, text in PROBES.items()
           if grafted.decode(grafted.encode(text).ids) != text]
    checks["roundtrip_lossless"] = not bad
    if bad:
        print(f"  !! roundtrip failed for {bad}")

    # 3. compression on a real corpus sample
    checks["urdu_tok_per_char_base"] = round(compression(base, sample), 4)
    checks["urdu_tok_per_char_grafted"] = round(compression(grafted, sample), 4)
    checks["compression_ratio"] = round(
        checks["urdu_tok_per_char_base"] / checks["urdu_tok_per_char_grafted"], 3)

    # 4. no token string may contain a literal space (that would break the
    #    "a b" merge-list encoding). read the vocab straight out of the json.
    vocab = grafted_json["model"]["vocab"]
    spaced = [t for t in vocab if " " in t]
    checks["no_space_in_tokens"] = not spaced
    if spaced:
        print(f"  !! {len(spaced)} tokens contain a literal space, e.g. {spaced[:3]}")

    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tokens", type=int, default=10000)
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "tokenizer"))
    ap.add_argument("--sample-mb", type=float, default=4.0,
                    help="how much of train.txt to use for the compression check")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {QWEN_REPO} tokenizer ...")
    snap = Path(snapshot_download(QWEN_REPO, allow_patterns=["tokenizer*", "special_tokens*"]))
    qw = json.loads((snap / "tokenizer.json").read_text(encoding="utf-8"))

    print(f"loading {A1_TOKENIZER} ...")
    a1 = BPETokenizer.load(str(A1_TOKENIZER))
    print(f"  a1 vocab={a1.vocab_size} merges={len(a1.merges)}")

    print(f"grafting up to {args.n_tokens} urdu merges ...")
    grafted_json, report = graft(qw, a1, args.n_tokens)

    (out_dir / "tokenizer.json").write_text(
        json.dumps(grafted_json, ensure_ascii=False), encoding="utf-8")

    # tokenizer_config.json: keep Qwen's chat template + special tokens verbatim
    cfg = json.loads((snap / "tokenizer_config.json").read_text(encoding="utf-8"))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    for extra in ("special_tokens_map.json", "chat_template.jinja"):
        if (snap / extra).exists():
            (out_dir / extra).write_bytes((snap / extra).read_bytes())

    # ---- verify against the freshly built files, not the in-memory objects ----
    print("verifying ...")
    base = Tokenizer.from_str(json.dumps(qw))
    grafted = Tokenizer.from_file(str(out_dir / "tokenizer.json"))

    sample_path = A1_DIR / "train.txt"
    with open(sample_path, "r", encoding="utf-8") as f:
        sample = f.read(int(args.sample_mb * 1024 * 1024))
    # keep whole lines only
    sample = sample[: sample.rfind("\n")]

    checks = verify(base, grafted, grafted_json, sample)

    report.update(checks)
    (out_dir / "graft_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = checks["latin_identical"] and checks["roundtrip_lossless"] and checks["no_space_in_tokens"]
    print(f"\n{'PASS' if ok else 'FAIL'} -> {out_dir}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()