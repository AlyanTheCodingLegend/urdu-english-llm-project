"""
build_corpus.py
my cleaning pipeline. reads every raw/*.jsonl and makes train.txt / val.txt / test.txt

steps (and how much each removes is written to corpus_stats.json + data_card_tables.md):
  1. plain text is already extracted by the collection scripts (raw/*.jsonl)
  2. normalize() from normalize.py
  3. drop lines that are mostly not urdu (code-mixing is kept)
  4. drop boilerplate lines that repeat across many documents + exact duplicate documents
     + documents that became too short
  5. split by DOCUMENT 98/1/1 with a fixed seed, write with <|endoftext|> after each doc

memory: the whole corpus never sits in ram.
  pass 1  normalize + language filter, cleaned docs go to a temp file on disk. line frequencies are counted
          in a fixed-size table of 2**27 saturating byte counters (hash bucket -> number of docs, max 255)
  pass 2  exact counts, but ONLY for lines that fall in a bucket that reached the boilerplate threshold
          (so the number of lines kept in a dict is tiny compared to all unique lines)
  pass 3  read the temp file, remove boilerplate, short docs, duplicates, then split and write

    python build_corpus.py --raw raw --out . --seed 42
"""
import argparse
import glob
import hashlib
import json
import os
import random
from array import array
from collections import Counter, defaultdict

import regex
from tqdm import tqdm

from normalize import normalize

EOT = "<|endoftext|>"

_LETTER = regex.compile(r"\p{L}")
_ARABIC_LETTER = regex.compile(r"(?V1)[\p{L}&&\p{Arabic}]")   # letters of the arabic script (urdu), no marks / punctuation

BUCKET_BITS = 27
BUCKET_MASK = (1 << BUCKET_BITS) - 1


def urdu_ratio(line):
    n_letters = len(_LETTER.findall(line))
    if n_letters == 0:
        return 0.0
    return len(_ARABIC_LETTER.findall(line)) / n_letters


def read_raw(raw_dir):
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield rec["source"], rec.get("text", "")


def read_tmp(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            yield rec["s"], rec["t"]


def nbytes(s):
    return len(s.encode("utf-8"))


def clean_doc(text, min_urdu_ratio, stats, src):
    """normalize + language filter for one doc. stats get updated with sizes."""
    raw_b = nbytes(text)
    stats["raw_bytes"][src] += raw_b
    text = text.replace(EOT, "")
    text = normalize(text)
    after_norm = nbytes(text)
    stats["step_bytes"]["after_normalize"] += after_norm
    kept = [ln for ln in text.split("\n") if ln and urdu_ratio(ln) >= min_urdu_ratio]
    out = "\n".join(kept)
    stats["step_bytes"]["after_lang_filter"] += nbytes(out)
    stats["src_clean"][src] += nbytes(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-urdu-ratio", type=float, default=0.5, help="share of letters that must be arabic script")
    ap.add_argument("--boilerplate-docs", type=int, default=20, help="a line found in this many docs is boilerplate")
    ap.add_argument("--min-words", type=int, default=20)
    ap.add_argument("--source-cap-mb", nargs="*", default=[], metavar="NAME=MB",
                    help="randomly thin a source that is too big (fixed seed), e.g. wikipedia=300. "
                         "applied to the cleaned size of that source")
    ap.add_argument("--keep-tmp", action="store_true", help="keep the cleaned temp file")
    args = ap.parse_args()
    thr = min(args.boilerplate_docs, 255)
    caps = {k: float(v) * 1e6 for k, v in (item.split("=") for item in args.source_cap_mb)}

    tmp_path = os.path.join(args.out, "clean_tmp.jsonl")
    stats1 = {"raw_bytes": defaultdict(int), "step_bytes": defaultdict(int), "src_clean": defaultdict(int)}
    buckets = array("B", bytes(1 << BUCKET_BITS))     # 128 MB of saturating counters
    n_raw_docs = 0

    # ---------------- pass 1: normalize + language filter -> temp file, bucket counts ----------------
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as tmp:
        for src, text in tqdm(read_raw(args.raw), desc="pass 1 (clean, bucket counts)"):
            n_raw_docs += 1
            doc = clean_doc(text, args.min_urdu_ratio, stats1, src)
            tmp.write(json.dumps({"s": src, "t": doc}, ensure_ascii=False) + "\n")
            for b in {hash(ln) & BUCKET_MASK for ln in doc.split("\n") if ln}:   # set => once per doc
                if buckets[b] < 255:
                    buckets[b] += 1

    # ---------------- pass 2: exact doc-frequency, only for lines in busy buckets ----------------
    line_docfreq = Counter()
    for _, doc in tqdm(read_tmp(tmp_path), desc="pass 2 (exact counts of candidate lines)"):
        line_docfreq.update({hash(ln) for ln in doc.split("\n") if ln and buckets[hash(ln) & BUCKET_MASK] >= thr})
    boiler = {h for h, c in line_docfreq.items() if c >= args.boilerplate_docs}
    del line_docfreq, buckets

    # ---------------- pass 3: remove boilerplate, duplicates, short docs, then split ----------------
    rng = random.Random(args.seed)
    seen = set()
    files = {k: open(os.path.join(args.out, f"{k}.txt"), "w", encoding="utf-8", newline="\n")
             for k in ("train", "val", "test")}
    split_stats = {k: {"docs": 0, "bytes": 0, "words": 0} for k in files}
    per_source_clean = defaultdict(int)
    per_source_docs = defaultdict(int)
    vocab_words = set()
    keep_prob = {s_: min(1.0, caps[s_] / stats1["src_clean"][s_]) for s_ in caps if stats1["src_clean"][s_] > 0}
    cap_rng = random.Random(args.seed + 1)           # separate rng so the 98/1/1 split does not depend on the caps
    removed = {"capped_docs": 0, "capped_bytes": 0, "boilerplate_lines_bytes": 0, "duplicate_docs": 0, "duplicate_docs_bytes": 0,
               "short_docs": 0, "short_docs_bytes": 0}

    for src, doc in tqdm(read_tmp(tmp_path), desc="pass 3 (dedupe + split)"):
        before = nbytes(doc)
        if src in keep_prob and keep_prob[src] < 1.0 and cap_rng.random() >= keep_prob[src]:
            removed["capped_docs"] += 1
            removed["capped_bytes"] += before
            continue
        lines = [ln for ln in doc.split("\n") if hash(ln) not in boiler]
        doc = "\n".join(lines)
        removed["boilerplate_lines_bytes"] += before - nbytes(doc)

        words = doc.split()
        if len(words) < args.min_words:
            removed["short_docs"] += 1
            removed["short_docs_bytes"] += nbytes(doc)
            continue
        h = hashlib.md5(doc.encode("utf-8")).digest()
        if h in seen:
            removed["duplicate_docs"] += 1
            removed["duplicate_docs_bytes"] += nbytes(doc)
            continue
        seen.add(h)

        r = rng.random()
        split = "train" if r < 0.98 else ("val" if r < 0.99 else "test")
        files[split].write(doc + "\n" + EOT + "\n")
        b = nbytes(doc)
        split_stats[split]["docs"] += 1
        split_stats[split]["bytes"] += b
        split_stats[split]["words"] += len(words)
        per_source_clean[src] += b
        per_source_docs[src] += 1
        vocab_words.update(words)

    for f in files.values():
        f.close()
    if not args.keep_tmp:
        os.remove(tmp_path)

    total_docs = sum(v["docs"] for v in split_stats.values())
    total_bytes = sum(v["bytes"] for v in split_stats.values())
    total_words = sum(v["words"] for v in split_stats.values())
    stats = {
        "raw_docs": n_raw_docs,
        "raw_bytes_total": sum(stats1["raw_bytes"].values()),
        "after_normalize_bytes": stats1["step_bytes"]["after_normalize"],
        "after_lang_filter_bytes": stats1["step_bytes"]["after_lang_filter"],
        "removed": removed,
        "final": {"docs": total_docs, "mb": total_bytes / 1e6, "words": total_words, "unique_words": len(vocab_words)},
        "splits": split_stats,
        "per_source": {s: {"raw_mb": stats1["raw_bytes"][s] / 1e6, "clean_mb": per_source_clean[s] / 1e6,
                           "docs": per_source_docs[s]} for s in stats1["raw_bytes"]},
    }
    with open(os.path.join(args.out, "corpus_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # markdown tables with the numbers used in DATA_CARD.md
    mb = lambda x: f"{x / 1e6:.1f}"
    raw_total = stats["raw_bytes_total"]
    lines = ["| Step | Size after step (MB) | Removed in this step (MB) |", "|---|---|---|"]
    prev = raw_total
    steps = [
        ("raw text (after extraction)", raw_total),
        ("Unicode normalisation", stats["after_normalize_bytes"]),
        (f"non-Urdu line filter (ratio < {args.min_urdu_ratio})", stats["after_lang_filter_bytes"]),
    ]
    for name, size in steps:
        lines.append(f"| {name} | {mb(size)} | {mb(max(prev - size, 0)) if name != steps[0][0] else '-'} |")
        prev = size
    if caps:
        prev -= removed["capped_bytes"]
        lines.append(f"random thinning of over-represented sources ({', '.join(args.source_cap_mb)} MB; {removed['capped_docs']:,} docs) | {mb(prev)} | {mb(removed['capped_bytes'])} |")
        lines[-1] = "| " + lines[-1]
    after_boiler = prev - removed["boilerplate_lines_bytes"]
    lines.append(f"| boilerplate lines (in >= {args.boilerplate_docs} docs) | {mb(after_boiler)} | {mb(removed['boilerplate_lines_bytes'])} |")
    after_short = after_boiler - removed["short_docs_bytes"]
    lines.append(f"| short documents (< {args.min_words} words, {removed['short_docs']:,} docs) | {mb(after_short)} | {mb(removed['short_docs_bytes'])} |")
    lines.append(f"| exact duplicate documents ({removed['duplicate_docs']:,} docs) | {mb(total_bytes)} | {mb(removed['duplicate_docs_bytes'])} |")
    lines += ["", "| Source | Raw MB | Cleaned MB | Docs |", "|---|---|---|---|"]
    for s, v in stats["per_source"].items():
        lines.append(f"| {s} | {v['raw_mb']:.1f} | {v['clean_mb']:.1f} | {v['docs']:,} |")
    lines += ["", f"Totals: {total_bytes / 1e6:.1f} MB, {total_docs:,} documents, {total_words:,} words, {len(vocab_words):,} unique words", "",
              "| Split | Docs | MB | Words |", "|---|---|---|---|"]
    for k, v in split_stats.items():
        lines.append(f"| {k} | {v['docs']:,} | {v['bytes'] / 1e6:.1f} | {v['words']:,} |")
    with open(os.path.join(args.out, "data_card_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
