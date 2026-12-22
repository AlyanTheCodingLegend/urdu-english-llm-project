#!/usr/bin/env python
"""
src/preprocess.py

Builds the tokenized streams used for Continual Pre-Training.

Outputs (flat uint32 arrays, nanoGPT-style, memory-mapped at train time):
    data/tokens/urdu_train.bin   urdu_val.bin   urdu_test.bin
    data/tokens/english_train.bin  english_val.bin
    data/tokens/meta.json

Why separate files per language
-------------------------------
The graded ablation asks "does increasing the proportion of Urdu training data
improve Urdu fluency at the expense of English performance?". If we pre-mixed
Urdu and English into one stream we would have to re-tokenize the whole 557 MB
corpus for every ratio. Keeping two independent token streams lets the training
script draw each batch's sequences from either stream according to --urdu-ratio,
so one tokenization pass serves every ablation arm.

Urdu cleaning
-------------
Assignment 1 already normalized, de-duplicated and split the corpus. The data
card notes that <0.5% of documents still carry wiki-markup remnants ([[ {{ <ref)
or raw URLs, so this script does a light second pass: strip those, drop bare
URLs, collapse whitespace, and re-run the Assignment-1 normalizer (idempotent,
so it is safe on already-clean text).

English replay
--------------
20-30% English is mixed in to fight catastrophic forgetting. Source is English
Wikipedia (the semester brief explicitly allows "a subset of FineWeb or
Wikipedia"). Wikipedia is preferred over FineWeb here because it is a single
small download and needs no heavy dedup pass.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
A1_DIR = REPO_ROOT / "Assignment1_UrduBPE"
sys.path.insert(0, str(A1_DIR))

from normalize import normalize  # noqa: E402  (Assignment-1 normalizer)

EOT = "<|endoftext|>"
CHUNK_BYTES = 8 * 1024 * 1024  # read/encode granularity

# --------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------
_WIKI_REFS = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S | re.I)
_WIKI_TABLE = re.compile(r"\{\{[^{}]*\}\}", re.S)
_WIKI_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
_WIKI_CAT = re.compile(r"\[\[(?:Category|File|Image|Special)\s*:[^\]]*\]\]", re.I)
_BARE_URL = re.compile(r"https?://\S+|www\.\S+")
_HEADING = re.compile(r"^\s*={1,6}[^=\n]*={1,6}\s*$", re.M)
_MULTI_NL = re.compile(r"\n{3,}")


def clean_wikitext(text: str) -> str:
    """Strip the markup remnants that survived Assignment-1 cleaning."""
    text = _WIKI_CAT.sub("", text)
    text = _WIKI_REFS.sub("", text)
    text = _WIKI_TABLE.sub("", text)
    text = _WIKI_LINK.sub(r"\1", text)
    text = _BARE_URL.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text


def clean_doc(text: str) -> str:
    """Full cleaning pass for one document."""
    text = clean_wikitext(text)
    text = normalize(text)
    return text.strip()


def is_worth_keeping(text: str, min_chars: int = 40, min_urdu: float = 0.0) -> bool:
    """Drop documents that are too short or (for Urdu) mostly non-Arabic-script."""
    if len(text) < min_chars:
        return False
    if min_urdu <= 0.0:
        return True
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if "\u0600" <= c <= "\u06FF")
    return arabic / len(letters) >= min_urdu


# --------------------------------------------------------------------------
# tokenization -> flat binary
# --------------------------------------------------------------------------
def iter_docs(path: Path, clean: bool, min_chars: int, min_urdu: float):
    """Yield cleaned documents from an Assignment-1 split file.

    Documents are separated by a line containing only <|endoftext|>.
    """
    buf: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == EOT:
                if buf:
                    doc = "".join(buf)
                    if clean:
                        doc = clean_doc(doc)
                    if is_worth_keeping(doc, min_chars, min_urdu):
                        yield doc
                    buf = []
            else:
                buf.append(line)
        if buf:
            doc = "".join(buf)
            if clean:
                doc = clean_doc(doc)
            if is_worth_keeping(doc, min_chars, min_urdu):
                yield doc


def tokenize_to_bin(docs, tok, out_path: Path, log_every: int = 2000) -> dict:
    """Tokenize a document iterator into a flat uint32 array.

    Documents are joined with the EOT token so the model learns document
    boundaries, then the whole stream is encoded in one call per chunk for speed.
    """
    import numpy as np

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npy")

    parts: list[np.ndarray] = []
    n_docs = n_chars = 0
    t0 = time.time()
    batch: list[str] = []

    def flush():
        nonlocal batch
        if not batch:
            return
        text = ("\n" + EOT + "\n").join(batch)
        ids = tok.encode(text, add_special_tokens=False).ids
        parts.append(np.asarray(ids, dtype=np.uint32))

    for doc in docs:
        batch.append(doc)
        n_docs += 1
        n_chars += len(doc)
        if len(batch) >= log_every:
            flush()
            batch = []
            if n_docs % (log_every * 10) == 0:
                el = time.time() - t0
                print(f"    {n_docs:>8,} docs  {n_chars/1e6:>7.1f}M chars  "
                      f"{sum(p.size for p in parts)/1e6:>7.1f}M tokens  {el:.0f}s", flush=True)
    flush()

    arr = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint32)
    arr.tofile(out_path)
    tmp.unlink(missing_ok=True)

    stats = {
        "docs": n_docs,
        "chars": n_chars,
        "tokens": int(arr.size),
        "bytes": int(out_path.stat().st_size),
        "tok_per_char": round(n_chars and arr.size / n_chars or 0, 4),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  -> {out_path.name}: {stats['tokens']:,} tokens from {stats['docs']:,} docs "
          f"({stats['seconds']}s)")
    return stats


# --------------------------------------------------------------------------
# english replay buffer
# --------------------------------------------------------------------------
def fetch_english_wikipedia(max_docs: int, min_chars: int = 400) -> list[str]:
    """Download English Wikipedia (wikitext-103-raw-v1) and clean it.

    We download the parquet shards instead of using streaming=True because the
    HF stream drops mid-file on large parquet shards, and because a local read
    lets us iterate with pyarrow batches without holding the whole shard in RAM.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo = "Salesforce/wikitext"
    shards = [
        "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "wikitext-103-raw-v1/train-00001-of-00002.parquet",
    ]
    docs: list[str] = []
    for shard in shards:
        path = hf_hub_download(repo, shard, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for raw in batch.column("text").to_pylist():
                if not raw or not raw.strip():
                    continue
                doc = clean_doc(raw)
                if is_worth_keeping(doc, min_chars=min_chars):
                    docs.append(doc)
                    if len(docs) % 20000 == 0:
                        print(f"    english: {len(docs):,} docs", flush=True)
                    if len(docs) >= max_docs:
                        print(f"    reached cap of {max_docs:,} docs")
                        return docs
    return docs


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=str(REPO_ROOT / "data" / "tokenizer"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "tokens"))
    ap.add_argument("--english-docs", type=int, default=250_000,
                    help="cap on english wikipedia articles kept for the replay buffer")
    ap.add_argument("--skip-english", action="store_true")
    ap.add_argument("--skip-urdu", action="store_true",
                    help="urdu bins already built; only (re)build the english replay buffer")
    ap.add_argument("--min-urdu-ratio", type=float, default=0.5,
                    help="urdu splits only: drop docs below this fraction arabic-script letters")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    print(f"tokenizer vocab: {len(tok.get_vocab()):,}")

    out = Path(args.out)
    meta: dict = {"tokenizer": args.tokenizer, "eot": EOT}

    print("\n[urdu] tokenizing Assignment-1 splits ..." if not args.skip_urdu
          else "\n[urdu] skipped (--skip-urdu)")
    for split in (() if args.skip_urdu else ("train", "val", "test")):
        src = A1_DIR / f"{split}.txt"
        if not src.exists():
            print(f"  !! missing {src}, skipping")
            continue
        meta[f"urdu_{split}"] = tokenize_to_bin(
            iter_docs(src, clean=True, min_chars=40, min_urdu=args.min_urdu_ratio),
            tok, out / f"urdu_{split}.bin")

    if not args.skip_english:
        print(f"\n[english] fetching {args.english_docs:,} wikipedia articles ...")
        docs = fetch_english_wikipedia(args.english_docs)
        print(f"  kept {len(docs):,} docs")
        meta["english_train"] = tokenize_to_bin(iter(docs), tok, out / "english_train.bin")
        # hold out the tail as an english validation set for the forgetting check
        holdout = docs[-max(1, len(docs) // 20):]
        meta["english_val"] = tokenize_to_bin(iter(holdout), tok, out / "english_val.bin")

    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nwrote {out/'meta.json'}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()