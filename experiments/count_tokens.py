#!/usr/bin/env python
"""experiments/count_tokens.py - measure grafted-tokenizer compression + throughput on the
real Assignment-1 corpus, so we can budget the Kaggle compute."""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from tokenizers import Tokenizer

TOK = "data/tokenizer/tokenizer.json"
tok = Tokenizer.from_file(TOK)
print("tokenizer vocab (incl. added tokens):", len(tok.get_vocab()))


def measure(path, fracs=(0.05, 0.35, 0.65, 0.95), nbytes=8 * 1024 * 1024):
    size = os.path.getsize(path)
    tc = tt = td = 0
    t0 = time.time()
    for fr in fracs:
        off = int(size * fr)
        with open(path, "rb") as f:
            f.seek(off)
            if off:
                f.readline()
            raw = f.read(nbytes)
        text = raw.decode("utf-8", errors="ignore")
        cut = text.rfind("\n")
        if cut > 0:
            text = text[:cut]
        ids = tok.encode(text, add_special_tokens=False).ids
        c, t, d = len(text), len(ids), text.count("<|endoftext|>")
        tc += c; tt += t; td += d
        print(f"  frac={fr:.2f} chars={c:>10,} tokens={t:>10,} tok/char={t/c:.4f} "
              f"docs={d:>7,} max_id={max(ids):,}")
    dt = time.time() - t0
    print(f"  -> {tc/dt:>10,.0f} chars/s   overall tok/char={tt/tc:.4f}")
    print(f"  EXTRAPOLATED {os.path.basename(path)} ({size/1e6:.1f} MB): "
          f"~{tt/tc*size/1e6:.1f}M tokens, ~{td*size/max(tc,1):.0f} docs")
    return tt / tc


for name in ("train.txt", "val.txt"):
    p = f"Assignment1_UrduBPE/{name}"
    print(f"\n{name}:")
    measure(p)
