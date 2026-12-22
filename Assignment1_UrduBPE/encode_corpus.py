"""
encode_corpus.py
encodes train.txt / val.txt into flat uint16 numpy files (train.bin / val.bin).
every document is followed by the <|endoftext|> id (256).

    python encode_corpus.py --tokenizer tokenizer.json --inputs train.txt val.txt
"""
import argparse
import os

import numpy as np
from tqdm import tqdm

from bpe import BPETokenizer, iter_documents, EOT_ID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--inputs", nargs="+", default=["train.txt", "val.txt"])
    args = ap.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    assert tok.vocab_size <= 65536, "ids will not fit in uint16"

    for path in args.inputs:
        out_path = os.path.splitext(path)[0] + ".bin"
        total = 0
        buf = []
        with open(out_path, "wb") as f:
            for doc in tqdm(iter_documents(path), desc=f"encoding {path}", unit="doc"):
                buf.extend(tok.encode(doc))
                buf.append(EOT_ID)
                # write in chunks so ram stays small
                if len(buf) >= 2_000_000:
                    np.array(buf, dtype=np.uint16).tofile(f)
                    total += len(buf)
                    buf = []
                # the word cache can get big, clear it if it is too large
                if len(tok.cache) > 3_000_000:
                    tok.cache.clear()
            if buf:
                np.array(buf, dtype=np.uint16).tofile(f)
                total += len(buf)
        print(f"{path} -> {out_path}: {total:,} tokens ({os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
