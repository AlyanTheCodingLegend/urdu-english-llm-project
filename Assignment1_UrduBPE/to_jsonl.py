"""
to_jsonl.py
turns a plain text corpus (CC-100, OSCAR text, UFAL, a book etc.) into my common raw format:
one json per line  {"source":..., "url":..., "text":...}   saved inside raw/
.xz files (cc-100 ships as ur.txt.xz) are read directly, there is no need to unpack them.

--mode blank : documents are separated by an empty line (CC-100 style)
--mode group : no document boundaries (one sentence per line), so i group
               every N lines into one pseudo-document (needed because i split by document later)
--mode whole : the entire file is one document (for a single book)
--max-mb     : stop after about this many MB of text (cc-100 is several GB, i only take the first part)

example:
    python to_jsonl.py --input data/downloads/ur.txt.xz --source cc100 --mode blank --max-mb 250 --out raw/cc100.jsonl
"""
import argparse
import json
import lzma
import os


def open_text(path):
    if path.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--mode", choices=["blank", "group", "whole"], default="blank")
    ap.add_argument("--group", type=int, default=50)
    ap.add_argument("--max-mb", type=float, default=None, help="stop after about this many MB of text")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n = 0
    written = 0
    with open_text(args.input) as fin, open(args.out, "w", encoding="utf-8") as fout:

        def emit(lines):
            nonlocal n, written
            text = "\n".join(lines).strip()
            if text:
                fout.write(json.dumps({"source": args.source, "url": "", "text": text}, ensure_ascii=False) + "\n")
                n += 1
                written += len(text.encode("utf-8"))

        buf = []
        for line in fin:
            if args.max_mb is not None and written >= args.max_mb * 1e6:
                break
            line = line.rstrip("\n")
            if args.mode == "blank":
                if line.strip() == "":
                    emit(buf)
                    buf = []
                else:
                    buf.append(line)
            elif args.mode == "group":
                if line.strip():
                    buf.append(line)
                if len(buf) >= args.group:
                    emit(buf)
                    buf = []
            else:
                buf.append(line)
        emit(buf)
    print(f"wrote {n:,} documents ({written / 1e6:.1f} MB) to {args.out}")


if __name__ == "__main__":
    main()
