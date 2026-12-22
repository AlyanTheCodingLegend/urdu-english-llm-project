"""
analyze_tokenizer.py
makes the tables for Part C of the report. everything is saved as markdown / csv in report_assets/

    python analyze_tokenizer.py --tokenizer tokenizer.json --test test.txt --inputs hand_inputs.json

hand_inputs.json has my 7 hand picked inputs (news, poetry, urdu+english, roman urdu, numbers/dates,
diacritics, names). they are normalised with normalize() before they are measured.
"""
import argparse
import csv
import json
import os
import unicodedata
from collections import Counter

import tiktoken

from bpe import BPETokenizer, EOT
from normalize import normalize


def show(b):
    """readable version of a token's bytes. if it is not valid utf-8 on its own i show the raw bytes"""
    try:
        s = b.decode("utf-8")
        return s.replace("\n", "\\n").replace(" ", "␣"), True
    except UnicodeDecodeError:
        return "0x" + b.hex(), False


def q1(tok, test_text, out):
    rows = []
    idxs = list(range(1, 51)) + list(range(5000, len(tok.merges) + 1, 5000))
    for m in idxs:
        a, b = tok.merges[m - 1]
        tid = 256 + m
        s, valid = show(tok.vocab[tid])
        sa, _ = show(tok.vocab[a])
        sb, _ = show(tok.vocab[b])
        # category() needs exactly one character, so check len(text) == 1 (a 2-byte token can also be two ascii chars)
        text = tok.vocab[tid].decode("utf-8", errors="ignore") if valid else ""
        two_byte_letter = len(tok.vocab[tid]) == 2 and len(text) == 1 and unicodedata.category(text)[0] in "LM"
        rows.append((m, tid, sa, sb, s, "yes" if valid else "NO", "yes" if two_byte_letter else ""))
    with open(os.path.join(out, "q1_merges.md"), "w", encoding="utf-8") as f:
        f.write("| merge | id | left | right | token | valid utf-8 | rebuilds 2-byte letter |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")

    # first whole word: first merge whose token (no leading space) is a word that really occurs in test.txt
    words = set(test_text.split())
    first = None
    for m in range(1, len(tok.merges) + 1):
        try:
            s = tok.vocab[256 + m].decode("utf-8").lstrip(" ")
        except UnicodeDecodeError:
            continue
        if len(s) >= 2 and s in words:
            first = (m, s)
            break
    longest = sorted(range(257, tok.vocab_size), key=lambda i: -len(tok.vocab[i]))[:20]
    with open(os.path.join(out, "q1_longest.md"), "w", encoding="utf-8") as f:
        f.write(f"first whole word: merge {first[0]} -> {first[1]}\n\n" if first else "no whole word found\n\n")
        f.write("| rank | id | bytes | token |\n|---|---|---|---|\n")
        for r, i in enumerate(longest, 1):
            f.write(f"| {r} | {i} | {len(tok.vocab[i])} | {show(tok.vocab[i])[0]} |\n")
    print("q1 done, first whole word:", first)


def tokens_per_word(text, encoders):
    n_words = max(len(text.split()), 1)
    return {name: len(fn(text)) / n_words for name, fn in encoders.items()}


def q2(tok, test_text, hand, out):
    gpt2 = tiktoken.get_encoding("gpt2")
    o200k = tiktoken.get_encoding("o200k_base")
    encoders = {
        "mine": tok.encode,
        "gpt2": lambda t: gpt2.encode(t, disallowed_special=()),
        "o200k_base": lambda t: o200k.encode(t, disallowed_special=()),
    }
    rows = [("test.txt", tokens_per_word(test_text, encoders))]
    for name, text in hand.items():
        rows.append((name, tokens_per_word(text, encoders)))
    with open(os.path.join(out, "q2_tokens_per_word.md"), "w", encoding="utf-8") as f:
        f.write("| input | mine | gpt2 | o200k_base |\n|---|---|---|---|\n")
        for name, d in rows:
            f.write(f"| {name} | {d['mine']:.2f} | {d['gpt2']:.2f} | {d['o200k_base']:.2f} |\n")
    print("q2 done")


# strings i think might be handled badly, the script ranks them by tokens per character
CANDIDATES = {
    "roman urdu": "main kal bazaar gaya tha aur wahan se kitabain khareedi",
    "heavy diacritics (quranic style)": "بِسۡمِ ٱللَّهِ ٱلرَّحۡمَٰنِ ٱلرَّحِيمِ",
    "emoji": "😀🔥🙏🏽 👨‍👩‍👧‍👦",
    "long digits / url": "https://example.com/a/b?id=12345678901234567890",
    "arabic-indic digits (not normalized)": "٠١٢٣٤٥٦٧٨٩ ۰۱۲۳۴۵۶۷۸۹",
    "rare names": "ڈاکٹر عبدالقدیر خان، ملالہ یوسفزئی، ارفع کریم رندھاوا",
    "tabs and many spaces": "ایک\t\t\tدو          تین\n\n\n\nچار",
    "other scripts": "日本語のテキスト and हिन्दी पाठ",
}


def q3(tok, out):
    rows = []
    for name, text in CANDIDATES.items():
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        rows.append((name, len(text), len(text.encode("utf-8")), len(ids)))
    rows.sort(key=lambda r: -r[3] / r[1])
    with open(os.path.join(out, "q3_hard_inputs.md"), "w", encoding="utf-8") as f:
        f.write("| input type | chars | bytes | tokens | tokens/char |\n|---|---|---|---|---|\n")
        for n, c, b, t in rows:
            f.write(f"| {n} | {c} | {b} | {t} | {t / c:.2f} |\n")
    print("q3 done (inputs ranked by tokens per character in q3_hard_inputs.md)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--test", default="test.txt")
    ap.add_argument("--inputs", default="hand_inputs.json")
    ap.add_argument("--out", default="report_assets")
    ap.add_argument("--test-max-mb", type=float, default=20, help="use only the first part of test.txt if it is big")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tok = BPETokenizer.load(args.tokenizer)
    with open(args.test, encoding="utf-8") as f:
        test_text = f.read(int(args.test_max_mb * 1e6)).replace(EOT, "")
    with open(args.inputs, encoding="utf-8") as f:
        # the tokenizer was trained on normalised text, so the hand inputs go through normalize() first
        # (otherwise arabic heh / arabic-indic digits would be measured on code points it never saw in training)
        hand = {k: normalize(v) for k, v in json.load(f).items()}

    q1(tok, test_text, args.out)
    q2(tok, test_text, hand, args.out)
    q3(tok, args.out)


if __name__ == "__main__":
    main()
