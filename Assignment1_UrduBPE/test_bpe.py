"""
test_bpe.py
my checks for the tokenizer. run:
    python test_bpe.py                      (small built-in text)
    python test_bpe.py path/to/sample.txt   (the 1 MB sample, same file format as train.txt)
"""
import sys
import time

from bpe import BPETokenizer, iter_documents, EOT

SMALL = (
    "یہ ایک چھوٹی سی کتاب ہے۔ کتاب میں اردو کی کہانیاں ہیں۔\n"
    "اردو ایک خوبصورت زبان ہے اور کتاب پڑھنا اچھی عادت ہے۔\n"
    "He said hello world, and the world said hello back 123 456!\n"
    "قیمت 2025 روپے ہے۔ کتابیں سستی ہیں۔ " * 20
)


def test_same_merges(text, vocab_size):
    ref = BPETokenizer()
    t = time.time()
    ref.train_reference(text, vocab_size)
    t_ref = time.time() - t

    fast = BPETokenizer()
    t = time.time()
    fast.train_fast(fast.count_words([text], show_progress=False), vocab_size, show_progress=False)
    t_fast = time.time() - t

    assert ref.merges == fast.merges, "reference and fast learned different merges!"
    print(f"same {len(ref.merges)} merges  (reference {t_ref:.2f}s, fast {t_fast:.2f}s)")
    return fast


def test_lossless(tok):
    cases = [
        "", " ", "\n", "کتاب", "اردو زبان", "و\u064fرد\u064fو", "ہوئے\u200cجی",
        "hello world", "emoji 😀🔥 ok", "mix اردو and english 123",
        "tabs\t\tand\n\nnewlines\r\n", "   leading and trailing   ",
        "'s 't 're it's don't", "x" + EOT + "y", EOT, "ﷲ \u0000 \x7f",
        "日本語 and العربية and हिन्दी",
    ]
    for c in cases:
        ids = tok.encode(c)
        assert tok.decode(ids) == c, f"not lossless for {c!r}"
    print(f"lossless ok on {len(cases)} strings")


def test_pretokenizer(tok):
    # a word with diacritics must stay one piece
    w = "و\u064fرد\u064fو"
    assert tok.compiled.findall(w) == [w], "diacritics cut the word"
    w2 = "ہوئے\u200cجی"
    assert tok.compiled.findall(w2) == [w2], "ZWNJ cut the word"
    assert tok.compiled.findall("اردو، زبان۔") == ["اردو", "،", " زبان", "۔"]
    print("pre-tokenizer keeps urdu words whole")


def test_special(tok):
    assert tok.encode(EOT) == [256]
    assert all(256 not in p for p in tok.merges), "special token took part in a merge"
    print("special token ok")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = "\n".join(iter_documents(sys.argv[1], 1_000_000))   # only the first 1 MB, the reference trainer is slow
        vocab = 257 + 300      # reference is slow so only 300 merges here
    else:
        text = SMALL
        vocab = 257 + 120
    tok = test_same_merges(text, vocab)
    test_lossless(tok)
    test_pretokenizer(tok)
    test_special(tok)
    print("all good")
