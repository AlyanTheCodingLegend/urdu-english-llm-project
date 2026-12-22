"""
train_tokenizer.py
trains the byte-level BPE on train.txt and saves the merges in order.

full run:      python train_tokenizer.py --train train.txt --out tokenizer.json
1 MB sample:   python train_tokenizer.py --train train.txt --max-bytes 1000000 --vocab-size 557 --out sample_fast.json
               python train_tokenizer.py --train train.txt --max-bytes 1000000 --vocab-size 557 --reference --out sample_ref.json
(then compare the two json files, the merges must be identical)
"""
import argparse
import os
import platform
import time

from bpe import BPETokenizer, iter_documents


def ram_gb():
    """total physical RAM in GB (stdlib only), or None if it cannot be found"""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.txt")
    ap.add_argument("--out", default="tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=50000)
    ap.add_argument("--max-bytes", type=int, default=None, help="only read this many bytes (for samples)")
    ap.add_argument("--reference", action="store_true", help="use the slow reference trainer")
    ap.add_argument("--log", default="training_log.txt")
    args = ap.parse_args()

    tok = BPETokenizer()
    start = time.time()

    if args.reference:
        # reference needs the whole text in memory, so only use it on the small sample
        text = "\n".join(iter_documents(args.train, args.max_bytes))
        tok.train_reference(text, args.vocab_size, verbose=False)
    else:
        word_counts = tok.count_words(iter_documents(args.train, args.max_bytes))
        print(f"distinct words: {len(word_counts):,}  total words: {sum(word_counts.values()):,}")
        tok.train_fast(word_counts, args.vocab_size)

    elapsed = time.time() - start
    tok.save(args.out)

    info = (
        f"mode: {'reference' if args.reference else 'fast'}\n"
        f"train file: {args.train}  max_bytes: {args.max_bytes}\n"
        f"vocab size: {tok.vocab_size}  merges: {len(tok.merges)}\n"
        f"wall-clock: {elapsed:.1f} s ({elapsed / 3600:.2f} h)\n"
        f"machine: {platform.platform()} | {platform.processor() or platform.machine()} | "
        f"cpu cores: {os.cpu_count()} | python {platform.python_version()}\n"
        f"ram: {ram_gb() or float('nan'):.1f} GB\n\n"
    )
    print(info)
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(info)


if __name__ == "__main__":
    main()
