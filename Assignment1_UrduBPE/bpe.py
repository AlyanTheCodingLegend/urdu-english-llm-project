"""
bpe.py
byte-level BPE tokenizer written from scratch (only stdlib + regex + tqdm).

vocab layout:
    0..255        the raw bytes
    256           <|endoftext|>  (never split, never merged)
    257..49999    merges in the order they were learned
"""
import heapq
import json
from collections import Counter, defaultdict

import regex
from tqdm import tqdm

EOT = "<|endoftext|>"
EOT_ID = 256

# ---------------------------------------------------------------------------
# my pre-tokenization pattern (explained in the report)
# gpt2 pattern cuts urdu words at the diacritics because combining marks (\p{M}) are
# not letters. so here:
#   ?[\p{L}\p{M}\u200c]+   a word = letters + combining marks + ZWNJ, one optional leading space
#   ?\p{N}+                numbers
#   ?[^\s\p{L}\p{M}\p{N}\u200c]+   punctuation / symbols / emoji (urdu full stop ۔ ، ؟ land here)
#   \s+(?!\S)|\s+          whitespace, same trick as gpt2 so the last space sticks to the next word
# the english contractions part is kept from gpt2.
# every character matches one of the branches, so nothing is ever dropped (needed for lossless).
# ---------------------------------------------------------------------------
PATTERN = (
    r"""'(?:s|t|re|ve|m|ll|d)"""
    r"""| ?[\p{L}\p{M}\u200c]+"""
    r"""| ?\p{N}+"""
    r"""| ?[^\s\p{L}\p{M}\p{N}\u200c]+"""
    r"""|\s+(?!\S)|\s+"""
)


def merge_pair(ids, a, b, new_id):
    """replace every (a, b) in ids with new_id, going left to right"""
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class _Item:
    """heap entry. heapq is a min-heap so i flip the comparison: biggest count first,
    and on a tie the greater pair (as tuple of bytes) first."""
    __slots__ = ("count", "key", "pair")

    def __init__(self, count, key, pair):
        self.count = count
        self.key = key
        self.pair = pair

    def __lt__(self, other):
        if self.count != other.count:
            return self.count > other.count
        return self.key > other.key


def iter_documents(path, max_bytes=None):
    """read train.txt style file: docs are separated by a line that is only <|endoftext|>.
    yields each doc as a string. max_bytes lets me read only a small sample."""
    buf = []
    read = 0
    with open(path, "r", encoding="utf-8", newline="") as f:
        for line in f:
            if line.strip() == EOT:
                if buf:
                    yield "".join(buf).rstrip("\n")
                buf = []
                if max_bytes is not None and read >= max_bytes:
                    return
                continue
            buf.append(line)
            read += len(line.encode("utf-8"))
    if buf:
        yield "".join(buf).rstrip("\n")


class BPETokenizer:
    def __init__(self, pattern=PATTERN):
        self.pattern = pattern
        self._compile()
        self._reset()

    def _compile(self):
        self.compiled = regex.compile(self.pattern)
        self.special_re = regex.compile("(" + regex.escape(EOT) + ")")

    def _reset(self):
        self.merges = []          # list of (a, b) in learned order
        self.merge_ranks = {}     # (a, b) -> new id (lower id = learned earlier)
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab[EOT_ID] = EOT.encode("utf-8")
        self.cache = {}           # word string -> token ids (used when encoding)

    # ------------------------------------------------------------------
    # pre-tokenization helpers
    # ------------------------------------------------------------------
    def _split_words(self, text):
        """words of a text, the special token is skipped (it never takes part in merges)"""
        for part in self.special_re.split(text):
            if part and part != EOT:
                yield from self.compiled.findall(part)

    def count_words(self, docs, show_progress=True):
        """count every distinct word once. returns Counter {word_bytes: frequency}"""
        str_counts = Counter()
        it = tqdm(docs, desc="counting words", unit="doc") if show_progress else docs
        for doc in it:
            for part in self.special_re.split(doc):
                if part and part != EOT:
                    # Counter.update on a list is done in C so this is fast
                    str_counts.update(self.compiled.findall(part))
        return Counter({w.encode("utf-8"): c for w, c in str_counts.items()})

    def _key(self, pair):
        return (self.vocab[pair[0]], self.vocab[pair[1]])

    def _add_merge(self, pair):
        new_id = 257 + len(self.merges)
        self.merges.append(pair)
        self.merge_ranks[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return new_id

    # ------------------------------------------------------------------
    # stage 1: reference version (slow, recounts every pair after every merge)
    # ------------------------------------------------------------------
    def train_reference(self, text, vocab_size, verbose=False):
        self._reset()
        words = [list(w.encode("utf-8")) for w in self._split_words(text)]
        for _ in range(vocab_size - 257):
            counts = Counter()
            for w in words:
                for p in zip(w, w[1:]):
                    counts[p] += 1
            if not counts:
                break
            # highest count, tie -> greater pair of bytes
            best = max(counts, key=lambda p: (counts[p], self._key(p)))
            new_id = self._add_merge(best)
            words = [merge_pair(w, best[0], best[1], new_id) for w in words]
            if verbose:
                print(f"merge {new_id}: {self.vocab[new_id]!r} count={counts[best]}")

    # ------------------------------------------------------------------
    # stage 2: fast version, with the 3 optimisations
    #   1. every distinct word is counted once, pairs are weighted by word frequency
    #   2. after a merge only the words that had the pair are touched (pair -> words index)
    #   3. (in encode) cache of already encoded words
    # on top of that i use a heap so i do not scan all pairs on every merge
    # ------------------------------------------------------------------
    def train_fast(self, word_counts, vocab_size, show_progress=True):
        self._reset()
        num_merges = vocab_size - 257
        words = [list(w) for w in word_counts.keys()]   # list(bytes) gives list of ints
        freqs = list(word_counts.values())

        pair_counts = defaultdict(int)
        pair_to_words = defaultdict(set)
        for idx, w in enumerate(words):
            f = freqs[idx]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                pair_to_words[p].add(idx)

        heap = [_Item(c, self._key(p), p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        bar = tqdm(range(num_merges), desc="training merges", disable=not show_progress)
        for _ in bar:
            # pop until i find an entry whose count is still correct
            best = None
            while heap:
                item = heapq.heappop(heap)
                cur = pair_counts.get(item.pair, 0)
                if cur <= 0:
                    continue                      # pair does not exist anymore
                if item.count == cur:
                    best = item.pair
                    break
                if item.count > cur:              # count went down since it was pushed, push again with real count
                    heapq.heappush(heap, _Item(cur, item.key, item.pair))
                # item.count < cur: a newer entry with the right count is already in the heap, drop this one
            if best is None:
                break                             # nothing left to merge

            a, b = best
            new_id = self._add_merge(best)

            changed = set()
            for idx in pair_to_words.pop(best):
                w = words[idx]
                new_w = merge_pair(w, a, b, new_id)
                if len(new_w) == len(w):
                    continue                      # index was stale, this word no longer has the pair
                f = freqs[idx]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                for p in zip(new_w, new_w[1:]):
                    pair_counts[p] += f
                    if p[0] == new_id or p[1] == new_id:
                        # only pairs that contain the new token are new; every other pair of this word
                        # was already indexed and its count can only have gone down (handled lazily)
                        pair_to_words[p].add(idx)
                        changed.add(p)
                words[idx] = new_w

            # only pairs with the new token can have gone up, push them (not every pair of every touched word)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, _Item(c, self._key(p), p))

    # ------------------------------------------------------------------
    # encode / decode
    # ------------------------------------------------------------------
    def _encode_word(self, word):
        ids = self.cache.get(word)
        if ids is not None:
            return ids
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for p in zip(ids, ids[1:]):
                r = self.merge_ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, p
            if best_pair is None:
                break
            ids = merge_pair(ids, best_pair[0], best_pair[1], best_rank)
        self.cache[word] = ids
        return ids

    def encode(self, text):
        out = []
        for part in self.special_re.split(text):
            if part == EOT:
                out.append(EOT_ID)
            elif part:
                for w in self.compiled.findall(part):
                    out.extend(self._encode_word(w))
        return out

    def decode(self, ids):
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # save / load (json, merges stored as id pairs in order)
    # ------------------------------------------------------------------
    def save(self, path):
        obj = {
            "pattern": self.pattern,
            "special_tokens": {EOT: EOT_ID},
            "num_merges": len(self.merges),
            "merges": [list(p) for p in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        tok = cls(obj["pattern"])
        for a, b in obj["merges"]:
            tok._add_merge((a, b))
        return tok

    @property
    def vocab_size(self):
        return 257 + len(self.merges)
