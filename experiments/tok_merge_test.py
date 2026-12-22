"""Feasibility: fold the Assignment-1 Urdu BPE into Qwen2.5's tokenizer."""
import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, 'Assignment1_UrduBPE')
from bpe import BPETokenizer
from tokenizers import Tokenizer, Regex, pre_tokenizers, decoders
from tokenizers.models import BPE

QW_PATH = r"C:\Users\alyan\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\tokenizer.json"
A1_PATH = "Assignment1_UrduBPE/tokenizer.json"

def byte_to_unicode():
    bs = list(range(ord('!'), ord('~')+1)) + list(range(ord('\xa1'), ord('\xac')+1)) + list(range(ord('\xae'), ord('\xff')+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}
B2U = byte_to_unicode()
def to_alpha(raw: bytes) -> str: return ''.join(B2U[b] for b in raw)
def has_arabic(raw: bytes) -> bool:
    try: t = raw.decode('utf-8')
    except UnicodeDecodeError: return False
    return any('\u0600' <= c <= '\u06FF' or '\u0750' <= c <= '\u077F' for c in t)

qw = json.load(open(QW_PATH, encoding='utf-8'))
a1 = BPETokenizer.load(A1_PATH)
qvocab = dict(qw['model']['vocab'])
qmerges = [tuple(s.split(' ')) for s in qw['model']['merges']]

# walk a1 merges IN ORDER; only add when both components already exist (qwen or previously added)
new_vocab, new_merges = dict(qvocab), list(qmerges)
added = skipped_no_comp = dup = 0
for a, b in a1.merges:
    sa, sb = to_alpha(a1.vocab[a]), to_alpha(a1.vocab[b])
    if sa not in new_vocab or sb not in new_vocab:
        skipped_no_comp += 1; continue          # a non-urdu ancestor was skipped
    tok = sa + sb
    if tok in new_vocab: dup += 1; continue
    if not has_arabic(a1.vocab[a] + a1.vocab[b]): continue
    new_vocab[tok] = len(new_vocab); new_merges.append((sa, sb)); added += 1
print(f"qwen vocab={len(qvocab)} merges={len(qmerges)} | a1 vocab={a1.vocab_size} merges={len(a1.merges)}")
print(f"added={added} dup={dup} skipped_missing_component={skipped_no_comp} -> new vocab={len(new_vocab)}")

def build(merges, vocab, pattern=None):
    tk = Tokenizer(BPE(vocab, merges, unk_token=None))
    tk.pre_tokenizer = (pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), behavior='isolated', invert=False),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)]) if pattern
                        else QW_PRETOKENIZER)
    tk.decoder = decoders.ByteLevel(); tk.post_processor = QW_POSTPROCESSOR
    return tk

A1_PATTERN = json.load(open(A1_PATH, encoding='utf-8'))['pattern']
tk_qwen  = Tokenizer.from_str(json.dumps(qw))
QW_PRETOKENIZER = tk_qwen.pre_tokenizer
QW_POSTPROCESSOR = tk_qwen.post_processor
tk_merge = build(new_merges, new_vocab, None)
tk_a1pre = build(new_merges, new_vocab, A1_PATTERN)

texts = json.load(open('Assignment1_UrduBPE/hand_inputs.json', encoding='utf-8'))
urdu = ("پاکستان کے وزیراعظم نے کہا کہ معاشی صورتحال بہتر ہو رہی ہے۔ حکومت نے نئی پالیسی کا اعلان "
        "کیا جس میں ٹیکس میں کمی شامل ہے۔ جمہوریت اور پارلیمان کا احترام ضروری ہے۔")
cases = list(texts.items()) + [("urdu_para", urdu)]
print(f"\n{'case':20s} {'chars':>6s} {'qwen':>6s} {'merge':>6s} {'a1pre':>6s} | tok/char q m a1")
for k, v in cases:
    n = len(v); r = [len(t.encode(v).ids) for t in (tk_qwen, tk_merge, tk_a1pre)]
    print(f"{k:20s} {n:6d} {r[0]:6d} {r[1]:6d} {r[2]:6d} | {r[0]/n:5.2f} {r[1]/n:5.2f} {r[2]/n:5.2f}")
for name, tk in [("qwen", tk_qwen), ("merge", tk_merge), ("a1pre", tk_a1pre)]:
    bad = [l for l, t in cases if tk.decode(tk.encode(t).ids) != t]
    print(f"roundtrip {'OK  ' if not bad else 'FAIL'} {name}" + (f" bad={bad}" if bad else ""))
en = "The quick brown fox jumps over the lazy dog. Machine learning is transforming natural language processing."
print("english tok/char:", [round(len(t.encode(en).ids)/len(en), 3) for t in (tk_qwen, tk_merge, tk_a1pre)])
print("english roundtrip:", all(t.decode(t.encode(en).ids) == en for t in (tk_qwen, tk_merge, tk_a1pre)))
