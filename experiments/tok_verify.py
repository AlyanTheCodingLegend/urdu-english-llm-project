"""Safety check: does grafting change how ENGLISH text is tokenized? (must be identical)"""
import json, sys, io, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, 'Assignment1_UrduBPE')
from bpe import BPETokenizer
from tokenizers import Tokenizer, pre_tokenizers, decoders
from tokenizers.models import BPE
QW_PATH = r"C:\Users\alyan\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\tokenizer.json"
def b2u():
    bs=list(range(ord('!'),ord('~')+1))+list(range(ord('\xa1'),ord('\xac')+1))+list(range(ord('\xae'),ord('\xff')+1))
    cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return {b:chr(c) for b,c in zip(bs,cs)}
B=b2u(); A=lambda r:''.join(B[x] for x in r)
def arb(r):
    try: t=r.decode('utf-8')
    except UnicodeDecodeError: return False
    return any('\u0600'<=c<='\u06FF' for c in t)
qw=json.load(open(QW_PATH,encoding='utf-8')); a1=BPETokenizer.load('Assignment1_UrduBPE/tokenizer.json')
base=Tokenizer.from_str(json.dumps(qw)); QPRE=base.pre_tokenizer; QPOST=base.post_processor
qv=dict(qw['model']['vocab']); qm=[tuple(s.split(' ')) for s in qw['model']['merges']]
def graft(limit):
    vocab=dict(qv); merges=list(qm); n=0
    for a,b in a1.merges:
        if n>=limit: break
        sa,sb=A(a1.vocab[a]),A(a1.vocab[b])
        if sa not in vocab or sb not in vocab or not arb(a1.vocab[a]+a1.vocab[b]): continue
        t=sa+sb
        if t in vocab: continue
        vocab[t]=len(vocab); merges.append((sa,sb)); n+=1
    tk=Tokenizer(BPE(vocab,merges,unk_token=None)); tk.pre_tokenizer=QPRE; tk.decoder=decoders.ByteLevel(); tk.post_processor=QPOST
    return tk,n
# english-ish probe text (mixed, code-switched, numbers, code)
EN = ("The quick brown fox jumps over the lazy dog. In 2026, machine learning models such as "
      "Qwen2.5-0.5B are trained on trillions of tokens. `def f(x): return x**2 + 1`  # code\n"
      "Email: alyan.memon@gmail.com  URL: https://huggingface.co/Qwen/Qwen2.5-0.5B  3.14159 1,250,000\n"
      "She said: \"it's done.\" Don't, couldn't, they'll. Unicode: café, naïve, 東京, 😀\n") * 20
for N in [5000, 10000, 40602]:
    tk,n = graft(N)
    b_ids = base.encode(EN).ids; g_ids = tk.encode(EN).ids
    print(f"graft={n:6d} vocab={len(qv)+n:7d} english identical={b_ids==g_ids} "
          f"len base={len(b_ids)} grafted={len(g_ids)} roundtrip={tk.decode(g_ids)==EN}")
    # mixed code-switch
    mix = "میں نے کل نیا laptop خریدا اور اس میں Python install کیا۔ I installed Python yesterday."
    print(f"          mixed roundtrip={tk.decode(tk.encode(mix).ids)==mix} tokens={len(tk.encode(mix).ids)}")
