"""How many A1 urdu merges should we actually graft onto Qwen? sweep N."""
import json, sys, io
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
B= b2u(); A=lambda r:''.join(B[x] for x in r)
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
        if sa not in vocab or sb not in vocab: continue
        if not arb(a1.vocab[a]+a1.vocab[b]): continue
        t=sa+sb
        if t in vocab: continue
        vocab[t]=len(vocab); merges.append((sa,sb)); n+=1
    tk=Tokenizer(BPE(vocab,merges,unk_token=None)); tk.pre_tokenizer=QPRE; tk.decoder=decoders.ByteLevel(); tk.post_processor=QPOST
    return tk,n,len(vocab)

texts=json.load(open('Assignment1_UrduBPE/hand_inputs.json',encoding='utf-8'))
urdu=("پاکستان کے وزیراعظم نے کہا کہ معاشی صورتحال بہتر ہو رہی ہے۔ حکومت نے نئی پالیسی کا اعلان کیا جس میں "
      "ٹیکس میں کمی شامل ہے۔ جمہوریت اور پارلیمان کا احترام ضروری ہے، کیونکہ یہ ملک کا بنیادی ستون ہے۔"
      "پاکستان کی معیشت میں زراعت کا حصہ تقریباً بیس فیصد ہے اور یہ ملک کھیتوں اور Industrial donوں پر مبنی ہے۔")
cases=[v for k,v in texts.items() if k!='roman_urdu']+[urdu]
en="The quick brown fox jumps over the lazy dog. Machine learning is transforming natural language processing and research."
print(f"{'graft N':>8s} {'vocab':>7s} {'urdu tok/char':>14s} {'eng tok/char':>13s} {'new emb params':>15s}")
for N in [0, 2000, 5000, 10000, 20000, 40602]:
    tk,n,vsz=graft(N)
    u=sum(len(tk.encode(t).ids) for t in cases)/sum(len(t) for t in cases)
    e=len(tk.encode(en).ids)/len(en)
    print(f"{n:8d} {vsz:7d} {u:14.3f} {e:13.3f} {(vsz-151643)*896/1e6:12.1f}M")
