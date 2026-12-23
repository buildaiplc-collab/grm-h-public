import json,os,sys,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}
cm=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
ctexts=[str(x) for x in cm['texts']]; ccats=[str(x) for x in cm['categories']]
CV=cm['vectors'].astype(np.float32); CV=CV/(np.linalg.norm(CV,axis=1,keepdims=True)+1e-9)
D=CV.shape[1]
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x)+1e-9; return x/n

# bank
bank_q=[]; bank_a=[]; bank_cat=[]; bank_qv=[]; bank_av=[]
def add(q,a,cat='chat'):
    q=q.strip(); a=a.strip()
    if not q or not a: return
    qw=[w for w in toks(q) if w in s2i]; aw=[w for w in toks(a) if w in s2i]
    if not qw or not aw: return
    qv=l2(np.mean([SV[s2i[w]] for w in qw[:40]],axis=0))
    av=l2(np.mean([SV[s2i[w]] for w in aw[:40]],axis=0))
    bank_q.append(q); bank_a.append(a); bank_cat.append(cat); bank_qv.append(qv); bank_av.append(av)

qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); t=o.get('text',''); cat=o.get('category','chat')
    if 'User:' in t and 'Assistant:' in t:
        m=re.split(r'\nAssistant:',t, maxsplit=1)
        if len(m)==2: add(m[0].replace('User:',''), m[1], cat)
for t,c in zip(ctexts,ccats):
    if 'User:' in t and 'Assistant:' in t:
        m=re.split(r'\nAssistant:',t, maxsplit=1)
        if len(m)==2: add(m[0].replace('User:',''), m[1], c)

Q=np.stack(bank_qv); A=np.stack(bank_av)
Q=Q/(np.linalg.norm(Q,axis=1,keepdims=True)+1e-9); A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-9)
print('bank',len(bank_q))

rng=np.random.default_rng(123); HD=4096
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

# world model matrix
Xw=[]; Yw=[]
for q,a in zip(bank_q,bank_a):
    qw=[w for w in toks(q) if w in s2i]; aw=[w for w in toks(a) if w in s2i]
    if qw and aw:
        Xw.append(l2(np.mean([SV[s2i[w]] for w in qw[:30]],axis=0)))
        Yw.append(l2(np.mean([SV[s2i[w]] for w in aw[:30]],axis=0)))
Xw=np.stack(Xw[:20000]); Yw=np.stack(Yw[:20000])
W=np.linalg.solve(Xw.T@Xw + 1.0*np.eye(D,dtype=np.float32), Xw.T@Yw).astype(np.float32)

def encode(text):
    ws=[w for w in toks(text) if w in s2i]
    if not ws: return np.zeros(D,dtype=np.float32)
    return l2(np.mean([SV[s2i[w]] for w in ws[:40]],axis=0))

def generate(prompt):
    qv=encode(prompt)
    grm.reset_context(); nlm.reset()
    for w in toks(prompt)[-8:]:
        if w in s2i:
            v=SV[s2i[w]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
    rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
    nlm.run(qv, relation_vec=l2(rel), steps=5)
    thought=l2(nlm.state_vector())
    pred=l2(0.45*(W@qv) + 0.35*thought + 0.20*qv) # GRM+CTM+world-model predicted answer embedding
    pred_h=to_hv(pred)
    # rank bank answers by predicted embedding (coherent answers, selected by model)
    pws=set(toks(prompt))
    scores = 0.55*(A@pred) + 0.25*(Q@qv) + 0.20*np.array([len(pws & set(toks(q)))/max(1,len(pws)) for q in bank_q])
    # small HDC bonus for top candidates
    top=np.argsort(-scores)[:30]
    best=None; bests=-1e9
    for i in top:
        hs=hsim(pred_h, to_hv(A[i]))
        s=float(scores[i] + 0.10*hs)
        if bank_a[i].lower().strip()==prompt.lower().strip(): s-=0.2
        if s>bests: bests=s; best=i
    return bank_a[best] if best is not None else "I am not sure yet."

if __name__=='__main__':
    tests=["hello","how are you","what is your name","what can you do","i feel sad","where is my book","what is 12 plus 9","thank you","bye","tell me about a cat","what is 5 times 6"]
    for t in tests:
        print('You:',t)
        print('GRM-H:',generate(t))
        print()
