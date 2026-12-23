import json,os,sys,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

d=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
texts=[str(x).lower() for x in d['texts']]; V=d['vectors'].astype(np.float32)
V=V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-9)
D=V.shape[1]; word2i={w:i for i,w in enumerate(texts)}
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x)+1e-9; return x/n

# transitions/candidates
bi={}; tri={}; uni={}
for t in [str(x) for x in seed['texts']]:
    ws=toks(t)
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2: tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

# vocab matrix for decode
vocab=[w for w in uni.keys() if w in word2i]
Wmat=np.stack([V[word2i[w]] for w in vocab])

def generate(prompt,max_new=12):
    ws=[w for w in toks(prompt) if w in word2i] or ['hello']
    grm.reset_context(); nlm.reset()
    for w in ws[-6:]:
        v=V[word2i[w]]; m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(v, relation_vec=l2(rel), steps=3)
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else ''; prev1=out[-1]
        # GRM world-model embedding prediction (GRM+CTM only)
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        ctx=l2(np.mean([V[word2i[w]] for w in out[-4:] if w in word2i],axis=0))
        nlm.run(ctx, relation_vec=l2(rel), steps=5)
        thought=l2(nlm.state_vector())
        pred=l2(0.55*thought + 0.45*l2(rel))  # GRM+CTM prediction
        # decode to nearest candidates constrained by transitions
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+2.5*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.0*c
        if not cands:
            sims=Wmat@pred; idx=np.argsort(-sims)[:50]
            for i in idx: cands[vocab[i]]=float(sims[i])
        scored=[]
        maxc=max(cands.values()) if cands else 1.0
        for w,tc in list(cands.items())[:600]:
            if w not in word2i: continue
            s = 0.70*float(np.dot(V[word2i[w]],pred)) + 0.30*(tc/maxc)
            if w==prev1: s-=0.5
            if w in out[-6:]: s-=0.2
            scored.append((s,w))
        scored.sort(reverse=True)
        pick=scored[0][1] if scored else prev1
        out.append(pick)
        if pick in word2i:
            v=V[word2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

for p in ['hello how are you','what is 2 plus 2','the cat sat on','i feel happy because','what can you do']:
    print('Q:',p)
    print('A:',generate(p))
    print()
