import json,os,re,math,random,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
import sys
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM
random.seed(0); np.random.seed(0)

sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}
D=SV.shape[1]
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-9)

seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
bi={}; tri={}; uni={}
def add_text(t):
    ws=[w for w in toks(t) if w in s2i]
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1:
            bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2:
            tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); add_text(o.get('text',''))
for t in seed['texts'][:12000]: add_text(str(t))

W=np.load(os.path.join(HERE,'world_model_local','world_model_grm_ctm_v1.npz'))['W'].astype(np.float32)
print("GRM-H ready (sequential, no chatbank). Type 'exit' to quit.")

def grm_ctx_vec(grm):
    flat=grm.ctxB.astype(np.float32).ravel(); v=np.zeros(D,dtype=np.float32); n=min(D,flat.size); v[:n]=flat[:n]; return l2(v)
def build_state(grm,nlm,last_vecs):
    ctx_mean=l2(np.mean(last_vecs[-4:],axis=0)) if last_vecs else np.zeros(D,dtype=np.float32)
    g=grm_ctx_vec(grm); thought=l2(nlm.state_vector())
    return l2(0.45*ctx_mean + 0.25*g + 0.30*thought)

def generate(prompt,max_new=20):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    last_vecs=[]; out=ws[:]
    for w in ws[-8:]:
        v=SV[s2i[w]]
        m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=grm_ctx_vec(grm); nlm.run(v, relation_vec=rel, steps=2)
        last_vecs.append(v); last_vecs=last_vecs[-8:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else '<s>'; prev1=out[-1]
        state=build_state(grm,nlm,last_vecs)
        pred=l2((state@W.T).reshape(1,-1)).ravel()
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+3.0*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.2*c
        if not cands:
            for w,c in sorted(uni.items(),key=lambda x:-x[1])[:300]: cands[w]=0.2*c
        scored=[]; maxc=max(cands.values()) if cands else 1.0
        for w,tc in list(cands.items())[:1200]:
            if w not in s2i: continue
            sim=float(np.dot(SV[s2i[w]],pred))
            s=0.72*sim + 0.28*(tc/maxc)
            if w==prev1: s-=0.8
            if len(out)>=3 and w==out[-2]: s-=0.5
            if w in out[-6:]: s-=0.25
            if w in ('.','?','!') and len(out) < len(ws)+2: s-=0.3
            scored.append((s,w))
        scored.sort(reverse=True)
        top=scored[:8]
        pick=top[0][1] if top else prev1
        if len(out)>=4 and pick==out[-2] and out[-1]==out[-3] and len(top)>1:
            pick=top[1][1]
        out.append(pick)
        if pick in s2i:
            v=SV[s2i[pick]]
            m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=grm_ctx_vec(grm); nlm.run(v, relation_vec=rel, steps=2)
            last_vecs.append(v); last_vecs=last_vecs[-8:]
        if pick in ('.','?','!') and len(out)>len(ws)+4: break
    return ' '.join(out[len(ws):]).strip() or '(no output)'

if __name__=='__main__':
    while True:
        try:
            p=input('YOU: ').strip()
        except EOFError:
            break
        if not p: continue
        if p.lower() in ('exit','quit'): break
        print('GRM-H:', generate(p))
