import json,os,sys,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

d=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
texts=[str(x) for x in d['texts']]; V=d['vectors'].astype(np.float32)
V=V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-9)
D=V.shape[1]; word2i={w.lower():i for i,w in enumerate(texts)}
rng=np.random.default_rng(123); HD=4096
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x)+1e-9; return x/n
word_hv={w:to_hv(V[i]) for w,i in word2i.items()}
role_prev=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_prev2=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_ctx=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]

# transitions: use 10k seed texts (full) + manifest supplement
bi={}; tri={}; uni={}
count=0
# primary: 10k seed texts
for t in [str(x) for x in seed['texts']]:
    ws=toks(t)
    if len(ws)<2: continue
    count+=1
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2: tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
# supplement: Q&A/chat corpus
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
if os.path.exists(qa):
    with open(qa,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            o=json.loads(line); ws=toks(o.get('text',''))
            if len(ws)<2: continue
            count+=1
            for i,w in enumerate(ws):
                uni[w]=uni.get(w,0)+1
                if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
                if i>=2: tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
# supplement: manifest
manifest=os.path.join(PRH,'v2','data','dataset_manifest.jsonl')
if os.path.exists(manifest):
    with open(manifest,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            o=json.loads(line); cat=o.get('category','')
            if cat not in ('sentence','conversation','reasoning'): continue
            ws=toks(o.get('text',''))
            if len(ws)<2: continue
            count+=1
            for i,w in enumerate(ws):
                uni[w]=uni.get(w,0)+1
                if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
                if i>=2: tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
            if count>=40000: break
print('transition lines', count, 'uni',len(uni),'bi',len(bi),'tri',len(tri))

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

def active_inference_pick(candidates, pred, qhv, seen, prev1):
    # candidates: list of (word, trans_score)
    if not candidates: return prev1, []
    maxc=max(c for _,c in candidates) or 1.0
    scored=[]
    for w,tc in candidates:
        if w not in word2i: continue
        ev=V[word2i[w]]
        # pragmatic value: match world-model prediction
        pred_err = 1.0 - float(np.dot(ev,pred))   # lower is better
        pragmatic = -pred_err
        # epistemic value proxy: prefer candidates that also align with context HV (reduce uncertainty)
        epistemic = hsim(word_hv[w], qhv)
        # habit/prior
        prior = tc/maxc
        rep = -0.35 if w in seen else 0.0
        if w==prev1: rep -= 0.5
        # active inference style: minimize expected free energy proxy => maximize (-pred_err + epistemic + prior + rep)
        efe = 0.45*pragmatic + 0.25*epistemic + 0.30*prior + rep
        scored.append((efe,w,pred_err,epistemic,prior))
    scored.sort(reverse=True)
    # sample-like: top-3 but deterministic pick best unless tie
    if not scored: return prev1, []
    return scored[0][1], scored[:5]

def generate(prompt,max_new=14):
    ws=[w for w in toks(prompt) if w in word2i] or ['hello']
    grm.reset_context(); nlm.reset()
    for w in ws[-6:]:
        v=V[word2i[w]]; m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(v, relation_vec=l2(rel), steps=2)
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else ''; prev1=out[-1]
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+2.5*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.0*c
        if not cands:
            for w,c in sorted(uni.items(), key=lambda x:-x[1])[:300]:
                if w in word2i: cands[w]=c
        # world model prediction
        ctx=l2(np.mean([V[word2i[w]] for w in out[-6:] if w in word2i],axis=0))
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(ctx, relation_vec=l2(rel), steps=4)
        thought=l2(nlm.state_vector())
        pred=l2(0.45*thought + 0.30*ctx + 0.25*l2(rel))
        pred_hv=to_hv(pred)
        hv_parts=[]
        if prev1 in word_hv: hv_parts.append(bind(role_prev,word_hv[prev1]))
        if prev2 in word_hv: hv_parts.append(bind(role_prev2,word_hv[prev2]))
        hv_parts.append(bind(role_ctx,pred_hv))
        qhv=bundle(hv_parts)
        cand_list=list(cands.items())[:600]
        pick,_=active_inference_pick(cand_list,pred,qhv,set(out[-10:]),prev1)
        out.append(pick)
        if pick in word2i:
            v=V[word2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

for p in ['hello how are you','what is 2 plus 2','the cat sat on','i feel happy because']:
    print('Q:',p)
    print('A:',generate(p))
    print()
