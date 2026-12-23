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
role_next=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]

# build transitions + stronger world model (CTM/GRM predicted next embedding, no KNN)
bi={}; tri={}; uni={}
ctx_pairs=[]; next_pairs=[]
count=0
def ingest(ws):
    global count
    ws=[w for w in ws if w in word2i or w.isdigit() or w in ('+','-','*','/','=')]
    if len(ws)<2: return
    count+=1
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1:
            bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2:
            tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
        # collect context->next embedding pairs for world model (use more embeddings)
        if i>=1 and ws[i-1] in word2i and w in word2i:
            if i>=2 and ws[i-2] in word2i:
                c=l2(0.6*V[word2i[ws[i-1]]] + 0.4*V[word2i[ws[i-2]]])
            else:
                c=V[word2i[ws[i-1]]]
            ctx_pairs.append(c); next_pairs.append(V[word2i[w]])

for t in [str(x) for x in seed['texts']]:
    ingest(toks(t))
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
if os.path.exists(qa):
    for line in open(qa,'r',encoding='utf-8'):
        line=line.strip();
        if not line: continue
        ingest(toks(json.loads(line).get('text','')))
manifest=os.path.join(PRH,'v2','data','dataset_manifest.jsonl')
if os.path.exists(manifest):
    n=0
    for line in open(manifest,'r',encoding='utf-8'):
        line=line.strip()
        if not line: continue
        o=json.loads(line); cat=o.get('category','')
        if cat not in ('sentence','conversation','reasoning'): continue
        ingest(toks(o.get('text',''))); n+=1
        if n>=30000: break

# fit linear world model W: next ~= W @ ctx  (closed-form ridge, no backprop)
MAXP=30000
if len(ctx_pairs)>MAXP:
    idx=np.random.default_rng(0).choice(len(ctx_pairs), MAXP, replace=False)
    X=np.stack([ctx_pairs[i] for i in idx]).astype(np.float32)
    Y=np.stack([next_pairs[i] for i in idx]).astype(np.float32)
else:
    X=np.stack(ctx_pairs).astype(np.float32); Y=np.stack(next_pairs).astype(np.float32)
lam=1.0
XtX=X.T@X + lam*np.eye(D,dtype=np.float32)
XtY=X.T@Y
W = np.linalg.solve(XtX, XtY).astype(np.float32)  # (D,D)
# Hebbian/associative online learning (local, no backprop)
W_hebb=np.zeros((D,D),dtype=np.float32)
eta_hebb=0.02
print('transition lines', count, 'uni',len(uni),'bi',len(bi),'tri',len(tri),'train_pairs',len(X))

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

def world_model_predict(out):
    # CTM/GRM-driven next-embedding prediction (no KNN)
    prev2=out[-2] if len(out)>=2 else ''; prev1=out[-1]
    # context embedding (more embeddings: prev2 + prev1)
    if prev1 in word2i and prev2 in word2i:
        ctx=l2(0.6*V[word2i[prev1]] + 0.4*V[word2i[prev2]])
    elif prev1 in word2i:
        ctx=V[word2i[prev1]]
    else:
        ctx=l2(np.mean([V[word2i[w]] for w in out[-6:] if w in word2i],axis=0))
    # GRM relational context
    rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
    rel=l2(rel)
    # CTM iterative thought/refinement
    nlm.run(ctx, relation_vec=rel, steps=6)
    thought=l2(nlm.state_vector())
    # linear world-model prediction + Hebbian associative memory (local learning)
    wm_pred=l2(W @ ctx + W_hebb @ ctx)
    # combine: CTM/GRM thought + world-model matrix prediction
    pred=l2(0.45*thought + 0.35*wm_pred + 0.20*ctx)
    pred_h=to_hv(pred)
    return pred, pred_h, ctx

def active_inference_pick(candidates, pred, pred_h, qhv, seen, prev1):
    if not candidates: return prev1
    maxc=max(c for _,c in candidates) or 1.0
    scored=[]
    for w,tc in candidates:
        if w not in word2i: continue
        ev=V[word2i[w]]
        pred_err = 1.0 - float(np.dot(ev,pred))
        pragmatic = -pred_err
        epistemic = 0.5*hsim(word_hv[w], qhv) + 0.5*hsim(word_hv[w], pred_h)
        prior = tc/maxc
        rep = -0.35 if w in seen else 0.0
        if w==prev1: rep -= 0.6
        # avoid immediate A B A loop
        efe = 0.40*pragmatic + 0.25*epistemic + 0.35*prior + rep
        scored.append((efe,w))
    scored.sort(reverse=True)
    return scored[0][1] if scored else prev1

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
        pred,pred_h,ctx_vec = world_model_predict(out)
        # context hv
        hv_parts=[]
        if prev1 in word_hv: hv_parts.append(bind(role_prev,word_hv[prev1]))
        if prev2 in word_hv: hv_parts.append(bind(role_prev2,word_hv[prev2]))
        hv_parts.append(bind(role_ctx,pred_h))
        qhv=bundle(hv_parts)
        pick=active_inference_pick(list(cands.items())[:700], pred, pred_h, qhv, set(out[-10:]), prev1)
        # Hebbian / prediction-error local learning (no backprop): update association context->observed next
        if pick in word2i:
            target=V[word2i[pick]]
            err = target - pred
            global W_hebb
            W_hebb = W_hebb + eta_hebb * np.outer(err.astype(np.float32), ctx_vec.astype(np.float32))
            # small decay to keep stable
            W_hebb *= 0.999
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
