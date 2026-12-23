import json,os,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}
D=SV.shape[1]
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-9)

# transitions for constrained decoding
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
pairs=[]; bi={}; tri={}; uni={}
def add_pairs_from_text(t):
    ws=[w for w in toks(t) if w in s2i]
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1:
            bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
            ctx = l2(0.5*SV[s2i[ws[i-1]]] + (0.3*SV[s2i[ws[i-2]]] if i>=2 else 0.0) + (0.2*SV[s2i[ws[i-3]]] if i>=3 else 0.0))
            tgt = SV[s2i[w]]
            pairs.append((ctx.ravel(),tgt,w,ws[i-1], ws[i-2] if i>=2 else '<s>'))
        if i>=2:
            tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); add_pairs_from_text(o.get('text',''))
for t in seed['texts'][:10000]: add_pairs_from_text(str(t))

# add static transition experience (offline SmolLM static transitions)
ste_path=os.path.join(HERE,'static_transition_experience','static_transition_experience.npz')
ste=np.load(ste_path,allow_pickle=True)
ctxv=ste['ctx_vecs'].astype(np.float32); nxtv=ste['next_vecs'].astype(np.float32)
ctxv=l2(ctxv); nxtv=l2(nxtv)
# map next vectors to nearest static token for candidate stats
nxt_sims=nxtv@SV.T
nxt_ids=np.argmax(nxt_sims,axis=1)
for i in range(len(ctxv)):
    w=stexts[int(nxt_ids[i])]
    uni[w]=uni.get(w,0)+1
    pairs.append((ctxv[i],nxtv[i],w,'<ste>','<ste>'))
print('ste pairs',len(ctxv),'total pairs before cap',len(pairs))

rng=np.random.default_rng(0); rng.shuffle(pairs)
pairs=pairs[:60000]
X=np.stack([p[0] for p in pairs]).astype(np.float32)
Y=np.stack([p[1] for p in pairs]).astype(np.float32)
words=[p[2] for p in pairs]
print('pairs',len(pairs),'uni',len(uni),'bi',len(bi),'tri',len(tri))

lam=1.0
n0=min(10000,len(X))
W=np.linalg.solve(X[:n0].T@X[:n0] + lam*np.eye(D,dtype=np.float32), X[:n0].T@Y[:n0]).astype(np.float32)

def eval_acc(W,n=2000):
    n=min(n,len(X))
    P=l2(X[:n]@W.T); sims=P@SV.T; pred=np.argmax(sims,axis=1)
    true=np.array([s2i.get(w,0) for w in words[:n]],dtype=np.int32)
    return float(np.mean(pred==true))
def eval_sim(W,n=2000):
    n=min(n,len(X)); P=l2(X[:n]@W.T); return float(np.mean(np.sum(P*Y[:n],axis=1)))
print('acc before', round(eval_acc(W,2000),4), 'sim', round(eval_sim(W,2000),4))

lr=0.03; batch=256
for epoch in range(12):
    idx=rng.permutation(len(X))
    for b in range(0,len(idx),batch):
        j=idx[b:b+batch]; ctx=X[j]; tgt=Y[j]
        pred=l2(ctx@W.T)
        sim=np.sum(pred*tgt,axis=1,keepdims=True)
        err=tgt - pred
        reward=np.where(sim>0.65,0.1,1.0).astype(np.float32)
        dW=(reward*err).T @ ctx
        W = W + lr*dW/max(1,len(j))
        W = 0.9995*W
    if (epoch+1)%2==0 or epoch==0:
        print('epoch',epoch+1,'acc',round(eval_acc(W,2000),4),'sim',round(eval_sim(W,2000),4))

os.makedirs(os.path.join(HERE,'world_model_local'),exist_ok=True)
np.savez_compressed(os.path.join(HERE,'world_model_local','world_model_reward_v3.npz'), W=W.astype(np.float32))
print('saved world_model_local/world_model_reward_v3.npz')

def gen(prompt,max_new=14):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else '<s>'; prev1=out[-1]
        ctx=l2((0.5*SV[s2i[prev1]] + 0.3*SV[s2i.get(prev2,s2i[prev1])] + 0.2*SV[s2i.get(out[-3],s2i[prev1])])).ravel() if prev1 in s2i else l2(np.mean([SV[s2i[w]] for w in out[-3:] if w in s2i],axis=0))
        pred=l2((ctx@W.T).reshape(1,-1)).ravel()
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+2.5*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.0*c
        if not cands:
            for w,c in sorted(uni.items(),key=lambda x:-x[1])[:200]: cands[w]=c
        scored=[]; maxc=max(cands.values()) if cands else 1.0
        for w,tc in list(cands.items())[:800]:
            if w not in s2i: continue
            sim=float(np.dot(SV[s2i[w]],pred))
            s=0.75*sim + 0.25*(tc/maxc)
            if w==prev1: s-=0.6
            if w in out[-6:]: s-=0.2
            if len(out)>1 and w in ('.','?','!') and len(out)<len(ws)+2: s-=0.2
            scored.append((s,w))
        scored.sort(reverse=True)
        # small top-k sampling among best to reduce loops
        top=scored[:5]
        pick=top[0][1] if top else prev1
        out.append(pick)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

for p in ['hello how are you','what is 2 plus 2','the cat sat on','i feel happy because','what can you do','where is my book']:
    print('Q:',p)
    print('A:',gen(p))
    print()
