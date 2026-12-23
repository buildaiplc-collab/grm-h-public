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

# build pairs
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
pairs=[]
def add_pairs_from_text(t):
    ws=[w for w in toks(t) if w in s2i]
    for i in range(1,len(ws)):
        ctx = l2(0.6*SV[s2i[ws[i-1]]] + (0.4*SV[s2i[ws[i-2]]] if i>=2 else 0.0))
        tgt = SV[s2i[ws[i]]]
        pairs.append((ctx.ravel(),tgt,ws[i]))
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); add_pairs_from_text(o.get('text',''))
for t in seed['texts'][:5000]: add_pairs_from_text(str(t))
rng=np.random.default_rng(0); rng.shuffle(pairs)
pairs=pairs[:20000]
X=np.stack([p[0] for p in pairs]).astype(np.float32)
Y=np.stack([p[1] for p in pairs]).astype(np.float32)
words=[p[2] for p in pairs]
print('pairs',len(pairs))

# init world model
lam=1.0
W=np.linalg.solve(X[:5000].T@X[:5000] + lam*np.eye(D,dtype=np.float32), X[:5000].T@Y[:5000]).astype(np.float32)

def eval_acc(W,n=1000):
    P=l2(X[:n]@W.T)
    sims=P@SV.T
    pred=np.argmax(sims,axis=1)
    true=np.array([s2i[w] for w in words[:n]],dtype=np.int32)
    return float(np.mean(pred==true))

print('acc before', round(eval_acc(W,1000),4))

# batched reward/punish using prediction error (local learning, no backprop)
lr=0.05
batch=256
for epoch in range(5):
    idx=rng.permutation(len(X))
    for b in range(0,len(idx),batch):
        j=idx[b:b+batch]
        ctx=X[j]; tgt=Y[j]
        pred=l2(ctx@W.T)
        # similarity/correctness
        sim=np.sum(pred*tgt,axis=1,keepdims=True) # cosine-like
        # prediction error
        err=tgt - pred
        # reward/punish: if close, smaller update; if wrong, stronger correction
        reward = np.where(sim>0.6, 0.2, 1.0).astype(np.float32)  # punish/learn more when wrong
        # local delta update (batched)
        dW = (reward*err).T @ ctx
        W = W + lr * dW / max(1,len(j))
        # stabilize
        W = 0.999*W
    print('epoch',epoch+1,'acc',round(eval_acc(W,1000),4),'mean_sim',round(float(np.mean(np.sum(l2(X[:1000]@W.T)*Y[:1000],axis=1))),4))

os.makedirs(os.path.join(HERE,'world_model_local'),exist_ok=True)
np.savez_compressed(os.path.join(HERE,'world_model_local','world_model_reward.npz'), W=W.astype(np.float32))
print('saved world_model_local/world_model_reward.npz')

# generation test
def gen(prompt,max_new=12):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else out[-1]; prev1=out[-1]
        ctx=l2((0.6*SV[s2i[prev1]] + 0.4*SV[s2i.get(prev2,s2i[prev1])])).ravel()
        pred=l2((ctx@W.T).reshape(1,-1)).ravel()
        sims=SV@pred
        for w in out[-6:]:
            if w in s2i: sims[s2i[w]] -= 0.10
        if prev1 in s2i: sims[s2i[prev1]] -= 0.20
        j=int(np.argmax(sims)); pick=stexts[j]
        out.append(pick)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

for p in ['hello how are you','what is 2 plus 2','the cat sat on','i feel happy because']:
    print('Q:',p)
    print('A:',gen(p))
    print()
