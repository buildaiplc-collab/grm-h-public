import numpy as np, os, sys, random, hashlib
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
from adelic_nn import AdelicNeuralNet, AdelicEmbedding, l2

random.seed(0); np.random.seed(0)

ste=np.load(os.path.join(HERE,'static_transition_experience','static_transition_experience.npz'),allow_pickle=True)
ctx=ste['ctx_vecs'].astype(np.float32)
nxt=ste['next_vecs'].astype(np.float32)
next_ids=ste['next_ids'].astype(np.int32)
next_text=np.array([str(x) for x in ste['next_text']])
ctx_text=np.array([str(x) for x in ste['ctx_text']])
ctx = ctx/(np.linalg.norm(ctx,axis=1,keepdims=True)+1e-9)
nxt = nxt/(np.linalg.norm(nxt,axis=1,keepdims=True)+1e-9)

sm=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
tok_text=np.array([str(x) for x in sm['texts']])
tok_vec=sm['vectors'].astype(np.float32)
tok_vec=tok_vec/(np.linalg.norm(tok_vec,axis=1,keepdims=True)+1e-9)
tok_id=sm['token_ids'].astype(np.int32)
id2row={int(t):i for i,t in enumerate(tok_id)}
text2row={}
for i,t in enumerate(tok_text):
    tl=t.lower().strip()
    if tl and tl not in text2row: text2row[tl]=i

N=len(ctx)
idx=np.arange(N); np.random.default_rng(0).shuffle(idx)
split=int(N*0.8)
tr=idx[:split]; ev=idx[split:]
print('train',len(tr),'eval',len(ev))

# baseline nn
train_ctx=ctx[tr]; train_nxt=nxt[tr]
sims = ctx[ev] @ train_ctx.T
nn=np.argmax(sims,axis=1)
pred = train_nxt[nn]
cos_base=float(np.mean(np.sum(pred*nxt[ev],axis=1)))
print('baseline cosine', cos_base)

# Adelic neural net
# input real dim = 128 ctx vec ; p-adic source = hashed context id
emb=AdelicEmbedding(primes=(2,3,5,7,11), digits=10, char_m=4, include_real=True)
# build input as [ctx_vec] (real branch expects in_dim). We'll also pass p-adic source.
net=AdelicNeuralNet(in_dim=128, out_dim=128, primes=(2,3,5,7,11), digits=10, char_m=4, n_balls=64, ridge=5.0, seed=0)

# collect samples
for i in tr:
    # p-adic source: integer signature from context token/text
    src = int(abs(hash(str(ctx_text[i]) + '|' + str(int(next_ids[i])))) % (10**9))
    net.add_sample(ctx[i], src, nxt[i])
print('samples', len(net._X))
net.fit_ridge(max_samples=4000)
print('fit done')

# eval
cos=[]
for j in ev:
    src = int(abs(hash(str(ctx_text[j]) + '|eval')) % (10**9))
    y,_=net.predict(ctx[j], src)
    y=y/(np.linalg.norm(y)+1e-9)
    cos.append(float(np.dot(y, nxt[j])))
print('adelic_nn cosine', float(np.mean(cos)))

# a bit of local refinement
for epoch in range(2):
    order=tr.copy(); np.random.default_rng(epoch+10).shuffle(order)
    for c,i in enumerate(order[:1000]):
        src = int(abs(hash(str(ctx_text[i]) + '|' + str(int(next_ids[i])))) % (10**9))
        net.partial_fit_local(ctx[i], src, nxt[i], lr=0.01)
print('local refine done')
cos2=[]
for j in ev:
    src = int(abs(hash(str(ctx_text[j]) + '|eval')) % (10**9))
    y,_=net.predict(ctx[j], src)
    y=y/(np.linalg.norm(y)+1e-9)
    cos2.append(float(np.dot(y, nxt[j])))
print('adelic_nn cosine after local refine', float(np.mean(cos2)))

# generation
print('\n--- generation ---')
seeds=['the cat','i am','hello how','what is','the dog','can you']
for seed in seeds:
    words=seed.lower().split()
    vecs=[]
    for w in words:
        r=text2row.get(w)
        if r is not None: vecs.append(tok_vec[r])
    if not vecs:
        print(seed,'-> (no seed)')
        continue
    cvec=np.mean(vecs,axis=0).astype(np.float32); cvec,_=l2(cvec)
    out=words[:]
    for step in range(10):
        src=int(abs(hash(' '.join(out[-4:]))) % (10**9))
        y,_=net.predict(cvec, src)
        y=y/(np.linalg.norm(y)+1e-9)
        scores=y @ tok_vec.T
        for w in out[-4:]:
            r=text2row.get(w.lower())
            if r is not None: scores[r]-=0.12
        top=np.argsort(-scores)[:40]
        pick=None
        for ti in top:
            w=tok_text[ti].strip()
            if not w or len(w)>20: continue
            if w.lower() in ('<s>','</s>','<unk>','<pad>'): continue
            if out and w.lower()==out[-1].lower(): continue
            # skip obvious garbage tokens
            if any(ch.isdigit() for ch in w) and not w.isalpha(): continue
            pick=w; pick_vec=tok_vec[ti]; break
        if pick is None: pick=tok_text[top[0]]; pick_vec=tok_vec[top[0]]
        out.append(pick)
        cvec,_=l2(0.6*cvec+0.4*pick_vec)
        if pick in ('.','!','?'): break
    print(seed,'->',' '.join(out))
