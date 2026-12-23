import numpy as np, os, sys, random
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
from grm2_core import GRM2DeltaState, NRTv2, l2

random.seed(0); np.random.seed(0)

ste=np.load(os.path.join(HERE,'static_transition_experience','static_transition_experience.npz'),allow_pickle=True)
ctx=ste['ctx_vecs'].astype(np.float32)
nxt=ste['next_vecs'].astype(np.float32)
next_ids=ste['next_ids'].astype(np.int32)
next_text=np.array([str(x) for x in ste['next_text']])
ctx_text=np.array([str(x) for x in ste['ctx_text']])

# normalize
ctx = ctx/(np.linalg.norm(ctx,axis=1,keepdims=True)+1e-9)
nxt = nxt/(np.linalg.norm(nxt,axis=1,keepdims=True)+1e-9)

# load token map for decoding/generation
sm=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
tok_text=np.array([str(x) for x in sm['texts']])
tok_vec=sm['vectors'].astype(np.float32)
tok_vec=tok_vec/(np.linalg.norm(tok_vec,axis=1,keepdims=True)+1e-9)
tok_id=sm['token_ids'].astype(np.int32)
id2row={int(t):i for i,t in enumerate(tok_id)}
text2row={}
for i,t in enumerate(tok_text):
    tl=t.lower()
    if tl not in text2row: text2row[tl]=i

# split
N=len(ctx)
idx=np.arange(N); np.random.default_rng(0).shuffle(idx)
split=int(N*0.8)
tr=idx[:split]; ev=idx[split:]
print('train',len(tr),'eval',len(ev))

# baseline: nearest ctx in train -> its next
train_ctx=ctx[tr]; train_nxt=nxt[tr]; train_nid=next_ids[tr]
# precompute for eval (small)
def eval_baseline():
    sims = ctx[ev] @ train_ctx.T
    nn = np.argmax(sims,axis=1)
    pred = train_nxt[nn]
    cos=float(np.mean(np.sum(pred*nxt[ev],axis=1)))
    # token acc via nearest token in full map
    # map pred vec to nearest token text/id
    pred_tok = np.argmax(pred @ tok_vec.T, axis=1)
    true_tok = []
    for tid in next_ids[ev]:
        true_tok.append(id2row.get(int(tid), -1))
    true_tok=np.array(true_tok)
    acc1=float(np.mean((pred_tok==true_tok) & (true_tok>=0)))
    # acc@5
    top5=np.argpartition(-(pred@tok_vec.T),5,axis=1)[:,:5]
    acc5=float(np.mean([true_tok[i] in top5[i] for i in range(len(ev)) if true_tok[i]>=0]))
    # rank
    full = pred @ tok_vec.T
    ranks=[]
    for i in range(len(ev)):
        tt=true_tok[i]
        if tt<0: continue
        ranks.append(int(np.sum(full[i] > full[i,tt]))+1)
    return {'acc1':acc1,'acc5':acc5,'cos':cos,'mean_rank':float(np.mean(ranks))}

print('baseline_nn', eval_baseline())

# GRM2 + adelic selector
class GRM2TextSelector:
    def __init__(self, dim=128, p=7, K=4):
        self.dim=dim; self.p=p; self.K=K
        self.state=GRM2DeltaState(d_k=32,d_v=32,alpha=0.98,beta=0.85)
        self.nrt=NRTv2(key_dim=128,max_records=20000)
        self.mem={} # prefix -> list of (ctx,target,next_id)
    def pfx(self,x):
        e,_=l2(x); chunks=np.array_split(e,self.K)
        return tuple(int(np.clip(round((np.tanh(float(np.mean(c)))*0.5+0.5)*(self.p-1)),0,self.p-1)) for c in chunks)
    def reset(self): self.state.reset()
    def observe(self, cvec, tvec, tid):
        c,_=l2(cvec); t,_=l2(tvec)
        # GRM2 surprise
        pred=self.state.S @ self.state._k(c)
        pred,_=l2(pred); tv=self.state._v(t)
        e=float(np.linalg.norm(tv-pred[:len(tv)])/(np.linalg.norm(tv)+1e-9))
        # adaptive ticks (Stage 6)
        ticks=1+int(min(3,max(0,(e-0.2)*3)))
        ctxm=pred
        for _ in range(ticks): ctxm,_=l2(0.7*ctxm + 0.3*tv[:len(ctxm)])
        # adelic mixed context
        g=self.state.state_vector(out_dim=self.dim)
        mix=np.zeros(self.dim,dtype=np.float32); n=min(self.dim,len(c),len(g),len(ctxm))
        mix[:n]=0.55*c[:n]+0.20*g[:n]+0.25*ctxm[:n]
        mix,_=l2(mix)
        k=self.pfx(mix)
        # task surprise from existing mem
        predv,_,_ = self._predict_mix(mix,k)
        sim = float(np.dot(predv,t)) if predv is not None else -1.0
        surprise=max(0.0,1.0-sim)
        if surprise>0.1 or e>0.15 or predv is None:
            self.mem.setdefault(k,[]).append((mix.copy(),t.copy(),int(tid)))
            if len(self.mem[k])>400: self.mem[k]=self.mem[k][-250:]
            self.nrt.write_if_surprising(mix, {'target':t.copy(),'tid':int(tid),'prefix':list(k)}, surprise=max(surprise,e), theta_w=0.15,
                links={'prefix':str(k)}, stats={'sim':sim,'e':e})
        # commit delta rule key->value
        self.state.update_kv(self.state._k(c), self.state._v(t))
    def _predict_mix(self, mix, k):
        cands=[]
        pk=k if k in self.mem else (min(self.mem.keys(), key=lambda mk: sum(abs(a-b) for a,b in zip(mk,k))) if self.mem else None)
        if pk is not None:
            for cctx,tv,tid in self.mem.get(pk,[])[-250:]:
                cands.append((tv, float(np.dot(cctx,mix)), tid))
        for rec,score in self.nrt.ann(mix,k=8):
            tv=rec['payload'].get('target')
            tid=rec['payload'].get('tid',-1)
            if tv is not None: cands.append((np.asarray(tv,dtype=np.float32), float(score), int(tid)))
        if not cands: return None,k,cands
        # Stage 5 coarse->fine: real cosine primary
        best=None; bs=-1e9
        for tv,score,tid in cands:
            t,_=l2(tv); s=0.75*float(np.dot(t,mix[:len(t)])) + 0.25*score
            if s>bs: bs=s; best=(t,tid)
        return (best[0], best[1], cands) if best else (None,k,cands)
    def predict(self, cvec):
        c,_=l2(cvec)
        pred=self.state.S @ self.state._k(c)
        pred,_=l2(pred); g=self.state.state_vector(out_dim=self.dim)
        mix=np.zeros(self.dim,dtype=np.float32); n=min(self.dim,len(c),len(g),len(pred))
        mix[:n]=0.55*c[:n]+0.20*g[:n]+0.25*pred[:n]
        mix,_=l2(mix)
        k=self.pfx(mix)
        pv,tid,cands=self._predict_mix(mix,k)
        return pv, tid, k, mix

model=GRM2TextSelector(dim=128,p=7,K=4)
# train passes
for epoch in range(3):
    order=tr.copy(); np.random.default_rng(epoch).shuffle(order)
    for i in order:
        model.observe(ctx[i], nxt[i], int(next_ids[i]))
    print('epoch',epoch+1,'nrt',len(model.nrt.records),'branches',len(model.mem))

# eval
preds=[]; true_rows=[]; cos=[]; acc1=0; acc5=0; ranks=[]
# reset state for sequential-ish eval? No, just per-sample prediction without commit
# use a fresh model state carry not needed; predict uses current state
# but we should not mutate state during eval
import copy
# evaluate by direct predict (no commit)
for j in ev:
    pv,tid,k,mix = model.predict(ctx[j])
    if pv is None:
        preds.append(None); continue
    # decode to token
    scores=pv @ tok_vec.T
    top1=int(np.argmax(scores))
    tt=id2row.get(int(next_ids[j]), -1)
    if tt>=0:
        acc1 += int(top1==tt)
        top5=np.argpartition(-scores,5)[:5]
        acc5 += int(tt in top5)
        ranks.append(int(np.sum(scores>scores[tt]))+1)
    cos.append(float(np.dot(pv, nxt[j])))

nvalid=len(ranks)
print('grm2_adelic_text eval:', {'acc1':acc1/max(1,nvalid), 'acc5':acc5/max(1,nvalid), 'cos':float(np.mean(cos)), 'mean_rank':float(np.mean(ranks))})

# text generation demo
print('\n--- generation demo ---')
# seed by using context vectors from examples
seeds = [
    'the cat',
    'i am',
    'hello how',
    'what is',
]

for seed in seeds:
    # build seed context from token vectors
    words=seed.lower().split()
    vecs=[]
    for w in words:
        r=text2row.get(w)
        if r is not None: vecs.append(tok_vec[r])
    if not vecs: 
        print(seed,'-> (no seed vec)')
        continue
    cvec=np.mean(vecs,axis=0).astype(np.float32); cvec,_=l2(cvec)
    out=words[:]
    local_state=GRM2DeltaState(d_k=32,d_v=32,alpha=0.98,beta=0.85)
    # warm local state with seed
    for v in vecs:
        local_state.update_kv(local_state._k(v), local_state._v(v))
    seen=set(out)
    for step in range(12):
        # build context
        pred=local_state.S @ local_state._k(cvec)
        pred,_=l2(pred); g=local_state.state_vector(out_dim=128)
        mix=np.zeros(128,dtype=np.float32); n=min(128,len(cvec),len(g),len(pred))
        mix[:n]=0.55*cvec[:n]+0.20*g[:n]+0.25*pred[:n]; mix,_=l2(mix)
        pv,tid,k,mx = model.predict(mix)
        if pv is None:
            # fallback nearest train
            sims=mix.reshape(1,-1)@train_ctx.T; pv=train_nxt[int(np.argmax(sims))]
        scores=pv @ tok_vec.T
        # small repetition penalty
        for w in out[-4:]:
            r=text2row.get(w.lower())
            if r is not None: scores[r]-=0.15
        # pick top candidate that is printable
        top=np.argsort(-scores)[:30]
        pick=None
        for ti in top:
            w=tok_text[ti].strip()
            if not w: continue
            if len(w)>20: continue
            if w.lower() in ('<s>','</s>','<unk>'): continue
            # avoid immediate repeat
            if out and w.lower()==out[-1].lower(): continue
            pick=w; pick_vec=tok_vec[ti]; break
        if pick is None: pick=tok_text[top[0]]; pick_vec=tok_vec[top[0]]
        out.append(pick)
        # update local context
        cvec,_=l2(0.6*cvec + 0.4*pick_vec)
        local_state.update_kv(local_state._k(pick_vec), local_state._v(pick_vec))
        if pick in ('.','!','?'): break
    print(seed,'->',' '.join(out))
