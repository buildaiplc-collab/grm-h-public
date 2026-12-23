import json,os,re,math,random,numpy as np
from collections import deque
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
import sys
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

random.seed(0); np.random.seed(0); rng=np.random.default_rng(0)
sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}
D=SV.shape[1]
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-9)

# corpus / transitions
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
bi={}; tri={}; uni={}; seqs=[]
def add_text(t, source='seed'):
    ws=[w for w in toks(t) if w in s2i]
    if len(ws)<2: return
    seqs.append((ws,source))
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1:
            bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2:
            tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1

qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); add_text(o.get('text',''),'qa')
for t in seed['texts'][:12000]: add_text(str(t),'seed')
# extra synthetic/diverse prompts
for a in ['hello how are you','i am fine thank you','what is your name','what can you do','where is my book',
          'the cat sat on the mat','the dog ran to the door','i feel happy because today is good',
          'i feel sad because i lost my toy','can you help me with this problem','please tell me a story',
          'good morning how are you today','goodbye see you later']:
    add_text(a,'syn')
print('seqs',len(seqs),'uni',len(uni),'bi',len(bi),'tri',len(tri))

# build training samples using GRM+CTM state
# state vector = l2(0.45*mean_lastN + 0.25*grm_ctx + 0.30*ctm_thought)
def grm_ctx_vec(grm):
    flat=grm.ctxB.astype(np.float32).ravel()
    v=np.zeros(D,dtype=np.float32)
    n=min(D, flat.size)
    v[:n]=flat[:n]
    return l2(v)

def build_state(grm,nlm,last_vecs):
    ctx_mean=l2(np.mean(last_vecs[-4:],axis=0)) if last_vecs else np.zeros(D,dtype=np.float32)
    g=grm_ctx_vec(grm)
    thought=l2(nlm.state_vector())
    return l2(0.45*ctx_mean + 0.25*g + 0.30*thought), ctx_mean, g, thought

samples=[] # (state, target_vec, target_id, prev1, prev2)
for ws,src in seqs:
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    last_vecs=[]
    for i,w in enumerate(ws):
        v=SV[s2i[w]].astype(np.float32)
        # predict next from current state before seeing next
        if i>=1:
            state,_,_,_ = build_state(grm,nlm,last_vecs)
            tid=s2i[w]
            prev1=ws[i-1]; prev2=ws[i-2] if i>=2 else '<s>'
            samples.append((state.astype(np.float32), v.astype(np.float32), tid, prev1, prev2))
        # update state with current token
        m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=grm_ctx_vec(grm)
        nlm.run(v, relation_vec=rel, steps=2)
        last_vecs.append(v)
        if len(last_vecs)>8: last_vecs=last_vecs[-8:]

# add static transition experience if present (context already encoded; use as state proxy)
ste_path=os.path.join(HERE,'static_transition_experience','static_transition_experience.npz')
ste_n=0
if os.path.exists(ste_path):
    ste=np.load(ste_path,allow_pickle=True)
    ctxv=ste['ctx_vecs'].astype(np.float32); nxtv=ste['next_vecs'].astype(np.float32)
    ctxv=l2(ctxv); nxtv=l2(nxtv)
    nxt_ids=np.argmax(nxtv@SV.T,axis=1)
    for i in range(len(ctxv)):
        tid=int(nxt_ids[i])
        samples.append((ctxv[i],nxtv[i],tid,'<ste>','<ste>'))
    ste_n=len(ctxv)
print('ste samples',ste_n,'total samples',len(samples))

rng.shuffle(samples)
max_samples=80000
samples=samples[:max_samples]
X=np.stack([s[0] for s in samples]).astype(np.float32)
Y=np.stack([s[1] for s in samples]).astype(np.float32)
T=np.array([s[2] for s in samples],dtype=np.int32)
prev1=[s[3] for s in samples]; prev2=[s[4] for s in samples]
# train/eval split
split=int(len(X)*0.9)
Xtr,Ytr,Ttr=X[:split],Y[:split],T[:split]
Xev,Yev,Tev=X[split:],Y[split:],T[split:]
print('train',len(Xtr),'eval',len(Xev))

# init with ridge (closed-form)
lam=1.0
n0=min(10000,len(Xtr))
W=np.linalg.solve(Xtr[:n0].T@Xtr[:n0] + lam*np.eye(D,dtype=np.float32), Xtr[:n0].T@Ytr[:n0]).astype(np.float32)

def eval_metrics(W, Xq,Yq,Tq, name='eval'):
    P=l2(Xq@W.T)
    sim=float(np.mean(np.sum(P*Yq,axis=1)))
    sims=P@SV.T
    top1=np.argmax(sims,axis=1)
    acc1=float(np.mean(top1==Tq))
    # top5
    top5=np.argpartition(-sims,5,axis=1)[:,:5]
    acc5=float(np.mean([Tq[i] in top5[i] for i in range(len(Tq))]))
    # rank
    ranks=[]
    for i in range(min(500,len(Tq))):
        order=np.argsort(-sims[i]); r=int(np.where(order==Tq[i])[0][0]) if Tq[i] in order else len(order)
        ranks.append(r)
    mr=float(np.mean(ranks))
    print(f'{name}: acc@1={acc1:.4f} acc@5={acc5:.4f} mean_sim={sim:.4f} mean_rank~={mr:.1f}')
    return {'acc1':acc1,'acc5':acc5,'mean_sim':sim,'mean_rank':mr}

eval_metrics(W,Xev,Yev,Tev,'before')

# local reward/punish training with prediction error, hard negatives, replay
lr=0.01; batch=256; replay=deque(maxlen=20000)
for epoch in range(10):
    idx=rng.permutation(len(Xtr))
    for b in range(0,len(idx),batch):
        j=idx[b:b+batch]
        ctx=Xtr[j]; tgt=Ytr[j]; tt=Ttr[j]
        pred=l2(ctx@W.T)
        sim=np.sum(pred*tgt,axis=1) # (B,)
        err=tgt-pred
        # reward/punish by similarity / rank signal
        reward=np.where(sim>0.65,0.1, np.where(sim>0.35,0.5,1.0)).astype(np.float32)
        # hard negatives: highest-scoring wrong token
        sims_all=pred@SV.T
        sims_all[np.arange(len(j)),tt] = -999
        hard=np.argmax(sims_all,axis=1)
        hard_vec=SV[hard]
        # prediction error update + punish hard negative
        pos = (reward[:,None]*err)
        neg = (reward[:,None]*0.15*(pred-hard_vec))
        dW = pos.T@ctx - neg.T@ctx
        W = W + lr*dW/max(1,len(j))
        # weight decay / normalization
        W = 0.9997*W
        # replay add
        for k in range(min(len(j),32)):
            replay.append((ctx[k],tgt[k],tt[k]))
        # replay step
        if len(replay)>=512 and b%1024==0:
            rj=rng.choice(len(replay),size=128,replace=False)
            rc=np.stack([replay[k][0] for k in rj]); rt=np.stack([replay[k][1] for k in rj]); rtt=np.array([replay[k][2] for k in rj])
            rp=l2(rc@W.T); rs=np.sum(rp*rt,axis=1)
            rerr=rt-rp; rr=np.where(rs>0.65,0.1,1.0).astype(np.float32)
            rsims=rp@SV.T; rsims[np.arange(len(rj)),rtt]=-999; rh=np.argmax(rsims,axis=1)
            dW2=(rr[:,None]*rerr).T@rc - (rr[:,None]*0.1*(rp-SV[rh])).T@rc
            W = W + (lr*0.5)*dW2/len(rj)
            W = 0.9999*W
    # row-normalize occasionally
    W = l2(W) * np.linalg.norm(W,axis=1,keepdims=True).clip(0,2.0)
    if (epoch+1)%2==0 or epoch==0:
        eval_metrics(W,Xev,Yev,Tev,f'epoch {epoch+1}')

os.makedirs(os.path.join(HERE,'world_model_local'),exist_ok=True)
np.savez_compressed(os.path.join(HERE,'world_model_local','world_model_grm_ctm_v1.npz'), W=W.astype(np.float32), D=np.array([D]))
print('saved world_model_local/world_model_grm_ctm_v1.npz')

# constrained decoding / generation
def gen(prompt,max_new=14):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    last_vecs=[]; out=ws[:]
    # ingest prompt
    for w in ws[-8:]:
        v=SV[s2i[w]]
        m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=grm_ctx_vec(grm); nlm.run(v, relation_vec=rel, steps=2)
        last_vecs.append(v); last_vecs=last_vecs[-8:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else '<s>'; prev1=out[-1]
        state,ctx_mean,g,thought = build_state(grm,nlm,last_vecs)
        pred=l2((state@W.T).reshape(1,-1)).ravel()
        # constrained candidates
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+3.0*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.2*c
        # observed nexts from recent context token
        if not cands:
            for w,c in sorted(uni.items(),key=lambda x:-x[1])[:300]: cands[w]=0.2*c
        scored=[]; maxc=max(cands.values()) if cands else 1.0
        for w,tc in list(cands.items())[:1000]:
            if w not in s2i: continue
            sim=float(np.dot(SV[s2i[w]],pred))
            s=0.72*sim + 0.28*(tc/maxc)
            # repetition/loop penalties
            if w==prev1: s-=0.8
            if len(out)>=3 and w==out[-2]: s-=0.5
            if w in out[-6:]: s-=0.25
            # stop punctuation too early
            if w in ('.','?','!') and len(out) < len(ws)+2: s-=0.3
            scored.append((s,w))
        scored.sort(reverse=True)
        # top-k selection (deterministic pick best; keep top5 for debug potential)
        top=scored[:8]
        pick=top[0][1] if top else prev1
        # avoid exact 3-gram loop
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
        if len(out)>=len(ws)+max_new: break
    return ' '.join(out)

tests=["hello how are you","what is your name","what is 2 plus 2","the cat sat on","i feel happy because","what can you do","where is my book","tell me about a cat","good morning","thank you"]
for p in tests:
    print('Q:',p)
    print('A:',gen(p))
    print()
