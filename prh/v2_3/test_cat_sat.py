import json,os,sys,hashlib,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); V2=os.path.join(os.path.dirname(HERE),'v2'); V22=os.path.join(os.path.dirname(HERE),'v2_2')
for p in (V2,V22,HERE): sys.path.insert(0,p)
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM
def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
d=np.load(os.path.join(HERE,'natural_hybrid_map','natural_hybrid_map.npz'),allow_pickle=True)
texts=[str(x) for x in d['texts']]; cats=[str(x) for x in d['categories']]
V=l2(d['vectors'].astype(np.float32))
idx={t:i for i,t in enumerate(texts)}
D=V.shape[1]
grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
nat_idx=np.array([i for i,(t,c) in enumerate(zip(texts,cats)) if 1<len(t)<=40 and t.replace(' ','').replace("'",'').replace('-','').isalpha()],dtype=np.int64)
nat=V[nat_idx]
def encode(text):
    if text in idx: return V[idx[text]].copy()
    h=hashlib.sha256(text.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(D).astype(np.float32))
def mat_sim(A,B):
    a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
def gen(prompt,max_new=12,mode='grm_ctm'):
    words=[w for w in prompt.lower().split() if w]; grm.reset_context(); nlm.reset()
    for w in words:
        v=encode(w); m,_=grm.matrices_from_vector(v); 
        if m: grm.update_context(m[0])
    out=list(words)
    for _ in range(max_new):
        ctx=l2(np.mean([encode(w) for w in out[-6:]],axis=0))
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(ctx, relation_vec=l2(rel), steps=4)
        thought=nlm.state_vector()
        q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
        sims=nat@q; top=np.argsort(-sims)[:80]; cand=nat_idx[top]
        ctm_s=V[cand]@l2(thought)
        grm_s=[]
        tm,_=grm.matrices_from_vector(thought); tm=tm[0] if tm else grm.ctxA
        for i in cand:
            m,_=grm.matrices_from_vector(V[i]); grm_s.append(0.6*mat_sim(m[0],grm.ctxB)+0.4*mat_sim(m[0],tm))
        grm_s=np.array(grm_s); sem=sims[top]
        def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
        if mode=='grm': score=0.6*nz(grm_s)+0.4*nz(sem)
        elif mode=='ctm': score=0.6*nz(ctm_s)+0.4*nz(sem)
        else: score=0.34*nz(grm_s)+0.33*nz(ctm_s)+0.33*nz(sem)
        recent=set(out[-10:]); last=out[-1]
        for j,i in enumerate(cand):
            tok=texts[i]
            if tok==last: score[j]-=2.0
            if tok in recent: score[j]-=0.6
            if len(out)>=2 and tok==out[-2]: score[j]-=1.0
            if ' ' not in tok: score[j]+=0.1
        if len(out)>=2:
            bad={(out[k],out[k+1]) for k in range(len(out)-1)}
            for j,i in enumerate(cand):
                if (last,texts[i]) in bad: score[j]-=1.2
        nxt=texts[cand[int(np.argmax(score))]]; out.append(nxt)
        v=encode(nxt); m,_=grm.matrices_from_vector(v); 
        if m: grm.update_context(m[0])
    return ' '.join(out)

for prompt in ['the cat sat on','cat sat on']:
    print('PROMPT:',prompt)
    for mode in ['grm','ctm','grm_ctm']:
        print(' ',mode,':',gen(prompt,max_new=12,mode=mode))
    print()
