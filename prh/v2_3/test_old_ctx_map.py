import json,os,sys,hashlib,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V22=os.path.join(PRH,'v2_2')
for p in (V2,V22,HERE): sys.path.insert(0,p)
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def mat_sim(A,B):
    a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# load OLD contextually-generated Platonic map (from previous SmolLM extraction)
map_path=os.path.join(PRH,'smollm_map','smollm_shared_map.npz')
d=np.load(map_path,allow_pickle=True)
texts=[str(x) for x in d['texts']]
kinds=[str(x) for x in d['kinds']]
# contextual map (selected in old config)
V=l2(d['continuous_ctx_128'].astype(np.float32))
# hybrid option from old maps: blend contextual + static projection to same dim
S=l2(d['continuous_static_256'].astype(np.float32))
# project static 256 -> 128 by PCA-like truncation via simple slice after renorm (quick) not ideal, but we can also just use ctx.
# Better hybrid: normalize and concat then PCA? small. We'll make a simple mixed map in 128 by fitting PCA on blended 960d originals.
ctx_raw=np.load(os.path.join(PRH,'data','smollm_contextual.npz'),allow_pickle=True)
st_raw=np.load(os.path.join(PRH,'data','smollm_static.npz'),allow_pickle=True)
C=l2(ctx_raw['vectors'].astype(np.float32)); Sraw=l2(st_raw['vectors'].astype(np.float32))
# hybrid in original 960d then PCA to 128 (contextual-heavy)
H=l2(0.7*C + 0.3*Sraw)
mu=H.mean(axis=0); X=H-mu
U,Sv,Vt=np.linalg.svd(X,full_matrices=False)
comp=Vt[:128]
H128=l2((X@comp.T).astype(np.float32))

def run(name, Vmap):
    idx={t:i for i,t in enumerate(texts)}; D=Vmap.shape[1]
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    # candidate words: prefer word-like units
    cand_idx=[i for i,t in enumerate(texts) if 1<=len(t)<=20 and t.replace(' ','').replace("'",'').replace('-','').isalpha()]
    cand_idx=np.array(cand_idx,dtype=np.int64); candV=Vmap[cand_idx]
    def enc(t):
        if t in idx: return Vmap[idx[t]].copy()
        h=hashlib.sha256(t.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(D).astype(np.float32))
    def gen(prompt,max_new=10,mode='grm_ctm'):
        words=[w for w in prompt.lower().split() if w]; grm.reset_context(); nlm.reset()
        for w in words:
            v=enc(w); m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
        out=list(words)
        for _ in range(max_new):
            ctx=l2(np.mean([enc(w) for w in out[-6:]],axis=0))
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(ctx, relation_vec=l2(rel), steps=4)
            thought=nlm.state_vector()
            q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
            sem=candV@q; ctm=candV@l2(thought)
            tm,_=grm.matrices_from_vector(thought); tm=tm[0] if tm else grm.ctxA
            grm_s=[]
            for i in cand_idx:
                m,_=grm.matrices_from_vector(Vmap[i]); grm_s.append(0.6*mat_sim(m[0],grm.ctxB)+0.4*mat_sim(m[0],tm))
            grm_s=np.array(grm_s,dtype=np.float32)
            def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
            if mode=='grm': score=0.6*nz(grm_s)+0.4*nz(sem)
            elif mode=='ctm': score=0.6*nz(ctm)+0.4*nz(sem)
            else: score=0.34*nz(grm_s)+0.33*nz(ctm)+0.33*nz(sem)
            last=out[-1]; recent=set(out[-8:])
            for j,i in enumerate(cand_idx):
                tok=texts[i]
                if tok==last: score[j]-=2.0
                if tok in recent: score[j]-=0.6
                if len(out)>=2 and tok==out[-2]: score[j]-=1.0
            if len(out)>=2:
                bad={(out[k],out[k+1]) for k in range(len(out)-1)}
                for j,i in enumerate(cand_idx):
                    if (last,texts[i]) in bad: score[j]-=1.2
            nxt=texts[cand_idx[int(np.argmax(score))]]; out.append(nxt)
            v=enc(nxt); m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
        return ' '.join(out)
    print(f'\n== {name} (dim={D}, n={len(texts)}) ==')
    for prompt in ['the cat sat on','cat sat on','the dog ran to']:
        print('PROMPT:',prompt)
        for mode in ['grm','ctm','grm_ctm']:
            print(' ',mode,':',gen(prompt,max_new=10,mode=mode))

run('OLD CONTEXTUAL PLATONIC MAP (smollm_map continuous_ctx_128)', V)
run('OLD HYBRID PLATONIC MAP (0.7*ctx + 0.3*static, PCA128)', H128)
