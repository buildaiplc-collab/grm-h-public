#!/usr/bin/env python
from __future__ import annotations
import json,os,sys,time,urllib.request,hashlib,random,re
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('NUMEXPR_NUM_THREADS','4')
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

INP=os.path.join(HERE,'math_chat_10k.jsonl')
OUTMAP=os.path.join(HERE,'ctx10k_math_chat_map')
OUTRES=os.path.join(HERE,'results')
os.makedirs(OUTMAP,exist_ok=True); os.makedirs(OUTRES,exist_ok=True)

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def mat_sim(A,B):
    a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
def toks(s): return re.findall(r"[A-Za-z0-9']+|[+\-*/=()]", s.lower())

def wait_server(url='http://127.0.0.1:8099/health',timeout=180):
    t0=time.time()
    while time.time()-t0<timeout:
        try:
            req=urllib.request.Request(url)
            with urllib.request.urlopen(req,timeout=2) as r:
                if r.status==200: return True
        except Exception:
            time.sleep(2)
    return False

def get_contextual(texts,url='http://127.0.0.1:8099/v1/embeddings',batch=32):
    ctx=[]; t0=time.perf_counter()
    for i in range(0,len(texts),batch):
        batch_texts=texts[i:i+batch]
        body=json.dumps({'input':batch_texts}).encode()
        req=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as resp:
            data=json.load(resp)
        embs=[d['embedding'] for d in sorted(data['data'],key=lambda d:d['index'])]
        ctx.extend(embs)
        done=min(i+batch,len(texts))
        if done%500==0 or done==len(texts):
            dt=time.perf_counter()-t0
            print(f'  contextual {done}/{len(texts)}  {done/max(dt,1e-6):.1f} items/s',flush=True)
    return np.asarray(ctx,dtype=np.float32)

def fit_pca(X, dim, fit_idx):
    mu=X[fit_idx].mean(axis=0)
    Xc=X[fit_idx]-mu
    U,S,Vt=np.linalg.svd(Xc, full_matrices=False)
    comp=Vt[:dim]
    explained=(S*S)/(max(len(fit_idx)-1,1))
    total=explained.sum()+1e-12
    return mu.astype(np.float32), comp.astype(np.float32), (explained[:dim]/total).astype(np.float32)
def project(X,mu,comp): return ((X-mu)@comp.T).astype(np.float32)

def build_transitions(texts,cats):
    uni,bi,tri={},{},{}
    for t,c in zip(texts,cats):
        ws=toks(t)
        if len(ws)<2: continue
        for i,w in enumerate(ws):
            uni[w]=uni.get(w,0)+1
            if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
            if i>=2:
                k=(ws[i-2],ws[i-1]); tri.setdefault(k,{}); tri[k][w]=tri[k].get(w,0)+1
    return uni,bi,tri

def main():
    rows=[json.loads(l) for l in open(INP,'r',encoding='utf-8') if l.strip()]
    texts=[r['text'] for r in rows]; cats=[r['category'] for r in rows]; N=len(texts)
    print('n=',N,flush=True)

    if not wait_server(timeout=180):
        raise SystemExit('embedding server not ready on 127.0.0.1:8099')
    print('server ready, extracting contextual...',flush=True)
    t0=time.perf_counter()
    ctx=get_contextual(texts,batch=32)
    dt=time.perf_counter()-t0
    print('ctx',ctx.shape,'seconds',round(dt,2),flush=True)

    X=l2(ctx)
    rng=np.random.default_rng(0); idx=rng.permutation(N)
    n_fit=min(7000,int(0.7*N)); fit_idx=np.sort(idx[:n_fit]); eval_idx=np.sort(idx[n_fit:int(0.85*N)]); test_idx=np.sort(idx[int(0.85*N):])
    mu,comp,expl=fit_pca(X,128,fit_idx)
    V=l2(project(X,mu,comp)).astype(np.float16)
    np.savez(os.path.join(OUTMAP,'ctx10k_math_chat_map.npz'), texts=np.array(texts), categories=np.array(cats), vectors=V,
             mean=mu,components=comp,explained=expl,fit_idx=fit_idx.astype(np.int32),eval_idx=eval_idx.astype(np.int32),test_idx=test_idx.astype(np.int32))
    cfg={'source_model':'SmolLM2-360M-Instruct-Q4_K_M.gguf','method':'contextual_last_pooling_pca128','n_units':N,'dim':128,
         'threads':4,'batch':32,'seconds_extract':dt,'note':'Contextual-only Platonic map for math+english chat. No runtime model load.'}
    json.dump(cfg,open(os.path.join(OUTMAP,'ctx10k_math_chat_map_config.json'),'w',encoding='utf-8'),indent=2)
    print('saved map',flush=True)

    # quick eval
    V32=V.astype(np.float32)
    def purity(eval_idx):
        ok=0
        for i in eval_idx[:1000]:
            sims=V32@V32[i]; sims[i]=-9; nn=np.argsort(-sims)[:5]
            ok+=sum(1 for j in nn if cats[j]==cats[i])/5
        return ok/min(len(eval_idx),1000)
    pur=purity(eval_idx)
    print('purity@1000eval=',pur,flush=True)

    # generator
    uni,bi,tri=build_transitions(texts,cats)
    print('transitions',len(uni),len(bi),len(tri),flush=True)
    # word vecs
    word_vec={}
    for i,t in enumerate(texts):
        for w in toks(t): word_vec.setdefault(w,[]).append(i)
    for w,ids in list(word_vec.items()): word_vec[w]=l2(np.mean(V32[ids[:20]],axis=0))
    vocab=list(word_vec.keys()); Wmat=np.stack([word_vec[w] for w in vocab])
    # HDC
    HD=2048; rng2=np.random.default_rng(123)
    RP=rng2.standard_normal((128,HD)).astype(np.float32)/np.sqrt(128)
    def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def hsim(a,b): return float(np.dot(a,b)/len(a))
    word_hv={w:to_hv(word_vec[w]) for w in vocab}
    role_prev=np.where(rng2.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
    role_prev2=np.where(rng2.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
    def bind(a,b): return a*b
    def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)
    def enc_word(w):
        if w in word_vec: return word_vec[w].copy()
        h=hashlib.sha256(w.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(128).astype(np.float32))
    def hv_word(w): return word_hv[w] if w in word_hv else to_hv(enc_word(w))
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=128,n_units=16,history=4)
    def gen(prompt,max_new=14):
        ws=[w for w in toks(prompt)] or ['hello']
        grm.reset_context(); nlm.reset()
        for w in ws:
            v=enc_word(w); m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
        out=list(ws)
        for _ in range(max_new):
            ctx=l2(np.mean([enc_word(w) for w in out[-6:]],axis=0))
            rel=np.zeros(128,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),128)]=flat[:min(len(flat),128)]
            nlm.run(ctx, relation_vec=l2(rel), steps=4)
            thought=nlm.state_vector()
            q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
            ctx_hv=bundle([bind(hv_word(out[-1]), role_prev)] + ([bind(hv_word(out[-2]), role_prev2)] if len(out)>=2 else []))
            cand={}
            if len(out)>=2: cand.update(tri.get((out[-2],out[-1]),{}))
            if len(out)>=1:
                for w,c in bi.get(out[-1],{}).items(): cand[w]=cand.get(w,0)+0.7*c
            if len(cand)<12:
                sims=Wmat@q
                for ii in np.argsort(-sims)[:50]:
                    w=vocab[int(ii)]; cand[w]=cand.get(w,0)+0.10
            cand_words=list(cand.keys()); trans=np.array([cand[w] for w in cand_words],dtype=np.float32)
            cvec=np.stack([enc_word(w) for w in cand_words])
            ctm_s=cvec@l2(thought); tm,_=grm.matrices_from_vector(thought); tm=tm[0] if tm else grm.ctxA
            grm_s=np.array([0.6*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], grm.ctxB)+0.4*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], tm) for w in cand_words],dtype=np.float32)
            hdc_s=np.array([hsim(hv_word(w), ctx_hv) for w in cand_words],dtype=np.float32)
            def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
            score=0.40*nz(trans)+0.25*nz(hdc_s)+0.20*nz(grm_s)+0.15*nz(ctm_s)
            last=out[-1]; recent=set(out[-8:])
            for j,w in enumerate(cand_words):
                if w==last: score[j]-=2.0
                if w in recent: score[j]-=0.6
                if len(out)>=2 and w==out[-2]: score[j]-=0.8
                if len(w)<=1 and not w.isdigit(): score[j]-=0.4
            if len(out)>=2:
                bad={(out[k],out[k+1]) for k in range(len(out)-1)}
                for j,w in enumerate(cand_words):
                    if (last,w) in bad: score[j]-=1.2
            nxt=cand_words[int(np.argmax(score))]; out.append(nxt)
            v=enc_word(nxt); m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
        return ' '.join(out)

    prompts=['hello how are you','what is 2 plus 2','the cat sat on','can you help me','9 minus 4 equals','i feel happy today']
    outs=[]
    for p in prompts:
        o=gen(p,max_new=14); outs.append({'prompt':p,'text':o}); print('PROMPT:',p); print(' ->',o)
    json.dump({'config':cfg,'purity':pur,'n_transitions':len(uni),'outputs':outs}, open(os.path.join(OUTRES,'ctx10k_test.json'),'w',encoding='utf-8'), indent=2)
    print('done',flush=True)

if __name__=='__main__': main()
