#!/usr/bin/env python
from __future__ import annotations
import json,os,sys,time,urllib.request,hashlib,random
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize as gguf_dequant

HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from transfer_lib import GreedyTokenizer, mean_pool_rows
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

SMOLLM=r"C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf"
NAT=os.path.join(HERE,'natural_1000.jsonl')
OUTMAP=os.path.join(HERE,'natural_hybrid_map')
OUTRES=os.path.join(HERE,'results')
os.makedirs(OUTMAP,exist_ok=True); os.makedirs(OUTRES,exist_ok=True)

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

def wait_server(url='http://127.0.0.1:8099/health',timeout=180):
    t0=time.time()
    while time.time()-t0 < timeout:
        try:
            req=urllib.request.Request(url)
            with urllib.request.urlopen(req,timeout=2) as r:
                if r.status==200: return True
        except Exception:
            time.sleep(2)
    return False

def get_contextual(texts,url='http://127.0.0.1:8099/v1/embeddings'):
    ctx=[]; B=16
    for i in range(0,len(texts),B):
        batch=texts[i:i+B]
        body=json.dumps({'input':batch}).encode()
        req=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as resp:
            data=json.load(resp)
        embs=[d['embedding'] for d in sorted(data['data'],key=lambda d:d['index'])]
        ctx.extend(embs)
        if (i//B)%10==0: print(f'  contextual {min(i+B,len(texts))}/{len(texts)}',flush=True)
    return np.asarray(ctx,dtype=np.float32)

def fit_pca(X, dim, fit_idx):
    mu=X[fit_idx].mean(axis=0)
    Xc=X[fit_idx]-mu
    # SVD PCA
    U,S,Vt=np.linalg.svd(Xc, full_matrices=False)
    comp=Vt[:dim]  # (dim,D)
    explained=(S*S)/(len(fit_idx)-1)
    total=explained.sum()+1e-12
    return mu.astype(np.float32), comp.astype(np.float32), (explained[:dim]/total).astype(np.float32)

def project(X,mu,comp):
    return ((X-mu) @ comp.T).astype(np.float32)

def main():
    rows=[json.loads(l) for l in open(NAT,encoding='utf-8') if l.strip()]
    texts=[r['text'] for r in rows]; cats=[r['category'] for r in rows]
    N=len(texts)
    print('n=',N,flush=True)

    # static
    reader=GGUFReader(SMOLLM)
    toks=[x.decode('utf-8',errors='ignore') if isinstance(x,(bytes,bytearray)) else str(x)
          for x in reader.fields['tokenizer.ggml.tokens'].contents()]
    tok=GreedyTokenizer(toks)
    tensors={t.name:t for t in reader.tensors}
    print('dequantizing token_embd...',flush=True)
    table=gguf_dequant(tensors['token_embd.weight'].data, tensors['token_embd.weight'].tensor_type).astype(np.float32)
    static=[]
    for t in texts:
        ids=tok.encode(t)
        static.append(mean_pool_rows(table,ids))
    static=np.stack(static).astype(np.float32)
    print('static',static.shape,flush=True)

    # contextual
    have_ctx=False
    ctx=None
    if wait_server(timeout=180):
        print('server ready, extracting contextual...',flush=True)
        ctx=get_contextual(texts)
        print('ctx',ctx.shape,flush=True)
        have_ctx=True
    else:
        print('WARNING: embedding server not ready; using static-only fallback for contextual slot',flush=True)
        ctx=static.copy(); have_ctx=False

    # splits deterministic
    rng=np.random.default_rng(0)
    idx=rng.permutation(N)
    n_fit=max(100,int(0.7*N)); n_eval=max(50,int(0.15*N))
    fit_idx=np.sort(idx[:n_fit]); eval_idx=np.sort(idx[n_fit:n_fit+n_eval]); test_idx=np.sort(idx[n_fit+n_eval:])

    # normalize then blend in 960d
    s_n=l2(static); c_n=l2(ctx)
    alpha=0.65 if have_ctx else 0.0
    hybrid=l2(alpha*c_n + (1-alpha)*s_n)

    # PCA 128
    mu,comp,expl=fit_pca(hybrid,128,fit_idx)
    vec=project(hybrid,mu,comp)
    vec=l2(vec)
    # also store static/ctx projections for inspection
    mu_s,comp_s,_=fit_pca(s_n,128,fit_idx); vec_s=l2(project(s_n,mu_s,comp_s))
    mu_c,comp_c,_=fit_pca(c_n,128,fit_idx); vec_c=l2(project(c_n,mu_c,comp_c))

    np.savez(os.path.join(OUTMAP,'natural_hybrid_map.npz'),
             texts=np.array(texts), categories=np.array(cats), vectors=vec.astype(np.float16),
             vectors_static=vec_s.astype(np.float16), vectors_contextual=vec_c.astype(np.float16),
             mean=mu, components=comp, explained=expl,
             fit_idx=fit_idx.astype(np.int32), eval_idx=eval_idx.astype(np.int32), test_idx=test_idx.astype(np.int32))
    cfg={
        'source_model':'SmolLM2-360M-Instruct-Q4_K_M.gguf',
        'n_units':N,'dim':128,'hybrid_alpha_contextual':alpha,'has_contextual':have_ctx,
        'pooling':'last','pca_fit':'fit split 70% deterministic seed0',
        'note':'hybrid = normalize(alpha*norm(ctx_960d) + (1-alpha)*norm(static_960d)) then PCA-128. No runtime model load.'
    }
    json.dump(cfg,open(os.path.join(OUTMAP,'natural_hybrid_map_config.json'),'w',encoding='utf-8'),indent=2)
    print('saved map',vec.shape,'alpha',alpha,'have_ctx',have_ctx,flush=True)

    # quick quality: nn5 purity on eval
    def nn5_purity(V, cats, eval_idx):
        ok=0
        for i in eval_idx:
            sims=V@V[i]; sims[i]=-9
            nn=np.argsort(-sims)[:5]
            same=sum(1 for j in nn if cats[j]==cats[i])
            ok+=same/5
        return ok/len(eval_idx)
    pur_h=nn5_purity(vec,cats,eval_idx)
    pur_s=nn5_purity(vec_s,cats,eval_idx)
    pur_c=nn5_purity(vec_c,cats,eval_idx)
    print(f'purity eval hybrid={pur_h:.4f} static={pur_s:.4f} contextual={pur_c:.4f}',flush=True)

    # generate 1000 examples using GRM+CTM on this hybrid map
    print('generating 1000 examples...',flush=True)
    gen=Generator(vec.astype(np.float32), texts, cats)
    prompts=[
        'the cat','a man','she was','I think','the dog','we can','it is','they said',
        'one day','in the','he said','the king','my friend','this is','people can'
    ]
    # expand to 1000
    rng2=np.random.default_rng(1)
    # also use natural sentences as prompts
    sent_prompts=[t.split()[:4] for t,c in zip(texts,cats) if c in ('sentence','reasoning') and len(t.split())>=4]
    rng2.shuffle(sent_prompts)
    prompt_texts=[]
    for i in range(1000):
        if i < len(sent_prompts):
            prompt_texts.append(' '.join(sent_prompts[i]))
        else:
            prompt_texts.append(prompts[i % len(prompts)])
    examples=[]
    t0=time.perf_counter()
    for i,p in enumerate(prompt_texts):
        mode=['grm','ctm','grm_ctm'][i%3]
        out,info=gen.generate(p, max_new=10, mode=mode)
        examples.append({'i':i,'prompt':p,'mode':mode,'text':out,'ctxA':info['ctxA'],'ctxB':info['ctxB']})
        if (i+1)%100==0: print(f'  generated {i+1}/1000',flush=True)
    dt=time.perf_counter()-t0
    with open(os.path.join(OUTRES,'generated_1000.jsonl'),'w',encoding='utf-8') as f:
        for ex in examples: f.write(json.dumps(ex,ensure_ascii=False)+'\n')
    # small summary
    summary={'n':len(examples),'seconds':dt,'sec_per_example':dt/len(examples),'has_contextual':have_ctx,'alpha':alpha,'purity_hybrid':pur_h,'purity_static':pur_s,'purity_contextual':pur_c}
    json.dump(summary,open(os.path.join(OUTRES,'generation_summary.json'),'w',encoding='utf-8'),indent=2)
    print('saved 1000 examples in',dt,'s',flush=True)
    # show samples
    for ex in examples[:9]:
        print('-',ex['mode'],':',ex['text'][:160])


class Generator:
    def __init__(self, vectors, texts, categories):
        self.vectors=vectors.astype(np.float32); self.texts=texts; self.categories=categories
        self.D=vectors.shape[1]; self.idx={t:i for i,t in enumerate(texts)}
        self.grm=GRM1Core(decay_a=0.5,decay_b=0.85)
        self.nlm=TemporalNLM(dim=self.D,n_units=16,history=4)
        natural_idx=[i for i,(t,c) in enumerate(zip(texts,categories)) if c not in ('synthetic_compositional','structured') and 1<len(t)<=40 and t.replace(' ','').replace("'",'').replace('-','').isalpha()]
        self.nat_idx=np.array(natural_idx,dtype=np.int64)
        self.nat_vecs=self.vectors[self.nat_idx]

    def has(self,t): return t in self.idx
    def encode(self,text):
        if text in self.idx: return self.vectors[self.idx[text]].copy()
        h=hashlib.sha256(text.encode('utf-8')).digest(); seed=int.from_bytes(h[:8],'little')
        rng=np.random.default_rng(seed); return l2(rng.standard_normal(self.D).astype(np.float32))

    def seed(self, words):
        self.grm.reset_context(); self.nlm.reset()
        for w in words:
            v=self.encode(w); mats,_=self.grm.matrices_from_vector(v)
            if mats: self.grm.update_context(mats[0])

    def ctm_thought(self, ctx_vec):
        rel=np.zeros(self.D,dtype=np.float32)
        flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
        h,steps,conv=self.nlm.run(ctx_vec, relation_vec=l2(rel), steps=4)
        return self.nlm.state_vector(), steps, conv

    def grm_score_vec(self, cand_local_idx, thought_vec):
        thought_mat,_=self.grm.matrices_from_vector(thought_vec)
        tm=thought_mat[0] if thought_mat else self.grm.ctxA
        ctx=self.grm.ctxB
        scores=np.zeros(len(cand_local_idx),dtype=np.float32)
        for j,i in enumerate(cand_local_idx):
            m,_=self.grm.matrices_from_vector(self.vectors[i])
            scores[j]=0.6*self._mat_sim(m[0],ctx)+0.4*self._mat_sim(m[0],tm)
        return scores
    def _mat_sim(self,A,B):
        a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

    def generate(self,prompt,max_new=10,mode='grm_ctm'):
        words=[w for w in prompt.lower().split() if w]
        if not words: words=['the']
        self.seed(words); out=list(words)
        for _ in range(max_new):
            ctx=l2(np.mean([self.encode(w) for w in out[-6:]],axis=0))
            thought,_,_=self.ctm_thought(ctx)
            grm_flat=np.zeros(self.D,dtype=np.float32)
            flat=self.grm.ctxB.astype(np.float32).ravel(); grm_flat[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
            query=l2(0.45*ctx + 0.30*thought + 0.25*l2(grm_flat))
            sims_nat=self.nat_vecs @ query
            top=np.argsort(-sims_nat)[:80]
            cand_idx=self.nat_idx[top].tolist()
            ctm_s=self.vectors[cand_idx] @ l2(thought)
            grm_s=self.grm_score_vec(cand_idx, thought)
            sem_s=sims_nat[top]
            def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
            if mode=='grm': score=0.60*nz(grm_s)+0.40*nz(sem_s)
            elif mode=='ctm': score=0.60*nz(ctm_s)+0.40*nz(sem_s)
            else: score=0.34*nz(grm_s)+0.33*nz(ctm_s)+0.33*nz(sem_s)
            recent=set(out[-10:]); last=out[-1]
            for j,i in enumerate(cand_idx):
                tok=self.texts[i]
                if tok==last: score[j]-=2.0
                if tok in recent: score[j]-=0.6
                if len(out)>=2 and tok==out[-2]: score[j]-=1.0
                if len(tok)<=1: score[j]-=0.5
                if ' ' not in tok: score[j]+=0.10
            if len(out)>=2:
                bad={(out[k],out[k+1]) for k in range(len(out)-1)}
                for j,i in enumerate(cand_idx):
                    if (last,self.texts[i]) in bad: score[j]-=1.2
            nxt=self.texts[cand_idx[int(np.argmax(score))]]
            out.append(nxt)
            v=self.encode(nxt); mats,_=self.grm.matrices_from_vector(v)
            if mats: self.grm.update_context(mats[0])
        return ' '.join(out), {'mode':mode,'ctxA':float(np.linalg.norm(self.grm.ctxA)),'ctxB':float(np.linalg.norm(self.grm.ctxB))}

if __name__=='__main__':
    main()
