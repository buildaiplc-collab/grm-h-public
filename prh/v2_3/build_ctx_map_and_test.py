#!/usr/bin/env python
from __future__ import annotations
import json,os,sys,time,urllib.request,hashlib,random,re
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
NAT=os.path.join(HERE,'natural_2000_ctx.jsonl')
OUTMAP=os.path.join(HERE,'ctx_natural_map')
os.makedirs(OUTMAP,exist_ok=True)

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

def wait_server(url='http://127.0.0.1:8099/health',timeout=120):
    t0=time.time()
    while time.time()-t0<timeout:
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
    U,S,Vt=np.linalg.svd(Xc, full_matrices=False)
    comp=Vt[:dim]
    explained=(S*S)/(len(fit_idx)-1)
    total=explained.sum()+1e-12
    return mu.astype(np.float32), comp.astype(np.float32), (explained[:dim]/total).astype(np.float32)

def project(X,mu,comp): return ((X-mu)@comp.T).astype(np.float32)

def tokens(s): return re.findall(r"[a-zA-Z']+", s.lower())

def build_transitions(texts,categories):
    # transitions from natural sentence/reasoning lines
    uni={}; bi={}; tri={}
    for t,c in zip(texts,categories):
        if c not in ('sentence','reasoning','conversation','multilingual'): continue
        ws=tokens(t)
        for i,w in enumerate(ws):
            uni[w]=uni.get(w,0)+1
            if i>=1:
                k=(ws[i-1],); bi.setdefault(k,{})[w]=bi.setdefault(k,{}).get(w,0)+1
            if i>=2:
                k=(ws[i-2],ws[i-1]); tri.setdefault(k,{})[w]=tri.setdefault(k,{}).get(w,0)+1
    return uni,bi,tri

class Gen:
    def __init__(self, V,texts,cats, uni,bi,tri):
        self.V=l2(V.astype(np.float32)); self.texts=texts; self.cats=cats; self.D=self.V.shape[1]
        self.idx={t:i for i,t in enumerate(texts)}
        # word vectors: average contextual vectors of items containing the word, else hash fallback
        self.word_vec={}
        buckets={}
        for i,(t,c) in enumerate(zip(texts,cats)):
            for w in tokens(t):
                buckets.setdefault(w,[]).append(i)
        for w,ids in buckets.items():
            self.word_vec[w]=l2(np.mean(self.V[ids[:20]],axis=0))
        self.vocab_words=list(self.word_vec.keys())
        self.vocab_mat=np.stack([self.word_vec[w] for w in self.vocab_words]).astype(np.float32)
        self.word_to_i={w:i for i,w in enumerate(self.vocab_words)}
        self.uni,self.bi,self.tri=uni,bi,tri
        self.grm=GRM1Core(decay_a=0.5,decay_b=0.85)
        self.nlm=TemporalNLM(dim=self.D,n_units=16,history=4)
    def encode_word(self,w):
        if w in self.word_vec: return self.word_vec[w].copy()
        h=hashlib.sha256(w.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(self.D).astype(np.float32))
    def mat_sim(self,A,B):
        a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
    def generate(self,prompt,max_new=12,mode='grm_ctm'):
        ws=[w for w in tokens(prompt)]
        if not ws: ws=['the']
        self.grm.reset_context(); self.nlm.reset()
        for w in ws:
            v=self.encode_word(w); m,_=self.grm.matrices_from_vector(v)
            if m: self.grm.update_context(m[0])
        out=list(ws)
        for _ in range(max_new):
            ctx=l2(np.mean([self.encode_word(w) for w in out[-6:]],axis=0))
            rel=np.zeros(self.D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
            self.nlm.run(ctx, relation_vec=l2(rel), steps=4)
            thought=self.nlm.state_vector()
            q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
            # candidate set from transitions (coherence)
            cand={}
            if len(out)>=2: cand.update(self.tri.get((out[-2],out[-1]),{}))
            if len(out)>=1: 
                for w,c in self.bi.get((out[-1],),{}).items(): cand[w]=cand.get(w,0)+0.7*c
            # fallback to semantic nearest words
            if len(cand)<8:
                sims=self.vocab_mat @ q
                for i in np.argsort(-sims)[:40]:
                    w=self.vocab_words[int(i)]; cand[w]=cand.get(w,0)+0.2
            cand_words=list(cand.keys())
            cand_scores=np.array([cand[w] for w in cand_words],dtype=np.float32)
            # normalize transition prior
            trans=(cand_scores-cand_scores.min())/(cand_scores.max()-cand_scores.min()+1e-9)
            # GRM/CTM/semantic scores
            cvec=np.stack([self.encode_word(w) for w in cand_words])
            ctm_s=cvec @ l2(thought)
            sem_s=cvec @ q
            grm_s=[]
            tm,_=self.grm.matrices_from_vector(thought); tm=tm[0] if tm else self.grm.ctxA
            for w in cand_words:
                m,_=self.grm.matrices_from_vector(self.encode_word(w))
                grm_s.append(0.6*self.mat_sim(m[0],self.grm.ctxB)+0.4*self.mat_sim(m[0],tm))
            grm_s=np.array(grm_s,dtype=np.float32)
            def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
            if mode=='grm': score=0.45*nz(grm_s)+0.25*nz(sem_s)+0.30*nz(trans)
            elif mode=='ctm': score=0.45*nz(ctm_s)+0.25*nz(sem_s)+0.30*nz(trans)
            else: score=0.30*nz(grm_s)+0.30*nz(ctm_s)+0.15*nz(sem_s)+0.25*nz(trans)
            recent=set(out[-8:]); last=out[-1]
            for j,w in enumerate(cand_words):
                if w==last: score[j]-=2.0
                if w in recent: score[j]-=0.5
                if len(out)>=2 and w==out[-2]: score[j]-=0.8
                if len(w)<=1: score[j]-=0.5
            if len(out)>=2:
                bad={(out[k],out[k+1]) for k in range(len(out)-1)}
                for j,w in enumerate(cand_words):
                    if (last,w) in bad: score[j]-=1.2
            nxt=cand_words[int(np.argmax(score))]
            out.append(nxt)
            v=self.encode_word(nxt); m,_=self.grm.matrices_from_vector(v)
            if m: self.grm.update_context(m[0])
        return ' '.join(out)

def main():
    rows=[json.loads(l) for l in open(NAT,encoding='utf-8') if l.strip()]
    texts=[r['text'] for r in rows]; cats=[r['category'] for r in rows]; N=len(texts)
    print('n=',N,flush=True)

    # static embeddings
    reader=GGUFReader(SMOLLM)
    toks=[x.decode('utf-8',errors='ignore') if isinstance(x,(bytes,bytearray)) else str(x) for x in reader.fields['tokenizer.ggml.tokens'].contents()]
    tok=GreedyTokenizer(toks)
    tensors={t.name:t for t in reader.tensors}
    print('dequantizing token_embd...',flush=True)
    table=gguf_dequant(tensors['token_embd.weight'].data, tensors['token_embd.weight'].tensor_type).astype(np.float32)
    static=np.stack([mean_pool_rows(table,tok.encode(t)) for t in texts]).astype(np.float32)
    print('static',static.shape,flush=True)

    have_ctx=False
    if wait_server(timeout=120):
        print('server ready, extracting contextual...',flush=True)
        ctx=get_contextual(texts)
        print('ctx',ctx.shape,flush=True); have_ctx=True
    else:
        print('WARNING: no embedding server, falling back to static (not contextual)',flush=True)
        ctx=static.copy()
    # contextual-primary map (user asked for contextually generated platonic map)
    s_n=l2(static); c_n=l2(ctx)
    alpha=1.0 if have_ctx else 0.0
    hybrid=l2(alpha*c_n + (1-alpha)*s_n)
    rng=np.random.default_rng(0); idx=rng.permutation(N)
    n_fit=max(100,int(0.7*N)); fit_idx=np.sort(idx[:n_fit]); eval_idx=np.sort(idx[n_fit:int(0.85*N)]); test_idx=np.sort(idx[int(0.85*N):])
    mu,comp,expl=fit_pca(hybrid,128,fit_idx)
    V=l2(project(hybrid,mu,comp))
    np.savez(os.path.join(OUTMAP,'ctx_natural_map.npz'), texts=np.array(texts), categories=np.array(cats), vectors=V.astype(np.float16),
             mean=mu,components=comp,explained=expl,fit_idx=fit_idx.astype(np.int32),eval_idx=eval_idx.astype(np.int32),test_idx=test_idx.astype(np.int32))
    cfg={'source_model':'SmolLM2-360M-Instruct-Q4_K_M.gguf','n_units':N,'dim':128,'contextual_only':have_ctx,'alpha_ctx':alpha,
         'note':'Contextually-generated Platonic map (SmolLM final hidden state embeddings) PCA-128; static used only as fallback when server unavailable. No runtime model load.'}
    json.dump(cfg,open(os.path.join(OUTMAP,'ctx_natural_map_config.json'),'w',encoding='utf-8'),indent=2)
    print('saved contextual map',V.shape,'have_ctx',have_ctx,flush=True)

    # quality quick
    def purity(Vv,cats,eval_idx):
        ok=0
        for i in eval_idx:
            sims=Vv@Vv[i]; sims[i]=-9; nn=np.argsort(-sims)[:5]
            ok+=sum(1 for j in nn if cats[j]==cats[i])/5
        return ok/len(eval_idx)
    print('purity eval=',purity(V,cats,eval_idx),flush=True)

    uni,bi,tri=build_transitions(texts,cats)
    print('transitions:',len(uni),'uni',len(bi),'bi',len(tri),'tri',flush=True)
    g=Gen(V,texts,cats,uni,bi,tri)
    prompts=['the cat sat on','cat sat on','the dog ran to','a man can','she was','I think this is']
    for p in prompts:
        print('\nPROMPT:',p)
        for mode in ['grm','ctm','grm_ctm']:
            print(' ',mode,':',g.generate(p,max_new=12,mode=mode))
    # save a small test output
    outs=[]
    for p in prompts:
        for mode in ['grm','ctm','grm_ctm']:
            outs.append({'prompt':p,'mode':mode,'text':g.generate(p,max_new=12,mode=mode)})
    json.dump({'config':cfg,'purity_eval':purity(V,cats,eval_idx),'outputs':outs}, open(os.path.join(HERE,'results','ctx_map_test.json'),'w',encoding='utf-8'), indent=2)
    print('\nsaved test outputs',flush=True)

if __name__=='__main__':
    main()
