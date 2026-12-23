import json,os,sys,hashlib,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V22=os.path.join(PRH,'v2_2')
for p in (V2,V22,HERE): sys.path.insert(0,p)
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def mat_sim(A,B):
    a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
def toks(s): return re.findall(r"[a-zA-Z']+", s.lower())

# Platonic natural map (hybrid static+contextual built from old extractions/server earlier; local map)
map_path=os.path.join(HERE,'natural_hybrid_map','natural_hybrid_map.npz')
d=np.load(map_path,allow_pickle=True)
texts=[str(x) for x in d['texts']]; cats=[str(x) for x in d['categories']]
V=l2(d['vectors'].astype(np.float32)); D=V.shape[1]

# word vectors from platonic natural map
word_vec={}
for i,t in enumerate(texts):
    for w in toks(t): word_vec.setdefault(w,[]).append(i)
for w,ids in list(word_vec.items()): word_vec[w]=l2(np.mean(V[ids[:20]],axis=0))
vocab=list(word_vec.keys()); Wmat=np.stack([word_vec[w] for w in vocab]) if vocab else np.zeros((1,D),dtype=np.float32)

# sentence-only transition corpus (no reasoning/math templates)
rows=[json.loads(l) for l in open(os.path.join(HERE,'natural_1000.jsonl'),'r',encoding='utf-8') if l.strip()]
uni,bi,tri={},{},{}; count=0
for r in rows:
    if r.get('category') not in ('sentence','conversation','multilingual'):
        continue
    ws=toks(r.get('text',''))
    if len(ws)<2: continue
    count+=1
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2:
            k=(ws[i-2],ws[i-1]); tri.setdefault(k,{}); tri[k][w]=tri[k].get(w,0)+1
print('sentence-only corpus lines=',count,'uni=',len(uni),'bi=',len(bi),'tri=',len(tri))

# HDC advisor
rng=np.random.default_rng(123)
HD=2048
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
word_hv={w:to_hv(word_vec[w]) for w in vocab}
role_prev=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_prev2=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

def enc_word(w):
    if w in word_vec: return word_vec[w].copy()
    h=hashlib.sha256(w.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(D).astype(np.float32))
def hv_word(w): return word_hv[w] if w in word_hv else to_hv(enc_word(w))

def generate(prompt,max_new=12):
    ws=[w for w in toks(prompt)] or ['the']
    grm.reset_context(); nlm.reset()
    # seed GRM from prompt
    for w in ws:
        v=enc_word(w); m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    out=list(ws)
    for _ in range(max_new):
        # 1) Platonic context
        ctx=l2(np.mean([enc_word(w) for w in out[-6:]],axis=0))
        # 2) CTM internal thought (conditioned on context + GRM relation)
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(ctx, relation_vec=l2(rel), steps=4)
        thought=nlm.state_vector()
        q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
        # 3) HDC context advisor state
        ctx_hv=bundle([bind(hv_word(out[-1]), role_prev)] + ([bind(hv_word(out[-2]), role_prev2)] if len(out)>=2 else []))
        # 4) Transition candidates (sentence-only)
        cand={}
        if len(out)>=2: cand.update(tri.get((out[-2],out[-1]),{}))
        if len(out)>=1:
            for w,c in bi.get(out[-1],{}).items(): cand[w]=cand.get(w,0)+0.7*c
        if len(cand)<10:
            sims=Wmat@q
            for ii in np.argsort(-sims)[:40]:
                w=vocab[int(ii)]; cand[w]=cand.get(w,0)+0.10
        cand_words=list(cand.keys())
        trans=np.array([cand[w] for w in cand_words],dtype=np.float32)
        cvec=np.stack([enc_word(w) for w in cand_words])
        # 5) scores
        ctm_s=cvec@l2(thought)
        sem_s=cvec@q
        tm,_=grm.matrices_from_vector(thought); tm=tm[0] if tm else grm.ctxA
        grm_s=np.array([0.6*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], grm.ctxB)+0.4*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], tm) for w in cand_words],dtype=np.float32)
        hdc_s=np.array([hsim(hv_word(w), ctx_hv) for w in cand_words],dtype=np.float32)
        def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
        # stronger transition + HDC, GRM/CTM advise
        score = 0.40*nz(trans) + 0.25*nz(hdc_s) + 0.20*nz(grm_s) + 0.15*nz(ctm_s) + 0.0*nz(sem_s)
        # anti-repeat
        last=out[-1]; recent=set(out[-8:])
        for j,w in enumerate(cand_words):
            if w==last: score[j]-=2.0
            if w in recent: score[j]-=0.6
            if len(out)>=2 and w==out[-2]: score[j]-=0.8
            if len(w)<=1: score[j]-=0.4
        if len(out)>=2:
            bad={(out[k],out[k+1]) for k in range(len(out)-1)}
            for j,w in enumerate(cand_words):
                if (last,w) in bad: score[j]-=1.2
        nxt=cand_words[int(np.argmax(score))]
        out.append(nxt)
        # update GRM context
        v=enc_word(nxt); m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    return ' '.join(out)

for prompt in ['the cat sat on','cat sat on','the dog ran to','a man can','she was']:
    print('PROMPT:',prompt)
    print(' ->',generate(prompt,max_new=12))
    print()
