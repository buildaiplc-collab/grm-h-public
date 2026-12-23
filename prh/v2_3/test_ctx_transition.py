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

# OLD contextually-generated Platonic map (from old extraction, no server)
d=np.load(os.path.join(PRH,'smollm_map','smollm_shared_map.npz'),allow_pickle=True)
texts=[str(x) for x in d['texts']]
V=l2(d['continuous_ctx_128'].astype(np.float32))  # contextual map
idx={t:i for i,t in enumerate(texts)}; D=V.shape[1]

# build word vectors from old contextual map entries
word_vec={}
for i,t in enumerate(texts):
    for w in toks(t):
        word_vec.setdefault(w,[]).append(i)
for w,ids in list(word_vec.items()):
    word_vec[w]=l2(np.mean(V[ids[:20]],axis=0))
vocab=list(word_vec.keys()); Wmat=np.stack([word_vec[w] for w in vocab]); w2i={w:i for i,w in enumerate(vocab)}

# transition model from existing natural corpus (manifest) - no training
uni,bi,tri={},{},{}
manifest=os.path.join(PRH,'v2','data','dataset_manifest.jsonl')
count=0
with open(manifest,'r',encoding='utf-8') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        o=json.loads(line); cat=o.get('category','')
        if cat not in ('sentence','reasoning','conversation','multilingual','vocab','relation','ambiguous'): continue
        ws=toks(o.get('text',''))
        if len(ws)<2: continue
        count+=1
        for i,w in enumerate(ws):
            uni[w]=uni.get(w,0)+1
            if i>=1:
                bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
            if i>=2:
                k=(ws[i-2],ws[i-1]); tri.setdefault(k,{}); tri[k][w]=tri[k].get(w,0)+1
        if count>=15000: break
print('transition corpus lines=',count,'uni=',len(uni),'bi=',len(bi),'tri=',len(tri))

grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
def enc_word(w):
    if w in word_vec: return word_vec[w].copy()
    h=hashlib.sha256(w.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(D).astype(np.float32))

def generate(prompt,max_new=12,mode='grm_ctm'):
    ws=[w for w in toks(prompt)]
    if not ws: ws=['the']
    grm.reset_context(); nlm.reset()
    for w in ws:
        v=enc_word(w); m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    out=list(ws)
    for _ in range(max_new):
        ctx=l2(np.mean([enc_word(w) for w in out[-6:]],axis=0))
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(ctx, relation_vec=l2(rel), steps=4)
        thought=nlm.state_vector()
        q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
        cand={}
        if len(out)>=2: cand.update(tri.get((out[-2],out[-1]),{}))
        if len(out)>=1:
            for w,c in bi.get(out[-1],{}).items(): cand[w]=cand.get(w,0)+0.6*c
        if len(cand)<10:
            sims=Wmat@q
            for ii in np.argsort(-sims)[:40]:
                w=vocab[int(ii)]; cand[w]=cand.get(w,0)+0.15
        cand_words=list(cand.keys())
        trans=np.array([cand[w] for w in cand_words],dtype=np.float32)
        cvec=np.stack([enc_word(w) for w in cand_words])
        ctm_s=cvec@l2(thought); sem_s=cvec@q
        tm,_=grm.matrices_from_vector(thought); tm=tm[0] if tm else grm.ctxA
        grm_s=np.array([0.6*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], grm.ctxB)+0.4*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], tm) for w in cand_words],dtype=np.float32)
        def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
        # transition model has weight; GRM/CTM steer among transition-valid candidates
        if mode=='grm': score=0.40*nz(grm_s)+0.20*nz(sem_s)+0.40*nz(trans)
        elif mode=='ctm': score=0.40*nz(ctm_s)+0.20*nz(sem_s)+0.40*nz(trans)
        elif mode=='transition': score=nz(trans)
        else: score=0.25*nz(grm_s)+0.25*nz(ctm_s)+0.10*nz(sem_s)+0.40*nz(trans)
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
        v=enc_word(nxt); m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    return ' '.join(out)

for prompt in ['the cat sat on','cat sat on','the dog ran to','a man can','she was']:
    print('\nPROMPT:',prompt)
    for mode in ['transition','grm','ctm','grm_ctm']:
        print(' ',mode,':',generate(prompt,max_new=12,mode=mode))
