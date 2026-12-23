import json,os,re,random,math,numpy as np
HERE=r'C:\Users\ola\downloads\grm\zero_transfer\prh\v2_3'
sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}
D=SV.shape[1]
rng=np.random.default_rng(0)
RV=rng.standard_normal(SV.shape).astype(np.float32); RV=RV/(np.linalg.norm(RV,axis=1,keepdims=True)+1e-9)
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-9)
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
bi={}; tri={}; uni={}
def add_text(t):
    ws=[w for w in toks(t) if w in s2i]
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1:
            bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2:
            tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); add_text(o.get('text',''))
for t in seed['texts'][:12000]: add_text(str(t))

# simple world model weights for real/random map (ridge from corpus pairs)
pairs=[]
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); ws=[w for w in toks(o.get('text','')) if w in s2i]
    for i in range(1,len(ws)):
        ctx=0.6*SV[s2i[ws[i-1]]] + (0.4*SV[s2i[ws[i-2]]] if i>=2 else 0)
        pairs.append((ctx,SV[s2i[ws[i]]],ctx*0,0))
        if len(pairs)>=30000: break
    if len(pairs)>=30000: break
random.Random(0).shuffle(pairs)
X=np.stack([l2(p[0]) for p in pairs]).astype(np.float32)
Y=np.stack([p[1] for p in pairs]).astype(np.float32)
# random-map targets/contexts use same token ids but random vectors
Xr=np.stack([l2(0.6*RV[s2i[toks(open(qa).readline()) and 'hello']] ) for _ in range(1)],dtype=np.float32) if False else None
# build proper random-map X/Y aligned by ids
# rebuild with ids
pairs2=[]
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); ws=[w for w in toks(o.get('text','')) if w in s2i]
    for i in range(1,len(ws)):
        prev2=ws[i-2] if i>=2 else ws[i-1]
        pairs2.append((ws[i-1],prev2,ws[i]))
        if len(pairs2)>=30000: break
    if len(pairs2)>=30000: break
random.Random(0).shuffle(pairs2)
X = np.stack([l2(0.6*SV[s2i[a]]+0.4*SV[s2i[b]]) for a,b,c in pairs2]).astype(np.float32)
Y = np.stack([SV[s2i[c]] for a,b,c in pairs2]).astype(np.float32)
Xr= np.stack([l2(0.6*RV[s2i[a]]+0.4*RV[s2i[b]]) for a,b,c in pairs2]).astype(np.float32)
Yr= np.stack([RV[s2i[c]] for a,b,c in pairs2]).astype(np.float32)
lam=1.0
Wreal=np.linalg.solve(X[:8000].T@X[:8000]+lam*np.eye(D,dtype=np.float32), X[:8000].T@Y[:8000]).astype(np.float32)
Wrand=np.linalg.solve(Xr[:8000].T@Xr[:8000]+lam*np.eye(D,dtype=np.float32), Xr[:8000].T@Yr[:8000]).astype(np.float32)

def gen_map(prompt, VEC,W, max_new=12):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else out[-1]; prev1=out[-1]
        ctx=l2(0.6*VEC[s2i.get(prev1,s2i['hello'])]+0.4*VEC[s2i.get(prev2,s2i['hello'])]).reshape(1,-1)
        pred=l2(ctx@W.T).ravel()
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+3.0*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.2*c
        if not cands:
            for w,c in sorted(uni.items(),key=lambda x:-x[1])[:200]: cands[w]=c
        scored=[]; maxc=max(cands.values())
        for w,tc in list(cands.items())[:1000]:
            if w not in s2i: continue
            s=0.72*float(np.dot(VEC[s2i[w]],pred))+0.28*(tc/maxc)
            if w==prev1: s-=0.8
            if w in out[-6:]: s-=0.25
            scored.append((s,w))
        scored.sort(reverse=True)
        pick=scored[0][1] if scored else prev1
        out.append(pick)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

def gen_ngram(prompt,max_new=12):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else out[-1]; prev1=out[-1]
        cands={}
        if (prev2,prev1) in tri: cands.update(tri[(prev2,prev1)])
        elif prev1 in bi: cands.update(bi[prev1])
        else: cands=dict(sorted(uni.items(),key=lambda x:-x[1])[:50])
        # remove repeats a bit
        for w in list(cands.keys()):
            if w==prev1: cands[w]*=0.1
            if w in out[-6:]: cands[w]*=0.3
        pick=max(cands.items(), key=lambda x:x[1])[0] if cands else prev1
        out.append(pick)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

tests=["hello how are you","what is your name","what is 2 plus 2","the cat sat on","i feel happy because","where is my book"]
for p in tests:
    print('Q:',p)
    print('  real static map:', gen_map(p,SV,Wreal))
    print('  random map     :', gen_map(p,RV,Wrand))
    print('  ngram baseline :', gen_ngram(p))
    print()
