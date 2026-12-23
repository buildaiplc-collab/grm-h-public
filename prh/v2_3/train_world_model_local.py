import json,os,sys,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

# Static map (representation)
sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}
D=SV.shape[1]
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x)+1e-9; return x/n

# training pairs from Q&A + seed texts (static only)
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
pairs=[]
def add_pairs_from_text(t):
    ws=[w for w in toks(t) if w in s2i]
    for i in range(1,len(ws)):
        if i>=2: ctx=l2(0.6*SV[s2i[ws[i-1]]] + 0.4*SV[s2i[ws[i-2]]])
        else: ctx=SV[s2i[ws[i-1]]]
        nxt=SV[s2i[ws[i]]]
        pairs.append((ctx,nxt,ws[i-1],ws[i]))

qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); add_pairs_from_text(o.get('text',''))
for t in seed['texts'][:5000]:
    add_pairs_from_text(str(t))

random=np.random.default_rng(0)
random.shuffle(pairs)
pairs=pairs[:20000]
X=np.stack([p[0] for p in pairs]).astype(np.float32)
Y=np.stack([p[1] for p in pairs]).astype(np.float32)
print('pairs',len(pairs))

# base world model (closed-form) + Hebbian local learning matrix
lam=1.0
W=np.linalg.solve(X.T@X + lam*np.eye(D,dtype=np.float32), X.T@Y).astype(np.float32)
W_hebb=np.zeros((D,D),dtype=np.float32)
eta=0.01

def predict(ctx, grm, nlm):
    rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
    rel=l2(rel)
    nlm.run(ctx, relation_vec=rel, steps=4)
    thought=l2(nlm.state_vector())
    wm=l2((W@ctx) + (W_hebb@ctx))
    pred=l2(0.45*thought + 0.35*wm + 0.20*ctx)
    return pred

def eval_acc(n=1000):
    ok=0; total=0
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    for ctx,nxt,_,_ in pairs[:n]:
        pred=predict(ctx,grm,nlm)
        # nearest token
        sims=SV@pred; j=int(np.argmax(sims))
        true=int(np.argmax(SV@nxt))
        ok += 1 if j==true else 0
        total+=1
        # update GRM/CTM state
        m,_=grm.matrices_from_vector(ctx)
        if m: grm.update_context(m[0])
    return ok/max(1,total)

print('acc before', round(eval_acc(1000),4))

# local learning epochs (prediction-error driven, no backprop)
for epoch in range(3):
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    for i,(ctx,nxt,_,_) in enumerate(pairs[:10000]):
        pred=predict(ctx,grm,nlm)
        err = nxt - pred
        # local Hebbian/delta update (no backprop)
        W_hebb += eta * np.outer(err.astype(np.float32), ctx.astype(np.float32))
        if i%2000==0:
            W_hebb *= 0.999
        m,_=grm.matrices_from_vector(ctx)
        if m: grm.update_context(m[0])
    W_hebb *= 0.999
    print('epoch',epoch+1,'acc', round(eval_acc(1000),4))

# save
os.makedirs(os.path.join(HERE,'world_model_local'), exist_ok=True)
np.savez_compressed(os.path.join(HERE,'world_model_local','world_model_local.npz'), W=W, W_hebb=W_hebb.astype(np.float32), D=np.array([D]))
print('saved world_model_local/world_model_local.npz')

# quick generation test
def gen(prompt,max_new=12):
    ws=[w for w in toks(prompt) if w in s2i] or ['hello']
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    out=ws[:]
    for w in ws[-4:]:
        v=SV[s2i[w]]; m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else out[-1]; prev1=out[-1]
        ctx=l2(0.6*SV[s2i[prev1]] + 0.4*SV[s2i.get(prev2, s2i[prev1])]) if prev1 in s2i else l2(np.mean([SV[s2i[w]] for w in out[-3:] if w in s2i],axis=0))
        pred=predict(ctx,grm,nlm)
        sims=SV@pred
        # discourage repeats
        for w in out[-6:]:
            if w in s2i: sims[s2i[w]] -= 0.15
        if prev1 in s2i: sims[s2i[prev1]] -= 0.25
        j=int(np.argmax(sims)); pick=stexts[j]
        out.append(pick)
        if pick in s2i:
            v=SV[s2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)

for p in ['hello how are you','what is 2 plus 2','the cat sat on','i feel happy because']:
    print('Q:',p)
    print('A:',gen(p))
    print()
