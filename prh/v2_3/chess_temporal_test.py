import numpy as np, random, math, os, sys
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM
random.seed(0); np.random.seed(0)

# small chess opening sequences (move tokens) - context matters for next move
OPENINGS=[
"e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7".split(),
"e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O Nbd2 a6 Bb3 Ba7 h3 h6".split(),
"d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Rc1 c6 Bd3 dxc4 Bxc4 Nd5".split(),
"d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7".split(),
"e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O".split(),
"e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6 Nc3 Bg7 Be3 Nf6 Bc4 O-O Bb3 d6 f3 Bd7".split(),
"c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5 Bg2 Nb6 O-O Be7 d3 O-O a3 Be6".split(),
"e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6".split(),
# same starts, different continuations (temporal/context matters)
"e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Nxe4 d4 b5 Bb3 d5 dxe5 Be6".split(),
"d4 d5 c4 c6 Nf3 Nf6 Nc3 e6 e3 Nbd7 Bd3 dxc4 Bxc4 b5 Bd3 a6 e4 c5".split(),
"e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6 Bd3 Nf6 O-O Qc7 Qe2 d6 c4 g6 Nc3 Bg7".split(),
"e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5 Bd3 Bd6 O-O O-O c4 c6 Re1 Bf5".split(),
]
# expand
seqs=[]
for op in OPENINGS:
    seqs.append(op)
    # add prefixes as training sequences too
    for k in range(4,len(op)):
        seqs.append(op[:k+1])
random.shuffle(seqs)
# build vocab
vocab=sorted({m for s in seqs for m in s})
m2i={m:i for i,m in enumerate(vocab)}
i2m={i:m for m,i in m2i.items()}
V=len(vocab)
D=64; HD=2048
rng=np.random.default_rng(0)
E=rng.standard_normal((V,D)).astype(np.float32); E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
RP=rng.standard_normal((D,HD)).astype(np.float32)/math.sqrt(D)
def hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))

class Model:
    def __init__(self,use_temporal=True):
        self.use_temporal=use_temporal
        self.grm=GRM1Core(decay_a=0.5,decay_b=0.9)
        self.nlm=TemporalNLM(dim=D,n_units=16,history=4)
        self.proto={i:np.zeros(HD,dtype=np.float32) for i in range(V)}
        self.examples=[]
    def reset(self): self.grm.reset_context(); self.nlm.reset()
    def feat(self, mv_idx):
        v=E[mv_idx]
        if self.use_temporal:
            m,_=self.grm.matrices_from_vector(v)
            if m: self.grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            rel=rel/(np.linalg.norm(rel)+1e-9)
            self.nlm.run(v, relation_vec=rel, steps=3)
            thought=self.nlm.state_vector().astype(np.float32)
            mix=0.3*v + 0.7*thought; mix=mix/(np.linalg.norm(mix)+1e-9)
            return hv(mix)
        return hv(v)
    def observe(self, mv_idx, nxt_idx):
        f=self.feat(mv_idx); self.proto[nxt_idx]+=f; self.examples.append((f,nxt_idx))
        if len(self.examples)>8000: self.examples=self.examples[-6000:]
    def predict(self, mv_idx):
        f=self.feat(mv_idx)
        scores=np.array([hsim(f,self.proto[i]) for i in range(V)],dtype=np.float32)
        # exemplar
        if self.examples:
            ex=self.examples[-3000:]
            mat=np.stack([e[0] for e in ex]); tgt=[e[1] for e in ex]
            sims=(mat@f)/HD; idx=np.argsort(-sims)[:25]
            for j in idx: scores[tgt[j]]+=0.3*float(sims[j])
        return scores
    def predict_prefix(self, prefix):
        self.reset(); s=None
        for mv in prefix:
            if mv not in m2i: continue
            s=self.predict(m2i[mv]) # updates temporal state via feat
        return s

# split
train_seqs=seqs[:int(len(seqs)*0.8)]
test_seqs=seqs[int(len(seqs)*0.8):]

def train_model(model, epochs=6):
    for ep in range(epochs):
        random.shuffle(train_seqs)
        for seq in train_seqs:
            model.reset()
            for i in range(len(seq)-1):
                a,b=seq[i],seq[i+1]
                if a in m2i and b in m2i:
                    model.observe(m2i[a], m2i[b])

def eval_model(model, test_seqs):
    top1=0; top5=0; n=0
    for seq in test_seqs:
        if len(seq)<3: continue
        # predict last move given prefix
        prefix=seq[:-1]; target=seq[-1]
        if target not in m2i or any(m not in m2i for m in prefix): continue
        scores=model.predict_prefix(prefix)
        if scores is None: continue
        rank=np.argsort(-scores)
        if rank[0]==m2i[target]: top1+=1
        if m2i[target] in rank[:5]: top5+=1
        n+=1
    return {'n':n,'top1':top1/n if n else 0,'top5':top5/n if n else 0}

stateless=Model(use_temporal=False)
temporal=Model(use_temporal=True)
print('vocab',V,'train seqs',len(train_seqs),'test seqs',len(test_seqs))
train_model(stateless,epochs=8)
train_model(temporal,epochs=8)
print('Stateless (no GRM/CTM):', eval_model(stateless,test_seqs))
print('Temporal  (GRM+CTM):   ', eval_model(temporal,test_seqs))

# show a few examples
for seq in test_seqs[:5]:
    if len(seq)<3: continue
    prefix=seq[:-1]; target=seq[-1]
    if any(m not in m2i for m in seq): continue
    s1=np.argsort(-stateless.predict_prefix(prefix))[:3]
    s2=np.argsort(-temporal.predict_prefix(prefix))[:3]
    print('prefix',' '.join(prefix[-4:]), '-> target', target)
    print('  stateless top3:', [i2m[i] for i in s1])
    print('  temporal  top3:', [i2m[i] for i in s2])
