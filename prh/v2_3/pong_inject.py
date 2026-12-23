import numpy as np, random, math, sys, os
sys.path.insert(0,'prh/v2'); sys.path.insert(0,'prh/v2_2')
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM
random.seed(0); np.random.seed(0)
W,H=20,12
ACTIONS=[-1,0,1]
def reset(): return {'bx':W//2,'by':H//2,'vx':1,'vy':1,'py':H//2}
def step_env(s,a):
    py=int(np.clip(s['py']+a,1,H-2)); bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    hit=miss=False
    if bx<=1:
        if abs(by-py)<=1: bx=2-bx; vx=abs(vx); hit=True
        else: miss=True; bx,by,vx,vy=W//2,H//2,1,1
    return ({'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py},hit,miss)
def state_vec(s): return np.array([s['bx']/W,s['by']/H,s['vx'],s['vy'],s['py']/H,(s['by']-s['py'])/H],dtype=np.float32)
def expert_action(s): return 1 if s['by']>s['py'] else (-1 if s['by']<s['py'] else 0)

class MLP:
    def __init__(self,nfeat=6,nh=32,seed=1):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((nfeat,nh)).astype(np.float32)*0.5; self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.5; self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1+self.b1; h=np.tanh(z1); z2=h@self.W2+self.b2; z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum(); return h,p
    def predict(self,x): h,p=self.forward(x); return ACTIONS[int(np.argmax(p))],h
    def train_step(self,x,y,lr=0.05):
        h,p=self.forward(x); grad=p.copy(); grad[y]-=1.0
        dW2=np.outer(h,grad); db2=grad; dh=self.W2@grad; dz1=dh*(1-np.tanh(x@self.W1+self.b1)**2)
        self.W1-=lr*np.outer(x,dz1); self.b1-=lr*dz1; self.W2-=lr*dW2; self.b2-=lr*db2

# Full HDC+GRM+CTM model (blank)
class FullHDCModel:
    def __init__(self, in_dim=6, D=64, HD=2048, seed=0):
        rng=np.random.default_rng(seed)
        self.D=D; self.HD=HD
        self.P=rng.standard_normal((in_dim,D)).astype(np.float32)/math.sqrt(in_dim)
        self.RP=rng.standard_normal((D,HD)).astype(np.float32)/math.sqrt(D)
        self.grm=GRM1Core(decay_a=0.5,decay_b=0.85)
        self.nlm=TemporalNLM(dim=D,n_units=16,history=4)
        self.proto={a:np.zeros(HD,dtype=np.float32) for a in ACTIONS}
        self.examples=[]
    def to_hv(self,v): h=v.astype(np.float32)@self.RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def feat(self,x):
        base=(x.astype(np.float32)@self.P).astype(np.float32)
        self.grm.reset_context(); self.nlm.reset(); m,_=self.grm.matrices_from_vector(base)
        if m: self.grm.update_context(m[0])
        rel=np.zeros(self.D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
        self.nlm.run(base, relation_vec=rel/(np.linalg.norm(rel)+1e-9), steps=3)
        thought=self.nlm.state_vector().astype(np.float32); thought=thought/(np.linalg.norm(thought)+1e-9)
        return self.to_hv(thought), thought
    def load_from_vector(self, vec, action):
        # inject external representation (e.g. MLP hidden) into HDC
        v=vec.astype(np.float32)
        if v.shape[0]!=self.D:
            # project to D
            rng=np.random.default_rng(123)
            P=np.eye(self.D, v.shape[0], dtype=np.float32) if v.shape[0]>=self.D else np.pad(np.eye(v.shape[0],dtype=np.float32),((0,self.D-v.shape[0]),(0,0)))
            v=(P@v)[:self.D]
        v=v/(np.linalg.norm(v)+1e-9)
        hv=self.to_hv(v); self.proto[action]+=hv; self.examples.append((hv,action))
    def predict_from_vector(self, vec):
        v=vec.astype(np.float32)
        if v.shape[0]!=self.D:
            P=np.eye(self.D, v.shape[0], dtype=np.float32) if v.shape[0]>=self.D else np.pad(np.eye(v.shape[0],dtype=np.float32),((0,self.D-v.shape[0]),(0,0)))
            v=(P@v)[:self.D]
        v=v/(np.linalg.norm(v)+1e-9); hv=self.to_hv(v)
        scores={}
        for a in ACTIONS:
            p=self.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
        ex=self.examples[-2000:]
        if ex:
            mat=np.stack([e[0] for e in ex]); acts=[e[1] for e in ex]; sims=(mat@hv)/self.HD; idx=np.argsort(-sims)[:15]
            for i in idx: scores[acts[i]]+=0.2*float(sims[i])
        return max(ACTIONS,key=lambda a:scores[a])

# MLP that can take full-arch representation
class MLPFromVec:
    def __init__(self,in_dim,nh=64,seed=2):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((in_dim,nh)).astype(np.float32)*0.3; self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.3; self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1+self.b1; h=np.tanh(z1); z2=h@self.W2+self.b2; z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum(); return h,p
    def predict(self,x): _,p=self.forward(x); return ACTIONS[int(np.argmax(p))]
    def train_step(self,x,y,lr=0.01):
        h,p=self.forward(x); grad=p.copy(); grad[y]-=1.0
        dW2=np.outer(h,grad); db2=grad; dh=self.W2@grad; dz1=dh*(1-np.tanh(x@self.W1+self.b1)**2)
        self.W1-=lr*np.outer(x,dz1); self.b1-=lr*dz1; self.W2-=lr*dW2; self.b2-=lr*db2

def eval_policy(fn, episodes=40, max_steps=300):
    hits=misses=0; rallies=[]
    for ep in range(episodes):
        s=reset(); max_r=0; r=0
        for _ in range(max_steps):
            a=fn(s); s,hit,miss=step_env(s,a)
            if hit: hits+=1; r+=1; max_r=max(max_r,r)
            if miss: misses+=1; r=0
        rallies.append(max_r)
    return {'hits':hits,'misses':misses,'avg_max_rally':float(np.mean(rallies))}

# 1) train MLP on Pong
mlp=MLP()
for ep in range(200):
    s=reset()
    for _ in range(120):
        x=state_vec(s); a=expert_action(s); mlp.train_step(x,ACTIONS.index(a),0.05); s,_,_=step_env(s,a)

# 2) full model blank, then inject MLP hidden representation into it
full=FullHDCModel(in_dim=6,D=64,HD=2048,seed=0)
# learn a simple projection from MLP hidden (32) -> full model space (D=64) using paired states
Hs=[]; Bs=[]
for ep in range(60):
    s=reset()
    for _ in range(80):
        x=state_vec(s); a=expert_action(s); _,h=mlp.forward(x)
        # target: full model base feature for same state
        base=(x.astype(np.float32)@full.P).astype(np.float32)
        Hs.append(h); Bs.append(base); s,_,_=step_env(s,a)
Hs=np.stack(Hs); Bs=np.stack(Bs)
# least squares map Hs (N,32) -> Bs (N,64)
Wmap, *_ = np.linalg.lstsq(Hs, Bs, rcond=None)  # (32,64)

for ep in range(200):
    s=reset()
    for _ in range(120):
        x=state_vec(s); a=expert_action(s); _,h=mlp.forward(x)
        mapped = (h.astype(np.float32)@Wmap).astype(np.float32)
        mapped = mapped/(np.linalg.norm(mapped)+1e-9)
        hv=full.to_hv(mapped); full.proto[a]+=hv; full.examples.append((hv,a))
        s,_,_=step_env(s,a)

# 3) get full-model own representations and inject/train into MLP
full2=FullHDCModel(in_dim=6,D=64,HD=2048,seed=0)
# collect full-model features
Xf=[]; Ya=[]; Slist=[]
for ep in range(120):
    s=reset()
    for _ in range(80):
        x=state_vec(s); a=expert_action(s); hv,thought=full2.feat(x)
        feat=np.concatenate([thought, hv[:256].astype(np.float32)/256.0])
        Xf.append(feat); Ya.append(ACTIONS.index(a)); Slist.append(x); s,_,_=step_env(s,a)
Xf=np.stack(Xf); Ya=np.array(Ya)
mlp2=MLPFromVec(in_dim=Xf.shape[1],nh=64,seed=2)
for epoch in range(8):
    idx=np.random.permutation(len(Xf))
    for i in idx: mlp2.train_step(Xf[i],Ya[i],lr=0.01)

# evals
random.seed(10); np.random.seed(10)
res_mlp=eval_policy(lambda s: mlp.predict(state_vec(s))[0],40,300)
def predict_full_from_mlp(s):
    x=state_vec(s); _,h=mlp.forward(x)
    mapped=(h.astype(np.float32)@Wmap).astype(np.float32)
    mapped=mapped/(np.linalg.norm(mapped)+1e-9)
    hv=full.to_hv(mapped)
    scores={}
    for a in ACTIONS:
        p=full.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
    ex=full.examples[-2000:]
    if ex:
        mat=np.stack([e[0] for e in ex]); acts=[e[1] for e in ex]; sims=(mat@hv)/full.HD; idx=np.argsort(-sims)[:15]
        for i in idx: scores[acts[i]]+=0.2*float(sims[i])
    return max(ACTIONS,key=lambda a:scores[a])

random.seed(10); np.random.seed(10)
res_mlp_hidden_into_full=eval_policy(predict_full_from_mlp,40,300)
# full own into mlp: need full2 to produce feat at eval
full_eval=FullHDCModel(in_dim=6,D=64,HD=2048,seed=0)
random.seed(10); np.random.seed(10)
res_full_into_mlp=eval_policy(lambda s: mlp2.predict(np.concatenate([full_eval.feat(state_vec(s))[1], full_eval.feat(state_vec(s))[0][:256].astype(np.float32)/256.0])),40,300)

print('Pong injection test')
print('MLP baseline:', res_mlp)
print('MLP hidden injected into blank FULL(HDC+GRM+CTM):', res_mlp_hidden_into_full)
print('FULL(HDC+GRM+CTM) representation into MLP:', res_full_into_mlp)
