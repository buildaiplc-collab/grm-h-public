import numpy as np, random, math
random.seed(0); np.random.seed(0)

# Simple Breakout
W,H=12,10
BRICK_ROWS=2
ACTIONS=[-1,0,1]

def make_bricks():
    b=np.zeros((BRICK_ROWS,W),dtype=np.int32)
    b[:,:]=1
    return b

def reset():
    return {'bx':W//2,'by':H-3,'vx':random.choice([-1,1]),'vy':-1,'py':W//2,'bricks':make_bricks(),'alive':True}

def step_env(s,a):
    py=int(np.clip(s['py']+a,1,W-2))
    bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    bricks=s['bricks'].copy()
    score=0.0; hit_paddle=False; broke=False
    if bx<=0: bx=-bx; vx=-vx
    if bx>=W-1: bx=2*(W-1)-bx; vx=-vx
    if by<=0: by=-by; vy=-vy
    # brick collision
    if 0<=by<BRICK_ROWS and 0<=bx<W and bricks[by,bx]==1:
        bricks[by,bx]=0; vy=-vy; by=by+vy; score=1.0; broke=True
    # paddle
    if by>=H-2:
        if abs(bx-py)<=1:
            by=(H-2)-(by-(H-2)); vy=-abs(vy); hit_paddle=True
            # angle based on where it hits
            if bx<py: vx=-1
            elif bx>py: vx=1
        else:
            return {'bx':W//2,'by':H-3,'vx':random.choice([-1,1]),'vy':-1,'py':W//2,'bricks':bricks,'alive':bricks.sum()>0}, -1.0, False, bricks.sum()==0
    ns={'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py,'bricks':bricks,'alive':bricks.sum()>0}
    return ns, score, hit_paddle or broke, bricks.sum()==0

def state_vec(s):
    # ball + paddle + brick count + relative
    bricks=s['bricks']
    top=sum(bricks[0]); bot=sum(bricks[1]) if bricks.shape[0]>1 else 0
    return np.array([s['bx']/W, s['by']/H, s['vx'], s['vy'], s['py']/W, (s['bx']-s['py'])/W, top/W, bot/W], dtype=np.float32)

def expert_action(s):
    # simple: follow ball when coming down, else center-ish
    target=s['bx']
    if s['py']<target: return 1
    if s['py']>target: return -1
    return 0

class MLP:
    def __init__(self,nfeat=8,nh=32,seed=1):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((nfeat,nh)).astype(np.float32)*0.5; self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.5; self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1+self.b1; h=np.tanh(z1); z2=h@self.W2+self.b2; z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum(); return h,p
    def predict(self,x): h,p=self.forward(x); return ACTIONS[int(np.argmax(p))], h
    def train_step(self,x,y,lr=0.05):
        h,p=self.forward(x); grad=p.copy(); grad[y]-=1.0
        dW2=np.outer(h,grad); db2=grad; dh=self.W2@grad; dz1=dh*(1-np.tanh(x@self.W1+self.b1)**2)
        dW1=np.outer(x,dz1); db1=dz1
        self.W1-=lr*dW1; self.b1-=lr*db1; self.W2-=lr*dW2; self.b2-=lr*db2

class HDCLoader:
    def __init__(self, in_dim=32, dim=2048, seed=0):
        self.dim=dim
        rng=np.random.default_rng(seed)
        self.proj=rng.standard_normal((in_dim,dim)).astype(np.float32)/math.sqrt(in_dim)
        self.proto={a:np.zeros(dim,dtype=np.float32) for a in ACTIONS}
        self.examples=[]
    def encode(self, h):
        x=h.astype(np.float32)@self.proj
        return np.where(x>=0,1.0,-1.0).astype(np.float32)
    def load(self, h, a):
        hv=self.encode(h)
        self.proto[a]+=hv
        self.examples.append((hv,a))
        if len(self.examples)>6000: self.examples=self.examples[-6000:]
    def predict(self,h):
        hv=self.encode(h)
        scores={}
        for a in ACTIONS:
            p=self.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
        ex=self.examples[-2000:]
        if ex:
            mat=np.stack([e[0] for e in ex])
            acts=[e[1] for e in ex]
            sims=(mat@hv)/self.dim
            idx=np.argsort(-sims)[:25]
            for i in idx: scores[acts[i]]+=0.2*float(sims[i])
        return max(ACTIONS,key=lambda a:scores[a])

def evaluate(policy_fn, episodes=50, max_steps=300):
    hits=0; misses=0; bricks_broken=0; wins=0
    for ep in range(episodes):
        s=reset(); start_bricks=s['bricks'].sum()
        for _ in range(max_steps):
            a=policy_fn(s)
            s,r,hit,won=step_env(s,a)
            if r>0: bricks_broken+=1
            if hit and r>=0: hits+=1
            if r<0: misses+=1
            if won or s['bricks'].sum()==0: wins+=1; break
    return {'hits':hits,'misses':misses,'bricks_broken':bricks_broken,'wins':wins,'episodes':episodes}

# train MLP
mlp=MLP()
for ep in range(300):
    s=reset()
    for _ in range(120):
        x=state_vec(s); a=expert_action(s); mlp.train_step(x,ACTIONS.index(a),lr=0.05); s,_,_,_=step_env(s,a)

# load MLP hidden states into HDC
hdc=HDCLoader(in_dim=32,dim=2048,seed=0)
for ep in range(300):
    s=reset()
    for _ in range(120):
        x=state_vec(s); a=expert_action(s); _,h=mlp.forward(x); hdc.load(h,a); s,_,_,_=step_env(s,a)

# evaluate
random.seed(10); np.random.seed(10)
mlp_res=evaluate(lambda s: mlp.predict(state_vec(s))[0], episodes=60, max_steps=400)
random.seed(10); np.random.seed(10)
hdc_res=evaluate(lambda s: hdc.predict(mlp.forward(state_vec(s))[0]), episodes=60, max_steps=400)
# also raw-state HDC for control
class HDCRaw:
    def __init__(self,nfeat=8,dim=2048,seed=0):
        rng=np.random.default_rng(seed); self.proj=rng.standard_normal((nfeat,dim)).astype(np.float32)/math.sqrt(nfeat); self.dim=dim
        self.proto={a:np.zeros(dim,dtype=np.float32) for a in ACTIONS}; self.examples=[]
    def encode(self,x): h=x.astype(np.float32)@self.proj; return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def train(self,x,a): hv=self.encode(x); self.proto[a]+=hv; self.examples.append((hv,a))
    def predict(self,x):
        hv=self.encode(x); scores={}
        for a in ACTIONS:
            p=self.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
        ex=self.examples[-2000:]
        if ex:
            mat=np.stack([e[0] for e in ex]); acts=[e[1] for e in ex]; sims=(mat@hv)/self.dim; idx=np.argsort(-sims)[:25]
            for i in idx: scores[acts[i]]+=0.2*float(sims[i])
        return max(ACTIONS,key=lambda a:scores[a])
rawhdc=HDCRaw()
for ep in range(300):
    s=reset()
    for _ in range(120):
        x=state_vec(s); a=expert_action(s); rawhdc.train(x,a); s,_,_,_=step_env(s,a)
random.seed(10); np.random.seed(10)
raw_res=evaluate(lambda s: rawhdc.predict(state_vec(s)), episodes=60, max_steps=400)

print('BREAKOUT (simple) - 60 eval episodes')
print('MLP (backprop):', mlp_res)
print('HDC loaded from MLP hidden (no backprop in HDC):', hdc_res)
print('HDC raw-state baseline (no backprop):', raw_res)
