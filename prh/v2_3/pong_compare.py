import os, time, math, random
import numpy as np

random.seed(0); np.random.seed(0)

# Simple Pong
W,H=20,12
PADDLE_H=3

def reset():
    return {'bx':W//2,'by':H//2,'vx':1,'vy':random.choice([-1,1]),'py':H//2,'score':0,'miss':0,'rally':0}

def step_env(s, action):
    # action: -1 up,0 stay,1 down
    py=int(np.clip(s['py']+action,1,H-2))
    bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    reward=0.0; done=False
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    # right wall bounce
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    # left paddle
    hit=False
    if bx<=1:
        if abs(by-py)<=1:
            bx=2-bx; vx=abs(vx); reward=1.0; hit=True; s['rally']=s.get('rally',0)+1
        else:
            reward=-1.0; s['miss']=s.get('miss',0)+1; s['rally']=0
            bx,by,vx,vy=W//2,H//2,1,random.choice([-1,1])
    s2=dict(s); s2.update({'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py})
    return s2, reward, hit

def state_vec(s):
    return np.array([s['bx']/W, s['by']/H, s['vx'], s['vy'], s['py']/H, (s['by']-s['py'])/H], dtype=np.float32)

def expert_action(s):
    if s['by']>s['py']: return 1
    if s['by']<s['py']: return -1
    return 0

ACTIONS=[-1,0,1]

# ---------- HDC/associative model (no backprop) ----------
class HDCPolicy:
    def __init__(self, dim=2048, nfeat=6, seed=0):
        self.dim=dim
        rng=np.random.default_rng(seed)
        self.proj=rng.standard_normal((nfeat,dim)).astype(np.float32)/math.sqrt(nfeat)
        self.act_hv={a:np.where(rng.standard_normal(dim)>=0,1, -1).astype(np.float32) for a in ACTIONS}
        # memory: superposed prototype per action + exemplar list
        self.proto={a:np.zeros(dim,dtype=np.float32) for a in ACTIONS}
        self.count={a:0 for a in ACTIONS}
        self.examples=[] # (hv, action)
    def encode(self,x):
        h=x@self.proj
        return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def train(self, x, a):
        hv=self.encode(x)
        self.proto[a]=self.proto[a]+hv
        self.count[a]+=1
        self.examples.append((hv,a))
        if len(self.examples)>5000: self.examples=self.examples[-5000:]
    def predict(self,x):
        hv=self.encode(x)
        # nearest exemplar vote (small k) blended with prototype
        scores={}
        for a in ACTIONS:
            p=self.proto[a]
            n=np.linalg.norm(p)+1e-9
            scores[a]=float(np.dot(hv,p)/n)
        # kNN over recent examples
        if self.examples:
            sims=np.array([float(np.dot(hv,e[0]))/self.dim for e in self.examples])
            idx=np.argsort(-sims)[:25]
            for i in idx:
                a=self.examples[i][1]; scores[a]+=0.15*sims[i]
        return max(ACTIONS, key=lambda a:scores[a])
    def train_loop(self, episodes=300):
        for ep in range(episodes):
            s=reset()
            for _ in range(200):
                x=state_vec(s); a=expert_action(s)
                self.train(x,a)
                s,_,_=step_env(s,a)

# ---------- Neural net baseline (MLP, backprop) ----------
class MLPPolicy:
    def __init__(self, nfeat=6, nh=32, seed=0):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((nfeat,nh)).astype(np.float32)*0.5
        self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.5
        self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1 + self.b1
        h=np.tanh(z1)
        z2=h@self.W2 + self.b2
        z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum()
        return h,p,z1
    def predict(self,x):
        _,p,_=self.forward(x)
        return ACTIONS[int(np.argmax(p))]
    def train_loop(self, episodes=300, lr=0.05):
        # supervised on expert
        for ep in range(episodes):
            s=reset()
            for _ in range(200):
                x=state_vec(s); a=expert_action(s); y=ACTIONS.index(a)
                h,p,z1=self.forward(x)
                # cross entropy gradient
                grad=z2grad=p.copy(); grad[y]-=1.0
                dW2=np.outer(h,grad)
                db2=grad
                dh=self.W2@grad
                dz1=dh*(1-np.tanh(z1)**2)
                dW1=np.outer(x,dz1)
                db1=dz1
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1
                s,_,_=step_env(s,a)

def evaluate(policy, episodes=100, max_steps=400):
    hits=0; misses=0; rallies=[]; total_reward=0.0
    for ep in range(episodes):
        s=reset(); ep_hits=0; ep_rally=0; max_rally=0
        for _ in range(max_steps):
            x=state_vec(s); a=policy.predict(x)
            s,r,hit=step_env(s,a)
            total_reward+=r
            if hit: ep_hits+=1; ep_rally+=1; max_rally=max(max_rally,ep_rally)
            if r<0: misses+=1; ep_rally=0
        hits+=ep_hits; rallies.append(max_rally)
    return {'hits':hits,'misses':misses,'avg_max_rally':float(np.mean(rallies)),'median_max_rally':float(np.median(rallies)),'total_reward':float(total_reward)}

def main():
    # train both
    hdc=HDCPolicy(dim=2048,seed=0)
    mlp=MLPPolicy(nh=32,seed=0)
    t0=time.perf_counter(); hdc.train_loop(episodes=400); hdc_time=time.perf_counter()-t0
    t0=time.perf_counter(); mlp.train_loop(episodes=400,lr=0.05); mlp_time=time.perf_counter()-t0

    # evaluate
    random.seed(1); np.random.seed(1)
    hdc_res=evaluate(hdc,episodes=100,max_steps=500)
    random.seed(1); np.random.seed(1)
    mlp_res=evaluate(mlp,episodes=100,max_steps=500)

    print('PONG COMPARISON (train episodes=400, eval episodes=100)')
    print('HDC/associative (no backprop) train_time_s=',round(hdc_time,3))
    print('  ',hdc_res)
    print('MLP neural net (backprop) train_time_s=',round(mlp_time,3))
    print('  ',mlp_res)

    # also show a short play trace
    print('\nHDC play sample:')
    random.seed(2); np.random.seed(2); s=reset()
    for i in range(30):
        a=hdc.predict(state_vec(s)); s,r,hit=step_env(s,a)
        if i%5==0: print(' t',i,'ball',s['bx'],s['by'],'paddle',s['py'],'action',a,'reward',r)
    print('MLP play sample:')
    random.seed(2); np.random.seed(2); s=reset()
    for i in range(30):
        a=mlp.predict(state_vec(s)); s,r,hit=step_env(s,a)
        if i%5==0: print(' t',i,'ball',s['bx'],s['by'],'paddle',s['py'],'action',a,'reward',r)

if __name__=='__main__':
    main()
