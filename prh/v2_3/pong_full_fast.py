import numpy as np, random, math, sys, os
from numba import njit
random.seed(0); np.random.seed(0)
W,H=20,12
ACTIONS=np.array([-1,0,1],dtype=np.int32)

@njit(cache=True)
def step_env_nb(bx,by,vx,vy,py,action):
    py = py + action
    if py < 1: py=1
    if py > H-2: py=H-2
    bx = bx + vx; by = by + vy
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    hit=False; miss=False
    if bx<=1:
        if abs(by-py)<=1:
            bx=2-bx; vx=abs(vx); hit=True
        else:
            miss=True; bx,by,vx,vy=W//2,H//2,1,1
    if bx<0: bx=0
    if bx>W-1: bx=W-1
    if by<0: by=0
    if by>H-1: by=H-1
    if vx>1: vx=1
    if vx<-1: vx=-1
    if vy>1: vy=1
    if vy<-1: vy=-1
    return bx,by,vx,vy,py,hit,miss

@njit(cache=True)
def expert(bx,by,vx,vy,py):
    if by>py: return 1
    if by<py: return -1
    return 0

@njit(cache=True)
def feat_one(bx,by,vx,vy,py,P2,RP,Wx,Wh,bh):
    # base
    x=np.array([bx/W, by/H, vx, vy, py/H, (by-py)/H], dtype=np.float32)
    base = x @ P2  # (D,)
    D=base.shape[0]
    # CTM-like recurrent thought
    hstate=np.zeros(Wx.shape[0],dtype=np.float32)
    for step in range(4):
        inp=np.zeros(Wx.shape[1],dtype=np.float32)
        inp[:D]=base
        inp[D:2*D]=hstate[:D]
        hstate=np.tanh((Wx @ inp + bh + np.float32(0.1)*hstate)).astype(np.float32)
    thought=hstate[:D].copy()
    # normalize
    n=np.sqrt((thought*thought).sum())+1e-9; thought=thought/n
    n=np.sqrt((base*base).sum())+1e-9; base=base/n
    # GRM-like context (simple matrix product stats)
    m = base.reshape(8,16)  # D=128
    ctx = (m.T @ m).astype(np.float32).ravel()[:D]
    n=np.sqrt((ctx*ctx).sum())+1e-9; ctx=ctx/n
    # HDC
    hv = thought @ RP  # (2048,)
    out=np.empty(D+D+D+hv.shape[0],dtype=np.float32)
    out[:D]=base; out[D:2*D]=thought; out[2*D:3*D]=ctx
    out[3*D:]=np.where(hv>=0,1.0,-1.0).astype(np.float32)
    return out

@njit(cache=True)
def build_dataset(P2,RP,Wx,Wh,bh,episodes,steps):
    D=P2.shape[1]; HD=RP.shape[1]; F=D*3+HD
    X=np.empty((episodes*steps,F),dtype=np.float32)
    Y=np.empty((episodes*steps,),dtype=np.int32)
    k=0
    for ep in range(episodes):
        bx,by,vx,vy,py=W//2,H//2,1,1,H//2
        for t in range(steps):
            a=expert(bx,by,vx,vy,py)
            X[k]=feat_one(bx,by,vx,vy,py,P2,RP,Wx,Wh,bh)
            Y[k]=0 if a==-1 else (1 if a==0 else 2)
            bx,by,vx,vy,py,hit,miss=step_env_nb(bx,by,vx,vy,py,a)
            k+=1
    return X,Y

@njit(cache=True)
def train_linear(X,Y,epochs,lr):
    N,F=X.shape
    Wlin=np.zeros((F,3),dtype=np.float32)
    b=np.zeros(3,dtype=np.float32)
    for epoch in range(epochs):
        idx=np.arange(N)
        np.random.shuffle(idx)
        for j in range(N):
            i=idx[j]; x=X[i]; y=Y[i]
            z=x@Wlin+b
            m=z.max(); ez=np.exp(z-m); p=ez/ez.sum()
            # grad
            for c in range(3):
                g=p[c] - (1.0 if c==y else 0.0)
                b[c]-=lr*g
                for f in range(F):
                    Wlin[f,c]-=lr*g*x[f]
    return Wlin,b

@njit(cache=True)
def eval_policy(Wlin,b,P2,RP,Wx,Wh,bh,episodes,steps):
    hits=0; misses=0
    rallies=np.zeros(episodes,dtype=np.int32)
    for ep in range(episodes):
        bx,by,vx,vy,py=W//2,H//2,1,1,H//2
        max_rally=0; rally=0
        for t in range(steps):
            f=feat_one(bx,by,vx,vy,py,P2,RP,Wx,Wh,bh)
            z=f@Wlin+b
            ai=0
            if z[1]>z[ai]: ai=1
            if z[2]>z[ai]: ai=2
            a=-1 if ai==0 else (0 if ai==1 else 1)
            bx,by,vx,vy,py,hit,miss=step_env_nb(bx,by,vx,vy,py,a)
            if hit: hits+=1; rally+=1
            if rally>max_rally: max_rally=rally
            if miss: misses+=1; rally=0
        rallies[ep]=max_rally
    return hits,misses,rallies

def main():
    D=128; HD=2048
    rng=np.random.default_rng(1)
    P2=rng.standard_normal((6,D)).astype(np.float32)/math.sqrt(6)
    RP=rng.standard_normal((D,HD)).astype(np.float32)/math.sqrt(D)
    # CTM weights
    Wx=rng.standard_normal((D,2*D)).astype(np.float32)*0.2
    Wh=rng.standard_normal((D,D)).astype(np.float32)*0.1
    bh=np.zeros(D,dtype=np.float32)
    print('building dataset...')
    X,Y=build_dataset(P2,RP,Wx,Wh,bh,60,120)
    print('train...',X.shape)
    Wlin,b=train_linear(X,Y,5,0.01)
    print('eval...')
    hits,misses,rallies=eval_policy(Wlin,b,P2,RP,Wx,Wh,bh,50,400)
    print('FULL ARCH (HDC+GRM-like+CTM-like, numba) + trained linear readout')
    print({'hits':int(hits),'misses':int(misses),'avg_max_rally':float(np.mean(rallies)),'median_max_rally':float(np.median(rallies)),'feature_dim':int(X.shape[1])})

if __name__=='__main__':
    main()
