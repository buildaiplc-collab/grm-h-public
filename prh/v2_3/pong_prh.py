import numpy as np, random, math
random.seed(0); np.random.seed(0)
W,H=20,12
def reset(): return {'bx':W//2,'by':H//2,'vx':1,'vy':random.choice([-1,1]),'py':H//2}
def step_env(s, action):
    py=int(np.clip(s['py']+action,1,H-2))
    bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    if bx<=1:
        if abs(by-py)<=1: bx=2-bx; vx=abs(vx)
        else: bx,by,vx,vy=W//2,H//2,1,random.choice([-1,1])
    return {'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py}
def state_vec(s): return np.array([s['bx']/W,s['by']/H,s['vx'],s['vy'],s['py']/H,(s['by']-s['py'])/H],dtype=np.float32)
def expert_action(s): return 1 if s['by']>s['py'] else (-1 if s['by']<s['py'] else 0)
ACTIONS=[-1,0,1]

# HDC encoder
class HDCEnc:
    def __init__(self,dim=1024,nfeat=6,seed=0):
        rng=np.random.default_rng(seed); self.proj=rng.standard_normal((nfeat,dim)).astype(np.float32)/math.sqrt(nfeat)
    def encode(self,X): H=X@self.proj; return np.where(H>=0,1.0,-1.0).astype(np.float32)

# MLP
class MLP:
    def __init__(self,nfeat=6,nh=32,seed=1):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((nfeat,nh)).astype(np.float32)*0.5; self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.5; self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1+self.b1; h=np.tanh(z1); z2=h@self.W2+self.b2; z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum(); return h,p,z1
    def train(self,episodes=300,lr=0.05):
        for ep in range(episodes):
            s=reset()
            for _ in range(200):
                x=state_vec(s); y=ACTIONS.index(expert_action(s)); h,p,z1=self.forward(x)
                grad=p.copy(); grad[y]-=1.0
                dW2=np.outer(h,grad); db2=grad; dh=self.W2@grad; dz1=dh*(1-np.tanh(z1)**2)
                self.W1-=lr*np.outer(x,dz1); self.b1-=lr*dz1; self.W2-=lr*dW2; self.b2-=lr*db2
                s=step_env(s,expert_action(s))

# collect same states
def collect(n=800,seed=2):
    random.seed(seed); np.random.seed(seed)
    X=[]; s=reset()
    for _ in range(n):
        X.append(state_vec(s)); s=step_env(s, expert_action(s))
    return np.stack(X).astype(np.float32)

def center_gram(K): n=K.shape[0]; H=np.eye(n)-np.ones((n,n))/n; return H@K@H
def linear_cka(X,Y):
    Kx=center_gram(X@X.T); Ky=center_gram(Y@Y.T)
    num=np.sum(Kx*Ky); den=math.sqrt(np.sum(Kx*Kx)*np.sum(Ky*Ky))+1e-12; return float(num/den)
def rsa(X,Y):
    # correlation of pairwise cosine distance vectors
    def pd(X):
        Xn=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9); S=Xn@Xn.T; iu=np.triu_indices(len(X),1); return 1-S[iu]
    a=pd(X); b=pd(Y); a=(a-a.mean())/(a.std()+1e-9); b=(b-b.mean())/(b.std()+1e-9); return float(np.dot(a,b)/len(a))
def procrustes_fit_eval(X,Y,fit=500):
    # align X->Y on fit, eval on rest
    Xf,Yf=X[:fit],Y[:fit]; Xt,Yt=X[fit:],Y[fit:]
    Xfc=Xf-Xf.mean(0); Yfc=Yf-Yf.mean(0)
    U,S,Vt=np.linalg.svd(Xfc.T@Yfc, full_matrices=False); R=U@Vt
    Xta=(Xt-Xf.mean(0))@R; Yte=Yt-Yf.mean(0)
    # retrieval: nearest in aligned space
    def nn_acc(A,B):
        An=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-9); Bn=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-9)
        S=An@Bn.T; pred=np.argmax(S,axis=1); return float(np.mean(pred==np.arange(len(A))))
    # unaligned baseline: project A with random map to Y dim
    rng=np.random.default_rng(0); P=rng.standard_normal((X.shape[1],Y.shape[1])).astype(np.float32)/math.sqrt(X.shape[1])
    Xtu=(Xt-Xf.mean(0))@P
    return {'retrieval_aligned':nn_acc(Xta,Yte),'retrieval_unaligned_randomproj':nn_acc(Xtu,Yte)}

def main():
    X=collect(900,seed=2)
    hdc=HDCEnc(dim=1024,seed=0); A=hdc.encode(X).astype(np.float32)
    mlp=MLP(); mlp.train(episodes=400,lr=0.05)
    B=np.stack([mlp.forward(x)[0] for x in X]).astype(np.float32) # hidden layer
    # random baseline
    R=np.random.default_rng(9).standard_normal(B.shape).astype(np.float32)

    print('PRH in Pong (same states, HDC repr vs MLP hidden repr)')
    print('N=',len(X))
    print('HDC dim=',A.shape[1],'MLP hidden dim=',B.shape[1])
    print('CKA(HDC,MLP)=',linear_cka(A,B))
    print('CKA(HDC,Random)=',linear_cka(A,R))
    print('RSA(HDC,MLP)=',rsa(A,B))
    print('RSA(HDC,Random)=',rsa(A,R))
    p=procrustes_fit_eval(A,B,fit=500)
    print('Procrustes retrieval aligned=',p['retrieval_aligned'],'unaligned_randomproj=',p['retrieval_unaligned_randomproj'])
    # also two random HDCs (same model family control)
    A2=HDCEnc(dim=1024,seed=99).encode(X).astype(np.float32)
    print('Control CKA(HDC,HDC_different_seed)=',linear_cka(A,A2))
    print('Control RSA(HDC,HDC_different_seed)=',rsa(A,A2))

if __name__=='__main__': main()
