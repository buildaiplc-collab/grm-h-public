import numpy as np, random

def to_padic_digits(val, p=7, K=8):
    v=int(val) % (p**K)
    digs=[]
    for _ in range(K):
        digs.append(v % p); v//=p
    return np.array(digs,dtype=np.int16)

def padic_dist(a,b,p=7):
    # ultrametric: first difference at coarse level => larger distance
    for i,(da,db) in enumerate(zip(a,b)):
        if int(da)!=int(db): return 1.0/(i+1)
        return 0.0

class PAdicNLM:
    def __init__(self, in_dim=8, p=7, K=8, seed=0):
        self.in_dim=in_dim; self.p=p; self.K=K
        rng=np.random.default_rng(seed)
        self.w = rng.integers(0,p,size=(in_dim,K),dtype=np.int16)
        self.bias = rng.integers(0,p,size=(K,),dtype=np.int16)
    def forward(self, x_digits):
        # x_digits: (in_dim, K) or flattened hierarchical code
        x=np.asarray(x_digits)
        if x.ndim==1:
            x = np.pad(x,(0,max(0,self.in_dim*self.K-len(x))))[:self.in_dim*self.K].reshape(self.in_dim,self.K)
        out=np.zeros(self.K,dtype=np.int16)
        for k in range(self.K):
            s=int(self.bias[k])
            for i in range(min(self.in_dim,x.shape[0])):
                s += int(self.w[i,k]) * (int(x[i,k])+1)
            out[k]=s % self.p
        return out
    def update(self, x_digits, target):
        pred=self.forward(x_digits)
        x=np.asarray(x_digits)
        if x.ndim==1:
            x = np.pad(x,(0,max(0,self.in_dim*self.K-len(x))))[:self.in_dim*self.K].reshape(self.in_dim,self.K)
        for k in range(self.K):
            err=(int(target[k]) - int(pred[k])) % self.p
            if err==0: continue
            self.bias[k] = (int(self.bias[k]) + err) % self.p
            for i in range(min(self.in_dim,x.shape[0])):
                self.w[i,k] = (int(self.w[i,k]) + err*((int(x[i,k])%self.p)+1)) % self.p
        return pred

class PAdicCTM:
    def __init__(self, in_dim=8, n_slots=4, p=7, K=8, ticks=2, seed=0):
        self.p=p; self.K=K; self.ticks=ticks; self.n_slots=n_slots; self.in_dim=in_dim
        self.slots=[PAdicNLM(in_dim=in_dim,p=p,K=K,seed=seed+i) for i in range(n_slots)]
        self.memory = {} # stable input key -> target
        self.reset()
    def reset(self): self.state=np.zeros((self.n_slots,self.K),dtype=np.int16)
    def _key(self, arr): return tuple(int(x) for x in np.asarray(arr).ravel())
    def encode_embedding(self, emb, levels=None):
        """Hierarchical p-adic code from embedding.
        Coarse levels capture broad/global structure; fine levels capture detail."""
        e=np.asarray(emb,dtype=np.float32).ravel()
        if e.size==0: e=np.zeros(8,dtype=np.float32)
        # normalize
        e = e / (np.linalg.norm(e)+1e-9)
        # split embedding into coarse->fine chunks
        L=self.K
        chunks=np.array_split(e, L)
        code=np.zeros((self.in_dim,self.K),dtype=np.int16)
        for k,chunk in enumerate(chunks):
            # each level gets a p-adic digit summary (hierarchical)
            m=float(np.mean(chunk)) if len(chunk) else 0.0
            s=float(np.std(chunk)) if len(chunk) else 0.0
            v=(np.tanh(m)*0.5+0.5)
            v2=(np.tanh(s)*0.5+0.5)
            code[0,k]=int(np.clip(round(v*(self.p-1)),0,self.p-1))
            code[1,k]=int(np.clip(round(v2*(self.p-1)),0,self.p-1))
            # fill remaining dims with local chunk projections
            for i in range(2,self.in_dim):
                idx=min(i-2, len(chunk)-1)
                vv=float(chunk[idx]) if len(chunk) else 0.0
                code[i,k]=int(np.clip(round((np.tanh(vv)*0.5+0.5)*(self.p-1)),0,self.p-1))
        return code
    def _inp_key(self, inp_vec, ctx_vec=None):
        inp=self.encode_embedding(inp_vec)
        ctx=self.encode_embedding(ctx_vec) if ctx_vec is not None else np.zeros_like(inp)
        # stable key: coarse prefix + some fine
        combo=(inp + ctx) % self.p
        # use first 2 dims across all levels (hierarchical)
        return tuple(combo[:2,:].ravel().tolist())
    def run(self, inp_vec, ctx_vec=None):
        inp=self.encode_embedding(inp_vec)
        ctx=self.encode_embedding(ctx_vec) if ctx_vec is not None else np.zeros_like(inp)
        x=(0.7*inp + 0.3*ctx) % self.p
        for _ in range(self.ticks):
            for i,slot in enumerate(self.slots):
                sfeat=self.state[i].reshape(1,-1).repeat(self.in_dim,axis=0) % self.p
                mix=((x + 0.3*sfeat) % self.p).astype(np.int16)
                self.state[i]=slot.forward(mix)
        thought=np.zeros(self.K,dtype=np.int16)
        for k in range(self.K):
            vals=[int(self.state[i,k]) for i in range(self.n_slots)]
            thought[k]=max(set(vals), key=vals.count)
        return thought
    def predict_next(self, inp_vec, ctx_vec=None):
        if not self.memory: return None
        k=self._inp_key(inp_vec,ctx_vec)
        if k in self.memory: return np.array(self.memory[k],dtype=np.int16)
        # hierarchical nearest fallback: compare coarse first
        best=None; bestd=1e9
        for mk,mv in self.memory.items():
            ma=np.array(mk,dtype=np.int16); kb=np.array(k,dtype=np.int16)
            d=padic_dist(ma,kb,self.p) + 0.001*np.sum(ma!=kb)
            if d<bestd: bestd=d; best=mv
        return np.array(best,dtype=np.int16)
    def observe(self, inp_vec, ctx_vec, target_code):
        self.run(inp_vec,ctx_vec)
        target=to_padic_digits(target_code,self.p,self.K)
        pred=self.predict_next(inp_vec,ctx_vec)
        ok = pred is not None and np.array_equal(pred,target)
        if not ok:
            x=self.encode_embedding(inp_vec)
            for slot in self.slots:
                slot.update(x, target)
            self.memory[self._inp_key(inp_vec,ctx_vec)] = self._key(target)
        return ok

if __name__=='__main__':
    random.seed(0); np.random.seed(0)
    ct=PAdicCTM(in_dim=8,n_slots=4,p=7,K=8,ticks=2,seed=0)
    # embedding-based toy task
    base=np.random.randn(32).astype(np.float32)
    def emb_for(code):
        rng=np.random.default_rng(code*100+7); return base*0.1 + rng.standard_normal(32).astype(np.float32)*0.5
    transitions={(0,1):2,(1,2):3,(2,3):4,(3,4):0,(4,0):1,(0,2):3,(2,4):1,(4,1):3,(1,3):0,(3,0):2}
    states=list(transitions.keys())
    def eval_acc(model):
        ok=0;n=0
        for a,b in states*10:
            model.reset()
            pred=model.predict_next(emb_for(a),emb_for(b))
            target=to_padic_digits(transitions[(a,b)],model.p,model.K)
            if pred is not None and np.array_equal(pred,target): ok+=1
            n+=1
        return ok/max(1,n)
    print('before',round(eval_acc(ct),3))
    for ep in range(10):
        for a,b in states*20:
            ct.observe(emb_for(a), emb_for(b), transitions[(a,b)])
        print('epoch',ep+1,'after',round(eval_acc(ct),3), 'mem', len(ct.memory))
