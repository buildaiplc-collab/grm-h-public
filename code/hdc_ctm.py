import numpy as np, math, random

class HDCCtm:
    """HDC-based Continuous Thought Machine (no neural backprop)."""
    def __init__(self, dim=128, n_slots=16, hd=2048, ticks=4, seed=0):
        self.dim=dim; self.n_slots=n_slots; self.hd=hd; self.ticks=ticks
        rng=np.random.default_rng(seed)
        self.P = rng.standard_normal((dim, hd)).astype(np.float32) / math.sqrt(dim)
        self.slot_role = np.where(rng.standard_normal((n_slots, hd))>=0,1.0,-1.0).astype(np.float32)
        self.mix = np.where(rng.standard_normal((n_slots, hd))>=0,1.0,-1.0).astype(np.float32)
        # HDC associative memory: bundled key->value bindings
        self.mem = np.zeros(hd, dtype=np.float32)
        self.mem_n = 0
        self.reset()
    def reset(self):
        self.state = np.zeros((self.n_slots, self.hd), dtype=np.float32)
        self.hist = []
    def hv(self, x):
        x=np.asarray(x,dtype=np.float32).ravel()
        x=np.pad(x,(0,max(0,self.dim-x.shape[0])))[:self.dim]
        h = x @ self.P
        return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def bind(self,a,b): return (a*b).astype(np.float32)
    def bundle(self,vecs):
        s=np.sum(np.stack(vecs,axis=0),axis=0)
        s=np.where(np.abs(s)<1e-6, 1.0, s)
        return np.where(s>=0,1.0,-1.0).astype(np.float32)
    def permute(self,h,k=1): return np.roll(h,k)
    def sync_latent(self):
        if not self.hist: return np.zeros(self.hd,dtype=np.float32)
        z=self.hist[-1]
        pairs=[self.bind(z[i], z[(i+1)%self.n_slots]) for i in range(min(self.n_slots,8))]
        return self.bundle(pairs)
    def step(self, inp_hv, ctx_hv=None):
        ctx = np.zeros(self.hd,dtype=np.float32) if ctx_hv is None else ctx_hv.astype(np.float32)
        new=np.zeros_like(self.state)
        for i in range(self.n_slots):
            prev=self.state[i]
            hist_prev=self.hist[-1][i] if self.hist else np.zeros(self.hd,dtype=np.float32)
            msg = self.bundle([inp_hv, self.bind(self.slot_role[i], ctx), self.permute(prev, i+1), hist_prev])
            # memory-informed prediction (HDC unbind)
            pred = self.bind(msg, np.where(self.mem>=0,1.0,-1.0).astype(np.float32)) if self.mem_n>0 else msg
            new[i]=self.bundle([msg,pred,self.bind(prev,self.mix[i])]) if np.linalg.norm(prev)>0 else self.bundle([msg,pred,self.mix[i]])
        self.state=new; self.hist.append(self.state.copy())
        if len(self.hist)>8: self.hist=self.hist[-8:]
        return self.state
    def run(self, inp_vec, ctx_vec=None, ticks=None):
        inp=self.hv(inp_vec); ctx=self.hv(ctx_vec) if ctx_vec is not None else np.zeros(self.hd,dtype=np.float32)
        for _ in range(self.ticks if ticks is None else ticks): self.step(inp,ctx)
        return self.bundle([self.state.mean(axis=0), self.sync_latent(), self.bind(inp, self.slot_role[0])])
    def predict_next(self, thought_hv):
        if self.mem_n==0:
            return None
        # unbind: predicted target ~= bind(thought, mem)
        pred = self.bind(thought_hv, np.where(self.mem>=0,1.0,-1.0).astype(np.float32))
        return pred
    def observe(self, thought_hv, target_hv, lr=1.0):
        pred=self.predict_next(thought_hv)
        if pred is None:
            sim = -1.0
        else:
            sim=float(np.dot(pred,target_hv)/self.hd)
        # prediction-error driven local update
        # store binding thought->target; if wrong, add more strongly
        weight = 1.0 if sim < 0.3 else 0.2
        self.mem = self.mem + weight * self.bind(thought_hv, target_hv)
        self.mem_n += 1
        # keep bounded
        if self.mem_n % 50 == 0:
            self.mem = np.clip(self.mem, -20, 20)
        return sim

if __name__=='__main__':
    random.seed(0); np.random.seed(0)
    ct=HDCCtm(dim=32,n_slots=8,hd=1024,ticks=3,seed=0)
    seqs=[]
    for k in range(120):
        a=np.random.randn(32).astype(np.float32)
        b=a + 0.3*np.ones(32,dtype=np.float32)
        c=b - 0.15*np.ones(32,dtype=np.float32)
        d=c + 0.2*np.ones(32,dtype=np.float32)
        seq=[x+0.01*np.random.randn(32).astype(np.float32) for x in [a,b,c,d,a,b]]
        seqs.append(seq)
    def eval_acc(model):
        ok=0;n=0; total=0
        for seq in seqs[90:]:
            model.reset()
            for i in range(len(seq)-1):
                thought=model.run(seq[i], ctx_vec=seq[i-1] if i>0 else None)
                pred=model.predict_next(thought)
                targ=model.hv(seq[i+1])
                negs=[model.hv(seqs[j][(i+1)%len(seqs[j])]) for j in random.sample(range(90),5)]
                if pred is None:
                    n+=1; continue
                sims=[float(np.dot(pred,targ)/model.hd)] + [float(np.dot(pred,nv)/model.hd) for nv in negs]
                ok += 1 if int(np.argmax(sims))==0 else 0
                n+=1
        return ok/max(1,n)
    print('before',round(eval_acc(ct),3))
    for ep in range(6):
        for seq in seqs[:90]:
            ct.reset()
            for i in range(len(seq)-1):
                thought=ct.run(seq[i], ctx_vec=seq[i-1] if i>0 else None)
                targ=ct.hv(seq[i+1])
                ct.observe(thought,targ,lr=1.0)
        print('epoch',ep+1,'after',round(eval_acc(ct),3))
