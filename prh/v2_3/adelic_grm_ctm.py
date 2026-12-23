import numpy as np, math, random, os, sys
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2'))
from grm1_core import GRM1Core

def l2(x):
    x=np.asarray(x,dtype=np.float32).ravel(); n=np.linalg.norm(x)+1e-9; return x/n

def p_prefix(emb,p=7,K=4):
    e=l2(emb); chunks=np.array_split(e,K)
    return tuple(int(np.clip(round((np.tanh(float(np.mean(c)))*0.5+0.5)*(p-1)),0,p-1)) for c in chunks)

class AdelicGRMCTM:
    """Adelic CTM: real embeddings + p-adic hierarchical routing + GRM context.
    - Real side: continuous embedding vectors.
    - p-adic side: coarse->fine prefix routing.
    - GRM: relational/context matrix state.
    - Learning: local prediction-error memory updates (no backprop).
    """
    def __init__(self, dim=64, p=7, K=4, seed=0):
        self.dim=dim; self.p=p; self.K=K
        self.grm=GRM1Core(decay_a=0.5, decay_b=0.85)
        self.mem = {} # p-adic prefix -> list of (real_ctx, target_vec/label)
        self.reset()
    def reset(self):
        self.grm.reset_context(); self.last=None
    def _ctx(self, x):
        x=l2(x)
        m,_=self.grm.matrices_from_vector(x)
        if m: self.grm.update_context(m[0])
        flat=self.grm.ctxB.astype(np.float32).ravel()
        g=np.zeros(self.dim,dtype=np.float32); n=min(self.dim,flat.size); g[:n]=flat[:n]
        g=l2(g)
        base = self.last if self.last is not None else x
        ctx=l2(0.45*x + 0.25*g + 0.30*base)
        self.last=x.copy()
        return ctx
    def predict_vec(self, x):
        ctx=self._ctx(x)
        k=p_prefix(ctx,self.p,self.K)
        if k not in self.mem or len(self.mem[k])==0:
            # fallback nearest prefix
            if not self.mem: return None, ctx, k
            bestk=min(self.mem.keys(), key=lambda mk: sum(abs(a-b) for a,b in zip(mk,k)))
            items=self.mem[bestk]
        else:
            items=self.mem[k]
        xs,ys=zip(*items)
        X=np.stack(xs); sims=X@ctx/(np.linalg.norm(X,axis=1)+1e-9)
        return ys[int(np.argmax(sims))].copy(), ctx, k
    def observe_vec(self, x, target):
        pred, ctx, k = self.predict_vec(x) # updates GRM state too
        # store in routed branch
        self.mem.setdefault(k,[]).append((ctx.copy(), l2(target)))
        # keep bounded
        if len(self.mem[k])>200: self.mem[k]=self.mem[k][-150:]
        ok = pred is not None and float(np.dot(l2(pred), l2(target)))>0.8
        return ok
    def predict_label(self, x, decode_fn):
        pred, ctx, k = self.predict_vec(x)
        if pred is None: return None, ctx, k
        return decode_fn(pred), ctx, k
    def observe_label(self, x, target_vec, label=None):
        return self.observe_vec(x,target_vec)

if __name__=='__main__':
    random.seed(0); np.random.seed(0)
    model=AdelicGRMCTM(dim=32,p=7,K=4,seed=0)
    base=np.random.randn(32).astype(np.float32)
    def emb_for(code):
        rng=np.random.default_rng(code*100+7); return base*0.1 + rng.standard_normal(32).astype(np.float32)*0.5
    transitions={(0,1):2,(1,2):3,(2,3):4,(3,4):0,(4,0):1,(0,2):3,(2,4):1,(4,1):3,(1,3):0,(3,0):2}
    states=list(transitions.keys())
    def obs_emb(a,b,noise=0.2): return (0.6*emb_for(a)+0.4*emb_for(b) + noise*np.ones(32)).astype(np.float32)
    # eval
    def eval_acc(m,noise=0.2):
        ok=0;n=0
        for a,b in states*20:
            x=obs_emb(a,b,noise); y=emb_for(transitions[(a,b)])
            pred,_,_ = m.predict_vec(x)
            if pred is not None and int(np.argmax([np.dot(pred,emb_for(t)) for t in range(5)]))==transitions[(a,b)]: ok+=1
            n+=1
        return ok/n
    # train
    for ep in range(5):
        for a,b in states*30:
            x=obs_emb(a,b,0.2); y=emb_for(transitions[(a,b)])
            model.observe_vec(x,y)
        print('epoch',ep+1,'acc',round(eval_acc(model,0.2),3),'branches',len(model.mem))
