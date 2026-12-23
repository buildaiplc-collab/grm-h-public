"""Deterministic temporal NLM-inspired processing over Platonic vectors."""
from __future__ import annotations
import numpy as np

def _l2(x): 
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

class TemporalNLM:
    def __init__(self, dim=128, n_units=16, history=4):
        self.dim=dim; self.n_units=n_units; self.history=history
        self.reset()

    def reset(self):
        self.h=np.zeros((self.n_units, self.dim), dtype=np.float32)
        self.H=[np.zeros((self.n_units,self.dim),dtype=np.float32) for _ in range(self.history)]

    def step(self, context_vec, relation_vec=None):
        ctx=_l2(np.asarray(context_vec,dtype=np.float32).reshape(-1)[:self.dim])
        rel=_l2(np.asarray(relation_vec,dtype=np.float32).reshape(-1)[:self.dim]) if relation_vec is not None else np.zeros_like(ctx)
        # split context into unit slices (deterministic)
        new=np.zeros_like(self.h)
        for i in range(self.n_units):
            a=i*self.dim//self.n_units; b=(i+1)*self.dim//self.n_units
            local=ctx.copy(); local[:a]=0; local[b:]=0
            hist=self.H[-1][i]
            # deterministic update: mix current, history, context, relation
            upd = 0.5*self.h[i] + 0.25*hist + 0.2*local + 0.05*rel
            new[i]=upd
        # normalize
        norms=np.linalg.norm(new,axis=1,keepdims=True)+1e-12
        self.h=new/norms
        self.H.append(self.h.copy()); 
        if len(self.H)>self.history: self.H.pop(0)
        return self.h

    def run(self, context_vec, relation_vec=None, steps=4, stop_tol=1e-3):
        prev=None
        for t in range(steps):
            cur=self.step(context_vec, relation_vec)
            if prev is not None:
                delta=float(np.mean(np.abs(cur-prev)))
                if delta < stop_tol:
                    return cur, t+1, True
            prev=cur.copy()
        return self.h, steps, False

    def activation_history_matrix(self):
        # [T, n_units, dim] -> flatten per unit
        H=np.stack(self.H,axis=0)  # T,n,d
        Tn=self.H.shape[0] if isinstance(self.H,np.ndarray) else len(self.H)
        return H

    def state_vector(self):
        return _l2(self.h.mean(axis=0))
