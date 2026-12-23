"""Synchronization-inspired attention (deterministic, low-rank)."""
from __future__ import annotations
import numpy as np

def _l2(x): 
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

class SynchronizationAttention:
    def __init__(self, dim=128):
        self.dim=dim

    def sync_matrix(self, history):
        # history: [T, n_units, dim]
        H=np.asarray(history,dtype=np.float32)
        T,n,d=H.shape
        # compress per unit to vector over time
        Z=H.reshape(T,n*d)
        Z=Z - Z.mean(axis=0,keepdims=True)
        S=Z @ Z.T  # T x T
        denom=np.linalg.norm(S)+1e-12
        return S/denom

    def attention(self, query, candidates, history=None, topk=5):
        q=_l2(np.asarray(query,dtype=np.float32).reshape(1,-1))
        C=_l2(np.asarray(candidates,dtype=np.float32))
        base=(C @ q.T).ravel()
        if history is not None:
            H=np.asarray(history,dtype=np.float32)
            # sync weight: units with higher temporal variance get boost
            var=H.var(axis=0).mean(axis=1)  # n_units
            if len(var)==C.shape[1] or True:
                # map unit variance to candidate scores by simple correlation with query
                boost=float(np.mean(var))
                scores=base + 0.05*boost
            else:
                scores=base
        else:
            scores=base
        order=np.argsort(-scores)[:topk]
        return [{'idx':int(i),'score':float(scores[i])} for i in order], scores
