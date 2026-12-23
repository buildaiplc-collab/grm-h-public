"""HDC core over the shared SmolLM-derived representation. No training."""
from __future__ import annotations
import numpy as np

def l2norm(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

def bipolar(x): return np.where(np.asarray(x)>=0, 1.0, -1.0).astype(np.float32)
def bind(a,b): return (np.asarray(a)*np.asarray(b)).astype(np.float32)
def bundle(vecs):
    s=np.sum(np.stack([np.asarray(v,dtype=np.float32) for v in vecs],axis=0),axis=0)
    return np.where(s>=0,1.0,-1.0).astype(np.float32)
def permute(v,k): return np.roll(np.asarray(v,dtype=np.float32), int(k), axis=-1)
def similarity(a,b):
    a=np.asarray(a,dtype=np.float32).ravel(); b=np.asarray(b,dtype=np.float32).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

class HDCCore:
    def __init__(self, dim=10000, seed=1, role_seed=2):
        self.dim=dim
        rng=np.random.default_rng(seed)
        self._rp_cache = {}
        self.seed=seed
        self.role_rng_seed=role_seed
        self._roles = {}

    def rp_matrix(self, in_dim):
        key=(in_dim,self.seed)
        if key not in self._rp_cache:
            rng=np.random.default_rng(self.seed + in_dim)
            self._rp_cache[key]=(rng.standard_normal((in_dim,self.dim))/np.sqrt(self.dim)).astype(np.float32)
        return self._rp_cache[key]

    def project(self, cont_vec):
        v=np.asarray(cont_vec,dtype=np.float32)
        if v.ndim==1: v=v[None,:]
        R=self.rp_matrix(v.shape[1])
        out=bipolar(v@R)
        return out[0] if out.shape[0]==1 else out

    def role(self, name_or_idx):
        k=str(name_or_idx)
        if k not in self._roles:
            seed = abs(hash((self.role_rng_seed,k))) % (2**32)
            rng=np.random.default_rng(seed)
            v=np.sign(rng.standard_normal(self.dim)).astype(np.float32); v[v==0]=1
            self._roles[k]=v
        return self._roles[k]

    def encode_token(self, cont_vec, position=None):
        hv=self.project(cont_vec)
        if position is not None:
            hv=bind(hv, self.role(f"pos_{position}"))
        return hv

    def encode_sequence(self, cont_vecs, use_positions=True):
        if not cont_vecs: return np.ones(self.dim,dtype=np.float32)
        items=[]
        for i,v in enumerate(cont_vecs):
            items.append(self.encode_token(v, position=i if use_positions else None))
        return bundle(items)

    def cleanup(self, query_hv, codebook_hv, topk=5):
        # codebook_hv [N,dim]
        sims = (codebook_hv @ np.asarray(query_hv,dtype=np.float32)) / self.dim
        idx=np.argsort(-sims)[:topk]
        return [(int(i), float(sims[i])) for i in idx]
