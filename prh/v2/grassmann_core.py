"""Grassmann/exterior algebra core (small configurable basis).
Deterministic, no training. Operates on shared representation vectors.
"""
from __future__ import annotations
import itertools
import numpy as np

def _normalize(v):
    n=np.linalg.norm(v); return v/(n+1e-12)

class GrassmannCore:
    def __init__(self, basis_dim=16, max_grade=2):
        assert basis_dim <= 24, "keep small for CPU/memory"
        self.n=basis_dim
        self.max_grade=max_grade
        # basis blades indexed by tuple of indices
        self.blades=[()]
        for g in range(1,max_grade+1):
            for comb in itertools.combinations(range(self.n), g):
                self.blades.append(comb)
        self.blade_index={b:i for i,b in enumerate(self.blades)}
        self.dim=len(self.blades)

    def from_vector(self, v, grade=1):
        """Project shared vector into grade-1 blade coefficients (deterministic linear map)."""
        v=np.asarray(v,dtype=np.float32).ravel()
        out=np.zeros(self.dim,dtype=np.float32)
        # deterministic projection: take first n components, pad/cycle if needed
        w=np.zeros(self.n,dtype=np.float32)
        for i in range(self.n):
            w[i]=v[i % len(v)]
        # put into grade-1 slots
        offset=1
        out[offset:offset+self.n]=w[:self.n]
        return out

    def scalar(self, s=1.0):
        out=np.zeros(self.dim,dtype=np.float32); out[0]=float(s); return out

    def wedge(self, a,b):
        """Wedge product on supported grades (sparse-ish)."""
        a=np.asarray(a,dtype=np.float32); b=np.asarray(b,dtype=np.float32)
        out=np.zeros(self.dim,dtype=np.float32)
        # brute force over nonzero-ish entries (small dim)
        nz_a=np.where(np.abs(a)>1e-12)[0]
        nz_b=np.where(np.abs(b)>1e-12)[0]
        for ia in nz_a:
            ba=self.blades[ia]; ca=a[ia]
            for ib in nz_b:
                bb=self.blades[ib]; cb=b[ib]
                if set(ba) & set(bb):
                    continue
                # merge with sign
                merged=list(ba)+list(bb)
                # count inversions
                sign=1
                arr=merged[:]
                for i in range(len(arr)):
                    for j in range(i+1,len(arr)):
                        if arr[i]>arr[j]: sign *= -1
                key=tuple(sorted(arr))
                idx=self.blade_index.get(key)
                if idx is not None:
                    out[idx]+=sign*ca*cb
        return out

    def inner(self,a,b):
        a=np.asarray(a,dtype=np.float32); b=np.asarray(b,dtype=np.float32)
        # grade-wise dot
        return float(np.dot(a,b))

    def grade_norms(self, x):
        x=np.asarray(x,dtype=np.float32)
        norms={}
        for g in range(self.max_grade+1):
            idxs=[i for i,bl in enumerate(self.blades) if len(bl)==g]
            norms[g]=float(np.linalg.norm(x[idxs])) if idxs else 0.0
        return norms

    def grade_slice(self, x, grade):
        out=np.zeros(self.dim,dtype=np.float32)
        for i,bl in enumerate(self.blades):
            if len(bl)==grade: out[i]=x[i]
        return out

    def normalize(self,x):
        n=np.linalg.norm(x); return x/(n+1e-12) if n>0 else x

    def check_antisymmetry(self, a,b):
        ab=self.wedge(a,b); ba=self.wedge(b,a)
        return float(np.max(np.abs(ab+ba)))

    def check_self_zero(self,a):
        aa=self.wedge(a,a)
        return float(np.max(np.abs(aa)))
