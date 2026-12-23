"""Grassmann attention over shared representations. No transformer, no learned embeddings."""
from __future__ import annotations
import numpy as np
from grassmann_core import GrassmannCore

def softmax(x):
    x=np.asarray(x,dtype=np.float64); x=x-np.max(x); e=np.exp(x); return e/(e.sum()+1e-12)

class GrassmannAttention:
    def __init__(self, basis_dim=16, max_grade=2, weights=None):
        self.g = GrassmannCore(basis_dim=basis_dim, max_grade=max_grade)
        self.weights = weights or {0:0.1,1:0.7,2:0.2}

    def _to_mv(self, vec):
        # deterministic projection: grade1 from shared vector, grade2 from self-wedge-like pair features
        v=np.asarray(vec,dtype=np.float32).ravel()
        mv=self.g.from_vector(v, grade=1)
        # create a simple grade-2 component via wedge of two deterministic projections
        v2=np.roll(v,1)
        mv2=self.g.from_vector(v2, grade=1)
        biv=self.g.wedge(self.g.from_vector(v,1), self.g.from_vector(v2,1))
        mv = mv + 0.3*biv
        return mv

    def score(self, q_vec, k_vec):
        q=self._to_mv(q_vec); k=self._to_mv(k_vec)
        total=0.0; wsum=0.0
        for grade,w in self.weights.items():
            qg=self.g.grade_slice(q,grade); kg=self.g.grade_slice(k,grade)
            denom=(np.linalg.norm(qg)*np.linalg.norm(kg)+1e-12)
            total += w * float(np.dot(qg,kg)/denom)
            wsum += abs(w)
        return total/(wsum+1e-12)

    def attend(self, query_vec, key_vecs, value_vecs=None, topk=None):
        scores=np.array([self.score(query_vec,k) for k in key_vecs], dtype=np.float64)
        weights=softmax(scores)
        if value_vecs is None:
            value_vecs=key_vecs
        V=np.stack([np.asarray(v,dtype=np.float32) for v in value_vecs],axis=0)
        out=(weights[:,None]*V).sum(axis=0)
        order=np.argsort(-weights)
        if topk is not None: order=order[:topk]
        return {"weights":weights, "output":out.astype(np.float32), "ranking":[(int(i),float(weights[i]),float(scores[i])) for i in order]}
