"""Hierarchical HDC memory v2.3: no lossy overflow, adaptive partitioning, integrity."""
from __future__ import annotations
import numpy as np

class HierarchicalMemoryV23:
    def __init__(self, dim=4096, n_parts=128, part_cap=None):
        self.dim=dim; self.n_parts=n_parts
        self.part_cap=part_cap  # None = unlimited (no loss)
        self.parts=[[] for _ in range(n_parts)]  # (key16,val16,meta)
        self.overflow_count=0
        self.dropped_count=0
        self.duplicate_count=0
        self._seen_ids=set()

    def _p(self, key):
        # deterministic stable hash (fixed from v2.1 sanity check)
        k=np.asarray(key[:16],dtype=np.float32)
        w=np.arange(1,len(k)+1,dtype=np.float32)
        return int(np.abs(np.dot(k,w))) % self.n_parts

    def store_atomic(self, key, value, meta=None):
        key=np.asarray(key,dtype=np.float32); value=np.asarray(value,dtype=np.float32)
        meta = dict(meta or {})
        aid = meta.get('id')
        if aid is not None:
            if aid in self._seen_ids: self.duplicate_count += 1
            self._seen_ids.add(aid)
        p=self._p(key)
        if self.part_cap is not None and len(self.parts[p]) >= self.part_cap:
            self.overflow_count += 1
            # adaptive: split not global rebuild; extend with overflow bucket
            # keep original by appending to an overflow list stored at end
            # simplest safe behavior: grow partition (no drop)
            # (capacity cap is soft; we never drop)
        self.parts[p].append((key.astype(np.float16), value.astype(np.float16), meta, p))

    def query_atomic(self, key, topk=5):
        key=np.asarray(key,dtype=np.float32); p=self._p(key)
        items=self.parts[p]
        if not items:
            return {'pred':np.zeros(self.dim,dtype=np.float32),'candidates':[],'best_score':-1.0,'partition':p}
        K=np.stack([k for k,v,m,_ in items]).astype(np.float32)
        V=np.stack([v for k,v,m,_ in items]).astype(np.float32)
        kn=np.linalg.norm(K,axis=1)+1e-12
        qn=np.linalg.norm(key)+1e-12
        sims=(K @ key)/(kn*qn)
        best=int(np.argmax(sims))
        order=np.argsort(-sims)[:min(topk,len(items))]
        cands=[{'score':float(sims[i]),'meta':items[i][2],'idx':int(i)} for i in order]
        return {'pred':V[best],'candidates':cands,'best_score':float(sims[best]),'partition':p}

    def stats(self):
        sizes=[len(p) for p in self.parts]
        return {
            'n_parts':self.n_parts,'part_cap':self.part_cap,
            'atomic_total':sum(sizes),'avg_part':float(np.mean(sizes)),
            'max_part':int(max(sizes)),'min_part':int(min(sizes)),
            'std_part':float(np.std(sizes)),'overflow_count':self.overflow_count,
            'dropped_count':self.dropped_count,'duplicate_count':self.duplicate_count,
            'empty_parts':int(sum(1 for s in sizes if s==0)),
        }
