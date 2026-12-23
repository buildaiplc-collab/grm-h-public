"""Hierarchical HDC memory (model-free). Addresses v2.1 superposition collapse."""
from __future__ import annotations
import numpy as np

def _l2(x): 
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

class HierarchicalMemory:
    def __init__(self, dim=4096, n_parts=128, part_cap=64):
        self.dim=dim; self.n_parts=n_parts; self.part_cap=part_cap
        # Level1 atomic: partitioned local stores
        self.parts=[[] for _ in range(n_parts)]  # list of (key,val,meta)
        self.part_traces=np.zeros((n_parts,dim),dtype=np.float32)
        # Level2/3 episodic/situational indexes
        self.episodes=[]  # dicts
        self.states=[]
        # abstract index
        self.index={}  # label -> refs

    def _p(self, key):
        return int(np.abs(np.dot(key[:16], np.arange(1,17,dtype=np.float32)))) % self.n_parts

    def store_atomic(self, key, value, meta=None):
        key=np.asarray(key,dtype=np.float32); value=np.asarray(value,dtype=np.float32)
        p=self._p(key)
        self.parts[p].append((key.astype(np.float16), value.astype(np.float16), meta or {}))
        self.part_traces[p] += key*value
        # keep local cap by dropping oldest into episodic summary (lossy summary but original kept in episodes list if added)
        if len(self.parts[p]) > self.part_cap:
            old=self.parts[p].pop(0)
            # retain reference in index
            lbl=(meta or {}).get('label')
            if lbl: self.index.setdefault(lbl,[]).append({'part':p,'type':'atomic_overflow'})

    def query_atomic(self, key, topk=5):
        key=np.asarray(key,dtype=np.float32); p=self._p(key)
        items=self.parts[p]
        if not items:
            # fallback to trace
            t=self.part_traces[p]; n=np.linalg.norm(t)+1e-12
            return {'pred':(t/n)*key,'candidates':[]}
        K=np.stack([k for k,v,m in items]).astype(np.float32)
        V=np.stack([v for k,v,m in items]).astype(np.float32)
        sims=K @ key / (np.linalg.norm(K,axis=1)* (np.linalg.norm(key)+1e-12)+1e-12)
        best=int(np.argmax(sims))
        order=np.argsort(-sims)[:topk]
        cands=[{'score':float(sims[i]),'meta':items[i][2],'idx':int(i)} for i in order]
        return {'pred':V[best], 'candidates':cands, 'best_score':float(sims[best])}

    def store_episode(self, episode_hv, meta=None):
        self.episodes.append({'hv':np.asarray(episode_hv,dtype=np.float32), 'meta':meta or {}})

    def query_episode(self, cue_hv, topk=3):
        if not self.episodes: return []
        H=np.stack([e['hv'] for e in self.episodes])
        sims=(H @ cue_hv)/(np.linalg.norm(H,axis=1)*(np.linalg.norm(cue_hv)+1e-12)+1e-12)
        order=np.argsort(-sims)[:topk]
        return [{'score':float(sims[i]),'meta':self.episodes[i]['meta']} for i in order]

    def store_state(self, state_hv, meta=None):
        self.states.append({'hv':np.asarray(state_hv,dtype=np.float32),'meta':meta or {}})

    def query_state(self, cue_hv, topk=3):
        if not self.states: return []
        H=np.stack([s['hv'] for s in self.states])
        sims=(H @ cue_hv)/(np.linalg.norm(H,axis=1)*(np.linalg.norm(cue_hv)+1e-12)+1e-12)
        order=np.argsort(-sims)[:topk]
        return [{'score':float(sims[i]),'meta':self.states[i]['meta']} for i in order]

    def stats(self):
        return {'n_parts':self.n_parts,'part_cap':self.part_cap,'atomic_total':sum(len(p) for p in self.parts),'episodes':len(self.episodes),'states':len(self.states)}
