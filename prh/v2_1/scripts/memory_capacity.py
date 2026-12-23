#!/usr/bin/env python
"""Memory interference/capacity benchmark for PRH-HDC (model-free, vectorized)."""
from __future__ import annotations
import csv, json, os, sys, time
import numpy as np

HERE=os.path.dirname(os.path.abspath(__file__))
V21=os.path.dirname(HERE)
PRH=os.path.dirname(V21)
V2=os.path.join(PRH,'v2')
sys.path.insert(0,V2)
from representation_core import RepresentationCore
from hdc_core import HDCCore

OUT=os.path.join(V21,'results'); os.makedirs(OUT,exist_ok=True)
np.random.seed(0)

class PartitionedMemory:
    name='partitioned'
    def __init__(self, dim, n_parts=256):
        self.dim=dim; self.n_parts=n_parts
        self.parts=np.zeros((n_parts,dim),dtype=np.float32)
    def _p(self,k): return int(np.abs(np.dot(k[:16], np.arange(1,17,dtype=np.float32)))) % self.n_parts
    def store(self,k,v):
        p=self._p(k); self.parts[p] += k*v
    def query(self,k):
        p=self._p(k); t=self.parts[p]; n=np.linalg.norm(t)+1e-12
        return (t/n)*k
    def bytes_used(self): return int(self.parts.nbytes)

def make_trace(name, K, V, dim):
    n=K.shape[0]
    if name=='bundled':
        trace=(K*V).sum(axis=0).astype(np.float32)
        trace=np.where(trace>=0,1.0,-1.0).astype(np.float32)
        return ('vec', trace)
    if name=='bundled_normalized':
        trace=(K*V).sum(axis=0).astype(np.float32)
        nrm=np.linalg.norm(trace)+1e-12
        return ('vec', (trace/nrm).astype(np.float32))
    if name=='partitioned':
        mem=PartitionedMemory(dim, n_parts=max(32,min(1024,max(1,n//10))))
        for i in range(n): mem.store(K[i],V[i])
        return ('part', mem)
    if name=='table_cleanup':
        return ('table', None)
    raise ValueError(name)

def eval_one(mem_name, dim, n_items, rep, hdc, noise_levels):
    N=len(rep.texts)
    idx=np.random.default_rng(0).permutation(N)
    K=hdc.project(rep.vectors[idx[:n_items]]).astype(np.float32)
    Vv=hdc.project(rep.vectors[idx[n_items:2*n_items] if 2*n_items<=N else np.random.default_rng(1).permutation(N)[:n_items]]).astype(np.float32)
    t0=time.perf_counter()
    kind, obj = make_trace(mem_name,K,Vv,dim)
    store_s=time.perf_counter()-t0
    out=[]
    qsel=np.random.default_rng(2).choice(n_items,size=min(300,n_items),replace=False).astype(np.int64)
    Qbase=K[qsel]
    for noise in noise_levels:
        t1=time.perf_counter()
        Q=Qbase.copy()
        if noise>0:
            rng=np.random.default_rng(1000+int(noise*100))
            mask=rng.random(Q.shape) < noise
            Q[mask] = -Q[mask]
        if kind=='vec':
            preds = Q * obj[None,:]  # (nq,dim)
        elif kind=='table':
            # nearest key then return its value
            ksims = Q @ K.T
            bestk=np.argmax(ksims,axis=1)
            preds = Vv[bestk]
        else:
            preds=np.stack([obj.query(q) for q in Q], axis=0)
        scores = (preds @ Vv.T) / dim  # (nq,n)
        top1_idx=np.argmax(scores,axis=1)
        top5_idx=np.argpartition(-scores, kth=min(4,scores.shape[1]-1), axis=1)[:,:5]
        top1 = int(np.sum(top1_idx == qsel))
        top5 = int(sum(int(qsel[i]) in top5_idx[i] for i in range(len(qsel))))
        false_ret = len(qsel)-top1
        dt=time.perf_counter()-t1
        n=len(qsel)
        bytes_used = obj.nbytes if kind=='vec' else (obj.bytes_used() if kind=='part' else int(K.nbytes+Vv.nbytes))
        out.append({'memory':mem_name,'n_items':n_items,'noise':float(noise),'n_query':n,'top1':top1/n,'top5':top5/n,'false_retrieval_rate':false_ret/n,'avg_query_ms':1000*dt/n,'bytes_used':int(bytes_used),'store_seconds':store_s})
        print(f"  noise={noise:.2f} top1={top1/n:.3f} top5={top5/n:.3f} false={false_ret/n:.3f} qms={1000*dt/n:.2f}", flush=True)
    return out

def main():
    rep=RepresentationCore(os.path.join(V2,'map'))
    dim=4096
    hdc=HDCCore(dim=dim, seed=1)
    scales=[100,500,1000,5000,10000]
    noise_levels=[0.0,0.05,0.10,0.20,0.30,0.40]
    mems=['bundled','bundled_normalized','partitioned','table_cleanup']
    all_rows=[]
    for n in scales:
        for m in mems:
            print(f"running {m} n={n}", flush=True)
            try:
                all_rows.extend(eval_one(m,dim,n,rep,hdc,noise_levels))
            except Exception as e:
                all_rows.append({'memory':m,'n_items':n,'error':str(e)}); print('ERROR',e,flush=True)
    keys=sorted({k for r in all_rows for k in r})
    with open(os.path.join(OUT,'memory_capacity.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(all_rows)
    json.dump({'rows':all_rows,'config':{'dim':dim,'scales':scales,'noise_levels':noise_levels,'mems':mems,'n_units':len(rep.texts)}}, open(os.path.join(OUT,'memory_capacity.json'),'w',encoding='utf-8'), indent=2)
    print('saved memory_capacity results', flush=True)

if __name__=='__main__':
    main()
