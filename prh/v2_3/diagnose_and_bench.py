#!/usr/bin/env python
from __future__ import annotations
import csv,json,os,sys,time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V22=os.path.join(PRH,'v2_2')
sys.path.insert(0,V2); sys.path.insert(0,V22); sys.path.insert(0,HERE)
from representation_core import RepresentationCore
from hdc_core import HDCCore
import importlib.util, types

# load v2.2 memory
spec=importlib.util.spec_from_file_location('v22hm', os.path.join(V22,'hierarchical_memory.py'))
v22hm=importlib.util.module_from_spec(spec); spec.loader.exec_module(v22hm)
V22Memory=v22hm.HierarchicalMemory

from hierarchical_memory import HierarchicalMemoryV23

OUT=os.path.join(HERE,'results'); os.makedirs(OUT,exist_ok=True)

def make_data(rep,hdc,n,seed=0):
    N=len(rep.texts); idx=np.random.default_rng(seed).permutation(N)
    K=hdc.project(rep.vectors[idx[:n]]).astype(np.float32)
    V=hdc.project(rep.vectors[idx[n:2*n]]).astype(np.float32)
    qsel=np.random.default_rng(seed+2).choice(n,size=min(300,n),replace=False)
    return K,V,qsel

def eval_mem(query_fn, K,V,qsel,dim):
    top1=top5=0
    for qi in qsel:
        pred=query_fn(K[qi])
        sims=(V@pred)/dim
        order=np.argsort(-sims)
        if int(order[0])==int(qi): top1+=1
        if int(qi) in set(order[:5].tolist()): top5+=1
    n=len(qsel)
    return {'top1':top1/n,'top5':top5/n,'n_query':n}

rows=[]
def add(name,metric,value,**kw): rows.append({'name':name,'metric':metric,'value':float(value),**kw})

def main():
    rep=RepresentationCore(os.path.join(V2,'map'))
    dim=4096; hdc=HDCCore(dim=dim,seed=1)
    scales=[100,500,1000,5000,10000]
    for n in scales:
        K,V,qsel=make_data(rep,hdc,n)
        # v2.2 lossy
        hm22=V22Memory(dim=dim,n_parts=max(32,n//8), part_cap=32)
        for i in range(n): hm22.store_atomic(K[i],V[i],meta={'i':int(i)})
        r22=eval_mem(lambda q: hm22.query_atomic(q,5)['pred'],K,V,qsel,dim)
        # diagnose v2.2
        sizes=[len(p) for p in hm22.parts]
        lost=n-sum(sizes)
        add('v22_lossy','top1',r22['top1'],n=n); add('v22_lossy','top5',r22['top5'],n=n)
        add('v22_lossy','lost',lost,n=n); add('v22_lossy','max_part',max(sizes),n=n); add('v22_lossy','avg_part',float(np.mean(sizes)),n=n); add('v22_lossy','std_part',float(np.std(sizes)),n=n)
        # v2.3 no-loss
        hm23=HierarchicalMemoryV23(dim=dim,n_parts=max(32,n//8), part_cap=None)
        for i in range(n): hm23.store_atomic(K[i],V[i],meta={'i':int(i),'id':i})
        r23=eval_mem(lambda q: hm23.query_atomic(q,5)['pred'],K,V,qsel,dim)
        st=hm23.stats()
        add('v23_noloss','top1',r23['top1'],n=n); add('v23_noloss','top5',r23['top5'],n=n)
        add('v23_noloss','lost',st['dropped_count'],n=n); add('v23_noloss','max_part',st['max_part'],n=n); add('v23_noloss','avg_part',st['avg_part'],n=n); add('v23_noloss','std_part',st['std_part'],n=n)
        # flat corrected partitioned (no hierarchy, no cap)
        # same as v23 effectively; include explicit baseline
        trace=(K*V).sum(axis=0); trace=trace/(np.linalg.norm(trace)+1e-12)
        Q=K[qsel]; preds=Q*trace[None,:]; scores=(preds@V.T)/dim
        b1=int(np.sum(np.argmax(scores,1)==qsel))
        add('bundled_baseline','top1',b1/len(qsel),n=n)
        print(f"n={n} v22_lossy top1={r22['top1']:.3f} lost={lost} maxpart={max(sizes)} | v23_noloss top1={r23['top1']:.3f} maxpart={st['max_part']} | bundled={b1/len(qsel):.3f}", flush=True)

    with open(os.path.join(OUT,'v2_3_memory.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    json.dump({'rows':rows}, open(os.path.join(OUT,'v2_3_memory.json'),'w',encoding='utf-8'), indent=2)
    print('saved')

if __name__=='__main__': main()
