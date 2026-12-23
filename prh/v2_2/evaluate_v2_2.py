#!/usr/bin/env python
from __future__ import annotations
import csv,json,os,sys,time,random
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V21=os.path.join(PRH,'v2_1')
sys.path.insert(0,V2); sys.path.insert(0,HERE)
from representation_core import RepresentationCore
from hdc_core import HDCCore
from hierarchical_memory import HierarchicalMemory
from temporal_nlm import TemporalNLM
from synchronization_attention import SynchronizationAttention
from world_model import WorldModel

OUT=os.path.join(HERE,'results'); os.makedirs(OUT,exist_ok=True)
rows=[]
def add(case,metric,value,**kw): rows.append({'case':case,'metric':metric,'value':float(value),**kw})

def bench_memory(rep,hdc):
    dim=hdc.dim
    scales=[100,500,1000,5000]
    for n in scales:
        N=len(rep.texts); idx=np.random.default_rng(0).permutation(N)
        K=hdc.project(rep.vectors[idx[:n]]).astype(np.float32)
        V=hdc.project(rep.vectors[idx[n:2*n]]).astype(np.float32)
        # bundled baseline
        trace=(K*V).sum(axis=0); trace=trace/(np.linalg.norm(trace)+1e-12)
        # hierarchical
        hm=HierarchicalMemory(dim=dim,n_parts=max(32,n//8), part_cap=32)
        for i in range(n): hm.store_atomic(K[i],V[i],meta={'i':int(i)})
        qsel=np.random.default_rng(2).choice(n,size=min(200,n),replace=False)
        t0=time.perf_counter()
        b1=b5=0
        Q=K[qsel]; preds=Q*trace[None,:]; scores=(preds@V.T)/dim
        b1=int(np.sum(np.argmax(scores,1)==qsel))
        top5=np.argpartition(-scores,kth=min(4,scores.shape[1]-1),axis=1)[:,:5]
        b5=sum(int(qsel[i]) in top5[i] for i in range(len(qsel)))
        t1=time.perf_counter()
        h1=h5=0
        t2=time.perf_counter()
        for qi in qsel:
            res=hm.query_atomic(K[qi],topk=5)
            pred=res['pred']; sims=(V@pred)/dim
            order=np.argsort(-sims)
            if int(order[0])==int(qi): h1+=1
            if int(qi) in set(order[:5].tolist()): h5+=1
        t3=time.perf_counter()
        add('B_baseline_bundled','top1',b1/len(qsel),n=n); add('B_baseline_bundled','top5',b5/len(qsel),n=n); add('B_baseline_bundled','qms',1000*(t1-t0)/len(qsel),n=n)
        add('C_hierarchical','top1',h1/len(qsel),n=n); add('C_hierarchical','top5',h5/len(qsel),n=n); add('C_hierarchical','qms',1000*(t3-t2)/len(qsel),n=n)
        print(f'memory n={n} bundled={b1/len(qsel):.3f} hierarchical={h1/len(qsel):.3f}')

def bench_temporal_sync(rep):
    nlm=TemporalNLM(dim=rep.D,n_units=16,history=4)
    attn=SynchronizationAttention(dim=rep.D)
    q=rep.encode('cat') if rep.has('cat') else rep.vectors[0]
    cands=np.stack([rep.encode(w) for w in ['dog','car','animal','matrix','truck'] if rep.has(w)])
    base_scores=(cands @ q)
    base_top=int(np.argmax(base_scores))
    # run temporal steps
    h,steps,conv=nlm.run(q, relation_vec=rep.encode('animal') if rep.has('animal') else None, steps=8)
    hist=nlm.activation_history_matrix()
    rank,sync_scores=attn.attention(q,cands,history=hist,topk=3)
    sync_top=rank[0]['idx']
    add('D_temporal_sync','steps_to_stop',steps)
    add('D_temporal_sync','converged',1.0 if conv else 0.0)
    add('D_temporal_sync','base_top_idx',base_top)
    add('D_temporal_sync','sync_top_idx',sync_top)
    add('D_temporal_sync','sync_changed_ranking',1.0 if sync_top!=base_top else 0.0)
    print('temporal steps=',steps,'converged=',conv,'base_top=',base_top,'sync_top=',sync_top)

def bench_world_model(rep,hdc):
    wm=WorldModel(rep,hdc)
    wm.ensure_entity('bicycle'); wm.set_property('bicycle','color','red'); wm.set_property('bicycle','location','shop')
    wm.snapshot_state('s0')
    wm.apply_event('buy','person','bicycle', result_prop='owner', result_value='person')
    wm.observe_and_update('moved','bicycle','location','home')
    pred=wm.predict_transition('ride','person','bicycle')
    rels=wm.query_relation(subj='person',rel='buy',topk=3)
    add('E_world_model','n_entities',len(wm.entities))
    add('E_world_model','n_states',len(wm.states))
    add('E_world_model','n_events',len(wm.events))
    add('E_world_model','has_relation_buy',1.0 if any(r['o']=='bicycle' for r in rels) else 0.0)
    add('E_world_model','contradiction_detected',0.0) # no contradiction in this run
    # contradiction case
    wm2=WorldModel(rep,hdc); wm2.ensure_entity('ball'); wm2.set_property('ball','color','red')
    obs=wm2.observe_and_update('seen','ball','color','blue')
    add('E_world_model','contradiction_case_detected',1.0 if obs['contradiction'] else 0.0)
    print('world model entities=',len(wm.entities),'states=',len(wm.states),'relation buy found=',any(r['o']=='bicycle' for r in rels),'contradiction=',obs['contradiction'])

def main():
    t0=time.perf_counter()
    rep=RepresentationCore(os.path.join(V2,'map'))
    hdc=HDCCore(dim=4096, seed=1)
    bench_memory(rep,hdc)
    bench_temporal_sync(rep)
    bench_world_model(rep,hdc)
    add('meta','runtime_model_loaded',0.0)
    add('meta','seconds',time.perf_counter()-t0)
    with open(os.path.join(OUT,'v2_2_eval.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    json.dump({'rows':rows}, open(os.path.join(OUT,'v2_2_eval.json'),'w',encoding='utf-8'), indent=2)
    print('saved v2_2_eval')

if __name__=='__main__': main()
