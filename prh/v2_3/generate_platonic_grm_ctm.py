#!/usr/bin/env python
from __future__ import annotations
import os,sys,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V22=os.path.join(PRH,'v2_2')
for p in (V2,V22,HERE): sys.path.insert(0,p)
from representation_core import RepresentationCore
from hdc_core import HDCCore
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

def l2(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

def generate(prompt, max_new=10, steps=4):
    rep=RepresentationCore(os.path.join(V2,'map'))
    hdc=HDCCore(dim=4096,seed=1)
    grm=GRM1Core(decay_a=0.5,decay_b=0.85)
    nlm=TemporalNLM(dim=rep.D,n_units=16,history=4)
    # seed GRM context from prompt
    words=prompt.lower().split()
    for w in words:
        v=rep.encode(w); mats,_=grm.matrices_from_vector(v); 
        if mats: grm.update_context(mats[0])
    out=list(words)
    for _ in range(max_new):
        # continuous thought steps over current context
        ctx=l2(np.mean([rep.encode(w) for w in out[-4:]],axis=0))
        rel=l2(grm.ctxB.astype(np.float32).ravel()[:rep.D] if grm.ctxB.size>=rep.D else np.pad(grm.ctxB.astype(np.float32).ravel(), (0,rep.D-grm.ctxB.size)))
        h,used,conv=nlm.run(ctx, relation_vec=rel, steps=steps)
        thought=nlm.state_vector()
        # combine Platonic semantic + GRM context + thought
        query=l2(0.55*ctx + 0.25*thought + 0.20*rel[:rep.D])
        sims=rep.vectors @ query
        # avoid immediate repeat
        for i in range(min(20,len(out))):
            if out[-1] in rep.idx: sims[rep.idx[out[-1]]] *= 0.7
        order=np.argsort(-sims)
        nxt=rep.texts[int(order[0])]
        # skip if same as last
        if len(out)>=1 and nxt==out[-1] and len(order)>1: nxt=rep.texts[int(order[1])]
        out.append(nxt)
        v=rep.encode(nxt); mats,_=grm.matrices_from_vector(v); 
        if mats: grm.update_context(mats[0])
    return ' '.join(out), {'steps':steps,'grm_ctxA_norm':float(np.linalg.norm(grm.ctxA)),'grm_ctxB_norm':float(np.linalg.norm(grm.ctxB))}

if __name__=='__main__':
    text,info=generate('the cat', max_new=10, steps=4)
    print(text)
    print(info)
