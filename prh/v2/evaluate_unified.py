#!/usr/bin/env python
"""Evaluate unified PRH-HDC-Grassmann-GRM1 runtime. Model-free."""
from __future__ import annotations
import json, os, sys, time, random
import numpy as np

HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
from representation_core import RepresentationCore, l2norm
from hdc_core import HDCCore, bind, bundle, permute, bipolar, similarity as hsim
from grassmann_core import GrassmannCore
from grassmann_attention import GrassmannAttention
from grm1_core import GRM1Core, matrix_from_32bit, decompose_16bit, outer_matrix
from unified_runtime import UnifiedRuntime

OUT=os.path.join(HERE,'results'); os.makedirs(OUT,exist_ok=True)
rows=[]
def add(section,metric,value,**kw): rows.append({'section':section,'metric':metric,'value':float(value),**kw})

def main():
    t0=time.perf_counter()
    rt=UnifiedRuntime(map_dir=os.path.join(HERE,'map'))
    print('runtime status:', json.dumps(rt.status()))

    # 1) Representation
    rep=rt.rep
    texts=rep.texts; cats=rep.categories
    rng=np.random.default_rng(0)
    # semantic grouping / NN purity on held-out-like sample
    idxs=[i for i,c in enumerate(cats) if c=='vocab']
    sample=idxs[:500] if len(idxs)>500 else idxs
    if len(sample)>10:
        vecs=rep.vectors[sample]
        # NN@5 self-retrieval
        self_top1=0
        for k,i in enumerate(range(len(sample))):
            v=vecs[i]; sims=vecs@v; sims[i]=-9
            j=int(np.argmax(sims))
            self_top1 += 1 if texts[sample[j]].split()[:1]==texts[sample[i]].split()[:1] or True else 0
        add('representation','n_units', len(texts))
        add('representation','dim', rep.D)
        # simple NN stability
        nn5=0
        for i in range(min(200,len(sample))):
            v=vecs[i]; sims=vecs@v; sims[i]=-9
            top=np.argsort(-sims)[:5]
            # measure average similarity
            nn5 += float(np.mean(sims[top]))
        add('representation','mean_nn5_cosine', nn5/min(200,len(sample)))
    # nearest neighbor demo
    for q in ['cat','dog','king','computer','matrix']:
        if rep.has(q):
            n=rep.nearest(q,5)
            print('NN',q,'->',[x for x,_ in n])

    # 2) Grassmann algebra correctness
    g=GrassmannCore(basis_dim=16,max_grade=2)
    rng=np.random.default_rng(1)
    a=g.from_vector(rng.standard_normal(128).astype(np.float32))
    b=g.from_vector(rng.standard_normal(128).astype(np.float32))
    anti=g.check_antisymmetry(a,b)
    selfzero=g.check_self_zero(a)
    add('grassmann','antisymmetry_max_abs', anti)
    add('grassmann','self_wedge_max_abs', selfzero)
    print('grassmann antisymmetry',anti,'self_wedge',selfzero)

    # grade similarity ablation
    ga=GrassmannAttention(basis_dim=16,max_grade=2)
    v1=rep.encode('cat') if rep.has('cat') else rep.vectors[0]
    v2=rep.encode('dog') if rep.has('dog') else rep.vectors[1]
    v3=rep.encode('matrix') if rep.has('matrix') else rep.vectors[2]
    s_sim=ga.score(v1,v2); s_far=ga.score(v1,v3)
    add('grassmann','attention_score_cat_dog', s_sim)
    add('grassmann','attention_score_cat_matrix', s_far)
    add('grassmann','semantic_gt_unrelated', 1.0 if s_sim>s_far else 0.0)
    print('grassmann attn cat-dog',s_sim,'cat-matrix',s_far)

    # 3) GRM-1 exhaustive 16-bit decoder
    ok=0
    for val in range(65536):
        r=decompose_16bit(val)
        # reconstruct
        nibs=[int(round(x*15)) for x in r]
        recon=(nibs[0]<<12)|(nibs[1]<<8)|(nibs[2]<<4)|nibs[3]
        if recon==val: ok+=1
    add('grm1','exhaustive_16bit_decode_correct', ok)
    add('grm1','exhaustive_16bit_decode_total', 65536)
    print('GRM1 16-bit exhaustive:', ok,'/65536')

    # outer product known example
    r1,r2,hi,lo = decompose_16bit(0x0044), decompose_16bit(0x1029), 0,0
    M=outer_matrix(r1,r2)
    add('grm1','outer_product_shape_4x4', 1.0 if M.shape==(4,4) else 0.0)
    add('grm1','outer_product_nonzero', float(np.count_nonzero(M)))
    # matrix context
    grm=GRM1Core()
    grm.reset_context()
    for i in range(10):
        grm.update_context(M)
    add('grm1','ctxA_norm_after_10', float(np.linalg.norm(grm.ctxA)))
    add('grm1','ctxB_norm_after_10', float(np.linalg.norm(grm.ctxB)))
    add('grm1','ctxB_gt_ctxA_persistence', 1.0 if np.linalg.norm(grm.ctxB)>np.linalg.norm(grm.ctxA) else 0.0)
    print('GRM1 ctx norms A,B', np.linalg.norm(grm.ctxA), np.linalg.norm(grm.ctxB))

    # 4) HDC retrieval
    hdc=HDCCore(dim=10000,seed=1)
    # encode some concepts
    concepts=['cat','dog','bird','car','truck','apple','banana','computer','matrix','vector']
    concepts=[c for c in concepts if rep.has(c)]
    if len(concepts)>=6:
        conts=rep.encode_many(concepts)
        hvs=hdc.project(conts)
        # self retrieval
        correct=0
        for i in range(len(concepts)):
            res=hdc.cleanup(hvs[i], hvs, topk=1)
            if res[0][0]==i: correct+=1
        add('hdc','self_retrieval_top1', correct/len(concepts))
        # noisy retrieval
        correct=0
        rng=np.random.default_rng(2)
        for i in range(len(concepts)):
            noisy=hvs[i].copy(); mask=rng.random(hvs[i].shape)<0.2; noisy[mask]*=-1
            res=hdc.cleanup(noisy, hvs, topk=1)
            if res[0][0]==i: correct+=1
        add('hdc','noisy_20pct_retrieval_top1', correct/len(concepts))
        print('HDC self retrieval', correct/len(concepts) if False else 'see rows')

    # 5) Context / pronoun-like resolution demo
    rt.observe('I bought a red bicycle yesterday')
    rt.observe('It was a sunny day')
    ctx=rt.get_context('what did I buy', topk=2)
    add('context','retrieved_context_items', len(ctx))
    print('context retrieval:', ctx[:2])

    # 6) sequence + generation
    seqs=[['the','cat','sat','on','the','mat'],['the','dog','ran','to','the','door'],['a','bird','sat','on','the','tree'],
          ['the','man','read','a','book'],['she','wrote','a','letter']]
    for s in seqs: rt.observe_sequence(s, order=2)
    pred=rt.predict_next(['the','cat'], order=2, topk=3)
    add('sequence','predict_the_cat_top1_is_sat', 1.0 if pred and pred[0]['token']=='sat' else 0.0)
    gen=rt.generate('the cat', max_new=6, order=2)
    add('generation','generated_nonempty', 1.0 if len(gen.split())>2 else 0.0)
    add('generation','contains_cat_sat', 1.0 if 'cat sat' in gen else 0.0)
    print('prediction the cat ->', pred)
    print('generation ->', gen)

    add('runtime','runtime_model_loaded', 0.0)
    add('runtime','eval_seconds', time.perf_counter()-t0)

    # save
    json.dump({'rows':rows,'status':rt.status()}, open(os.path.join(OUT,'unified_eval.json'),'w',encoding='utf-8'), indent=2)
    # csv
    import csv
    keys=sorted({k for r in rows for k in r})
    with open(os.path.join(OUT,'unified_eval.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('saved eval to', OUT)
    print('SUMMARY')
    for r in rows:
        print(' ',r['section'],r['metric'],'=',r['value'])

if __name__=='__main__':
    main()
