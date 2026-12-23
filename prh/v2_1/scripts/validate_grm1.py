#!/usr/bin/env python
import json, os, sys, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); V21=os.path.dirname(HERE); PRH=os.path.dirname(V21); V2=os.path.join(PRH,'v2')
sys.path.insert(0,V2)
from grm1_core import decompose_16bit,decompose_32bit,outer_matrix,matrix_from_32bit,GRM1Core

rows=[]
def add(m,v): rows.append({'metric':m,'value':v}); print(m,'=',v)

# exhaustive 16-bit
ok=0
for val in range(65536):
    r=decompose_16bit(val); nibs=[int(round(x*15)) for x in r]; recon=(nibs[0]<<12)|(nibs[1]<<8)|(nibs[2]<<4)|nibs[3]
    if recon==val: ok+=1
add('exhaustive_16bit_correct',ok)
add('exhaustive_16bit_total',65536)

# known example 0x00441029
M,r1,r2,hi,lo = matrix_from_32bit(0x00441029)
add('example_hi',hi); add('example_lo',lo)
add('r1',r1.tolist()); add('r2',r2.tolist())
add('M_shape',list(M.shape))
add('M_sum',float(M.sum()))

# context updates
g=GRM1Core(decay_a=0.5, decay_b=0.85)
g.reset_context(); g.update_context(M)
a1,b1=np.linalg.norm(g.ctxA),np.linalg.norm(g.ctxB)
g.update_context(M)
a2,b2=np.linalg.norm(g.ctxA),np.linalg.norm(g.ctxB)
add('ctxA_norm_after_1',float(a1)); add('ctxB_norm_after_1',float(b1))
add('ctxA_norm_after_2',float(a2)); add('ctxB_norm_after_2',float(b2))
add('ctxB_greater_than_ctxA',bool(b2>a2))

# NID
nid=g.register('cat:animal',M,meta={'key':'cat'})
rec=g.lookup(nid)
add('nid_stable',nid==g.stable_nid('cat:animal'))
add('nid_lookup_ok',rec is not None and rec['text']=='cat:animal')

# 128-dim vector -> multiple blocks (no truncation to single 32-bit)
v=np.random.default_rng(0).standard_normal(128).astype(np.float32)
blocks=g.vector_to_blocks(v,n_blocks=8)
mats,_=g.matrices_from_vector(v,n_blocks=8)
add('n_blocks_for_128d',len(blocks))
add('n_matrices_for_128d',len(mats))
add('block_is_32bit',all(0<=b<=0xFFFFFFFF for b in blocks))

os.makedirs(os.path.join(V21,'results'),exist_ok=True)
json.dump({'rows':rows}, open(os.path.join(V21,'results','grm1_validation.json'),'w',encoding='utf-8'), indent=2)
print('saved')
