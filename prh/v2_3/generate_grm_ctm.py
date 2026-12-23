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

def mat_sim(A,B):
    a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

class GRMCTMGenerator:
    def __init__(self):
        self.rep=RepresentationCore(os.path.join(V2,'map'))
        self.hdc=HDCCore(dim=4096,seed=1)
        self.grm=GRM1Core(decay_a=0.5, decay_b=0.85)
        self.nlm=TemporalNLM(dim=self.rep.D, n_units=16, history=4)

    def seed(self, words):
        self.grm.reset_context(); self.nlm.reset()
        for w in words:
            v=self.rep.encode(w); mats,_=self.grm.matrices_from_vector(v)
            if mats: self.grm.update_context(mats[0])

    def ctm_thought(self, ctx_vec):
        rel=np.zeros(self.rep.D,dtype=np.float32)
        flat=self.grm.ctxB.astype(np.float32).ravel()
        rel[:min(len(flat),self.rep.D)]=flat[:min(len(flat),self.rep.D)]
        h,steps,conv=self.nlm.run(ctx_vec, relation_vec=l2(rel), steps=4)
        return self.nlm.state_vector(), steps, conv

    def grm_score_vec(self, candidates_idx, thought_vec):
        thought_mat,_=self.grm.matrices_from_vector(thought_vec)
        tm=thought_mat[0] if thought_mat else self.grm.ctxA
        ctx=self.grm.ctxB
        scores=np.zeros(len(candidates_idx),dtype=np.float32)
        for j,i in enumerate(candidates_idx):
            m,_=self.grm.matrices_from_vector(self.rep.vectors[i])
            scores[j]=0.6*mat_sim(m[0],ctx)+0.4*mat_sim(m[0],tm)
        return scores

    def generate(self, prompt, max_new=12, mode='grm_ctm'):
        words=[w for w in prompt.lower().split() if w]
        self.seed(words)
        out=list(words)
        # build natural candidate pool from map (use map well: real words/phrases)
        natural_idx=[i for i,(t,c) in enumerate(zip(self.rep.texts,self.rep.categories))
                     if c not in ('synthetic_compositional','structured') and t.replace(' ','').replace("'",'').replace('-','').isalpha() and 1 < len(t) <= 25]
        nat_idx=np.array(natural_idx,dtype=np.int64)
        nat_vecs=self.rep.vectors[nat_idx]
        for _ in range(max_new):
            ctx=l2(np.mean([self.rep.encode(w) for w in out[-6:]],axis=0))
            thought,steps,conv=self.ctm_thought(ctx)
            # blended query (Platonic map + CTM thought + GRM context)
            grm_flat=np.zeros(self.rep.D,dtype=np.float32)
            flat=self.grm.ctxB.astype(np.float32).ravel(); grm_flat[:min(len(flat),self.rep.D)]=flat[:min(len(flat),self.rep.D)]
            query=l2(0.45*ctx + 0.30*thought + 0.25*l2(grm_flat))
            sims_nat = nat_vecs @ query
            top=np.argsort(-sims_nat)[:120]
            cand_idx=nat_idx[top].tolist()
            ctm_s = self.rep.vectors[cand_idx] @ l2(thought)
            grm_s = self.grm_score_vec(cand_idx, thought)
            sem_s = sims_nat[top]
            def nz(x):
                x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
            if mode=='grm': score = 0.60*nz(grm_s)+0.40*nz(sem_s)
            elif mode=='ctm': score = 0.60*nz(ctm_s)+0.40*nz(sem_s)
            else: score = 0.34*nz(grm_s)+0.33*nz(ctm_s)+0.33*nz(sem_s)
            recent=set(out[-10:])
            last=out[-1] if out else ''
            for j,i in enumerate(cand_idx):
                tok=self.rep.texts[i]
                if tok==last: score[j]-=2.0
                if tok in recent: score[j]-=0.6
                if len(out)>=2 and tok==out[-2]: score[j]-=1.0
                if len(tok)<=1: score[j]-=0.5
                if ' ' not in tok: score[j]+=0.10
            if len(out)>=2:
                bad={(out[k],out[k+1]) for k in range(len(out)-1)}
                for j,i in enumerate(cand_idx):
                    if (out[-1],self.rep.texts[i]) in bad: score[j]-=1.2
            pick=cand_idx[int(np.argmax(score))]
            nxt=self.rep.texts[pick]
            out.append(nxt)
            v=self.rep.encode(nxt); mats,_=self.grm.matrices_from_vector(v)
            if mats: self.grm.update_context(mats[0])
        return ' '.join(out), {'mode':mode,'ctxA':float(np.linalg.norm(self.grm.ctxA)),'ctxB':float(np.linalg.norm(self.grm.ctxB))}

if __name__=='__main__':
    g=GRMCTMGenerator()
    for mode in ['grm','ctm','grm_ctm']:
        text,info=g.generate('the cat sat on', max_new=12, mode=mode)
        print(mode,':',text)
        print(' ',info)
