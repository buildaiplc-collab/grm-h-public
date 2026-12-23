"""Unified runtime: SmolLM-derived shared representation + HDC + Grassmann + GRM-1.
Model-free at runtime. No neural training.
"""
from __future__ import annotations
import json, os, time
import numpy as np
from representation_core import RepresentationCore, l2norm
from hdc_core import HDCCore, bind, bundle, permute, bipolar, similarity as hsim
from grassmann_core import GrassmannCore
from grassmann_attention import GrassmannAttention
from grm1_core import GRM1Core, matrix_from_32bit, decompose_16bit, outer_matrix

class UnifiedRuntime:
    def __init__(self, map_dir=None):
        map_dir = map_dir or self._default_map_dir()
        self.map_dir = map_dir
        self.rep = RepresentationCore(map_dir)
        self.hdc = HDCCore(dim=10000, seed=1)
        # lazy codebook projection cache (avoid 100k x 10000 allocation)
        self._codebook_cache = {}
        self.grass = GrassmannCore(basis_dim=16, max_grade=2)
        self.attn = GrassmannAttention(basis_dim=16, max_grade=2)
        self.grm = GRM1Core(decay_a=0.5, decay_b=0.85)
        # memory stores
        self.working = []
        self.long_term = []  # list of {key,val,hv,cont}
        self.episodic = []
        self.relations = []  # {s,r,o,hv,cont}
        self.sequence_counts = {}
        self.seq_hdc_trace = np.zeros(self.hdc.dim, dtype=np.float32)
        self.entity_state = {}

    def codebook_hv_for_ids(self, ids):
        ids=list(ids)
        missing=[i for i in ids if i not in self._codebook_cache]
        if missing:
            vecs=self.rep.vectors[missing]
            hvs=self.hdc.project(vecs)
            if len(missing)==1: hvs=hvs[None,:]
            for i,h in zip(missing,hvs): self._codebook_cache[i]=h
        return np.stack([self._codebook_cache[i] for i in ids], axis=0)

    def _default_map_dir(self):
        here=os.path.dirname(os.path.abspath(__file__))
        v2=os.path.join(here,'map')
        if os.path.exists(os.path.join(v2,'smollm_v2_map_config.json')): return v2
        return os.path.join(os.path.dirname(here),'smollm_map')

    # --- shared encoding
    def encode(self, text): return self.rep.encode(text)
    def encode_hv(self, text): return self.hdc.project(self.rep.encode(text))
    def encode_grass(self, text): return self.attn._to_mv(self.rep.encode(text))
    def encode_grm(self, text):
        mats, blocks = self.grm.matrices_from_vector(self.rep.encode(text))
        return mats, blocks

    # --- working/context memory
    def observe(self, text, role='utterance'):
        cont=self.encode(text); hv=self.encode_hv(text)
        self.working.append({'text':text,'role':role,'cont':cont,'hv':hv,'t':len(self.working)})
        self.working=self.working[-32:]
        # update GRM context
        mats,_=self.encode_grm(text)
        if mats: self.grm.update_context(mats[0])
        # entity extraction heuristic
        for tok in text.lower().split():
            if tok in self.rep.idx and self.rep.categories[self.rep.idx[tok]] in ('vocab','ambiguous'):
                self.entity_state.setdefault(tok, {'mentions':0,'last_t':len(self.working)})
                self.entity_state[tok]['mentions']+=1
                self.entity_state[tok]['last_t']=len(self.working)
        return {'text':text,'cont_dim':len(cont)}

    def get_context(self, query, topk=5):
        if not self.working: return []
        keys=[w['cont'] for w in self.working]
        res=self.attn.attend(self.encode(query), keys, value_vecs=keys, topk=topk)
        out=[]
        for rank,(i,w,score) in enumerate(res['ranking']):
            out.append({'text':self.working[i]['text'],'score':score,'weight':w})
        return out

    # --- long-term / episodic / relations
    def remember(self, key, value):
        cont_k=self.encode(key); cont_v=self.encode(value)
        hv = bind(self.encode_hv(key), self.encode_hv(value))
        self.long_term.append({'key':key,'value':value,'hv':hv,'cont':l2norm(cont_k+cont_v)})
        nid=self.grm.register(f"{key}:{value}", self.grm.matrices_from_vector(cont_v)[0][0], meta={'key':key,'value':value})
        return nid

    def recall(self, key, topk=5):
        qhv=self.encode_hv(key)
        scored=[]
        for rec in self.long_term:
            # unbind
            probe = bind(rec['hv'], qhv)
            # cleanup by similarity to probe-vs-value-hv
            val_hv = self.encode_hv(rec['value'])
            s = hsim(probe, val_hv)
            # also direct semantic
            s += 0.2*float(np.dot(self.encode(key), self.encode(rec['key'])))
            scored.append((s, rec['value'], rec['key']))
        scored.sort(reverse=True)
        # dedupe values
        seen=set(); out=[]
        for s,v,k in scored:
            if v in seen: continue
            seen.add(v); out.append({'value':v,'key':k,'score':float(s)})
            if len(out)>=topk: break
        return out

    def store_episode(self, items, meta=None):
        conts=[self.encode(x) for x in items]
        hvs=[bind(self.hdc.role(i), self.encode_hv(x)) for i,x in enumerate(items)]
        ep={'items':items,'hv':bundle(hvs),'cont':l2norm(np.mean(conts,axis=0)), 'meta':meta or {}}
        self.episodic.append(ep)
        return len(self.episodic)-1

    def recall_episode(self, cue, topk=3):
        qhv=self.encode_hv(cue); qcont=self.encode(cue)
        scored=[]
        for ep in self.episodic:
            s=0.7*hsim(qhv, ep['hv']) + 0.3*float(np.dot(qcont, ep['cont']))
            scored.append((s,ep['items']))
        scored.sort(reverse=True)
        return [{'score':float(s),'items':items} for s,items in scored[:topk]]

    def store_relation(self, subj, rel, obj):
        hv = bind(bind(self.encode_hv(subj), permute(self.encode_hv(rel),1)), permute(self.encode_hv(obj),2))
        cont = l2norm(self.encode(subj)+self.encode(rel)+self.encode(obj))
        self.relations.append({'s':subj,'r':rel,'o':obj,'hv':hv,'cont':cont})
        mats,_=self.grm.matrices_from_vector(cont)
        nid=self.grm.register(f"{subj}|{rel}|{obj}", mats[0], meta={'s':subj,'r':rel,'o':obj})
        return nid

    def query_relation(self, subj=None, rel=None, obj=None, topk=5):
        results=[]
        for rec in self.relations:
            score=0.0; match=0
            if subj: score += float(np.dot(self.encode(subj), self.encode(rec['s']))); match+=1
            if rel: score += float(np.dot(self.encode(rel), self.encode(rec['r']))); match+=1
            if obj: score += float(np.dot(self.encode(obj), self.encode(rec['o']))); match+=1
            if match==0: score=0.0
            else: score/=match
            results.append((score,rec))
        results.sort(key=lambda x:-x[0])
        out=[]
        for s,rec in results[:topk]:
            out.append({'score':float(s),'triple':(rec['s'],rec['r'],rec['o'])})
        return out

    # --- sequence/prediction
    def observe_sequence(self, tokens, order=2):
        ids=[self.rep.idx[t] for t in tokens if t in self.rep.idx]
        for i in range(len(ids)-order):
            ctx=tuple(ids[i:i+order]); nxt=ids[i+order]
            self.sequence_counts.setdefault(ctx,{})
            self.sequence_counts[ctx][nxt]=self.sequence_counts[ctx].get(nxt,0)+1
            ctx_hvs=self.codebook_hv_for_ids(ctx)
            nxt_hv=self.codebook_hv_for_ids([nxt])[0]
            key=bundle([bind(self.hdc.role(j), ctx_hvs[j]) for j in range(len(ctx))])
            self.seq_hdc_trace = self.seq_hdc_trace + bind(key, nxt_hv)

    def predict_next(self, context_tokens, order=2, topk=5):
        ids=[self.rep.idx[t] for t in context_tokens if t in self.rep.idx]
        scores=np.zeros(len(self.rep.texts),dtype=np.float64)
        ctx=tuple(ids[-order:]) if len(ids)>=order else tuple(ids)
        counts=self.sequence_counts.get(ctx,{})
        total=sum(counts.values())
        for k,v in counts.items(): scores[k]+=v/max(total,1)
        if ids:
            cont=l2norm(np.mean(self.rep.vectors[ids[-order:]],axis=0))
            scores += 0.05*(self.rep.vectors @ cont)
        # HDC trace only used for seen contexts (avoids full-codebook scan)
        if ctx and counts:
            ctx_hvs=self.codebook_hv_for_ids(ctx)
            key=bundle([bind(self.hdc.role(j), ctx_hvs[j]) for j in range(len(ctx))])
            probe=bind(np.where(self.seq_hdc_trace>=0,1.0,-1.0).astype(np.float32), key)
            cand_ids=list(counts.keys())
            cand_hvs=self.codebook_hv_for_ids(cand_ids)
            hs=(cand_hvs @ probe)/self.hdc.dim
            for cid,h in zip(cand_ids,hs): scores[cid]+=0.3*max(float(h),0)
        idx=np.argsort(-scores)[:topk]
        return [{'token':self.rep.texts[i],'score':float(scores[i])} for i in idx]

    # --- reasoning (retrieval + composition, not a learned reasoner)
    def reason(self, prompt, topk=5):
        # retrieve semantic neighbors, relations, episodic, and context
        neighbors=self.rep.nearest(prompt, topk=topk)
        ctx=self.get_context(prompt, topk=3)
        rels=self.query_relation(subj=prompt.split()[0] if prompt.split() else None, topk=3)
        return {'prompt':prompt,'semantic_neighbors':neighbors,'context':ctx,'relations':rels}

    # --- generation (model-free)
    def generate(self, prompt, max_new=12, order=2):
        tokens=prompt.lower().split()
        out=list(tokens)
        for _ in range(max_new):
            cands=self.predict_next(out, order=order, topk=8)
            if not cands: break
            nxt=cands[0]['token']
            for c in cands:
                t=c['token']
                if len(out)>=2 and out[-1]==t and out[-2]==t: continue
                nxt=t; break
            out.append(nxt)
        return ' '.join(out)

    def status(self):
        return {'runtime_model_loaded': False, 'map_dir': self.map_dir, 'n_units': len(self.rep.texts),
                'dim': self.rep.D, 'hdc_dim': self.hdc.dim, 'working': len(self.working),
                'long_term': len(self.long_term), 'episodic': len(self.episodic), 'relations': len(self.relations),
                'seq_contexts': len(self.sequence_counts), 'grm_nids': len(self.grm.nid_table)}
