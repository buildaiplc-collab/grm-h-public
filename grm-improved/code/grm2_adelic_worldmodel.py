"""GRM-2 + Adelic + CTM integrated world-model component.

Integrates:
- GRM-2 Stage 3 delta-rule working matrix state (replaces GRM1Core context)
- GRM-2 Stage 4 NRT v2 minimal (nid/key/links/stats, exact+ANN lookup, surprise writes)
- GRM-2 §8.7 surprise e_t as learning/write signal
- Stage 6 + CTM adaptive refinement (more ticks when surprise/uncertainty high)
- Stage 5 selection with p-adic hierarchy: retrieve NRT candidates then coarse->fine p-adic/CTM selection
- Adelic: real continuous embeddings + p-adic hierarchical routing

No backprop. No runtime LLM.
"""
from __future__ import annotations
import numpy as np
from grm2_core import GRM2DeltaState, NRTv2, AMRSnapshot, l2

def p_prefix(emb, p=7, K=4):
    e,_=l2(emb); chunks=np.array_split(e,K)
    return tuple(int(np.clip(round((np.tanh(float(np.mean(c)))*0.5+0.5)*(p-1)),0,p-1)) for c in chunks)

class GRM2AdelicCTM:
    def __init__(self, dim=64, p=7, K=4, d_k=16, d_v=16, nrt_key_dim=64, seed=0, theta_w=0.18):
        self.dim=int(dim); self.p=int(p); self.K=int(K); self.theta_w=float(theta_w)
        self.state=GRM2DeltaState(d_k=d_k, d_v=d_v, alpha=0.98, beta=0.85)
        self.nrt=NRTv2(key_dim=nrt_key_dim, max_records=20000)
        self.mem={} # p-adic prefix -> list of (ctx,target,payload)
        self.rng=np.random.default_rng(seed)
        self.last=None
        self.last_surprise=1.0

    def reset(self):
        self.state.reset(); self.last=None; self.last_surprise=1.0

    def _ctx(self, x, target=None, commit=True):
        x,_=l2(x)
        # GRM-2 Stage 3: key=x, value=target (if known) else self-supervised value=x
        k=x
        v = l2(target)[0] if target is not None else x
        # surprise before update (prediction from key)
        pred_raw = self.state.S @ self.state._k(k)
        pred_raw,_=l2(pred_raw)
        e=float(np.linalg.norm(v[:len(pred_raw)] - pred_raw[:len(v)])/(np.linalg.norm(v[:len(pred_raw)])+1e-9))
        # adaptive CTM ticks (Stage 6): more refinement when surprise/uncertainty high
        ticks = 1 + int(min(4, max(0, (e-0.10)*5)))
        ctx = pred_raw
        for _ in range(ticks):
            # refinement toward current evidence
            ctx = 0.70*ctx + 0.30*v[:len(ctx)]
            ctx,_=l2(ctx)
        # adelic context: real x + GRM2 memory state + refined prediction
        g=self.state.state_vector(out_dim=self.dim)
        base = self.last if self.last is not None else x
        n=min(self.dim,len(x),len(g),len(base),len(ctx))
        mix=np.zeros(self.dim,dtype=np.float32)
        mix[:n]=0.45*x[:n] + 0.20*g[:n] + 0.20*base[:n] + 0.15*ctx[:n]
        mix,_=l2(mix)
        if commit:
            # delta-rule associative write: bind key->value
            self.state.update_kv(self.state._k(k), self.state._v(v))
            self.last=x.copy()
            self.last_surprise=float(e)
        return mix, float(e), ticks, pred_raw

    def _route(self, ctx):
        return p_prefix(ctx, self.p, self.K)

    def _nearest_prefix(self, k):
        if not self.mem: return None
        if k in self.mem and self.mem[k]: return k
        return min(self.mem.keys(), key=lambda mk: sum(abs(a-b) for a,b in zip(mk,k)))

    def _predict_from_ctx(self, ctx):
        # Stage 5: retrieve candidates from NRT (ANN) and routed memory
        cands=[]
        for rec,score in self.nrt.ann(ctx, k=8):
            tgt=rec['payload'].get('target_vec')
            if tgt is not None:
                cands.append((np.asarray(tgt,dtype=np.float32), 0.7*score+0.3))
        k=self._route(ctx)
        pk=self._nearest_prefix(k)
        if pk is not None:
            for cctx,tgt,payload in self.mem.get(pk,[])[-160:]:
                sim=float(np.dot(cctx,ctx))
                cands.append((tgt, sim))
        if not cands:
            return None, k, cands
        # p-adic coarse->fine selection: score by real similarity (fine) inside candidates
        best_tgt=None; best_s=-1e9
        for tgt,score in cands:
            t,_=l2(tgt)
            # fine real similarity + coarse/retrieval score
            s=0.75*float(np.dot(t, ctx[:len(t)])) + 0.25*float(score)
            if s>best_s: best_s=s; best_tgt=t
        return (best_tgt.copy() if best_tgt is not None else None), k, cands

    def predict_vec(self, x, commit=False):
        ctx,e,ticks,_pred_raw=self._ctx(x, target=None, commit=commit)
        pred,k,_ = self._predict_from_ctx(ctx)
        return pred, ctx, k, e, ticks

    def observe_vec(self, x, target, payload=None):
        # predict using current state (no commit) for surprise measurement
        ctx0,e0,ticks0,_ = self._ctx(x, target=target, commit=False)
        pred,k,_ = self._predict_from_ctx(ctx0)
        t,_=l2(target)
        pred_sim = float(np.dot(pred, t)) if pred is not None else -1.0
        surprise = max(0.0, 1.0 - pred_sim)  # task surprise
        # §8.7 surprise e_t also gates writes
        write = surprise > 0.15 or e0 > self.theta_w or pred is None
        if write:
            self.mem.setdefault(k,[]).append((ctx0.copy(), t.copy(), dict(payload or {})))
            if len(self.mem[k])>400: self.mem[k]=self.mem[k][-250:]
            nid_payload = {'target_vec': t.astype(np.float32), 'prefix': list(k)}
            if payload: nid_payload.update({kk:vv for kk,vv in payload.items() if kk!='target_vec'})
            self.nrt.write_if_surprising(ctx0, nid_payload, surprise=max(surprise,e0), theta_w=self.theta_w,
                                         links={'prefix':str(k)}, stats={'pred_sim':pred_sim,'ticks':ticks0})
        # when wrong, also store an error-corrected association (local learning)
        if pred_sim < 0.90:
            ctx2,_=l2(0.80*ctx0 + 0.20*t[:len(ctx0)])
            k2=self._route(ctx2)
            self.mem.setdefault(k2,[]).append((ctx2, t.copy(), dict(payload or {})))
            if len(self.mem.get(k2,[]))>400: self.mem[k2]=self.mem[k2][-250:]
        # commit GRM2 delta-rule association key->target
        self._ctx(x, target=target, commit=True)
        return pred_sim, surprise, e0, ticks0, write

if __name__=='__main__':
    import random
    random.seed(0); np.random.seed(0)
    m=GRM2AdelicCTM(dim=32,p=7,K=4,d_k=8,d_v=8,theta_w=0.15)
    base=np.random.randn(32).astype(np.float32)
    def emb_for(code):
        rng=np.random.default_rng(code*100+7); return (base*0.1 + rng.standard_normal(32).astype(np.float32)*0.5)
    transitions={(0,1):2,(1,2):3,(2,3):4,(3,4):0,(4,0):1,(0,2):3,(2,4):1,(4,1):3,(1,3):0,(3,0):2}
    states=list(transitions.keys())
    def obs(a,b,noise=0.2): return (0.6*emb_for(a)+0.4*emb_for(b)+noise*np.ones(32)).astype(np.float32)
    def eval_acc(model,noise=0.2):
        ok=n=0
        for a,b in states*20:
            x=obs(a,b,noise); y=emb_for(transitions[(a,b)])
            pred,ctx,k,e,ticks = model.predict_vec(x)
            if pred is not None and int(np.argmax([np.dot(pred,emb_for(t)) for t in range(5)]))==transitions[(a,b)]:
                ok+=1
            n+=1
        return ok/n
    for ep in range(5):
        for a,b in states*30:
            x=obs(a,b,0.2); y=emb_for(transitions[(a,b)])
            m.observe_vec(x,y,payload={'a':a,'b':b,'t':transitions[(a,b)]})
        print('epoch',ep+1,'acc',round(eval_acc(m,0.2),3),'branches',len(m.mem),'nrt',len(m.nrt.records),'last_surprise',round(m.last_surprise,3))
