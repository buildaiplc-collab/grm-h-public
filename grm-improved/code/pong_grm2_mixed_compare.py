import numpy as np, random, math, sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
from grm2_core import GRM2DeltaState, NRTv2, l2
random.seed(0); np.random.seed(0)
W,H=20,12
ACTIONS=[-1,0,1]

def reset(): return {'bx':W//2,'by':H//2,'vx':1,'vy':random.choice([-1,1]),'py':H//2,'r':0,'maxr':0,'hits':0,'miss':0}
def step_env(s,a):
    py=int(np.clip(s['py']+a,1,H-2)); bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    if bx<=1:
        if abs(by-py)<=1:
            bx=2-bx; vx=abs(vx); s['r']+=1; s['maxr']=max(s['maxr'],s['r']); s['hits']+=1
        else:
            s['miss']+=1; s['r']=0; bx,by,vx,vy=W//2,H//2,1,random.choice([-1,1])
    return {'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py,'r':s['r'],'maxr':s['maxr'],'hits':s['hits'],'miss':s['miss']}
def expert(s):
    bx,by,vx,vy,py=s['bx'],s['by'],s['vx'],s['vy'],s['py']
    for _ in range(40):
        bx+=vx; by+=vy
        if by<=0: by=-by; vy=-vy
        if by>=H-1: by=2*(H-1)-by; vy=-vy
        if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
        if bx<=1: target=by; break
    else: target=by
    return 1 if target>py else (-1 if target<py else 0)
def visible_for_state(s): return not (s['vx'] < 0 and s['bx'] < 10)
def p_prefix(x,p=5,K=3):
    e,_=l2(x); chunks=np.array_split(e,K)
    return tuple(int(np.clip(round((np.tanh(float(np.mean(c)))*0.5+0.5)*(p-1)),0,p-1)) for c in chunks)

class Stateless:
    def __init__(self): self.mem={}
    def reset(self): pass
    def key(self,s,visible): return ('v',s['bx'],s['by'],s['py']) if visible else ('h',s['py'])
    def observe(self,s,a,visible):
        k=self.key(s,visible); slot=self.mem.setdefault(k,np.zeros(3,dtype=np.float32)); slot[ACTIONS.index(a)]+=1
    def predict(self,s,visible):
        k=self.key(s,visible)
        return ACTIONS[int(np.argmax(self.mem[k]))] if k in self.mem else 0

class AdelicMixed:
    def __init__(self): self.mem={}; self.last=None
    def reset(self): self.last=None
    def encode_real(self,s,visible):
        if visible:
            vec=np.array([s['bx']/W,s['by']/H,s['py']/H,s['vx'],s['vy'],(s['by']-s['py'])/H,1.0],dtype=np.float32); self.last=vec.copy()
        else:
            if self.last is None: vec=np.array([0,0,s['py']/H,0,0,0,0.0],dtype=np.float32)
            else: vec=self.last.copy(); vec[2]=s['py']/H; vec[5]=(self.last[1]*H - s['py'])/H; vec[6]=0.0
        return vec
    def fine_key(self,s,visible):
        if visible: return ('v',s['bx'],s['by'],s['py'],s['vx'],s['vy'])
        if self.last is None: return ('h',None,s['py'])
        bx=int(round(self.last[0]*W)); by=int(round(self.last[1]*H)); vx=int(round(self.last[3])); vy=int(round(self.last[4]))
        return ('h',bx,by,s['py'],vx,vy)
    def observe(self,s,a,visible):
        vec=self.encode_real(s,visible); pref=p_prefix(vec,p=5,K=3)
        bucket=self.mem.setdefault(pref,{})
        fk=self.fine_key(s,visible); slot=bucket.setdefault(fk,np.zeros(3,dtype=np.float32)); slot[ACTIONS.index(a)]+=1
    def predict(self,s,visible):
        vec=self.encode_real(s,visible); pref=p_prefix(vec,p=5,K=3); fk=self.fine_key(s,visible)
        bucket=self.mem.get(pref)
        if bucket is None:
            if not self.mem: return 0
            pref=min(self.mem.keys(), key=lambda mk: sum(abs(a-b) for a,b in zip(mk,pref))); bucket=self.mem[pref]
        if fk in bucket: return ACTIONS[int(np.argmax(bucket[fk]))]
        if not bucket: return 0
        bestk=min(bucket.keys(), key=lambda k: abs((k[3] if len(k)>3 and k[3] is not None else 0)-s['py']))
        return ACTIONS[int(np.argmax(bucket[bestk]))]

class GRM2Mixed:
    """Mixed real-fine + p-adic routing (primary) + GRM-2 as refinement layer.
    - Primary decision: exact fine key inside p-adic routed bucket (same as adelic_mixed).
    - GRM-2 Stage 3 delta state: maintains associative context over observation stream.
    - GRM-2 Stage 4 NRT + §8.7 surprise: stores surprising/uncertain experiences for fallback retrieval.
    - Stage 6 adaptive ticks: only when fine key missing / ambiguous.
    - Stage 5 selection: coarse p-adic bucket -> fine exact key -> NRT ANN fallback when missing.
    """
    def __init__(self):
        self.mem={}; self.last=None
        self.state=GRM2DeltaState(d_k=8,d_v=8,alpha=0.98,beta=0.9)
        self.nrt=NRTv2(key_dim=24,max_records=8000)
    def reset(self): self.last=None; self.state.reset()
    def encode_real(self,s,visible):
        if visible:
            vec=np.array([s['bx']/W,s['by']/H,s['py']/H,s['vx'],s['vy'],(s['by']-s['py'])/H,1.0],dtype=np.float32); self.last=vec.copy()
        else:
            if self.last is None: vec=np.array([0,0,s['py']/H,0,0,0,0.0],dtype=np.float32)
            else: vec=self.last.copy(); vec[2]=s['py']/H; vec[5]=(self.last[1]*H - s['py'])/H; vec[6]=0.0
        return vec
    def fine_key(self,s,visible):
        if visible: return ('v',s['bx'],s['by'],s['py'],s['vx'],s['vy'])
        if self.last is None: return ('h',None,s['py'])
        bx=int(round(self.last[0]*W)); by=int(round(self.last[1]*H)); vx=int(round(self.last[3])); vy=int(round(self.last[4]))
        return ('h',bx,by,s['py'],vx,vy)
    def _ctx(self, vec, target_one=None, commit=False):
        k=vec.astype(np.float32); v=(target_one.astype(np.float32) if target_one is not None else vec.astype(np.float32))
        pred = self.state.S @ self.state._k(k)
        predn,_=l2(pred); vn,_=l2(self.state._v(v))
        e=float(np.linalg.norm(vn-predn)/(np.linalg.norm(vn)+1e-9))
        ticks = 1 + int(min(3, max(0,(e-0.15)*4)))  # adaptive refinement
        ctx=predn
        for _ in range(ticks): ctx,_=l2(0.72*ctx + 0.28*vn)
        if commit:
            self.state.update_kv(self.state._k(k), self.state._v(v))
        g=self.state.state_vector(out_dim=16)
        feat=np.concatenate([vec.astype(np.float32), ctx[:8].astype(np.float32), g[:8].astype(np.float32)], axis=0)
        return feat, e, ticks
    def observe(self,s,a,visible):
        vec=self.encode_real(s,visible); pref=p_prefix(vec,p=5,K=3); fk=self.fine_key(s,visible)
        bucket=self.mem.setdefault(pref,{})
        slot=bucket.setdefault(fk,np.zeros(3,dtype=np.float32))
        # surprise before local update
        total=float(slot.sum())
        pred_probs = slot/total if total>0 else np.ones(3,dtype=np.float32)/3
        tgt_one=np.zeros(3,dtype=np.float32); tgt_one[ACTIONS.index(a)]=1.0
        task_surprise=float(np.sum(np.abs(tgt_one-pred_probs)))
        feat,e,ticks=self._ctx(vec, target_one=tgt_one, commit=False)
        # NRT write on surprise or uncertainty (Stage 4/8.7)
        if task_surprise>0.25 or e>0.20 or total < 2:
            self.nrt.write_if_surprising(feat, {'fk':str(fk),'a':int(a),'pref':list(pref)}, surprise=max(task_surprise,e), theta_w=0.15,
                links={'pref':str(pref)}, stats={'ticks':ticks,'n':total})
        # primary exact local update
        slot[ACTIONS.index(a)]+=1
        # commit GRM2 delta-rule association
        self._ctx(vec, target_one=tgt_one, commit=True)
    def predict(self,s,visible):
        vec=self.encode_real(s,visible); pref=p_prefix(vec,p=5,K=3); fk=self.fine_key(s,visible)
        bucket=self.mem.get(pref)
        if bucket is None:
            # coarse->fine fallback: nearest p-adic prefix
            if not self.mem: return 0
            pref=min(self.mem.keys(), key=lambda mk: sum(abs(a-b) for a,b in zip(mk,pref))); bucket=self.mem[pref]
        # primary: exact fine key (real side) - same as adelic_mixed
        if fk in bucket:
            return ACTIONS[int(np.argmax(bucket[fk]))]
        # only when exact key missing: use GRM2 context for a slightly informed nearest-key choice
        feat,e,ticks=self._ctx(vec, target_one=None, commit=False)
        # nearest real fine key inside p-adic bucket (primary fallback)
        if not bucket: return 0
        bestk=min(bucket.keys(), key=lambda k: abs((k[3] if len(k)>3 and k[3] is not None else 0)-s['py']))
        base=ACTIONS[int(np.argmax(bucket[bestk]))]
        # GRM2 NRT can only override when it has strong evidence (surprise-trained record)
        nn=self.nrt.ann(feat,k=3)
        if nn:
            vote=np.zeros(3,dtype=np.float32)
            for rec,score in nn:
                aa=rec['payload'].get('a')
                if aa in (-1,0,1) and score>0.90: vote[ACTIONS.index(int(aa))]+=score
            if float(vote.max()) > 1.8:  # strong consensus only
                return ACTIONS[int(np.argmax(vote))]
        return base

def run_eval(policy_cls, episodes_train=150, episodes_eval=40):
    p=policy_cls()
    for ep in range(episodes_train):
        s=reset(); p.reset()
        for t in range(180):
            v=visible_for_state(s); a=expert(s); p.observe(s,a,v); s=step_env(s,a)
    total={'hits':0,'miss':0,'maxr':0}
    for ep in range(episodes_eval):
        s=reset(); p.reset()
        for t in range(300):
            v=visible_for_state(s); a=p.predict(s,v); s=step_env(s,a)
        total['hits']+=s['hits']; total['miss']+=s['miss']; total['maxr']+=s['maxr']
    extra=''
    if hasattr(p,'nrt'): extra+=f" nrt={len(p.nrt.records)}"
    if hasattr(p,'mem'): extra+=f" branches={len(p.mem)}"
    return {'hits':total['hits'],'misses':total['miss'],'avg_max_rally':round(total['maxr']/episodes_eval,2)}, extra

if __name__=='__main__':
    for name,cls in [('stateless',Stateless),('adelic_mixed',AdelicMixed),('grm2_mixed(real+p-adic+GRM2 state/NRT/surprise/ticks)',GRM2Mixed)]:
        r,extra = run_eval(cls)
        print(name, r, extra)
