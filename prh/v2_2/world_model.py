"""Platonic world model: entities/relations/states/transitions from shared map."""
from __future__ import annotations
import numpy as np

def _l2(x): 
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

class WorldModel:
    def __init__(self, rep_core, hdc_core):
        self.rep=rep_core; self.hdc=hdc_core
        self.entities={}
        self.relations=[]
        self.states=[]
        self.events=[]

    def ensure_entity(self, name):
        if name not in self.entities:
            cont=self.rep.encode(name)
            self.entities[name]={'name':name,'cont':cont,'hv':self.hdc.project(cont),'props':{},'history':[]}
        return self.entities[name]

    def set_property(self, entity, prop, value):
        e=self.ensure_entity(entity); e['props'][prop]=value
        e['history'].append(('prop',prop,value))
        return e

    def add_relation(self, subj, rel, obj):
        s=self.ensure_entity(subj); o=self.ensure_entity(obj); rvec=self.rep.encode(rel)
        rhv=self.hdc.project(rvec)
        hv=(s['hv']*np.roll(rhv,1)*np.roll(o['hv'],2)).astype(np.float32)
        rec={'s':subj,'r':rel,'o':obj,'hv':hv}
        self.relations.append(rec)
        return rec

    def query_relation(self, subj=None, rel=None, obj=None, topk=5):
        scored=[]
        for rec in self.relations:
            score=0.0; n=0
            if subj: score+=float(np.dot(self.rep.encode(subj), self.rep.encode(rec['s']))); n+=1
            if rel: score+=float(np.dot(self.rep.encode(rel), self.rep.encode(rec['r']))); n+=1
            if obj: score+=float(np.dot(self.rep.encode(obj), self.rep.encode(rec['o']))); n+=1
            scored.append((score/max(n,1), rec))
        scored.sort(key=lambda x:-x[0])
        return [{'score':float(s),'s':r['s'],'r':r['r'],'o':r['o']} for s,r in scored[:topk]]

    def snapshot_state(self, label=None):
        # state = bundle of entity states + relations
        vecs=[]
        for e in self.entities.values():
            base=e['cont'].copy()
            for p,v in e['props'].items():
                base = base + 0.2*self.rep.encode(str(v))
            vecs.append(_l2(base))
        for r in self.relations[-20:]:
            vecs.append(_l2(self.rep.encode(r['s'])+self.rep.encode(r['r'])+self.rep.encode(r['o'])))
        state_vec=_l2(np.mean(vecs,axis=0)) if vecs else np.zeros(self.rep.D,dtype=np.float32)
        st={'t':len(self.states),'label':label,'vec':state_vec,'entities':{k:dict(v['props']) for k,v in self.entities.items()}}
        self.states.append(st)
        return st

    def apply_event(self, action, subject=None, obj=None, result_prop=None, result_value=None):
        prev=self.snapshot_state(label='pre')
        if subject and result_prop is not None:
            self.set_property(subject,result_prop,result_value)
        if subject and obj and action:
            self.add_relation(subject, action, obj)
        nxt=self.snapshot_state(label='post')
        ev={'t':len(self.events),'action':action,'subject':subject,'object':obj,'prev':prev['t'],'next':nxt['t']}
        self.events.append(ev)
        return ev

    def predict_transition(self, action, subject=None, obj=None):
        # deterministic heuristic: apply on a copy-like simulation by scoring likely property changes
        # simple prediction: if relation exists, expect object/location/property to follow
        cand=self.query_relation(subj=subject, rel=action, topk=3)
        return {'action':action,'subject':subject,'object':obj,'candidates':cand}

    def observe_and_update(self, observation, subject=None, prop=None, value=None):
        # contradiction detection
        contradiction=False
        if subject and prop and subject in self.entities:
            old=self.entities[subject]['props'].get(prop)
            if old is not None and str(old)!=str(value):
                contradiction=True
        if subject and prop:
            self.set_property(subject,prop,value)
        st=self.snapshot_state(label='observed')
        return {'contradiction':contradiction,'state':st['t']}
