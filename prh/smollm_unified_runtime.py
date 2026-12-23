#!/usr/bin/env python
"""Unified HDC runtime using ONLY the saved SmolLM-derived shared map.

Runtime rule: no SmolLM/MiniCPM load, no transformer inference, no neural training.
All subsystems share one continuous space + one HDC basis.
"""
from __future__ import annotations
import json, os
from dataclasses import dataclass
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_DIR = os.path.join(HERE, "smollm_map")


def l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def bipolar(x):
    return np.where(x >= 0, 1.0, -1.0).astype(np.float32)


def bind(a,b):
    return (a*b).astype(np.float32)


def bundle(vecs):
    s = np.sum(np.stack(vecs, axis=0), axis=0)
    return np.where(s>=0,1.0,-1.0).astype(np.float32)


def permute(v, k):
    return np.roll(v, k)


@dataclass
class RuntimeConfig:
    hdc_dim: int = 10000
    rp_seed: int = 1
    role_seed: int = 2
    pca_dim: int = 128


class SmolLMUnifiedRuntime:
    def __init__(self, map_dir: str = MAP_DIR):
        cfg = json.load(open(os.path.join(map_dir, "smollm_map_config.json"), encoding="utf-8"))
        npz = np.load(os.path.join(map_dir, "smollm_shared_map.npz"), allow_pickle=False)
        self.cfg = cfg
        self.texts = [str(x) for x in npz["texts"]]
        self.kinds = [str(x) for x in npz["kinds"]]
        self.groups = [str(x) for x in npz["groups"]]
        self.idx = {t:i for i,t in enumerate(self.texts)}
        self.cont = l2norm(npz["continuous"].astype(np.float32))  # [N,D] shared continuous
        self.D = self.cont.shape[1]
        self.hdc_dim = int(cfg["hdc_dim"])
        # deterministic HDC basis (no model)
        rng = np.random.default_rng(int(cfg["rp_seed"]))
        self.RP = (rng.standard_normal((self.D, self.hdc_dim)) / np.sqrt(self.hdc_dim)).astype(np.float32)
        rng2 = np.random.default_rng(int(cfg["role_seed"]))
        self.roles = np.sign(rng2.standard_normal((32, self.hdc_dim))).astype(np.float32)
        self.roles[self.roles==0]=1.0
        # shared bipolar codes for all known units
        self.bip = bipolar(self.cont @ self.RP)
        # subsystems (all share same space/basis)
        self.working = []  # recent bipolar items
        self.long_term = np.zeros((self.hdc_dim,), dtype=np.float32)  # bundled associative trace
        self.long_term_index = {}  # label -> vector (explicit memory table, same space)
        self.episodic = []  # list of episode records
        self.relations = []  # (subj,rel,obj) stored as bound hv
        self.seq_memory = {}  # context tuple -> count dict
        self.seq_hdc = np.zeros((self.hdc_dim,), dtype=np.float32)

    # --- semantic encoding (shared)
    def encode_cont(self, text: str):
        if text in self.idx: return self.cont[self.idx[text]]
        # unknown: deterministic hash fallback in same dim
        rng=np.random.default_rng(abs(hash(text)) % (2**32))
        v=rng.standard_normal(self.D).astype(np.float32); return v/(np.linalg.norm(v)+1e-12)

    def encode_bip(self, text: str):
        if text in self.idx: return self.bip[self.idx[text]]
        return bipolar(self.encode_cont(text) @ self.RP)

    # --- context / working memory
    def push_working(self, item: str, max_items: int = 8):
        self.working.append(self.encode_bip(item))
        if len(self.working) > max_items:
            self.working = self.working[-max_items:]

    def working_context(self):
        if not self.working: return np.ones(self.hdc_dim, dtype=np.float32)
        return bundle(self.working)

    # --- long-term memory
    def remember(self, key: str, value: str):
        kv = bind(self.encode_bip(key), self.encode_bip(value))
        self.long_term = self.long_term + kv
        self.long_term_index[key] = value

    def recall(self, key: str, topk=5):
        # unbind: long_term contains sum bind(key_i, value_i); probe = bind(long_term, key)
        probe = bind(np.where(self.long_term>=0,1.0,-1.0).astype(np.float32), self.encode_bip(key))
        # cleanup against shared codebook (same space)
        sims = (self.bip @ probe) / self.hdc_dim
        order = np.argsort(-sims)[:topk]
        return [(self.texts[i], float(sims[i])) for i in order]

    # --- episodic memory
    def store_episode(self, items: list[str]):
        vecs = [bind(self.roles[i % len(self.roles)], self.encode_bip(t)) for i,t in enumerate(items)]
        ep = bundle(vecs)
        self.episodic.append({"items": items, "hv": ep})

    def recall_episode(self, cue: str, topk=3):
        q = self.encode_bip(cue)
        scored = []
        for ep in self.episodic:
            scored.append((float((ep["hv"] @ q)/self.hdc_dim), ep["items"]))
        scored.sort(reverse=True)
        return scored[:topk]

    # --- relationships
    def store_relation(self, subj: str, rel: str, obj: str):
        hv = bind(bind(self.encode_bip(subj), permute(self.encode_bip(rel),1)), permute(self.encode_bip(obj),2))
        self.relations.append({"s":subj,"r":rel,"o":obj,"hv":hv})

    def query_relation_object(self, subj: str, rel: str, topk=5):
        # stored hv = bind(bind(s,perm(r,1)), perm(o,2)); unbind to get object probe
        scores = np.zeros(len(self.texts), dtype=np.float32)
        matches = [rec for rec in self.relations if rec["s"]==subj and rec["r"]==rel]
        for rec in matches:
            o_probe = permute(bind(rec["hv"], bind(self.encode_bip(subj), permute(self.encode_bip(rel), 1))), -2)
            scores += (self.bip @ o_probe) / self.hdc_dim
        # cleanup via shared codebook; if ambiguous fall back to direct stored object vector
        if matches:
            for rec in matches:
                scores += 0.5 * ((self.bip @ self.encode_bip(rec["o"])) / self.hdc_dim)
        order=np.argsort(-scores)[:topk]
        return [(self.texts[i], float(scores[i])) for i in order]

    # --- sequence processing / prediction
    def observe_sequence(self, tokens: list[str], order=2):
        ids = [self.idx.get(t) for t in tokens if t in self.idx]
        for i in range(len(ids)-order):
            ctx = tuple(ids[i:i+order])
            nxt = ids[i+order]
            self.seq_memory.setdefault(ctx, {})
            self.seq_memory[ctx][nxt] = self.seq_memory[ctx].get(nxt,0)+1
            key = bundle([bind(self.roles[j], self.bip[ctx[j]]) for j in range(len(ctx))])
            self.seq_hdc = self.seq_hdc + bind(key, self.bip[nxt])

    def predict_next(self, context: list[str], order=2, topk=5):
        ids = [self.idx.get(t) for t in context if t in self.idx]
        scores = np.zeros(len(self.texts), dtype=np.float64)
        # count memory
        ctx = tuple(ids[-order:]) if len(ids)>=order else tuple(ids)
        counts = self.seq_memory.get(ctx, {})
        total = sum(counts.values())
        for k,v in counts.items(): scores[k] += v/max(total,1)
        # hdc memory
        if len(ctx)>0:
            key = bundle([bind(self.roles[j], self.bip[ctx[j]]) for j in range(len(ctx))])
            probe = bind(np.where(self.seq_hdc>=0,1.0,-1.0).astype(np.float32), key)
            scores += 0.3 * np.maximum((self.bip @ probe)/self.hdc_dim, 0)
        # semantic continuity
        if ids:
            c = l2norm(np.mean(self.cont[ids[-order:]], axis=0))
            scores += 0.05 * (self.cont @ c)
        order_idx = np.argsort(-scores)[:topk]
        return [(self.texts[i], float(scores[i])) for i in order_idx]

    # --- generation
    def generate(self, prompt: list[str], max_new=10, order=2):
        out = list(prompt)
        for _ in range(max_new):
            cands = self.predict_next(out, order=order, topk=5)
            if not cands: break
            # deterministic: pick best not causing immediate 3-repeat
            nxt = cands[0][0]
            for w,_ in cands:
                if len(out)<2 or not (out[-1]==w and out[-2]==w):
                    nxt=w; break
            out.append(nxt)
        return out

    def generate_brain_direct(self, prompt: list[str], max_new=10, order=2):
        """Direct HDC-brain recall only: no LM, no external scoring model.
        Reads next token by unbinding the sequence memory trace with the bound context key."""
        out = list(prompt)
        for _ in range(max_new):
            ids = [self.idx.get(t) for t in out if t in self.idx]
            ctx = tuple(ids[-order:]) if len(ids) >= order else tuple(ids)
            if len(ctx) == 0:
                break
            # direct brain read: bind(context roles) -> unbind from seq_hdc trace -> cleanup
            key = bundle([bind(self.roles[j], self.bip[ctx[j]]) for j in range(len(ctx))])
            probe = bind(np.where(self.seq_hdc >= 0, 1.0, -1.0).astype(np.float32), key)
            sims = (self.bip @ probe) / self.hdc_dim
            # cleanup to nearest known unit (brain codebook)
            order_idx = np.argsort(-sims)
            nxt = self.texts[int(order_idx[0])]
            # avoid immediate 3-repeat by taking next candidate
            if len(out) >= 2 and out[-1] == nxt and out[-2] == nxt:
                for k in order_idx[1:10]:
                    cand = self.texts[int(k)]
                    if not (out[-1] == cand and out[-2] == cand):
                        nxt = cand; break
            out.append(nxt)
        return out

    def status(self):
        return {
            "runtime_loads_models": False,
            "primary_source": self.cfg.get("primary_source"),
            "selected_representation": self.cfg.get("selected_representation"),
            "pca_dim": self.D,
            "hdc_dim": self.hdc_dim,
            "n_units": len(self.texts),
            "working_items": len(self.working),
            "long_term_keys": len(self.long_term_index),
            "episodes": len(self.episodic),
            "relations": len(self.relations),
            "seq_contexts": len(self.seq_memory),
        }


def demo():
    rt = SmolLMUnifiedRuntime()
    print("status:", json.dumps(rt.status(), ensure_ascii=False))
    # semantic
    print("encode 'cat' dim:", rt.encode_cont('cat').shape, "bip:", rt.encode_bip('cat').shape)
    # working memory
    for w in ["the","cat","sat","on","the","mat"]:
        rt.push_working(w)
    print("working context dim:", rt.working_context().shape)
    # long term
    rt.remember("cat","animal"); rt.remember("dog","animal")
    print("recall animal via cat:", rt.recall("cat", topk=3))
    # episodic
    rt.store_episode(["cat","sat","mat"])
    rt.store_episode(["dog","ran","hill"])
    print("episode cue cat:", rt.recall_episode("cat"))
    # relations (use in-vocab objects)
    rt.store_relation("cat","on","mat")
    rt.store_relation("dog","at","door")
    print("relation query cat on ? :", rt.query_relation_object("cat","on"))
    # sequence
    seqs = [["the","cat","sat","on","the","mat"],["the","dog","ran","to","the","door"],["a","bird","sat","on","the","tree"]]
    for s in seqs: rt.observe_sequence(s, order=2)
    print("predict after ['the','cat']:", rt.predict_next(["the","cat"], order=2))
    print("generate:", rt.generate(["the","cat"], max_new=6, order=2))

if __name__ == '__main__':
    demo()
