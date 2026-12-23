"""Unified representation core. All subsystems use this same SmolLM-derived shared space.
No model loading, no neural training.
"""
from __future__ import annotations
import json, os, hashlib
import numpy as np

def l2norm(x):
    x=np.asarray(x,dtype=np.float32)
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

def cosine(a,b):
    a=l2norm(a); b=l2norm(b); return float(np.dot(a,b))

class RepresentationCore:
    def __init__(self, map_dir: str):
        cfg_path = os.path.join(map_dir, "smollm_v2_map_config.json")
        npz_path = os.path.join(map_dir, "smollm_v2_map.npz")
        if not os.path.exists(cfg_path):
            # fallback to v1
            cfg_path = os.path.join(map_dir, "smollm_map_config.json")
            npz_path = os.path.join(map_dir, "smollm_shared_map.npz")
        self.cfg = json.load(open(cfg_path, encoding="utf-8"))
        npz = np.load(npz_path, allow_pickle=False)
        self.texts = [str(x) for x in npz["texts"]]
        self.vectors = l2norm(npz["vectors"].astype(np.float32) if "vectors" in npz else npz["continuous"].astype(np.float32))
        self.categories = [str(x) for x in npz["categories"]] if "categories" in npz else [str(x) for x in npz.get("kinds", [])]
        self.D = self.vectors.shape[1]
        self.idx = {t:i for i,t in enumerate(self.texts)}
        self.map_dir = map_dir
        self.mean = npz["mean"].astype(np.float32) if "mean" in npz else np.zeros(self.D,dtype=np.float32)
        self.components = npz["components"].astype(np.float32) if "components" in npz else None

    def has(self, text): return text in self.idx

    def encode(self, text: str) -> np.ndarray:
        """Return shared continuous vector (source of truth)."""
        if text in self.idx:
            return self.vectors[self.idx[text]].copy()
        # deterministic fallback for unknown text (hash-based, same dim) - documented
        h = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "little")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.D).astype(np.float32)
        return l2norm(v)

    def encode_many(self, texts): return np.stack([self.encode(t) for t in texts])

    def similarity(self, a, b) -> float:
        va = self.encode(a) if isinstance(a,str) else a
        vb = self.encode(b) if isinstance(b,str) else b
        return cosine(va,vb)

    def nearest(self, query, topk=5):
        v = self.encode(query) if isinstance(query,str) else l2norm(query)
        sims = self.vectors @ v
        idx = np.argsort(-sims)[:topk]
        return [(self.texts[i], float(sims[i])) for i in idx]

    def compose(self, texts, weights=None):
        vecs = [self.encode(t) if isinstance(t,str) else l2norm(t) for t in texts]
        if weights is None: weights = np.ones(len(vecs))/len(vecs)
        v = np.sum([w*x for w,x in zip(weights,vecs)], axis=0)
        return l2norm(v)

    def decompose_topk(self, v, topk=5):
        return self.nearest(v, topk=topk)

    def role_vector(self, role_name: str, dim=None) -> np.ndarray:
        dim = dim or self.D
        seed = int.from_bytes(hashlib.sha256(("role::"+role_name).encode()).digest()[:8],"little")
        rng=np.random.default_rng(seed)
        return l2norm(rng.standard_normal(dim).astype(np.float32))

    def bind_continuous(self, a,b):
        # circular convolution approximation avoided; use elementwise for continuous role binding
        return l2norm(np.asarray(a)*np.asarray(b))

    def info(self):
        return {"n_units": len(self.texts), "dim": self.D, "source": self.cfg.get("source_model", self.cfg.get("primary_source")), "config": self.cfg}
