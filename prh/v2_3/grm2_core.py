"""GRM-2-inspired core pieces for GRM-H (no backprop, no runtime LLM).

Implements practical versions of:
- Stage 1 AMR-style lossless exact token/state snapshots (for exactness where needed)
- Stage 3 working matrix state with gated delta rule: S_t = S_{t-1}(I - beta*k*k^T) + beta*v*k^T
- Stage 4 NRT v2 minimal: nid/key/links/stats, exact+ANN lookup, surprise-based write
- §8.7 surprise e_t as write/learning signal
"""
from __future__ import annotations
import hashlib, math
import numpy as np

def l2(x, eps=1e-9):
    x=np.asarray(x, dtype=np.float32).ravel()
    n=float(np.linalg.norm(x))
    return x/(n+eps), n

def l2m(x, eps=1e-9):
    x=np.asarray(x, dtype=np.float32)
    n=float(np.linalg.norm(x))
    return x/(n+eps), n

class AMRSnapshot:
    """Lossless exact snapshot for tokens/IDs/state metadata.
    Keeps Platonic embeddings for understanding; AMR is for exactness/provenance."""
    @staticmethod
    def encode_token(token_id: int, text: str = "") -> dict:
        b = int(token_id).to_bytes(4, 'little', signed=False)
        nid = hashlib.sha256(b"GRM2-AMR\x00" + b).hexdigest()[:32]
        return {"nid": nid, "token_id": int(token_id), "text": str(text), "bytes": b.hex()}

    @staticmethod
    def decode_token(snapshot: dict) -> int:
        return int(snapshot["token_id"])

class GRM2DeltaState:
    """Stage 3 working matrix state (gated delta rule).
    S_t = S_{t-1}*alpha*(I - beta*k*k^T) + beta*v*k^T
    o_t = S_t * q_t
    """
    def __init__(self, d_k=32, d_v=32, alpha=0.98, beta=0.85):
        self.d_k=int(d_k); self.d_v=int(d_v)
        self.alpha=float(alpha); self.beta=float(beta)
        self.S=np.zeros((self.d_v, self.d_k), dtype=np.float32)

    def reset(self):
        self.S.fill(0.0)

    def _k(self, x):
        k,_=l2(x[:self.d_k] if len(x)>=self.d_k else np.pad(x,(0,self.d_k-len(x))))
        return k.astype(np.float32)

    def _v(self, x):
        v,_=l2(x[:self.d_v] if len(x)>=self.d_v else np.pad(x,(0,self.d_v-len(x))))
        return v.astype(np.float32)

    def read(self, q):
        qv=self._k(q)
        o=self.S @ qv
        return o.astype(np.float32), qv

    def surprise(self, x):
        """§8.7 surprise e_t = ||v - S_{t-1}k|| / ||v||"""
        k=self._k(x); v=self._v(x)
        pred=self.S @ k
        err=v - pred
        e=float(np.linalg.norm(err) / (np.linalg.norm(v) + 1e-9))
        return e, k, v, pred.astype(np.float32)

    def update(self, x, alpha=None, beta=None):
        a=self.alpha if alpha is None else float(alpha)
        b=self.beta if beta is None else float(beta)
        e,k,v,pred=self.surprise(x)
        # S = S*a*(I - b*k*k^T) + b*v*k^T
        Sk = (self.S @ k).astype(np.float32)
        self.S = (a*(self.S - b*np.outer(Sk, k)) + b*np.outer(v, k)).astype(np.float32)
        return e

    def update_kv(self, k, v, alpha=None, beta=None):
        a=self.alpha if alpha is None else float(alpha)
        b=self.beta if beta is None else float(beta)
        k,_=l2(k); v,_=l2(v)
        pred=self.S @ k
        e=float(np.linalg.norm(v-pred)/(np.linalg.norm(v)+1e-9))
        Sk=(self.S @ k).astype(np.float32)
        self.S = (a*(self.S - b*np.outer(Sk, k)) + b*np.outer(v, k)).astype(np.float32)
        return e

    def state_vector(self, out_dim=None):
        flat=self.S.astype(np.float32).ravel()
        if out_dim is None: out_dim=flat.size
        out=np.zeros(int(out_dim), dtype=np.float32)
        n=min(len(out), len(flat))
        out[:n]=flat[:n]
        outn,_=l2(out)
        return outn

class NRTv2:
    """Minimal NRT v2: records + exact lookup + ANN-like cosine lookup + surprise write."""
    def __init__(self, key_dim=64, max_records=50000):
        self.key_dim=int(key_dim)
        self.max_records=int(max_records)
        self.records=[] # list of dict
        self.by_nid={}
        self._keys=None # np array [N,key_dim]

    def _nid(self, payload: bytes) -> str:
        return hashlib.sha256(b"GRM2-NODE\x00" + payload).hexdigest()[:32]

    def _key(self, vec):
        k,_=l2(vec)
        if len(k) < self.key_dim: k=np.pad(k,(0,self.key_dim-len(k)))
        return k[:self.key_dim].astype(np.float32)

    def exact(self, nid):
        return self.by_nid.get(nid)

    def add(self, vec, payload: dict, surprise: float, links=None, stats=None, force=False, theta_w=0.15):
        if (not force) and surprise < theta_w:
            return None
        key=self._key(vec)
        raw = (str(payload.get('token_id',''))+'|'+str(payload.get('text',''))).encode('utf-8',errors='ignore')
        nid=self._nid(raw + key.tobytes()[:16])
        rec={
            'nid': nid,
            'key': key.copy(),
            'payload': dict(payload),
            'links': dict(links or {}),
            'stats': dict(stats or {}),
        }
        rec['stats'].setdefault('count',0)
        rec['stats']['count'] += 1
        rec['stats']['surprise']=float(surprise)
        existing=self.by_nid.get(nid)
        if existing is not None:
            existing['stats']['count']=existing['stats'].get('count',0)+1
            existing['stats']['surprise']=0.9*existing['stats'].get('surprise',surprise)+0.1*float(surprise)
            # small key consolidation
            existing['key']=l2(0.9*existing['key'] + 0.1*key)[0]
            self._rebuild_keys()
            return existing['nid']
        self.records.append(rec)
        self.by_nid[nid]=rec
        if len(self.records) > self.max_records:
            # forget least useful (low count, old-ish by position)
            self.records.sort(key=lambda r:(r['stats'].get('pinned',0), r['stats'].get('count',0), -r['stats'].get('surprise',0)))
            drop=self.records.pop(0)
            self.by_nid.pop(drop['nid'], None)
        self._rebuild_keys()
        return nid

    def _rebuild_keys(self):
        if not self.records:
            self._keys=None
        else:
            self._keys=np.stack([r['key'] for r in self.records]).astype(np.float32)

    def ann(self, query_vec, k=8):
        if not self.records or self._keys is None:
            return []
        q=self._key(query_vec)
        sims=self._keys @ q
        kk=min(int(k), len(self.records))
        idx=np.argpartition(-sims, kk-1)[:kk]
        idx=idx[np.argsort(-sims[idx])]
        return [(self.records[i], float(sims[i])) for i in idx]

    def query(self, query_vec, k=8):
        # exact-ish by top ANN candidates; real exact lookup is by nid
        return self.ann(query_vec, k=k)

    def write_if_surprising(self, vec, payload, surprise, theta_w=0.15, links=None, stats=None):
        return self.add(vec, payload, surprise, links=links, stats=stats, force=False, theta_w=theta_w)
