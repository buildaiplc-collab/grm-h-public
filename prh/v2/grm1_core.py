"""GRM-1 core: nibble decomposition, outer-product matrices, context matrices, NIDs.
Deterministic. No neural training.
"""
from __future__ import annotations
import hashlib, json
import numpy as np

def decompose_16bit(value: int):
    """Return 4 nibbles MSB->LSB normalized by 15."""
    if not (0 <= value <= 0xFFFF): raise ValueError(value)
    nibbles = [ (value >> shift) & 0xF for shift in (12,8,4,0) ]
    return np.array([n/15.0 for n in nibbles], dtype=np.float64)

def decompose_32bit(value: int):
    if not (0 <= value <= 0xFFFFFFFF): raise ValueError(value)
    hi = (value >> 16) & 0xFFFF
    lo = value & 0xFFFF
    return decompose_16bit(hi), decompose_16bit(lo), hi, lo

def outer_matrix(r1, r2):
    r1=np.asarray(r1,dtype=np.float64); r2=np.asarray(r2,dtype=np.float64)
    return np.outer(r1,r2)  # 4x4

def matrix_from_32bit(value: int):
    r1,r2,hi,lo = decompose_32bit(value)
    return outer_matrix(r1,r2), r1, r2, hi, lo

class GRM1Core:
    def __init__(self, decay_a=0.5, decay_b=0.85):
        self.decay_a=decay_a
        self.decay_b=decay_b
        self.ctxA=np.zeros((4,4),dtype=np.float64)
        self.ctxB=np.zeros((4,4),dtype=np.float64)
        self.nid_table = {} # nid -> record

    def reset_context(self):
        self.ctxA.fill(0.0); self.ctxB.fill(0.0)

    def update_context(self, M):
        M=np.asarray(M,dtype=np.float64)
        self.ctxA = self.decay_a*self.ctxA + M
        self.ctxB = self.decay_b*self.ctxB + M
        return self.ctxA.copy(), self.ctxB.copy()

    def stable_nid(self, text: str) -> str:
        return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]

    def register(self, text: str, matrix: np.ndarray, meta=None):
        nid=self.stable_nid(text)
        rec = {"nid":nid, "text":text, "matrix":np.asarray(matrix,dtype=np.float64).tolist(), "meta":meta or {}}
        self.nid_table[nid]=rec
        return nid

    def lookup(self, nid): return self.nid_table.get(nid)

    def matrix_similarity(self, A,B):
        a=np.asarray(A,dtype=np.float64).ravel(); b=np.asarray(B,dtype=np.float64).ravel()
        return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

    def retrieve_by_matrix(self, M, topk=5):
        M=np.asarray(M,dtype=np.float64)
        scored=[]
        for nid,rec in self.nid_table.items():
            s=self.matrix_similarity(M, np.array(rec["matrix"]))
            scored.append((s, nid, rec["text"]))
        scored.sort(reverse=True)
        return scored[:topk]

    def vector_to_blocks(self, vec, n_blocks=8):
        """Deterministic reversible-ish encoding: map shared vector dims into 32-bit blocks.
        Source of truth remains the original vector; this is a derived matrix representation."""
        v=np.asarray(vec,dtype=np.float32).ravel()
        # quantize to uint16 per chunk
        blocks=[]
        # normalize to 0..65535 based on min/max per block
        chunk = max(1, int(math.ceil(len(v)/ (n_blocks*2))))
        # produce 32-bit values from pairs of 16-bit chunks
        vals=[]
        for i in range(0, len(v), chunk):
            seg=v[i:i+chunk]
            # deterministic signed quantization
            x=float(np.mean(seg))
            # map tanh-scaled to uint16
            q=int((math.tanh(x)*0.5+0.5)*65535)
            q=max(0,min(65535,q))
            vals.append(q)
        while len(vals) < n_blocks*2: vals.append(0)
        vals=vals[:n_blocks*2]
        for i in range(0,len(vals),2):
            blocks.append(((vals[i] & 0xFFFF)<<16) | (vals[i+1] & 0xFFFF))
        return blocks

    def matrices_from_vector(self, vec, n_blocks=8):
        blocks=self.vector_to_blocks(vec,n_blocks=n_blocks)
        mats=[]
        for b in blocks:
            M,_,_,_,_ = matrix_from_32bit(b)
            mats.append(M)
        return mats, blocks

import math
