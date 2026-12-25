"""Adelic (proxi-adelic) primitives for GRM-I.

Practical v0 representation:
- real component: float vector
- p-adic component: truncated base-p digits + p-adic character (Fourier) features

This follows the implementation-friendly direction from adelic/p-adic NN literature:
- arXiv:2611.35077 (adelic architectures / p-adic ball gating + character modulation)
- arXiv:2603.29905 (p-adic character features)
"""
from __future__ import annotations

import math
import numpy as np


def l2(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).ravel()
    n = float(np.linalg.norm(x))
    return x / (n + eps)


def padic_digits(n: int, p: int, depth: int) -> np.ndarray:
    """Least-significant-first p-adic digits of a non-negative integer."""
    n = abs(int(n))
    out = np.zeros(depth, dtype=np.float32)
    for i in range(depth):
        out[i] = float(n % p)
        n //= p
    return out


def padic_ball_id(n: int, p: int, depth: int) -> int:
    n = abs(int(n))
    bid = 0
    mul = 1
    for _ in range(depth):
        bid += (n % p) * mul
        n //= p
        mul *= p
    return int(bid)


def char_features_from_digits(digits: np.ndarray, p: int, max_m: int = 4) -> np.ndarray:
    """Cos/sin features of chi_m(x)=exp(2*pi*i*m*{x}_p)."""
    frac = 0.0
    denom = float(p)
    for a in np.asarray(digits, dtype=np.float64):
        frac += float(a) / denom
        denom *= float(p)
    feats = []
    for m in range(1, max_m + 1):
        ang = 2.0 * math.pi * m * frac
        feats.append(math.cos(ang))
        feats.append(math.sin(ang))
    return np.asarray(feats, dtype=np.float32)


class AdelicCodec:
    """Encodes a real vector/history summary into proxi-adelic features.

    Places: real (R) + finite primes Q_p.
    """

    def __init__(self, primes=(2, 3, 5), digits: int = 8, char_m: int = 4, quant: int = 1024):
        self.primes = tuple(int(p) for p in primes)
        self.digits = int(digits)
        self.char_m = int(char_m)
        self.quant = int(quant)

    @property
    def p_feature_dim(self) -> int:
        # per prime: normalized digits + char cos/sin features
        return len(self.primes) * (self.digits + 2 * self.char_m)

    def quantize_scalar(self, x: float) -> int:
        # map R -> bounded integer index for p-adic signature
        y = math.tanh(float(x)) * 0.5 + 0.5
        return int(np.clip(round(y * self.quant), 0, self.quant))

    def encode_padic(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=np.float32).ravel()
        if v.size == 0:
            return np.zeros(self.p_feature_dim, dtype=np.float32)
        # stable integer signature from vector
        q = [self.quantize_scalar(v[i]) for i in range(v.size)]
        sig = int(np.sum(np.asarray(q, dtype=np.int64)) % (10**9))
        feats = []
        for p in self.primes:
            d = padic_digits(sig, p, self.digits) / float(max(1, p - 1))
            c = char_features_from_digits(padic_digits(sig, p, self.digits), p, max_m=self.char_m)
            feats.append(d.astype(np.float32))
            feats.append(c.astype(np.float32))
        return np.concatenate(feats).astype(np.float32)

    def ball_ids(self, x: np.ndarray, depth: int = 2) -> dict[int, int]:
        v = np.asarray(x, dtype=np.float32).ravel()
        sig = int(np.sum([self.quantize_scalar(v[i]) for i in range(v.size)]) % (10**9)) if v.size else 0
        return {p: padic_ball_id(sig, p, depth) for p in self.primes}
