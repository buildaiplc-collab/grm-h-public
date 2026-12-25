"""Neural synchronization (CTM-style) for GRM-I.

S^{t} = Z^{t} (Z^{t})^T over post-activation histories.
We compute a simple normalized synchronization matrix and expose flattened features.
"""
from __future__ import annotations

import numpy as np


def synchronization_matrix(z_history: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """z_history: [D, T] post-activations over ticks. Returns [D, D]."""
    Z = np.asarray(z_history, dtype=np.float32)
    if Z.ndim != 2:
        raise ValueError("z_history must be [D, T]")
    S = Z @ Z.T
    denom = np.sqrt(np.sum(Z * Z, axis=1, keepdims=True) + eps)
    S = S / (denom @ denom.T + eps)
    return S.astype(np.float32)


def sync_features(S: np.ndarray, n_pairs: int = 32, seed: int = 0) -> np.ndarray:
    """Deterministic subsample of pairwise sync values (CTM neuron-pair sampling idea)."""
    D = S.shape[0]
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(D)
    vals = S[iu]
    if vals.size <= n_pairs:
        out = np.zeros(n_pairs, dtype=np.float32)
        out[: vals.size] = vals
        return out
    idx = rng.choice(vals.size, size=n_pairs, replace=False)
    return vals[idx].astype(np.float32)
