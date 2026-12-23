"""Metrics for PRH experiment: CKA, RSA, nearest-neighbor overlap, Procrustes.
All math-only (no gradient training)."""
from __future__ import annotations

import numpy as np


def l2norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al.). X:[n,d1], Y:[n,d2], same n."""
    Xc = center(X.astype(np.float64))
    Yc = center(Y.astype(np.float64))
    # Use feature-space formulation: ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    # Equivalent to HSIC normalization but avoids n*n Gram matrices.
    xty = Xc.T @ Yc
    num = float(np.sum(xty * xty))
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc
    denom = float(np.sqrt(np.sum(xtx * xtx) * np.sum(yty * yty)))
    return num / denom if denom > 0 else 0.0


def pairwise_cosine(X: np.ndarray) -> np.ndarray:
    Xn = l2norm(X.astype(np.float64))
    return Xn @ Xn.T


def rsa_spearman(X: np.ndarray, Y: np.ndarray) -> float:
    """RSA: Spearman correlation between upper-triangle pairwise cosine-distance matrices."""
    Dx = 1.0 - pairwise_cosine(X)
    Dy = 1.0 - pairwise_cosine(Y)
    iu = np.triu_indices(len(X), k=1)
    a = Dx[iu]
    b = Dy[iu]
    return float(spearmanr(a, b))


def spearmanr(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 0 else 0.0


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    # handle ties simply by average rank (sufficient here)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            avg = (i + j) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def nearest_neighbor_overlap(X: np.ndarray, Y: np.ndarray, k: int = 5) -> float:
    """Mean fraction of shared top-k neighbors (excluding self) between two spaces."""
    Xn = l2norm(X)
    Yn = l2norm(Y)
    n = len(Xn)
    overlaps = []
    for i in range(n):
        sx = Xn @ Xn[i]; sx[i] = -np.inf
        sy = Yn @ Yn[i]; sy[i] = -np.inf
        nx = set(np.argsort(-sx)[:k].tolist())
        ny = set(np.argsort(-sy)[:k].tolist())
        overlaps.append(len(nx & ny) / k)
    return float(np.mean(overlaps))


def fit_procrustes(X: np.ndarray, Y: np.ndarray) -> dict:
    """Fit orthogonal Procrustes: min_R ||X R - Y||_F, R orthogonal.
    X, Y: [n, d] same dim. Returns dict with R and fit metadata.
    Fit ONLY on provided rows."""
    Xc = X.astype(np.float64)
    Yc = Y.astype(np.float64)
    muX = Xc.mean(axis=0)
    muY = Yc.mean(axis=0)
    Xz = Xc - muX
    Yz = Yc - muY
    M = Xz.T @ Yz
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    return {"R": R.astype(np.float32), "muX": muX.astype(np.float32), "muY": muY.astype(np.float32)}


def apply_procrustes(X: np.ndarray, model: dict) -> np.ndarray:
    return ((X.astype(np.float32) - model["muX"]) @ model["R"] + model["muY"]).astype(np.float32)


def alignment_metrics(X: np.ndarray, Y: np.ndarray, model: dict, k: int = 5) -> dict:
    """Evaluate alignment on held-out data (X mapped toward Y)."""
    Xa = apply_procrustes(X, model)
    # cosine after alignment
    cos = float(np.mean(np.sum(l2norm(Xa) * l2norm(Y), axis=1)))
    # mse
    mse = float(np.mean((Xa - Y.astype(np.float32)) ** 2))
    # residual relative to centered Y
    y_norm = float(np.mean(np.sum((Y - Y.mean(axis=0)) ** 2, axis=1)))
    rel_resid = float(np.mean(np.sum((Xa - Y) ** 2, axis=1)) / max(y_norm, 1e-12))
    # NN preservation: neighbors of aligned X vs neighbors of Y
    nn = nearest_neighbor_overlap(Xa, Y, k=k)
    return {"aligned_cosine": cos, "aligned_mse": mse, "relative_residual": rel_resid,
            f"nn_overlap_at{k}": nn}


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return (float("nan"), float("nan"), float("nan"))
    boots = [float(np.mean(rng.choice(v, size=len(v), replace=True))) for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(v)), float(lo), float(hi)
