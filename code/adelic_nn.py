"""Adelic Neural Network (architecturally faithful, no backprop).

Based on:
- AOE (arXiv:2606.14108): real + p-adic expansion components, product-space structure.
- Adelic UAT (arXiv:2611.35077): real output approximated by real networks gated/modulated by
  p-adic ball-indicator / Fourier(character) features.
- p-adic character features (arXiv:2603.29905): characters on Z_p via p-adic fractional parts.

This implementation:
- builds adelic embeddings for integer/token IDs: [real, p-adic digits for primes...]
- computes p-adic ball indicators (prefix digits) and character Fourier features
- combines real branch + p-adic-gated/modulated branches into output vector
- fits readout with closed-form ridge / local Hebbian updates (no backprop)

No runtime LLM. No transformer training.
"""
from __future__ import annotations
import math, hashlib
import numpy as np

def l2(x, eps=1e-9):
    x=np.asarray(x,dtype=np.float32).ravel()
    n=float(np.linalg.norm(x))
    return x/(n+eps), n

def padic_digits(n: int, p: int, N: int):
    """N p-adic digits (least significant first) for non-negative integer n."""
    n=int(abs(n))
    out=np.zeros(N, dtype=np.float32)
    for i in range(N):
        out[i]=float(n % p)
        n //= p
    return out

def padic_fractional_digits(n: int, p: int, N: int):
    """Digits for p-adic fractional part proxy of integer n: n / p^k representation."""
    # for integer n, use digits of n in base p as coefficients a0..a_{N-1}
    return padic_digits(n,p,N)

def padic_ball_id(n: int, p: int, depth: int):
    """Ball/prefix indicator id at depth (first `depth` p-adic digits)."""
    n=int(abs(n))
    digits=[]
    for _ in range(depth):
        digits.append(n % p); n//=p
    # encode as integer
    bid=0; mul=1
    for d in digits:
        bid += int(d)*mul; mul*=p
    return int(bid)

def char_features_from_digits(digits, p: int, max_m: int = 4):
    """Character/Fourier features using p-adic fractional part approximation.
    chi_m(x)=exp(2*pi*i*m*{x}_p), {x}_p ~ sum a_j / p^(j+1).
    Returns cos/sin features for m=1..max_m.
    """
    digits=np.asarray(digits,dtype=np.float64)
    # fractional part
    frac=0.0
    denom=float(p)
    for a in digits:
        frac += float(a)/denom
        denom *= float(p)
    feats=[]
    for m in range(1,max_m+1):
        ang=2.0*math.pi*m*frac
        feats.append(math.cos(ang))
        feats.append(math.sin(ang))
    return np.asarray(feats, dtype=np.float32)

class AdelicEmbedding:
    """AOE-style adelic embedding: real + p-adic components for selected primes."""
    def __init__(self, primes=(2,3,5,7,11), digits=8, char_m=4, include_real=True):
        self.primes=tuple(int(p) for p in primes)
        self.digits=int(digits)
        self.char_m=int(char_m)
        self.include_real=bool(include_real)

    def dim(self):
        # real(1) + per prime: digits + char features(2*char_m) + ball onehot depth2 not stored dense; use scalar ids separately
        per = self.digits + 2*self.char_m
        return (1 if self.include_real else 0) + len(self.primes)*per

    def embed_int(self, n: int):
        n=int(n)
        parts=[]
        if self.include_real:
            # stable real component (magnitude/normalized id)
            parts.append(np.array([math.tanh(n/1000.0)], dtype=np.float32))
        for p in self.primes:
            d=padic_digits(n,p,self.digits).astype(np.float32) / float(max(1,p-1))
            c=char_features_from_digits(padic_digits(n,p,self.digits), p, max_m=self.char_m)
            parts.append(d); parts.append(c)
        return np.concatenate(parts).astype(np.float32)

    def embed_vector(self, vec, quant=1000):
        """Embed a real vector by quantizing coordinates into adelic integer signatures + real."""
        v=np.asarray(vec,dtype=np.float32).ravel()
        # real part
        parts=[v.astype(np.float32)]
        # p-adic signatures of quantized coordinates (AOE-like structural signature)
        q=np.clip(np.round((np.tanh(v)*0.5+0.5)*quant),0,quant).astype(np.int64)
        # aggregate per prime over coords (keeps fixed size)
        for p in self.primes:
            D=np.stack([padic_digits(int(x),p,self.digits) for x in q], axis=0) # [len(v),digits]
            mean=D.mean(axis=0)/(max(1,p-1))
            # character features from aggregated fractional part
            frac_digits=D.mean(axis=0)
            # build char features from integer-like summary
            # use coordinate-summed signature
            s=int(np.sum(q) % (p**self.digits))
            ch=char_features_from_digits(padic_digits(s,p,self.digits), p, max_m=self.char_m)
            parts.append(mean.astype(np.float32)); parts.append(ch.astype(np.float32))
        return np.concatenate(parts).astype(np.float32)

    def ball_ids(self, n: int, depth=2):
        n=int(n)
        return {p: padic_ball_id(n,p,depth) for p in self.primes}

class AdelicNeuralNet:
    """Real output from real branch + p-adic gated/modulated branches.

    UAT-inspired form (simplified/constructive):
      y(x,z) = W_real * phi_real(x) + sum_b g_b(z_p) * W_b * phi_real(x)
    where z_p are p-adic ball/character features and g_b are indicator/modulation gates.

    No backprop: W fitted by ridge least squares; gates are fixed adelic features.
    """
    def __init__(self, in_dim, out_dim, primes=(2,3,5,7,11), digits=8, char_m=4, n_balls=32, ridge=1.0, seed=0):
        self.in_dim=int(in_dim); self.out_dim=int(out_dim)
        self.primes=tuple(primes); self.digits=int(digits); self.char_m=int(char_m)
        self.n_balls=int(n_balls); self.ridge=float(ridge)
        rng=np.random.default_rng(seed)
        # random projection for real branch (fixed)
        self.P = rng.standard_normal((self.in_dim, 128)).astype(np.float32) / math.sqrt(max(1,self.in_dim))
        self.b = rng.standard_normal(128).astype(np.float32)*0.01
        # p-adic gate projection (fixed) from char/ball features -> n_balls gates
        gate_in = len(self.primes)*(self.digits + 2*self.char_m)
        self.GP = rng.standard_normal((gate_in, self.n_balls)).astype(np.float32) / math.sqrt(max(1,gate_in))
        # readout weights: [real(128) + gated(128)] -> out
        self.W = np.zeros((self.out_dim, 256), dtype=np.float32)
        self._X=[]; self._Y=[]

    def _phi_real(self, x):
        x=np.asarray(x,dtype=np.float32).ravel()
        if x.shape[0] != self.P.shape[0]:
            # project/pad
            z=np.zeros(self.P.shape[0],dtype=np.float32)
            n=min(len(z),len(x)); z[:n]=x[:n]; x=z
        h = np.tanh(x @ self.P + self.b)
        return h.astype(np.float32)

    def _padic_features(self, n_or_vec, quant=1000):
        # build fixed-size p-adic feature vector
        feats=[]
        if np.isscalar(n_or_vec):
            n=int(n_or_vec)
            for p in self.primes:
                d=padic_digits(n,p,self.digits)/(max(1,p-1))
                c=char_features_from_digits(padic_digits(n,p,self.digits),p,max_m=self.char_m)
                feats.append(d.astype(np.float32)); feats.append(c.astype(np.float32))
        else:
            v=np.asarray(n_or_vec,dtype=np.float32).ravel()
            q=np.clip(np.round((np.tanh(v)*0.5+0.5)*quant),0,quant).astype(np.int64)
            ssum=int(np.sum(q) % 10**6)
            for p in self.primes:
                D=np.stack([padic_digits(int(x),p,self.digits) for x in q],axis=0)
                mean=D.mean(axis=0)/(max(1,p-1))
                c=char_features_from_digits(padic_digits(int(ssum % (p**self.digits)),p,self.digits),p,max_m=self.char_m)
                feats.append(mean.astype(np.float32)); feats.append(c.astype(np.float32))
        return np.concatenate(feats).astype(np.float32)

    def _gate(self, padic_feat):
        g = np.tanh(padic_feat @ self.GP)  # [-1,1], relaxed ball/character gates
        # make sparse-ish nonnegative gate mask
        g = (g + 1.0) / 2.0
        return g.astype(np.float32)

    def features(self, x_real, x_padic_source):
        hr=self._phi_real(x_real)
        pf=self._padic_features(x_padic_source)
        g=self._gate(pf) # [n_balls]
        # modulate real hidden by p-adic gates (UAT relaxation: modulation/gating)
        # compress gates to 128 by fixed blocks
        block = np.zeros(128, dtype=np.float32)
        for i,val in enumerate(g):
            block[i % 128] += float(val)
        block = block / (1.0 + np.max(block))
        hg = hr * (0.5 + block)  # gated branch
        feat=np.concatenate([hr, hg]).astype(np.float32)
        return feat

    def predict(self, x_real, x_padic_source):
        f=self.features(x_real, x_padic_source)
        y = self.W @ f
        return y.astype(np.float32), f

    def add_sample(self, x_real, x_padic_source, y):
        f=self.features(x_real, x_padic_source)
        self._X.append(f.astype(np.float32)); self._Y.append(np.asarray(y,dtype=np.float32).ravel())

    def fit_ridge(self, max_samples=5000):
        if not self._X: return
        X=np.stack(self._X[-max_samples:]).astype(np.float32)
        Y=np.stack(self._Y[-max_samples:]).astype(np.float32)
        # ridge: W = Y^T X (X^T X + lam I)^-1
        XtX = X.T @ X
        lam=self.ridge * np.eye(XtX.shape[0], dtype=np.float32)
        A = XtX + lam
        B = X.T @ Y
        # solve A * Wt = B
        Wt = np.linalg.solve(A, B).astype(np.float32)
        self.W = Wt.T.astype(np.float32)

    def partial_fit_local(self, x_real, x_padic_source, y, lr=0.05):
        # local Hebbian/ridge-like update (no backprop through gates/projections)
        y=np.asarray(y,dtype=np.float32).ravel(); pred,f=self.predict(x_real,x_padic_source)
        err = y - pred
        self.W = self.W + lr * np.outer(err, f).astype(np.float32)
        # mild decay
        self.W *= 0.9995
