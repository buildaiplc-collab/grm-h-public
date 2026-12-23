"""PRH-based HDC text generator (no neural LM at inference time).

Uses frozen MiniCPM/SmolLM static embeddings (pre-extracted), Procrustes-aligned
shared space, and HDC n-gram associative memory. No gradient training.
"""
from __future__ import annotations

import json, os, sys, math
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from transfer_lib import PCAProjector, l2norm, random_projection, bipolar  # noqa: E402
from prh_lib import fit_procrustes, apply_procrustes  # noqa: E402


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = x / max(temp, 1e-8)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


@dataclass
class GenConfig:
    pca_dim: int = 128
    hdc_dim: int = 10000
    orders: Tuple[int, ...] = (1, 2, 3)
    seed: int = 1
    alpha: float = 0.5  # blend weight: continuous sim vs hdc sim in hybrid
    top_k: int = 20
    temperature: float = 0.8
    repetition_penalty: float = 1.15
    max_tokens: int = 30
    deterministic: bool = False
    rep_mode: str = "hybrid"  # continuous|bipolar|hybrid
    space: str = "aligned_shared"  # aligned_shared|minicpm|smollm|unaligned_concat
    shared_direction: str = "minicpm_to_smollm"  # which aligned space


class SharedMap:
    """Frozen shared representation map built from pre-extracted static embeddings."""

    def __init__(self, root_dir: str = ROOT, prh_dir: str = HERE, pca_dim: int = 128, seed: int = 0):
        self.root_dir = root_dir
        self.prh_dir = prh_dir
        self.pca_dim = pca_dim
        self.seed = seed
        meta = json.load(open(os.path.join(root_dir, "data", "extraction_metadata.json"), encoding="utf-8"))
        self.units = meta["units"]
        self.texts = [u["text"] for u in self.units]
        self.kinds = np.array([u["kind"] for u in self.units])
        self.groups = np.array([u["group"] for u in self.units])
        self.idx = {t: i for i, t in enumerate(self.texts)}
        self.minicpm = np.load(os.path.join(root_dir, "data", "embeddings_static.npz"))["vectors"].astype(np.float32)
        self.smollm = np.load(os.path.join(prh_dir, "data", "smollm_static.npz"))["vectors"].astype(np.float32)
        N = len(self.texts)
        perm = np.random.default_rng(0).permutation(N)
        split = int(N * 0.7)
        self.fit_idx = np.sort(perm[:split])
        self.eval_idx = np.sort(perm[split:])
        # fit PCA per model on fit split only
        self.pca_m = PCAProjector.fit(self.minicpm[self.fit_idx])
        self.pca_s = PCAProjector.fit(self.smollm[self.fit_idx])
        # project all
        self.m_pca = l2norm(self.pca_m.transform(self.minicpm, pca_dim))
        self.s_pca = l2norm(self.pca_s.transform(self.smollm, pca_dim))
        # fit Procrustes on fit split only
        self.proc_m2s = fit_procrustes(self.m_pca[self.fit_idx], self.s_pca[self.fit_idx])
        self.proc_s2m = fit_procrustes(self.s_pca[self.fit_idx], self.m_pca[self.fit_idx])
        self.m_aligned = l2norm(apply_procrustes(self.m_pca, self.proc_m2s))  # minicpm in smollm space
        self.s_aligned = l2norm(apply_procrustes(self.s_pca, self.proc_s2m))  # smollm in minicpm space
        # shared = average in smollm-aligned space (both available)
        self.shared = l2norm((self.m_aligned + self.s_pca) / 2.0)

    def get_space(self, name: str) -> np.ndarray:
        if name == "aligned_shared":
            return self.shared
        if name == "minicpm":
            return self.m_pca
        if name == "smollm":
            return self.s_pca
        if name == "minicpm_aligned_to_smollm":
            return self.m_aligned
        if name == "smollm_aligned_to_minicpm":
            return self.s_aligned
        if name == "unaligned_concat":
            # deliberately not aligned; just concatenate PCA spaces
            return l2norm(np.concatenate([self.m_pca, self.s_pca], axis=1))
        raise ValueError(name)

    def config_dict(self):
        return {"pca_dim": self.pca_dim, "seed": self.seed, "fit_n": int(len(self.fit_idx)),
                "eval_n": int(len(self.eval_idx)), "n_units": len(self.texts),
                "note": "PCA fit on fit split only; Procrustes fit on fit split only."}


class HDCTextMemory:
    """HDC n-gram associative memory over a fixed vocabulary.

    Memory construction is additive binding/bundling (no gradient training).
    """

    def __init__(self, vocab: List[str], cont_vectors: np.ndarray, cfg: GenConfig):
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.word2id = {w: i for i, w in enumerate(vocab)}
        self.cfg = cfg
        self.cont = l2norm(cont_vectors.astype(np.float32))  # [V, D]
        self.cont_dim = self.cont.shape[1]
        # bipolar HDC codes derived from continuous vectors via fixed RP
        rng = np.random.default_rng(cfg.seed)
        self.rp = (rng.standard_normal((self.cont_dim, cfg.hdc_dim)) / np.sqrt(cfg.hdc_dim)).astype(np.float32)
        proj = self.cont @ self.rp
        self.bip = np.where(proj >= 0, 1.0, -1.0).astype(np.float32)  # [V, H]
        # position role vectors (bipolar) for sequence binding
        self.roles = np.sign(rng.standard_normal((max(cfg.orders) + 2, cfg.hdc_dim))).astype(np.float32)
        self.roles[self.roles == 0] = 1.0
        # per-order memory: sum of bind(context, target_code)
        self.mem = {o: np.zeros((cfg.hdc_dim,), dtype=np.float32) for o in cfg.orders}
        # also continuous n-gram memory (simple unigram/bigram transition counts for scoring blend)
        self.uni = np.zeros(self.vocab_size, dtype=np.float64)
        self.trans = {o: {} for o in cfg.orders}  # context_tuple -> counts vector
        self.trained_sequences = 0

    def _bip_key(self, context_ids: List[int]) -> np.ndarray:
        # bind last o tokens with position roles
        vecs = []
        for j, tid in enumerate(context_ids[-max(self.cfg.orders):]):
            role = self.roles[j % len(self.roles)]
            vecs.append(self.bip[tid] * role)
        if not vecs:
            return np.ones(self.cfg.hdc_dim, dtype=np.float32)
        k = np.sum(vecs, axis=0)
        k = np.where(k >= 0, 1.0, -1.0).astype(np.float32)
        return k

    def _cont_key(self, context_ids: List[int]) -> np.ndarray:
        if not context_ids:
            return np.zeros(self.cont_dim, dtype=np.float32)
        v = np.mean(self.cont[context_ids[-max(self.cfg.orders):]], axis=0)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def observe_sequence(self, token_ids: List[int]):
        self.trained_sequences += 1
        for tid in token_ids:
            self.uni[tid] += 1
        for o in self.cfg.orders:
            for i in range(len(token_ids) - o):
                ctx = tuple(token_ids[i:i + o])
                nxt = token_ids[i + o]
                # HDC memory: bind context key with target code and add
                key = self._bip_key(list(ctx))
                self.mem[o] += key * self.bip[nxt]
                # count table
                d = self.trans[o].setdefault(ctx, np.zeros(self.vocab_size, dtype=np.float32))
                d[nxt] += 1.0

    def fit(self, sequences: List[List[int]]):
        for seq in sequences:
            if len(seq) >= 2:
                self.observe_sequence(seq)
        # normalize unigram
        if self.uni.sum() > 0:
            self.uni_prob = self.uni / self.uni.sum()
        else:
            self.uni_prob = np.ones(self.vocab_size) / self.vocab_size

    def score_next(self, context_ids: List[int]) -> np.ndarray:
        """Return combined score over vocab (higher = better)."""
        scores = np.zeros(self.vocab_size, dtype=np.float64)
        mode = self.cfg.rep_mode
        # HDC retrieval scores per order
        for o in self.cfg.orders:
            if len(context_ids) < 1:
                key = np.ones(self.cfg.hdc_dim, dtype=np.float32)
            else:
                ctx = list(context_ids[-o:]) if len(context_ids) >= o else list(context_ids)
                key = self._bip_key(ctx)
            probe = key * self.mem[o]
            hdc_scores = (self.bip @ probe) / max(self.cfg.hdc_dim, 1)
            # ngram count score
            ctx_t = tuple(context_ids[-o:]) if len(context_ids) >= o else tuple(context_ids)
            counts = self.trans[o].get(ctx_t)
            if counts is not None:
                s = counts.sum()
                ng = counts / s if s > 0 else counts
            else:
                ng = np.zeros(self.vocab_size, dtype=np.float32)
            w = float(o)  # higher-order gets more weight
            if mode == "bipolar":
                scores += w * (0.55 * ng + 0.45 * np.maximum(hdc_scores, 0))
            elif mode == "continuous":
                scores += w * ng
            else:  # hybrid
                scores += w * (0.7 * ng + 0.3 * np.maximum(hdc_scores, 0))

        # semantic continuity from continuous space (helps coherence)
        if context_ids and mode in ("continuous", "hybrid"):
            ck = self._cont_key(context_ids)
            cont_scores = self.cont @ ck
            scores += 0.15 * cont_scores

        # small unigram backoff
        scores += 0.01 * self.uni_prob
        return scores

    def generate(self, prompt_ids: List[int], cfg: Optional[GenConfig] = None) -> List[int]:
        cfg = cfg or self.cfg
        out = list(prompt_ids)
        recent = list(prompt_ids)
        for _ in range(cfg.max_tokens):
            scores = self.score_next(out)
            # repetition penalty
            for tid in set(recent[-12:]):
                if scores[tid] > 0:
                    scores[tid] /= cfg.repetition_penalty
                else:
                    scores[tid] *= cfg.repetition_penalty
            # prevent immediate trivial loop on single token when possible
            if len(out) >= 2 and out[-1] == out[-2] and scores[out[-1]] > 0:
                scores[out[-1]] *= 0.3
            # select
            if cfg.deterministic or cfg.temperature <= 0.01:
                # top-k deterministic by score
                k = min(max(cfg.top_k, 1), len(scores))
                cand = np.argsort(-scores)[:k]
                nxt = int(cand[0])
            else:
                k = min(max(cfg.top_k, 1), len(scores))
                cand = np.argsort(-scores)[:k]
                probs = _softmax(scores[cand], temp=cfg.temperature)
                nxt = int(np.random.default_rng().choice(cand, p=probs))
            out.append(nxt)
            recent.append(nxt)
            # stop if sentence punctuation produced and minimum length met
            tok = self.vocab[nxt]
            if tok in {".", "!", "?"} and len(out) >= len(prompt_ids) + 4:
                break
        return out

    def decode(self, ids: List[int]) -> str:
        # simple detokenize
        punct = {".", ",", "!", "?", ":", ";", "'s", "n't"}
        out = []
        for i, tid in enumerate(ids):
            t = self.vocab[tid]
            if i > 0 and t not in punct:
                out.append(" ")
            out.append(t)
        return "".join(out)
