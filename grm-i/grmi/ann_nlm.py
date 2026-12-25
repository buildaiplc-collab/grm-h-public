"""Adelic Neural Net NLM for GRM-I.

LOCKED RULE: every NLM is an Adelic Neural Net (ANN).

This replaces the CTM's per-neuron MLP NLM:
  CTM:   z_d^{t+1} = MLP_{θ_d}(A_d^t)
  GRM-I: z_d^{t+1} = ANN_{θ_d}(A_d^t, state_d^t)

Architecture (v0, topology-aware, inspired by arXiv:2611.35077):
- Real branch: encodes continuous activation history.
- p-adic branch: encodes history signature as p-adic digits + character features.
- Coupling: p-adic gates modulate real experts (real output path).
- p-adic state update: depends on p-adic features (kept on p-adic side).
- Output: scalar post-activation (CTM-compatible) + updated adelic state.

No torch dependency; numpy implementation for the scaffold.
"""
from __future__ import annotations

import math
import numpy as np

from .adelic import AdelicCodec, l2


def _tanh(x):
    return np.tanh(x).astype(np.float32)


class AdelicNLM:
    """A single adelic neuron-level model (used for EVERY neuron)."""

    def __init__(
        self,
        history_len: int,
        hidden: int = 32,
        primes=(2, 3, 5),
        p_digits: int = 8,
        char_m: int = 4,
        n_experts: int = 4,
        seed: int = 0,
    ):
        self.history_len = int(history_len)
        self.hidden = int(hidden)
        self.codec = AdelicCodec(primes=primes, digits=p_digits, char_m=char_m)
        self.n_experts = int(n_experts)
        rng = np.random.default_rng(seed)

        # Real history encoder
        self.Wr = rng.standard_normal((self.hidden, self.history_len)).astype(np.float32) * (1.0 / math.sqrt(max(1, history_len)))
        self.br = np.zeros(self.hidden, dtype=np.float32)

        # p-adic encoder
        p_in = self.codec.p_feature_dim
        self.Wp = rng.standard_normal((self.hidden, p_in)).astype(np.float32) * (1.0 / math.sqrt(max(1, p_in)))
        self.bp = np.zeros(self.hidden, dtype=np.float32)

        # p-adic -> gate over real experts (ball/character-inspired modulation)
        self.Wg = rng.standard_normal((self.n_experts, self.hidden)).astype(np.float32) * (1.0 / math.sqrt(max(1, self.hidden)))
        self.bg = np.zeros(self.n_experts, dtype=np.float32)

        # Real experts produce scalar candidates
        self.We = rng.standard_normal((self.n_experts, self.hidden)).astype(np.float32) * (1.0 / math.sqrt(max(1, self.hidden)))
        self.be = np.zeros(self.n_experts, dtype=np.float32)

        # p-adic state head (kept p-adic-side; no real-input dependence in this head)
        self.Wps = rng.standard_normal((self.hidden, self.hidden)).astype(np.float32) * (1.0 / math.sqrt(max(1, self.hidden)))
        self.bps = np.zeros(self.hidden, dtype=np.float32)

        # small mixing for returned real post-activation
        self.Wo = rng.standard_normal((1, self.hidden + self.n_experts)).astype(np.float32) * 0.1
        self.bo = np.zeros(1, dtype=np.float32)

    def init_state(self) -> dict:
        return {
            "p_state": np.zeros(self.hidden, dtype=np.float32),
            "last_real": 0.0,
        }

    def forward(self, history: np.ndarray, state: dict | None = None) -> tuple[float, dict]:
        """history: shape [M] (pre-activation history for one neuron)."""
        if state is None:
            state = self.init_state()
        h = np.asarray(history, dtype=np.float32).ravel()
        if h.shape[0] != self.history_len:
            # left-pad or trim
            hh = np.zeros(self.history_len, dtype=np.float32)
            n = min(self.history_len, h.shape[0])
            hh[-n:] = h[-n:]
            h = hh

        # Real branch (continuous dynamics)
        r = _tanh(self.Wr @ h + self.br)

        # p-adic branch (hierarchical/modular signature of history)
        p_feat = self.codec.encode_padic(h)
        p = _tanh(self.Wp @ p_feat + self.bp + 0.2 * state.get("p_state", np.zeros(self.hidden, dtype=np.float32)))

        # p-adic gates modulate real experts (adelic coupling for real-valued output)
        gates = np.exp(np.clip(self.Wg @ p + self.bg, -8, 8)).astype(np.float32)
        gates = gates / (float(np.sum(gates)) + 1e-8)  # convex combination = ball-like partition/soft gating
        experts = _tanh(self.We @ r + self.be)  # real expert activations

        mixed = np.concatenate([r * (0.5 + experts.mean()), gates * experts], axis=0)
        y = float(_tanh(self.Wo @ mixed + self.bo)[0])

        # p-adic state update stays on p-adic side
        p_state = _tanh(self.Wps @ p + self.bps)
        new_state = {"p_state": p_state, "last_real": y, "gates": gates}
        return y, new_state
