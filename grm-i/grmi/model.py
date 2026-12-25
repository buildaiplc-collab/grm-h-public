"""GRM-I model: CTM-style tick loop where EVERY NLM is an Adelic Neural Net.

This is a minimal v0 scaffold (numpy) to make the architecture concrete.
It is not a full reproduction of Sakana CTM training/performance.
"""
from __future__ import annotations

import numpy as np

from .ann_nlm import AdelicNLM
from .sync import synchronization_matrix, sync_features


class GRMIModel:
    def __init__(
        self,
        n_neurons: int = 16,
        history_len: int = 16,
        ticks: int = 8,
        obs_dim: int = 4,
        action_dim: int = 0,
        out_dim: int = 2,
        primes=(2, 3, 5),
        seed: int = 0,
    ):
        self.n_neurons = int(n_neurons)
        self.history_len = int(history_len)
        self.ticks = int(ticks)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.out_dim = int(out_dim)
        rng = np.random.default_rng(seed)

        # RULE: every NLM is an Adelic Neural Net.
        self.nlms: list[AdelicNLM] = [
            AdelicNLM(history_len=history_len, primes=primes, seed=seed + i + 1)
            for i in range(self.n_neurons)
        ]

        # Simple synapse/projection weights (not NLMs): map (z_t, obs, action) -> pre-activation per neuron
        in_dim = self.n_neurons + self.obs_dim + self.action_dim
        self.W_syn = rng.standard_normal((self.n_neurons, in_dim)).astype(np.float32) * (0.5 / np.sqrt(in_dim))
        self.b_syn = np.zeros(self.n_neurons, dtype=np.float32)

        # Readout from synchronization features
        self.n_sync = 32
        self.W_out = rng.standard_normal((self.out_dim, self.n_sync)).astype(np.float32) * 0.1
        self.b_out = np.zeros(self.out_dim, dtype=np.float32)

        # World-model heads (CTM acts as world model): predict next observation / reward from sync latent
        self.W_pred_obs = rng.standard_normal((self.obs_dim, self.n_sync)).astype(np.float32) * 0.1
        self.b_pred_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self.W_pred_reward = rng.standard_normal((1, self.n_sync)).astype(np.float32) * 0.1
        self.b_pred_reward = np.zeros(1, dtype=np.float32)

    def init_state(self):
        z = np.zeros(self.n_neurons, dtype=np.float32)
        pre_hist = np.zeros((self.n_neurons, self.history_len), dtype=np.float32)
        post_hist = np.zeros((self.n_neurons, 0), dtype=np.float32)
        nlm_states = [nlm.init_state() for nlm in self.nlms]
        return z, pre_hist, post_hist, nlm_states

    def _pad(self, x: np.ndarray, dim: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).ravel()
        if x.shape[0] == dim:
            return x
        out = np.zeros(dim, dtype=np.float32)
        out[: min(dim, x.shape[0])] = x[: min(dim, x.shape[0])]
        return out

    def step(self, z, pre_hist, post_hist, nlm_states, obs: np.ndarray, action: np.ndarray | None = None):
        obs = self._pad(obs, self.obs_dim)
        action = self._pad(np.zeros(self.action_dim, dtype=np.float32) if action is None else action, self.action_dim)

        # Synapse: produce pre-activations from current world latent + observation + action
        inp = np.concatenate([z, obs, action], axis=0)
        a = (self.W_syn @ inp + self.b_syn).astype(np.float32)  # [D]
        pre_hist = np.concatenate([pre_hist[:, 1:], a[:, None]], axis=1)

        # Every neuron uses its own ADELIC NLM
        z_next = np.zeros(self.n_neurons, dtype=np.float32)
        new_states = []
        for d, nlm in enumerate(self.nlms):
            y, s = nlm.forward(pre_hist[d], nlm_states[d])
            z_next[d] = y
            new_states.append(s)

        post_hist = np.concatenate([post_hist, z_next[:, None]], axis=1) if post_hist.size else z_next[:, None]
        # keep bounded
        if post_hist.shape[1] > self.ticks:
            post_hist = post_hist[:, -self.ticks:]

        S = synchronization_matrix(post_hist)
        feat = sync_features(S, n_pairs=self.n_sync, seed=0)
        logits = (self.W_out @ feat + self.b_out).astype(np.float32)
        pred_next_obs = (self.W_pred_obs @ feat + self.b_pred_obs).astype(np.float32)
        pred_reward = float((self.W_pred_reward @ feat + self.b_pred_reward)[0])
        return z_next, pre_hist, post_hist, new_states, S, logits, pred_next_obs, pred_reward

    def forward(self, obs: np.ndarray, action: np.ndarray | None = None):
        """Run internal CTM ticks; CTM acts as world model and predicts next observation."""
        z, pre_hist, post_hist, nlm_states = self.init_state()
        logits_t = None
        S = None
        pred_next_obs = None
        pred_reward = 0.0
        for _ in range(self.ticks):
            z, pre_hist, post_hist, nlm_states, S, logits_t, pred_next_obs, pred_reward = self.step(
                z, pre_hist, post_hist, nlm_states, obs, action
            )
        return {
            "z": z,  # neuron post-activations (world latent)
            "S": S,  # synchronization (world-model latent representation)
            "logits": logits_t,
            "pred_next_obs": pred_next_obs,
            "pred_reward": pred_reward,
            "post_history": post_hist,
        }

    def rollout(self, obs: np.ndarray, actions: list[np.ndarray] | None = None, steps: int = 1):
        """World-model rollout: predict future observations by feeding predictions forward."""
        cur = self._pad(obs, self.obs_dim)
        preds = []
        actions = actions or [None] * steps
        for i in range(steps):
            act = actions[i] if i < len(actions) else None
            out = self.forward(cur, act)
            preds.append(out)
            cur = out["pred_next_obs"]  # feed world-model prediction forward
        return preds
