"""Trainable PyTorch GRM-I: every NLM is an Adelic Neural Net; CTM acts as world model.

Grounded in:
- CTM (arXiv:2505.05522): neuron-level models over pre-activation history + synchronization latent.
- Adelic NN (arXiv:2611.35077): real branch modulated/gated by p-adic character/ball features.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def padic_digits_batch(sig: torch.Tensor, p: int, depth: int) -> torch.Tensor:
    # sig: [B] integer-like long tensor
    out = []
    x = sig.clone().long().abs()
    for _ in range(depth):
        out.append((x % p).float())
        x = x // p
    return torch.stack(out, dim=-1)  # [B, depth]


def char_features(sig: torch.Tensor, p: int, depth: int, max_m: int = 4) -> torch.Tensor:
    digits = padic_digits_batch(sig, p, depth).double()  # [B, depth]
    denom = torch.tensor([float(p ** (j + 1)) for j in range(depth)], dtype=torch.float64, device=sig.device)
    frac = (digits / denom).sum(dim=-1)  # [B]
    feats = []
    for m in range(1, max_m + 1):
        ang = 2.0 * math.pi * m * frac
        feats.append(torch.cos(ang))
        feats.append(torch.sin(ang))
    return torch.stack(feats, dim=-1).float()  # [B, 2*max_m]


class AdelicNLM(nn.Module):
    """Adelic Neural Net NLM (one per neuron)."""

    def __init__(self, history_len: int, hidden: int = 32, primes=(2, 3, 5), p_depth: int = 8, char_m: int = 4, n_experts: int = 4):
        super().__init__()
        self.history_len = history_len
        self.hidden = hidden
        self.primes = tuple(primes)
        self.p_depth = p_depth
        self.char_m = char_m
        self.n_experts = n_experts

        # Real branch over activation history
        self.real_enc = nn.Sequential(
            nn.Linear(history_len, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # p-adic feature encoder
        p_in = len(self.primes) * (p_depth + 2 * char_m)
        self.p_enc = nn.Sequential(
            nn.Linear(p_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # gates from p-adic side (ball/character-inspired)
        self.gate = nn.Linear(hidden, n_experts)
        # real experts
        self.experts = nn.Linear(hidden, n_experts)
        # p-adic state update (p-adic side)
        self.p_state = nn.Linear(hidden * 2, hidden)
        # output head (real-valued post-activation)
        self.out = nn.Linear(hidden + n_experts, 1)

    def p_features(self, history: torch.Tensor) -> torch.Tensor:
        # build a stable integer signature from history
        # quantize to [0,1023]
        q = ((torch.tanh(history).double() * 0.5 + 0.5) * 1023.0).round().long().clamp(0, 1023)
        sig = q.sum(dim=-1) % 1000003  # [B]
        parts = []
        for p in self.primes:
            d = padic_digits_batch(sig, p, self.p_depth) / float(max(1, p - 1))
            c = char_features(sig, p, self.p_depth, self.char_m)
            parts.append(d)
            parts.append(c)
        return torch.cat(parts, dim=-1)  # [B, p_in]

    def forward(self, history: torch.Tensor, p_state: torch.Tensor | None = None):
        # history: [B, M]
        B = history.shape[0]
        if p_state is None:
            p_state = torch.zeros(B, self.hidden, device=history.device, dtype=history.dtype)
        r = torch.tanh(self.real_enc(history))
        pf = self.p_features(history)
        p = torch.tanh(self.p_enc(pf) + 0.2 * p_state)

        gates = torch.softmax(self.gate(p), dim=-1)  # [B, E]
        experts = torch.tanh(self.experts(r))         # [B, E]
        mixed = (gates * experts).sum(dim=-1, keepdim=True)  # [B,1]
        feat = torch.cat([r, gates * experts], dim=-1)
        y = torch.tanh(self.out(feat))  # [B,1] post-activation

        p_state_next = torch.tanh(self.p_state(torch.cat([p, pf.new_zeros(B, self.hidden) + p], dim=-1)))
        return y.squeeze(-1), p_state_next, gates


class GRMIWorldModel(nn.Module):
    """CTM-style world model where EVERY NLM is an AdelicNLM."""

    def __init__(self, n_neurons=16, history_len=16, ticks=8, obs_dim=4, action_dim=1, primes=(2, 3, 5), seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.n_neurons = n_neurons
        self.history_len = history_len
        self.ticks = ticks
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.primes = tuple(primes)

        # RULE: every NLM is an Adelic Neural Net.
        self.nlms = nn.ModuleList([
            AdelicNLM(history_len=history_len, primes=primes) for _ in range(n_neurons)
        ])
        # synapse (not an NLM): mixes neuron state + obs + action -> pre-activations
        in_dim = n_neurons + obs_dim + action_dim
        self.synapse = nn.Linear(in_dim, n_neurons)

        # world-model prediction heads from sync latent
        # use flattened upper-triangle-ish sampled sync features
        self.sync_dim = n_neurons  # compact: per-neuron sync summary
        self.pred_obs = nn.Linear(self.sync_dim + n_neurons, obs_dim)
        self.pred_reward = nn.Linear(self.sync_dim + n_neurons, 1)

    def init_state(self, batch_size: int, device):
        z = torch.zeros(batch_size, self.n_neurons, device=device)
        pre_hist = torch.zeros(batch_size, self.n_neurons, self.history_len, device=device)
        post_hist = torch.zeros(batch_size, self.n_neurons, 1, device=device)
        p_states = [torch.zeros(batch_size, nlm.hidden, device=device) for nlm in self.nlms]
        return z, pre_hist, post_hist, p_states

    def synchronization(self, post_hist: torch.Tensor) -> torch.Tensor:
        # post_hist: [B, D, T]
        Z = post_hist
        S = torch.bmm(Z, Z.transpose(1, 2))  # [B,D,D]
        denom = torch.sqrt((Z * Z).sum(dim=-1, keepdim=True) + 1e-8)  # [B,D,1]
        S = S / (denom @ denom.transpose(1, 2) + 1e-8)
        # compact sync feature: row mean (per-neuron synchronization profile)
        return S.mean(dim=-1)  # [B,D]

    def forward(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        # obs: [B, obs_dim]
        B, device = obs.shape[0], obs.device
        if action is None:
            action = torch.zeros(B, self.action_dim, device=device)
        z, pre_hist, post_hist, p_states = self.init_state(B, device)

        for _ in range(self.ticks):
            inp = torch.cat([z, obs, action], dim=-1)
            a = self.synapse(inp)  # [B,D] pre-activations
            pre_hist = torch.cat([pre_hist[:, :, 1:], a.unsqueeze(-1)], dim=-1)

            # Every neuron uses its own ADELIC NLM
            zs = []
            new_p_states = []
            for d, nlm in enumerate(self.nlms):
                y, p_next, _gates = nlm(pre_hist[:, d, :], p_states[d])
                zs.append(y)
                new_p_states.append(p_next)
            z = torch.stack(zs, dim=-1)  # [B,D]
            p_states = new_p_states
            post_hist = torch.cat([post_hist, z.unsqueeze(-1)], dim=-1)
            if post_hist.shape[-1] > self.ticks:
                post_hist = post_hist[:, :, -self.ticks:]

        sync_feat = self.synchronization(post_hist)  # [B,D]
        latent = torch.cat([sync_feat, z], dim=-1)
        pred_next_obs = self.pred_obs(latent)
        pred_reward = self.pred_reward(latent).squeeze(-1)
        return {
            "z": z,
            "sync_feat": sync_feat,
            "pred_next_obs": pred_next_obs,
            "pred_reward": pred_reward,
        }

    def rollout(self, obs: torch.Tensor, actions: list[torch.Tensor] | None = None, steps: int = 1):
        cur = obs
        outs = []
        actions = actions or [None] * steps
        for i in range(steps):
            act = actions[i] if i < len(actions) else None
            out = self.forward(cur, act)
            outs.append(out)
            cur = out["pred_next_obs"]
        return outs
