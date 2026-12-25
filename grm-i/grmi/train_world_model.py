"""Train/test GRM-I world model (PyTorch).

Tests that:
1. Every NLM is an AdelicNLM (locked rule).
2. The CTM world model learns to predict next observation better than baseline.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .torch_model import GRMIWorldModel, AdelicNLM


def make_env_batch(batch: int, steps: int, obs_dim: int = 4, action_dim: int = 1, seed: int = 0, device="cpu"):
    """Simple controllable dynamical system with nonlinear observation."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    # latent state
    s = torch.randn(batch, obs_dim, generator=g, device=device) * 0.5
    A = torch.eye(obs_dim, device=device) * 0.92
    for i in range(obs_dim - 1):
        A[i, i + 1] = 0.15
        A[i + 1, i] = -0.10
    B = torch.randn(obs_dim, action_dim, generator=g, device=device) * 0.3
    obs = []
    actions = []
    for t in range(steps):
        act = torch.tanh(torch.randn(batch, action_dim, generator=g, device=device))
        actions.append(act)
        o = torch.tanh(s)  # observed
        obs.append(o)
        noise = torch.randn(batch, obs_dim, generator=g, device=device) * 0.01
        s = s @ A.T + act @ B.T + 0.05 * torch.sin(s) + noise
    obs.append(torch.tanh(s))  # final obs
    return obs, actions  # obs has steps+1, actions has steps


def eval_model(model, device="cpu", n_batches=20, batch=64, steps=12):
    model.eval()
    total = 0.0
    baseline = 0.0
    n = 0
    with torch.no_grad():
        for i in range(n_batches):
            obs, actions = make_env_batch(batch, steps, model.obs_dim, model.action_dim, seed=1000 + i, device=device)
            for t in range(steps):
                out = model(obs[t], actions[t])
                pred = out["pred_next_obs"]
                target = obs[t + 1]
                total += F.mse_loss(pred, target).item()
                baseline += F.mse_loss(obs[t], target).item()  # naive baseline: next == current
                n += 1
    return total / max(1, n), baseline / max(1, n)


def main():
    device = "cpu"
    model = GRMIWorldModel(
        n_neurons=12, history_len=16, ticks=6,
        obs_dim=4, action_dim=1, primes=(2, 3, 5), seed=0,
    ).to(device)

    # Rule checks
    assert len(model.nlms) == model.n_neurons
    assert all(isinstance(m, AdelicNLM) for m in model.nlms), "Every NLM must be an AdelicNLM"
    n_params = sum(p.numel() for p in model.parameters())
    print("GRM-I world-model training")
    print(f"device={device} params={n_params}")
    print(f"neurons={model.n_neurons} ticks={model.ticks} history_len={model.history_len}")
    print(f"every NLM is AdelicNLM: {all(isinstance(m, AdelicNLM) for m in model.nlms)}")

    before, baseline = eval_model(model, device=device)
    print(f"baseline_mse(next=current): {baseline:.6f}")
    print(f"eval_mse_before:            {before:.6f}")

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    batch = 64
    steps = 12
    train_steps = 250

    model.train()
    for it in range(train_steps):
        obs, actions = make_env_batch(batch, steps, model.obs_dim, model.action_dim, seed=it, device=device)
        loss = 0.0
        # train on sampled transition
        t = it % steps
        out = model(obs[t], actions[t])
        pred = out["pred_next_obs"]
        target = obs[t + 1]
        loss = F.mse_loss(pred, target)
        # small rollout consistency term
        out2 = model(pred.detach(), actions[min(t + 1, steps - 1)])
        loss = loss + 0.1 * F.mse_loss(out2["pred_next_obs"], obs[min(t + 2, steps)])

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (it + 1) % 50 == 0:
            ev, _ = eval_model(model, device=device, n_batches=8)
            print(f"iter {it+1:3d} train_loss={loss.item():.6f} eval_mse={ev:.6f}")

    after, _ = eval_model(model, device=device)
    print(f"eval_mse_after:             {after:.6f}")
    print(f"improvement:                {before - after:+.6f} ({(before-after)/max(1e-9,before)*100:.1f}%)")
    print("PASS" if after < before * 0.8 else "WARN")


if __name__ == "__main__":
    main()
