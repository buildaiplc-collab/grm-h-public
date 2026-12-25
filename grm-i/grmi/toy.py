"""Tiny sanity-check for GRM-I scaffold.

Verifies:
- model runs for T ticks
- every neuron model is an AdelicNLM (the locked rule)
- synchronization matrix and logits are produced

This is NOT a training benchmark; it's an executable architecture check.
"""
from __future__ import annotations

import numpy as np

from .ann_nlm import AdelicNLM
from .model import GRMIModel


def main():
    model = GRMIModel(
        n_neurons=12, history_len=16, ticks=10,
        obs_dim=4, action_dim=1, out_dim=2, primes=(2, 3, 5), seed=7,
    )

    # Rule check
    assert len(model.nlms) == model.n_neurons
    assert all(isinstance(nlm, AdelicNLM) for nlm in model.nlms), "Every NLM must be an Adelic Neural Net"

    # Fake observation + action (world-model step)
    obs = np.array([0.2, -0.1, 0.5, 0.0], dtype=np.float32)
    action = np.array([1.0], dtype=np.float32)
    out = model.forward(obs, action)

    S = out["S"]
    logits = out["logits"]
    z = out["z"]
    pred_next_obs = out["pred_next_obs"]

    print("GRM-I toy run (CTM as world model)")
    print(f"neurons={model.n_neurons} ticks={model.ticks} history_len={model.history_len}")
    print(f"all NLMs are AdelicNLM: {all(isinstance(nlm, AdelicNLM) for nlm in model.nlms)}")
    print(f"z shape={z.shape} sync shape={S.shape} logits shape={logits.shape}")
    print(f"pred_next_obs shape={pred_next_obs.shape} pred_reward={out['pred_reward']:.4f}")
    print(f"pred_next_obs={pred_next_obs}")

    # World-model rollout
    preds = model.rollout(obs, actions=[action, action], steps=2)
    print(f"rollout steps={len(preds)} last_pred_next_obs={preds[-1]['pred_next_obs']}")
    print("ok")


if __name__ == "__main__":
    main()
