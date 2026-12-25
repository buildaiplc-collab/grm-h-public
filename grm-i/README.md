# GRM-I (v0 scaffold)

**GRM-I = Global Reasoning Machine - Internal** (working name).

Design rules (locked):
- **Every NLM is an Adelic Neural Net (ANN)**. No MLP NLMs.
- **The CTM acts as the world model**: it runs internal ticks to maintain/update a latent world state and predict next observations/states (not just emit a label).

## Grounding (arXiv)
- CTM base architecture: [arXiv:2505.05522](https://arxiv.org/abs/2505.05522) *Continuous Thought Machines* (Darlow et al., 2025).  
  CTM uses neuron-level models (NLMs) over pre-activation history and neural synchronization as latent representation.
- Adelic NN form: [arXiv:2611.35077](https://arxiv.org/abs/2611.35077) *Adelic Neural Network Architectures via Universal Approximation* (Guigon et al., 2026).  
  Proxi-adelic space `R^{d0} × ∏ Q_{p_i}^{d_i}`; real outputs can be real experts gated/modulated by p-adic ball/character features.

## CTM -> GRM-I mapping
- CTM NLM: `z_d^{t+1} = g_{θ_d}(A_d^t)` (private MLP over history).
- GRM-I NLM: `z_d^{t+1} = ANN_{θ_d}(A_d^t, s_d^t)` (**adelic neural net**, every neuron).

Kept from CTM: internal ticks `t=1..T`, per-neuron history window `M`, synapse mixing, synchronization representation, adaptive-halting style readout.

## Layout
- `grmi/adelic.py` - p-adic digits/character features, adelic codec.
- `grmi/ann_nlm.py` - `AdelicNLM` (the only NLM). Real branch + p-adic gated/modulated branch.
- `grmi/sync.py` - synchronization matrix (CTM-style).
- `grmi/model.py` - GRM-I tick loop.
- `grmi/toy.py` - tiny parity toy (numpy-only) to sanity-check the loop.

## Run toy
```powershell
python -m grmi.toy
```

This is a research scaffold (v0), not a trained reproduction of CTM results.
