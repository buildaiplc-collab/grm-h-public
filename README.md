# GRM-1 / GRM-H (public research package)

This package contains the GRM-1 / GRM-H code and experiment artifacts (no GRM-2 implementation; GRM-2 was only used as a design guide/reference).

## What this is
- **GRM-1**: deterministic matrix/context core (`code/grm1_core.py`).
- **GRM-H**: hybrid world-model direction using static/Platonic embeddings + HDC/CTM/GRM context + local learning (no runtime LLM, no neural backprop in core).
- **Adelic variants**: real (continuous) + p-adic (hierarchical/routing) experiments.
- **Pong / world-model** experiments and reports.

## Key results (measured)
### Pong (critical occlusion: ball hidden while approaching paddle)
Early comparison (120 train / 30 eval):
- stateless: 89 hits / 207 misses / 1.0 avg max rally
- temporal_nlm: 121 / 157 / 1.67
- hdc_ctm: 106 / 184 / 1.0
- adelic_grm_ctm (GRM1 context): 102 / 188 / 1.0

Mixed harness (150 train / 40 eval):
- stateless: 269 / 61 / 6.72
- adelic_mixed (real fine + p-adic coarse routing): **299 / 33 / 6.58** (best)
- adelic_nn (faithful real+p-adic digits+char-gate net, ridge/local fit): 119 / 273 / 1.4
- adelic_nn_optimized (p-adic ball IDs + exact fine memory): 278 / 56 / 6.05

### World-model / text (static transition experience, 1240 train / 310 eval)
- baseline nearest-neighbor cosine: 0.449
- GRM2-guided adelic selector cosine: 0.668 (vector similarity improved)
- adelic NN cosine: 0.812
- generation: **not coherent** (decodes to junk/loops without language constraints)

### Memory (v2.3 exact-key, from reports)
- 1.000 / 0.987 / 0.987 / 0.967 / 0.963 @ 100/500/1000/5000/10000
- noisy key (10%, @10k): 0.193

## Constraints followed
- No MiniCPM/SmolLM fine-tuning.
- No transformer inference at runtime for the core demos.
- No neural backprop in core learning (local/Hebbian/ridge/PCA/GRM/CTM/state-table style updates used).

## Contents
- `code/` — GRM-1/GRM-H/adelic/HDC-CTM/Pong/chat scripts
- `docs/` — architecture, draft, reports
- `results/` — (add exported logs/screenshots here)

## Publish as a public GitHub repo (safe auth)
Do **not** share passwords. Use GitHub CLI browser auth (can sign in with Google-connected GitHub account):

```powershell
cd C:\Users\ola\Downloads\grm-h-public
gh auth login
git init
git add .
git commit -m "GRM-1/GRM-H research package"
gh repo create grm-h-public --public --source=. --remote=origin --push
```

If you want access proof on a website/demo, use GitHub/Google OAuth (not a stored password).
