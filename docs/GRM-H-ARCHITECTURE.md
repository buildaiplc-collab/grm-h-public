# GRM-H — Complete Architecture / Framework (Experimental Draft)

## 1. What GRM-H is
**GRM-H** is an experimental, model-free architecture/framework that combines:

- **Platonic map** (shared representation space)
- **HDC** (Hyperdimensional Computing: bind/store/cleanup/retrieve)
- **GRM** (relational/context matrices)
- **CTM** (Continuous Thought Machine / iterative internal refinement)

Goal: store, retrieve, compose, act, and generate representations **without runtime LLM inference** and **without neural backprop** in the core runtime.

This is a measured research draft, not a production language model.

---

## 2. Hard constraints (design rules)
- No fine-tuning/training of MiniCPM/SmolLM.
- No transformer inference at runtime.
- No neural embedding training/backprop in the core system.
- Allowed: PCA/Procrustes/HDC/GRM/CTM/state-table math.
- SmolLM 360M is the primary/authoritative representation source (offline extraction only).
- MiniCPM was optional for offline comparative PRH validation only.

Frozen model sources (offline extraction only):
- SmolLM2-360M-Instruct GGUF: `C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf`
- MiniCPM (comparative PRH): `C:\Users\ola\downloads\MiniCPM5-15B-A2.5B-Q4_K_M.gguf`

---

## 3. Complete framework (components)

### A. Platonic Map (representation layer)
A shared embedding/map used as the semantic/state space.

Built maps/artifacts:
- `prh/smollm_map/smollm_shared_map.npz` (old 325-unit contextual/static PRH map; contextual selected for coherence, static for cross-model alignment).
- `prh/v2/map/smollm_v2_map.npz` (100,500-unit static SmolLM map).
- `prh/v2_3/natural_hybrid_map/` (1k hybrid static+contextual map).
- `prh/v2_3/ctx10k_math_chat_map/ctx10k_math_chat_map.npz` (10,000-item contextual math+English chat map, ~12.2 items/s build, 818.6s).

Role:
- Converts inputs/tokens/states into vectors in a shared space.
- Used by HDC/GRM/CTM for retrieval, composition, and generation scoring.

### B. HDC (Hyperdimensional Computing layer)
High-dimensional vector algebra for robust memory and composition.

Core operations used:
- Random projection / hypervector encoding
- Binding/composition (role-filler / relational binding)
- Bundling/superposition (with capacity limits)
- Cleanup / nearest-neighbor retrieval
- Partitioned/hierarchical storage (v2.3)

Memory evolution:
- **v2.2 (lossy):** partition overflow caused silent item drops (5k lost 3462, 10k lost 8336).
- **v2.3 (no-loss hierarchical):** partitioned hierarchical HDC memory; no silent drops.

Artifact:
- `prh/v2_3/hierarchical_memory.py`
- `prh/v2_3/results/v2_3_memory.json`

### C. GRM (relational/context matrices)
Relational matrix mechanism for context/structure.

Used for:
- Carrying relational/context state across steps
- Scoring/composing candidate transitions in generation
- Supporting action/control state in Pong experiments

Artifacts (v2+):
- `prh/v2/grm1_core.py` (GRM core)
- v2 validation showed GRM-1 decode 65536/65536 and Grassmann antisymmetry 0 (in that test setup)

### D. CTM (Continuous Thought Machine)
Iterative internal refinement/"thinking" loop over state.

Used for:
- Refining candidate outputs/states over steps
- Scoring/guiding generation candidates with GRM+HDC context
- Control/readout experiments (Pong)

In generation/control demos, CTM runs as model-free iterative state update (no neural backprop).

### E. Transition / World-model layer
Predicts/advances next representation/state.

Built prototypes:
- Sentence/natural transition tables over Platonic map.
- Next-embedding world-model -> HDC cleanup -> decode demo.

Artifacts:
- `prh/v2_3/test_ctx_transition.py`
- `prh/v2_3/test_ctx_hdc_advise.py`
- `prh/v2_3/generate_platonic_hdc_grm_ctm.py`
- `prh/v2_3/world_model_generate.py`

Status:
- Works end-to-end for demo generation/control.
- Text world-model drifts/loops on open-ended generation.
- Pong world-model prediction was poor on novel states.

### F. Runtime / pipeline
Model-free runtime loads maps/artifacts and runs HDC+GRM+CTM logic.

Artifacts:
- `prh/smollm_unified_runtime.py`
- `prh/v2/unified_runtime.py`

---

## 4. End-to-end data flow

### Offline (extraction/build only)
1. Extract embeddings/hidden states from frozen SmolLM (and MiniCPM for PRH comparison).
2. Build PCA/Procrustes maps (Platonic/shared maps).
3. Save map artifacts (`.npz`/json/csv).

### Runtime (no LLM, no backprop)
1. Input/state/prompt token or environment state arrives.
2. Platonic map encodes it into shared vector representation.
3. HDC binds/stores/retrieves relevant memory/context.
4. GRM applies relational/context matrices.
5. CTM iteratively refines internal thought/state.
6. Transition/world model proposes next candidate(s).
7. HDC cleanup + GRM/CTM scoring selects output/action/token.
8. Output is decoded (text token/word or control action).

---

## 5. What was built/generated (by stage)

### Generation 1 — Zero transfer (frozen)
Built:
- Frozen MiniCPM extraction/PCA/experiments/charts/report.
- `zero_transfer/transfer_lib.py`, `extract_embeddings.py`, `pca_fit_project.py`, `experiments.py`, `analyze_transfer.py`, charts, `REPORT.md`.

Generated/found:
- PCA >> random projection.
- Contextual embeddings > static for semantics.
- Predictive transplant neutral (kept separate as LEARNED).

### Generation 2 — PRH (Platonic Representation Hypothesis tests)
Built:
- PRH extraction/alignment/charts/report/tests (`prh/`, `test_prh.py` 5/5 pass).

Generated/found:
- Same 325 units, SmolLM2-360M vs MiniCPM.
- Static Procrustes held-out retrieval: **0.724@1 (dim128)** vs **0.0** unaligned.
- Contextual alignment weak in that setup.
- CKA inflation noted.
- Conclusion: **partial alignment signal, not proof of PRH**.

### Generation 3 — v2/v2.3 architecture + memory
Built:
- v2 unified runtime + 100,500-unit static map.
- v2.1/v2.2 prototypes (hierarchical/temporal/sync/world-model).
- v2.3 no-loss hierarchical HDC memory.

Generated/found (measured):
- v2 model-free demo: GRM-1 decode 65536/65536, Grassmann antisymmetry 0, HDC retrieval 1.0 (in tested setup), generation degenerate.
- v2.3 exact-key top-1 retrieval:
  - 100: **1.000** (v2.2 1.000, bundled 0.280)
  - 500: **0.987** (v2.2 0.973, bundled 0.027)
  - 1000: **0.987** (v2.2 0.963, bundled 0.003)
  - 5000: **0.967** (v2.2 0.293, bundled 0.000)
  - 10000: **0.963** (v2.2 0.157, bundled 0.000)
- v2.3 lost items: **0** (v2.2 lost 3462@5k, 8336@10k).
- Noisy-key retrieval still weak (e.g. 0.193@10% noise @10k; 0.043@20/40% @10k).

### Generation 4 — Text generation (model-free)
Built:
- `prh/hgen.py` (PRH HDC text generator).
- `prh/v2_3/generate_grm_ctm.py`, `generate_platonic_grm_ctm.py`.
- Contextual-map generation: `test_old_ctx_map.py`, `test_ctx_transition.py`, `test_ctx_hdc_advise.py`, `test_ctx_1k_natural.py`, `generate_platonic_hdc_grm_ctm.py`.
- 10k map generators: `generate_ctx10k_clean.py`, `generate_ctx10k_chatbot.py`.
- World model generation: `world_model_generate.py`.

Generated/found:
- The pipeline can generate text-shaped output without runtime LLM.
- Early HDC generator worked but was poor/degenerate.
- Adding transitions + HDC advisor + GRM/CTM scoring improved readability.
- 10k contextual math+English map (10,000 items) made chat/math demos more capable.
- **Honest result:** form/structure appears; open-ended English is choppy/drifty.
- Simple math was correct only when a deterministic math rule was used; when rule removed, output kept math form but answers were wrong.

### Generation 5 — Pong control + PRH/injection transfer
Built:
- `prh/v2_3/pong_prh.py` (HDC vs MLP representation comparison)
- `prh/v2_3/pong_inject.py` (MLP hidden <-> FULL injection test)

Generated/found (measured, small deterministic runs):
- Pong play compare: HDC no-backprop and MLP backprop both **550 hits / 0 misses / 11.0 rally**.
- Full HDC+GRM+CTM + trained readout: **160 hits / 0 misses / 8.0 rally**.
- PRH toy Pong (HDC repr vs MLP hidden): **CKA 0.736 / RSA 0.754** (random 0.013/0.001); aligned retrieval 0.115 vs 0.0025 random projection baseline.
- Injection transfer (`pong_inject.py`):
  - MLP baseline: **320 hits / 0 misses / 8.0 rally**
  - MLP hidden -> FULL: **320 hits / 0 misses / 8.0 rally** (after least-squares mapping)
  - FULL -> MLP: **280 hits / 40 misses / 5.0 rally**

---

## 6. What this means (current capability)
Working now (measured/demoed):
- Model-free runtime architecture runs.
- High exact-key memory retrieval at 10k with no-loss hierarchical HDC (0.963).
- Simple Pong control works with HDC/GRM/CTM components.
- Cross-representation injection can work in a simple Pong setup (with mapping).
- Text generation pipeline produces language-like/form output without runtime LLM.

Not solved yet:
- Noisy-key memory routing/rebalance (weak under noise).
- Open-ended coherent English generation (choppy/drifty; small/templated corpus).
- Grounded math correctness without deterministic rule.
- Full world-state transition benchmark and full 10k/20k ablations.
- PRH is not proven (only partial signals).

---

## 7. Main files (quick index)
- Brag/demo: `C:\Users\ola\Downloads\grm-h\brag-90s.mp4`, `C:\Users\ola\Downloads\grm-h\composition\index.html`
- v2.3 memory: `prh/v2_3/hierarchical_memory.py`, `prh/v2_3/results/v2_3_memory.json`
- v2.3 generation/chat: `prh/v2_3/generate_ctx10k_clean.py`, `prh/v2_3/generate_ctx10k_chatbot.py`
- World model generation: `prh/v2_3/world_model_generate.py`
- Pong/injection: `prh/v2_3/pong_prh.py`, `prh/v2_3/pong_inject.py`
- Maps: `prh/smollm_map/smollm_shared_map.npz`, `prh/v2/map/smollm_v2_map.npz`, `prh/v2_3/ctx10k_math_chat_map/ctx10k_math_chat_map.npz`
- Unified runtimes: `prh/smollm_unified_runtime.py`, `prh/v2/unified_runtime.py`
- Reports: `zero_transfer/REPORT.md`, `prh/REPORT_PRH.md`, `prh/v2/REPORT_V2.md`

---

## 8. One-line summary
**GRM-H = Platonic representation map + HDC memory + GRM relational context + CTM iterative thought**, running model-free (no runtime LLM, no backprop), with strong exact-key memory and simple control demos, but still WIP for coherent/correct open-ended language.
