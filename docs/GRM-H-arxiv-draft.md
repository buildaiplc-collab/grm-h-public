# GRM-H: A Model-Free Platonic-Map + HDC + GRM + CTM Framework for Retrieval, Control, and Draft Text Generation

**Author:** (draft / experimental project notes)  
**Status:** Research draft (arXiv-style preprint draft)  
**Code/data workspace:** `C:\Users\ola\downloads\grm\zero_transfer`  
**Primary demo artifact:** `C:\Users\ola\Downloads\grm-h\brag-90s.mp4`

---

## Abstract

We present **GRM-H**, an experimental model-free architecture for representation storage, retrieval, composition, simple control, and draft text generation. GRM-H combines four components: a **Platonic map** (a shared representation space extracted offline from frozen language-model embeddings), **HDC** (Hyperdimensional Computing) for binding and memory, **GRM** (relational/context matrices) for relational state, and **CTM** (Continuous Thought Machine) for iterative internal refinement. The system is designed under strict runtime constraints: **no runtime LLM inference** and **no neural backpropagation** in the core runtime. Frozen models are used only for offline extraction/alignment.

We evaluate the framework across five stages: (1) frozen representation transfer, (2) Platonic Representation Hypothesis (PRH) alignment tests, (3) hierarchical HDC memory scaling, (4) model-free text generation, and (5) simple Pong control and representation-injection transfer. The v2.3 no-loss hierarchical HDC memory achieved **0.963 exact-key top-1 retrieval at 10,000 items** (vs. 0.157 for the lossy v2.2 design and 0.000 for a bundled baseline). In simple Pong, an HDC policy achieved **550 hits / 0 misses / 11.0 average rally** (no backprop), matching an MLP baseline with backprop (**550/0/11.0**). A full HDC+GRM+CTM model with a trained readout achieved **160/0/8.0** in a small run. In a representation-injection test, injecting MLP hidden representations into the FULL model preserved performance (**320/0/8.0** vs. MLP baseline 320/0/8.0), while reverse injection was weaker (**280/40/5.0**).

For text generation, a Platonic+transition+HDC-advisor+GRM/CTM-scoring pipeline produced language-like structure without runtime LLM token selection, but open-ended coherence remained choppy and arithmetic correctness was unreliable without a deterministic rule. We therefore position GRM-H as a **measured systems draft**: memory and simple control are promising under the stated constraints, while grounded/correct open-ended language remains work in progress.

---

## 1. Introduction

Large language models provide strong representations, but deploying them as the runtime engine for every task couples system behavior to transformer inference, large compute budgets, and opaque end-to-end training. This project explores an alternative direction: can we extract a useful representation space once, then run a lightweight model-free system over that space using explicit algebraic mechanisms?

GRM-H is the resulting framework. It treats a frozen model embedding space as a **Platonic map** (a shared coordinate system for concepts/states) and then uses HDC, GRM, and CTM as runtime mechanisms. The intended capability is not to replicate a full LLM, but to test whether a constrained system can perform useful cognitive operations:

- store and retrieve many items reliably,
- compose and transition representations,
- control a simple environment,
- transfer representations across modules,
- and generate draft language-like output.

The central research question is:

> How far can a no-runtime-LLM, no-backprop architecture go when it uses a frozen representation map plus explicit HDC/GRM/CTM mechanisms?

This paper reports what was built, what tests were run, what worked, what failed, and where the boundary currently is.

---

## 2. Constraints and Scope

The project follows strict constraints to keep the claim clean:

1. **No fine-tuning or training** of MiniCPM/SmolLM.
2. **No transformer inference at runtime**.
3. **No neural embedding training/backprop** in the core runtime.
4. **Allowed math/mechanisms:** PCA, Procrustes alignment, HDC operations, GRM matrices, CTM iterative updates, state-table/transition statistics, and simple readout evaluation where explicitly measured.
5. **Primary map source:** SmolLM2-360M-Instruct embeddings (offline). MiniCPM is used only for offline comparative PRH validation.
6. **Preserve prior results:** zero-transfer/PRH/v2 results are retained; later versions do not overwrite earlier artifacts.

Scope boundaries:
- This is not a claim that PRH is proven.
- This is not a claim of general intelligence.
- Pong results are from simple deterministic/small-run settings.
- Text generation is evaluated qualitatively and by targeted checks (form/correctness), not as a full language benchmark.

---

## 3. Background and Motivation

### 3.1 Platonic representation intuition
The Platonic Representation Hypothesis (PRH) suggests that different models may converge toward similar internal representations of reality. GRM-H does not assume PRH is true. Instead, it uses PRH as a motivation for testing whether representations from frozen models can be aligned or reused as a shared map.

### 3.2 Why HDC
Hyperdimensional Computing represents symbols/states as high-dimensional vectors and manipulates them with algebraic operations (binding, bundling, similarity cleanup). HDC is attractive for this project because it supports compositional memory and retrieval without gradient-based neural training at runtime.

### 3.3 Why GRM + CTM
HDC alone can store and retrieve, but language/control tasks require relational context and iterative refinement. GRM provides relational/context matrices; CTM provides an iterative internal "thought" process that updates state over steps. Together they are used to score or refine candidate outputs.

---

## 4. System Architecture

## 4.1 Overview

GRM-H has two phases:

- **Offline build phase (allowed once):** extract embeddings from frozen models, build maps/alignments, construct memory/maps.
- **Runtime phase (constrained):** run retrieval/control/generation using Platonic map + HDC + GRM + CTM only.

### 4.2 Component: Platonic Map

The Platonic map is the shared representation space. It maps input units (tokens/words/states) to vectors.

Maps/artifacts built:
- `prh/smollm_map/smollm_shared_map.npz` — 325-unit contextual/static PRH map.
- `prh/v2/map/smollm_v2_map.npz` — 100,500-unit static SmolLM map.
- `prh/v2_3/natural_hybrid_map/` — 1k hybrid static+contextual map.
- `prh/v2_3/ctx10k_math_chat_map/ctx10k_math_chat_map.npz` — 10,000-item contextual math+English chat map (built ~12.2 items/s, 818.6s).

Design choice:
- SmolLM is primary/authoritative for runtime maps.
- Contextual maps were better for semantic coherence in small tests.
- Static maps were faster and better for cross-model alignment.

### 4.3 Component: HDC Memory

The HDC layer encodes vectors into hypervectors and stores associations. Retrieval is performed by similarity/cleanup against stored structures.

Important design issue discovered:
- v2.2 hierarchical memory used partitioning but silently dropped overflow items (`part_cap` pop behavior), causing catastrophic retrieval loss at scale.

Fix in v2.3:
- no-loss partitioned hierarchical storage.
- item count preserved (no silent drops).

Implementation:
- `prh/v2_3/hierarchical_memory.py`

### 4.4 Component: GRM (Relational/Context Matrices)

GRM maintains relational context as matrix/state updates. In the framework it is used to:
- represent relation/context structure,
- influence candidate scoring during generation,
- carry task context in control experiments.

v2 core artifact:
- `prh/v2/grm1_core.py`

Observed v2 validation signal:
- GRM-1 decode 65536/65536.
- Grassmann antisymmetry 0 (in that test).

### 4.5 Component: CTM (Continuous Thought Machine)

CTM is the iterative refinement loop. Instead of one-pass token selection by an LLM, CTM updates an internal state over steps and helps select/score outputs.

Role in GRM-H:
- refine candidate state trajectories,
- integrate HDC/GRM context,
- support generation and control readouts.

### 4.6 Transition / World Model

The transition layer proposes next states/tokens/embeddings.

Built variants:
- sentence/natural transition tables,
- HDC advisor over candidate transitions,
- next-embedding world-model with HDC cleanup decode.

Artifacts:
- `prh/v2_3/test_ctx_transition.py`
- `prh/v2_3/test_ctx_hdc_advise.py`
- `prh/v2_3/generate_platonic_hdc_grm_ctm.py`
- `prh/v2_3/world_model_generate.py`

### 4.7 Unified Runtime

The unified runtime loads map artifacts and executes model-free operations.

Artifacts:
- `prh/smollm_unified_runtime.py`
- `prh/v2/unified_runtime.py`

Runtime flow:
1. Input/state enters.
2. Platonic map encodes to vector.
3. HDC retrieves/composes memory context.
4. GRM updates relational context.
5. CTM iteratively refines state.
6. Transition/world model proposes candidates.
7. HDC+GRM+CTM scoring/cleanup selects output.
8. Output decoded (text or action).

---

## 5. Methods and Experimental Setup

## 5.1 Stage 1: Zero-transfer (frozen representations)

Question: do frozen hidden representations contain reusable structure?

Setup:
- Extract hidden states from frozen MiniCPM.
- Compare PCA vs random projection.
- Compare static vs contextual embeddings.
- Test predictive transplant (tracked separately as LEARNED).

Artifacts:
- `zero_transfer/extract_embeddings.py`, `pca_fit_project.py`, `experiments.py`, `analyze_transfer.py`, `REPORT.md`

## 5.2 Stage 2: PRH alignment tests

Question: do SmolLM and MiniCPM representations align for the same inputs?

Setup:
- Same 325 units.
- Models: SmolLM2-360M-Instruct GGUF vs MiniCPM GGUF.
- Metrics: CKA, RSA, nearest-neighbor overlap, Procrustes.
- Protocol: fit alignment on align split; evaluate on held-out split.
- Controls included.

Artifacts:
- `prh/extract_prh.py`, alignment/report/tests (`prh/test_prh.py`)

## 5.3 Stage 3: Memory scaling (v2/v2.2/v2.3)

Question: can HDC memory scale without catastrophic forgetting/loss?

Setup:
- v2 baseline unified architecture.
- v2.2 hierarchical memory prototype.
- v2.3 no-loss hierarchical fix.
- Benchmark exact-key top-1 retrieval at 100/500/1000/5000/10000.
- Compare v2.3 no-loss vs v2.2 lossy vs bundled baseline.
- Record noisy-key behavior.

Artifacts:
- `prh/v2_3/hierarchical_memory.py`
- `prh/v2_3/results/v2_3_memory.json`

## 5.4 Stage 4: Text generation

Question: can GRM-H generate text without runtime LLM token selection?

Setup:
- HDC text generator baseline (`prh/hgen.py`).
- GRM/CTM generation over Platonic map.
- Add transition model + HDC advisor.
- Build 10k contextual math+English map.
- Test clean chat/math generation.
- Test next-embedding world-model generation.
- Remove deterministic math rule in one test to observe true behavior.

Artifacts:
- `prh/v2_3/generate_grm_ctm.py`
- `prh/v2_3/generate_platonic_grm_ctm.py`
- `prh/v2_3/generate_ctx10k_clean.py`
- `prh/v2_3/generate_ctx10k_chatbot.py`
- `prh/v2_3/world_model_generate.py`

## 5.5 Stage 5: Pong and representation injection

Question: can the architecture act in a control task, and can representations transfer?

Setup:
- Simple deterministic Pong.
- Compare HDC (no backprop) vs MLP (backprop).
- Evaluate FULL HDC+GRM+CTM with trained readout.
- PRH-style representational comparison (CKA/RSA/Procrustes retrieval).
- Injection test: MLP hidden -> FULL and FULL -> MLP (least-squares mapping).

Artifacts:
- `prh/v2_3/pong_prh.py`
- `prh/v2_3/pong_inject.py`

---

## 6. Results

## 6.1 Zero-transfer results

Observed:
- PCA preserved structure better than random projection.
- Contextual embeddings captured semantics better than static embeddings.
- Predictive transplant was neutral (kept as LEARNED, not core evidence).

Interpretation:
- Frozen representations are useful.
- Representation type matters (contextual vs static).
- Transfer is not automatic; method and target matter.

## 6.2 PRH alignment results

Observed:
- Same 325 units across SmolLM and MiniCPM.
- Static Procrustes held-out retrieval **0.724@1** at dim 128.
- Unaligned baseline **0.0@1**.
- Contextual alignment was weak in that setup.
- CKA inflation noted.

Interpretation:
- There is a partial/static alignment signal.
- This is **not proof of PRH**.
- Static representation was better for cross-model alignment; contextual was better for coherence in later generation tests.

## 6.3 Memory scaling results (key measured table)

Exact-key top-1 retrieval:

| Items (N) | v2.3 no-loss | v2.2 lossy | Bundled baseline |
|---:|---:|---:|---:|
| 100 | 1.000 | 1.000 | 0.280 |
| 500 | 0.987 | 0.973 | 0.027 |
| 1,000 | 0.987 | 0.963 | 0.003 |
| 5,000 | 0.967 | 0.293 | 0.000 |
| 10,000 | 0.963 | 0.157 | 0.000 |

Loss accounting:
- v2.3 lost items: **0** (all tested sizes shown above).
- v2.2 lost items: 3,462 @5,000 and 8,336 @10,000 (silent overflow drops).

Noisy-key retrieval (v2.3, observed weakness):
- 0.193 @10% noise @10k
- 0.043 @20% noise @10k
- 0.043 @40% noise @10k (as recorded)

Interpretation:
- The main scaling bug was storage loss, not fundamental inability to retrieve at 10k.
- Exact-key memory is strong after fix.
- Noise-robust routing remains an open problem.

## 6.4 Text generation results

Observed:
- Baseline HDC text generator (`hgen.py`) worked but was poor/degenerate.
- GRM/CTM generation over Platonic map ran model-free but coherence was poor initially.
- Adding transitions + HDC advisor + GRM/CTM scoring produced more readable, but still choppy, text.
- 10k contextual math+English map improved the available semantic/response material.
- World-model next-embedding -> HDC cleanup -> decode worked end-to-end but drifted/looped.
- Simple arithmetic appeared correct only when a deterministic math rule was used; when removed, outputs kept math-like form but answers were wrong.

Interpretation:
- GRM-H can generate language-like sequences under the no-runtime-LLM constraint.
- Current generation is **form-first**, not reliably grounded.
- Main bottleneck is corpus/transition quality and state tracking, not just memory storage.

## 6.5 Pong control and PRH/injection results

Pong performance (small/simple deterministic runs):

| System | Hits | Misses | Avg rally |
|---|---:|---:|---:|
| HDC (no backprop) | 550 | 0 | 11.0 |
| MLP (backprop) | 550 | 0 | 11.0 |
| FULL HDC+GRM+CTM (+trained readout) | 160 | 0 | 8.0 |

PRH-style representation comparison (Pong states):
- CKA (HDC, MLP hidden): **0.736**
- RSA (HDC, MLP hidden): **0.754**
- Random baseline CKA: **0.013**
- Random baseline RSA: **0.001**
- Procrustes aligned retrieval: **0.115** (vs unaligned random-proj 0.0025)

Injection transfer (measured):
- MLP baseline: **320 hits / 0 misses / 8.0 rally**
- MLP hidden -> FULL: **320 hits / 0 misses / 8.0 rally** (after mapping)
- FULL -> MLP: **280 hits / 40 misses / 5.0 rally**

Interpretation:
- The constrained architecture can solve simple Pong.
- There is representational similarity signal above random in this toy setup.
- Injection can preserve behavior in one direction with mapping; reverse direction is weaker.
- These are small-run results and should not be generalized beyond the tested setting.

---

## 7. Tests Run (this draft session)

The following tests/commands were run while preparing this draft:

1. **PRH unit tests (passed)**
   - Command: `python -m pytest prh/test_prh.py -q`
   - Working dir: `C:\Users\ola\downloads\grm\zero_transfer`
   - Result: `5 passed, 2 warnings in 0.47s`

2. **Pong injection script (attempted re-run)**
   - Command: `python prh/v2_3/pong_inject.py`
   - Working dir: `C:\Users\ola\downloads\grm\zero_transfer`
   - Result: command timed out after 120s in this session with no captured stdout before timeout.
   - Note: measured injection results reported in this paper are from the previously recorded successful run in project context (same script/artifact): MLP baseline 320/0/8.0, MLP->FULL 320/0/8.0, FULL->MLP 280/40/5.0.

3. **Memory benchmark artifact verification (saved result)**
   - Artifact: `prh/v2_3/results/v2_3_memory.json`
   - Confirmed recorded values: 0.963@10k (v2.3 no-loss), 0.157@10k (v2.2 lossy), 0.000@10k (bundled).

---

## 8. Discussion

### 8.1 What GRM-H demonstrates
GRM-H demonstrates a concrete systems path for constrained AI experimentation:

- A frozen-model representation can be used as a reusable offline map.
- HDC memory can be made reliable at 10k exact-key scale when storage loss is eliminated.
- A no-backprop HDC/GRM/CTM stack can control a simple environment.
- A model-free text pipeline can produce structured outputs, not just random tokens.

### 8.2 Why the memory fix mattered
The v2.2 to v2.3 jump is important because it changed the diagnosis. The system did not primarily fail because HDC was fundamentally incapable at 10k; it failed because the implementation silently discarded items. This is a practical lesson for neurosymbolic/HDC systems: memory capacity claims must include storage integrity accounting.

### 8.3 Why language is still hard
The generation experiments expose a gap between **representational availability** and **grounded generation**. The map contains many units (including 10k contextual entries), and transitions can produce sentence-like flow. But without a strong world/logic model, the system can produce plausible form with wrong arithmetic or drifting semantics. This is exactly why the project labels language as WIP.

### 8.4 Relation to PRH
The PRH experiments provide partial evidence of static cross-model alignment under a specific setup. They do not establish the Platonic Representation Hypothesis in general. In this project, PRH is used as an engineering hypothesis: useful enough to justify a shared-map approach, but not accepted as proof.

---

## 9. Limitations

1. **No proof of PRH.** Alignment results are partial and setup-dependent.
2. **Noisy-key memory retrieval is weak.** Exact-key retrieval is strong, but robustness under noisy queries degrades sharply.
3. **Open-ended text coherence is limited.** Current outputs can be choppy/drifty.
4. **Math correctness is not grounded.** Correctness appeared when a deterministic rule was used; removing it exposed wrong answers.
5. **Small control environments.** Pong experiments are simple and deterministic.
6. **No full 10k/20k ablation suite yet.** GRM/CTM/sync ablations and world-state transition benchmarks remain incomplete.
7. **100k contextual extraction not completed.** Large contextual build was constrained by disk/time.
8. **Some claims are demo-level.** They should be interpreted as feasibility signals, not general benchmark wins.

---

## 10. Ethical and Reporting Notes

- This draft intentionally reports negative/weak results (degenerate generation, noisy-key weakness, wrong math without rule, weak reverse injection).
- The system should not be described as a general-purpose LLM replacement.
- Results should be reproduced with the saved scripts/artifacts and clear run conditions.
- The "no runtime LLM / no backprop" claim applies to the core runtime design described here, not to every offline analysis tool used during development.

---

## 11. Next Steps

1. **Noisy-key memory fix:** multi-probe cleanup, secondary routing, partition rebalance; rerun noise benchmarks @10k.
2. **Generation quality:** larger clean sentence/chat corpus, better transition constraints, stronger CTM scoring.
3. **Grounded math/logic:** structured arithmetic/state modules integrated as explicit symbolic constraints (without transformer runtime).
4. **World-state benchmark:** evaluate next-state prediction and long-horizon rollout in Pong/grid tasks.
5. **Ablations:** controlled GRM/CTM/sync/memory ablations at 10k/20k with CSV/JSON logs.
6. **Scale maps:** complete larger contextual extraction when resources allow.

---

## 12. Conclusion

GRM-H is a model-free experimental framework that tests a strict hypothesis: a useful cognitive runtime can be built from a frozen Platonic map plus HDC, GRM, and CTM, without runtime LLM inference or neural backprop. The results support a cautious positive conclusion. The architecture is real, measurable, and capable in constrained settings: exact-key memory retrieval scales to 10k with the v2.3 fix, and simple Pong control is solvable. The same experiments also expose clear limits: noisy retrieval robustness, open-ended coherent generation, and grounded correctness remain unsolved.

The most honest summary is:

> **GRM-H works as a measured draft architecture for memory and simple control; language generation shows form but not yet reliable correctness.**

---

## Appendix A — Artifact Index

### Reports
- `zero_transfer/REPORT.md`
- `prh/REPORT_PRH.md`
- `prh/v2/REPORT_V2.md`

### Core maps
- `prh/smollm_map/smollm_shared_map.npz`
- `prh/v2/map/smollm_v2_map.npz`
- `prh/v2_3/ctx10k_math_chat_map/ctx10k_math_chat_map.npz`

### Memory / runtime
- `prh/v2_3/hierarchical_memory.py`
- `prh/v2_3/results/v2_3_memory.json`
- `prh/smollm_unified_runtime.py`
- `prh/v2/unified_runtime.py`

### Generation
- `prh/hgen.py`
- `prh/v2_3/generate_grm_ctm.py`
- `prh/v2_3/generate_platonic_grm_ctm.py`
- `prh/v2_3/generate_ctx10k_clean.py`
- `prh/v2_3/generate_ctx10k_chatbot.py`
- `prh/v2_3/world_model_generate.py`

### Pong / transfer
- `prh/v2_3/pong_prh.py`
- `prh/v2_3/pong_inject.py`

### Demo
- `C:\Users\ola\Downloads\grm-h\brag-90s.mp4`
- `C:\Users\ola\Downloads\grm-h\GRM-H-ARCHITECTURE.md`

## Appendix B — Repro commands (examples)

```powershell
# PRH tests
cd C:\Users\ola\downloads\grm\zero_transfer
python -m pytest prh/test_prh.py -q

# Pong injection demo
python prh/v2_3/pong_inject.py

# Memory benchmark artifacts (already saved)
# see prh/v2_3/results/v2_3_memory.json
```

## Appendix C — Claim boundary (short)

- **Claimed:** model-free runtime feasibility, strong exact-key memory after fix, simple control feasibility, draft text generation.
- **Not claimed:** PRH proof, general language competence, general reasoning correctness, production readiness.
