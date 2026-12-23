# PRH-HDC + Grassmann + GRM-1 Unified Architecture (v2)

## What was built (real, runnable)
Versioned implementation under `prh/v2/` (existing PRH artifacts preserved).

**SmolLM primary source (frozen, offline only):** `SmolLM2-360M-Instruct-Q4_K_M.gguf` verified (`llama`, 960d, 32 blocks, 49152 vocab, gpt2/smollm, ctx 8192).

**Expanded dataset (actual):** `v2/data/dataset_manifest.jsonl` + summary. **100,500 distinct units** (deduped, seeded). Categories: synthetic_compositional 69017, sentence 13739, reasoning 12567, structured 2752, vocab 1631, symbol 609, relation 119, ambiguous 35, conversation 17, multilingual 14. Programmatically assembled (curated seeds/templates/structured records + labeled synthetic compositional expansions). No model inference used to build manifest.

**Map built (actual, model-free runtime artifact):** `v2/extract_and_build_map.py` extracted static SmolLM token-embedding representations (mean pooled over greedy tokenizer; no transformer forward pass) for all 100,500 units, fit PCA (128d) on 20,000 fit samples (deterministic split), projected all units, saved `v2/map/smollm_v2_map.npz` + `smollm_v2_map_config.json`. Runtime rule: no model load.

**Unified modules (same shared representation):** `representation_core.py`, `hdc_core.py`, `grassmann_core.py`, `grassmann_attention.py`, `grm1_core.py`, `unified_runtime.py` (+ thin wrappers: context/memory/relationship/reasoning/prediction/sequence/generation/text_decoder). All consume the same SmolLM-derived shared vector map.

**Grassmann:** small configurable exterior algebra (basis 16, grades 0-2), wedge/bind-like grade ops, grade-wise attention score. **GRM-1:** 32-bit decomposition into 16-bit blocks/nibbles normalized by 15, 4x4 outer product, dual context matrices (decay 0.5/0.85), NID table, vector->matrix block encoding derived from shared vector.

**Evaluation:** `v2/evaluate_unified.py` (model-free). Results: `v2/results/unified_eval.json/csv`.

## Measured results (actual run)
- Runtime: `runtime_model_loaded=false`, 100,500 units, 128d, HDC 10000d, eval 1.63s.
- Representation: mean NN5 cosine 0.892 (sample). NN examples show relevant neighbors (`computer -> computer/computers/database/servers...`) but also synthetic noise (`dog -> ... mountaining/mountained`).
- Grassmann algebra: antisymmetry max abs = 0.0; self-wedge max abs = 0.0 (properties hold). Attention score cat-dog 0.859 > cat-matrix 0.774 (semantic>unrelated on this pair).
- GRM-1: exhaustive 16-bit decode 65536/65536 correct; outer product 4x4; ctxA norm 0.466, ctxB norm 1.248 after 10 updates (slower decay retains more, as configured).
- HDC: self retrieval top1 1.0; noisy 20% bitflip retrieval top1 1.0 (small concept set).
- Context: both observed context items retrieved.
- Sequence/generation: weak. Prediction for `the cat` returned `cat/cat hypernym animal/car` (not `sat`); generation `the cat cat cat hypernym animal...` (degenerate). Direct sequence memory was observed but continuous-neighborhood bias + synthetic-map noise dominated.

## What is satisfied
- SmolLM is primary representation source; map built from SmolLM embeddings.
- Shared representation is the common foundation across HDC/Grassmann/GRM/context/memory/generation modules.
- Runtime model-free (no SmolLM/MiniCPM load, no transformer inference, no neural training).
- GRM-1 16-bit exhaustive correctness passes.
- Grassmann algebraic properties pass.
- 100k+ dataset manifest exists.

## Limitations / failures (honest)
- **Contextual extraction at 100k scale not completed** (static only for full 100k). Contextual would require batched SmolLM inference over many units; disk/time constrained (0.5GB free during run).
- **Dataset quality:** large synthetic-compositional portion (labeled) introduces neighbor noise; not equivalent to curated natural corpus.
- **PCA rank caveat:** fit on 20k samples but 128d projection used; no claim of full model-space capture.
- **Generation/reasoning quality poor** on this map due to noisy synthetic neighbors and simple sequence scoring; not coherent language generation.
- **Grassmann/GRM integration is architectural/prototype**, not proven to improve generation/reasoning; only basic correctness/ablation signals measured.
- **Memory interference/capacity** not stress-tested at scale.
- **No MiniCPM cross-model validation in v2** (kept optional/offline per instruction).

## Conclusion
The unified, model-free architecture is implemented and runs on a real 100,500-unit SmolLM-derived shared map with HDC + Grassmann + GRM-1 components connected to the same representation. Core algebraic/decoding/retrieval checks pass. Generation/reasoning remains weak and unproven as an improvement; the main validated pieces are map construction, model-free runtime wiring, GRM-1 correctness, Grassmann algebra correctness, and basic HDC retrieval.