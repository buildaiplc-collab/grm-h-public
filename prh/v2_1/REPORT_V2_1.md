# PRH-HDC v2.1 — Validation Report (partial, measured)

## Scope
Focused on highest-priority validation: memory capacity/interference + GRM-1 correctness. v2 artifacts preserved.

## 1) Memory capacity/interference (real run)
Script: `v2_1/scripts/memory_capacity.py` (vectorized). Map: v2 SmolLM 100500x128. HDC dim=4096, scales 100-10000, noise 0-40%, 300 held-out queries/condition. Results: `v2_1/results/memory_capacity.csv/json`.

### Noise=0 top1/top5 (from saved CSV)
| Memory | n=100 | n=500 | n=1000 | n=5000 | n=10000 |
|---|---:|---:|---:|---:|---:|
| bundled | 0.190 / 0.410 | 0.007 / 0.073 | 0.007 / 0.023 | 0.003 / 0.003 | 0.000 / 0.000 |
| bundled_normalized | 0.280 / 0.440 | 0.027 / 0.090 | 0.003 / 0.020 | 0.000 / 0.003 | 0.000 / 0.000 |
| partitioned (buggy hash in this run) | 0.280 / 0.440 | 0.103 / 0.183 | 0.023 / 0.067 | 0.003 / 0.003 | 0.000 / 0.000 |
| table_cleanup (explicit) | 1.000 / 1.000 | 0.990 / 0.990 | 0.990 / 0.993 | 0.970 / 0.980 | 0.963 / 0.977 |

Table cleanup remained robust under noise (10k, 40% noise: top1 0.953). Superposed traces collapsed quickly.

**Important caveat:** partitioned memory used a bad hash in this run. A quick corrected-hash sanity check gave partitioned n=500 top1=0.695 (vs 0.103 reported), so partitioned results in CSV are pessimistic. Script hash fixed after run; rerun needed for fair partitioned numbers.

## 2) GRM-1 validation (real run)
Script: `v2_1/scripts/validate_grm1.py`. Results: `v2_1/results/grm1_validation.json`.
- Exhaustive 16-bit decode: 65536/65536 correct.
- 0x00441029 decomposition matches expected nibbles (r1=[0,0,0.2667,0.2667], r2=[0.0667,0,0.1333,0.6]).
- Context norms after 2 updates: A=0.3497, B=0.4313 (B>A with slower decay) OK.
- NID stable + lookup OK.
- 128d vector maps to 8 32-bit blocks / 8 4x4 matrices (no single-32-bit truncation).

## 3) Answers (evidence-limited)
1. **Memory before deterioration:** naive superposed HDC (dim=4096) deteriorates almost immediately (0.19 top1 at 100 associations; ~0 by 500-1000). Not viable as sole large memory.
2. **Best tested:** explicit table-cleanup baseline (0.963 top1 at 10k, noise-robust). Partitioned superposition promising after hash fix (0.695@500 sanity) but needs rerun.
3. **Grassmann attention:** not re-benchmarked in v2.1 beyond v2 algebra/ablation; no claim of improvement.
4. **GRM-1:** arithmetic/context/NID mechanics validated; no measured generation/retrieval improvement yet.
5. **Shared representation:** retains usable semantic neighbors (v2 eval) but synthetic noise present.
6. **Dataset diversity:** not rerun/rebuilt in this pass.
7. **Generation improved?** no (v2 still degenerate).
8. **Runtime RAM:** v2 map ~25MB compressed load; 10k-dim HDC vectors small; avoid full 100k x 10k codebook (~4GB).
9. **Computational cost:** eval 1.63s (v2); memory benchmark seconds-minutes depending on scale/method.
10. **Ready for GRM-2 integration boundary:** representation interface, GRM-1 decomposition/NID, model-free runtime contract.
11. **Experimental:** superposed HDC at scale, Grassmann benefit, generation, contextual 100k extraction, partitioned memory (needs corrected rerun).

## Next
Rerun partitioned memory with fixed hash; add cleanup/hierarchical memory; run generation/Grassmann ablations; produce full v2.1 deliverables.