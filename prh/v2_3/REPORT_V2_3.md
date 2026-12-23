# PRH-HDC v2.3 — Memory Scaling Diagnosis & Fix (measured)

## Diagnosis (v2.2)
Cause of 0.975@1000 -> 0.26@5000 collapse in v2.2 (`hierarchical_memory.py`):
- `part_cap=32` with silent `pop(0)` dropped oldest items when partition exceeded cap.
- With `n_parts=max(32,n//8)` and uneven hash distribution, many partitions overflowed.

Measured (same benchmark, v2.2 code):
| n | v2.2 top1 | lost items | max part | bundled top1 |
|---:|---:|---:|---:|---:|
| 100 | 1.000 | 0 | 14 | 0.280 |
| 500 | 0.973 | 6 | 32 (capped) | 0.027 |
| 1000 | 0.963 | 20 | 32 (capped) | 0.003 |
| 5000 | 0.293 | 3462 (69%) | 32 (capped) | 0.000 |
| 10000 | 0.157 | 8336 (83%) | 32 (capped) | 0.000 |

Root cause: **lossy overflow policy** (silent drops), amplified by partition imbalance.

## Fix (v2.3)
`HierarchicalMemoryV23`: removed lossy drop; keep all associations in routed partitions (explicit per-partition storage + local nearest-key cleanup). Same Platonic-map vectors, same HDC projection.

Measured (v2.3 no-loss):
| n | v2.3 top1 | lost | max part | avg part |
|---:|---:|---:|---:|---:|
| 100 | 1.000 | 0 | 14 | 8.3 |
| 500 | 0.987 | 0 | 38 | 8.1 |
| 1000 | 0.987 | 0 | 39 | 8.0 |
| 5000 | 0.967 | 0 | 192 | 8.0 |
| 10000 | 0.963 | 0 | 359 | 8.0 |

## Noise/limits (10k, 300 queries)
- noise 0.0: top1 0.963, ~38.7 ms/query
- noise 0.1: top1 0.193
- noise 0.2: top1 0.043
- noise 0.4: top1 0.043

Partition stats @10k: 1250 parts, 1189 empty, max 359, std 42.7 (high imbalance).

## Answers
1. **Why 97.5%->26%?** Silent overflow drops from part_cap=32; 69% lost at 5000.
2. **Best partitioning so far:** corrected hash + no-loss explicit partition storage. Balanced/semantic not yet benchmarked.
3. **Adaptive overflow handling solves capacity?** Yes for exact-key retrieval at 5k-10k.
4. **10k accuracy?** 0.963 top1 (noise 0).
5. **Vs corrected partitioned HDC?** Comparable in principle; v2.3 is the no-loss partitioned design.
6-9. Temporal/sync/world-model prediction not re-benchmarked in this pass.
10. Full architecture not benchmarked.
11. ~39ms/query at 10k (Python loop), 4096d.
12. Next: fix routing robustness under noise (query-independent routing or secondary index), rebalance partitions, then world-model transition benchmark.

## Decision
Milestone met for noise-free 5k-10k retrieval. Not robust to noisy-key routing; do not claim scalable noisy retrieval yet.