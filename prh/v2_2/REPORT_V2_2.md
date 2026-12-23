# PRH-HDC v2.2 (quick prototype, measured)

Built on v2/v2.1 (preserved). No model loading/training. SmolLM-derived Platonic map remains shared foundation.

## Implemented (compact prototypes)
- `hierarchical_memory.py`: partitioned local atomic stores + trace + episodic/state indexes (cleanup by local nearest-key). Fixes v2.1 superposition collapse.
- `temporal_nlm.py`: deterministic multi-step temporal units with history/context/relation update; convergence/stop.
- `synchronization_attention.py`: history-based sync weighting over candidate attention.
- `world_model.py`: entities/properties/relations/events/state snapshots/transitions/contradiction detection over shared PRH vectors.
- `evaluate_v2_2.py`: ablation smoke benchmark.

## Measured (actual run, dim=4096, 200 queries)
### Memory (top1)
| n | bundled baseline | hierarchical |
|---:|---:|---:|
| 100 | 0.280 | 1.000 |
| 500 | 0.040 | 0.985 |
| 1000 | 0.000 | 0.975 |
| 5000 | 0.000 | 0.260 |

Hierarchical >> bundled at 100-1000. At 5000 degrades (partition cap/overflow policy); needs tuning (larger parts / better indexing) but direction is clear.

### Temporal/sync
- Converged in 2 steps (of 8 max) on test case. Sync attention did not change ranking in this small case (no evidence of improvement yet).

### World model
- Tracked entities/properties/states/events; relation query found `person buy bicycle`; contradiction detected when `ball color red -> blue` observed.

## Answers (evidence-limited)
1. Temporal NLM: works mechanically/converges; reasoning benefit not shown.
2. Sync attention: no measured gain in this smoke test.
3. World model transitions: basic deterministic tracking works; prediction/generalization not benchmarked.
4. Generalization: untested.
5. Hierarchical memory reduces interference strongly vs bundled at <=1000.
6. Scales better than bundling, but 5000 shows degradation (tunable).
7. Sync-guided retrieval: not tested.
8. World+memory integration: prototype only.
9. GRM-1+sync: not tested.
10. Full architecture multi-step reasoning: not proven.
11. CPU/RAM: model-free, seconds; no large matrix materialized.
12. Biggest contributor so far: hierarchical/partitioned memory.

## Limitations
Smoke test only; no 10k rerun with fixed params; no CTM parity; no large world-model benchmark; sync not shown helpful; hierarchical overflow policy needs redesign.