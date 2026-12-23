# PRH-Based HDC Text Generator (Experiment)

## Objective
Test whether the shared representation geometry discovered between MiniCPM and SmolLM (PRH experiment) can provide a foundation for an HDC system that generates text **without using a neural language model during inference**.

## What was built
- `prh/hgen.py`: shared-map loader + HDC n-gram associative memory + autoregressive generator.
- `prh/cli_hgen.py`: CLI (`python prh/cli_hgen.py --prompt "the cat" --max-tokens 20 --deterministic`).
- `prh/eval_hgen.py`: reproducible build/eval pipeline.
- Results: `prh/results/hgen_results.{csv,json}`.

## Strict constraints respected
- No fine-tuning of MiniCPM or SmolLM.
- No transformer trained.
- No neural LM used to choose/rewrite generated words during inference.
- Frozen model inference used only offline previously to extract embeddings (static GGUF token embeddings already saved; no online model inference in generation).
- Existing PRH/zero-transfer results preserved.

## Representation / memory design
- **Representation source:** frozen static token embeddings (stronger PRH shared geometry than final contextual pooled reps in prior experiment). Vocab = corpus words + `<bos>/<eos>/<unk>` (130 tokens).
- **Shared map:** PCA (dim=128) fit on PRH fit split only, Procrustes fit on fit split only (same deterministic 70/30 split), then MiniCPM aligned into SmolLM space and averaged -> `aligned_shared`.
- **HDC memory:** fixed random projection to bipolar 10k codes; per-order (1-3) associative memory built by additive binding/bundling (context role-bound key * target code). Also n-gram count tables for scoring (memory construction, not gradient training).
- **Generator:** autoregressive loop; scores = weighted n-gram association + HDC similarity (+ small continuous semantic continuity in hybrid/continuous modes) + unigram backoff; supports top-k, temperature, repetition penalty, max length, deterministic baseline. Unknown words map to `<unk>`.
- **Corpus:** 44 sentences, 127 words (30 train / 14 test sentences, deterministic split). Small domain.

## Results (test split, next-token prediction / generation diagnostics)

| Case | Top1 | Top5 | Pseudo-PPL | Repetition rate |
|---|---:|---:|---:|---:|
| A PRH-aligned hybrid | 0.264 | 0.358 | 205.9 | 0.556 |
| B PRH-aligned continuous | 0.189 | 0.264 | 105.0 | 0.731 |
| C PRH-aligned bipolar | 0.264 | 0.358 | 1294.2 | 0.556 |
| D MiniCPM-only static (hybrid) | 0.292 | 0.349 | 162.4 | 0.894 |
| E SmolLM-only static (hybrid) | 0.255 | 0.349 | 226.5 | 0.550 |
| F Unaligned concat (hybrid) | 0.283 | 0.349 | 206.1 | 0.544 |
| G Random vectors (hybrid) | 0.274 | 0.340 | 179.7 | 0.900 |
| H Shuffled alignment (hybrid) | 0.198 | 0.340 | 2665.4 | 0.844 |
| J Order-1 only | 0.189 | 0.340 | 79.5 | 0.844 |
| K Order 1-2 | 0.264 | 0.340 | 90.9 | 0.550 |

Sample (A, deterministic prompt "the cat..."): `<bos> the cat <eos> along the through <eos> passengers the into <eos> ...` (degenerate/repetitive; local fragments appear but global coherence is poor).

## Interpretation
- **The system generates text autoregressively** via HDC/associative memory without a neural LM at inference. This satisfies the mechanism constraint.
- **Quality is poor on this tiny corpus.** Outputs degenerate into loops; next-token accuracy is low (0.19-0.29).
- **PRH alignment did NOT clearly improve generation over baselines.** MiniCPM-only and unaligned-concat scored slightly higher on top1 than PRH-aligned hybrid; random vectors also scored comparably on top1 but with worse repetition. Shuffled alignment was notably worse (top1 0.198, very high pseudo-PPL), suggesting representation structure matters, but not specifically the PRH shared map.
- **HDC/hybrid vs continuous-only:** hybrid/bipolar improved top1/top5 over continuous-only in this setup; continuous-only had lower pseudo-PPL but worse top1 and higher repetition.
- **Cross-model shared map claim is not supported for generation** by this experiment. The earlier PRH result showed alignable static geometry for retrieval; that did not translate into better HDC text generation here.

## Limitations
- Very small corpus/vocab (44 sentences, 130 tokens) — insufficient for meaningful language modeling.
- Static embeddings (not contextual) used because PRH geometry was stronger; but static embeddings are weaker for contextual generation.
- N-gram/HDC memory is simple; no sophisticated grammar model.
- Pseudo-PPL is based on softmax over heuristic scores, not a calibrated language-model probability.
- No human evaluation; coherence judged qualitatively from samples.
- Cross-model bipolar used a shared RP basis within each model space build but was not a full fairness-controlled HDC comparison.

## Final research question answer
**Not supported by this experiment.** A PRH-aligned shared representation could be used as the basis for an HDC associative-memory text generator (built and runnable, no neural LM at inference), but on this small held-out test it did **not** produce coherent text and did **not** outperform simpler single-model/random/unaligned baselines on next-token accuracy. The shared geometry found for static-embedding retrieval did not translate into better generative performance. A larger corpus, stronger sequence memory design, and fairer contextual representation handling would be needed before claiming a positive result.