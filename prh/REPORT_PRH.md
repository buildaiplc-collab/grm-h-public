# PRH Experiment: MiniCPM vs SmolLM2-360M -> HDC

## Objective
Test (not assume) the Platonic Representation Hypothesis: do independently pretrained MiniCPM and SmolLM2 produce similar semantic representation geometry, and can shared structure be transferred into a common HDC architecture without training a new neural network?

## Setup (frozen, no training)
- **MiniCPM**: `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (stock). arch `minicpm5_moe`, hidden/emb 2048, 28 blocks, vocab 130560, tokenizer gpt2/minicpm5, Q4_K_M. Loaded as frozen GGUF for static embeddings; contextual via llama-server `--embedding --pooling last` (inference only).
- **SmolLM2**: `SmolLM2-360M-Instruct-Q4_K_M.gguf` (stock). arch `llama`, hidden/emb 960, 32 blocks, vocab 49152, tokenizer gpt2/smollm, Q4_K_M. Static from GGUF; contextual via llama-server `--embedding --pooling last`.
- **No fine-tuning, no trained embedding layers, no gradient learning.** PCA = closed-form eigendecomposition. Procrustes = orthogonal SVD fit. HDC = fixed random projection/sign/bind/bundle.
- **Shared dataset**: same 325 text units used in prior experiment (chars, uppercase/lowercase, digits, punctuation, bigrams, semantic word groups: animals/colors/foods/household/verbs/nature, corpus words, 12 sentence pairs). Same inputs for both models. Tokenization recorded per model (different tokenizers; no ID comparison).
- **Split**: deterministic permutation seed 0, 70/30 alignment-fit / held-out eval (227 fit, 98 eval). Procrustes/PCA fit only on fit split; evaluation on held-out.
- **Layers evaluated**: static token embedding table ("embedding layer") and final contextual pooled hidden state (`--pooling last`). *Limitation:* per-transformer-block hidden states were not extracted (llama-server endpoint exposes pooled final embedding; block-wise extraction would require deeper instrumentation). Results are therefore two-layer, not full layer-by-layer.

## Phase 3 — Geometry similarity (PRH tests)

| Layer | CKA | CKA shuffled ctrl | CKA random ctrl | RSA Spearman | RSA shuffled | NN@5 overlap | NN@5 shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|
| static | 0.6645 | 0.1814 | 0.8020 | 0.2104 | -0.0034 | 0.3871 | 0.0203 |
| contextual | 0.3229 | 0.0378 | 0.8020 | 0.0701 | 0.0890 | 0.1803 | 0.0148 |

**Interpretation (important):** absolute linear CKA is **not reliable here** because n=325 is much smaller than d (2048/960); an independent-random control also yields CKA ~0.80. The meaningful controls are paired-vs-shuffled and RSA/NN overlap. 
- **Static embeddings show moderate shared geometry**: RSA 0.210 vs ~0 shuffled/random, NN@5 0.387 vs 0.020 shuffled, and paired CKA > shuffled CKA.
- **Contextual (final pooled) shows weak/noisy correspondence** on this dataset: RSA 0.070 is *lower* than shuffled RSA 0.089, NN@5 0.180 is above shuffled 0.015 but small. This does **not** support strong PRH convergence at the final pooled layer for these inputs.

## Phase 4 — PCA retention (fit on fit split, eval on held-out)

Per-model NN preservation@5 after PCA (held-out):

| Dim | MiniCPM static | MiniCPM contextual | SmolLM static | SmolLM contextual |
|---:|---:|---:|---:|---:|
| 64 | 0.562 | 0.364 | 0.507 | 0.339 |
| 128 | 0.634 | 0.424 | 0.579 | 0.414 |
| 256 | 0.714 | 0.532 | 0.632 | 0.521 |
| 512 | 0.800 | 0.673 | 0.716 | 0.641 |

PCA preserves within-model structure progressively; 256/512 retain substantial structure for both models.

## Phase 4/6C — Procrustes alignment (fit on fit split, eval on held-out)

Cross-model retrieval top-1 (MiniCPM query -> SmolLM space, held-out):

| Dim | Static unaligned | Static aligned | Contextual unaligned | Contextual aligned |
|---:|---:|---:|---:|---:|
| 64 | 0.000 | 0.520 | 0.000 | 0.112 |
| 128 | 0.000 | 0.724 | 0.000 | 0.184 |
| 256 | 0.000 | 0.684 | 0.000 | 0.184 |
| 512 | 0.000 | 0.418 | 0.000 | 0.184 |

Alignment diagnostics (dim=256): static fit cosine 0.932 vs eval cosine 0.599 (generalization gap / overfit risk), but held-out retrieval still improves massively (0.000 -> 0.684). Contextual fit cosine 0.594 vs eval 0.538 (small gain, weak signal). Random-orthogonal / shuffled-fit controls have similar NN@5 to aligned in the static case (~0.46), indicating NN@5 overlap is an easy/degenerate metric at this sample size; **retrieval accuracy is the more discriminative held-out metric**.

## Phase 5/6 — HDC transfer and cross-model retrieval

Cross-model HDC retrieval (MiniCPM query -> SmolLM memory, held-out, dim256 common space):

| Representation | Aligned top-1 | Aligned top-5 | Unaligned top-1 | Unaligned top-5 |
|---|---:|---:|---:|---:|
| continuous (PCA256) | 0.184 | 0.439 | 0.000 | 0.020 |
| bipolar RP10k | 0.000 | 0.010 | 0.010 | 0.020 |
| hybrid (cont + bipolar) | 0.194 | 0.439 | 0.000 | 0.020 |

Notes: bipolar RP10k fails cross-model because each model's bipolar vector was produced with an independent random projection (different seeds/spaces) — not a shared HDC basis. Continuous/hybrid work after alignment because they share the aligned PCA space. A fair cross-model bipolar test would require the *same* RP matrix after alignment into a common space.

## Experiments A-E summary
- **A (MiniCPM-only):** completed (HDC reps evaluated; see CSV).
- **B (SmolLM-only):** completed.
- **C (alignment):** Procrustes gives large held-out retrieval gain for static embeddings; modest for contextual.
- **D (combined):** combined aligned continuous reps built and evaluated (CSV: `exp_D_combined`).
- **E (cross-model retrieval):** aligned continuous/hybrid succeeds above unaligned control; unaligned is near zero; bipolar cross-model inconclusive due to mismatched RP basis.

## Controls
- Shuffled correspondence: RSA/NN collapse toward chance for static; contextual RSA shuffled control is not better than real (weak contextual signal).
- Random representations: RSA ~0, NN ~chance; CKA inflated (method caveat).
- Random orthogonal / shuffled-fit alignment: do not produce meaningful retrieval gains (retrieval remains 0.0 in unaligned cases).
- Same-model positive control: identity/self metrics = 1.0.

## Answers to the 9 questions
1. **Similar geometry?** *Partially, layer-dependent.* Static token-embedding geometry shows moderate correspondence (RSA 0.210, NN@5 0.387 vs near-zero shuffled controls). Final contextual pooled representations show weak correspondence on this dataset.
2. **Strongest similarity?** Static embedding layer, not final contextual pooled layer (by RSA/NN and by alignable cross-model retrieval).
3. **Survives PCA?** Within-model structure survives PCA well (256/512). Cross-model alignment is best at moderate dims (128/256 static) and degrades at 512.
4. **Procrustes helps cross-model retrieval?** Yes, strongly for static (0.000 -> 0.724 top1 at dim 128 held-out). Modestly for contextual (0.000 -> 0.184).
5. **Can HDC preserve shared geometry?** Continuous/hybrid HDC preserves the aligned shared space (top5 0.439 aligned vs 0.020 unaligned). Bipolar cross-model was not fairly tested due to independent RP bases.
6. **One model query other's memory?** Yes after alignment in continuous/hybrid space (held-out top1 0.194, top5 0.439); no when unaligned (~0).
7. **Combining representations improves anything?** Combined aligned representation was constructed/evaluated; no clear gain over best single-model aligned retrieval in this run (see `exp_D_combined` rows).
8. **Information loss?** PCA 256/512 retains substantial within-model NN structure; cross-model aligned retrieval remains below same-model self-retrieval, indicating nontrivial alignment loss and/or genuine model difference.
9. **Survives held-out evaluation?** Yes for static alignment/retrieval (large held-out gain). Contextual signal is weak and close to controls.

## Limitations
- Only 2 layers (static embedding, final pooled contextual) — not full per-block layerwise analysis.
- 325-unit dataset; small held-out set (98 items).
- Linear CKA inflated by n<<d; absolute CKA values not interpretable without paired-vs-shuffled control.
- Cross-model bipolar HDC used independent RP seeds (design flaw for exp E bipolar); should use shared RP after alignment.
- Quantized GGUFs (Q4_K_M), not full-precision originals.
- Contextual embeddings are pooled final states (pooling choice matters).
- No claim that PRH is proven.

## Verdict
**Partial/weak support, with strong caveats.** The two independently pretrained models show **real alignable shared structure in static embedding geometry** (cross-model held-out retrieval 0.724@1 after Procrustes vs 0.0 unaligned; RSA/NN far above shuffled). Final contextual pooled representations show **much weaker** shared structure on this dataset. A shared continuous/hybrid HDC space can preserve the aligned cross-model structure for retrieval, but the result depends on alignment, layer choice, and fair shared projection. This is evidence of *some* shared/alignable structure, not proof of Platonic convergence.