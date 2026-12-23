#!/usr/bin/env python
"""Run PRH experiment: MiniCPM vs SmolLM2-360M.
No model training/fine-tuning. Alignment/PCA/HDC are fixed mathematical transforms.

Experiments:
 A: MiniCPM-only transfer to HDC
 B: SmolLM-only transfer to HDC
 C: Cross-model alignment (Procrustes on alignment split, eval on held-out)
 D: Combined representation -> HDC
 E: Cross-model retrieval (query with one model's reps against other's memory)
 + Controls: random/shuffled/unaligned/random-orthogonal/same-model
"""
from __future__ import annotations

import csv, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from transfer_lib import (  # noqa: E402
    AssociativeMemory, PCAProjector, bipolar, encode_sequence, l2norm, random_projection,
)
from prh_lib import (  # noqa: E402
    alignment_metrics, apply_procrustes, bootstrap_ci, fit_procrustes,
    linear_cka, nearest_neighbor_overlap, rsa_spearman,
)

rng0 = np.random.default_rng(42)
DATA = os.path.join(ROOT, "data")
PRH_DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

# ---------------- load shared dataset
meta = json.load(open(os.path.join(DATA, "extraction_metadata.json"), encoding="utf-8"))
units = meta["units"]
texts = [u["text"] for u in units]
kinds = np.array([u["kind"] for u in units])
groups = np.array([u["group"] for u in units])
idx = {t: i for i, t in enumerate(texts)}
N = len(texts)

minicpm_static = np.load(os.path.join(DATA, "embeddings_static.npz"))["vectors"].astype(np.float32)
minicpm_ctx = np.load(os.path.join(DATA, "embeddings_contextual.npz"))["vectors"].astype(np.float32)
smollm_static = np.load(os.path.join(PRH_DATA, "smollm_static.npz"))["vectors"].astype(np.float32)
smollm_ctx = np.load(os.path.join(PRH_DATA, "smollm_contextual.npz"))["vectors"].astype(np.float32)

assert minicpm_static.shape == (N, 2048)
assert smollm_static.shape == (N, 960)

# split: alignment/fit split vs held-out eval split (deterministic)
perm = np.random.default_rng(0).permutation(N)
split = int(N * 0.7)
fit_idx = np.sort(perm[:split])
eval_idx = np.sort(perm[split:])
# also make a semantic-eval mask (words only) for group purity
word_mask = np.array([g in ("animals", "colors", "foods", "household", "verbs", "nature") for g in groups])
word_idx = np.flatnonzero(word_mask)
word_eval = np.array([i for i in eval_idx if word_mask[i]])

rows = []  # flat result rows
summary = {}


def add(section, metric, value, **kw):
    rec = {"section": section, "metric": metric, "value": float(value)}
    rec.update(kw)
    rows.append(rec)


def nn_overlap_at(mat_a, mat_b, k=5, indices=None):
    indices = np.arange(len(mat_a)) if indices is None else indices
    A = l2norm(mat_a); B = l2norm(mat_b)
    vals = []
    for i in indices:
        sa = A @ A[i]; sa[i] = -np.inf
        sb = B @ B[i]; sb[i] = -np.inf
        na = set(np.argsort(-sa)[:k].tolist())
        nb = set(np.argsort(-sb)[:k].tolist())
        vals.append(len(na & nb) / k)
    return float(np.mean(vals))


def purity(mat, indices=None):
    indices = word_idx if indices is None else np.array([i for i in indices if word_mask[i]])
    if len(indices) == 0:
        return float("nan")
    M = l2norm(mat)
    hits = []
    for i in indices:
        s = M @ M[i]; s[i] = -np.inf
        j = int(np.argmax(s))
        hits.append(1.0 if groups[j] == groups[i] else 0.0)
    return float(np.mean(hits))


def retrieval_acc(queries, keys, indices=None):
    """Top-1 retrieval: for each query[i] find nearest key[j], correct if i==j."""
    indices = np.arange(len(queries)) if indices is None else indices
    Q = l2norm(queries[indices]); K = l2norm(keys)
    # nearest in full key space
    sims = Q @ K.T
    preds = np.argmax(sims, axis=1)
    return float(np.mean(preds == indices))


def topk_acc(queries, keys, k=5, indices=None):
    indices = np.arange(len(queries)) if indices is None else indices
    Q = l2norm(queries[indices]); K = l2norm(keys)
    sims = Q @ K.T
    topk = np.argsort(-sims, axis=1)[:, :k]
    return float(np.mean([indices[i] in topk[i] for i in range(len(indices))]))


def fit_pca(X, fit_rows):
    return PCAProjector.fit(fit_rows)


# ---------------- Phase 3: PRH tests (static + contextual)
print("Phase 3: PRH geometry tests", flush=True)
spaces = {
    "static": (minicpm_static, smollm_static),
    "contextual": (minicpm_ctx, smollm_ctx),
}
for layer_name, (X, Y) in spaces.items():
    # full-set metrics
    cka = linear_cka(X, Y)
    rsa = rsa_spearman(X, Y)
    nn5 = nearest_neighbor_overlap(X, Y, k=5)
    nn10 = nearest_neighbor_overlap(X, Y, k=10)
    add("prh_geometry", "cka", cka, layer=layer_name)
    add("prh_geometry", "rsa_spearman", rsa, layer=layer_name)
    add("prh_geometry", "nn_overlap_at5", nn5, layer=layer_name)
    add("prh_geometry", "nn_overlap_at10", nn10, layer=layer_name)
    print(f"  {layer_name}: CKA={cka:.4f} RSA={rsa:.4f} NN@5={nn5:.4f} NN@10={nn10:.4f}", flush=True)

    # by kind
    for kind in ["char", "word", "phrase", "combo"]:
        mask = kinds == kind
        ki = np.flatnonzero(mask)
        if len(ki) < 10: continue
        add("prh_geometry_by_kind", "cka", linear_cka(X[ki], Y[ki]), layer=layer_name, kind=kind)
        add("prh_geometry_by_kind", "rsa_spearman", rsa_spearman(X[ki], Y[ki]), layer=layer_name, kind=kind)
        add("prh_geometry_by_kind", "nn_overlap_at5", nearest_neighbor_overlap(X[ki], Y[ki], k=5), layer=layer_name, kind=kind)

    # bootstrap CI for CKA/RSA (resample units)
    for metric_name, fn in [("cka", linear_cka), ("rsa_spearman", rsa_spearman)]:
        vals = []
        r = np.random.default_rng(1)
        for _ in range(300):
            b = r.choice(N, size=N, replace=True)
            vals.append(fn(X[b], Y[b]))
        mean, lo, hi = float(np.mean(vals)), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
        add("prh_geometry_bootstrap", metric_name, mean, layer=layer_name, ci_lo=lo, ci_hi=hi)

# controls for geometry
print("Phase 3 controls", flush=True)
for layer_name, (X, Y) in spaces.items():
    # shuffled correspondence
    perm_shuf = np.random.default_rng(2).permutation(N)
    add("prh_control", "cka_shuffled", linear_cka(X, Y[perm_shuf]), layer=layer_name)
    add("prh_control", "rsa_shuffled", rsa_spearman(X, Y[perm_shuf]), layer=layer_name)
    add("prh_control", "nn5_shuffled", nearest_neighbor_overlap(X, Y[perm_shuf], k=5), layer=layer_name)
    # random representations
    R1 = np.random.default_rng(3).standard_normal(X.shape).astype(np.float32)
    R2 = np.random.default_rng(4).standard_normal(Y.shape).astype(np.float32)
    add("prh_control", "cka_random", linear_cka(R1, R2), layer=layer_name)
    add("prh_control", "rsa_random", rsa_spearman(R1, R2), layer=layer_name)
    add("prh_control", "nn5_random", nearest_neighbor_overlap(R1, R2, k=5), layer=layer_name)
    # same-model positive control (split-half noise/bootstrap not applicable; use self)
    add("prh_control", "cka_same_model_self", linear_cka(X, X), layer=layer_name)
    add("prh_control", "nn5_same_model_self", nearest_neighbor_overlap(X, X, k=5), layer=layer_name)
print("  controls done", flush=True)

# ---------------- Phase 4: PCA and alignment
print("Phase 4: PCA + Procrustes alignment", flush=True)
common_dims = [64, 128, 256, 512]
pca_info = {}
for layer_name, (X, Y) in spaces.items():
    # fit PCA per model on fit_idx only
    pcaX = PCAProjector.fit(X[fit_idx])
    pcaY = PCAProjector.fit(Y[fit_idx])
    pca_info[(layer_name, "minicpm")] = pcaX
    pca_info[(layer_name, "smollm")] = pcaY
    for dim in common_dims:
        # PCA retention (eval split reconstruction cosine)
        for mname, mat, pca in [("minicpm", X, pcaX), ("smollm", Y, pcaY)]:
            Z = pca.transform(mat[eval_idx], dim)
            rec = pca.inverse(Z, dim)
            ref = mat[eval_idx]
            cos = float(np.mean(np.sum(l2norm(ref) * l2norm(rec), axis=1)))
            mse = float(np.mean((ref - rec) ** 2))
            # NN preservation on eval
            orig_eval = mat[eval_idx]
            proj_eval = Z
            nn = nearest_neighbor_overlap(orig_eval, proj_eval, k=5)
            add("pca_retention", "recon_cosine", cos, layer=layer_name, model=mname, dim=dim)
            add("pca_retention", "recon_mse", mse, layer=layer_name, model=mname, dim=dim)
            add("pca_retention", "nn_preservation_at5", nn, layer=layer_name, model=mname, dim=dim)
            add("pca_retention", "cum_variance_fit", pca.cumulative(dim), layer=layer_name, model=mname, dim=dim)

        # project both to common dim for alignment
        Xp = l2norm(pcaX.transform(X, dim))
        Yp = l2norm(pcaY.transform(Y, dim))
        # unaligned cross-model metrics (in independent PCA spaces - control/baseline)
        add("alignment", "unaligned_nn5_eval", nn_overlap_at(Xp, Yp, k=5, indices=eval_idx), layer=layer_name, dim=dim)
        add("alignment", "unaligned_retrieval_top1_eval", retrieval_acc(Xp, Yp, indices=eval_idx), layer=layer_name, dim=dim, direction="minicpm_query_smollm")
        add("alignment", "unaligned_retrieval_top1_eval", retrieval_acc(Yp, Xp, indices=eval_idx), layer=layer_name, dim=dim, direction="smollm_query_minicpm")

        # fit Procrustes on fit_idx, eval on eval_idx
        model_xy = fit_procrustes(Xp[fit_idx], Yp[fit_idx])  # map minicpm -> smollm space
        model_yx = fit_procrustes(Yp[fit_idx], Xp[fit_idx])  # map smollm -> minicpm space
        mxy = alignment_metrics(Xp[eval_idx], Yp[eval_idx], model_xy, k=5)
        myx = alignment_metrics(Yp[eval_idx], Xp[eval_idx], model_yx, k=5)
        for k, v in mxy.items():
            add("alignment", k, v, layer=layer_name, dim=dim, direction="minicpm_to_smollm")
        for k, v in myx.items():
            add("alignment", k, v, layer=layer_name, dim=dim, direction="smollm_to_minicpm")
        # retrieval after alignment (cross-model)
        Xp_aligned = apply_procrustes(Xp, model_xy)
        Yp_aligned = apply_procrustes(Yp, model_yx)
        add("alignment", "retrieval_top1_eval", retrieval_acc(Xp_aligned, Yp, indices=eval_idx), layer=layer_name, dim=dim, direction="minicpm_query_smollm")
        add("alignment", "retrieval_top5_eval", topk_acc(Xp_aligned, Yp, k=5, indices=eval_idx), layer=layer_name, dim=dim, direction="minicpm_query_smollm")
        add("alignment", "retrieval_top1_eval", retrieval_acc(Yp_aligned, Xp, indices=eval_idx), layer=layer_name, dim=dim, direction="smollm_query_minicpm")
        add("alignment", "retrieval_top5_eval", topk_acc(Yp_aligned, Xp, k=5, indices=eval_idx), layer=layer_name, dim=dim, direction="smollm_query_minicpm")
        # train-split alignment (should be better; reported as control for overfitting check)
        mxy_fit = alignment_metrics(Xp[fit_idx], Yp[fit_idx], model_xy, k=5)
        add("alignment_control", "fit_split_aligned_cosine", mxy_fit["aligned_cosine"], layer=layer_name, dim=dim, direction="minicpm_to_smollm")
        add("alignment_control", "eval_split_aligned_cosine", mxy["aligned_cosine"], layer=layer_name, dim=dim, direction="minicpm_to_smollm")

        # same-model alignment positive control
        model_self = fit_procrustes(Xp[fit_idx], Xp[fit_idx])
        mself = alignment_metrics(Xp[eval_idx], Xp[eval_idx], model_self, k=5)
        add("alignment_control", "same_model_cosine", mself["aligned_cosine"], layer=layer_name, dim=dim, model="minicpm")
        add("alignment_control", "same_model_nn5", mself["nn_overlap_at5"], layer=layer_name, dim=dim, model="minicpm")

        # random orthogonal control
        Qrand, _ = np.linalg.qr(np.random.default_rng(9).standard_normal((dim, dim)))
        bad = {"R": Qrand.astype(np.float32), "muX": Xp[fit_idx].mean(axis=0).astype(np.float32), "muY": Yp[fit_idx].mean(axis=0).astype(np.float32)}
        mbad = alignment_metrics(Xp[eval_idx], Yp[eval_idx], bad, k=5)
        add("alignment_control", "random_orthogonal_cosine", mbad["aligned_cosine"], layer=layer_name, dim=dim)
        add("alignment_control", "random_orthogonal_nn5", mbad["nn_overlap_at5"], layer=layer_name, dim=dim)

        # shuffled-pair alignment control (fit on shuffled correspondence -> should not generalize)
        shuf = np.random.default_rng(10).permutation(fit_idx)
        model_shuf = fit_procrustes(Xp[fit_idx], Yp[shuf])
        mshuf = alignment_metrics(Xp[eval_idx], Yp[eval_idx], model_shuf, k=5)
        add("alignment_control", "shuffled_fit_cosine_eval", mshuf["aligned_cosine"], layer=layer_name, dim=dim)
        add("alignment_control", "shuffled_fit_nn5_eval", mshuf["nn_overlap_at5"], layer=layer_name, dim=dim)
        print(f"  {layer_name} dim={dim} aligned_cos={mxy['aligned_cosine']:.3f} nn5={mxy['nn_overlap_at5']:.3f} ret@1={retrieval_acc(Xp_aligned,Yp,indices=eval_idx):.3f}", flush=True)

# ---------------- Phase 5/6: HDC transfer + cross-model experiments
print("Phase 5/6: HDC transfer experiments", flush=True)

def make_hdc_reps(V, pca, dim_pca=256, hdc_dim=10000, seed=1):
    cont = l2norm(pca.transform(V, dim_pca))
    rp = random_projection(V, hdc_dim, seed=seed, center=pca.mean)
    bip = bipolar(rp)
    hybrid = np.concatenate([cont, 0.5 * l2norm(bip.astype(np.float32))], axis=1)
    bin_rep = bipolar(pca.transform(V, dim_pca))  # binary/packed logical
    return {"continuous_pca": cont, "bipolar_rp10k": bip, "binary_pca": bin_rep, "hybrid": hybrid}


def eval_hdc_suite(section, name, rep, source_for_nn, eval_indices=eval_idx, **kw):
    # NN preservation vs source
    add(section, "nn_preservation_at5", nn_overlap_at(source_for_nn, rep, k=5, indices=eval_indices), name=name, **kw)
    add(section, "purity_eval", purity(rep, indices=eval_indices), name=name, **kw)
    add(section, "retrieval_self_top1", retrieval_acc(rep, rep, indices=eval_indices), name=name, **kw)
    # dropout robustness
    cidx = [i for i in eval_indices if kinds[i] == "char"]
    if len(cidx) > 5:
        bank = rep[cidx]; bn = np.maximum(np.linalg.norm(bank, axis=1), 1e-12)
        for p in (0.5, 0.9):
            r = np.random.default_rng(11)
            hits = 0
            for j, i in enumerate(cidx):
                q = rep[i].copy(); q[r.random(rep.shape[1]) < p] = 0.0
                sims = bank @ (q / max(np.linalg.norm(q), 1e-12)) / bn
                hits += int(np.argmax(sims) == j)
            add(section, f"dropout_{int(p*100)}_recall", hits / len(cidx), name=name, **kw)


# Choose recommended layer/dim for HDC transfer: contextual, pca256
layer_name = "contextual"
X = minicpm_ctx; Y = smollm_ctx
pcaX = pca_info[(layer_name, "minicpm")]
pcaY = pca_info[(layer_name, "smollm")]
Xp = l2norm(pcaX.transform(X, 256))
Yp = l2norm(pcaY.transform(Y, 256))
model_xy = fit_procrustes(Xp[fit_idx], Yp[fit_idx])
model_yx = fit_procrustes(Yp[fit_idx], Xp[fit_idx])
Xp_aligned = apply_procrustes(Xp, model_xy)
Yp_aligned = apply_procrustes(Yp, model_yx)

# A: MiniCPM-only
A = make_hdc_reps(X, pcaX, dim_pca=256, hdc_dim=10000, seed=1)
for rep_name, rep in A.items():
    eval_hdc_suite("exp_A_minicpm_only", rep_name, rep, X, layer=layer_name, model="minicpm")
# B: SmolLM-only
B = make_hdc_reps(Y, pcaY, dim_pca=256, hdc_dim=10000, seed=2)
for rep_name, rep in B.items():
    eval_hdc_suite("exp_B_smollm_only", rep_name, rep, Y, layer=layer_name, model="smollm")
# D: Combined aligned representation (average in aligned common space, then HDC)
combined_cont = l2norm((Xp_aligned + Yp) / 2.0)  # both in smollm-aligned space
# also combined in minicpm space
combined_cont_m = l2norm((Xp + Yp_aligned) / 2.0)
# build HDC from combined continuous by projecting through random projection
# use combined continuous as input -> RP to bipolar
def cont_to_hdc(cont_mat, hdc_dim=10000, seed=3):
    # random projection from cont dim to hdc dim
    rng = np.random.default_rng(seed)
    R = (rng.standard_normal((cont_mat.shape[1], hdc_dim)) / np.sqrt(hdc_dim)).astype(np.float32)
    proj = cont_mat @ R
    bip = bipolar(proj)
    hybrid = np.concatenate([l2norm(cont_mat), 0.5 * l2norm(bip.astype(np.float32))], axis=1)
    return {"continuous": l2norm(cont_mat), "bipolar_rp10k": bip, "hybrid": hybrid}

D = cont_to_hdc(combined_cont, seed=3)
for rep_name, rep in D.items():
    eval_hdc_suite("exp_D_combined", rep_name, rep, combined_cont, layer=layer_name, model="combined_smollm_space")
D2 = cont_to_hdc(combined_cont_m, seed=4)
for rep_name, rep in D2.items():
    eval_hdc_suite("exp_D_combined", rep_name, rep, combined_cont_m, layer=layer_name, model="combined_minicpm_space")

# E: Cross-model retrieval (query with one model's reps against other's memory)
print("Phase 6E: cross-model retrieval", flush=True)
for rep_name in ["continuous_pca", "bipolar_rp10k", "hybrid"]:
    Am = A[rep_name]; Bm = B[rep_name]
    # unaligned: different spaces/dims? for continuous_pca dims match (256) but basis differs; for bipolar both 10k but unrelated
    # cross-model retrieval makes sense after alignment into common space
    pass

# Cross-model retrieval in aligned common space
# Build HDC from aligned common-space vectors
X_hdc = cont_to_hdc(Xp_aligned, seed=5)  # minicpm aligned into smollm space
Y_hdc = cont_to_hdc(Yp, seed=6)           # smollm native in its space
Y_hdc_aligned_to_x = cont_to_hdc(Yp_aligned, seed=7)
X_hdc_native = cont_to_hdc(Xp, seed=8)

for rep_name in ["continuous", "bipolar_rp10k", "hybrid"]:
    # MiniCPM query -> SmolLM memory (aligned)
    add("exp_E_cross_retrieval", "top1_eval", retrieval_acc(X_hdc[rep_name], Y_hdc[rep_name], indices=eval_idx), rep=rep_name, direction="minicpm_query_smollm_mem", aligned=True)
    add("exp_E_cross_retrieval", "top5_eval", topk_acc(X_hdc[rep_name], Y_hdc[rep_name], k=5, indices=eval_idx), rep=rep_name, direction="minicpm_query_smollm_mem", aligned=True)
    # SmolLM query -> MiniCPM memory
    add("exp_E_cross_retrieval", "top1_eval", retrieval_acc(Y_hdc_aligned_to_x[rep_name], X_hdc_native[rep_name], indices=eval_idx), rep=rep_name, direction="smollm_query_minicpm_mem", aligned=True)
    add("exp_E_cross_retrieval", "top5_eval", topk_acc(Y_hdc_aligned_to_x[rep_name], X_hdc_native[rep_name], k=5, indices=eval_idx), rep=rep_name, direction="smollm_query_minicpm_mem", aligned=True)
    # unaligned control (raw PCA spaces, same dim but different basis)
    add("exp_E_cross_retrieval", "top1_eval", retrieval_acc(X_hdc_native[rep_name], Y_hdc[rep_name], indices=eval_idx), rep=rep_name, direction="minicpm_query_smollm_mem", aligned=False)
    add("exp_E_cross_retrieval", "top5_eval", topk_acc(X_hdc_native[rep_name], Y_hdc[rep_name], k=5, indices=eval_idx), rep=rep_name, direction="minicpm_query_smollm_mem", aligned=False)
    # shuffled control
    shuf = eval_idx.copy(); np.random.default_rng(13).shuffle(shuf)
    Qs = l2norm(X_hdc[rep_name][eval_idx]); Ks = l2norm(Y_hdc[rep_name])
    sims = Qs @ Ks.T
    preds = np.argmax(sims, axis=1)
    add("exp_E_cross_retrieval_control", "top1_shuffled_target", float(np.mean(preds == shuf)), rep=rep_name)

# C summary: alignment benefit
for dim in [256, 512]:
    Xp_d = l2norm(pcaX.transform(X, dim)); Yp_d = l2norm(pcaY.transform(Y, dim))
    m_xy = fit_procrustes(Xp_d[fit_idx], Yp_d[fit_idx])
    Xp_a = apply_procrustes(Xp_d, m_xy)
    add("exp_C_alignment", "retrieval_top1_unaligned", retrieval_acc(Xp_d, Yp_d, indices=eval_idx), dim=dim)
    add("exp_C_alignment", "retrieval_top1_aligned", retrieval_acc(Xp_a, Yp_d, indices=eval_idx), dim=dim)
    add("exp_C_alignment", "retrieval_top5_unaligned", topk_acc(Xp_d, Yp_d, k=5, indices=eval_idx), dim=dim)
    add("exp_C_alignment", "retrieval_top5_aligned", topk_acc(Xp_a, Yp_d, k=5, indices=eval_idx), dim=dim)
    add("exp_C_alignment", "nn5_unaligned", nn_overlap_at(Xp_d, Yp_d, k=5, indices=eval_idx), dim=dim)
    add("exp_C_alignment", "nn5_aligned", nn_overlap_at(Xp_a, Yp_d, k=5, indices=eval_idx), dim=dim)

# ---------------- save
all_keys = sorted({k for r in rows for k in r.keys()})
with open(os.path.join(OUT, "prh_results.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
json.dump({"n_rows": len(rows), "n_units": N, "fit_n": len(fit_idx), "eval_n": len(eval_idx),
           "rows": rows, "config": {"seed": 42, "split": "70/30 deterministic permute",
                                    "layers_evaluated": ["static_token_embd", "contextual_last_pooling"],
                                    "limitation": "per-transformer-block hidden states not extracted; only embedding layer and final pooled hidden state compared"}}, 
          open(os.path.join(OUT, "prh_results.json"), "w", encoding="utf-8"), indent=2)
print(f"saved {len(rows)} rows", flush=True)

# ---------------- print key summary
def getv(section, metric, **filters):
    for r in rows:
        if r["section"] == section and r["metric"] == metric and all(r.get(k) == v for k, v in filters.items()):
            return r["value"]
    return None

print("\n=== SUMMARY ===")
for layer in ["static", "contextual"]:
    print(f"[{layer}] CKA={getv('prh_geometry','cka',layer=layer):.4f} RSA={getv('prh_geometry','rsa_spearman',layer=layer):.4f} NN5={getv('prh_geometry','nn_overlap_at5',layer=layer):.4f}")
    print(f"  control shuffled CKA={getv('prh_control','cka_shuffled',layer=layer):.4f} random CKA={getv('prh_control','cka_random',layer=layer):.4f}")
for dim in [256,512]:
    print(f"align dim={dim} unaligned_ret@1={getv('exp_C_alignment','retrieval_top1_unaligned',dim=dim):.3f} aligned_ret@1={getv('exp_C_alignment','retrieval_top1_aligned',dim=dim):.3f} nn5_unaligned={getv('exp_C_alignment','nn5_unaligned',dim=dim):.3f} nn5_aligned={getv('exp_C_alignment','nn5_aligned',dim=dim):.3f}")
for rep in ["continuous","bipolar_rp10k","hybrid"]:
    a = getv('exp_E_cross_retrieval','top1_eval',rep=rep,direction='minicpm_query_smollm_mem',aligned=True)
    u = getv('exp_E_cross_retrieval','top1_eval',rep=rep,direction='minicpm_query_smollm_mem',aligned=False)
    print(f"cross-retrieval {rep}: aligned_top1={a:.3f} unaligned_top1={u:.3f}")
print("done")
