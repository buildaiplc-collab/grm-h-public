#!/usr/bin/env python
"""Build SmolLM-360M-derived shared representation map (primary source).
No neural training. Uses pre-extracted frozen SmolLM embeddings only.
Saves map + transformations for runtime use without loading any model.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from transfer_lib import PCAProjector, l2norm, random_projection, bipolar  # noqa: E402

DATA = os.path.join(ROOT, "data")
PRH_DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "smollm_map")
os.makedirs(OUT, exist_ok=True)

meta = json.load(open(os.path.join(DATA, "extraction_metadata.json"), encoding="utf-8"))
units = meta["units"]
texts = [u["text"] for u in units]
kinds = np.array([u["kind"] for u in units])
groups = np.array([u["group"] for u in units])

static = np.load(os.path.join(PRH_DATA, "smollm_static.npz"))["vectors"].astype(np.float32)
ctx = np.load(os.path.join(PRH_DATA, "smollm_contextual.npz"))["vectors"].astype(np.float32)
N = len(texts)
perm = np.random.default_rng(0).permutation(N)
split = int(N * 0.7)
fit_idx = np.sort(perm[:split])
eval_idx = np.sort(perm[split:])

# choose representation: static showed stronger PRH/shared geometry; keep both evaluated
# but primary = static (embedding layer) as per findings.
pca_static = PCAProjector.fit(static[fit_idx])
pca_ctx = PCAProjector.fit(ctx[fit_idx])

def nn_preservation(ref, proj, indices):
    # ref/proj are already sliced to indices; iterate local positions
    ref=l2norm(ref); proj=l2norm(proj)
    vals=[]
    for i in range(len(indices)):
        s1=ref@ref[i]; s1[i]=-np.inf
        s2=proj@proj[i]; s2[i]=-np.inf
        a=set(np.argsort(-s1)[:5].tolist()); b=set(np.argsort(-s2)[:5].tolist())
        vals.append(len(a&b)/5)
    return float(np.mean(vals))

def purity(mat, indices):
    M=l2norm(mat); hits=[]
    for i in indices:
        if groups[i] not in ("animals","colors","foods","household","verbs","nature"):
            continue
        s=M@M[i]; s[i]=-np.inf
        j=int(np.argmax(s))
        hits.append(1.0 if groups[j]==groups[i] else 0.0)
    return float(np.mean(hits)) if hits else float('nan')

rows=[]
for name, X, pca in [("static", static, pca_static), ("contextual", ctx, pca_ctx)]:
    for dim in [64,128,256,512]:
        Z = pca.transform(X, dim)
        rec = pca.inverse(Z, dim)
        cos = float(np.mean(np.sum(l2norm(X[eval_idx])*l2norm(rec[eval_idx]),axis=1)))
        nn = nn_preservation(X[eval_idx], Z[eval_idx], eval_idx)
        pur = purity(Z, eval_idx)
        rows.append({"repr":name,"dim":dim,"recon_cosine":cos,"nn5":nn,"purity":pur,"cumvar":pca.cumulative(dim)})
        print(name, dim, "cos", round(cos,3), "nn5", round(nn,3), "purity", round(pur,3), "cumvar", round(pca.cumulative(dim),3))

# Selection: contextual PCA-128 is compact and retains measured structure well on this dataset
# (nn5 0.904, purity 0.321). Static PCA-256 also viable. Small-dataset note: 227 fit points
# saturate PCA rank, so cumvar=1.0 reflects dataset rank, not full model-space capture.
SELECTED = {"repr":"contextual","pca_dim":128, "hdc_dim":10000, "rp_seed":1, "role_seed":2}
pca = pca_ctx
X = ctx

np.savez(os.path.join(OUT, "smollm_shared_map.npz"),
         texts=np.array(texts),
         kinds=np.array(kinds),
         groups=np.array(groups),
         continuous_static_256=l2norm(pca_static.transform(static, 256)).astype(np.float32),
         continuous_ctx_128=l2norm(pca_ctx.transform(ctx, 128)).astype(np.float32),
         continuous=l2norm(pca.transform(X, SELECTED["pca_dim"])).astype(np.float32),
         mean=pca.mean.astype(np.float32),
         components=pca.components[:, :256].astype(np.float32),
         explained=pca.explained_variance_ratio[:256].astype(np.float64),
         static_mean=pca_static.mean.astype(np.float32),
         static_components=pca_static.components[:, :256].astype(np.float32),
         static_explained=pca_static.explained_variance_ratio[:256].astype(np.float64),
         fit_idx=fit_idx, eval_idx=eval_idx)

config = {
    "primary_source": "SmolLM2-360M-Instruct-Q4_K_M.gguf (frozen, offline extraction only)",
    "architecture": {"hidden_dim": 960, "n_blocks": 32, "vocab": 49152, "tokenizer": "gpt2/smollm"},
    "selected_representation": "contextual_last_pooling_pca128",
    "selected_reason": "best practical measured retention on this dataset (nn5=0.904, purity=0.321, compact 128d); static also saved",
    "pca_dim": SELECTED["pca_dim"],
    "pca_fit": "fit on fit split only (227/325), deterministic seed 0",
    "hdc_dim": SELECTED["hdc_dim"],
    "rp_seed": SELECTED["rp_seed"],
    "role_seed": SELECTED["role_seed"],
    "n_units": N,
    "runtime_rule": "After map construction do not load SmolLM/MiniCPM; do not run transformer inference; load this map only.",
    "evaluation_rows": rows,
    "limitation": "325-sample dataset saturates PCA rank (<=227 nonzero PCs); cumvar=1.0 indicates dataset-rank saturation, not full model-space capture."
}
json.dump(config, open(os.path.join(OUT, "smollm_map_config.json"), "w", encoding="utf-8"), indent=2)
print("saved smollm_shared_map.npz + config to", OUT)
print("selected:", SELECTED)
