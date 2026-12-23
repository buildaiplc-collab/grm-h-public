#!/usr/bin/env python
"""Extract SmolLM static embeddings for expanded dataset and build versioned shared map.
Static extraction uses GGUF token_embd table only (no transformer forward pass).
Contextual extraction optional via llama-server endpoint (checkpointed).
No neural training.
"""
from __future__ import annotations
import argparse, json, os, sys, time, math
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize as gguf_dequant

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # prh
ROOT2 = os.path.dirname(ROOT)  # zero_transfer
sys.path.insert(0, ROOT2); sys.path.insert(0, ROOT)
from transfer_lib import GreedyTokenizer, mean_pool_rows, PCAProjector, l2norm  # noqa: E402

SMOLLM = r"C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf"
MANIFEST = os.path.join(HERE, "data", "dataset_manifest.jsonl")
OUT = os.path.join(HERE, "map")
os.makedirs(OUT, exist_ok=True)


def load_manifest(limit=None):
    rows=[]
    with open(MANIFEST, encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            rows.append(json.loads(line))
            if limit and len(rows)>=limit: break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100500)
    ap.add_argument("--pca-dim", type=int, default=128)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--fit-samples", type=int, default=20000)
    args = ap.parse_args()

    rows = load_manifest(args.limit)
    texts = [r["text"] for r in rows]
    N = len(texts)
    print(f"loaded {N} units", flush=True)

    reader = GGUFReader(SMOLLM)
    toks = [x.decode("utf-8", errors="ignore") if isinstance(x,(bytes,bytearray)) else str(x)
            for x in reader.fields["tokenizer.ggml.tokens"].contents()]
    tok = GreedyTokenizer(toks)
    tensors = {t.name:t for t in reader.tensors}
    print("dequantizing token_embd...", flush=True)
    t0=time.perf_counter()
    table = gguf_dequant(tensors["token_embd.weight"].data, tensors["token_embd.weight"].tensor_type).astype(np.float32)
    print(f"table {table.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    # deterministic split
    perm = np.random.default_rng(0).permutation(N)
    fit_n = min(args.fit_samples, int(N*0.7))
    fit_idx = np.sort(perm[:fit_n])
    eval_idx = np.sort(perm[fit_n:int(N*0.85)])
    test_idx = np.sort(perm[int(N*0.85):])

    # pass 1: extract fit vectors for PCA
    print("extracting fit vectors...", flush=True)
    fit_vecs = np.zeros((len(fit_idx), table.shape[1]), dtype=np.float32)
    fit_set = {int(i):p for p,i in enumerate(fit_idx)}
    for start in range(0, N, args.batch):
        end = min(N, start+args.batch)
        for i in range(start, end):
            if i in fit_set:
                ids = tok.encode(texts[i])
                fit_vecs[fit_set[i]] = mean_pool_rows(table, ids)
        if start % (args.batch*20) == 0:
            print(f"  fit scan {end}/{N}", flush=True)
    print("fitting PCA...", flush=True)
    pca = PCAProjector.fit(fit_vecs)
    del fit_vecs

    # pass 2: project all in chunks and save compressed
    print("projecting all units...", flush=True)
    proj = np.zeros((N, args.pca_dim), dtype=np.float16)
    for start in range(0, N, args.batch):
        end = min(N, start+args.batch)
        batch = np.zeros((end-start, table.shape[1]), dtype=np.float32)
        for j,i in enumerate(range(start,end)):
            ids = tok.encode(texts[i])
            batch[j] = mean_pool_rows(table, ids)
        proj[start:end] = pca.transform(batch, args.pca_dim).astype(np.float16)
        if start % (args.batch*20) == 0:
            print(f"  projected {end}/{N}", flush=True)
    del table

    # evaluate on eval split
    eval_vecs = proj[eval_idx].astype(np.float32)
    # recon/cosine not directly available without original; compute nn/purity on projected
    # we can do a quick self-consistency check using a subset
    # save
    meta_out = {
        "source_model": SMOLLM,
        "architecture": "llama",
        "model_name": "Smollm2 360M 8k Lc100K Mix1 Ep2",
        "hidden_dim": 960,
        "n_blocks": 32,
        "vocab": 49152,
        "tokenizer": "gpt2/smollm",
        "n_units": N,
        "pca_dim": args.pca_dim,
        "fit_n": int(len(fit_idx)),
        "eval_n": int(len(eval_idx)),
        "test_n": int(len(test_idx)),
        "pca_fit_split": "first 20000 of deterministic permute seed 0 (capped at 70%)",
        "extraction": "static mean-pool of token_embd rows over greedy tokenizer (no transformer forward pass)",
        "runtime_rule": "no model load at runtime; use this map only",
    }
    np.savez_compressed(os.path.join(OUT, "smollm_v2_map.npz"),
             texts=np.array(texts),
             categories=np.array([r["category"] for r in rows]),
             subtypes=np.array([r["subtype"] for r in rows]),
             langs=np.array([r["lang"] for r in rows]),
             vectors=proj,
             mean=pca.mean.astype(np.float32),
             components=pca.components[:,:max(args.pca_dim,256)].astype(np.float32),
             explained=pca.explained_variance_ratio[:max(args.pca_dim,256)].astype(np.float64),
             fit_idx=fit_idx.astype(np.int32),
             eval_idx=eval_idx.astype(np.int32),
             test_idx=test_idx.astype(np.int32))
    json.dump(meta_out, open(os.path.join(OUT, "smollm_v2_map_config.json"), "w", encoding="utf-8"), indent=2)
    print("saved map", proj.shape, "to", OUT, flush=True)

    # quick eval
    from collections import Counter
    cat_counts = Counter([r["category"] for r in rows])
    print("categories:", dict(cat_counts.most_common(5)))

if __name__ == "__main__":
    main()
