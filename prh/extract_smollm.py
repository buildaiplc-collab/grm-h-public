#!/usr/bin/env python
"""Extract SmolLM2-360M static+contextual embeddings for the shared PRH dataset.
Uses the exact same 325 text units as the MiniCPM extraction (by reading metadata).
No training/fine-tuning."""
from __future__ import annotations
import json, os, sys, time, urllib.request
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize as gguf_dequant

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from transfer_lib import GreedyTokenizer, mean_pool_rows  # noqa: E402

SMOLLM = r"C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf"
META = os.path.join(ROOT, "data", "extraction_metadata.json")
OUT = os.path.join(HERE, "data")


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(META, encoding="utf-8"))
    units = meta["units"]
    texts = [u["text"] for u in units]
    print(f"shared units={len(texts)}", flush=True)

    reader = GGUFReader(SMOLLM)
    toks = [x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in reader.fields["tokenizer.ggml.tokens"].contents()]
    tok = GreedyTokenizer(toks)
    tensors = {t.name: t for t in reader.tensors}
    print("dequantizing smollm token_embd...", flush=True)
    t0 = time.perf_counter()
    table = gguf_dequant(tensors["token_embd.weight"].data,
                         tensors["token_embd.weight"].tensor_type).astype(np.float32)
    print(f"table {table.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    vecs = []
    smol_meta = []
    for u in units:
        ids = tok.encode(u["text"])
        vecs.append(mean_pool_rows(table, ids))
        smol_meta.append({"text": u["text"], "kind": u["kind"], "group": u["group"],
                          "token_ids": ids, "tokens": [toks[i] for i in ids]})
    vecs = np.stack(vecs).astype(np.float16)
    np.savez(os.path.join(OUT, "smollm_static.npz"), texts=np.array(texts), vectors=vecs)
    print("saved static", vecs.shape, flush=True)

    # contextual via local server
    url = os.environ.get("SMOLLM_EMBED_URL", "http://127.0.0.1:8092/v1/embeddings")
    ctx_vecs = []
    B = 25
    for i in range(0, len(texts), B):
        batch = texts[i:i + B]
        body = json.dumps({"input": batch}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.load(resp)
        embs = [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        ctx_vecs.extend(embs)
        print(f"contextual {min(i+B,len(texts))}/{len(texts)}", flush=True)
    ctx = np.asarray(ctx_vecs, dtype=np.float16)
    assert ctx.shape == (len(texts), table.shape[1])
    np.savez(os.path.join(OUT, "smollm_contextual.npz"), texts=np.array(texts), vectors=ctx)

    info = {
        "model_path": SMOLLM,
        "architecture": reader.fields["general.architecture"].contents(),
        "model_name": reader.fields["general.name"].contents(),
        "embedding_length": int(table.shape[1]),
        "n_blocks": 32,
        "vocab_size": int(table.shape[0]),
        "tokenizer_model": reader.fields["tokenizer.ggml.model"].contents(),
        "tokenizer_pre": reader.fields["tokenizer.ggml.pre"].contents(),
        "file_type": int(reader.fields["general.file_type"].contents()[0]),
        "n_units": len(texts),
        "static_method": "mean of token_embd rows over greedy-longest-match BPE tokens (approximation)",
        "contextual_method": "llama-server --embedding --pooling last; /v1/embeddings; final hidden state",
        "contextual_shape": list(ctx.shape),
        "units": smol_meta,
    }
    json.dump(info, open(os.path.join(OUT, "smollm_extraction_metadata.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
