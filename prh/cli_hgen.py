#!/usr/bin/env python
"""CLI for PRH-based HDC text generator.
Usage:
  python cli_hgen.py --prompt "the cat" --max-tokens 20
  python cli_hgen.py   (interactive)
"""
from __future__ import annotations
import argparse, os, sys, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "src"))

from hdcgrm.data import _CORPUS  # noqa: E402
from hgen import SharedMap, HDCTextMemory, GenConfig  # noqa: E402


def build_default():
    sentences = [s.strip().split() for s in _CORPUS.split('.') if s.strip()]
    vocab = ["<bos>", "<eos>", "<unk>"] + sorted({w for s in sentences for w in s})
    word2id = {w:i for i,w in enumerate(vocab)}
    smap = SharedMap(root_dir=ROOT, prh_dir=HERE, pca_dim=128, seed=0)
    # build aligned shared vectors
    space = smap.get_space("aligned_shared")
    import numpy as np
    D = space.shape[1]
    out = np.zeros((len(vocab), D), dtype=np.float32)
    rng = np.random.default_rng(5)
    for i in range(3):
        v=rng.standard_normal(D).astype(np.float32); out[i]=v/(np.linalg.norm(v)+1e-12)
    for i,w in enumerate(vocab):
        if i<3: continue
        if w in smap.idx: out[i]=space[smap.idx[w]]
        else:
            v=rng.standard_normal(D).astype(np.float32); out[i]=v/(np.linalg.norm(v)+1e-12)
    def enc(sent):
        return [word2id.get(w,word2id['<unk>']) for w in ['<bos>']+sent+['<eos>']]
    train_ids=[enc(s) for s in sentences]
    cfg = GenConfig(pca_dim=128, hdc_dim=10000, orders=(1,2,3), seed=1,
                    rep_mode='hybrid', space='aligned_shared', deterministic=False,
                    top_k=8, temperature=0.7, repetition_penalty=1.15, max_tokens=20)
    mem = HDCTextMemory(vocab, out, cfg)
    mem.fit(train_ids)
    return mem, cfg, word2id


def encode_prompt(text, word2id):
    words = text.strip().lower().split()
    ids = [word2id.get('<bos>')]
    for w in words:
        ids.append(word2id.get(w, word2id.get('<unk>')))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', type=str, default=None)
    ap.add_argument('--max-tokens', type=int, default=20)
    ap.add_argument('--top-k', type=int, default=8)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--repetition-penalty', type=float, default=1.15)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    mem, cfg, word2id = build_default()
    cfg.max_tokens=args.max_tokens; cfg.top_k=args.top_k; cfg.temperature=args.temperature
    cfg.repetition_penalty=args.repetition_penalty; cfg.deterministic=args.deterministic
    def run(prompt):
        ids = encode_prompt(prompt, word2id)
        out = mem.generate(ids, cfg)
        print(mem.decode(out))
    if args.prompt:
        run(args.prompt)
    else:
        print('PRH-HDC generator (empty line to quit). Vocab is small corpus.')
        while True:
            try:
                p = input('> ').strip()
            except EOFError:
                break
            if not p: break
            run(p)

if __name__ == '__main__':
    main()
