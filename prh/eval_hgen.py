#!/usr/bin/env python
"""Build and evaluate PRH-based HDC text generator.
No neural LM training/fine-tuning. No external LLM during generation.
"""
from __future__ import annotations
import csv, json, os, sys, math, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "src"))

from hdcgrm.data import _CORPUS  # noqa: E402
from hgen import SharedMap, HDCTextMemory, GenConfig, l2norm  # noqa: E402

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

random.seed(0); np.random.seed(0)

sentences = [s.strip().split() for s in _CORPUS.split('.') if s.strip()]
# held-out split by sentence index (deterministic)
idxs = list(range(len(sentences)))
random.Random(0).shuffle(idxs)
cut = int(len(idxs) * 0.7)
train_sents = [sentences[i] for i in sorted(idxs[:cut])]
test_sents = [sentences[i] for i in sorted(idxs[cut:])]

# vocab from full corpus (words) + specials
vocab = ["<bos>", "<eos>", "<unk>"] + sorted({w for s in sentences for w in s})
word2id = {w:i for i,w in enumerate(vocab)}

def encode_sent(sent):
    return [word2id.get(w, word2id["<unk>"]) for w in ["<bos>"] + sent + ["<eos>"]]

train_ids = [encode_sent(s) for s in train_sents]
test_ids = [encode_sent(s) for s in test_sents]

print(f"sents total={len(sentences)} train={len(train_sents)} test={len(test_sents)} vocab={len(vocab)}")

# build shared map once (static embeddings, strongest PRH signal)
smap = SharedMap(root_dir=ROOT, prh_dir=HERE, pca_dim=128, seed=0)
# map vocab words to shared-map vectors; specials get random stable vectors
def vocab_vectors(space_name, shuffle_align=False, random_vecs=False):
    space = smap.get_space("aligned_shared" if space_name=="aligned_shared" else space_name)
    D = space.shape[1]
    out = np.zeros((len(vocab), D), dtype=np.float32)
    rng = np.random.default_rng(5)
    # specials
    for i in range(3):
        v = rng.standard_normal(D).astype(np.float32); out[i]=v/ (np.linalg.norm(v)+1e-12)
    # words
    for i, w in enumerate(vocab):
        if i < 3: continue
        if w in smap.idx:
            j = smap.idx[w]
            out[i] = space[j]
        else:
            v = rng.standard_normal(D).astype(np.float32); out[i]=v/(np.linalg.norm(v)+1e-12)
    if random_vecs:
        rng2=np.random.default_rng(99)
        out = rng2.standard_normal(out.shape).astype(np.float32)
        out = out / np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
    if shuffle_align:
        # shuffle the mapping between vocab rows and vectors (breaks alignment/meaning)
        perm = np.random.default_rng(7).permutation(len(vocab))
        out = out[perm]
    return out.astype(np.float32)


def build_model(space_name, rep_mode="hybrid", hdc_dim=10000, orders=(1,2,3), shuffle_align=False, random_vecs=False):
    vecs = vocab_vectors(space_name, shuffle_align=shuffle_align, random_vecs=random_vecs)
    cfg = GenConfig(pca_dim=smap.pca_dim, hdc_dim=hdc_dim, orders=orders, seed=1,
                    rep_mode=rep_mode, space=space_name, deterministic=True, top_k=5, temperature=0.0, max_tokens=20)
    mem = HDCTextMemory(vocab, vecs, cfg)
    mem.fit(train_ids)
    return mem, cfg


def eval_next_token(mem, cfg, test_sequences):
    # next-token prediction on test sequences (teacher-forced context)
    top1=top5=total=0
    nll_sum=0.0
    for seq in test_sequences:
        for t in range(1, len(seq)):
            ctx = seq[:t]
            target = seq[t]
            scores = mem.score_next(ctx)
            # top1/top5
            order = np.argsort(-scores)
            top1 += int(order[0] == target)
            top5 += int(target in order[:5])
            # pseudo-prob for ppl (softmax over scores)
            s = scores - scores.max()
            ex = np.exp(s); p = ex/ex.sum()
            nll_sum += -math.log(max(float(p[target]), 1e-12))
            total += 1
    return {"next_token_top1": top1/max(total,1), "next_token_top5": top5/max(total,1),
            "pseudo_ppl": math.exp(nll_sum/max(total,1)), "n": total}


def eval_generation(mem, cfg, prompts, max_new=12):
    # generate from prompt and measure repetition / overlap
    reps = []
    texts = []
    for p in prompts:
        ids = encode_sent(p)
        # prompt = bos + first 2 words
        prompt = ids[:min(3, len(ids)-1)]
        out = mem.generate(prompt, cfg)
        gen = out[len(prompt):]
        texts.append(mem.decode(out))
        # repetition rate
        if len(gen) <= 1: reps.append(0.0)
        else:
            uniq = len(set(gen))
            reps.append(1.0 - uniq/len(gen))
    return {"mean_repetition_rate": float(np.mean(reps)), "samples": texts[:5]}


def eval_sequence_retrieval(mem, test_sequences):
    # can memory prefer the true continuation context? exact next after seen bigram
    hits=total=0
    for seq in test_sequences:
        for t in range(2, len(seq)):
            ctx = seq[:t]; target=seq[t]
            scores = mem.score_next(ctx)
            total += 1
            hits += int(np.argmax(scores)==target)
    return {"seq_next_top1": hits/max(total,1), "n": total}


# prompts for generation (from train/test)
prompts = [s[:2] for s in test_sents[:6]] + [s[:2] for s in train_sents[:2]]

results = []
gen_samples = {}

def run_case(name, space_name, rep_mode="hybrid", shuffle_align=False, random_vecs=False, orders=(1,2,3)):
    mem, cfg = build_model(space_name, rep_mode=rep_mode, shuffle_align=shuffle_align, random_vecs=random_vecs, orders=orders)
    nt = eval_next_token(mem, cfg, test_ids)
    sr = eval_sequence_retrieval(mem, test_ids)
    gen = eval_generation(mem, cfg, prompts)
    row = {"name": name, "space": space_name, "rep_mode": rep_mode, "shuffle_align": shuffle_align,
           "random_vecs": random_vecs, "orders": str(orders), **nt, **{k:v for k,v in sr.items() if k!='n'}}
    results.append(row)
    gen_samples[name] = gen["samples"]
    print(f"{name:<40} top1={nt['next_token_top1']:.3f} top5={nt['next_token_top5']:.3f} ppl={nt['pseudo_ppl']:.2f} rep={gen['mean_repetition_rate']:.3f}")
    return row

print("\n=== Baselines / ablations ===")
run_case("A_prh_aligned_hybrid", "aligned_shared", rep_mode="hybrid")
run_case("B_prh_aligned_continuous", "aligned_shared", rep_mode="continuous")
run_case("C_prh_aligned_bipolar", "aligned_shared", rep_mode="bipolar")
run_case("D_minicpm_only_static", "minicpm", rep_mode="hybrid")
run_case("E_smollm_only_static", "smollm", rep_mode="hybrid")
run_case("F_unaligned_concat", "unaligned_concat", rep_mode="hybrid")
run_case("G_random_vectors", "aligned_shared", rep_mode="hybrid", random_vecs=True)
run_case("H_shuffled_alignment", "aligned_shared", rep_mode="hybrid", shuffle_align=True)
run_case("I_no_hdc_continuous_only", "aligned_shared", rep_mode="continuous")
# order ablation
run_case("J_order1_only", "aligned_shared", rep_mode="hybrid", orders=(1,))
run_case("K_order12", "aligned_shared", rep_mode="hybrid", orders=(1,2))

# save
csv_path = os.path.join(OUT, "hgen_results.csv")
keys = sorted({k for r in results for k in r.keys()})
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(results)
json.dump({"results": results, "samples": gen_samples, "config": smap.config_dict(),
           "corpus": {"n_sentences": len(sentences), "train": len(train_sents), "test": len(test_sents), "vocab": len(vocab)},
           "note": "HDC sequence memory (additive binding/bundling) over frozen PRH-aligned static embeddings. No neural LM training. No model used for generation."},
          open(os.path.join(OUT,"hgen_results.json"),"w",encoding="utf-8"), indent=2)
print("\nsaved", csv_path)
print("sample generations (PRH aligned hybrid):")
for s in gen_samples.get("A_prh_aligned_hybrid", [])[:5]:
    print(" ", s)
