import json, os, sys, time, re, hashlib
import numpy as np
from gguf import GGUFReader

HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

MODEL=r'C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf'
SEED_MAP=os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz')
OUT=os.path.join(HERE,'static_hdc_grm_map')
os.makedirs(OUT,exist_ok=True)

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

# 1) load 10k contextual seed (option 2 seed)
seed=np.load(SEED_MAP,allow_pickle=True)
mean=seed['mean'].astype(np.float32)          # (960,)
comp=seed['components'].astype(np.float32)     # (128,960)
seed_texts=[str(x) for x in seed['texts']]
seed_cats=[str(x) for x in seed['categories']]
seed_vecs=l2(seed['vectors'].astype(np.float32)) # (10000,128)
print('seed', seed_vecs.shape, 'mean', mean.shape, 'comp', comp.shape)

# 2) load static token embeddings from GGUF (fast, no inference)
reader=GGUFReader(MODEL)
# vocab/tokens
tokens=None
for f in reader.fields.values():
    # gguf stores tokenizer tokens as gguf tokenizer.ggml.tokens
    pass
# easier: use llama_cpp tokenizer for decode, gguf tensor for weights
from llama_cpp import Llama
ll=Llama(model_path=MODEL, vocab_only=True, verbose=False)
n_vocab=ll.n_vocab()
print('n_vocab', n_vocab)

# find embedding tensor
emb=None
for t in reader.tensors:
    if t.name=='token_embd.weight':
        emb=t.data
        break
assert emb is not None
# gguf tensor data is in quantized/raw form; easier to use llama_cpp token embedding via eval? 
# fallback: dequantize via gguf quants
try:
    from gguf.quants import dequantize
    emb_arr = dequantize(emb, t.tensor_type).astype(np.float32)
except Exception as e:
    print('dequantize failed', e, 'using llama_cpp get_token_embeddings-like fallback')
    emb_arr=None

if emb_arr is None:
    # fallback: pull embeddings via model (slow but one-time) by scoring tokens? use internal API
    # use llama_token_get_text + embed
    pass

# reshape if needed
if emb_arr is not None:
    # shape may be (n_vocab, n_embd) or flat
    if emb_arr.ndim==1:
        n_embd=len(mean)
        emb_arr=emb_arr.reshape(-1,n_embd)
    print('emb_arr', emb_arr.shape)

# 3) build static token map (filtered useful tokens)
static_texts=[]; static_vecs=[]; static_ids=[]
seen=set()
for tid in range(min(n_vocab, emb_arr.shape[0] if emb_arr is not None else n_vocab)):
    try:
        tok = ll.detokenize([tid]).decode('utf-8', errors='ignore')
    except Exception:
        continue
    t=tok.strip()
    if not t: continue
    # keep readable tokens
    if not re.fullmatch(r"[A-Za-z0-9']+|[+\-*/=().,!?]|<\|.*?\|>", t):
        # allow space-prefixed words too
        if not re.fullmatch(r"[A-Za-z0-9']+", t.lower()):
            continue
    key=t.lower()
    if key in seen: continue
    seen.add(key)
    if emb_arr is None: continue
    v=emb_arr[tid].astype(np.float32)
    # project into seed PCA space (option 2)
    z=((v-mean)@comp.T).astype(np.float32)
    static_texts.append(t)
    static_vecs.append(z)
    static_ids.append(tid)
    if len(static_texts)%5000==0:
        print('static tokens', len(static_texts), flush=True)

V=l2(np.stack(static_vecs)).astype(np.float16) if static_vecs else np.zeros((0,comp.shape[0]),dtype=np.float16)
np.savez_compressed(os.path.join(OUT,'static_token_map.npz'),
    texts=np.array(static_texts), token_ids=np.array(static_ids,dtype=np.int32), vectors=V,
    mean=mean, components=comp)
json.dump({'source_model':os.path.basename(MODEL),'n_tokens':len(static_texts),'dim':int(V.shape[1]),
           'projection':'seed_ctx10k_pca(mean/components)','note':'static token embeddings projected into 10k contextual seed space; no per-sample contextual extraction'},
          open(os.path.join(OUT,'static_token_map_config.json'),'w',encoding='utf-8'), indent=2)
print('saved static_token_map', V.shape)

# 4) runtime demo: static base + HDC/GRM context (option 1)
rng=np.random.default_rng(123)
D=V.shape[1]; HD=4096
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
V32=l2(V.astype(np.float32))
word2i={w.lower():i for i,w in enumerate(static_texts)}
word_hv={w.lower():to_hv(V32[i]) for i,w in enumerate(static_texts)}

# roles for context binding (no mix; role-bound)
role_prev=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_prev2=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_curr=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)

# transitions from seed texts (fast)
WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
bi={}; tri={}
for t in seed_texts:
    ws=toks(t)
    for i,w in enumerate(ws):
        if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2: tri.setdefault((ws[i-2],ws[i-1]),{}); tri[(ws[i-2],ws[i-1])][w]=tri[(ws[i-2],ws[i-1])].get(w,0)+1

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D)

def cleanup_hv(hv, candidates, topk=8):
    scored=[(w,hsim(hv,word_hv[w])) for w in candidates if w in word_hv]
    scored.sort(key=lambda x:-x[1])
    return scored[:topk]

def generate(prompt, max_new=12):
    ws=toks(prompt)
    if not ws: ws=['hello']
    # init GRM/CTM from prompt
    grm.reset_context(); nlm.reset()
    for w in ws[-6:]:
        if w in word2i:
            v=V32[word2i[w]]; m,_=grm.matrices_from_vector(v); 
            if m: grm.update_context(m[0]); nlm.run(v, relation_vec=grm.ctxB.astype(np.float32).ravel()[:D], steps=2)
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else ''
        prev1=out[-1]
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+2.0*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.0*c
        if not cands:
            cands={w:1.0 for w in list(word2i.keys())[:200]}
        # static base + HDC/GRM context (no mix)
        hv_parts=[]
        if prev1 in word_hv: hv_parts.append(bind(role_prev, word_hv[prev1]))
        if prev2 in word_hv: hv_parts.append(bind(role_prev2, word_hv[prev2]))
        # GRM/CTM state as context vector -> hv
        ctx_vec=nlm.state_vector().astype(np.float32)
        if np.linalg.norm(ctx_vec)>1e-6:
            hv_parts.append(bind(role_curr, to_hv(l2(ctx_vec))))
        qhv=bundle(hv_parts) if hv_parts else to_hv(np.zeros(D,dtype=np.float32))
        # score candidates by HDC context + transition
        scored=[]
        for w,tc in list(cands.items())[:300]:
            if w not in word_hv: continue
            hs=hsim(qhv, word_hv[w])
            scored.append((0.7*hs + 0.3*(tc/max(1.0,max(cands.values()))), hs, tc, w))
        scored.sort(reverse=True)
        pick=scored[0][3] if scored else prev1
        out.append(pick)
        # update GRM/CTM with picked static vector
        if pick in word2i:
            v=V32[word2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0]); nlm.run(v, relation_vec=grm.ctxB.astype(np.float32).ravel()[:D], steps=2)
        if pick in ('.','?','!'): break
    return ' '.join(out)

prompts=['hello how are you', 'what is 2 plus 2', 'the cat sat on', 'i feel happy because']
print('\n--- demo (static base + HDC/GRM context) ---')
for p in prompts:
    print('Q:',p)
    print('A:',generate(p))
    print()
