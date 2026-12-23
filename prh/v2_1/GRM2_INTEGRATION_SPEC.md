# GRM-2 Integration Specification (Preparation)

**Status:** interface proposal based on PRH-HDC v2/v2.1 artifacts. No GRM-2 repository was available/inspected; concrete adapter changes must be reviewed against actual GRM-2 code before merge.

## 1. Shared representation (foundation)
All components consume the same SmolLM-derived shared vector map.

- Artifact: `smollm_v2_map.npz` (+ config JSON)
- Fields: `texts`, `categories`, `subtypes`, `langs`, `vectors` (N x D float16), `mean`, `components`, `explained`, `fit_idx/eval_idx/test_idx`
- Config: source model, dim, fit split, extraction method, runtime rule
- Runtime rule: no model load, no transformer inference, no training.

### Interface (RepresentationCore)
```python
encode(text:str) -> np.ndarray[D]        # shared continuous vector (source of truth)
nearest(query, topk=5) -> [(text,score)]
similarity(a,b) -> float
compose(texts, weights=None) -> np.ndarray[D]
info() -> dict
```
Invariants: deterministic for known texts; unknown-text fallback is explicit/deterministic hash; all downstream modules receive vectors from this interface.

## 2. HDC memory interface
```python
project(cont_vec) -> bipolar[H]           # fixed RP, seeded
bind(a,b) / bundle(vecs) / permute(v,k)
encode_token(cont_vec, position=None) -> hv
encode_sequence(cont_vecs) -> hv
cleanup(query_hv, codebook_hv, topk) -> [(idx,score)]
```
Memory implementations: bundled trace, normalized bundled, partitioned (recommended by capacity tests), table-cleanup baseline.

## 3. GRM-1 / matrix interface
```python
decompose_16bit(value)->r[4] ; decompose_32bit(value)->(r1,r2,hi,lo)
matrix_from_32bit(value)->(M4x4,r1,r2,hi,lo)
vector_to_blocks(vec,n_blocks=8)->[uint32]   # derived from shared vector; source preserved
matrices_from_vector(vec)->([M...], [blocks])
update_context(M) -> (ctxA,ctxB)              # decay configurable
register(text,matrix,meta)->nid
retrieve_by_matrix(M,topk)->[(score,nid,text)]
```
Contract: original shared vector remains source of truth; GRM matrices are derived representations for context/NID association.

## 4. Grassmann attention interface
```python
GrassmannCore(basis_dim,max_grade).from_vector(v)->mv
wedge(a,b), inner(a,b), grade_slice(x,grade)
GrassmannAttention.score(q_vec,k_vec)->float
attend(query_vec,key_vecs,value_vecs,topk)->{weights,output,ranking}
```
Config: basis_dim<=24, max_grade<=2 default, grade weights configurable (not learned).

## 5. Unified runtime interface
```python
UnifiedRuntime(map_dir)
.observe(text) / .get_context(query)
.remember(key,value) / .recall(key)
.store_episode(items) / .recall_episode(cue)
.store_relation(s,r,o) / .query_relation(...)
.observe_sequence(tokens) / .predict_next(context)
.generate(prompt,max_new)
.status() -> {runtime_model_loaded:false,...}
```

## 6. Resource/CPU requirements
- Runtime: CPU-only, no GPU/model. RAM dominated by map vectors (100k x 128 float16 ~25MB) + HDC working vectors (10k dim float32 = 40KB each). Avoid precomputing full 100k x 10k HDC codebook (would be ~4GB).
- Offline extraction (static): needs SmolLM GGUF token table dequant once (~188MB RAM peak).
- Disk: v2 map ~26MB compressed; dataset manifest ~15MB.

## 7. Integration boundary / adapter example
```python
from v2.representation_core import RepresentationCore
from v2.unified_runtime import UnifiedRuntime

rt = UnifiedRuntime(map_dir="prh/v2/map")  # model-free
# GRM-2 adapter (proposed)
def grm2_encode(text): return rt.encode(text)              # shared vector
def grm2_context(text): rt.observe(text); return rt.grm.ctxA, rt.grm.ctxB
def grm2_recall(key): return rt.recall(key)
def grm2_predict(ctx): return rt.predict_next(ctx)
```

## 8. Known incompatibilities / assumptions
- GRM-2 actual interfaces unknown; this is an adapter proposal only.
- 100k map is static-embedding based; contextual map subset not completed.
- Sequence generation quality is weak (prototype).
- HDC superposed bundling degrades at scale; partitioned memory preferred (see memory_capacity results).
- Grassmann benefit not proven beyond algebraic correctness/small ablations.
- No learned weights; all "improvements" must be deterministic/configured.