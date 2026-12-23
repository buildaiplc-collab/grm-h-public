import json,os,sys,random,re,time
import numpy as np
from llama_cpp import Llama
from gguf import GGUFReader

HERE=os.path.dirname(os.path.abspath(__file__))
MODEL=r'C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf'
OUT=os.path.join(HERE,'static_transition_experience')
os.makedirs(OUT,exist_ok=True)
CKPT=os.path.join(OUT,'ckpt.npz')

reader=GGUFReader(MODEL)
emb=None
for t in reader.tensors:
    if t.name=='token_embd.weight':
        emb=t; break
from gguf.quants import dequantize
E=dequantize(emb.data, emb.tensor_type).astype(np.float32)
print('emb',E.shape, flush=True)

sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
mean=sd['mean'].astype(np.float32); comp=sd['components'].astype(np.float32)
D=comp.shape[0]
def proj(v): return ((v.astype(np.float32)-mean)@comp.T).astype(np.float32)
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-9)

ll=Llama(model_path=MODEL, n_ctx=256, n_threads=4, logits_all=False, verbose=False)
print('model loaded', flush=True)

prompts=[]
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
for line in open(qa,'r',encoding='utf-8'):
    o=json.loads(line); prompts.append(o.get('text',''))
seed=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
for t in seed['texts']: prompts.append(str(t))
base=["hello","hi","how are you","what is your name","what can you do","i feel sad","i feel happy","thank you","bye",
"what is 2 plus 2","what is 3 plus 5","what is 10 minus 4","what is 6 times 7","what is 9 divided by 3",
"the cat sat on","the dog ran to","once upon a time","in the morning","i want to","can you help me",
"where is my book","tell me about","why is the sky","how do i make","explain why","what does","when did",
"my friend said","the weather is","i think that","please tell me","do you know"]
for a in base:
    prompts.append(a)
    for b in [" today"," please"," now","?"," because"," and"," in the"," with my"]:
        prompts.append(a+b)
seen=set(); up=[]
for p in prompts:
    p=str(p).strip()
    if not p or p in seen: continue
    seen.add(p); up.append(p)
prompts=up
random.seed(0); random.shuffle(prompts)
prompts=prompts[:800]
print('prompts',len(prompts), flush=True)

ctx_vecs=[]; next_ids=[]; next_vecs=[]; ctx_text=[]; next_text=[]
start=0
max_pairs=2000
topk=5
t0=time.time()
for pi in range(start,len(prompts)):
    if len(ctx_vecs)>=max_pairs: break
    p=prompts[pi]
    try:
        toks=ll.tokenize(p.encode('utf-8'), add_bos=True)
    except Exception:
        continue
    if len(toks)<2: continue
    limit=min(len(toks), 64)
    try:
        ll.reset()
        ll.eval(toks[:limit])
        scores = np.array(ll.scores[-1], dtype=np.float32)
        # filter special/empty tokens
        order=np.argsort(-scores)
        picked=[]
        for nid in order:
            nid=int(nid)
            if nid<3 or nid>=E.shape[0]: continue
            try:
                raw=ll.detokenize([nid])
                nt = raw.decode('utf-8',errors='ignore')
            except Exception:
                continue
            if not nt or nt.strip()=='':
                continue
            # skip control-like tokens
            if all(ord(c) < 32 for c in nt):
                continue
            picked.append((nid,nt))
            if len(picked)>=topk: break
        if not picked: continue
        ctx_ids=[i for i in toks[max(0,limit-6):limit] if 0<=i < E.shape[0]]
        if not ctx_ids: continue
        cv=l2(proj(np.mean(E[ctx_ids],axis=0)))
        for nid,nt in picked[:2]:
            nv=l2(proj(E[nid]))
            ctx_vecs.append(cv.astype(np.float16))
            next_ids.append(nid)
            next_vecs.append(nv.astype(np.float16))
            ctx_text.append(p[:120])
            next_text.append(nt[:32])
    except Exception:
        continue
    done=pi+1
    if done%50==0 or done==len(prompts):
        dt=time.time()-t0; rate=(done-start)/max(dt,1e-6); eta=(len(prompts)-done)/max(rate,1e-6)
        print(f'progress {done}/{len(prompts)} pairs={len(ctx_vecs)} {rate:.2f} prompts/s eta={eta/60:.1f}m', flush=True)
        np.savez_compressed(CKPT, ctx_vecs=np.stack(ctx_vecs), next_vecs=np.stack(next_vecs), next_ids=np.array(next_ids,np.int32),
            ctx_text=np.array(ctx_text), next_text=np.array(next_text), i=np.array([done]))
        if len(ctx_vecs)>=max_pairs: break

ctx_vecs=np.stack(ctx_vecs) if ctx_vecs else np.zeros((0,D),dtype=np.float16)
next_vecs=np.stack(next_vecs) if next_vecs else np.zeros((0,D),dtype=np.float16)
next_ids=np.array(next_ids,dtype=np.int32)
ctx_arr=np.array(ctx_text) if ctx_text else np.array([],dtype=object)
next_arr=np.array(next_text) if next_text else np.array([],dtype=object)
np.savez_compressed(os.path.join(OUT,'static_transition_experience.npz'),
    ctx_vecs=ctx_vecs, next_vecs=next_vecs, next_ids=next_ids,
    ctx_text=ctx_arr, next_text=next_arr,
    mean=mean, components=comp)
json.dump({'source_model':os.path.basename(MODEL),'mode':'static_embedding_only','n_pairs':int(len(ctx_vecs)),
      'note':'Offline transition experience from frozen SmolLM. Runtime must not load model. next_text stores detokenized next token.'},
      open(os.path.join(OUT,'meta.json'),'w'), indent=2)
print('saved pairs',len(ctx_vecs),'to',OUT, flush=True)
if len(next_arr)>0:
    print('sample next_text:', [str(x) for x in next_arr[:20]], flush=True)
    print('nonempty_in_first200',sum(1 for t in next_arr[:200] if str(t).strip()!=''), flush=True)
