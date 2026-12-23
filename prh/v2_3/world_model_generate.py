import json,os,sys,hashlib,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V22=os.path.join(PRH,'v2_2')
for p in (V2,V22,HERE): sys.path.insert(0,p)
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def mat_sim(A,B):
    a=A.ravel(); b=B.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
WORD_RE=re.compile(r"^[a-zA-Z']{2,20}$")
NUM_RE=re.compile(r"^[0-9]+$")
BAD_WORDS=set(['addly','gravityed','comeed','stoped','gravitying','womaner','musicing','harmonyer','remembers','hears','energyed','geted','tryer','truther','problemed'])
COMMON=set("""the a an and or but if then so to of in on at by for with from into over under after before is are was were be been being
i you he she it we they me him her us them my your his her its our their this that these those
hello hi hey thanks thank please yes no not can could would should will do does did have has had make made get got go went come came see saw say said know knew think thought feel feels felt help helps helped need needs needed want wants wanted like likes liked love loves loved
cat dog man woman child boy girl people friend house home room door road river town school lab book ball red blue green
sat ran walked played opened fixed built carried remembered found watched heard felt happy sad today yesterday tomorrow morning night later now
what where when who why how help me need want like love good fine okay great sure tell ask answer question
plus minus times divided equals add subtract multiply divide
one two three four five six seven eight nine ten zero""".split())
COMMON_ED={'opened','played','fixed','carried','remembered','called','used','looked','asked','wanted','needed','helped','walked','watched','liked','loved','moved','turned','started'}
COMMON_ING={'morning','being','going','doing','making','having','getting','coming','seeing','saying','knowing','thinking','playing','running','watching','feeling'}
SAFE_EXTRA=set("""about after again air also always animal answer around away back because big bird body book boy build
call car change city close cold day did different down earth end even every eye face far father find fire first food form found
give good great hand hard head hear help high home hot keep kind land large last late learn leave left let life light line little
live long look low made man many may mean men more mother move much must name near need never new night old only open other
over own part people place play point put read right room same say school sea second see seem sentence set should show side
small something sound still study such take tell than thing think three through time too tree try turn under up use very walk
want water way well went where which while white why work world year young yes no cell battery match prison engineer weather music soccer""".split())

def clean_token(w):
    w=w.strip().lower()
    if w in BAD_WORDS: return None
    if NUM_RE.match(w): return w
    if w in ('+','-','*','/','=','(',')'): return w
    if w in ('i','a'): return w
    if not WORD_RE.match(w): return None
    if len(w)<=1: return None
    if w in COMMON or w in SAFE_EXTRA: return w
    if w.endswith('ed') and w not in COMMON_ED: return None
    if w.endswith('ing') and w not in COMMON_ING: return None
    if w.endswith('er') or w.endswith('ly'): return None
    if w.endswith('s') and w[:-1] not in COMMON and w[:-1] not in SAFE_EXTRA: return None
    return None

def toks(s):
    raw=re.findall(r"[A-Za-z0-9']+|[+\-*/=()]", s.lower())
    out=[]
    for t in raw:
        c=clean_token(t)
        if c: out.append(c)
    return out

# Platonic 10k contextual map
d=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
texts=[str(x) for x in d['texts']]; cats=[str(x) for x in d['categories']]
V=l2(d['vectors'].astype(np.float32)); D=V.shape[1]

word_vec={}
for i,t in enumerate(texts):
    for w in toks(t): word_vec.setdefault(w,[]).append(i)
for w,ids in list(word_vec.items()): word_vec[w]=l2(np.mean(V[ids[:20]],axis=0))
vocab=list(word_vec.keys()); Wmat=np.stack([word_vec[w] for w in vocab]) if vocab else np.zeros((1,D),dtype=np.float32)
print('vocab=',len(vocab))

# transitions
uni,bi,tri={},{},{}; count=0
for t,c in zip(texts,cats):
    ws=toks(t)
    if len(ws)<2: continue
    count+=1
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1: bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
        if i>=2:
            k=(ws[i-2],ws[i-1]); tri.setdefault(k,{}); tri[k][w]=tri[k].get(w,0)+1
print('transitions lines=',count,'uni=',len(uni),'bi=',len(bi),'tri=',len(tri))

# HDC
rng=np.random.default_rng(123); HD=4096
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
word_hv={w:to_hv(word_vec[w]) for w in vocab}
role_prev=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_prev2=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)

def enc_word(w):
    if w in word_vec: return word_vec[w].copy()
    h=hashlib.sha256(w.encode()).digest(); return l2(np.random.default_rng(int.from_bytes(h[:8],'little')).standard_normal(D).astype(np.float32))
def hv_word(w): return word_hv[w] if w in word_hv else to_hv(enc_word(w))

def is_math_prompt(ws):
    return any(w in ('plus','minus','times','divided','equals') for w in ws) or any(w.isdigit() for w in ws)
def solve_simple_math(ws):
    nums=[int(w) for w in ws if w.isdigit()]
    ops=[w for w in ws if w in ('plus','minus','times','divided')]
    if len(nums)>=2 and len(ops)>=1:
        a,b=nums[0],nums[1]; op=ops[0]
        if op=='plus': return a+b
        if op=='minus': return a-b
        if op=='times': return a*b
        if op=='divided' and b!=0: return a//b
    return None

class WorldModelGenerator:
    def __init__(self):
        self.grm=GRM1Core(decay_a=0.5,decay_b=0.85)
        self.nlm=TemporalNLM(dim=D,n_units=32,history=6)
    def reset(self): self.grm.reset_context(); self.nlm.reset()

    def predict_next_embedding(self, out_words):
        # world-model state = GRM context + CTM thought over recent context
        ctx=l2(np.mean([enc_word(w) for w in out_words[-6:]],axis=0))
        rel=np.zeros(D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        self.nlm.run(ctx, relation_vec=l2(rel), steps=6)
        thought=self.nlm.state_vector()
        # predict next embedding as blend of thought + GRM relation + context
        pred=l2(0.45*thought + 0.30*ctx + 0.25*l2(rel))
        return pred, ctx

    def hdc_cleanup(self, pred_emb, out_words, cand_words):
        ctx_hv=bundle([bind(hv_word(out_words[-1]), role_prev)] + ([bind(hv_word(out_words[-2]), role_prev2)] if len(out_words)>=2 else []))
        tm,_=self.grm.matrices_from_vector(pred_emb); tm=tm[0] if tm else self.grm.ctxA
        seen=set(out_words[-10:])
        last=out_words[-1]
        prev2=out_words[-2] if len(out_words)>=2 else None
        bad_bigrams={(out_words[k],out_words[k+1]) for k in range(len(out_words)-1)}
        scored=[]
        for w in cand_words:
            ev=enc_word(w)
            emb_s=float(np.dot(ev, pred_emb))
            hdc_s=hsim(hv_word(w), ctx_hv)
            m,_=self.grm.matrices_from_vector(ev)
            grm_s=0.6*mat_sim(m[0], self.grm.ctxB)+0.4*mat_sim(m[0], tm)
            trans=0.0
            if len(out_words)>=2: trans += tri.get((out_words[-2],out_words[-1]),{}).get(w,0)*1.0
            if len(out_words)>=1: trans += bi.get(out_words[-1],{}).get(w,0)*0.7
            score=0.35*emb_s + 0.20*hdc_s + 0.15*grm_s + 0.30*trans
            if w==last: score -= 3.0
            if w in seen: score -= 1.2
            if prev2==w: score -= 1.0
            if (last,w) in bad_bigrams: score -= 2.0
            if len(out_words)>=3 and (out_words[-2],out_words[-1],w) in {(out_words[k],out_words[k+1],out_words[k+2]) for k in range(len(out_words)-2)}: score -= 2.5
            if len(w)<=1 and not w.isdigit(): score -= 0.5
            scored.append((score,w))
        scored.sort(reverse=True)
        for score,w in scored:
            if w==last: continue
            if (last,w) in bad_bigrams and len(scored)>1: continue
            return w, score
        return scored[0][1], scored[0][0]

    def generate(self, prompt, max_new=10):
        ws=[w for w in toks(prompt)] or ['hello']
        self.reset()
        for w in ws:
            v=enc_word(w); m,_=self.grm.matrices_from_vector(v)
            if m: self.grm.update_context(m[0])
        out=list(ws)
        for _ in range(max_new):
            pred_emb, ctx = self.predict_next_embedding(out)
            # candidate set: transition candidates + nearest by predicted embedding
            cand={}
            if len(out)>=2: cand.update(tri.get((out[-2],out[-1]),{}))
            if len(out)>=1:
                for w,c in bi.get(out[-1],{}).items(): cand[w]=cand.get(w,0)+0.7*c
            sims=Wmat @ pred_emb
            for ii in np.argsort(-sims)[:60]:
                w=vocab[int(ii)]; cand[w]=cand.get(w,0)+0.1
            cand_words=[w for w in cand.keys() if clean_token(w) is not None]
            if not cand_words: cand_words=vocab[:50]
            nxt,_=self.hdc_cleanup(pred_emb, out, cand_words)
            if nxt is None: break
            out.append(nxt)
            v=enc_word(nxt); m,_=self.grm.matrices_from_vector(v)
            if m: self.grm.update_context(m[0])
        return ' '.join(out)

g=WorldModelGenerator()
for p in ['the cat found the red ball','the engineer remembered','hello how are you','what is 2 plus 2','9 minus 4 equals','the dog saw the bird']:
    print(p,'->',g.generate(p,max_new=10))
