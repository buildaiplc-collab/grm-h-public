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
MATH_RE=re.compile(r"^[+\-*/=()]$")

BAD_SUFFIXES=('ed','ing','er','ly','ed','ing') # used only for suspicious synthetic-like forms
# small stoplist of weird forms seen
BAD_WORDS=set(['addly','gravityed','comeed','stoped','gravitying','womaner','musicing','harmonyer','remembers','hears','energyed','geted','tryer','truther','problemed'])

def good_token(w):
    if w in BAD_WORDS: return False
    if NUM_RE.match(w) or MATH_RE.match(w): return True
    if not WORD_RE.match(w): return False
    wl=w.lower()
    # filter obvious synthetic junk like "musiced", "atomed" etc.
    if wl.endswith('ed') and len(wl)>4 and wl[:-2]+'e' not in COMMON and wl[:-2] not in COMMON and wl not in COMMON:
        # allow common ed words
        pass
    if wl.endswith('ing') and len(wl)>5 and wl[:-3] not in COMMON and (wl[:-3]+'e') not in COMMON and wl not in COMMON:
        pass
    return True

COMMON=set("""
the a an and or but if then so to of in on at by for with from into over under after before is are was were be been being
i you he she it we they me him her us them my your his her its our their this that these those
hello hi thanks thank please yes no not can could would should will do does did have has had make made get got go went come came see saw say said know knew think thought feel feels felt help helps helped need needs needed want wants wanted like likes liked love loves loved
cat dog man woman child boy girl people friend house home room door road river town school lab book ball red blue green
sat ran walked played opened fixed built carried remembered found watched heard felt happy sad today yesterday tomorrow morning night later now
what where when who why how help me need want like love
plus minus times divided equals add subtract multiply divide
one two three four five six seven eight nine ten zero
cell battery match night prison engineer weather music soccer lab
""".split())

COMMON_ED={'opened','played','fixed','carried','remembered','called','used','looked','asked','wanted','needed','helped','walked','watched','liked','loved','moved','turned','started'}
COMMON_ING={'morning','being','going','doing','making','having','getting','coming','seeing','saying','knowing','thinking','playing','running','watching','feeling'}

SAFE_EXTRA=set("""about after again air also always animal answer around away back because big bird body book boy build
call car change city close cold day did different down earth end even every eye face far father find fire first food form found
give good great hand hard head hear help high home hot keep kind land large last late learn leave left let life light line little
live long look low made man many may mean men more mother move much must name near need never new night old only open other
over own part people place play point put read right room same say school sea second see seem sentence set should show side
small something sound still study such take tell than thing think three through time too tree try turn under up use very walk
want water way well went where which while white why work world year young yes no""".split())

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
    # drop unknown plurals/odd forms
    if w.endswith('s') and w[:-1] not in COMMON and w[:-1] not in SAFE_EXTRA: return None
    # allow only conservative unknowns
    return None

def toks(s):
    raw=re.findall(r"[A-Za-z0-9']+|[+\-*/=()]", s.lower())
    out=[]
    for t in raw:
        c=clean_token(t)
        if c: out.append(c)
    return out

# Load contextual 10k Platonic map
map_path=os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz')
d=np.load(map_path,allow_pickle=True)
texts=[str(x) for x in d['texts']]; cats=[str(x) for x in d['categories']]
V=l2(d['vectors'].astype(np.float32)); D=V.shape[1]

# word vectors from map
word_vec={}
for i,t in enumerate(texts):
    for w in toks(t): word_vec.setdefault(w,[]).append(i)
for w,ids in list(word_vec.items()): word_vec[w]=l2(np.mean(V[ids[:20]],axis=0))
vocab=list(word_vec.keys()); Wmat=np.stack([word_vec[w] for w in vocab]) if vocab else np.zeros((1,D),dtype=np.float32)
print('vocab_clean=',len(vocab))

# transitions (cleaned)
uni,bi,tri={},{},{}; math_bi,math_tri={},{}; chat_bi,chat_tri={},{}
count=0
for t,c in zip(texts,cats):
    ws=toks(t)
    if len(ws)<2: continue
    count+=1
    is_math = (c=='reasoning') or any(x in ws for x in ['plus','minus','equals','times','divided'])
    for i,w in enumerate(ws):
        uni[w]=uni.get(w,0)+1
        if i>=1:
            bi.setdefault(ws[i-1],{}); bi[ws[i-1]][w]=bi[ws[i-1]].get(w,0)+1
            if is_math: math_bi.setdefault(ws[i-1],{}); math_bi[ws[i-1]][w]=math_bi[ws[i-1]].get(w,0)+1
            else: chat_bi.setdefault(ws[i-1],{}); chat_bi[ws[i-1]][w]=chat_bi[ws[i-1]].get(w,0)+1
        if i>=2:
            k=(ws[i-2],ws[i-1]); tri.setdefault(k,{}); tri[k][w]=tri[k].get(w,0)+1
            if is_math: math_tri.setdefault(k,{}); math_tri[k][w]=math_tri[k].get(w,0)+1
            else: chat_tri.setdefault(k,{}); chat_tri[k][w]=chat_tri[k].get(w,0)+1
print('clean corpus lines=',count,'uni=',len(uni),'bi=',len(bi),'tri=',len(tri))

# HDC
rng=np.random.default_rng(123)
HD=2048
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
word_hv={w:to_hv(word_vec[w]) for w in vocab}
role_prev=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_prev2=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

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

def generate(prompt,max_new=12):
    ws=[w for w in toks(prompt)] or ['hello']
    # direct math answer when simple
    ans=solve_simple_math(ws)
    if ans is not None and is_math_prompt(ws):
        # keep it as a natural answer but grounded
        expr=' '.join(ws)
        if 'equals' in ws:
            # replace/append answer
            base=[w for w in ws if w!='equals']
            return ' '.join(base + ['equals', str(ans)])
        return expr + ' equals ' + str(ans)
    math_mode=is_math_prompt(ws)
    grm.reset_context(); nlm.reset()
    for w in ws:
        v=enc_word(w); m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    out=list(ws)
    for _ in range(max_new):
        ctx=l2(np.mean([enc_word(w) for w in out[-6:]],axis=0))
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(ctx, relation_vec=l2(rel), steps=4)
        thought=nlm.state_vector()
        q=l2(0.45*ctx+0.30*thought+0.25*l2(rel))
        ctx_hv=bundle([bind(hv_word(out[-1]), role_prev)] + ([bind(hv_word(out[-2]), role_prev2)] if len(out)>=2 else []))
        cand={}
        use_tri = math_tri if math_mode else tri
        use_bi = math_bi if math_mode else bi
        if len(out)>=2: cand.update(use_tri.get((out[-2],out[-1]),{}))
        if len(out)>=1:
            for w,c in use_bi.get(out[-1],{}).items(): cand[w]=cand.get(w,0)+0.7*c
        # fallback to general
        if len(cand)<8:
            if len(out)>=2: 
                for w,c in tri.get((out[-2],out[-1]),{}).items(): cand[w]=cand.get(w,0)+0.4*c
            if len(out)>=1:
                for w,c in bi.get(out[-1],{}).items(): cand[w]=cand.get(w,0)+0.3*c
        if len(cand)<8:
            sims=Wmat@q
            for ii in np.argsort(-sims)[:40]:
                w=vocab[int(ii)]; cand[w]=cand.get(w,0)+0.10
        # clean candidates
        cand={w:sc for w,sc in cand.items() if clean_token(w) is not None}
        if not cand: cand={'the':1.0}
        cand_words=list(cand.keys()); trans=np.array([cand[w] for w in cand_words],dtype=np.float32)
        cvec=np.stack([enc_word(w) for w in cand_words])
        ctm_s=cvec@l2(thought)
        tm,_=grm.matrices_from_vector(thought); tm=tm[0] if tm else grm.ctxA
        grm_s=np.array([0.6*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], grm.ctxB)+0.4*mat_sim(grm.matrices_from_vector(enc_word(w))[0][0], tm) for w in cand_words],dtype=np.float32)
        hdc_s=np.array([hsim(hv_word(w), ctx_hv) for w in cand_words],dtype=np.float32)
        def nz(x): x=np.asarray(x,dtype=np.float32); return (x-x.min())/(x.max()-x.min()+1e-9)
        score = 0.42*nz(trans) + 0.25*nz(hdc_s) + 0.20*nz(grm_s) + 0.13*nz(ctm_s)
        last=out[-1]; recent=set(out[-8:])
        for j,w in enumerate(cand_words):
            if w==last: score[j]-=2.0
            if w in recent: score[j]-=0.6
            if len(out)>=2 and w==out[-2]: score[j]-=0.8
            if len(w)<=1 and not w.isdigit() and w not in ('=','+','-','*','/'): score[j]-=0.5
        if len(out)>=2:
            bad={(out[k],out[k+1]) for k in range(len(out)-1)}
            for j,w in enumerate(cand_words):
                if (last,w) in bad: score[j]-=1.2
        nxt=cand_words[int(np.argmax(score))]
        out.append(nxt)
        v=enc_word(nxt); m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
    return ' '.join(out)

prompts=[
    'hello how are you',
    'can you help me',
    'i feel happy today',
    'what is 2 plus 2',
    '9 minus 4 equals',
    '5 plus 7 equals',
    'the cat sat on',
    'the dog ran to',
]
for p in prompts:
    print('PROMPT:',p)
    print(' ->',generate(p,max_new=12))
    print()
