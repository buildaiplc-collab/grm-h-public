import json,os,sys,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRH=os.path.dirname(HERE); ROOT=os.path.dirname(PRH)
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(PRH,'v2')); sys.path.insert(0,os.path.join(PRH,'v2_2'))
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

# Static base (31k tokens) projected into 10k contextual seed space (option 1+2)
sd=np.load(os.path.join(HERE,'static_hdc_grm_map','static_token_map.npz'),allow_pickle=True)
stexts=[str(x).lower() for x in sd['texts']]; SV=sd['vectors'].astype(np.float32)
SV=SV/(np.linalg.norm(SV,axis=1,keepdims=True)+1e-9)
s2i={w:i for i,w in enumerate(stexts)}

# 10k contextual map (semantic response/knowledge bank)
cm=np.load(os.path.join(HERE,'ctx10k_math_chat_map','ctx10k_math_chat_map.npz'),allow_pickle=True)
ctexts=[str(x) for x in cm['texts']]; ccats=[str(x) for x in cm['categories']]
CV=cm['vectors'].astype(np.float32); CV=CV/(np.linalg.norm(CV,axis=1,keepdims=True)+1e-9)
D=CV.shape[1]

WORD_RE=re.compile(r"[A-Za-z0-9']+|[+\-*/=()]+")
def toks(s): return [t.lower() for t in WORD_RE.findall(s)]
def l2(x): x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x)+1e-9; return x/n

# Build response bank (Q&A pairs + good chat lines)
bank_q=[]; bank_a=[]; bank_vec=[]; bank_cat=[]
def add_pair(q,a,cat='chat'):
    q=q.strip(); a=a.strip()
    if not q or not a: return
    bank_q.append(q); bank_a.append(a); bank_cat.append(cat)
    # embed as avg of static token vectors
    ws=[w for w in toks(q+' '+a) if w in s2i]
    if ws: v=l2(np.mean([SV[s2i[w]] for w in ws[:40]],axis=0))
    else: v=np.zeros(D,dtype=np.float32)
    bank_vec.append(v)

# load QA corpus
qa=os.path.join(HERE,'chat_qa_corpus.jsonl')
if os.path.exists(qa):
    for line in open(qa,'r',encoding='utf-8'):
        line=line.strip();
        if not line: continue
        o=json.loads(line); t=o.get('text',''); cat=o.get('category','chat')
        if 'User:' in t and 'Assistant:' in t:
            m=re.split(r'\nAssistant:',t, maxsplit=1)
            if len(m)==2:
                q=m[0].replace('User:','').strip(); a=m[1].strip(); add_pair(q,a,cat)

# load from 10k map texts that look like chat
for t,c in zip(ctexts,ccats):
    if 'User:' in t and 'Assistant:' in t:
        m=re.split(r'\nAssistant:',t, maxsplit=1)
        if len(m)==2:
            q=m[0].replace('User:','').strip(); a=m[1].strip(); add_pair(q,a,c)
    elif c in ('sentence','english','chat','conversation') and len(t)<220:
        # use as knowledge statement
        add_pair(t, t, c)

B=np.stack(bank_vec) if bank_vec else np.zeros((1,D),dtype=np.float32)
B=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-9)
print('chat bank:', len(bank_q))

# HDC + GRM + CTM
rng=np.random.default_rng(123); HD=4096
RP=rng.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)
role_prev=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_ctx=np.where(rng.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)

grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=16,history=4)

# simple world model W from bank q->a
# use pairs where q!=a
X=[]; Y=[]
for q,a in zip(bank_q,bank_a):
    qw=[w for w in toks(q) if w in s2i]; aw=[w for w in toks(a) if w in s2i]
    if not qw or not aw: continue
    X.append(l2(np.mean([SV[s2i[w]] for w in qw[:30]],axis=0)))
    Y.append(l2(np.mean([SV[s2i[w]] for w in aw[:30]],axis=0)))
X=np.stack(X[:20000]).astype(np.float32); Y=np.stack(Y[:20000]).astype(np.float32)
lam=1.0
W=np.linalg.solve(X.T@X + lam*np.eye(D,dtype=np.float32), X.T@Y).astype(np.float32)
print('world model pairs:', len(X))

def solve_math(text):
    ws=toks(text)
    nums=[int(w) for w in ws if re.fullmatch(r'-?\d+',w)]
    if len(nums)>=2:
        if 'plus' in ws or '+' in ws: return f"{nums[0]} plus {nums[1]} equals {nums[0]+nums[1]}."
        if 'minus' in ws or '-' in ws: return f"{nums[0]} minus {nums[1]} equals {nums[0]-nums[1]}."
        if 'times' in ws or '*' in ws: return f"{nums[0]} times {nums[1]} equals {nums[0]*nums[1]}."
        if ('divided' in ws or '/' in ws) and nums[1]!=0: return f"{nums[0]} divided by {nums[1]} equals {nums[0]//nums[1]}."
    return None

def embed_text(text):
    ws=[w for w in toks(text) if w in s2i]
    if not ws: return np.zeros(D,dtype=np.float32)
    return l2(np.mean([SV[s2i[w]] for w in ws[:40]],axis=0))

def answer(prompt):
    prompt=prompt.strip()
    if not prompt: return ''
    # deterministic math (grounded)
    m=solve_math(prompt)
    if m: return m

    qv=embed_text(prompt)
    # GRM/CTM context update
    grm.reset_context(); nlm.reset()
    for w in toks(prompt)[-8:]:
        if w in s2i:
            v=SV[s2i[w]]; mm,_=grm.matrices_from_vector(v)
            if mm: grm.update_context(mm[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
    rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
    nlm.run(qv, relation_vec=l2(rel), steps=4)
    thought=l2(nlm.state_vector())
    pred=l2(0.45*(W@qv) + 0.35*thought + 0.20*qv)  # CTM/GRM + world-model matrix
    pred_h=to_hv(pred)
    qh=to_hv(qv)

    # score response candidates (no LLM)
    # lexical overlap + embedding sim + HDC sim
    pws=set(toks(prompt))
    scores=[]
    for i,(q,a,cat,bv) in enumerate(zip(bank_q,bank_a,bank_cat,B)):
        emb=float(np.dot(pred,bv))
        qsim=float(np.dot(qv,bv))
        lex=len(pws & set(toks(q))) / max(1,len(pws))
        hv=to_hv(bv); hs=hsim(pred_h, hv)
        # prefer direct QA/chat
        bonus=0.05 if cat in ('conversation','chat','reasoning') else 0.0
        if a.lower().strip()==q.lower().strip(): bonus -= 0.05
        s=0.40*emb + 0.20*qsim + 0.25*lex + 0.15*hs + bonus
        scores.append((s,i))
    scores.sort(reverse=True)
    # pick best answer (avoid echoing exact prompt)
    for s,i in scores[:10]:
        a=bank_a[i]
        if a.lower().strip() == prompt.lower().strip():
            continue
        return a
    return bank_a[scores[0][1]] if scores else "I am not sure yet."

if __name__=='__main__':
    print('\nGRM-H chat (static+HDC+GRM+CTM world model). Type "exit" to quit.\n')
    tests=["hello","how are you","what is your name","what can you do","i feel sad","where is my book","what is 12 plus 9","thank you","bye"]
    for t in tests:
        print('You:',t)
        print('GRM-H:',answer(t))
        print()
    if sys.stdin.isatty():
        while True:
            try:
                p=input('You: ').strip()
            except EOFError:
                break
            if not p or p.lower() in ('exit','quit'): break
            print('GRM-H:',answer(p))
