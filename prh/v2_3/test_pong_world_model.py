import os,sys,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRH=os.path.dirname(HERE); V2=os.path.join(PRH,'v2'); V22=os.path.join(PRH,'v2_2')
for p in (V2,V22,HERE): sys.path.insert(0,p)
from grm1_core import GRM1Core
from temporal_nlm import TemporalNLM

def l2(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)

# Simple Pong world
W,H=20,10
def step(state, action):
    # state: [ball_x,ball_y,vx,vy,paddle_y]
    bx,by,vx,vy,py = state
    # action: -1 up, 0 stay, 1 down
    py = int(np.clip(py + action, 1, H-2))
    bx2 = bx + vx; by2 = by + vy; vx2,vy2=vx,vy
    if by2 <= 0: by2 = -by2; vy2 = -vy2
    if by2 >= H-1: by2 = 2*(H-1)-by2; vy2 = -vy2
    # paddle at x==1
    if bx2 <= 1:
        if abs(by2-py) <= 1:
            bx2 = 2 - bx2; vx2 = abs(vx2)
        else:
            # miss -> reset
            bx2,by2,vx2,vy2,py = W//2,H//2,1,1,H//2
    if bx2 >= W-1:
        bx2 = 2*(W-1)-bx2; vx2 = -abs(vx2)
    bx2=int(np.clip(bx2,0,W-1)); by2=int(np.clip(by2,0,H-1))
    return np.array([bx2,by2,vx2,vy2,py],dtype=np.int32)

def encode_state(s, D=128):
    # deterministic Platonic-style encoding (no training)
    v=np.zeros(D,dtype=np.float32)
    vals=[s[0]/W, s[1]/H, (s[2]+1)/2, (s[3]+1)/2, s[4]/H]
    for i,val in enumerate(vals):
        for k in range(16):
            ang=(i+1)*(k+1)*val*3.14159
            v[i*16+k]=np.sin(ang) + 0.5*np.cos(ang*1.3)
    return l2(v)

# build transition memory from observed play (world experience)
rng=np.random.default_rng(0)
D=128
mem=[] # (state_vec, action_vec, next_state_vec, state, next_state)
state=np.array([W//2,H//2,1,1,H//2],dtype=np.int32)
for t in range(2000):
    # simple policy: follow ball
    action = 0
    if state[4] < state[1]: action=1
    elif state[4] > state[1]: action=-1
    ns = step(state, action)
    sv=encode_state(state,D); nsv=encode_state(ns,D)
    av=np.zeros(D,dtype=np.float32); av[0]=action; av=l2(av)
    mem.append((sv,av,nsv,state.copy(),ns.copy()))
    state=ns

# HDC/GRM/CTM world model predictor
grm=GRM1Core(decay_a=0.5,decay_b=0.85)
nlm=TemporalNLM(dim=D,n_units=32,history=6)
HD=4096
rng2=np.random.default_rng(123)
RP=rng2.standard_normal((D,HD)).astype(np.float32)/np.sqrt(D)
def to_hv(v): h=v.astype(np.float32)@RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
def hsim(a,b): return float(np.dot(a,b)/len(a))
def bind(a,b): return a*b
def bundle(vecs): s=np.sum(vecs,axis=0); return np.where(s>=0,1.0,-1.0).astype(np.float32)
role_s=np.where(rng2.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)
role_a=np.where(rng2.standard_normal(HD)>=0,1.0,-1.0).astype(np.float32)

# store transitions as HDC associative memory: key=bind(state,action) -> value=next_state
keys=[]; vals=[]; nstates=[]
for sv,av,nsv,s,ns in mem:
    keys.append(bind(to_hv(sv), bind(to_hv(av), role_a)))
    vals.append(to_hv(nsv))
    nstates.append(ns)
keys=np.stack(keys); vals=np.stack(vals); nstates=np.stack(nstates)

# test prediction
def predict(s, action, use_ctm=True):
    sv=encode_state(s,D); av=np.zeros(D,dtype=np.float32); av[0]=action; av=l2(av)
    if use_ctm:
        grm.reset_context(); nlm.reset()
        m,_=grm.matrices_from_vector(sv)
        if m: grm.update_context(m[0])
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(sv, relation_vec=l2(rel), steps=4)
        thought=nlm.state_vector()
        pred_emb=l2(0.55*thought + 0.45*sv)
    else:
        pred_emb=sv
    q=bind(to_hv(pred_emb), bind(to_hv(av), role_a))
    sims=(keys @ q) / HD
    idx=int(np.argmax(sims))
    return nstates[idx]

rng3=np.random.default_rng(7)
test_states=[]
for _ in range(200):
    s=np.array([rng3.integers(2,W-2), rng3.integers(1,H-1), rng3.choice([-1,1]), rng3.choice([-1,1]), rng3.integers(1,H-1)],dtype=np.int32)
    test_states.append(s)

for name,use_ctm in [('HDC_only',False),('CTM+GRM+HDC',True)]:
    correct=0; total=0; close=0
    for s in test_states:
        action = 0
        if s[4] < s[1]: action=1
        elif s[4] > s[1]: action=-1
        true_ns = step(s,action)
        pred_ns = predict(s,action,use_ctm=use_ctm)
        total += 1
        if np.array_equal(pred_ns, true_ns): correct += 1
        if abs(int(pred_ns[0])-int(true_ns[0]))<=1 and abs(int(pred_ns[1])-int(true_ns[1]))<=1: close+=1
    print(name,'exact=',correct/total,'close=',close/total)

print('pong_world_model_test')
print('memory_transitions=',len(mem))
print('tests=',total)
print('exact_next_state_accuracy=',correct/total)
print('ball_position_close_within_1=',close/total)
# show some examples
print('\nexamples:')
rng4=np.random.default_rng(9)
for _ in range(5):
    s=np.array([rng4.integers(2,W-2), rng4.integers(1,H-1), rng4.choice([-1,1]), rng4.choice([-1,1]), rng4.integers(1,H-1)],dtype=np.int32)
    action = 0
    if s[4] < s[1]: action=1
    elif s[4] > s[1]: action=-1
    true_ns=step(s,action)
    sv=encode_state(s,D); av=np.zeros(D,dtype=np.float32); av[0]=action; av=l2(av)
    grm.reset_context(); nlm.reset(); m,_=grm.matrices_from_vector(sv)
    if m: grm.update_context(m[0])
    rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
    nlm.run(sv, relation_vec=l2(rel), steps=4)
    thought=nlm.state_vector(); pred_emb=l2(0.55*thought + 0.45*sv)
    q=bind(to_hv(pred_emb), bind(to_hv(av), role_a)); sims=(keys@q)/HD; pred_ns=nstates[int(np.argmax(sims))]
    print(' state=',s.tolist(),'action=',action,'true_next=',true_ns.tolist(),'pred_next=',pred_ns.tolist(),'exact=',bool(np.array_equal(pred_ns,true_ns)))
