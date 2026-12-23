import numpy as np, random, math, tkinter as tk
from tkinter import ttk

random.seed(0); np.random.seed(0)
W,H=20,12
ACTIONS=[-1,0,1]

def reset():
    return {'bx':W//2,'by':H//2,'vx':1,'vy':1,'py':H//2,'r':0,'maxr':0,'hits':0,'miss':0}
def step_env(s,a):
    py=int(np.clip(s['py']+a,1,H-2)); bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    hit=miss=False
    if bx<=1:
        if abs(by-py)<=1:
            bx=2-bx; vx=abs(vx); hit=True; s['r']+=1; s['maxr']=max(s['maxr'],s['r']); s['hits']+=1
        else:
            miss=True; s['miss']+=1; s['r']=0; bx,by,vx,vy=W//2,H//2,1,random.choice([-1,1])
    ns={'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py,
        'r':s['r'],'maxr':s['maxr'],'hits':s['hits'],'miss':s['miss']}
    return ns,hit,miss
def state_vec(s): return np.array([s['bx']/W,s['by']/H,s['vx'],s['vy'],s['py']/H,(s['by']-s['py'])/H],dtype=np.float32)
def expert_action(s): return 1 if s['by']>s['py'] else (-1 if s['by']<s['py'] else 0)

class MLP:
    def __init__(self,nfeat=6,nh=32,seed=1):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((nfeat,nh)).astype(np.float32)*0.5; self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.5; self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1+self.b1; h=np.tanh(z1); z2=h@self.W2+self.b2; z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum(); return h,p
    def predict(self,x): h,p=self.forward(x); return ACTIONS[int(np.argmax(p))],h
    def train_step(self,x,y,lr=0.05):
        h,p=self.forward(x); grad=p.copy(); grad[y]-=1.0
        dW2=np.outer(h,grad); db2=grad; dh=self.W2@grad; dz1=dh*(1-np.tanh(x@self.W1+self.b1)**2)
        self.W1-=lr*np.outer(x,dz1); self.b1-=lr*dz1; self.W2-=lr*dW2; self.b2-=lr*db2

# Minimal GRM/CTM-like full model (same shape as pong_inject.py)
class GRM1Core:
    def __init__(self,decay_a=0.5,decay_b=0.85): self.decay_a=decay_a; self.decay_b=decay_b; self.reset_context()
    def reset_context(self): self.ctxA=None; self.ctxB=None
    def matrices_from_vector(self,v):
        v=v.astype(np.float32); n=v.shape[0]; s=int(math.ceil(math.sqrt(n))); p=s*s-n
        vv=np.pad(v,(0,p)); M=vv.reshape(s,s); return [M], s
    def update_context(self,M):
        self.ctxA=M.astype(np.float32) if self.ctxA is None else self.decay_a*self.ctxA + (1-self.decay_a)*M
        self.ctxB=M.astype(np.float32) if self.ctxB is None else self.decay_b*self.ctxB + (1-self.decay_b)*M
class TemporalNLM:
    def __init__(self,dim=64,n_units=16,history=4): self.dim=dim; self.state=np.zeros(dim,dtype=np.float32)
    def reset(self): self.state=np.zeros(self.dim,dtype=np.float32)
    def run(self, base, relation_vec=None, steps=3):
        x=base.astype(np.float32).copy()
        for _ in range(steps):
            if relation_vec is not None: x = 0.7*x + 0.3*relation_vec[:self.dim]
            self.state = 0.8*self.state + 0.2*x
        return self.state
    def state_vector(self): return self.state

class FullHDCModel:
    def __init__(self, in_dim=6, D=64, HD=2048, seed=0):
        rng=np.random.default_rng(seed)
        self.D=D; self.HD=HD
        self.P=rng.standard_normal((in_dim,D)).astype(np.float32)/math.sqrt(in_dim)
        self.RP=rng.standard_normal((D,HD)).astype(np.float32)/math.sqrt(D)
        self.grm=GRM1Core(decay_a=0.5,decay_b=0.85)
        self.nlm=TemporalNLM(dim=D,n_units=16,history=4)
        self.proto={a:np.zeros(HD,dtype=np.float32) for a in ACTIONS}
        self.examples=[]
    def to_hv(self,v): h=v.astype(np.float32)@self.RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def feat(self,x):
        base=(x.astype(np.float32)@self.P).astype(np.float32)
        self.grm.reset_context(); self.nlm.reset(); m,_=self.grm.matrices_from_vector(base)
        if m: self.grm.update_context(m[0])
        rel=np.zeros(self.D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
        self.nlm.run(base, relation_vec=rel/(np.linalg.norm(rel)+1e-9), steps=3)
        thought=self.nlm.state_vector().astype(np.float32); thought=thought/(np.linalg.norm(thought)+1e-9)
        return self.to_hv(thought), thought
    def load_from_vector(self, vec, action):
        v=vec.astype(np.float32)
        if v.shape[0]!=self.D:
            if v.shape[0]>=self.D: v=v[:self.D]
            else: v=np.pad(v,(0,self.D-v.shape[0]))
        v=v/(np.linalg.norm(v)+1e-9)
        hv=self.to_hv(v); self.proto[action]+=hv; self.examples.append((hv,action))
    def predict_from_vector(self, vec):
        v=vec.astype(np.float32)
        if v.shape[0]!=self.D:
            if v.shape[0]>=self.D: v=v[:self.D]
            else: v=np.pad(v,(0,self.D-v.shape[0]))
        v=v/(np.linalg.norm(v)+1e-9); hv=self.to_hv(v)
        scores={}
        for a in ACTIONS:
            p=self.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
        ex=self.examples[-2000:]
        if ex:
            mat=np.stack([e[0] for e in ex]); acts=[e[1] for e in ex]; sims=(mat@hv)/self.HD; idx=np.argsort(-sims)[:15]
            for i in idx: scores[acts[i]]+=0.2*float(sims[i])
        return max(ACTIONS,key=lambda a:scores[a])

class MLPFromVec:
    def __init__(self,in_dim,nh=64,seed=2):
        rng=np.random.default_rng(seed)
        self.W1=rng.standard_normal((in_dim,nh)).astype(np.float32)*0.3; self.b1=np.zeros(nh,dtype=np.float32)
        self.W2=rng.standard_normal((nh,3)).astype(np.float32)*0.3; self.b2=np.zeros(3,dtype=np.float32)
    def forward(self,x):
        z1=x@self.W1+self.b1; h=np.tanh(z1); z2=h@self.W2+self.b2; z2=z2-z2.max(); p=np.exp(z2); p=p/p.sum(); return h,p
    def predict(self,x): _,p=self.forward(x); return ACTIONS[int(np.argmax(p))]
    def train_step(self,x,y,lr=0.01):
        h,p=self.forward(x); grad=p.copy(); grad[y]-=1.0
        dW2=np.outer(h,grad); db2=grad; dh=self.W2@grad; dz1=dh*(1-np.tanh(x@self.W1+self.b1)**2)
        self.W1-=lr*np.outer(x,dz1); self.b1-=lr*dz1; self.W2-=lr*dW2; self.b2-=lr*db2

class App:
    def __init__(self, root):
        self.root=root; root.title('GRM-H Pong Compare: MLP vs Injected FULL')
        self.status=tk.StringVar(value='Training models...')
        self.mode=tk.StringVar(value='MLP hidden -> FULL (injected)')
        top=tk.Frame(root); top.pack(fill='x', padx=8, pady=6)
        tk.Label(top, textvariable=self.status, font=('Consolas',10)).pack(side='left')
        ttk.Combobox(top, textvariable=self.mode, values=['MLP hidden -> FULL (injected)','FULL repr -> MLP'], width=32, state='readonly').pack(side='right')
        tk.Label(top,text='Right panel:').pack(side='right')
        self.canvas=tk.Canvas(root,width=980,height=420,bg='#0b0f14',highlightthickness=0); self.canvas.pack(padx=8,pady=6)
        bot=tk.Frame(root); bot.pack(fill='x', padx=8, pady=6)
        tk.Button(bot,text='Reset',command=self.reset_all).pack(side='left')
        tk.Button(bot,text='Pause/Play',command=self.toggle).pack(side='left', padx=6)
        self.speed=tk.IntVar(value=60)
        tk.Label(bot,text='Speed ms').pack(side='left'); tk.Scale(bot,from_=10,to=200,orient='horizontal',variable=self.speed,length=180).pack(side='left')
        self.info=tk.StringVar(value='')
        tk.Label(bot,textvariable=self.info,font=('Consolas',10),fg='#7CFFB2',bg='#111').pack(side='right')
        self.paused=False
        self.left=reset(); self.right=reset()
        self.ready=False
        root.after(50, self.train)

    def train(self):
        self.status.set('Training MLP baseline...')
        self.root.update()
        self.mlp=MLP()
        for ep in range(200):
            s=reset()
            for _ in range(120):
                x=state_vec(s); a=expert_action(s); self.mlp.train_step(x,ACTIONS.index(a),0.05); s,_,_=step_env(s,a)
        self.status.set('Building FULL and injecting MLP hidden...')
        self.root.update()
        self.full=FullHDCModel(in_dim=6,D=64,HD=2048,seed=0)
        Hs=[]; Bs=[]
        for ep in range(60):
            s=reset()
            for _ in range(80):
                x=state_vec(s); a=expert_action(s); _,h=self.mlp.forward(x)
                base=(x.astype(np.float32)@self.full.P).astype(np.float32)
                Hs.append(h); Bs.append(base); s,_,_=step_env(s,a)
        Hs=np.stack(Hs); Bs=np.stack(Bs)
        self.Wmap, *_ = np.linalg.lstsq(Hs, Bs, rcond=None)
        for ep in range(200):
            s=reset()
            for _ in range(120):
                x=state_vec(s); a=expert_action(s); _,h=self.mlp.forward(x)
                mapped=(h.astype(np.float32)@self.Wmap).astype(np.float32)
                mapped=mapped/(np.linalg.norm(mapped)+1e-9)
                hv=self.full.to_hv(mapped); self.full.proto[a]+=hv; self.full.examples.append((hv,a))
                s,_,_=step_env(s,a)
        self.status.set('Training MLP to read FULL representation...')
        self.root.update()
        self.full2=FullHDCModel(in_dim=6,D=64,HD=2048,seed=0)
        Xf=[]; Ya=[]
        for ep in range(120):
            s=reset()
            for _ in range(80):
                x=state_vec(s); a=expert_action(s); hv,thought=self.full2.feat(x)
                feat=np.concatenate([thought, hv[:256].astype(np.float32)/256.0])
                Xf.append(feat); Ya.append(ACTIONS.index(a)); s,_,_=step_env(s,a)
        Xf=np.stack(Xf); Ya=np.array(Ya)
        self.mlp2=MLPFromVec(in_dim=Xf.shape[1],nh=64,seed=2)
        for epoch in range(8):
            idx=np.random.permutation(len(Xf))
            for i in idx: self.mlp2.train_step(Xf[i],Ya[i],lr=0.01)
        self.full_eval=FullHDCModel(in_dim=6,D=64,HD=2048,seed=0)
        self.ready=True
        self.status.set('Ready. Left=MLP baseline. Right=injected/compare model.')
        self.loop()

    def reset_all(self):
        self.left=reset(); self.right=reset()

    def toggle(self): self.paused=not self.paused

    def act_right(self,s):
        if self.mode.get().startswith('MLP hidden'):
            x=state_vec(s); _,h=self.mlp.forward(x)
            mapped=(h.astype(np.float32)@self.Wmap).astype(np.float32)
            mapped=mapped/(np.linalg.norm(mapped)+1e-9)
            hv=self.full.to_hv(mapped)
            scores={}
            for a in ACTIONS:
                p=self.full.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
            ex=self.full.examples[-2000:]
            if ex:
                mat=np.stack([e[0] for e in ex]); acts=[e[1] for e in ex]; sims=(mat@hv)/self.full.HD; idx=np.argsort(-sims)[:15]
                for i in idx: scores[acts[i]]+=0.2*float(sims[i])
            return max(ACTIONS,key=lambda a:scores[a])
        else:
            x=state_vec(s); hv,thought=self.full_eval.feat(x)
            feat=np.concatenate([thought, hv[:256].astype(np.float32)/256.0])
            return self.mlp2.predict(feat)

    def step_once(self):
        if not self.ready or self.paused: return
        a1,_=self.mlp.predict(state_vec(self.left))
        a2=self.act_right(self.right)
        self.left,_,_=step_env(self.left,a1)
        self.right,_,_=step_env(self.right,a2)

    def draw_board(self, ox, oy, s, title):
        cw,ch=420,300
        self.canvas.create_rectangle(ox,oy,ox+cw,oy+ch,outline='#2a3642',fill='#0f151c')
        self.canvas.create_text(ox+10,oy+10,anchor='nw',fill='#9AA4AF',font=('Consolas',11),text=title)
        sx=cw/W; sy=(ch-30)/H
        # mid line
        self.canvas.create_line(ox+cw/2,oy+30,ox+cw/2,oy+ch,fill='#2a3642')
        # paddle
        px=ox+10; py=oy+30 + (s['py']-1)*sy
        self.canvas.create_rectangle(px,py,px+10,py+3*sy,fill='#F3F5F7',outline='')
        # ball
        bx=ox+s['bx']*sx; by=oy+30+s['by']*sy
        self.canvas.create_oval(bx-7,by-7,bx+7,by+7,fill='#7CFFB2',outline='')
        self.canvas.create_text(ox+10,oy+ch-10,anchor='sw',fill='#D7DDE3',font=('Consolas',11),
            text=f"hits:{s['hits']} miss:{s['miss']} rally:{s['r']} max:{s['maxr']}")

    def draw(self):
        self.canvas.delete('all')
        self.canvas.create_text(490,18,fill='#F3F5F7',font=('Consolas',14,'bold'),text='GRM-H Pong Compare (live)')
        self.draw_board(40,50,self.left,'LEFT: MLP baseline (backprop)')
        right_title='RIGHT: MLP hidden -> FULL (HDC+GRM+CTM injected)' if self.mode.get().startswith('MLP hidden') else 'RIGHT: FULL repr -> MLP'
        self.draw_board(520,50,self.right,right_title)
        self.info.set(f"MLP {self.left['hits']}/{self.left['miss']} maxR {self.left['maxr']}   |   {self.mode.get().split(' (')[0]} {self.right['hits']}/{self.right['miss']} maxR {self.right['maxr']}")

    def loop(self):
        self.step_once(); self.draw(); self.root.after(self.speed.get(), self.loop)

if __name__=='__main__':
    root=tk.Tk(); app=App(root); root.mainloop()
