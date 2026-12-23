import numpy as np, random, math, tkinter as tk
random.seed(0); np.random.seed(0)
W,H=20,12
ACTIONS=[-1,0,1]
def reset(): return {'bx':W//2,'by':H//2,'vx':1,'vy':random.choice([-1,1]),'py':H//2,'r':0,'maxr':0,'hits':0,'miss':0}
def step_env(s,a):
    py=int(np.clip(s['py']+a,1,H-2)); bx=s['bx']+s['vx']; by=s['by']+s['vy']; vx=s['vx']; vy=s['vy']
    if by<=0: by=-by; vy=-vy
    if by>=H-1: by=2*(H-1)-by; vy=-vy
    if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
    if bx<=1:
        if abs(by-py)<=1:
            bx=2-bx; vx=abs(vx); s['r']+=1; s['maxr']=max(s['maxr'],s['r']); s['hits']+=1
        else:
            s['miss']+=1; s['r']=0; bx,by,vx,vy=W//2,H//2,1,random.choice([-1,1])
    return {'bx':int(np.clip(bx,0,W-1)),'by':int(np.clip(by,0,H-1)),'vx':int(np.clip(vx,-1,1)),'vy':int(np.clip(vy,-1,1)),'py':py,'r':s['r'],'maxr':s['maxr'],'hits':s['hits'],'miss':s['miss']}
def obs(s, visible=True):
    if visible:
        return np.array([s['bx']/W, s['by']/H, s['py']/H, 1.0, (s['by']-s['py'])/H], dtype=np.float32)
    # occluded: ball position hidden
    return np.array([0.0, 0.0, s['py']/H, 0.0, 0.0], dtype=np.float32)
def expert(s):
    bx,by,vx,vy,py=s['bx'],s['by'],s['vx'],s['vy'],s['py']
    for _ in range(40):
        bx+=vx; by+=vy
        if by<=0: by=-by; vy=-vy
        if by>=H-1: by=2*(H-1)-by; vy=-vy
        if bx>=W-1: bx=2*(W-1)-bx; vx=-abs(vx)
        if bx<=1: target=by; break
    else: target=by
    return 1 if target>py else (-1 if target<py else 0)

class GRM1Core:
    def __init__(self,decay_a=0.5,decay_b=0.9): self.decay_a=decay_a; self.decay_b=decay_b; self.reset_context()
    def reset_context(self): self.ctxA=None; self.ctxB=None
    def matrices_from_vector(self,v):
        v=v.astype(np.float32); n=v.shape[0]; s=int(math.ceil(math.sqrt(n))); p=s*s-n
        vv=np.pad(v,(0,p)); M=vv.reshape(s,s); return [M], s
    def update_context(self,M):
        self.ctxA=M.astype(np.float32) if self.ctxA is None else self.decay_a*self.ctxA + (1-self.decay_a)*M
        self.ctxB=M.astype(np.float32) if self.ctxB is None else self.decay_b*self.ctxB + (1-self.decay_b)*M
class TemporalNLM:
    def __init__(self,dim=64): self.dim=dim; self.state=np.zeros(dim,dtype=np.float32)
    def reset(self): self.state=np.zeros(self.dim,dtype=np.float32)
    def run(self, base, relation_vec=None, steps=3, alpha=0.2):
        x=base.astype(np.float32).copy()
        for _ in range(steps):
            if relation_vec is not None: x = 0.7*x + 0.3*relation_vec[:self.dim]
            self.state = (1-alpha)*self.state + alpha*x
        return self.state
    def state_vector(self): return self.state

class HDCPolicy:
    def __init__(self,in_dim=5,D=64,HD=2048,seed=0,use_temporal=True):
        rng=np.random.default_rng(seed); self.D=D; self.HD=HD; self.use_temporal=use_temporal
        self.P=rng.standard_normal((in_dim,D)).astype(np.float32)/math.sqrt(in_dim)
        self.RP=rng.standard_normal((D,HD)).astype(np.float32)/math.sqrt(D)
        self.grm=GRM1Core(); self.nlm=TemporalNLM(dim=D)
        self.proto={a:np.zeros(HD,dtype=np.float32) for a in ACTIONS}; self.examples=[]; self.last_visible=None
    def to_hv(self,v): h=v.astype(np.float32)@self.RP; return np.where(h>=0,1.0,-1.0).astype(np.float32)
    def feat(self,x, reset_ctx=False):
        base=(x.astype(np.float32)@self.P).astype(np.float32)
        visible = float(x[3]) > 0.5
        if self.use_temporal:
            if reset_ctx: self.grm.reset_context(); self.nlm.reset(); self.last_visible=None
            if visible:
                m,_=self.grm.matrices_from_vector(base)
                if m: self.grm.update_context(m[0])
                rel=np.zeros(self.D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
                self.nlm.run(base, relation_vec=rel/(np.linalg.norm(rel)+1e-9), steps=3, alpha=0.25)
                self.last_visible=base.copy()
            else:
                if getattr(self,'last_visible',None) is not None:
                    rel=np.zeros(self.D,dtype=np.float32); flat=self.grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),self.D)]=flat[:min(len(flat),self.D)]
                    self.nlm.run(self.last_visible, relation_vec=rel/(np.linalg.norm(rel)+1e-9), steps=1, alpha=0.02)
            thought=self.nlm.state_vector().astype(np.float32)
            nrm=np.linalg.norm(thought)+1e-9
            mix = 0.25*base/(np.linalg.norm(base)+1e-9) + 0.75*thought/nrm
            return self.to_hv(mix/(np.linalg.norm(mix)+1e-9))
        return self.to_hv(base/(np.linalg.norm(base)+1e-9))
    def observe(self,x,a, reset_ctx=False):
        hv=self.feat(x, reset_ctx=reset_ctx); self.proto[a]+=hv; self.examples.append((hv,a))
        if len(self.examples)>4000: self.examples=self.examples[-3000:]
    def predict(self,x, reset_ctx=False):
        hv=self.feat(x, reset_ctx=reset_ctx); scores={}
        for a in ACTIONS:
            p=self.proto[a]; n=np.linalg.norm(p)+1e-9; scores[a]=float(np.dot(hv,p)/n)
        ex=self.examples[-2000:]
        if ex:
            mat=np.stack([e[0] for e in ex]); acts=[e[1] for e in ex]; sims=(mat@hv)/self.HD; idx=np.argsort(-sims)[:15]
            for i in idx: scores[acts[i]]+=0.25*float(sims[i])
        return max(ACTIONS,key=lambda a:scores[a])
    def reset_episode(self): self.grm.reset_context(); self.nlm.reset(); self.last_visible=None

def visible_for_tick(t):
    # occlusion: ball hidden for 2 out of every 4 ticks
    return (t % 4) < 2

def train(policy, episodes=400):
    for ep in range(episodes):
        s=reset(); policy.reset_episode()
        for t in range(140):
            v=visible_for_tick(t)
            x=obs(s, visible=v); a=expert(s); policy.observe(x,a, reset_ctx=False)
            s=step_env(s,a)

class App:
    def __init__(self, root):
        self.root=root; root.title('GRM-H Occluded Pong (ball hidden intermittently)')
        self.status=tk.StringVar(value='Training...'); tk.Label(root,textvariable=self.status,font=('Consolas',10)).pack()
        self.canvas=tk.Canvas(root,width=980,height=420,bg='#0b0f14',highlightthickness=0); self.canvas.pack(padx=8,pady=6)
        bot=tk.Frame(root); bot.pack(fill='x')
        tk.Button(bot,text='Reset',command=self.reset_all).pack(side='left')
        tk.Button(bot,text='Pause/Play',command=self.toggle).pack(side='left',padx=6)
        self.speed=tk.IntVar(value=80); tk.Scale(bot,from_=10,to=200,orient='horizontal',variable=self.speed,length=180).pack(side='left')
        self.left=reset(); self.right=reset(); self.t=0; self.paused=False; self.ready=False
        root.after(50,self.train)
    def train(self):
        self.stateless=HDCPolicy(use_temporal=False, seed=0); self.temporal=HDCPolicy(use_temporal=True, seed=0)
        self.status.set('Training stateless HDC...'); self.root.update(); train(self.stateless,400)
        self.status.set('Training temporal HDC (GRM+CTM)...'); self.root.update(); train(self.temporal,400)
        self.ready=True; self.status.set('Ready. Ball is hidden on some frames (occluded). LEFT=stateless. RIGHT=temporal GRM+CTM.'); self.loop()
    def reset_all(self):
        self.left=reset(); self.right=reset(); self.t=0; self.stateless.reset_episode(); self.temporal.reset_episode()
    def toggle(self): self.paused=not self.paused
    def draw_board(self,ox,oy,s,title,visible):
        cw,ch=420,300
        self.canvas.create_rectangle(ox,oy,ox+cw,oy+ch,outline='#2a3642',fill='#0f151c')
        self.canvas.create_text(ox+10,oy+10,anchor='nw',fill='#9AA4AF',font=('Consolas',11),text=title)
        sx=cw/W; sy=(ch-30)/H
        self.canvas.create_line(ox+cw/2,oy+30,ox+cw/2,oy+ch,fill='#2a3642')
        px=ox+10; py=oy+30 + (s['py']-1)*sy
        self.canvas.create_rectangle(px,py,px+10,py+3*sy,fill='#F3F5F7',outline='')
        if visible:
            bx=ox+s['bx']*sx; by=oy+30+s['by']*sy
            self.canvas.create_oval(bx-7,by-7,bx+7,by+7,fill='#7CFFB2',outline='')
        else:
            self.canvas.create_text(ox+cw/2,oy+ch/2,fill='#ffcc66',font=('Consolas',16,'bold'),text='BALL HIDDEN')
        self.canvas.create_text(ox+10,oy+ch-10,anchor='sw',fill='#D7DDE3',font=('Consolas',11), text=f"hits:{s['hits']} miss:{s['miss']} rally:{s['r']} max:{s['maxr']}")
    def loop(self):
        if self.ready and not self.paused:
            v=visible_for_tick(self.t)
            self.left=step_env(self.left, self.stateless.predict(obs(self.left, visible=v), reset_ctx=False))
            self.right=step_env(self.right, self.temporal.predict(obs(self.right, visible=v), reset_ctx=False))
            self.t+=1
        v=visible_for_tick(self.t)
        self.canvas.delete('all')
        self.canvas.create_text(490,18,fill='#F3F5F7',font=('Consolas',14,'bold'),text='Occluded Pong: ball hidden intermittently (memory matters)')
        self.draw_board(40,50,self.left,'LEFT: Stateless HDC',v)
        self.draw_board(520,50,self.right,'RIGHT: Temporal HDC + GRM + CTM',v)
        self.canvas.create_text(490,395,fill='#9AA4AF',font=('Consolas',10),text=f'visible={v} (ball hidden every other 2 ticks)')
        self.root.after(self.speed.get(), self.loop)

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
