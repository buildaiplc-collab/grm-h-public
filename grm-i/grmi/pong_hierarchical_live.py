"""Hierarchical GRM-I Pong: high abstract model sets subgoals, low model executes.

Both levels use CTM world models where every NLM is an Adelic Neural Net.
Run: python -m grmi.pong_hierarchical_live
"""
from __future__ import annotations
import math, random, os, tkinter as tk
import numpy as np
from .pong_live import AdelicNLMOnline, PongApp

# Optional torch for Mario-PPO platonic encoder injection
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None
W, H, BALL_R, PH, PW = PongApp.W, PongApp.H, PongApp.BALL_R, PongApp.PH, PongApp.PW

EMB_DIM = 16

MARIO_PPO_WEIGHTS_DIR = r"C:\Users\ola\downloads\Super-mario-bros-PPO-pytorch-master\trained_models"


class _MarioPPOEncoder(nn.Module if nn is not None else object):
    """Mario PPO encoder (conv+linear) used as Platonic world representation."""
    def __init__(self, num_inputs=4):
        if nn is None:
            return
        super().__init__()
        self.conv1 = nn.Conv2d(num_inputs, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.linear = nn.Linear(32 * 6 * 6, 512)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        return self.linear(x.view(x.size(0), -1))  # 512-d platonic latent


def _load_platonic_mario_encoder(weights_dir=MARIO_PPO_WEIGHTS_DIR):
    """Load ALL Mario PPO trained weights and average encoder params into one platonic encoder."""
    if torch is None or nn is None:
        return None, []
    if not os.path.isdir(weights_dir):
        return None, []
    files = [os.path.join(weights_dir, f) for f in sorted(os.listdir(weights_dir))
             if f.startswith("ppo_super_mario_bros_") and os.path.isfile(os.path.join(weights_dir, f))]
    if not files:
        return None, []
    encoder = _MarioPPOEncoder(num_inputs=4)
    enc_keys = set(encoder.state_dict().keys())
    acc = {k: None for k in enc_keys}
    used = []
    for path in files:
        try:
            sd = torch.load(path, map_location="cpu")
            # support full PPO state_dict; keep only encoder keys
            if not any(k in sd for k in enc_keys):
                continue
            for k in enc_keys:
                if k not in sd: raise KeyError(k)
                t = sd[k].detach().float().cpu()
                acc[k] = t.clone() if acc[k] is None else (acc[k] + t)
            used.append(os.path.basename(path))
        except Exception:
            continue
    if not used:
        return None, []
    n = float(len(used))
    avg = {k: (v / n) for k, v in acc.items()}
    encoder.load_state_dict(avg, strict=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, used


class PlatonicEncoder:
    """Platonic world representation injected from ALL trained Mario PPO weights.

    Pong state -> 84x84 spatial frame stack -> Mario PPO conv encoder (averaged
    over all trained world weights) -> 512-d latent -> fixed projection -> EMB_DIM.
    Falls back to random state MLP if torch/weights unavailable.
    """
    def __init__(self, in_dim=7, dim=EMB_DIM, hidden=48, seed=99):
        self.dim = dim
        self.in_dim = in_dim
        rng = np.random.default_rng(seed)
        # fallback
        self.W1 = (rng.standard_normal((hidden, in_dim)) * (1.0 / math.sqrt(in_dim))).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((dim, hidden)) * (1.0 / math.sqrt(hidden))).astype(np.float32)
        self.b2 = np.zeros(dim, dtype=np.float32)
        # mario platonic encoder
        self.mario_encoder, self.mario_sources = _load_platonic_mario_encoder()
        self.proj = (rng.standard_normal((dim, 512)) * (1.0 / math.sqrt(512))).astype(np.float32)
        self._frame_stack = np.zeros((4, 84, 84), dtype=np.float32)
        self.source = f"mario_ppo_avg({len(self.mario_sources)})" if self.mario_sources else "random_mlp"
        if self.mario_sources:
            print(f"[PlatonicEncoder] injected Mario PPO platonic representation from {len(self.mario_sources)} trained weights", flush=True)

    def _state_to_frame(self, state):
        s = np.asarray(state, dtype=np.float32).ravel()
        # expected [ballx,bally,vx,vy,paddle,ai,vis] normalized-ish
        vals = np.zeros(7, dtype=np.float32)
        vals[:min(7, s.size)] = s[:min(7, s.size)]
        bx, by, vx, vy, py, ay, vis = vals
        frame = np.zeros((84, 84), dtype=np.float32)
        # draw paddles/ball as spatial world (platonic scene)
        def px(x, y):
            xi = int(np.clip(x * 83, 0, 83)); yi = int(np.clip(y * 83, 0, 83)); return xi, yi
        # center line
        frame[:, 41:43] = 0.15
        # left paddle
        px0, py0 = px(0.04, py - 0.08); px1, py1 = px(0.06, py + 0.08)
        frame[max(0,py0):min(84,py1+1), max(0,px0):min(84,px1+1)] = 0.8
        # right paddle
        px0, py0 = px(0.94, ay - 0.08); px1, py1 = px(0.96, ay + 0.08)
        frame[max(0,py0):min(84,py1+1), max(0,px0):min(84,px1+1)] = 0.8
        # ball (or faint when occluded)
        bxi, byi = px(bx, by)
        r = 2
        v = 1.0 if vis > 0.5 else 0.25
        frame[max(0,byi-r):min(84,byi+r+1), max(0,bxi-r):min(84,bxi+r+1)] = v
        # velocity hint as small trail
        txi, tyi = px(np.clip(bx - vx*0.03, 0, 1), np.clip(by - vy*0.03, 0, 1))
        frame[max(0,tyi-1):min(84,tyi+2), max(0,txi-1):min(84,txi+2)] = np.maximum(
            frame[max(0,tyi-1):min(84,tyi+2), max(0,txi-1):min(84,txi+2)], 0.5*v)
        return frame

    def encode(self, state):
        if self.mario_encoder is None or torch is None:
            s = np.asarray(state, dtype=np.float32).ravel()
            h = np.tanh(self.W1 @ s + self.b1)
            return np.tanh(self.W2 @ h + self.b2).astype(np.float32)
        frame = self._state_to_frame(state)
        # Repeat frame as 4-stack (stateless, fast, no corruption from hypothetical target encodes)
        x = torch.from_numpy(np.stack([frame, frame, frame, frame], axis=0)[None, :, :, :])  # [1,4,84,84]
        with torch.no_grad():
            z = self.mario_encoder(x).squeeze(0).cpu().numpy().astype(np.float32)  # 512
        emb = self.proj @ z
        emb = emb / (np.linalg.norm(emb) + 1e-6)
        return np.tanh(emb).astype(np.float32)


class AdelicCTMAgent:
    """Small CTM agent where every NLM is an Adelic Neural Net."""
    def __init__(self, name, n_neurons=8, history_len=12, ticks=4, obs_dim=6, out_dim=2, seed=0):
        self.name=name
        self.n_neurons=n_neurons; self.history_len=history_len; self.ticks=ticks
        self.obs_dim=obs_dim; self.out_dim=out_dim
        # RULE: every NLM is an Adelic Neural Net
        self.nlms=[AdelicNLMOnline(history_len=history_len, seed=seed+i) for i in range(n_neurons)]
        rng=np.random.default_rng(seed)
        self.W_syn=rng.standard_normal((n_neurons,n_neurons+obs_dim)).astype(np.float32)*0.2
        self.b_syn=np.zeros(n_neurons,dtype=np.float32)
        # Ridge readout over adelic features phi(z, obs): replaces weak SGD-only readout
        self._pairs=[]
        prods=[(i,j) for i in range(obs_dim) for j in range(i+1,obs_dim)]
        self._prods=prods
        self.phi_dim=n_neurons + obs_dim*2 + len(prods) + 1
        self.W_pred=rng.standard_normal((out_dim,self.phi_dim)).astype(np.float32)*0.05
        self.b_pred=np.zeros(out_dim,dtype=np.float32)  # kept for save-compat (unused, bias is in phi)
        self.neuromod=0.0; self.last_error=0.0; self.punish_count=0; self._learn_count=0
        # Platonic representation tracking
        self.platonic_loss=0.0; self.emb_err=0.0; self.emb_instability=0.0
        self._prev_pred_emb=None; self._prev_tgt_emb=None
        self.reset()
    def _phi(self, obs):
        o=np.asarray(obs,dtype=np.float32).ravel()
        if o.size<self.obs_dim: o=np.pad(o,(0,self.obs_dim-o.size))
        else: o=o[:self.obs_dim]
        prod=np.array([o[i]*o[j] for i,j in self._prods],dtype=np.float32) if self._prods else np.zeros(0,dtype=np.float32)
        return np.concatenate([self.z, o, o*o, prod, np.array([1.0],dtype=np.float32)]).astype(np.float32)
    def _fit_ridge(self, lam=1.0):
        if len(self._pairs)<40: return
        recent=self._pairs[-4000:]
        X=np.stack([p[0] for p in recent]).astype(np.float64)
        Y=np.stack([p[1] for p in recent]).astype(np.float64)
        A=X.T@X + lam*np.eye(X.shape[1])
        try:
            Wt=np.linalg.solve(A, X.T@Y)  # [phi_dim, out]
            self.W_pred=Wt.T.astype(np.float32)
        except np.linalg.LinAlgError:
            pass
    def reset(self):
        self.z=np.zeros(self.n_neurons,dtype=np.float32)
        self.pre_hist=np.zeros((self.n_neurons,self.history_len),dtype=np.float32)
        self._prev_pred_emb=None; self._prev_tgt_emb=None
        for nlm in self.nlms: nlm.p_state=np.zeros(nlm.hidden,dtype=np.float32)
    def step_think(self, obs):
        o=np.asarray(obs,dtype=np.float32).ravel()
        if o.size<self.obs_dim: o=np.pad(o,(0,self.obs_dim-o.size))
        else: o=o[:self.obs_dim]
        inp=np.concatenate([self.z,o],axis=0)
        a=np.tanh(self.W_syn@inp + self.b_syn)
        self.pre_hist=np.concatenate([self.pre_hist[:,1:],a[:,None]],axis=1)
        z_next=np.zeros(self.n_neurons,dtype=np.float32)
        for d,nlm in enumerate(self.nlms):
            y,_,_,_=nlm.forward(self.pre_hist[d]); z_next[d]=y
        self.z=z_next
        return self.z
    def predict(self, obs):
        for _ in range(self.ticks): self.step_think(obs)
        return (self.W_pred@self._phi(obs)).astype(np.float32)
    def learn(self, obs, target, pred=None, punish=True, update_nlm=True):
        if pred is None: pred=self.predict(obs)
        target=np.asarray(target,dtype=np.float32).ravel()[:self.out_dim]
        err=target-pred
        scalar_err=float(np.mean(np.abs(err[:2]))) if err.size>=2 else float(np.mean(np.abs(err)))
        self.last_error=scalar_err
        # --- Platonic loss: embedding error + representation instability ---
        # instability = error in predicted embedding CHANGE vs true embedding change
        if self.out_dim>2 and pred.size>2:
            pred_emb=pred[2:2+(self.out_dim-2)]; tgt_emb=target[2:2+(self.out_dim-2)]
            self.emb_err=float(np.mean(np.abs(pred_emb-tgt_emb)))
            if self._prev_pred_emb is not None and self._prev_tgt_emb is not None:
                d_pred=pred_emb-self._prev_pred_emb; d_tgt=tgt_emb-self._prev_tgt_emb
                self.emb_instability=float(np.mean(np.abs(d_pred-d_tgt)))
            else:
                self.emb_instability=0.0
            self._prev_pred_emb=pred_emb.copy(); self._prev_tgt_emb=tgt_emb.copy()
        else:
            self.emb_err=0.0; self.emb_instability=0.0
        self.platonic_loss=float(self.emb_err + self.emb_instability)
        # Neuromodulation: more unstable Platonic representation -> higher platonic loss -> stronger signal
        pressure=scalar_err + self.platonic_loss
        wrong=punish and pressure>0.12
        if wrong:
            self.neuromod=float(np.clip(0.88*self.neuromod + 0.30*pressure, 0.0, 2.0)); self.punish_count+=1
        else:
            self.neuromod=float(0.92*self.neuromod)
        # Ridge readout fit on recent (phi,target) — stable, accurate (vs slow SGD readout)
        self._pairs.append((self._phi(obs), target.copy()))
        if len(self._pairs)>8000: self._pairs=self._pairs[-8000:]
        self._learn_count+=1
        if self._learn_count%25==0: self._fit_ridge()
        if update_nlm:
            nlm_lr=0.0008 + (0.003*self.neuromod if wrong else 0.0)
            for d,nlm in enumerate(self.nlms):
                t=float(np.clip(pred[0]+err[0]*0.3,-1,1))
                nlm.learn(self.pre_hist[d], t, lr=nlm_lr)
        return pred,err


class HierarchicalApp(PongApp):
    def __init__(self):
        # build base but replace agent
        self.root=tk.Tk()
        self.root.title("GRM-I MAPMEM World Model — GENERATED VIDEO (live imagination)")
        # Layout: live game LEFT, generated prediction video RIGHT (side-by-side, no overlay)
        self.canvas=tk.Canvas(self.root,width=self.W,height=self.H,bg="#0b1020",highlightthickness=0)
        self.canvas.pack(side="left")
        self.side=tk.Frame(self.root,bg="#0b1020",width=460)
        self.side.pack(side="right",fill="y")
        tk.Label(self.side,text="PREDICTION VIDEO (generated)",fg="#7cf4a5",bg="#0b1020",font=("Consolas",11,"bold")).pack(pady=(6,2))
        self.gen_canvas=tk.Canvas(self.side,width=440,height=270,bg="#050914",highlightthickness=1,highlightbackground="#2a3558")
        self.gen_canvas.pack(padx=8,pady=2)
        self.pred_panel=tk.Label(self.side,text="starting…",fg="#d7e2ff",bg="#0b1020",font=("Consolas",9),anchor="nw",justify="left")
        self.pred_panel.pack(padx=8,anchor="nw")
        self.info=tk.Label(self.root,fg="#d7e2ff",bg="#0b1020",font=("Consolas",10),anchor="w",justify="left")
        self.info.pack(side="bottom",fill="x")
        # Platonic encoder: world state -> embedding (shared rep space)
        self.platonic = PlatonicEncoder()
        # HIGH model: abstract/slow, sets subgoal y + subgoal embedding
        self.high=AdelicCTMAgent("HIGH",n_neurons=8,history_len=16,ticks=2,obs_dim=6,out_dim=2+EMB_DIM,seed=10)
        # LOW model: fast, reaches subgoal; predicts next ball state + next embedding
        self.low=AdelicCTMAgent("LOW",n_neurons=10,history_len=14,ticks=4,obs_dim=8,out_dim=2+EMB_DIM,seed=20)
        self.weights_path=os.path.join(os.path.dirname(__file__),"grmi_hierarchical_weights.npz")
        # HC episodic memory bank (MAPMEM-style, no HDC) — init BEFORE load so saved slots survive
        self.hc_keys=[]; self.hc_vals=[]  # vals: [true ball_y, true intercept_y]
        self.last_vis=None; self.hidden_steps=0
        self.hc_pred_by=None; self.hc_intercept=None; self.hc_dist=None; self.hc_err_px=None; self.hc_spread=None
        self.hc_path=[]
        self.hc_err_ema=None; self.low_err_ema=None; self.mem_trust=0.5
        self._hc_K=None; self._hc_V=None; self._hc_dirty=True
        self.wm_pred_by=None; self.wm_source="LOW"; self.wm_conf=0.0; self.final_pred_by=None
        self.gen_idx=0; self.gen_trail=[]
        self.loaded=self.load_weights()
        self.reset_ball(direction=1)
        self.paddle_y=self.H/2; self.ai_y=self.H/2
        self.score_l=0; self.score_r=0; self.hits=0; self.misses=0
        self.frame=0; self.pred_y=self.H/2; self.running=True; self.last_save=0
        self.subgoal_y=self.H/2; self.subgoal_name="CENTER"
        self.high_pred=np.array([0.0,0.0],dtype=np.float32)
        self.last_pred=np.array([0.0,0.0],dtype=np.float32)
        self.sim=None
        self.save_status="loaded" if self.loaded else "new"
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<space>", lambda e: setattr(self,'running',not self.running))
        self.root.bind("s", lambda e: self.save_weights())
        self.root.after(40, self._play_gen)
        self.loop()

    def _gen_frames(self):
        """Generated future frames (world-model imagination rollout)."""
        if getattr(self,'hc_path',None) and len(self.hc_path)>=10:
            pts=self.hc_path; frames=[]
            for i in range(len(pts)-1):
                x0,y0=pts[i]; x1,y1=pts[i+1]
                for s in range(3):
                    f=s/3.0; frames.append((x0+(x1-x0)*f, y0+(y1-y0)*f))
            frames.append(pts[-1])
            return frames
        if self.last_vis is None: return []
        bx,by,vx,vy=self.last_vis
        # advance through hidden period, then generate next 100 frames
        frames=[]
        for t in range(self.hidden_steps+100):
            bx+=vx; by+=vy
            if by<=self.BALL_R: by=self.BALL_R; vy=abs(vy)
            if by>=self.H-self.BALL_R: by=self.H-self.BALL_R; vy=-abs(vy)
            if bx>=self.W-30-self.BALL_R: bx=self.W-30-self.BALL_R; vx=-abs(vx)
            if bx<=30+self.PW+self.BALL_R: bx=30+self.PW+self.BALL_R; vx=abs(vx)
            if t>=self.hidden_steps: frames.append((bx,by))
        return frames

    def _play_gen(self):
        self.root.after(40,self._play_gen)  # reschedule FIRST so a draw error can't kill generation
        if not getattr(self,'running',False): return
        try:
            frames=self._gen_frames()
            c=self.gen_canvas; c.delete("all")
            cw,ch=440,270; s=min(cw/self.W,ch/self.H); ox=(cw-self.W*s)/2; oy=(ch-self.H*s)/2
            def M(x,y): return (ox+x*s, oy+y*s)
            c.create_rectangle(ox,oy,ox+self.W*s,oy+self.H*s,outline="#2a3558")
            for yy in range(0,self.H,24):
                x1,y1=M(self.W//2,yy); c.create_line(x1,y1,x1,y1+8*s,fill="#23314f",width=2)
            if frames:
                if self.gen_idx>=len(frames): self.gen_idx=0; self.gen_trail=[]
                self.gen_trail.append(frames[self.gen_idx]); self.gen_trail=self.gen_trail[-10:]
                shades=["#123524","#175232","#1c6b3e","#22854b","#27a659","#2bc464","#35d673","#2eff6a","#5cff8f","#aaffc4"]
                for j,(gx_,gy_) in enumerate(self.gen_trail):
                    X,Y=M(gx_,gy_); r=3+j*0.7
                    c.create_oval(X-r,Y-r,X+r,Y+r,fill=shades[min(j,len(shades)-1)],outline="")
                bx,by=frames[self.gen_idx]; X,Y=M(bx,by)
                c.create_oval(X-8,Y-8,X+8,Y+8,fill="#ffffff",outline="#66d9ff",width=3)
                # world-model predicted paddle (left) + opponent (right)
                X0,Y0=M(28,self.pred_y-self.PH/2); X1,Y1=M(42,self.pred_y+self.PH/2)
                c.create_rectangle(X0,Y0,X1,Y1,fill="#7cf4a5",outline="")
                X0,Y0=M(self.W-42,self.ai_y-self.PH/2); X1,Y1=M(self.W-28,self.ai_y+self.PH/2)
                c.create_rectangle(X0,Y0,X1,Y1,fill="#ff8ea1",outline="")
                c.create_text(8,12,text=f"GEN VIDEO {self.gen_idx+1}/{len(frames)} src={self.wm_source}",fill="#7cf4a5",font=("Consolas",9,"bold"),anchor="w")
                c.create_text(8,27,text=f"pred={self.wm_pred_by if self.wm_pred_by is None else round(self.wm_pred_by)} true={round(self.ball_y)} pLoss={self.low.platonic_loss:.3f} nm={self.low.neuromod:.2f}",fill="#9fb0d6",font=("Consolas",8),anchor="w")
                self.gen_idx+=2
            else:
                c.create_text(cw//2,ch//2,text="generating…",fill="#9fb0d6",font=("Consolas",12))
        except Exception as e:
            print("gen error:", e)

    def _hc_key(self, lv, steps):
        bx,by,vx,vy = lv
        emb = self.platonic.encode(np.array([bx/self.W,by/self.H,vx/8.0,vy/8.0,0.5,0.5,1.0],dtype=np.float32))
        return np.concatenate([np.array([bx/self.W, by/self.H, 2*vx/8.0, 2*vy/8.0, steps/40.0],dtype=np.float32), emb*0.5]).astype(np.float32)

    def _hc_arrays(self):
        if self._hc_dirty or self._hc_K is None:
            self._hc_K=np.stack(self.hc_keys); self._hc_V=np.stack(self.hc_vals); self._hc_dirty=False
        return self._hc_K, self._hc_V

    @staticmethod
    def _top5(d):
        idx=np.argpartition(d,5)[:5]
        return idx[np.argsort(d[idx])]

    def _hc_store(self, by, intercept_y):
        if self.last_vis is None: return
        self.hc_keys.append(self._hc_key(self.last_vis, self.hidden_steps))
        self.hc_vals.append(np.array([by, intercept_y],dtype=np.float32))
        self._hc_dirty=True
        if len(self.hc_keys)>20000:
            self.hc_keys=self.hc_keys[-15000:]; self.hc_vals=self.hc_vals[-15000:]; self._hc_dirty=True

    def _hc_query(self):
        self.hc_pred_by=None; self.hc_intercept=None; self.hc_dist=None; self.hc_spread=None
        if self.last_vis is None or not self.hc_keys: return
        q=self._hc_key(self.last_vis, self.hidden_steps)
        K,V=self._hc_arrays()
        d=np.linalg.norm(K-q,axis=1)
        idx=self._top5(d)
        self.hc_dist=float(d[idx[0]])
        if self.hc_dist<0.6:
            w=1.0/(d[idx]+0.05); w=w/w.sum()
            pred=(V[idx]*w[:,None]).sum(0)
            self.hc_pred_by=float(pred[0]); self.hc_intercept=float(pred[1])
            self.hc_spread=float(np.sqrt((w*(V[idx,0]-pred[0])**2).sum()))

    def _hc_build_path(self):
        """Memory-believed future path: query slots at successive hidden-step counts."""
        self.hc_path=[]
        if self.last_vis is None or not self.hc_keys: return
        K,V=self._hc_arrays()
        bx0,by0,vx0,vy0=self.last_vis
        right=self.W-30-self.BALL_R; left=30+self.PW+self.BALL_R
        sim_bx, sim_vx = bx0, vx0
        # advance sim to current hidden_steps (x only, bounces at right wall)
        for _ in range(self.hidden_steps):
            sim_bx+=sim_vx
            if sim_bx>=right: sim_bx=right; sim_vx=-abs(sim_vx)
            if sim_bx<=left: sim_bx=left; sim_vx=abs(sim_vx)
        pts=[]
        for ahead in range(0, 91, 3):
            if ahead>0:
                for _ in range(3):
                    sim_bx+=sim_vx
                    if sim_bx>=right: sim_bx=right; sim_vx=-abs(sim_vx)
                    if sim_bx<=left: sim_bx=left; sim_vx=abs(sim_vx)
            q=self._hc_key(self.last_vis, self.hidden_steps+ahead)
            d=np.linalg.norm(K-q,axis=1)
            idx=self._top5(d)
            if float(d[idx[0]])>=0.6: break
            w=1.0/(d[idx]+0.05); w=w/w.sum()
            by_d=float((V[idx,0]*w).sum())
            pts.append((float(np.clip(sim_bx,0,self.W)), float(np.clip(by_d,0,self.H))))
            if sim_vx<0 and sim_bx<=left+2: break
        self.hc_path=pts

    def save_weights(self):
        data={}
        for prefix,agent in [("high",self.high),("low",self.low)]:
            data[f"{prefix}_W_syn"]=agent.W_syn; data[f"{prefix}_b_syn"]=agent.b_syn
            data[f"{prefix}_W_pred"]=agent.W_pred; data[f"{prefix}_b_pred"]=agent.b_pred
            for i,nlm in enumerate(agent.nlms):
                for k,v in nlm.get_weights().items(): data[f"{prefix}_nlm{i}_{k}"]=v
        if self.hc_keys:
            data["hc_keys"]=np.stack(self.hc_keys); data["hc_vals"]=np.stack(self.hc_vals)
        np.savez(self.weights_path,**data); self.last_save=self.frame; self.save_status=f"saved @ {self.frame}"
        print("[GRM-I] saved hierarchical weights")

    def load_weights(self):
        if not os.path.exists(self.weights_path): return False
        try:
            d=np.load(self.weights_path,allow_pickle=False)
            for prefix,agent in [("high",self.high),("low",self.low)]:
                Ws=d[f"{prefix}_W_syn"]
                if Ws.shape!=agent.W_syn.shape: return False
                agent.W_syn=Ws.astype(np.float32); agent.b_syn=d[f"{prefix}_b_syn"].astype(np.float32)
                Wp=d[f"{prefix}_W_pred"].astype(np.float32)
                if Wp.shape==agent.W_pred.shape: agent.W_pred=Wp
                agent.b_pred=d[f"{prefix}_b_pred"].astype(np.float32)
                for i,nlm in enumerate(agent.nlms):
                    key=f"{prefix}_nlm{i}_Wr"
                    if key in d: nlm.load_weights({k:d[f"{prefix}_nlm{i}_{k}"] for k in ["Wr","Wp","Wg","We","Wo","p_state"]})
            if "hc_keys" in d and "hc_vals" in d:
                self.hc_keys=[k.astype(np.float32) for k in d["hc_keys"]]
                self.hc_vals=[v.astype(np.float32) for v in d["hc_vals"]]
            return True
        except Exception:
            return False

    def on_close(self):
        try: self.save_weights()
        except Exception: pass
        self.running=False; self.root.destroy()

    def high_obs(self):
        # abstract summary
        visible=1.0 if self.ball_visible() else 0.0
        bx=self.ball_x/self.W if visible else 0.0
        by=self.ball_y/self.H if visible else 0.0
        vx=self.ball_vx/8.0 if visible else 0.0
        vy=self.ball_vy/8.0 if visible else 0.0
        return np.array([bx,by,vx,vy,self.paddle_y/self.H,visible],dtype=np.float32)

    def low_obs(self):
        o=self.obs() # includes visible flag
        # append subgoal
        return np.array([o[0],o[1],o[2],o[3],o[4],o[5],self.subgoal_y/self.H, (self.subgoal_y-self.paddle_y)/self.H],dtype=np.float32)

    def world_state(self, bx=None, by=None, vx=None, vy=None):
        return np.array([
            (self.ball_x if bx is None else bx)/self.W,
            (self.ball_y if by is None else by)/self.H,
            (self.ball_vx if vx is None else vx)/8.0,
            (self.ball_vy if vy is None else vy)/8.0,
            self.paddle_y/self.H, self.ai_y/self.H,
            1.0 if self.ball_visible() else 0.0,
        ],dtype=np.float32)

    def low_target(self):
        emb=self.platonic.encode(self.world_state())
        return np.concatenate([np.array([self.ball_y/self.H*2-1, self.ball_vy/8.0],dtype=np.float32), emb]).astype(np.float32)

    def high_target(self, intercept_y):
        emb=self.platonic.encode(self.world_state(bx=38, by=intercept_y))
        return np.concatenate([np.array([intercept_y/self.H*2-1, 0.0],dtype=np.float32), emb]).astype(np.float32)

    def step_env(self):
        # simple opponent
        self.ai_y += np.clip(self.ball_y - self.ai_y, -4.0, 4.0)
        # HC memory tracking: last visible state + steps since seen
        if self.ball_visible():
            self.last_vis=(self.ball_x,self.ball_y,self.ball_vx,self.ball_vy); self.hidden_steps=0
        else:
            self.hidden_steps+=1

        # HIGH model (abstract, every 10 frames): choose subgoal
        if self.frame % 10 == 0:
            self.high_pred = self.high.predict(self.high_obs())
            sg = float(np.clip((self.high_pred[0]*0.5+0.5)*self.H, 30, self.H-30))
            self.subgoal_y = sg
            if sg < self.H*0.33: self.subgoal_name="TOP"
            elif sg > self.H*0.66: self.subgoal_name="BOTTOM"
            else: self.subgoal_name="MID"

        # LOW model (fast): predict/control to reach subgoal
        pred = self.low.predict(self.low_obs())
        self.last_pred = pred
        pred_by = float(np.clip((pred[0]*0.5+0.5)*self.H, 0, self.H))
        self.low_pred_by = pred_by
        # TRUE intercept: training label + display only, NOT used for control (computed always, incl. hidden)
        bx,by,vx,vy=self.ball_x,self.ball_y,self.ball_vx,self.ball_vy
        for _ in range(1200):
            if vx<0 and bx<=30+self.PW+self.BALL_R: break
            bx+=vx; by+=vy
            if by<=self.BALL_R: by=self.BALL_R; vy=abs(vy)
            if by>=self.H-self.BALL_R: by=self.H-self.BALL_R; vy=-abs(vy)
            if bx>=self.W-30-self.BALL_R: vx=-abs(vx)
        self.true_intercept_y = float(np.clip(by,0,self.H))
        if self.ball_visible():
            self.sim={"bx":self.ball_x,"by":self.ball_y,"vx":self.ball_vx,"vy":self.ball_vy}
        # Train HIGH on true intercept even when hidden (teacher label only; obs stays masked)
        if self.frame%10==0 and self.ball_vx<0:
            self.high.learn(self.high_obs(), self.high_target(self.true_intercept_y), pred=self.high_pred, punish=True)
        # HC episodic memory: store (teacher) every 2nd step; retrieve competitively when hidden
        if self.frame % 2 == 0:
            self._hc_store(self.ball_y, self.true_intercept_y)
        self._hc_query()
        # Build memory-believed trajectory always (visible: from current state; hidden: from last seen)
        if self.frame % 15 == 0:
            self._hc_build_path()
        # WORLD MODEL USES MAPMEM MEMORY: parametric LOW pred memory-augmented by HC retrieval (confidence-weighted)
        self.hc_err_px = abs(self.hc_pred_by - self.ball_y) if self.hc_pred_by is not None else None
        # Online trust: compare HC vs LOW recent errors (teacher true ball_y, as in training labels)
        low_err_now = abs(pred_by - self.ball_y)
        if self.hc_err_px is not None:
            self.hc_err_ema = self.hc_err_px if self.hc_err_ema is None else 0.98*self.hc_err_ema + 0.02*self.hc_err_px
            self.low_err_ema = low_err_now if self.low_err_ema is None else 0.98*self.low_err_ema + 0.02*low_err_now
            denom = (self.hc_err_ema + self.low_err_ema)
            self.mem_trust = float(self.low_err_ema/denom) if denom > 1e-9 else 0.5
        self.wm_pred_by = pred_by; self.wm_source = "LOW"; self.wm_conf = 0.0
        if self.hc_pred_by is not None and self.hc_dist is not None and self.hc_dist < 0.6:
            conf = float(np.clip(1.0 - self.hc_dist/0.6, 0.0, 1.0)); self.wm_conf = conf
            # agreement: top-5 slots disagreeing (large spread) -> trust memory less
            agreement = float(np.clip(1.0 - (self.hc_spread or 0.0)/60.0, 0.0, 1.0))
            trust_factor = 0.4 + 0.6*self.mem_trust
            w_mem = min(0.8, (0.35 + 0.65*conf) * agreement * trust_factor)  # capped: bad memory can't fully poison
            self.wm_pred_by = w_mem*self.hc_pred_by + (1.0-w_mem)*pred_by
            self.wm_source = f"MAPMEM-HC(w={w_mem:.2f})"
        self.final_pred_by = self.wm_pred_by
        # Control from WORLD MODEL (memory-augmented) predictions
        heading_left = (self.ball_vx < 0) if self.ball_visible() else (self.last_vis[2] < 0 if self.last_vis else False)
        if heading_left:
            target = 0.85*self.subgoal_y + 0.15*self.wm_pred_by
        else:
            target = self.wm_pred_by
        if not self.ball_visible() and self.hc_intercept is not None:
            # pred target = end of memory-believed path (fallback: slot intercept)
            mem_intercept = self.hc_path[-1][1] if getattr(self,'hc_path',None) else self.hc_intercept
            target = 0.85*mem_intercept + 0.15*self.subgoal_y
        self.pred_y=float(np.clip(target,0,self.H))
        self.paddle_y += np.clip(self.pred_y-self.paddle_y,-6.5,6.5)
        self.paddle_y=float(np.clip(self.paddle_y,self.PH/2,self.H-self.PH/2))

        # move ball
        self.ball_x+=self.ball_vx; self.ball_y+=self.ball_vy
        if self.ball_y<=self.BALL_R and self.ball_vy<0: self.ball_y=self.BALL_R; self.ball_vy*=-1
        if self.ball_y>=self.H-self.BALL_R and self.ball_vy>0: self.ball_y=self.H-self.BALL_R; self.ball_vy*=-1
        if self.ball_x>=self.W-30-self.BALL_R and self.ball_vx>0:
            if abs(self.ball_y-self.ai_y)<=self.PH/2+self.BALL_R:
                self.ball_x=self.W-30-self.BALL_R; self.ball_vx=-abs(self.ball_vx)*1.02
                self.ball_vy=np.clip(self.ball_vy+((self.ball_y-self.ai_y)/(self.PH/2))*2.0,-7,7)
        if self.ball_x<=30+self.BALL_R and self.ball_vx<0:
            if abs(self.ball_y-self.paddle_y)<=self.PH/2+self.BALL_R:
                self.ball_x=30+self.BALL_R; self.ball_vx=abs(self.ball_vx)*1.02
                self.ball_vy=np.clip(self.ball_vy+((self.ball_y-self.paddle_y)/(self.PH/2))*2.5,-7,7)
                self.hits+=1
                self.low.learn(self.low_obs(), self.low_target(), pred=self.last_pred, punish=False)
                self.high.learn(self.high_obs(), self.high_target(self.ball_y), pred=self.high_pred, punish=False)
        if self.ball_x < -20:
            self.score_r+=1; self.misses+=1
            self.low.learn(self.low_obs(), self.low_target(), pred=self.last_pred, punish=True)
            self.high.learn(self.high_obs(), self.high_target(self.ball_y), pred=self.high_pred, punish=True)
            self.reset_ball(direction=1)
        if self.ball_x > self.W+20:
            self.score_l+=1; self.reset_ball(direction=-1)

        # low model learns physics ALWAYS incl. hidden (teacher label; obs masked when hidden -> learns temporal carry in z)
        # target includes next Platonic embedding (world model predicts next embedding)
        if self.frame%4==0:
            self.low.learn(self.low_obs(), self.low_target(), pred=self.last_pred, punish=True)

    def draw(self):
        c=self.canvas; c.delete("all")
        # Clean court only: center dashes, paddles, ball. No overlays on the left.
        for y in range(0,self.H,20): c.create_rectangle(self.W//2-2,y,self.W//2+2,y+10,fill="#23314f",outline="")
        # paddles
        c.create_rectangle(20,self.paddle_y-self.PH/2,20+self.PW,self.paddle_y+self.PH/2,fill="#7cf4a5",outline="")
        c.create_rectangle(self.W-20-self.PW,self.ai_y-self.PH/2,self.W-20,self.ai_y+self.PH/2,fill="#ff8ea1",outline="")
        # ball (or ? when occluded — game state, not an overlay)
        if self.ball_visible():
            c.create_oval(self.ball_x-self.BALL_R,self.ball_y-self.BALL_R,self.ball_x+self.BALL_R,self.ball_y+self.BALL_R,fill="#f7fbff",outline="")
        else:
            c.create_oval(self.ball_x-self.BALL_R-4,self.ball_y-self.BALL_R-4,self.ball_x+self.BALL_R+4,self.ball_y+self.BALL_R+4,outline="#ffcc66",width=2)
            c.create_text(self.ball_x,self.ball_y,text="?",fill="#ffcc66",font=("Consolas",16,"bold"))
        pred_by=float(np.clip((self.last_pred[0]*0.5+0.5)*self.H,0,self.H))
        rate=(self.hits/max(1,self.hits+self.misses))*100
        low_err = abs(pred_by - self.ball_y)
        high_err = abs(self.subgoal_y - self.true_intercept_y) if getattr(self,'true_intercept_y',None) is not None else -1
        true_emb = self.platonic.encode(self.world_state())
        pred_emb = self.last_pred[2:2+EMB_DIM] if len(self.last_pred) >= 2+EMB_DIM else np.zeros(EMB_DIM,dtype=np.float32)
        emb_err = float(np.mean(np.abs(pred_emb - true_emb)))
        self.info.config(text=(
            f"HIERARCHICAL GRM-I (Platonic emb{EMB_DIM} from {self.platonic.source}) | HIGH subgoal={self.subgoal_name} y={self.subgoal_y:.0f} err={high_err:.0f}px pLoss={self.high.platonic_loss:.3f} nm={self.high.neuromod:.2f} | "
            f"LOW pred={pred_by:.0f} ball_y={self.ball_y:.0f} err={low_err:.0f}px emb_err={emb_err:.3f} pLoss={self.low.platonic_loss:.3f} nm={self.low.neuromod:.2f}\n"
            f"hits={self.hits} misses={self.misses} rate={rate:.1f}% | MAPMEM-HC slots={len(self.hc_keys)} pred={self.hc_pred_by if self.hc_pred_by is None else round(self.hc_pred_by)} HCerr={getattr(self,'hc_err_px',None) if getattr(self,'hc_err_px',None) is None else round(self.hc_err_px)}px dist={self.hc_dist if self.hc_dist is None else round(self.hc_dist,2)} | every NLM=AdelicNN | S=save [{self.save_status}]"
        ))
        if self.frame % 6 == 0 and hasattr(self, 'pred_panel'):
            wm_err = abs(self.wm_pred_by - self.ball_y) if getattr(self,'wm_pred_by',None) is not None else -1
            self.pred_panel.config(text=(
                f"WORLD MODEL\nsource: {self.wm_source}\nconf: {self.wm_conf:.2f}\n"
                f"pred_y: {self.wm_pred_by if self.wm_pred_by is None else round(self.wm_pred_by)}\n"
                f"true_y: {round(self.ball_y)}  err: {wm_err:.0f}px\n\n"
                f"LOW (parametric)\npred: {round(pred_by)}  err: {low_err:.0f}px\n"
                f"platonic loss: {self.low.platonic_loss:.3f}\nneuromod: {self.low.neuromod:.2f}  punish: {self.low.punish_count}\n\n"
                f"MAPMEM-HC (memory)\npred: {self.hc_pred_by if self.hc_pred_by is None else round(self.hc_pred_by)}\n"
                f"err: {getattr(self,'hc_err_px',None) if getattr(self,'hc_err_px',None) is None else round(self.hc_err_px)}px  dist: {self.hc_dist if self.hc_dist is None else round(self.hc_dist,2)}\n"
                f"spread: {self.hc_spread if self.hc_spread is None else round(self.hc_spread,1)}px  trust: {self.mem_trust:.2f}\nslots: {len(self.hc_keys)} (bad mem -> LOW takes over)\n\n"
                f"HIGH (subgoal)\ny: {round(self.subgoal_y)} ({self.subgoal_name})  err: {high_err:.0f}px\n"
                f"platonic loss: {self.high.platonic_loss:.3f}\nneuromod: {self.high.neuromod:.2f}  punish: {self.high.punish_count}\n\n"
                f"Rule: wronger pred -> higher platonic loss -> higher neuromod punishment\n"
                f"emb_err(LOW): {emb_err:.3f}\n"
                f"Platonic src: {self.platonic.source}"
            ))

    def loop(self):
        if self.running:
            for _ in range(2): self.step_env(); self.frame+=1
            if self.frame-self.last_save>=2000:
                try: self.save_weights()
                except Exception: pass
            self.draw()
        self.root.after(16,self.loop)

def main():
    app=HierarchicalApp(); app.root.mainloop()

if __name__=='__main__': main()
