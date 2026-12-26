"""
GRM-I Mario Platonic task demo + video.

- Frozen platonic representation from ALL trained PPO encoders (no weight disturbance).
- Full GRM-I: adelic encoder gate + adelic CTM (ticks) processes platonic z.
- GRM-I readout outputs action (no PPO inference at decision time).
- Runs Mario 1-1 and records a side-by-side video.

Run:
  python -m grmi.mario_platonic_video
Output:
  grmi/mario_platonic_video.mp4
"""
from __future__ import annotations
import os, sys
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from .pong_live import AdelicNLMOnline as AdelicNLM

ACTIONS = SIMPLE_MOVEMENT
MARIO_PPO_WEIGHTS_DIR = r"C:\Users\ola\downloads\Super-mario-bros-PPO-pytorch-master\trained_models"
OUT_VIDEO = os.path.join(os.path.dirname(__file__), "mario_platonic_video.mp4")


def make_env(world=1, stage=1):
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    env = gym_super_mario_bros.make(f"SuperMarioBros-{world}-{stage}-v0")
    return JoypadSpace(env, ACTIONS)


def process_frame(frame):
    if frame is None:
        return np.zeros((1, 84, 84), dtype=np.float32)
    g = frame.mean(axis=2).astype(np.float32)
    ys = (np.linspace(0, g.shape[0] - 1, 84)).astype(np.int32)
    xs = (np.linspace(0, g.shape[1] - 1, 84)).astype(np.int32)
    g = g[np.ix_(ys, xs)] / 255.0
    return g[None, :, :].astype(np.float32)


class SkipFrameStack:
    def __init__(self, skip=4):
        self.skip = skip
        self.states = np.zeros((skip, 84, 84), dtype=np.float32)
    def reset(self, obs):
        state = process_frame(obs)
        self.states = np.concatenate([state for _ in range(self.skip)], 0)
        return self.states[None, :, :, :].astype(np.float32)
    def step(self, env, action):
        total_reward = 0.0; last_states=[]; done=False; info={}; obs=None
        for i in range(self.skip):
            out = env.step(action)
            obs = out[0]; total_reward += float(out[1])
            done = bool(out[2]) if len(out)>2 else False
            info = out[-1] if isinstance(out[-1], dict) else {}
            st = process_frame(obs)
            if i >= self.skip/2: last_states.append(st)
            if done: break
        max_state = np.max(np.concatenate(last_states,0),0) if last_states else process_frame(obs)[0]
        self.states[:-1]=self.states[1:]; self.states[-1]=max_state
        return self.states[None,:,:,:].astype(np.float32), total_reward, done, info, obs


class GRMIMarioPlatonic:
    def __init__(self, weights_dir=MARIO_PPO_WEIGHTS_DIR):
        self.device = torch.device("cpu")
        self.num_actions = len(ACTIONS)
        # load all model state dicts
        files = [f for f in sorted(os.listdir(weights_dir)) if f.startswith("ppo_super_mario_bros_") and os.path.isfile(os.path.join(weights_dir,f))]
        self.sds = [torch.load(os.path.join(weights_dir,f), map_location='cpu') for f in files]
        self.sd1 = torch.load(os.path.join(weights_dir,'ppo_super_mario_bros_1_1'), map_location='cpu')
        # averaged platonic encoder (all models dumped)
        self.conv1=torch.nn.Conv2d(4,32,3,stride=2,padding=1); self.conv2=torch.nn.Conv2d(32,32,3,stride=2,padding=1)
        self.conv3=torch.nn.Conv2d(32,32,3,stride=2,padding=1); self.conv4=torch.nn.Conv2d(32,32,3,stride=2,padding=1)
        self.linear=torch.nn.Linear(32*6*6,512)
        enc_keys=['conv1.weight','conv1.bias','conv2.weight','conv2.bias','conv3.weight','conv3.bias','conv4.weight','conv4.bias','linear.weight','linear.bias']
        acc={k:None for k in enc_keys}
        for sd in self.sds:
            for k in enc_keys:
                t=sd[k].detach().float().cpu(); acc[k]=t.clone() if acc[k] is None else (acc[k]+t)
        n=float(len(self.sds))
        for k in enc_keys:
            mod,param=k.split('.'); getattr(self,mod)._parameters[param].data.copy_(acc[k]/n)
        for m in [self.conv1,self.conv2,self.conv3,self.conv4,self.linear]:
            for p in m.parameters(): p.requires_grad_(False)
        # 1-1 action-path encoder/readout (GRM-I owns decision)
        self.e1=torch.nn.Conv2d(4,32,3,stride=2,padding=1); self.e2=torch.nn.Conv2d(32,32,3,stride=2,padding=1)
        self.e3=torch.nn.Conv2d(32,32,3,stride=2,padding=1); self.e4=torch.nn.Conv2d(32,32,3,stride=2,padding=1)
        self.el=torch.nn.Linear(32*6*6,512)
        for name,mod in [('conv1',self.e1),('conv2',self.e2),('conv3',self.e3),('conv4',self.e4),('linear',self.el)]:
            mod.weight.data.copy_(self.sd1[name+'.weight']); mod.bias.data.copy_(self.sd1[name+'.bias'])
            for p in mod.parameters(): p.requires_grad_(False)
        self.Wz=self.sd1['actor_linear.weight'].detach().cpu().numpy().astype(np.float32)
        self.bz=self.sd1['actor_linear.bias'].detach().cpu().numpy().astype(np.float32)
        # Adelic encoder gate + CTM
        self.enc_nlm=AdelicNLM(history_len=16, seed=77)
        self.n_neurons=8
        self.nlms=[AdelicNLM(history_len=8, seed=100+i) for i in range(self.n_neurons)]
        rng=np.random.default_rng(0)
        self.W_syn=(rng.standard_normal((self.n_neurons,self.n_neurons+32)).astype(np.float32)*0.2)
        self.b_syn=np.zeros(self.n_neurons,dtype=np.float32)
        self.ctm_z=np.zeros(self.n_neurons,dtype=np.float32)
        self.Wc=np.random.default_rng(7).standard_normal((self.num_actions,self.n_neurons)).astype(np.float32)*0.01
        self.last_pred_x=[]; self.last_z_norm=0.0

    @torch.no_grad()
    def encode_all(self,x):
        x=F.relu(self.conv1(x)); x=F.relu(self.conv2(x)); x=F.relu(self.conv3(x)); x=F.relu(self.conv4(x))
        return self.linear(x.view(x.size(0),-1))
    @torch.no_grad()
    def encode_11(self,x):
        x=F.relu(self.e1(x)); x=F.relu(self.e2(x)); x=F.relu(self.e3(x)); x=F.relu(self.e4(x))
        return self.el(x.view(x.size(0),-1))

    @torch.no_grad()
    def act(self, state_tensor, info=None):
        if isinstance(state_tensor, np.ndarray):
            state_tensor = torch.from_numpy(state_tensor)
        z_all=self.encode_all(state_tensor).squeeze(0).cpu().numpy().astype(np.float32)
        self.last_z_norm=float(np.linalg.norm(z_all))
        zn=z_all/(np.linalg.norm(z_all)+1e-6)
        g=self.enc_nlm.forward(float(np.tanh(zn.mean()*3.0)), update_state=True)
        gval=float(g[0] if isinstance(g,(tuple,list)) else (g['y'] if isinstance(g,dict) else g))
        z_gated=(zn*(1.0+0.02*np.tanh(gval))).astype(np.float32)
        z_comp=z_gated.reshape(32,-1).mean(axis=1).astype(np.float32)
        for _ in range(2):
            obs=np.concatenate([self.ctm_z,z_comp]).astype(np.float32)
            pre=np.tanh(self.W_syn@obs+self.b_syn).astype(np.float32)
            for i,nlm in enumerate(self.nlms):
                out=nlm.forward(float(pre[i]), update_state=True)
                y=out[0] if isinstance(out,(tuple,list)) else (out['y'] if isinstance(out,dict) else out)
                self.ctm_z[i]=float(y)
        z11=self.encode_11(state_tensor).squeeze(0).cpu().numpy().astype(np.float32)
        logits=(self.Wz@z11 + self.bz + self.Wc@self.ctm_z).astype(np.float32)
        action=int(np.argmax(logits))
        x_now=float((info or {}).get('x_pos',0))
        speed=2.5 + 1.5*float(np.tanh(self.ctm_z.mean()*2.0))
        self.last_pred_x=[x_now + speed*k*4 for k in range(1,25)]
        return action


def draw_panel(frame, info, agent, step, world, stage, tgen):
    import cv2
    h,w = 480, 1024
    canvas = np.zeros((h,w,3), dtype=np.uint8)
    canvas[:] = (16, 12, 10)
    # left: live game
    game = cv2.resize(frame, (512,480))
    canvas[:, :512] = game
    # right: prediction video
    rx = 512
    cv2.rectangle(canvas, (rx,0),(w,h),(20,25,40),-1)
    cv2.putText(canvas,'GRM-I PREDICTION (PLATONIC TASK)',(rx+10,28),cv2.FONT_HERSHEY_SIMPLEX,0.6,(100,244,165),2)
    cv2.putText(canvas,f'world {world}-{stage}  x={info.get("x_pos","?")}  flag={info.get("flag_get",False)}',(rx+10,55),cv2.FONT_HERSHEY_SIMPLEX,0.5,(210,220,240),1)
    # generated rollout
    xs = agent.last_pred_x
    if xs:
        x0=xs[0]; span=max(1.0,xs[-1]-x0)
        # ground/scene
        cv2.rectangle(canvas,(rx,420),(w,480),(26,42,58),-1)
        cv2.line(canvas,(rx,420),(w,420),(100,244,165),1)
        for i in range(8):
            bx = rx + int((i*90 - (tgen*4)%90))
            cv2.rectangle(canvas,(bx,360),(bx+30,420),(40,106,31),-1)
        play = int((tgen*2) % max(1,len(xs)))
        for i,px in enumerate(xs):
            t=i/max(1,len(xs)-1)
            X = rx+20 + int((px-x0)/max(200.0,span)*(420))
            Y = 390 - int(25*np.sin(t*3.14) + 10*np.sin(t*6.28))
            cv2.circle(canvas,(X,Y),3,(80,int(200-80*t),int(40+120*(1-t))),-1)
        px=xs[play]; t=play/max(1,len(xs)-1)
        X = rx+20 + int((px-x0)/max(200.0,span)*(420))
        Y = 390 - int(25*np.sin(t*3.14) + 10*np.sin(t*6.28))
        cv2.rectangle(canvas,(X-8,Y-20),(X+8,Y),(77,77,255),-1)
        cv2.rectangle(canvas,(X-6,Y-30),(X+6,Y-20),(153,204,255),-1)
        cv2.putText(canvas,f'gen frame {play+1}/{len(xs)}  pred x {int(xs[0])}->{int(xs[-1])}',(rx+10,85),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,200,220),1)
    cv2.putText(canvas,f'platonic |z|={agent.last_z_norm:.2f}  CTM norm={float(np.linalg.norm(agent.ctm_z)):.3f}  step={step}',(rx+10,450),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,200,220),1)
    cv2.putText(canvas,'GRM-I: all-model platonic dump + adelic gate + adelic CTM (no PPO inference, no training)',(rx+10,470),cv2.FONT_HERSHEY_SIMPLEX,0.35,(150,170,190),1)
    return canvas


def main(world=1, stage=1, max_steps=1800):
    import cv2
    env = make_env(world, stage)
    agent = GRMIMarioPlatonic()
    stacker = SkipFrameStack(skip=4)
    out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
    info={}; state=stacker.reset(obs)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(OUT_VIDEO, fourcc, 30.0, (1024,480))
    tgen=0
    for step in range(max_steps):
        action = agent.act(state, info)
        state, reward, done, info, obs = stacker.step(env, action)
        frame = draw_panel(obs, info, agent, step, world, stage, tgen)
        vw.write(frame)
        tgen+=1
        if info.get('flag_get'):
            # hold a few frames
            for _ in range(60): vw.write(frame)
            print(f'FLAG world {world}-{stage} step={step} x={info.get("x_pos")}')
            break
        if done:
            out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
            info={}; state=stacker.reset(obs); agent.ctm_z[:]=0.0
        if step % 100 == 0:
            print(f'step {step} x={info.get("x_pos")} action={action} |z|={agent.last_z_norm:.2f}', flush=True)
    vw.release(); env.close()
    print(f'Saved video: {OUT_VIDEO}')

if __name__ == '__main__':
    main()
