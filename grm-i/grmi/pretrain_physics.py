"""Pretrain GRM-I world model on synthetic ball physics (including occlusion)."""
from __future__ import annotations
import random, math, os
import numpy as np
from .pong_live import GRMIWorldModelAgent, PongApp
W, H, BALL_R, PW = PongApp.W, PongApp.H, PongApp.BALL_R, PongApp.PW

def make_traj(seed=0, steps=220):
    random.seed(seed)
    x,y = W/2, H/2
    ang = random.uniform(-0.8,0.8)
    speed = 5.0
    vx = -speed*math.cos(ang)
    vy = speed*math.sin(ang)
    obs=[]; targets=[]; visible=[]
    occlusion_x = W*0.45
    for t in range(steps):
        vis = not (vx < 0 and x < occlusion_x)
        visible.append(vis)
        if vis:
            o=np.array([x/W,y/H,vx/8.0,vy/8.0,0.5,1.0],dtype=np.float32)
        else:
            o=np.array([0.0,0.0,0.0,0.0,0.5,0.0],dtype=np.float32)
        obs.append(o)
        targets.append(np.array([y/H*2-1, vy/8.0],dtype=np.float32))
        # step physics
        x+=vx; y+=vy
        if y<=BALL_R: y=BALL_R; vy=abs(vy)
        if y>=H-BALL_R: y=H-BALL_R; vy=-abs(vy)
        if x>=W-30-BALL_R: vx=-abs(vx)
        if x<=30+PW+BALL_R:
            # bounce/reset
            x=30+PW+BALL_R; vx=abs(vx)
            vy=np.clip(vy+random.uniform(-1,1),-7,7)
    return obs, targets, visible

def main():
    agent = GRMIWorldModelAgent(n_neurons=10, history_len=14, ticks=4, seed=2)
    weights_path = os.path.join(os.path.dirname(__file__), "grmi_pong_adelic_weights.npz")
    # start fresh
    print("Pretraining GRM-I on synthetic ball physics...")
    for epoch in range(40):
        total=0.0; n=0
        for s in range(30):
            obs, targets, visible = make_traj(seed=epoch*1000+s, steps=220)
            agent.reset()
            for t in range(len(obs)):
                pred = agent.predict_world(obs[t])
                # always learn target; this is offline physics pretraining
                # (includes occluded frames so it learns temporal carry-forward)
                agent.learn_world(obs[t], targets[t], pred=pred, punish=True)
                total += float(np.mean(np.abs(targets[t]-pred)))
                n += 1
        print(f"epoch {epoch+1:02d} mean_abs_err={total/max(1,n):.4f} neuromod={agent.neuromod:.3f}")
    agent.save(weights_path)
    print("saved", weights_path)

if __name__ == "__main__":
    main()
