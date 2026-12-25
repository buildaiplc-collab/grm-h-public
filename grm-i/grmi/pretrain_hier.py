"""Pretrain hierarchical GRM-I on synthetic ball physics until predictions accurate.

LOW target: current ball_y/vy. HIGH target: intercept y at left paddle (rollout label).
Ridge readout over adelic features; NLMs frozen during ridge fit (stable features), neuromod still tracked.
"""
from __future__ import annotations
import math, random, os
import numpy as np
from .pong_hierarchical_live import AdelicCTMAgent, W, H, BALL_R, PW, PH

def intercept(bx, by, vx, vy):
    for _ in range(2000):
        if vx < 0 and bx <= 30+PW+BALL_R: break
        bx += vx; by += vy
        if by <= BALL_R: by = BALL_R; vy = abs(vy)
        if by >= H-BALL_R: by = H-BALL_R; vy = -abs(vy)
        if bx >= W-30-BALL_R: vx = -abs(vx)
    return float(np.clip(by, 0, H))

def traj(seed, steps=200):
    random.seed(seed)
    bx, by = W*random.uniform(0.3,0.7), random.uniform(40,H-40)
    ang = random.uniform(-0.8,0.8); sp = 5.0
    vx = random.choice([-1,1])*sp*math.cos(ang); vy = sp*math.sin(ang)
    frames=[]
    for t in range(steps):
        frames.append((bx,by,vx,vy))
        bx+=vx; by+=vy
        if by<=BALL_R: by=BALL_R; vy=abs(vy)
        if by>=H-BALL_R: by=H-BALL_R; vy=-abs(vy)
        if bx>=W-30-BALL_R: vx=-abs(vx)
        if bx<=30+PW+BALL_R: bx=30+PW+BALL_R; vx=abs(vx)
    return frames

def high_obs(bx,by,vx,vy,py=0.5):
    return np.array([bx/W,by/H,vx/8.0,vy/8.0,py,1.0],dtype=np.float32)
def low_obs(bx,by,vx,vy,py_n,subgoal_y):
    return np.array([bx/W,by/H,vx/8.0,vy/8.0,py_n,1.0,subgoal_y/H,(subgoal_y-py_n*H)/H],dtype=np.float32)

def evaluate(high, low, seeds=range(9000,9040)):
    le=[]; he=[]
    for s in seeds:
        high.reset(); low.reset()
        hp=np.array([0.0,0.0],dtype=np.float32); sg=H/2
        for (bx,by,vx,vy) in traj(s):
            if True:
                hp=high.predict(high_obs(bx,by,vx,vy)); sg=float(np.clip((hp[0]*0.5+0.5)*H,0,H))
            lp=low.predict(low_obs(bx,by,vx,vy,0.5,sg))
            le.append(abs(float(np.clip((lp[0]*0.5+0.5)*H,0,H))-by))
            if vx<0: he.append(abs(sg-intercept(bx,by,vx,vy)))
    return float(np.mean(le)), float(np.mean(he))

def save_agents(high, low, path):
    data={}
    for prefix,agent in [("high",high),("low",low)]:
        data[f"{prefix}_W_syn"]=agent.W_syn; data[f"{prefix}_b_syn"]=agent.b_syn
        data[f"{prefix}_W_pred"]=agent.W_pred; data[f"{prefix}_b_pred"]=agent.b_pred
        for i,nlm in enumerate(agent.nlms):
            for k,v in nlm.get_weights().items(): data[f"{prefix}_nlm{i}_{k}"]=v
    np.savez(path,**data)

def main():
    high=AdelicCTMAgent("HIGH",n_neurons=8,history_len=16,ticks=2,obs_dim=6,out_dim=2,seed=10)
    low=AdelicCTMAgent("LOW",n_neurons=10,history_len=14,ticks=4,obs_dim=8,out_dim=2,seed=20)
    path=os.path.join(os.path.dirname(__file__),"grmi_hierarchical_weights.npz")
    print("Pretraining hierarchical GRM-I on synthetic physics...")
    best=(1e9,1e9)
    for epoch in range(25):
        for s in range(epoch*40, epoch*40+40):
            high.reset(); low.reset()
            hp=np.array([0.0,0.0],dtype=np.float32); sg=H/2
            for ti,(bx,by,vx,vy) in enumerate(traj(s)):
                if ti%5==0:
                    hp=high.predict(high_obs(bx,by,vx,vy))
                    sg=float(np.clip((hp[0]*0.5+0.5)*H,0,H))
                    ht=np.array([intercept(bx,by,vx,vy)/H*2-1,0.0],dtype=np.float32)
                    high.learn(high_obs(bx,by,vx,vy), ht, pred=hp, punish=True, update_nlm=False)
                lp=low.predict(low_obs(bx,by,vx,vy,0.5,sg))
                lt=np.array([by/H*2-1, vy/8.0],dtype=np.float32)
                low.learn(low_obs(bx,by,vx,vy,0.5,sg), lt, pred=lp, punish=True, update_nlm=False)
        high._fit_ridge(); low._fit_ridge()
        le,he=evaluate(high,low)
        print(f"epoch {epoch+1:02d} LOW_MAE={le:.1f}px HIGH_MAE={he:.1f}px  (HIGH nm={high.neuromod:.2f} LOW nm={low.neuromod:.2f})")
        if le+he < best[0]+best[1]:
            best=(le,he); save_agents(high,low,path)
        if le<12 and he<40:
            print("TARGET REACHED"); break
    print(f"best LOW_MAE={best[0]:.1f}px HIGH_MAE={best[1]:.1f}px saved={path}")

if __name__=="__main__": main()
