"""Live comparison: GRM-I (adelic CTM world model + neuromod punishment) vs DQN.

Run:
  python -m grmi.compare_live
"""
from __future__ import annotations

import math
import random
import tkinter as tk
from collections import deque
import numpy as np
import torch

from .pong_live import GRMIWorldModelAgent
from .compare_dqn import DQNAgent, ACTIONS, W, H, PH, BALL_R


class MiniPong:
    def __init__(self, seed=0):
        random.seed(seed)
        self.reset(direction=1)

    def reset(self, direction=None):
        self.ball_x = W / 2
        self.ball_y = H / 2
        ang = random.uniform(-0.7, 0.7)
        speed = 5.0
        d = direction if direction is not None else random.choice([-1, 1])
        self.ball_vx = d * speed * math.cos(ang)
        self.ball_vy = speed * math.sin(ang)
        self.paddle_y = H / 2
        self.ai_y = H / 2
        return self.obs()

    def obs(self):
        return np.array([self.ball_x / W, self.ball_y / H, self.ball_vx / 8.0, self.ball_vy / 8.0, self.paddle_y / H, 1.0], dtype=np.float32)

    def step(self, action_idx: int):
        act = ACTIONS[action_idx]
        self.paddle_y += act * 5.5
        self.paddle_y = float(np.clip(self.paddle_y, PH/2, H - PH/2))
        self.ai_y += np.clip(self.ball_y - self.ai_y, -4.0, 4.0)
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy
        reward = 0.0
        hit = miss = False
        if self.ball_y <= BALL_R and self.ball_vy < 0:
            self.ball_y = BALL_R; self.ball_vy *= -1
        if self.ball_y >= H - BALL_R and self.ball_vy > 0:
            self.ball_y = H - BALL_R; self.ball_vy *= -1
        if self.ball_x >= W - 30 - BALL_R and self.ball_vx > 0:
            if abs(self.ball_y - self.ai_y) <= PH/2 + BALL_R:
                self.ball_x = W - 30 - BALL_R
                self.ball_vx = -abs(self.ball_vx) * 1.02
                offset = (self.ball_y - self.ai_y) / (PH/2)
                self.ball_vy = np.clip(self.ball_vy + offset * 2.0, -7, 7)
        if self.ball_x <= 30 + BALL_R and self.ball_vx < 0:
            if abs(self.ball_y - self.paddle_y) <= PH/2 + BALL_R:
                self.ball_x = 30 + BALL_R
                self.ball_vx = abs(self.ball_vx) * 1.02
                offset = (self.ball_y - self.paddle_y) / (PH/2)
                self.ball_vy = np.clip(self.ball_vy + offset * 2.5, -7, 7)
                reward = 1.0; hit = True
        done = False
        if self.ball_x < -20:
            reward = -1.0; miss = True; self.reset(direction=1); done = True
        if self.ball_x > W + 20:
            self.reset(direction=-1); done = True
        return self.obs(), reward, done, {"hit": hit, "miss": miss}


class GRMIWrapper:
    def __init__(self):
        self.agent = GRMIWorldModelAgent(n_neurons=10, history_len=14, ticks=4, seed=2)
        self.hits = self.misses = 0
        self.recent = deque(maxlen=30)
    def act(self, obs):
        pred = self.agent.predict_world(obs)
        pred_y = float(np.clip((pred[0] * 0.5 + 0.5) * H, 0, H))
        paddle_y = obs[4] * H
        if pred_y < paddle_y - 6: return 0
        if pred_y > paddle_y + 6: return 2
        return 1
    def observe(self, obs, next_obs, reward, info):
        target = np.array([next_obs[1] * 2 - 1, next_obs[3]], dtype=np.float32)
        self.agent.learn_world(obs, target)
        if info.get("hit"): self.hits += 1; self.recent.append(1)
        if info.get("miss"): self.misses += 1; self.recent.append(0); self.agent.learn_world(obs, target)
    @property
    def hit_rate(self): return sum(self.recent)/len(self.recent) if self.recent else 0.0


class DQNWrapper:
    def __init__(self):
        self.agent = DQNAgent(obs_dim=5, n_actions=3, seed=0)
        self.hits = self.misses = 0
        self.recent = deque(maxlen=30)
    def act(self, obs): return self.agent.act(obs)
    def observe(self, obs, next_obs, reward, info):
        # map action back not stored here; handled in loop
        pass
    def observe_transition(self, obs, a, reward, next_obs, done, info):
        self.agent.push(obs, a, reward, next_obs, done)
        self.agent.train_step()
        if info.get("hit"): self.hits += 1; self.recent.append(1)
        if info.get("miss"): self.misses += 1; self.recent.append(0)
    @property
    def hit_rate(self): return sum(self.recent)/len(self.recent) if self.recent else 0.0


class CompareApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("GRM-I (Adelic CTM World Model) vs DQN - Live Pong Comparison")
        self.canvas = tk.Canvas(self.root, width=W*2+40, height=H+120, bg="#0b1020", highlightthickness=0)
        self.canvas.pack()
        self.env_g = MiniPong(seed=1)
        self.env_d = MiniPong(seed=1)
        self.grm = GRMIWrapper()
        self.dqn = DQNWrapper()
        self.running = True
        self.frame = 0
        self.root.bind("<space>", lambda e: setattr(self, 'running', not self.running))
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.loop()

    def draw_panel(self, ox, oy, env, title, color, stats, extra=""):
        c = self.canvas
        c.create_rectangle(ox, oy, ox+W, oy+H, outline="#2a3558", width=2)
        c.create_text(ox+W//2, oy+18, text=title, fill=color, font=("Consolas", 12, "bold"))
        # midline
        for y in range(0, H, 20):
            c.create_rectangle(ox+W//2-2, oy+y, ox+W//2+2, oy+y+10, fill="#23314f", outline="")
        # paddles/ball
        c.create_rectangle(ox+20, oy+env.paddle_y-PH/2, ox+20+12, oy+env.paddle_y+PH/2, fill=color, outline="")
        c.create_rectangle(ox+W-32, oy+env.ai_y-PH/2, ox+W-20, oy+env.ai_y+PH/2, fill="#888", outline="")
        c.create_oval(ox+env.ball_x-BALL_R, oy+env.ball_y-BALL_R, ox+env.ball_x+BALL_R, oy+env.ball_y+BALL_R, fill="#fff", outline="")
        c.create_text(ox+W//2, oy+H+20, text=stats, fill="#d7e2ff", font=("Consolas", 10))
        c.create_text(ox+W//2, oy+H+40, text=extra, fill="#9fb0d6", font=("Consolas", 9))

    def loop(self):
        if self.running:
            for _ in range(2):
                # GRM-I step
                obs = self.env_g.obs()
                a = self.grm.act(obs)
                nobs, r, done, info = self.env_g.step(a)
                self.grm.observe(obs, nobs, r, info)
                # DQN step
                obs2 = self.env_d.obs()
                a2 = self.dqn.act(obs2)
                nobs2, r2, done2, info2 = self.env_d.step(a2)
                self.dqn.observe_transition(obs2, a2, r2, nobs2, done2, info2)
                self.frame += 1
            if self.frame % 300 == 0:
                self.dqn.agent.decay()

        self.canvas.delete("all")
        grm_stats = f"hits={self.grm.hits} misses={self.grm.misses} hit_rate={self.grm.hit_rate*100:.1f}%  neuromod={self.grm.agent.neuromod:.2f}"
        dqn_stats = f"hits={self.dqn.hits} misses={self.dqn.misses} hit_rate={self.dqn.hit_rate*100:.1f}%  eps={self.dqn.agent.eps:.2f}"
        self.draw_panel(10, 40, self.env_g, "GRM-I: Adelic CTM World Model (every NLM=AdelicNN + neuromod punishment)", "#7cf4a5", grm_stats, "Online world-model prediction + punishment on wrong predictions")
        self.draw_panel(W+30, 40, self.env_d, "DQN: MLP + Replay + TD", "#7cb7ff", dqn_stats, "Epsilon-greedy Q-learning baseline")
        self.canvas.create_text((W*2+40)//2, 18, text="SPACE pause/resume | Same Pong env | Left paddle controlled by each agent", fill="#eaf2ff", font=("Consolas", 11, "bold"))
        self.root.after(16, self.loop)

    def on_close(self):
        self.running = False
        self.root.destroy()


def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    app = CompareApp()
    app.root.mainloop()


if __name__ == "__main__":
    main()
