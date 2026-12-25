"""Compare GRM-I (adelic CTM world model, neuromodulatory punishment) vs DQN on Pong.

Run:
  python -m grmi.compare_dqn
"""
from __future__ import annotations

import math
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .pong_live import GRMIWorldModelAgent  # reuses adelic NLM agent


# --- Pong env (headless, same physics as live demo) ---
W, H = 700, 420
PW, PH = 12, 80
BALL_R = 8
ACTIONS = [-1, 0, 1]  # up, stay, down


class PongEnv:
    def __init__(self, seed=0):
        random.seed(seed)
        np.random.seed(seed)
        self.reset()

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
        self.score_l = 0
        self.score_r = 0
        return self.obs()

    def obs(self):
        return np.array([
            self.ball_x / W,
            self.ball_y / H,
            self.ball_vx / 8.0,
            self.ball_vy / 8.0,
            self.paddle_y / H,
            1.0,
        ], dtype=np.float32)

    def step(self, action_idx: int):
        # action controls left paddle
        act = ACTIONS[action_idx]
        self.paddle_y += act * 5.5
        self.paddle_y = float(np.clip(self.paddle_y, PH/2, H - PH/2))

        # opponent
        self.ai_y += np.clip(self.ball_y - self.ai_y, -4.0, 4.0)

        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy
        reward = 0.0
        hit = miss = False

        if self.ball_y <= BALL_R and self.ball_vy < 0:
            self.ball_y = BALL_R; self.ball_vy *= -1
        if self.ball_y >= H - BALL_R and self.ball_vy > 0:
            self.ball_y = H - BALL_R; self.ball_vy *= -1

        # right paddle
        if self.ball_x >= W - 30 - BALL_R and self.ball_vx > 0:
            if abs(self.ball_y - self.ai_y) <= PH/2 + BALL_R:
                self.ball_x = W - 30 - BALL_R
                self.ball_vx = -abs(self.ball_vx) * 1.02
                offset = (self.ball_y - self.ai_y) / (PH/2)
                self.ball_vy = np.clip(self.ball_vy + offset * 2.0, -7, 7)

        # left paddle
        if self.ball_x <= 30 + BALL_R and self.ball_vx < 0:
            if abs(self.ball_y - self.paddle_y) <= PH/2 + BALL_R:
                self.ball_x = 30 + BALL_R
                self.ball_vx = abs(self.ball_vx) * 1.02
                offset = (self.ball_y - self.paddle_y) / (PH/2)
                self.ball_vy = np.clip(self.ball_vy + offset * 2.5, -7, 7)
                reward = 1.0
                hit = True
            else:
                pass

        done = False
        if self.ball_x < -20:
            self.score_r += 1
            reward = -1.0
            miss = True
            self.reset(direction=1)
            done = True
        if self.ball_x > W + 20:
            self.score_l += 1
            self.reset(direction=-1)
            done = True
        return self.obs(), reward, done, {"hit": hit, "miss": miss}


# --- DQN baseline ---
class QNet(nn.Module):
    def __init__(self, obs_dim=5, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )
    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, obs_dim=5, n_actions=3, seed=0):
        torch.manual_seed(seed)
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.q = QNet(obs_dim, n_actions)
        self.tgt = QNet(obs_dim, n_actions)
        self.tgt.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=1e-3)
        self.buf = deque(maxlen=20000)
        self.gamma = 0.99
        self.eps = 1.0
        self.eps_min = 0.05
        self.eps_decay = 0.995
        self.steps = 0

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)[:self.obs_dim]
        if random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q = self.q(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(torch.argmax(q, dim=1).item())

    def push(self, s, a, r, ns, done):
        s = np.asarray(s, dtype=np.float32)[:self.obs_dim]
        ns = np.asarray(ns, dtype=np.float32)[:self.obs_dim]
        self.buf.append((s, a, r, ns, done))

    def train_step(self, batch_size=64):
        if len(self.buf) < batch_size:
            return None
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, done = zip(*batch)
        s = torch.tensor(np.array(s), dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.int64).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32).unsqueeze(1)
        ns = torch.tensor(np.array(ns), dtype=torch.float32)
        done = torch.tensor(done, dtype=torch.float32).unsqueeze(1)
        qsa = self.q(s).gather(1, a)
        with torch.no_grad():
            next_q = self.tgt(ns).max(1, keepdim=True)[0]
            target = r + self.gamma * (1 - done) * next_q
        loss = nn.functional.mse_loss(qsa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.opt.step()
        self.steps += 1
        if self.steps % 200 == 0:
            self.tgt.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def decay(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


# --- GRM-I wrapper for same env interface ---
class GRMIAgentWrapper:
    def __init__(self, seed=0):
        self.agent = GRMIWorldModelAgent(n_neurons=10, history_len=14, ticks=4, seed=seed)
        self.prev_obs = None

    def act(self, obs):
        pred = self.agent.predict_world(obs)
        pred_y = float(np.clip((pred[0] * 0.5 + 0.5) * H, 0, H))
        paddle_y = obs[4] * H
        if pred_y < paddle_y - 6: return 0
        if pred_y > paddle_y + 6: return 2
        return 1

    def observe(self, obs, next_obs, reward, info):
        # world-model target from observed next state
        target = np.array([next_obs[1] * 2 - 1, next_obs[3]], dtype=np.float32)
        # wrong prediction gets punished via neuromodulatory mechanism inside learn_world
        self.agent.learn_world(obs, target)
        if info.get("miss"):
            # extra punishment signal on miss
            miss_target = np.array([next_obs[1] * 2 - 1, next_obs[3]], dtype=np.float32)
            self.agent.learn_world(obs, miss_target)

    def decay(self):
        pass


def run_agent(name, make_agent, episodes=200, max_steps=1500, seed=0):
    env = PongEnv(seed=seed)
    agent = make_agent()
    window = deque(maxlen=20)
    rows = []
    for ep in range(episodes):
        obs = env.reset(direction=1)
        hits = misses = reward_sum = 0.0
        for t in range(max_steps):
            a = agent.act(obs)
            next_obs, r, done, info = env.step(a)
            if isinstance(agent, DQNAgent):
                agent.push(obs, a, r, next_obs, done)
                agent.train_step()
            else:
                agent.observe(obs, next_obs, r, info)
            if info.get("hit"): hits += 1
            if info.get("miss"): misses += 1
            reward_sum += r
            obs = next_obs
            # end episode after some points
            if (hits + misses) >= 15:
                break
        agent.decay() if hasattr(agent, 'decay') else None
        hit_rate = hits / max(1, hits + misses)
        window.append(hit_rate)
        if (ep + 1) % 20 == 0 or ep == 0:
            rows.append((ep + 1, hits, misses, hit_rate, sum(window)/len(window), reward_sum))
            print(f"{name:>8} ep={ep+1:3d} hits={hits:2.0f} misses={misses:2.0f} hit_rate={hit_rate*100:5.1f}% avg20={sum(window)/len(window)*100:5.1f}% reward={reward_sum:5.1f}")
    return rows


def main():
    print("=== GRM-I (adelic CTM world model + neuromod punishment) vs DQN ===")
    print(f"Env: Pong W={W} H={H}, actions={ACTIONS}")
    print("GRM-I: 10 adelic NLMs, 4 CTM ticks, world-model prediction + neuromodulatory punishment on wrong predictions")
    print("DQN:   MLP(5,64,64,3), replay=20k, Adam, target net")
    print()

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    grm_rows = run_agent("GRM-I", lambda: GRMIAgentWrapper(seed=0), episodes=200, max_steps=1500, seed=0)

    print()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dqn_rows = run_agent("DQN", lambda: DQNAgent(obs_dim=5, n_actions=3, seed=0), episodes=200, max_steps=1500, seed=0)

    print()
    print("=== Summary (last window) ===")
    g = grm_rows[-1]
    d = dqn_rows[-1]
    print(f"GRM-I final avg20 hit_rate: {g[4]*100:5.1f}%  (ep {g[0]})")
    print(f"DQN   final avg20 hit_rate: {d[4]*100:5.1f}%  (ep {d[0]})")
    print("Note: lightweight comparison (same env, same budget). GRM-I uses online world-model learning; DQN uses replay+TD.")


if __name__ == "__main__":
    main()
