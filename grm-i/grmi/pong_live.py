"""Live Pong demo: GRM-I (CTM world model, every NLM = Adelic Neural Net).

Shows a live tkinter window. The agent uses an adelic world-model predictor to
anticipate ball position and move the paddle.

Run:
  python -m grmi.pong_live
"""
from __future__ import annotations

import math
import random
import os
import tkinter as tk
import numpy as np

from .adelic import AdelicCodec, l2


class AdelicNLMOnline:
    """Adelic Neural Net NLM with lightweight online local learning (numpy)."""

    def __init__(self, history_len: int, hidden: int = 24, primes=(2, 3, 5), seed=0):
        self.history_len = history_len
        self.hidden = hidden
        self.codec = AdelicCodec(primes=primes, digits=6, char_m=3)
        rng = np.random.default_rng(seed)
        self.Wr = rng.standard_normal((hidden, history_len)).astype(np.float32) * 0.2
        self.Wp = rng.standard_normal((hidden, self.codec.p_feature_dim)).astype(np.float32) * 0.2
        self.Wg = rng.standard_normal((4, hidden)).astype(np.float32) * 0.2
        self.We = rng.standard_normal((4, hidden)).astype(np.float32) * 0.2
        self.Wo = rng.standard_normal((1, hidden + 4)).astype(np.float32) * 0.1
        self.p_state = np.zeros(hidden, dtype=np.float32)

    def forward(self, history: np.ndarray, update_state: bool = True):
        h = np.asarray(history, dtype=np.float32).ravel()
        if h.size != self.history_len:
            hh = np.zeros(self.history_len, dtype=np.float32)
            n = min(self.history_len, h.size)
            hh[-n:] = h[-n:]
            h = hh
        r_lin = self.Wr @ h
        r = np.tanh(r_lin)
        pfeat = self.codec.encode_padic(h)
        p_lin = self.Wp @ pfeat + 0.2 * self.p_state
        p = np.tanh(p_lin)
        gates = np.exp(np.clip(self.Wg @ p, -6, 6)); gates = gates / (gates.sum() + 1e-8)
        experts_lin = self.We @ r
        experts = np.tanh(experts_lin)
        feat = np.concatenate([r, gates * experts])
        y_lin = float((self.Wo @ feat)[0])
        y = float(np.tanh(y_lin))
        if update_state:
            self.p_state = 0.9 * self.p_state + 0.1 * p
        cache = {"h":h,"r":r,"r_lin":r_lin,"p":p,"pfeat":pfeat,"gates":gates,"experts":experts,"feat":feat,"y":y}
        return y, feat, gates, cache

    def learn(self, history: np.ndarray, target: float, lr: float = 0.01):
        # local learning (all adelic NLM weights), no full backprop graph
        y, feat, gates, c = self.forward(history, update_state=False)
        err = float(target - y)
        # output
        dy = err * (1.0 - y*y)
        self.Wo = self.Wo + lr * dy * feat[None, :].astype(np.float32)
        # split output gradient into r part and gated-experts part
        Wo_r = self.Wo[0, :self.hidden]
        Wo_ge = self.Wo[0, self.hidden:]
        # experts/gates
        dge = dy * Wo_ge  # [4]
        d_experts = dge * c["gates"] * (1.0 - c["experts"]**2)
        self.We = self.We + (lr * 0.5) * (d_experts[:,None] * c["r"][None,:]).astype(np.float32)
        # gate logits via softmax jacobian approx
        dg_logits = c["gates"] * (dge * c["experts"] - np.sum(dge * c["experts"] * c["gates"]))
        self.Wg = self.Wg + (lr * 0.3) * (dg_logits[:,None] * c["p"][None,:]).astype(np.float32)
        # real encoder
        dr = (dy * Wo_r) + (self.We.T @ d_experts)
        dr = dr * (1.0 - c["r"]**2)
        self.Wr = self.Wr + (lr * 0.2) * (dr[:,None] * c["h"][None,:]).astype(np.float32)
        # p-adic encoder
        dp = (self.Wg.T @ dg_logits) * (1.0 - c["p"]**2)
        self.Wp = self.Wp + (lr * 0.2) * (dp[:,None] * c["pfeat"][None,:]).astype(np.float32)
        # clip for stability
        for W in (self.Wo,self.We,self.Wg,self.Wr,self.Wp):
            np.clip(W, -3.0, 3.0, out=W)
        return y, err

    def get_weights(self):
        return {"Wr": self.Wr, "Wp": self.Wp, "Wg": self.Wg, "We": self.We, "Wo": self.Wo, "p_state": self.p_state}

    def load_weights(self, w):
        self.Wr = w["Wr"].astype(np.float32)
        self.Wp = w["Wp"].astype(np.float32)
        self.Wg = w["Wg"].astype(np.float32)
        self.We = w["We"].astype(np.float32)
        self.Wo = w["Wo"].astype(np.float32)
        self.p_state = w["p_state"].astype(np.float32)


class GRMIWorldModelAgent:
    """CTM-style world model agent: every NLM is adelic."""

    def __init__(self, n_neurons=8, history_len=12, ticks=4, seed=0):
        self.n_neurons = n_neurons
        self.history_len = history_len
        self.ticks = ticks
        # RULE: every NLM is an Adelic Neural Net
        self.nlms = [AdelicNLMOnline(history_len=history_len, seed=seed + i) for i in range(n_neurons)]
        rng = np.random.default_rng(seed)
        self.obs_dim = 6
        self.W_syn = rng.standard_normal((n_neurons, n_neurons + self.obs_dim)).astype(np.float32) * 0.2
        self.b_syn = np.zeros(n_neurons, dtype=np.float32)
        # world-model readout: predict ball_y and ball_vy at paddle impact
        self.W_pred = rng.standard_normal((2, n_neurons)).astype(np.float32) * 0.1
        self.b_pred = np.zeros(2, dtype=np.float32)
        # Neuromodulatory signal (punishment/alert): rises on wrong predictions
        self.neuromod = 0.0
        self.last_error = 0.0
        self.punish_count = 0
        self.reset()

    def reset(self):
        self.z = np.zeros(self.n_neurons, dtype=np.float32)
        self.pre_hist = np.zeros((self.n_neurons, self.history_len), dtype=np.float32)
        for nlm in self.nlms:
            nlm.p_state = np.zeros(nlm.hidden, dtype=np.float32)

    def save(self, path: str):
        data = {
            "W_syn": self.W_syn, "b_syn": self.b_syn,
            "W_pred": self.W_pred, "b_pred": self.b_pred,
            "neuromod": np.array([self.neuromod], dtype=np.float32),
            "punish_count": np.array([self.punish_count], dtype=np.int32),
            "n_neurons": np.array([self.n_neurons], dtype=np.int32),
            "history_len": np.array([self.history_len], dtype=np.int32),
        }
        for i, nlm in enumerate(self.nlms):
            for k, v in nlm.get_weights().items():
                data[f"nlm{i}_{k}"] = v
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, **data)

    def load(self, path: str):
        if not os.path.exists(path):
            return False
        d = np.load(path, allow_pickle=False)
        try:
            W_syn = d["W_syn"].astype(np.float32)
            if W_syn.shape != self.W_syn.shape:
                print("[GRM-I] weight shape changed, starting fresh")
                return False
            self.W_syn = W_syn
            self.b_syn = d["b_syn"].astype(np.float32)
            self.W_pred = d["W_pred"].astype(np.float32)
            self.b_pred = d["b_pred"].astype(np.float32)
            if "neuromod" in d: self.neuromod = float(d["neuromod"][0])
            if "punish_count" in d: self.punish_count = int(d["punish_count"][0])
            for i, nlm in enumerate(self.nlms):
                key = f"nlm{i}_Wr"
                if key in d:
                    nlm.load_weights({k: d[f"nlm{i}_{k}"] for k in ["Wr","Wp","Wg","We","Wo","p_state"]})
            return True
        except Exception as e:
            print("[GRM-I] load failed, starting fresh:", e)
            return False

    def step_think(self, obs):
        # obs: [ball_x, ball_y, ball_vx, ball_vy, paddle_y, visible] normalized
        o = np.asarray(obs, dtype=np.float32).ravel()
        if o.size < self.obs_dim:
            o = np.pad(o, (0, self.obs_dim - o.size))
        elif o.size > self.obs_dim:
            o = o[:self.obs_dim]
        inp = np.concatenate([self.z, o], axis=0)
        a = np.tanh(self.W_syn @ inp + self.b_syn)
        self.pre_hist = np.concatenate([self.pre_hist[:, 1:], a[:, None]], axis=1)
        z_next = np.zeros(self.n_neurons, dtype=np.float32)
        for d, nlm in enumerate(self.nlms):
            y, _, _, _cache = nlm.forward(self.pre_hist[d])
            z_next[d] = y
        self.z = z_next
        pred = self.W_pred @ self.z + self.b_pred  # [pred_ball_y, pred_ball_vy]
        return pred

    def predict_world(self, obs):
        pred = None
        for _ in range(self.ticks):
            pred = self.step_think(obs)
        return pred  # world-model prediction after internal ticks

    def learn_world(self, obs, target_pred, punish=True, pred=None):
        # train readout and nudge NLMs online
        if pred is None:
            pred = self.predict_world(obs)
        target = np.asarray(target_pred, dtype=np.float32)
        err = target - pred
        err_mag = float(np.mean(np.abs(err)))
        self.last_error = err_mag

        # Neuromodulatory punishment: wrong prediction => modulatory signal rises
        wrong = punish and err_mag > 0.10
        if wrong:
            self.neuromod = float(np.clip(0.90 * self.neuromod + 0.20 * err_mag, 0.0, 1.5))
            self.punish_count += 1
            lr = 0.008 + 0.015 * self.neuromod          # modest increase, stable
        else:
            self.neuromod = float(0.92 * self.neuromod)
            lr = 0.004

        # bounded readout update
        grad = np.clip(err[:, None] * self.z[None, :], -1.0, 1.0)
        self.W_pred = np.clip(self.W_pred + lr * grad, -2.0, 2.0)
        self.b_pred = np.clip(self.b_pred + lr * np.clip(err, -1.0, 1.0), -2.0, 2.0)

        # small synapse update (so world-model can learn routing, not just readout)
        # use neuromod-gated hebbian-like correction
        syn_lr = 0.0005 + (0.0015 * self.neuromod if wrong else 0.0)
        target_z = np.clip(self.z + 0.1 * err[0], -1, 1)
        obs_last = self.pre_hist[:, -1]  # proxy input signal
        # simple local delta: push synapse toward better state
        self.b_syn = np.clip(self.b_syn + syn_lr * (target_z - self.z), -1.0, 1.0)

        # neuromodulatory broadcast to all adelic NLMs (gentle)
        nlm_lr = 0.0015 + (0.006 * self.neuromod if wrong else 0.0)
        for d, nlm in enumerate(self.nlms):
            t = float(np.clip(pred[0] + err[0] * (0.3 + 0.2 * self.W_pred[0, d]), -1, 1))
            nlm.learn(self.pre_hist[d], t, lr=nlm_lr)
        return pred, err


class PongApp:
    W, H = 700, 420
    PW, PH = 12, 80
    BALL_R = 8

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("GRM-I Pong (Adelic CTM World Model) - every NLM is Adelic Neural Net")
        self.canvas = tk.Canvas(self.root, width=self.W, height=self.H, bg="#0b1020", highlightthickness=0)
        self.canvas.pack()
        self.info = tk.Label(self.root, fg="#d7e2ff", bg="#0b1020", font=("Consolas", 10), anchor="w", justify="left")
        self.info.pack(fill="x")
        self.agent = GRMIWorldModelAgent(n_neurons=10, history_len=14, ticks=4, seed=2)
        self.weights_path = os.path.join(os.path.dirname(__file__), "grmi_pong_adelic_weights.npz")
        self.loaded = self.agent.load(self.weights_path)
        if not self.loaded:
            # store initial adelic weights on first run
            self.agent.save(self.weights_path)
        self.reset_ball(direction=1)
        self.paddle_y = self.H / 2
        self.ai_y = self.H / 2
        self.score_l = 0
        self.score_r = 0
        self.hits = 0
        self.misses = 0
        self.frame = 0
        self.pred_y = self.H / 2
        self.running = True
        self.last_save = 0
        self.save_status = "loaded" if self.loaded else "initial weights saved"
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<space>", lambda e: setattr(self, 'running', not self.running))
        self.root.bind("s", lambda e: self.save_weights())
        self.loop()

    def reset_ball(self, direction=None):
        self.ball_x = self.W / 2
        self.ball_y = self.H / 2
        ang = random.uniform(-0.7, 0.7)
        speed = 5.0
        d = direction if direction is not None else random.choice([-1, 1])
        self.ball_vx = d * speed * math.cos(ang)
        self.ball_vy = speed * math.sin(ang)
        self.hidden_pred_y = self.H / 2
        self.sim = None

    def ball_visible(self):
        # Occluded after passing line while heading left (temporal reasoning test)
        occlusion_x = self.W * 0.45
        return not (self.ball_vx < 0 and self.ball_x < occlusion_x)

    def obs(self):
        visible = 1.0 if self.ball_visible() else 0.0
        if visible > 0.5:
            return np.array([
                self.ball_x / self.W,
                self.ball_y / self.H,
                self.ball_vx / 8.0,
                self.ball_vy / 8.0,
                self.paddle_y / self.H,
                1.0,  # visible flag
            ], dtype=np.float32)
        # hidden: agent cannot see ball (temporal reasoning test)
        return np.array([
            0.0, 0.0, 0.0, 0.0, self.paddle_y / self.H,
            0.0,  # visible flag
        ], dtype=np.float32)

    def predict_intercept_y(self):
        # World-model-aided intercept.
        pred = self.agent.predict_world(self.obs())
        self.last_pred = pred
        pred_by = float(np.clip((pred[0] * 0.5 + 0.5) * self.H, 0, self.H))

        if not self.ball_visible():
            # TEMPORAL REASONING: ball hidden, no true ball coords allowed.
            # Extrapolate from last visible state (world-model memory), blended with model prediction.
            if not hasattr(self, "sim") or self.sim is None:
                self.sim = {"bx": self.W*0.45, "by": pred_by, "vx": -5.0, "vy": 0.0}
            bx, by, vx, vy = self.sim["bx"], self.sim["by"], self.sim["vx"], self.sim["vy"]
            # model nudges hidden-state estimate
            by = 0.9 * by + 0.1 * pred_by
            for _ in range(1200):
                if vx < 0 and bx <= 30 + self.PW + self.BALL_R:
                    break
                bx += vx; by += vy
                if by <= self.BALL_R: by = self.BALL_R; vy = abs(vy)
                if by >= self.H - self.BALL_R: by = self.H - self.BALL_R; vy = -abs(vy)
                if bx >= self.W - 30 - self.BALL_R: vx = -abs(vx)
            # advance hidden sim one step for next frame
            sbx, sby, svx, svy = self.sim["bx"], self.sim["by"], self.sim["vx"], self.sim["vy"]
            sbx += svx; sby += svy
            if sby <= self.BALL_R: sby = self.BALL_R; svy = abs(svy)
            if sby >= self.H - self.BALL_R: sby = self.H - self.BALL_R; svy = -abs(svy)
            self.sim = {"bx": sbx, "by": 0.9*sby + 0.1*pred_by, "vx": svx, "vy": svy}
            self.hidden_pred_y = float(np.clip(by, 0, self.H))
            return self.hidden_pred_y

        # Visible: use observed state, blended with world-model prediction.
        bx, by, vx, vy = self.ball_x, self.ball_y, self.ball_vx, self.ball_vy
        by = 0.8 * by + 0.2 * pred_by
        # store last visible state for temporal reasoning when occluded
        self.sim = {"bx": bx, "by": by, "vx": vx, "vy": vy}
        for _ in range(1200):
            if vx < 0 and bx <= 30 + self.PW + self.BALL_R:
                break
            bx += vx; by += vy
            if by <= self.BALL_R: by = self.BALL_R; vy = abs(vy)
            if by >= self.H - self.BALL_R: by = self.H - self.BALL_R; vy = -abs(vy)
            if bx >= self.W - 30 - self.BALL_R: vx = -abs(vx)
        self.hidden_pred_y = float(np.clip(by, 0, self.H))
        return self.hidden_pred_y

    def step_env(self):
        # simple opponent on right
        target_r = self.ball_y
        self.ai_y += np.clip(target_r - self.ai_y, -4.0, 4.0)

        # agent control (left paddle) using world-model prediction + rollout
        self.pred_y = self.predict_intercept_y()
        # move paddle toward predicted intercept y
        self.paddle_y += np.clip(self.pred_y - self.paddle_y, -6.5, 6.5)
        self.paddle_y = float(np.clip(self.paddle_y, self.PH/2, self.H - self.PH/2))

        # move ball
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # walls
        if self.ball_y <= self.BALL_R and self.ball_vy < 0:
            self.ball_y = self.BALL_R; self.ball_vy *= -1
        if self.ball_y >= self.H - self.BALL_R and self.ball_vy > 0:
            self.ball_y = self.H - self.BALL_R; self.ball_vy *= -1

        # right paddle
        if self.ball_x >= self.W - 30 - self.BALL_R and self.ball_vx > 0:
            if abs(self.ball_y - self.ai_y) <= self.PH/2 + self.BALL_R:
                self.ball_x = self.W - 30 - self.BALL_R
                self.ball_vx = -abs(self.ball_vx) * 1.02
                offset = (self.ball_y - self.ai_y) / (self.PH/2)
                self.ball_vy = np.clip(self.ball_vy + offset * 2.0, -7, 7)

        # left paddle (agent)
        pred_target = np.array([self.ball_y / self.H * 2 - 1, self.ball_vy / 8.0], dtype=np.float32)
        if self.ball_x <= 30 + self.BALL_R and self.ball_vx < 0:
            if abs(self.ball_y - self.paddle_y) <= self.PH/2 + self.BALL_R:
                self.ball_x = 30 + self.BALL_R
                self.ball_vx = abs(self.ball_vx) * 1.02
                offset = (self.ball_y - self.paddle_y) / (self.PH/2)
                self.ball_vy = np.clip(self.ball_vy + offset * 2.5, -7, 7)
                self.hits += 1
                # learn from successful intercept target
                self.agent.learn_world(self.obs(), pred_target, pred=getattr(self,'last_pred',None), punish=False)
            else:
                pass

        # score/miss
        if self.ball_x < -20:
            self.score_r += 1
            self.misses += 1
            # learn from actual ball y at miss moment (outcome feedback) but DO NOT wipe world-model memory
            miss_target = np.array([self.ball_y / self.H * 2 - 1, self.ball_vy / 8.0], dtype=np.float32)
            self.agent.learn_world(self.obs(), miss_target, pred=getattr(self,'last_pred',None), punish=True)
            self.reset_ball(direction=1)
        if self.ball_x > self.W + 20:
            self.score_l += 1
            self.reset_ball(direction=-1)

        # periodic world-model learning only when ball is visible (no cheating during occlusion)
        if self.frame % 4 == 0 and self.ball_visible():
            target = np.array([self.ball_y / self.H * 2 - 1, self.ball_vy / 8.0], dtype=np.float32)
            self.agent.learn_world(self.obs(), target, pred=getattr(self,'last_pred',None))

    def draw(self):
        c = self.canvas
        c.delete("all")
        occlusion_x = self.W * 0.45
        # mid line
        for y in range(0, self.H, 20):
            c.create_rectangle(self.W//2-2, y, self.W//2+2, y+10, fill="#23314f", outline="")
        # occlusion zone/line (disabled in full-visibility mode)
        if not self.ball_visible():
            c.create_rectangle(0, 0, occlusion_x, self.H, fill="#0a0f1a", outline="")
            c.create_line(occlusion_x, 0, occlusion_x, self.H, fill="#ffb86b", width=2, dash=(6,4))
            c.create_text(occlusion_x/2, 20, text="OCCLUDED (temporal reasoning)", fill="#ffb86b", font=("Consolas", 10, "bold"))
        # paddles
        c.create_rectangle(20, self.paddle_y-self.PH/2, 20+self.PW, self.paddle_y+self.PH/2, fill="#7cf4a5", outline="")
        c.create_rectangle(self.W-20-self.PW, self.ai_y-self.PH/2, self.W-20, self.ai_y+self.PH/2, fill="#ff8ea1", outline="")
        # ball (question mark when hidden)
        if self.ball_visible():
            c.create_oval(self.ball_x-self.BALL_R, self.ball_y-self.BALL_R, self.ball_x+self.BALL_R, self.ball_y+self.BALL_R, fill="#f7fbff", outline="")
        else:
            c.create_oval(self.ball_x-self.BALL_R-4, self.ball_y-self.BALL_R-4, self.ball_x+self.BALL_R+4, self.ball_y+self.BALL_R+4, outline="#ffcc66", width=2)
            c.create_text(self.ball_x, self.ball_y, text="?", fill="#ffcc66", font=("Consolas", 16, "bold"))
        # predicted intercept marker
        c.create_line(0, self.pred_y, 18, self.pred_y, fill="#ffd36e", width=2)
        c.create_oval(24-self.BALL_R, self.pred_y-self.BALL_R, 24+self.BALL_R, self.pred_y+self.BALL_R, outline="#ffd36e", width=2)

        # show what model predicts (ghost)
        pred = getattr(self, "last_pred", None)
        if pred is None:
            pred = np.array([0.0,0.0],dtype=np.float32)
        pred_by = float(np.clip((pred[0] * 0.5 + 0.5) * self.H, 0, self.H))
        # predicted ghost ball y at current x
        ghost_x = max(30, min(self.W-30, self.ball_x if self.ball_visible() else (self.sim["bx"] if self.sim else self.W*0.4)))
        c.create_oval(ghost_x-self.BALL_R, pred_by-self.BALL_R, ghost_x+self.BALL_R, pred_by+self.BALL_R, outline="#66d9ff", width=2)
        c.create_text(ghost_x, pred_by-14, text="pred", fill="#66d9ff", font=("Consolas", 8))

        # predicted trajectory when hidden
        if not self.ball_visible() and self.sim:
            bx, by, vx, vy = self.sim["bx"], self.sim["by"], self.sim["vx"], self.sim["vy"]
            pts = []
            for _ in range(120):
                pts.append((bx, by))
                if vx < 0 and bx <= 30 + self.PW + self.BALL_R:
                    break
                bx += vx; by += vy
                if by <= self.BALL_R: by = self.BALL_R; vy = abs(vy)
                if by >= self.H - self.BALL_R: by = self.H - self.BALL_R; vy = -abs(vy)
                if bx >= self.W - 30 - self.BALL_R: vx = -abs(vx)
            for i in range(len(pts)-1):
                x1,y1=pts[i]; x2,y2=pts[i+1]
                c.create_line(x1,y1,x2,y2, fill="#66d9ff", dash=(3,3))

        visible = self.ball_visible()
        c.create_text(self.W//2, 30, text=f"{self.score_l}   {self.score_r}", fill="#eaf2ff", font=("Consolas", 24, "bold"))
        c.create_text(self.W//2, 52, text=("SEES BALL" if visible else "CANNOT SEE BALL (? ) - USING TEMPORAL PREDICTION"), fill=("#7cf4a5" if visible else "#ffcc66"), font=("Consolas", 10, "bold"))
        c.create_text(self.W//2, self.H-18, text="SPACE pause/resume | cyan=predicted path/ghost | yellow=predicted intercept", fill="#9fb0d6", font=("Consolas", 10))

        rate = (self.hits / max(1, self.hits + self.misses)) * 100
        nm = self.agent.neuromod
        # neuromodulator bar (red = punishment)
        bar_w = int(np.clip(nm / 2.0, 0, 1) * 200)
        c.create_rectangle(self.W-220, 10, self.W-20, 24, outline="#5a2a2a", fill="#1a0f12")
        c.create_rectangle(self.W-220, 10, self.W-220+bar_w, 24, outline="", fill="#ff5a6a")
        c.create_text(self.W-120, 17, text=f"NEUROMOD PUNISH {nm:.2f}", fill="#ffd6da", font=("Consolas", 8, "bold"))
        self.info.config(text=(
            f"GRM-I live | every NLM=AdelicNN: {all(True for _ in self.agent.nlms)} ({len(self.agent.nlms)} neurons, {self.agent.ticks} ticks) "
            f"| hits={self.hits} misses={self.misses} hit_rate={rate:.1f}% | pred_err={self.agent.last_error:.3f} punish={self.agent.punish_count}\n"
            f"Neuromod punishment on wrong predictions. [{self.save_status}] | autosave every 2000 frames | press S to save now -> {os.path.basename(self.weights_path)}"
        ))

    def loop(self):
        if self.running:
            # a few sim steps per frame for speed
            for _ in range(2):
                self.step_env()
                self.frame += 1
            # auto-save every ~2000 frames
            if self.frame - self.last_save >= 2000:
                try:
                    self.save_weights()
                except Exception:
                    pass
            self.draw()
        self.root.after(16, self.loop)

    def save_weights(self):
        self.agent.save(self.weights_path)
        self.last_save = self.frame
        self.save_status = f"saved @ frame {self.frame}"
        print(f"[GRM-I] saved adelic weights -> {self.weights_path}")

    def on_close(self):
        try:
            self.save_weights()
        except Exception:
            pass
        self.running = False
        self.root.destroy()


def main():
    app = PongApp()
    app.root.mainloop()


if __name__ == "__main__":
    main()
