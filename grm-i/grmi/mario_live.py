"""MAPMEM-HC agent playing real Super Mario Bros (gym_super_mario_bros), live.

World model = episodic HC transition memory (no HDC):
  key   = downsampled frame grid + info features (velocity proxy, status)
  value = Δx progress, env reward, coin gain, death
Action selection: for each candidate action, retrieve top-5 similar slots
stored for that action, score = weighted avg reward (+progress bonus).
Epsilon-greedy exploration decays; wrong predictions -> negative reward stored.
Learns from death experiences: recent decisions before death are stored as
death-risk transitions so similar states avoid the same action next time.
Checkpoints: saves/loads memory + stats every checkpoint (death/flag/episode).

Run live:  python -m grmi.mario_live
Headless:  python -m grmi.mario_live --test
"""
from __future__ import annotations
import sys, random, os
import numpy as np

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "mario_mapmem_checkpoint.npz")

ACTIONS = [[], ["right"], ["right", "A"], ["A"], ["right", "B"], ["right", "A", "B"]]
ACTION_NAMES = ["noop", "RIGHT", "RIGHT+JUMP", "JUMP", "RUN", "RUN+JUMP"]


def make_env():
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    env = gym_super_mario_bros.make("SuperMarioBros-v0")
    return JoypadSpace(env, ACTIONS)


def frame_features(frame, info):
    """frame [240,256,3] -> key vector: 12x16 grid means + info features."""
    g = frame.mean(axis=2).astype(np.float32)  # [240,256]
    # block-mean to [12,16]
    g = g.reshape(12, 20, 16, 16).mean(axis=(1, 3)) / 255.0  # [12,16]
    info_f = np.array([
        info.get("x_pos", 0) % 64 / 64.0,
        info.get("y_pos", 0) / 240.0,
        info.get("status_value", 0) / 2.0,
    ], dtype=np.float32)
    return np.concatenate([g.ravel(), info_f]).astype(np.float32)


class HCAgent:
    def __init__(self, seed=0):
        random.seed(seed); np.random.seed(seed)
        self.slots = [[] for _ in ACTIONS]      # per-action list of keys
        self.vals = [[] for _ in ACTIONS]       # per-action list of values [reward, dx, died]
        self._cache = [None]*len(ACTIONS); self._dirty = [True]*len(ACTIONS)
        self.eps = 0.30
        self.last_info = {}
        self.episode = 1
        self.wins = 0
        self.deaths = 0
        self.checkpoints = 0
        self.best_x = 0
        self.recent = []  # recent (key, action, rew, dx) for death-cause learning
        self.loaded = self.load_checkpoint()

    def _arrays(self, a):
        if self._dirty[a] or self._cache[a] is None:
            if self.slots[a]:
                self._cache[a] = (np.stack(self.slots[a]), np.stack(self.vals[a]))
            else:
                self._cache[a] = (None, None)
            self._dirty[a] = False
        return self._cache[a]

    def store(self, key, action, value):
        v = np.asarray(value, dtype=np.float32)
        copies = 3 if v[2] > 0 else 1  # death experiences weighted x3: "last time I died here"
        for _ in range(copies):
            self.slots[action].append(key); self.vals[action].append(v)
        self._dirty[action] = True
        if len(self.slots[action]) > 12000:
            self.slots[action] = self.slots[action][-10000:]; self.vals[action] = self.vals[action][-10000:]

    def predict_action_value(self, key, action):
        K, V = self._arrays(action)
        if K is None: return None, 1e9
        d = np.linalg.norm(K - key, axis=1)
        if len(d) > 5:
            idx = np.argpartition(d, 5)[:5]; idx = idx[np.argsort(d[idx])]
        else:
            idx = np.argsort(d)
        w = 1.0/(d[idx]+0.05); w = w/w.sum()
        pred = (V[idx]*w[:, None]).sum(0)
        return pred, float(d[idx[0]])

    def choose(self, key):
        if random.random() < self.eps:
            a = random.randrange(len(ACTIONS))
            return a, "explore", 1e9, None
        best, best_s, best_d, best_p = 1, -1e18, 1e9, None
        priors = [0.0, 0.3, 0.25, 0.1, 0.35, 0.3]
        for a in range(len(ACTIONS)):
            pred, dist = self.predict_action_value(key, a)
            if pred is None:
                s = priors[a]
            else:
                # reward + progress - predicted death risk (from similar past deaths). Avoid repeating deaths.
                s = float(pred[0]) + 0.02*float(pred[1]) - 4.0*float(pred[2]) + priors[a]*0.05
            if s > best_s: best, best_s, best_d, best_p = a, s, dist, pred
        src = "HCmem" if best_p is not None else "prior"
        return best, src, best_d, best_p

    def decay_eps(self):
        self.eps = max(0.05, self.eps*0.97)

    def note_decision(self, key, action, rew, dx):
        self.recent.append((np.asarray(key, dtype=np.float32), int(action), float(rew), float(dx)))
        if len(self.recent) > 24:
            self.recent = self.recent[-24:]

    def learn_from_death(self):
        """Store recent decisions leading to death as bad experiences.
        This teaches: 'at this time/state I did action X and died -> avoid X there'."""
        if not self.recent: return 0
        n = 0
        # Mark last decisions as increasingly responsible for the death.
        tail = self.recent[-12:]
        for i, (key, action, rew, dx) in enumerate(tail):
            severity = (i + 1) / len(tail)  # later steps closer to death => stronger
            death_value = [min(float(rew), -1.0) * severity - 2.0 * severity, float(dx) * (1.0 - 0.5 * severity), 1.0]
            # Store multiple copies for stronger memory of death-causing context.
            copies = 2 + int(3 * severity)
            v = np.asarray(death_value, dtype=np.float32)
            for _ in range(copies):
                self.slots[action].append(key); self.vals[action].append(v)
            self._dirty[action] = True
            n += copies
        for a in range(len(ACTIONS)):
            if len(self.slots[a]) > 12000:
                self.slots[a] = self.slots[a][-10000:]; self.vals[a] = self.vals[a][-10000:]
                self._dirty[a] = True
        self.recent = []
        return n

    def checkpoint_path(self, name=None):
        if name:
            return os.path.join(os.path.dirname(__file__), name)
        return WEIGHTS_PATH

    def save_checkpoint(self, reason="manual", name=None):
        path = self.checkpoint_path(name)
        payload = {
            "eps": np.array([self.eps], dtype=np.float32),
            "episode": np.array([self.episode], dtype=np.int32),
            "wins": np.array([self.wins], dtype=np.int32),
            "deaths": np.array([self.deaths], dtype=np.int32),
            "checkpoints": np.array([self.checkpoints], dtype=np.int32),
            "best_x": np.array([self.best_x], dtype=np.int32),
            "reason": np.array([reason]),
        }
        for a in range(len(ACTIONS)):
            if self.slots[a]:
                payload[f"k_{a}"] = np.stack(self.slots[a]).astype(np.float32)
                payload[f"v_{a}"] = np.stack(self.vals[a]).astype(np.float32)
            else:
                payload[f"k_{a}"] = np.zeros((0, 195), dtype=np.float32)
                payload[f"v_{a}"] = np.zeros((0, 3), dtype=np.float32)
        np.savez(path, **payload)
        self.checkpoints += 1
        return path

    def load_checkpoint(self, path=None):
        path = path or WEIGHTS_PATH
        if not os.path.exists(path):
            return False
        try:
            data = np.load(path, allow_pickle=True)
            for a in range(len(ACTIONS)):
                k = data.get(f"k_{a}")
                v = data.get(f"v_{a}")
                if k is not None and len(k):
                    self.slots[a] = [k[i].astype(np.float32) for i in range(len(k))]
                    self.vals[a] = [v[i].astype(np.float32) for i in range(len(v))]
                    self._dirty[a] = True
            if "eps" in data: self.eps = float(data["eps"][0])
            if "episode" in data: self.episode = int(data["episode"][0])
            if "wins" in data: self.wins = int(data["wins"][0])
            if "deaths" in data: self.deaths = int(data["deaths"][0])
            if "checkpoints" in data: self.checkpoints = int(data["checkpoints"][0])
            if "best_x" in data: self.best_x = int(data["best_x"][0])
            print(f"[mario] loaded checkpoint {path} slots={sum(len(s) for s in self.slots)} ep={self.episode} best_x={self.best_x}", flush=True)
            return True
        except Exception as e:
            print("[mario] checkpoint load failed:", e, flush=True)
            return False


def run_episode_headless(env, agent, max_decisions=800):
    out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
    info = {}
    # get info via a noop step? reset info not returned in this API variant; use defaults
    key = frame_features(obs, info)
    total_r = 0.0; max_x = 0
    for t in range(max_decisions):
        a, src, dist, pred = agent.choose(key)
        rew = 0.0; dx = 0.0; died = 0.0; done = False
        prev_x = info.get("x_pos", 40) if info else 40
        for _ in range(4):  # frame skip 4
            out = env.step(a)
            obs, r = out[0], out[1]
            done = bool(out[2]) if len(out) > 2 else False
            info = out[-1] if isinstance(out[-1], dict) else {}
            rew += float(r)
            if done: break
        dx = float(info.get("x_pos", prev_x) - prev_x)
        max_x = max(max_x, int(info.get("x_pos", 0)))
        died = 1.0 if (info.get("is_dead") or info.get("is_dying")) else 0.0
        agent.store(key, a, [rew, dx, died])
        agent.note_decision(key, a, rew, dx)
        total_r += rew
        if done:
            if died or not info.get("flag_get"):
                agent.learn_from_death()
            break
        key = frame_features(obs, info)
    agent.decay_eps()
    agent.best_x = max(agent.best_x, max_x)
    if info.get("flag_get"):
        agent.wins += 1
    if info.get("is_dead") or info.get("is_dying") or (not info.get("flag_get")):
        # count death-like episode ends as deaths for checkpoint naming/stats
        if not info.get("flag_get"):
            agent.deaths += 1
    agent.episode += 1
    agent.save_checkpoint(reason="episode_end", name="mario_mapmem_checkpoint.npz")
    # also save a numbered checkpoint per episode milestone
    agent.save_checkpoint(reason=f"ep_{agent.episode-1}", name=f"mario_checkpoint_ep{agent.episode-1:04d}.npz")
    return {"reward": total_r, "max_x": max_x, "coins": info.get("coins",0), "flag": bool(info.get("flag_get")), "score": info.get("score",0)}


def test(episodes=60):
    env = make_env(); agent = HCAgent()
    xs = []
    for ep in range(episodes):
        res = run_episode_headless(env, agent)
        xs.append(res["max_x"])
        if (ep+1) % 10 == 0:
            print(f"ep {ep+1:3d} max_x={res['max_x']} coins={res['coins']} flag={res['flag']} eps={agent.eps:.2f} "
                  f"avg_max_x_last10={np.mean(xs[-10:]):.0f} slots={sum(len(s) for s in agent.slots)} "
                  f"best_x={agent.best_x} ckpt={agent.checkpoints}", flush=True)
    print("TEST DONE best_x=", max(xs) if xs else agent.best_x)
    env.close()


def run_live(episodes_cap=None):
    import tkinter as tk
    from PIL import Image, ImageTk
    env = make_env(); agent = HCAgent()
    root = tk.Tk(); root.title("GRM-I MAPMEM-HC playing Super Mario Bros — LIVE")
    canvas = tk.Canvas(root, width=512, height=480, bg="#000", highlightthickness=0); canvas.pack(side="left")
    side = tk.Frame(root, bg="#0b1020", width=340); side.pack(side="right", fill="y")
    tk.Label(side, text="MAPMEM-HC MARIO AGENT", fg="#7cf4a5", bg="#0b1020", font=("Consolas",12,"bold")).pack(pady=6)
    panel = tk.Label(side, text="starting…", fg="#d7e2ff", bg="#0b1020", font=("Consolas",10), anchor="nw", justify="left")
    panel.pack(padx=8, anchor="nw")
    state = {"img":None, "running":True, "last_save":"loaded" if agent.loaded else "new", "last_death_learn":0}
    out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
    info = {}; key = frame_features(obs, info)

    def do_save(reason="manual"):
        p = agent.save_checkpoint(reason=reason, name="mario_mapmem_checkpoint.npz")
        # numbered checkpoint file for this episode/checkpoint event
        cp_name = f"mario_checkpoint_ep{agent.episode:04d}.npz"
        agent.save_checkpoint(reason=reason, name=cp_name)
        state["last_save"] = f"{reason} ep{agent.episode} ({os.path.basename(p)})"
        print(f"[mario] saved checkpoint reason={reason} ep={agent.episode} slots={sum(len(s) for s in agent.slots)}", flush=True)

    def step_decision():
        nonlocal obs, info, key
        a, src, dist, pred = agent.choose(key)
        rew=0.0; prev_x = info.get("x_pos",40) if info else 40; done=False
        for _ in range(4):
            out = env.step(a); obs = out[0]; rew += float(out[1])
            done = bool(out[2]) if len(out)>2 else False
            info = out[-1] if isinstance(out[-1], dict) else {}
            if done: break
        dx = float(info.get("x_pos",prev_x)-prev_x)
        died = 1.0 if (info.get("is_dead") or info.get("is_dying")) else 0.0
        agent.store(key, a, [rew, dx, died])
        agent.note_decision(key, a, rew, dx)
        x_pos = int(info.get("x_pos", 0))
        agent.best_x = max(agent.best_x, x_pos)
        if info.get("flag_get"): agent.wins += 1
        if died: agent.deaths += 1
        if done:
            learned = 0
            if died or not info.get("flag_get"):
                learned = agent.learn_from_death()
                state["last_death_learn"] = learned
            agent.decay_eps()
            reason = "flag_checkpoint" if info.get("flag_get") else ("death" if died else "episode_end")
            do_save(reason=reason)
            agent.episode += 1
            out = env.reset(); obs = out[0] if isinstance(out, tuple) else out; info={}
            agent.recent = []
        key = frame_features(obs, info)
        return a, src, dist, pred, rew, died

    def show(action, src, dist, pred, rew, died):
        img = Image.fromarray(obs).resize((512,480))
        state["img"] = ImageTk.PhotoImage(img)
        canvas.delete("all"); canvas.create_image(0,0,image=state["img"],anchor="nw")
        pred_txt = "—" if pred is None else f"r={pred[0]:.2f} dx={pred[1]:.0f} death_risk={pred[2]:.2f}"
        panel.config(text=(
            f"episode: {agent.episode}   wins: {agent.wins}   deaths: {agent.deaths}\n"
            f"x_pos: {info.get('x_pos','?')}  best_x: {agent.best_x}\n"
            f"coins: {info.get('coins','?')}  score: {info.get('score','?')}\n"
            f"action: {ACTION_NAMES[action]} ({src})  dist={dist if dist>900 else round(dist,2)}\n"
            f"HC predicted: {pred_txt}  last_reward={rew:.2f}\n"
            f"epsilon: {agent.eps:.2f}\nslots: {sum(len(s) for s in agent.slots)}  checkpoints: {agent.checkpoints}\n"
            f"death-learn slots: {state['last_death_learn']}  last_save: {state['last_save']}\n\n"
            f"World model = episodic HC transition memory\n(no HDC). Past death experiences are stored\nas death-risk slots so same action is avoided\nin similar states. S=save checkpoint."
        ))

    def on_close():
        state["running"] = False
        try: do_save(reason="close")
        except Exception: pass
        try: env.close()
        except Exception: pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.bind("s", lambda e: do_save(reason="manual_key"))

    def tick():
        if not state["running"]: return
        r = step_decision(); show(*r)
        root.after(50, tick)
    tick(); root.mainloop()

if __name__ == "__main__":
    if "--test" in sys.argv: test(60)
    else: run_live()
