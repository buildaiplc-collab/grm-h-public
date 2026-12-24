"""ARC-AGI-3 ls20 test: GRM-H frontier/world-model explorer vs PlainFrontier vs Random.

All agents: same view (frame), same available actions, learn from scratch, no game internals.
- Ours: HDC frame encoding + GRM-1 ctx + GRM-2 delta state + adelic world model
  (real key + p-adic prefix routing, prediction-error writes, CTM ticks);
  exploration = untried (frame,action) frontier, 60% min-prediction-error choice.
- PlainFrontier: identical untried-frontier exploration, NO HDC/GRM/world-model.
- Random: uniform available actions.
Run from a dir containing environment_files/ (Arcade downloads ls20 there on first make()).
"""
import os, sys, random, hashlib, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), 'v2')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:
    from grm1_core import GRM1Core
except Exception:
    GRM1Core = None
try:
    from grm2_core import GRM2DeltaState
except Exception:
    GRM2DeltaState = None

from arc_agi import Arcade
from arcengine import GameAction, GameState

ACTION_BY_ID = {e.value: e for e in GameAction}  # GameAction(1)/from_id fail before enum iteration populates the value map

MAX_STEPS = 15000
HD = 1024
_rng = np.random.default_rng(0)
RP = _rng.standard_normal((256, HD)).astype(np.float32) / 16.0
TOK = {a: np.where(_rng.standard_normal(HD) > 0, 1.0, -1.0).astype(np.float32) for a in (1, 2, 3, 4)}

def frame_grid(frame):
    f = frame.frame
    if hasattr(f, 'grid'):
        arr = np.asarray(f.grid)
    elif hasattr(f, 'data'):
        arr = np.asarray(f.data)
    else:
        arr = np.asarray(f)
    if arr.ndim == 3:  # frame stack (n_frames, 64, 64): take latest frame
        arr = arr[-1]
    return arr

def state_hash(grid):
    return hashlib.sha256(np.asarray(grid).astype(np.int64).tobytes()).hexdigest()[:16]

def hdc_frame(grid):
    g = np.asarray(grid, dtype=np.float32).ravel()
    # downsample/truncate to 256 features deterministically (block means over flattened grid)
    if g.size > 256:
        g = g[: (g.size // 256) * 256].reshape(-1, 256).mean(axis=0).astype(np.float32)
    elif g.size < 256:
        g = np.pad(g, (0, 256 - g.size))
    h = (g / 15.0) @ RP
    return np.where(h >= 0, 1.0, -1.0).astype(np.float32)

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def p_prefix(hv, p=5, K=4):
    chunks = np.array_split(hv.astype(np.float32), K)
    return tuple(int(np.clip(round((np.tanh(float(np.mean(c))) * 0.5 + 0.5) * (p - 1)), 0, p - 1)) for c in chunks)

class WM:
    def __init__(self):
        self.mem = {}
    def predict_next(self, hv, a):
        key = hv * TOK[a]
        pref = p_prefix(key)
        bucket = self.mem.get(pref)
        if not bucket:
            if not self.mem: return None, 1.0, 1
            pref = min(self.mem.keys(), key=lambda mk: sum(abs(x - y) for x, y in zip(mk, pref)))
            bucket = self.mem[pref]
        rk = key[:64]; best, bests, ticks = None, -1e9, 1
        for rk2, act2, nh, cnt in bucket:
            if act2 != a: continue
            sc = cos(rk, rk2) + 0.001 * cnt
            if sc > bests: bests, best = sc, nh
        if best is None or bests < 0.2:
            ticks = 3
            for rk2, act2, nh, cnt in bucket:
                sc = cos(rk, rk2) + (0.05 if act2 == a else -0.2) + 0.001 * cnt
                if sc > bests: bests, best = sc, nh
        conf = max(0.0, min(1.0, (bests + 1) / 2)) if best is not None else 0.0
        return best, 1.0 - conf, ticks
    def observe(self, hv, a, nhv):
        key = hv * TOK[a]
        pred, err, ticks = self.predict_next(hv, a)
        pref = p_prefix(key); rk = key[:64].copy()
        bucket = self.mem.setdefault(pref, [])
        if pred is None or cos(pred, nhv) < 0.95:
            found = False
            for i, (rk2, act2, nh2, cnt) in enumerate(bucket):
                if act2 == a and cos(rk2, rk) > 0.85:
                    s = nh2 + nhv
                    bucket[i] = (rk2, act2, np.where(s >= 0, 1.0, -1.0).astype(np.float32), cnt + 1); found = True; break
            if not found:
                bucket.append((rk, a, nhv.copy(), 1))
                if len(bucket) > 200: del bucket[:len(bucket) - 200]
        return err, ticks

def make_env():
    arc = Arcade()
    env = arc.make("ls20", seed=0)
    frame = env.reset()
    return env, frame

class FrontierAgent:
    def __init__(self, use_wm=True, seed=0, guidance=True):
        self.use_wm = use_wm; self.guidance = guidance
        self.rng = random.Random(seed)
        self.visited = set(); self.tried = set()
        self.wm = WM() if use_wm else None
        self.grm1 = GRM1Core(decay_a=0.5, decay_b=0.85) if (use_wm and GRM1Core is not None) else None
        self.grm2 = GRM2DeltaState(d_k=32, d_v=32, alpha=0.98, beta=0.85) if (use_wm and GRM2DeltaState is not None) else None
        self.last_grm2_e = 0.0; self.last_ticks = 1
        self.last_guidance = '-'; self.last_n_untried = 0
    def _apply_grm(self, a):
        av = TOK[int(a)]
        if self.grm1 is not None:
            mats, _b = self.grm1.matrices_from_vector(av)
            if mats: self.grm1.update_context(mats[0])
        if self.grm2 is not None:
            e, _k, _v, _p = self.grm2.surprise(av)
            self.last_grm2_e = float(e)
            self.grm2.update_kv(self.grm2._k(av), self.grm2._v(av))
    def choose(self, grid, avail):
        sh = state_hash(grid); self.visited.add(sh)
        untried = [a for a in avail if (sh, a) not in self.tried]
        hv = hdc_frame(grid) if self.use_wm else None
        self.last_guidance = 'no-wm'
        self.last_n_untried = len(untried)
        if untried and self.rng.random() > 0.25:
            if self.use_wm and self.guidance and self.rng.random() < 0.6 and hv is not None:
                scored = [(self.wm.predict_next(hv, a)[1], a) for a in untried]
                mn = min(s for s, _a in scored)
                best = [a for s, a in scored if s == mn]
                a = self.rng.choice(best)
                self.last_guidance = f'GUIDED minerr={mn:.2f} of {len(untried)} untried'
            else:
                a = self.rng.choice(untried)
                self.last_guidance = f'random-untried ({len(untried)} left)'
        elif untried:
            a = self.rng.choice(untried)
            self.last_guidance = f'random-untried ({len(untried)} left)'
        else:
            # all tried from here: min-error (ours) or random (plain)
            if self.use_wm and hv is not None:
                scored = [(self.wm.predict_next(hv, a)[1], a) for a in avail]
                a = min(scored)[1]
                self.last_guidance = f'fallback minerr={min(scored)[0]:.2f} (none untried)'
            else:
                a = self.rng.choice(avail)
                self.last_guidance = 'random (none untried)'
        self.tried.add((sh, int(a)))
        return int(a), hv, sh

class ActiveInferenceAgent(FrontierAgent):
    """GRM-H chooses actions by active inference (expected free energy), using its
    PREVIOUSLY LEARNED transition model (counts over experienced (state,action)->next).

    G(a) = ambiguity H(P(next|s,a))                      (avoid unpredictable outcomes)
         - 2 * epistemic novelty 1/(1+count(s,a))        (seek informative transitions)
         - pragmatic novelty of predicted next states    (seek unvisited/goal states)
    Unseen (s,a): world-model prediction error is the ambiguity prior.
    Selection is deterministic argmin G (ties broken by agent RNG).
    """
    def __init__(self, seed=0):
        super().__init__(use_wm=True, seed=seed, guidance=False)
        self.trans = {}; self.state_counts = {}; self.goal_states = set(); self.last_G = {}
    def observe_transition(self, prev_sh, a, next_sh, goal=False):
        d = self.trans.setdefault((prev_sh, int(a)), {})
        d[next_sh] = d.get(next_sh, 0) + 1
        self.state_counts[next_sh] = self.state_counts.get(next_sh, 0) + 1
        if goal:
            self.goal_states.add(next_sh)
    def choose(self, grid, avail):
        sh = state_hash(grid); self.visited.add(sh)
        hv = hdc_frame(grid)
        scores = {}
        for a in avail:
            cnt = self.trans.get((sh, int(a)), {})
            tot = sum(cnt.values())
            if tot > 0:
                probs = np.array(list(cnt.values()), dtype=np.float64) / tot
                amb = float(-(probs * np.log(probs + 1e-12)).sum())
                epis = 1.0 / (1.0 + tot)
                prag = sum((c / tot) * (1.0 / (1.0 + self.state_counts.get(ns, 0)) + (2.0 if ns in self.goal_states else 0.0)) for ns, c in cnt.items())
                G = amb - 2.0 * epis - 1.0 * prag
            else:
                err = self.wm.predict_next(hv, int(a))[1]
                G = float(err) - 2.0 - 0.5
            scores[int(a)] = float(G)
        mn = min(scores.values())
        best = [a for a, g in scores.items() if abs(g - mn) < 1e-9]
        a = int(self.rng.choice(best))
        self.last_G = {k: round(v, 3) for k, v in scores.items()}
        self.last_guidance = f'ACTIVE-INFERENCE argminG a={a} G={scores[a]:.2f} all={self.last_G}'
        self.tried.add((sh, int(a)))
        return int(a), hv, sh

def run_agent(kind, max_steps=MAX_STEPS, seed=0, stop_level=0):
    env, frame = make_env()
    grid = frame_grid(frame)
    if kind == 'ours':
        agent = FrontierAgent(use_wm=True, seed=seed, guidance=True)
    elif kind == 'ours_noguide':
        agent = FrontierAgent(use_wm=True, seed=seed, guidance=False)
    elif kind == 'active':
        agent = ActiveInferenceAgent(seed=seed)
    elif kind == 'plain':
        agent = FrontierAgent(use_wm=False, seed=seed, guidance=False)
    else:
        agent = None
    rng = random.Random(123)
    levels_done_at = []
    prev_levels = int(frame.levels_completed)
    prev_hv = None; prev_a = None; prev_sh = None
    t0 = time.time()
    for t in range(1, max_steps + 1):
        avail = list(frame.available_actions) or [1, 2, 3, 4]
        if kind == 'random':
            a = rng.choice(avail); hv = None
        else:
            a, hv, cur_sh = agent.choose(grid, avail)
            if agent.use_wm:
                agent._apply_grm(a)
                if prev_hv is not None:
                    _e, tk = agent.wm.observe(prev_hv, prev_a, hv); agent.last_ticks = tk
        frame = env.step(ACTION_BY_ID[int(a)])
        grid = frame_grid(frame)
        if kind != 'random' and getattr(agent, 'use_wm', False):
            prev_hv, prev_a = hv, a
        lv = int(frame.levels_completed)
        if kind != 'random' and hasattr(agent, 'observe_transition'):
            agent.observe_transition(cur_sh, a, state_hash(grid), goal=(lv > prev_levels))
        if lv > prev_levels:
            levels_done_at.append(t); prev_levels = lv
            print(f"  [{kind}] level {lv} completed at step {t}", flush=True)
            if stop_level and lv >= stop_level:
                print(f"RESULT {{'kind': '{kind}', 'steps': t, 'levels': lv, 'won': False, 'levels_at': {levels_done_at}}}", flush=True)
                return {'kind': kind, 'steps': t, 'levels': lv, 'won': False, 'levels_at': levels_done_at}
        if frame.state == GameState.WIN or lv >= int(frame.win_levels):
            print(f"[{kind}] WIN all levels at step {t} ({time.time()-t0:.0f}s)", flush=True)
            return {'kind': kind, 'steps': t, 'levels': lv, 'won': True, 'levels_at': levels_done_at}
        if frame.state == GameState.GAME_OVER:
            frame = env.reset(); grid = frame_grid(frame)
            if kind != 'random' and getattr(agent, 'use_wm', False): prev_hv = None; prev_a = None
        if t % 3000 == 0:
            extra = f" visited={len(agent.visited)}" if agent is not None else ""
            print(f"  [{kind}] @{t} levels={lv}{extra}", flush=True)
    lv = int(frame.levels_completed)
    extra = {'visited': len(agent.visited)} if agent is not None else {}
    print(f"[{kind}] cap reached: steps={max_steps} levels={lv} {extra} ({time.time()-t0:.0f}s)", flush=True)
    return {'kind': kind, 'steps': max_steps, 'levels': lv, 'won': False, 'levels_at': levels_done_at, **extra}

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which == 'active5':
        for seed in range(5):
            print(f"=== active seed={seed} ===", flush=True)
            r = run_agent('active', max_steps=6000, seed=seed, stop_level=1)
            print(f"ACTIVE seed={seed} {r}", flush=True)
        print("ACTIVE DONE", flush=True)
    elif which == 'ablation':
        # Isolate world-model guidance: ours (guidance on) vs ours_noguide (wm records, random choice) vs plain (no wm)
        for seed in range(5):
            for k in ('ours', 'ours_noguide', 'plain'):
                print(f"=== ablation seed={seed} kind={k} ===", flush=True)
                r = run_agent(k, max_steps=6000, seed=seed, stop_level=1)
                print(f"ABLATION seed={seed} {r}", flush=True)
        print("ABLATION DONE", flush=True)
    else:
        kinds = ['ours', 'plain', 'random'] if which == 'all' else [which]
        for k in kinds:
            print(f"=== {k} ===", flush=True)
            r = run_agent(k)
            print(f"RESULT {r}", flush=True)
        print("ALL DONE", flush=True)
