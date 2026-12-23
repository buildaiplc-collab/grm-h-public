import numpy as np, random, math, tkinter as tk, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(os.path.dirname(_HERE), 'v2')):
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

random.seed(0); np.random.seed(0)

# --- Pong env (same as earlier occlusion tests) ---
W, H = 20, 12
ACTIONS = [-1, 0, 1]
ACT_NAME = {-1: 'DOWN', 0: 'STAY', 1: 'UP'}

def reset_pong():
    return {'bx': W // 2, 'by': H // 2, 'vx': 1, 'vy': random.choice([-1, 1]),
            'py': H // 2, 'r': 0, 'maxr': 0, 'hits': 0, 'miss': 0}

def step_env(s, a):
    py = int(np.clip(s['py'] + a, 1, H - 2))
    bx, by, vx, vy = s['bx'] + s['vx'], s['by'] + s['vy'], s['vx'], s['vy']
    if by <= 0: by, vy = -by, -vy
    if by >= H - 1: by, vy = 2 * (H - 1) - by, -vy
    if bx >= W - 1: bx, vx = 2 * (W - 1) - bx, -abs(vx)
    hits, miss, r = s['hits'], s['miss'], s['r']
    if bx <= 1:
        if abs(by - py) <= 1:
            bx, vx = 2 - bx, abs(vx); r += 1; hits += 1
        else:
            miss += 1; r = 0
            bx, by, vx, vy = W // 2, H // 2, 1, random.choice([-1, 1])
    return {'bx': int(np.clip(bx, 0, W - 1)), 'by': int(np.clip(by, 0, H - 1)),
            'vx': int(np.clip(vx, -1, 1)), 'vy': int(np.clip(vy, -1, 1)),
            'py': py, 'r': r, 'maxr': max(s['maxr'], r), 'hits': hits, 'miss': miss}

def visible_for_state(s):
    # critical occlusion: ball hidden while approaching paddle (agent gets no ball coords)
    return not (s['vx'] < 0 and s['bx'] < 10)

# --- HDC ---
HD = 1024
_rng = np.random.default_rng(0)
RP = _rng.standard_normal((7, HD)).astype(np.float32) / math.sqrt(7)
TOK = {}
for sym in ['DOWN', 'STAY', 'UP', 'HIDDEN']:
    TOK[sym] = np.where(_rng.standard_normal(HD) > 0, 1.0, -1.0).astype(np.float32)

def hdc_obs(obs7):
    h = np.asarray(obs7, dtype=np.float32) @ RP
    return np.where(h >= 0, 1.0, -1.0).astype(np.float32)

def hdc_action(a):
    return TOK[ACT_NAME[int(a)]].copy()

def bind(a, b):
    return a * b

def bundle(vecs):
    s = np.sum(vecs, axis=0)
    return np.where(s >= 0, 1.0, -1.0).astype(np.float32)

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def p_prefix(hv, p=5, K=3):
    chunks = np.array_split(hv.astype(np.float32), K)
    return tuple(int(np.clip(round((np.tanh(float(np.mean(c))) * 0.5 + 0.5) * (p - 1)), 0, p - 1)) for c in chunks)

# --- Adelic world model (real key + p-adic routing) with prediction-error writes ---
class AdelicWorldModel:
    def __init__(self):
        self.mem = {}
    def predict_next(self, hv, action):
        key = bind(hv, hdc_action(action))
        pref = p_prefix(key)
        bucket = self.mem.get(pref)
        if not bucket:
            if not self.mem:
                return None, 1.0, 1
            pref = min(self.mem.keys(), key=lambda mk: sum(abs(a - b) for a, b in zip(mk, pref)))
            bucket = self.mem[pref]
        rk = key[:64]
        best, bests, ticks = None, -1e9, 1
        for rk2, act2, nh, cnt in bucket:
            if act2 != action: continue
            sc = cos(rk, rk2) + 0.001 * cnt
            if sc > bests: bests, best = sc, nh
        if best is None or bests < 0.2:
            ticks = 3
            for rk2, act2, nh, cnt in bucket:
                sc = cos(rk, rk2) + (0.05 if act2 == action else -0.2) + 0.001 * cnt
                if sc > bests: bests, best = sc, nh
        elif bests < 0.5:
            ticks = 2
        conf = max(0.0, min(1.0, (bests + 1) / 2)) if best is not None else 0.0
        return best, 1.0 - conf, ticks
    def observe(self, hv, action, next_hv):
        key = bind(hv, hdc_action(action))
        pred, err, ticks = self.predict_next(hv, action)
        pref = p_prefix(key); rk = key[:64].copy()
        bucket = self.mem.setdefault(pref, [])
        if pred is None or cos(pred, next_hv) < 0.95:
            found = False
            for i, (rk2, act2, nh2, cnt) in enumerate(bucket):
                if act2 == action and cos(rk2, rk) > 0.85:
                    bucket[i] = (rk2, act2, bundle([nh2, next_hv]), cnt + 1); found = True; break
            if not found:
                bucket.append((rk, action, next_hv.copy(), 1))
                if len(bucket) > 200: del bucket[:len(bucket) - 200]
        return err, ticks

GOAL_HITS = 50

# --- Ours: reward-only learning from scratch (NO expert). Segment reinforcement on hit. ---
class OursLearner:
    name = 'GRM-H (ours)'
    def __init__(self, temporal='advance'):
        self.temporal = temporal  # 'advance' = imagined ball steps forward each hidden tick; 'freeze' = stale last-seen
        self.imagined = None
        self.s = reset_pong()
        self.wm = AdelicWorldModel()
        self.grm1 = GRM1Core(decay_a=0.5, decay_b=0.85) if GRM1Core is not None else None
        self.grm2 = GRM2DeltaState(d_k=32, d_v=32, alpha=0.98, beta=0.85) if GRM2DeltaState is not None else None
        self.policy = {}   # (p-adic prefix, fine key) -> action counts
        self.segment = []  # (key,a) since last hit/miss (eligibility segment)
        self.last_seen = None
        self.steps_total = 0; self.hits = 0; self.misses = 0; self.best_rally = 0
        self.found_step = None
        self.rng = random.Random(7)
        self._prev_hv = None; self._prev_a = None
        self.last_err = 0.0; self.last_ticks = 1; self.last_grm1_norm = 0.0; self.last_grm2_e = 0.0
        self.last_prim = 'BEGIN'; self.last_action = 0; self.last_vis = True
        self.visited_hv = []
    @property
    def done(self):
        return self.found_step is not None
    def _advance_imagined(self, st):
        bx, by, vx, vy = st[0] + st[2], st[1] + st[3], st[2], st[3]
        if by <= 0: by, vy = -by, -vy
        if by >= H - 1: by, vy = 2 * (H - 1) - by, -vy
        if bx >= W - 1: bx, vx = 2 * (W - 1) - bx, -abs(vx)
        if bx <= 1: bx, vx = 2 - bx, abs(vx)
        return (int(np.clip(bx, 0, W - 1)), int(np.clip(by, 0, H - 1)),
                int(np.clip(vx, -1, 1)), int(np.clip(vy, -1, 1)))
    def _input(self, s):
        vis = visible_for_state(s)
        if vis:
            self.last_seen = (s['bx'], s['by'], s['vx'], s['vy'])
            self.imagined = self.last_seen
            obs = np.array([s['bx'] / W, s['by'] / H, s['py'] / H, s['vx'], s['vy'], (s['by'] - s['py']) / H, 1.0], dtype=np.float32)
            fine = ('v', s['bx'], s['by'], s['py'], s['vx'], s['vy'])
        else:
            if self.temporal == 'advance':
                base = self.imagined if self.imagined is not None else (self.last_seen or (W // 2, H // 2, 1, 0))
                base = self._advance_imagined(base)
                self.imagined = base
                ls = base
            else:  # freeze: stale last-seen, no temporal integration
                ls = self.last_seen or (W // 2, H // 2, 1, 0)
            obs = np.array([ls[0] / W, ls[1] / H, s['py'] / H, ls[2], ls[3], (ls[1] - s['py']) / H, 0.0], dtype=np.float32)
            fine = ('h', ls[0], ls[1], s['py'], ls[2], ls[3])  # imagined/last-seen memory; NO hidden coords
        return obs, vis, fine
    def _apply_grm(self, a):
        av = hdc_action(a)
        if self.grm1 is not None:
            mats, _b = self.grm1.matrices_from_vector(av)
            if mats: self.grm1.update_context(mats[0])
            self.last_grm1_norm = float(np.linalg.norm(self.grm1.ctxB))
        if self.grm2 is not None:
            e, _k, _v, _p = self.grm2.surprise(av)
            self.last_grm2_e = float(e)
            self.grm2.update_kv(self.grm2._k(av), self.grm2._v(av))
    def _wm_fallback_action(self, hv):
        best_a, best_err = 0, 1e9
        for cand in ACTIONS:
            _p, err, _t = self.wm.predict_next(hv, cand)
            if err < best_err: best_err, best_a = err, cand
        return best_a
    def step(self, greedy=False):
        if self.done and not greedy:
            return True
        obs, vis, fine = self._input(self.s)
        hv = hdc_obs(obs); pref = p_prefix(hv); key = (pref, fine)
        if self.steps_total % 10 == 0 and len(self.visited_hv) < 4096:
            self.visited_hv.append(hv.copy())
        if self._prev_hv is not None:
            self.wm.observe(self._prev_hv, self._prev_a, hv)
        eps = 0.0 if greedy else max(0.15, 0.9 - 0.01 * self.hits)
        if greedy:
            a = ACTIONS[int(np.argmax(self.policy[key]))] if key in self.policy else self._wm_fallback_action(hv)
        elif key not in self.policy or self.rng.random() < eps:
            a = self.rng.choice(ACTIONS)
        else:
            a = ACTIONS[int(np.argmax(self.policy[key]))]
        _pred, err, ticks = self.wm.predict_next(hv, a)
        self.last_err = float(err); self.last_ticks = int(ticks); self.last_vis = vis
        self.last_prim = f"{'SEE' if vis else 'TRACE'} {ACT_NAME[a]} (CTM t={ticks})"
        self._apply_grm(a)
        self.segment.append((key, a))
        s2 = step_env(self.s, a); self.steps_total += 1
        if s2['hits'] > self.s['hits']:
            self.hits += 1; self.best_rally = max(self.best_rally, s2['r'])
            for (k, aa) in self.segment:
                slot = self.policy.setdefault(k, np.zeros(3, dtype=np.float32)); slot[ACTIONS.index(aa)] += 1.0
            self.segment = []
            if self.hits >= GOAL_HITS and self.found_step is None:
                self.found_step = self.steps_total
        elif s2['miss'] > self.s['miss']:
            self.misses += 1
            for (k, aa) in self.segment[-5:]:
                if k in self.policy:
                    slot = self.policy[k]; slot[ACTIONS.index(aa)] = max(0.0, slot[ACTIONS.index(aa)] - 1.0)
            self.segment = []
        self.s = s2; self._prev_hv = hv; self._prev_a = a; self.last_action = a
        return self.done

class RandomLearner:
    name = 'Random'
    def __init__(self):
        self.s = reset_pong(); self.steps_total = 0; self.found_step = None
        self.hits = 0; self.misses = 0; self.best_rally = 0; self.rng = random.Random(42)
    @property
    def done(self): return self.found_step is not None
    def step(self, greedy=False):
        if self.done and not greedy: return True
        a = self.rng.choice(ACTIONS)
        s2 = step_env(self.s, a); self.steps_total += 1
        if s2['hits'] > self.s['hits']:
            self.hits += 1; self.best_rally = max(self.best_rally, s2['r'])
            if self.hits >= GOAL_HITS and self.found_step is None: self.found_step = self.steps_total
        elif s2['miss'] > self.s['miss']: self.misses += 1
        self.s = s2
        return self.done

class QLearner:
    name = 'Tabular Q'
    def __init__(self):
        self.s = reset_pong(); self.steps_total = 0; self.found_step = None
        self.Q = {}; self.hits = 0; self.misses = 0; self.best_rally = 0
        self.rng = random.Random(123); self.alpha, self.gamma, self.eps = 0.3, 0.9, 0.3
    @property
    def done(self): return self.found_step is not None
    def _state(self, s):
        if visible_for_state(s):
            return ('v', s['bx'] // 4, s['by'] // 2, s['py'] // 2, s['vx'], s['vy'])
        return ('h', s['py'] // 2)
    def _row(self, st):
        return self.Q.setdefault(st, np.zeros(3, dtype=np.float64))
    def step(self, greedy=False):
        if self.done and not greedy: return True
        st = self._state(self.s); q = self._row(st)
        a = ACTIONS[int(np.argmax(q))] if (greedy or self.rng.random() >= self.eps) else self.rng.choice(ACTIONS)
        s2 = step_env(self.s, a); self.steps_total += 1
        hit = s2['hits'] > self.s['hits']; miss = s2['miss'] > self.s['miss']
        if hit:
            self.hits += 1; self.best_rally = max(self.best_rally, s2['r'])
        elif miss:
            self.misses += 1
        r = 1.0 if hit else (-1.0 if miss else -0.01)
        target = r if (hit or miss) else r + self.gamma * float(np.max(self._row(self._state(s2))))
        q[ACTIONS.index(a)] += self.alpha * (target - q[ACTIONS.index(a)])
        self.s = s2
        if self.hits >= GOAL_HITS and self.found_step is None: self.found_step = self.steps_total
        return self.done

def write_pong_belief_embeddings(learner):
    path = os.path.join(_HERE, 'pong_beliefs_embeddings.npz')
    embs = np.stack(learner.visited_hv).astype(np.float32) if learner.visited_hv else np.zeros((0, HD), dtype=np.float32)
    np.savez(path, embeddings=embs,
             steps=np.array([learner.steps_total], dtype=np.int64),
             hits=np.array([learner.hits], dtype=np.int64),
             misses=np.array([learner.misses], dtype=np.int64),
             policy_keys=np.array([len(learner.policy)], dtype=np.int64))
    return path

# --- Tkinter live demo: court (left) + learning race panel (right) ---
CELL = 30
COURT_W, COURT_H = W * CELL, H * CELL
PANEL_W = 380
W_px = COURT_W + PANEL_W
H_px = COURT_H + 150
SPEEDS = [1, 2, 4, 8, 16, 32, 64]
root = tk.Tk()
root.title("GRM-H Pong: learn from scratch -> play (race vs Random / Tabular-Q)")
root.configure(bg='#0f172a')
canvas = tk.Canvas(root, width=W_px, height=H_px, bg='#0f172a', highlightthickness=0)
canvas.pack()

ours = OursLearner(); rand_l = RandomLearner(); q_l = QLearner()
phase = 'learn'
running = {'go': True, 'speed_idx': 3}  # default x8
ball_trail = []

def _cxy(bx, by):
    return (bx * CELL + CELL // 2, by * CELL + CELL // 2)

def _draw_race_panel():
    px = COURT_W + 12; pw = PANEL_W - 24; py = 8; ph = H_px - 16
    canvas.create_rectangle(px, py, px + pw, py + ph, fill='#111827', outline='#475569', width=2)
    canvas.create_text(px + 12, py + 10, anchor='nw', fill='#f8fafc', font=('Consolas', 12, 'bold'),
        text=f"LEARNING RACE to {GOAL_HITS} hits (from scratch)")
    canvas.create_text(px + 12, py + 32, anchor='nw', fill='#94a3b8', font=('Consolas', 9),
        text="reward = hits only. No expert. Ball hidden approaching paddle.")
    rows = [
        ('GRM-H (ours)', ours, '#38bdf8', f"policy={len(ours.policy)} seg-reinforce"),
        ('Random', rand_l, '#f472b6', 'uniform actions'),
        ('Tabular Q', q_l, '#a78bfa', f"states={len(q_l.Q)} coarse bins"),
    ]
    found = [(l.found_step, l.name) for _n, l, _c, _d in rows if l.found_step is not None]
    winner = min(found)[1] if found else None
    ry = py + 58
    for (nm, l, color, detail) in rows:
        canvas.create_text(px + 12, ry, anchor='nw', fill=color, font=('Consolas', 11, 'bold'), text=nm)
        st = f"GOAL {l.found_step}" if l.found_step is not None else "learning..."
        canvas.create_text(px + pw - 12, ry, anchor='ne', fill='#e5e7eb', font=('Consolas', 10), text=st)
        prog = min(1.0, l.hits / GOAL_HITS)
        canvas.create_rectangle(px + 12, ry + 20, px + pw - 12, ry + 34, fill='#1f2937', outline='#374151')
        canvas.create_rectangle(px + 12, ry + 20, px + 12 + int(pw - 24) * prog, ry + 34, fill=color, outline='')
        canvas.create_text(px + 12, ry + 38, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
            text=f"hits={l.hits}/{GOAL_HITS} miss={l.misses} steps={l.steps_total} best_rally={l.best_rally} {detail}")
        ry += 72
    if winner:
        canvas.create_text(px + 12, ry + 4, anchor='nw', fill='#fbbf24', font=('Consolas', 12, 'bold'), text=f"WINNER: {winner}")
        ry += 28
    sp = SPEEDS[running['speed_idx']]
    canvas.create_text(px + 12, ry + 6, anchor='nw', fill='#e5e7eb', font=('Consolas', 10, 'bold'),
        text=f"speed x{sp}  ({2 * sp if phase=='learn' else 1} steps/tick/learner)")
    by = py + ph - 48
    for (label, tag, bx) in [('SLOWER -', 'btn_slower', px + 12), ('FASTER +', 'btn_faster', px + 128), ('PAUSE', 'btn_pause', px + 244)]:
        canvas.create_rectangle(bx, by, bx + 104, by + 32, fill='#1d4ed8', outline='white', width=2, tags=(tag,))
        canvas.create_text(bx + 52, by + 16, text=label, fill='white', font=('Consolas', 10, 'bold'))

def draw():
    canvas.delete('all')
    s = ours.s
    canvas.create_rectangle(0, 0, COURT_W, COURT_H, fill='#052e16', outline='white', width=3)
    # occlusion zone shading (viewer aid: agent sees NO ball here)
    canvas.create_rectangle(0, 0, 10 * CELL, COURT_H, fill='#0f172a', stipple='gray25', outline='')
    canvas.create_text(5 * CELL, 12, text='BALL HIDDEN TO AGENT (bx<10 & moving left)', fill='#e2e8f0', font=('Consolas', 10, 'bold'))
    # centre line
    for yy in range(0, COURT_H, 24):
        canvas.create_line(COURT_W // 2, yy, COURT_W // 2, min(COURT_H, yy + 12), fill='white', width=3)
    # trail
    for (tx, ty) in ball_trail:
        cx, cy = _cxy(tx, ty)
        canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill='#f59e0b', outline='')
    # paddle (ours)
    px0, py0 = 1 * CELL - 6, s['py'] * CELL - CELL // 2
    canvas.create_rectangle(px0, py0, px0 + 12, py0 + CELL, fill='#38bdf8', outline='white', width=2)
    # ball (dim + ? when hidden to agent)
    cx, cy = _cxy(s['bx'], s['by'])
    hidden = not visible_for_state(s)
    canvas.create_oval(cx - 11, cy - 11, cx + 11, cy + 11, fill='#9ca3af' if hidden else 'white', outline='#111827', width=2)
    if hidden:
        canvas.create_text(cx, cy, text='?', fill='#111827', font=('Consolas', 12, 'bold'))
    y0 = COURT_H + 10
    if phase == 'learn':
        canvas.create_text(10, y0, anchor='nw', fill='#fbbf24', font=('Consolas', 11, 'bold'),
            text=f"LEARN FROM SCRATCH (reward only): ours hits={ours.hits} steps={ours.steps_total} agent_sees_ball={ours.last_vis}")
        canvas.create_text(10, y0 + 24, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
            text="Beliefs written live as embeddings -> pong_beliefs_embeddings.npz  |  SLOWER/FASTER buttons or +/- keys")
    else:
        canvas.create_text(10, y0, anchor='nw', fill='#e5e7eb', font=('Consolas', 10),
            text=f"PLAY (learned policy): hits={ours.hits} miss={ours.misses} rally={s['r']} sees_ball={ours.last_vis}")
        canvas.create_text(10, y0 + 22, anchor='nw', fill='#93c5fd', font=('Consolas', 10),
            text=f"arch: HDC | GRM-1 ctx|.|={ours.last_grm1_norm:.2f} GRM-2 surprise={ours.last_grm2_e:.2f} | adelic WM | CTM t={ours.last_ticks} | pred_err={ours.last_err:.2f}")
        canvas.create_text(10, y0 + 44, anchor='nw', fill='#fbbf24', font=('Consolas', 10),
            text=f"thought: {ours.last_prim}")
    _draw_race_panel()

def step():
    global phase
    if not running['go']:
        root.after(120, step); return
    sp = SPEEDS[running['speed_idx']]
    if phase == 'learn':
        for _ in range(2 * sp):
            ours.step(); rand_l.step(); q_l.step()
            if ours.done:
                break
        ours._bt = getattr(ours, '_bt', 0) + 1
        if ours._bt % 5 == 0:
            write_pong_belief_embeddings(ours)
        ball_trail.append((ours.s['bx'], ours.s['by']))
        if len(ball_trail) > 24: ball_trail.pop(0)
        if ours.done:
            print(f"race over: ours found at {ours.found_step} steps (rand={rand_l.found_step} q={q_l.found_step})", flush=True)
            write_pong_belief_embeddings(ours)
            phase = 'play'
            ball_trail.clear()
        draw(); root.after(30, step); return
    # play phase: ours greedy, 1 step/tick scaled by speed delay
    ours.step(greedy=True)
    ball_trail.append((ours.s['bx'], ours.s['by']))
    if len(ball_trail) > 24: ball_trail.pop(0)
    draw()
    root.after(max(15, 120 // sp), step)

def _speed(delta):
    running['speed_idx'] = int(np.clip(running['speed_idx'] + delta, 0, len(SPEEDS) - 1))
    draw()

def on_key(e):
    global ours, rand_l, q_l, phase
    if e.keysym == 'space':
        running['go'] = not running['go']; draw()
    elif e.keysym == 'r':
        ours = OursLearner(); rand_l = RandomLearner(); q_l = QLearner(); phase = 'learn'
        ball_trail.clear(); draw()
    elif e.keysym in ['plus', 'equal']:
        _speed(+1)
    elif e.keysym == 'minus':
        _speed(-1)

def on_click(e):
    for item in canvas.find_overlapping(e.x, e.y, e.x, e.y):
        tags = canvas.gettags(item)
        if 'btn_faster' in tags: _speed(+1); return
        if 'btn_slower' in tags: _speed(-1); return
        if 'btn_pause' in tags: running['go'] = not running['go']; draw(); return

root.bind('<Key>', on_key)
canvas.bind('<Button-1>', on_click)
draw(); root.after(500, step)
root.mainloop()
