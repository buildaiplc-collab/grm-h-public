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

random.seed(7); np.random.seed(7)

# --- proper maze (recursive backtracker), rendered like a classic maze ---
CELLS = 12
SIZE = 2 * CELLS + 1
grid = [['#'] * SIZE for _ in range(SIZE)]
_rng = random.Random(7)
def _carve():
    visited = {(0, 0)}
    stack = [(0, 0)]
    grid[1][1] = '.'
    while stack:
        cx, cy = stack[-1]
        nbrs = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = cx + dx, cy + dy
            if (nx, ny) not in visited and 0 <= nx < CELLS and 0 <= ny < CELLS:
                nbrs.append((nx, ny))
        if not nbrs:
            stack.pop(); continue
        nx, ny = _rng.choice(nbrs)
        grid[cx + nx + 1][cy + ny + 1] = '.'
        grid[nx * 2 + 1][ny * 2 + 1] = '.'
        visited.add((nx, ny)); stack.append((nx, ny))
_carve()
START = (SIZE - 2, 1)
GOAL = (1, SIZE - 2)           # far end: top-right
ENTRANCE = (SIZE - 1, 1)
EXIT = (0, SIZE - 2)
grid[ENTRANCE[0]][ENTRANCE[1]] = '.'
grid[EXIT[0]][EXIT[1]] = '.'
grid[START[0]][START[1]] = 'S'
grid[GOAL[0]][GOAL[1]] = 'G'
goal = GOAL
ACTIONS = [0, 1, 2, 3]
DIRS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
ACTION_NAMES = {0: 'UP', 1: 'RIGHT', 2: 'DOWN', 3: 'LEFT'}

def reset():
    return {'x': START[0], 'y': START[1], 'steps': 0, 'done': False, 'won': False}

def is_visible(s):
    return s['steps'] == 0

def observe_view(s):
    # small local window only: here + 4 neighbours + radius-2 ring. No global x,y.
    # Entries 0..4 keep the original layout (here, up, right, down, left) for compatibility.
    x, y = s['x'], s['y']
    view = []
    for a in [0, 1, 2, 3]:
        dx, dy = DIRS[a]; nx, ny = x + dx, y + dy
        view.append('#' if not (0 <= nx < SIZE and 0 <= ny < SIZE) else grid[nx][ny])
    ring2 = []
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            if max(abs(dx), abs(dy)) != 2:
                continue
            nx, ny = x + dx, y + dy
            ring2.append('#' if not (0 <= nx < SIZE and 0 <= ny < SIZE) else grid[nx][ny])
    return tuple([grid[x][y]] + view + ring2)

def step_env(s, a):
    if s['done']:
        return s
    dx, dy = DIRS[a]; nx, ny = s['x'] + dx, s['y'] + dy
    if 0 <= nx < SIZE and 0 <= ny < SIZE and grid[nx][ny] != '#':
        x, y = nx, ny
    else:
        x, y = s['x'], s['y']
    won = (x, y) == goal
    done = won or s['steps'] >= 600
    return {'x': x, 'y': y, 'steps': s['steps'] + 1, 'done': done, 'won': won}

# NOTE: no expert/BFS teacher anywhere. The explorer below learns from scratch
# by wandering; the solution is GENERATED from its own successful trajectory
# (loop-pruned) and then generated step-by-step from trace memory at solve time.

# --- HDC encoding (local view only, no x,y) ---
HD = 1024
rng = np.random.default_rng(0)
TOK = {}
for sym in ['.', '#', 'G', 'S', 'UP', 'RIGHT', 'DOWN', 'LEFT', 'HIDDEN', 'BEGIN']:
    TOK[sym] = np.where(rng.standard_normal(HD) > 0, 1.0, -1.0).astype(np.float32)

def hdc_view(obs):
    if obs is None:
        return TOK['HIDDEN'].copy()
    hv = np.zeros(HD, dtype=np.float32)
    names = ['HERE', 'UP', 'RIGHT', 'DOWN', 'LEFT']
    for i, val in enumerate(obs):
        role = TOK.get(names[i], TOK['BEGIN']) if i < len(names) else TOK['BEGIN']
        valhv = TOK.get(str(val), TOK['.'])
        hv += np.roll(role, i * 13) * valhv
    return np.where(hv >= 0, 1.0, -1.0).astype(np.float32)

def hdc_action(a):
    return TOK[ACTION_NAMES[a]].copy()

def bind(a, b):
    return a * b

def bundle(vecs):
    s = np.sum(vecs, axis=0)
    return np.where(s >= 0, 1.0, -1.0).astype(np.float32)

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

# --- Adelic world model (real key + p-adic prefix routing) + prediction error + CTM ---
class AdelicWorldModel:
    def __init__(self):
        self.mem = {}
    def pfx(self, hv, p=5, K=4):
        chunks = np.array_split(hv.astype(np.float32), K)
        return tuple(int(np.clip(round((np.tanh(float(np.mean(c))) * 0.5 + 0.5) * (p - 1)), 0, p - 1)) for c in chunks)
    def predict_next(self, hv, action):
        key = bind(hv, hdc_action(action))
        pref = self.pfx(key)
        bucket = self.mem.get(pref)
        if not bucket:
            if not self.mem:
                return None, 1.0, 0
            pref = min(self.mem.keys(), key=lambda mk: sum(abs(a - b) for a, b in zip(mk, pref)))
            bucket = self.mem[pref]
        rk = key[:64]
        best, bests, ticks = None, -1e9, 1
        for rk2, act2, next_hv, count in bucket:
            if act2 != action:
                continue
            sc = cos(rk, rk2) + 0.001 * count
            if sc > bests:
                bests, best = sc, next_hv
        if best is None or bests < 0.2:
            ticks = 3
            for rk2, act2, next_hv, count in bucket:
                sc = cos(rk, rk2) + (0.05 if act2 == action else -0.2) + 0.001 * count
                if sc > bests:
                    bests, best = sc, next_hv
        elif bests < 0.5:
            ticks = 2
        conf = max(0.0, min(1.0, (bests + 1) / 2)) if best is not None else 0.0
        return best, 1.0 - conf, ticks
    def observe(self, hv, action, next_hv):
        key = bind(hv, hdc_action(action))
        pred, err, ticks = self.predict_next(hv, action)
        pref = self.pfx(key); rk = key[:64].copy()
        bucket = self.mem.setdefault(pref, [])
        if pred is None or cos(pred, next_hv) < 0.95:
            found = False
            for i, (rk2, act2, nh2, count) in enumerate(bucket):
                if act2 == action and cos(rk2, rk) > 0.85:
                    bucket[i] = (rk2, act2, bundle([nh2, next_hv]), count + 1); found = True; break
            if not found:
                bucket.append((rk, action, next_hv.copy(), 1))
                if len(bucket) > 200:
                    del bucket[:len(bucket) - 200]
        return err, ticks

# --- Scratch explorer: random/frontier exploration, relative map by dead reckoning ---
# Input per step: local view ONLY (here + 4 neighbours). No global x,y.
# Internal relative pose starts at (0,0); moves update it via the view's wall info.
class ScratchExplorer:
    def __init__(self):
        self.s = reset()
        self.rel = (0, 0)
        self.map = {}            # rel -> view tuple
        self.visited = set()
        self.visited_true = set()  # display only
        self.goal_rel = None
        self.done = False
        self.steps_total = 0
        self.ep_steps = 0
        self.rng = random.Random(999)
        self.wm = AdelicWorldModel()
        self._prev_hv = None; self._prev_a = None
        self.ep_poses = [(0, 0)]   # this episode's experienced trajectory (for generation)
        self.ep_actions = []
    def step(self):
        if self.done:
            return True
        view = observe_view(self.s)
        self.map[self.rel] = view
        self.visited.add(self.rel)
        self.visited_true.add((self.s['x'], self.s['y']))
        if view[0] == 'G':
            self.goal_rel = self.rel; self.done = True
            return True
        cands = []
        for a, (dx, dy) in DIRS.items():
            if view[1 + a] == '#':
                continue
            cands.append((a, (self.rel[0] + dx, self.rel[1] + dy)))
        hv = hdc_view(view)
        if not cands:
            a, nrel = 0, self.rel
        else:
            unvis = [c for c in cands if c[1] not in self.visited]
            if unvis and self.rng.random() > 0.25:
                if self.rng.random() < 0.6:
                    # GRM-H differentiator: uncertainty reduction = frontier move whose
                    # outcome the world model predicts with LOWEST error (most reducible)
                    scored = [(self.wm.predict_next(hv, ca)[1], ca, nr) for ca, nr in unvis]
                    mn = min(s for s, _ca, _nr in scored)
                    best = [(ca, nr) for s, ca, nr in scored if s == mn]
                    a, nrel = self.rng.choice(best)
                else:
                    a, nrel = self.rng.choice(unvis)
            else:
                a, nrel = self.rng.choice(cands)
        if self._prev_hv is not None:
            self.wm.observe(self._prev_hv, self._prev_a, hv)
        self._prev_hv, self._prev_a = hv, a
        self.s = step_env(self.s, a)
        self.rel = nrel
        self.ep_actions.append(int(a)); self.ep_poses.append(nrel)
        self.steps_total += 1; self.ep_steps += 1
        if self.s['done'] and not self.s['won']:
            self.s = reset(); self.rel = (0, 0); self.ep_steps = 0
            self._prev_hv = None; self._prev_a = None
            self.ep_poses = [(0, 0)]; self.ep_actions = []
        elif self.ep_steps > 1500:
            self.s = reset(); self.rel = (0, 0); self.ep_steps = 0
            self._prev_hv = None; self._prev_a = None
            self.ep_poses = [(0, 0)]; self.ep_actions = []
        return False
    def generated_solution(self):
        # Generate solution FROM OUTPUT: loop-prune the agent's own successful
        # exploration trajectory. No search/planning over a map.
        if self.goal_rel is None:
            return None
        path_poses = [self.ep_poses[0]]
        path_acts = []
        pos_index = {path_poses[0]: 0}
        for a, nxt in zip(self.ep_actions, self.ep_poses[1:]):
            if nxt in pos_index:
                idx = pos_index[nxt]
                path_acts = path_acts[:idx]
                path_poses = path_poses[:idx + 1]
                pos_index = {p: i for i, p in enumerate(path_poses)}
            else:
                path_acts.append(int(a)); path_poses.append(nxt)
                pos_index[nxt] = len(path_poses) - 1
        return path_acts

# --- Competitor AIs for the learning-speed race (same maze, same view sensor, from scratch) ---
class PlainFrontierLearner:
    """Plain frontier explorer WITH relative map, but NO HDC/GRM/world-model.
    Same exploration policy/sensor as the GRM-H explorer; isolates what GRM-H adds."""
    name = 'PlainFrontier'
    def __init__(self, seed=999):
        self.s = reset(); self.rel = (0, 0); self.map = {}; self.visited = set()
        self.visited_true = set(); self.goal_rel = None; self.found_step = None
        self.steps_total = 0; self.ep_steps = 0; self.rng = random.Random(seed)
    @property
    def done(self):
        return self.found_step is not None
    def step(self):
        if self.done:
            return True
        view = observe_view(self.s)
        self.map[self.rel] = view; self.visited.add(self.rel)
        self.visited_true.add((self.s['x'], self.s['y']))
        if view[0] == 'G':
            self.goal_rel = self.rel; self.found_step = self.steps_total; return True
        cands = []
        for a, (dx, dy) in DIRS.items():
            if view[1 + a] == '#': continue
            cands.append((a, (self.rel[0] + dx, self.rel[1] + dy)))
        if not cands:
            a, nrel = 0, self.rel
        else:
            unvis = [c for c in cands if c[1] not in self.visited]
            if unvis and self.rng.random() > 0.25:
                a, nrel = self.rng.choice(unvis)
            else:
                a, nrel = self.rng.choice(cands)
        self.s = step_env(self.s, a); self.rel = nrel
        self.steps_total += 1; self.ep_steps += 1
        if self.s['done'] and not self.s['won']:
            self.s = reset(); self.rel = (0, 0); self.ep_steps = 0
        elif self.ep_steps > 1500:
            self.s = reset(); self.rel = (0, 0); self.ep_steps = 0
        return False

class RandomLearner:
    """Random walk among non-wall neighbours (uses view sensor, no memory/map)."""
    name = 'Random'
    def __init__(self):
        self.s = reset(); self.steps_total = 0; self.found_step = None
        self.visited_true = set(); self.rng = random.Random(42)
    @property
    def done(self):
        return self.found_step is not None
    def step(self):
        if self.done:
            return True
        view = observe_view(self.s)
        self.visited_true.add((self.s['x'], self.s['y']))
        cands = [a for a in ACTIONS if view[1 + a] != '#'] or [0]
        a = self.rng.choice(cands)
        self.s = step_env(self.s, a); self.steps_total += 1
        if self.s['won']:
            self.found_step = self.steps_total; return True
        if self.s['done']:
            self.s = reset()
        return False

class QLearner:
    """Tabular Q-learning on local-view state only (aliased, no map/memory)."""
    name = 'Tabular Q'
    def __init__(self):
        self.s = reset(); self.steps_total = 0; self.found_step = None
        self.Q = {}; self.episodes = 0; self.rng = random.Random(123)
        self.alpha, self.gamma, self.eps = 0.3, 0.9, 0.25
    @property
    def done(self):
        return self.found_step is not None
    def _qrow(self, st):
        return self.Q.setdefault(st, np.zeros(4, dtype=np.float64))
    def step(self):
        if self.done:
            return True
        view = observe_view(self.s)
        q = self._qrow(view)
        a = int(self.rng.randrange(4)) if self.rng.random() < self.eps else int(np.argmax(q))
        s2 = step_env(self.s, a); self.steps_total += 1
        view2 = observe_view(s2)
        r = 10.0 if s2['won'] else -0.01
        target = r if s2['won'] else r + self.gamma * float(np.max(self._qrow(view2)))
        q[a] += self.alpha * (target - q[a])
        self.s = s2
        if s2['won']:
            self.found_step = self.steps_total; return True
        if s2['done']:
            self.s = reset(); self.episodes += 1
        return False

# --- Solve agent: GRM-1 ctx + GRM-2 delta state + adelic WM + CTM trace ---
class Agent:
    def __init__(self, mode='both'):
        self.mode = mode
        self.wm = AdelicWorldModel()
        self.policy = {}
        self.grm1 = GRM1Core(decay_a=0.5, decay_b=0.85) if GRM1Core is not None else None
        self.grm2 = GRM2DeltaState(d_k=32, d_v=32, alpha=0.98, beta=0.85) if GRM2DeltaState is not None else None
        self.start_obs = None; self.hist = (); self.imagined_hv = None
        self.last_action = None; self.trace_steps = 0
        self.last_err = 0.0; self.last_ticks = 0; self.last_prim = 'BEGIN'
        self.last_grm1_norm = 0.0; self.last_grm2_e = 0.0
    def reset(self):
        self.start_obs = None; self.hist = (); self.imagined_hv = None
        self.last_action = None; self.trace_steps = 0
        self.last_err = 0.0; self.last_ticks = 0; self.last_prim = 'BEGIN'
        if self.grm1 is not None: self.grm1.reset_context()
        if self.grm2 is not None: self.grm2.reset()
        self.last_grm1_norm = 0.0; self.last_grm2_e = 0.0
    def _grm1_key(self):
        if self.grm1 is None: return ()
        return tuple(np.round(self.grm1.ctxB.ravel().astype(np.float64), 3).tolist())
    def _grm2_key(self):
        if self.grm2 is None: return ()
        return tuple(np.round(self.grm2.S.ravel()[:128].astype(np.float64), 2).tolist())
    def _key(self):
        if self.mode == 'hist':
            return (self.start_obs, self.hist)
        if self.mode == 'grm1':
            return (self.start_obs, self._grm1_key())
        if self.mode == 'grm2':
            return (self.start_obs, self._grm2_key())
        return (self.start_obs, self.hist, self._grm1_key(), self._grm2_key())
    def _apply_primitive(self, a):
        av = hdc_action(int(a))
        if self.grm1 is not None:
            mats, _b = self.grm1.matrices_from_vector(av)
            if mats: self.grm1.update_context(mats[0])
            self.last_grm1_norm = float(np.linalg.norm(self.grm1.ctxB))
        if self.grm2 is not None:
            e, _k, _v, _p = self.grm2.surprise(av)
            self.last_grm2_e = float(e)
            self.grm2.update_kv(self.grm2._k(av), self.grm2._v(av))
    def teach(self, view0, a, hv):
        if self.start_obs is None and view0 is not None:
            self.start_obs = view0
        slot = self.policy.setdefault(self._key(), np.zeros(4, dtype=np.float32)); slot[a] += 1
        self._apply_primitive(a)
        self.hist = self.hist + (int(a),)
        self.imagined_hv = hv.copy(); self.last_action = int(a)
    def act_eval(self, view, vis):
        if vis:
            if self.start_obs is None:
                self.start_obs = view
            hv = hdc_view(view); self.imagined_hv = hv.copy(); self.trace_steps = 0
            prefix = 'SEE'
        else:
            hv = self.imagined_hv.copy() if self.imagined_hv is not None else TOK['HIDDEN'].copy()
            prefix = 'TRACE'
        k = self._key()
        if k in self.policy:
            a = int(np.argmax(self.policy[k]))
        else:
            best_a, best_err = 1, 1e9
            for cand in [1, 2, 3, 0]:
                _p, err, _t = self.wm.predict_next(hv, cand)
                if err < best_err:
                    best_err, best_a = err, cand
            a = best_a
        pred, err, ticks = self.wm.predict_next(hv, a)
        self.last_err = float(err); self.last_ticks = int(ticks)
        self._apply_primitive(a)
        self.last_prim = f"{prefix} {ACTION_NAMES[a]} (CTM t={ticks})"
        if pred is not None:
            self.imagined_hv = pred.copy()
        self.hist = self.hist + (int(a),); self.last_action = int(a); self.trace_steps += 1
        return a, hv

def build_agent_from_generated(seq, wm=None):
    """Teach solve-agent the GENERATED sequence (loop-pruned exploration output)."""
    agent = Agent(mode='both')
    if wm is not None:
        agent.wm = wm
    s = reset()
    for t, a in enumerate(seq):
        hv = hdc_view(observe_view(s))
        agent.teach(observe_view(s) if t == 0 else None, int(a), hv)
        s2 = step_env(s, int(a))
        agent.wm.observe(hv, int(a), hdc_view(observe_view(s2)))
        s = s2
        if s['done']:
            break
    agent.reset()
    return agent

def save_beliefs(explorer, seq, agent):
    """Write the agent's beliefs to disk (learned map + generated sequence + memory sizes)."""
    import json
    path = os.path.join(_HERE, 'maze_beliefs.json')
    data = {
        'learn_steps': int(explorer.steps_total),
        'learned_cells': int(len(explorer.visited)),
        'goal_rel': list(explorer.goal_rel) if explorer.goal_rel is not None else None,
        'generated_sequence': [int(a) for a in seq] if seq else None,
        'generated_len': len(seq) if seq else 0,
        'world_model_branches': int(len(getattr(agent.wm, 'mem', {}))) if agent is not None else None,
        'policy_keys': int(len(agent.policy)) if agent is not None else None,
        'map_rel_to_view': {f"{k[0]},{k[1]}": list(v) for k, v in explorer.map.items()},
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    print(f"BELIEFS WRITTEN: {path}", flush=True)
    write_belief_embeddings(explorer, seq)
    return path

def write_belief_embeddings(explorer, seq=None):
    """Write beliefs AS EMBEDDINGS during learning: one HDC embedding per learned
    relative cell (from its observed view), plus relative positions. Rewritten
    periodically while exploring, so the file grows with experience."""
    rels = sorted(explorer.visited)
    if rels:
        embs = np.stack([hdc_view(explorer.map[r]) for r in rels]).astype(np.float32)
        pos = np.array(rels, dtype=np.int32)
    else:
        embs = np.zeros((0, HD), dtype=np.float32); pos = np.zeros((0, 2), dtype=np.int32)
    goal_arr = np.array(explorer.goal_rel if explorer.goal_rel is not None else (9999, 9999), dtype=np.int32)
    seq_arr = np.array(seq if seq else [], dtype=np.int32)
    path = os.path.join(_HERE, 'maze_beliefs_embeddings.npz')
    np.savez(path, embeddings=embs, rel_positions=pos, goal_rel=goal_arr,
             generated_sequence=seq_arr, learn_steps=np.array([explorer.steps_total], dtype=np.int64))
    return path

# --- Tkinter live demo: LEARN (scratch exploration) -> SOLVE (beginning-only trace) ---
CELL = 26
PANEL_W = 380
W_px = SIZE * CELL + PANEL_W
H_px = SIZE * CELL + 150
SPEEDS = [1, 2, 4, 8, 16, 32, 64]
root = tk.Tk()
root.title("GRM-H Maze: learn from scratch -> solve (HDC + GRM-1/2 + Adelic WM + CTM trace)")
root.configure(bg='#0f172a')
canvas = tk.Canvas(root, width=W_px, height=H_px, bg='#0f172a', highlightthickness=0)
canvas.pack()

explorer = ScratchExplorer()
rand_learner = RandomLearner()
q_learner = QLearner()
plain_learner = PlainFrontierLearner()
agent = None
phase = 'learn'   # 'learn' -> 'solve'
state = reset()
running = {'go': True, 'delay': 90, 'speed_idx': 0}
trail = [(state['x'], state['y'])]
DIRS_ARROW = {0: '↑', 1: '→', 2: '↓', 3: '←'}

def _center(i, j):
    return (j * CELL + CELL // 2, i * CELL + CELL // 2)

def draw():
    canvas.delete('all')
    cur = explorer.s if phase == 'learn' else state
    R_VIEW = 2  # only this small part is visible; the rest is darkness
    for i in range(SIZE):
        for j in range(SIZE):
            x0, y0 = j * CELL, i * CELL
            lit = max(abs(i - cur['x']), abs(j - cur['y'])) <= R_VIEW
            if not lit:
                canvas.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill='#020617', outline='')
                continue
            ch = grid[i][j]
            if ch == '#':
                canvas.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill='black', outline='')
            else:
                fill = 'white'
                if phase == 'learn' and (i, j) in explorer.visited_true:
                    fill = '#fde68a'  # explored (learned) cells
                canvas.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill=fill, outline='')
    canvas.create_rectangle(1, 1, SIZE * CELL - 1, SIZE * CELL - 1, outline='#334155', width=3)
    if phase == 'solve' and len(trail) > 1:
        pts = []
        for (ti, tj) in trail:
            if max(abs(ti - cur['x']), abs(tj - cur['y'])) <= R_VIEW:
                pts.extend(_center(ti, tj))
        if len(pts) > 3:
            canvas.create_line(pts, fill='#f59e0b', width=3, smooth=True)
    if max(abs(GOAL[0] - cur['x']), abs(GOAL[1] - cur['y'])) <= R_VIEW:
        gx, gy = _center(*GOAL)
        canvas.create_text(gx, gy, text='★', fill='#16a34a', font=('Consolas', 16, 'bold'))
    for (ei, ej) in [ENTRANCE, EXIT]:
        if max(abs(ei - cur['x']), abs(ej - cur['y'])) <= R_VIEW:
            cx, cy = _center(ei, ej)
            canvas.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill='#ef4444', outline='#991b1b', width=2)
    cx, cy = _center(cur['x'], cur['y'])
    arrow = '?' if phase == 'learn' else DIRS_ARROW.get(agent.last_action if agent else None, '•')
    canvas.create_oval(cx - 10, cy - 10, cx + 10, cy + 10, fill='#2563eb', outline='white', width=3)
    canvas.create_text(cx, cy, text=arrow, fill='white', font=('Consolas', 13, 'bold'))
    y0 = SIZE * CELL + 10
    if phase == 'learn':
        canvas.create_text(10, y0, anchor='nw', fill='#fbbf24', font=('Consolas', 11, 'bold'),
            text=f"LEARN FROM SCRATCH (no teacher): exploring... steps={explorer.steps_total} learned_cells={len(explorer.visited)} goal_found={explorer.done}")
        canvas.create_text(10, y0 + 24, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
            text="Sees ONLY a small 5x5 part around it; rest is darkness. No x,y. Yellow = learned cells (when lit). Beliefs -> maze_beliefs_embeddings.npz")
        canvas.create_text(10, y0 + 46, anchor='nw', fill='#93c5fd', font=('Consolas', 9),
            text="Then: solution GENERATED from its own explored trajectory (loop-pruned) -> SOLVE beginning-only (GRM-1/2 + adelic WM + CTM trace).")
    else:
        vis = is_visible(state)
        canvas.create_text(10, y0, anchor='nw', fill='#e5e7eb', font=('Consolas', 10),
            text=f"SOLVE (beginning view only): step={state['steps']} sees_view={vis} won={state['won']} trail_len={len(trail)}")
        canvas.create_text(10, y0 + 22, anchor='nw', fill='#93c5fd', font=('Consolas', 10),
            text=f"arch: HDC | GRM-1 ctxB|.|={agent.last_grm1_norm:.2f} GRM-2 surprise={agent.last_grm2_e:.2f} | adelic WM | CTM ticks={agent.last_ticks} | pred_err={agent.last_err:.2f}")
        canvas.create_text(10, y0 + 44, anchor='nw', fill='#fbbf24', font=('Consolas', 10),
            text=f"thought/trace: {agent.last_prim}   last_action={ACTION_NAMES.get(agent.last_action, '-')}")
        canvas.create_text(10, y0 + 66, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
            text="Space=pause  R=reset solve  +/- speed (or click SPEED buttons)")
    _draw_race_panel()

def _draw_race_panel():
    px = SIZE * CELL + 12; pw = PANEL_W - 24
    py = 8; ph = H_px - 16
    canvas.create_rectangle(px, py, px + pw, py + ph, fill='#111827', outline='#475569', width=2)
    canvas.create_text(px + 12, py + 10, anchor='nw', fill='#f8fafc', font=('Consolas', 12, 'bold'),
        text="LEARNING RACE (same maze, from scratch)")
    canvas.create_text(px + 12, py + 32, anchor='nw', fill='#94a3b8', font=('Consolas', 9),
        text="same view sensor, no x,y, no teacher. First to goal wins.")
    rows = [
        ('GRM-H explorer (ours)', explorer.steps_total,
         explorer.steps_total if explorer.done else None,
         len(explorer.visited) / 144.0, f"cells={len(explorer.visited)} map+dead-reckoning", '#38bdf8'),
        ('Random walk', rand_learner.steps_total, rand_learner.found_step,
         len(rand_learner.visited_true) / 144.0, f"cells={len(rand_learner.visited_true)} no memory", '#f472b6'),
        ('Tabular Q (view state)', q_learner.steps_total, q_learner.found_step,
         min(1.0, len(q_learner.Q) / 200.0), f"states={len(q_learner.Q)} eps={q_learner.episodes} aliased", '#a78bfa'),
        ('PlainFrontier (no HDC/GRM)', plain_learner.steps_total, plain_learner.found_step,
         len(plain_learner.visited) / 144.0, f"cells={len(plain_learner.visited)} map only", '#34d399'),
    ]
    found = [(r[2], r[0]) for r in rows if r[2] is not None]
    winner = min(found)[1] if found else None
    ry = py + 58
    for (name, steps, fstep, prog, detail, color) in rows:
        canvas.create_text(px + 12, ry, anchor='nw', fill=color, font=('Consolas', 11, 'bold'), text=name)
        status = f"GOAL at {fstep} steps" if fstep is not None else "exploring..."
        canvas.create_text(px + pw - 12, ry, anchor='ne', fill='#e5e7eb', font=('Consolas', 10), text=status)
        canvas.create_rectangle(px + 12, ry + 20, px + pw - 12, ry + 34, fill='#1f2937', outline='#374151')
        canvas.create_rectangle(px + 12, ry + 20, px + 12 + int(pw - 24) * max(0.0, min(1.0, prog)), ry + 34, fill=color, outline='')
        canvas.create_text(px + 12, ry + 38, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
            text=f"steps={steps}  {detail}")
        ry += 72
    if winner:
        canvas.create_text(px + 12, ry + 4, anchor='nw', fill='#fbbf24', font=('Consolas', 12, 'bold'),
            text=f"WINNER: {winner}")
        ry += 28
    sp = SPEEDS[running['speed_idx']]
    canvas.create_text(px + 12, ry + 6, anchor='nw', fill='#e5e7eb', font=('Consolas', 10, 'bold'),
        text=f"speed x{sp}  ({2 * sp} steps/tick/learner)")
    by = py + ph - 48
    for (label, tag, bx) in [('SLOWER -', 'btn_slower', px + 12), ('FASTER +', 'btn_faster', px + 128), ('PAUSE', 'btn_pause', px + 244)]:
        canvas.create_rectangle(bx, by, bx + 104, by + 32, fill='#1d4ed8', outline='white', width=2, tags=(tag,))
        canvas.create_text(bx + 52, by + 16, text=label, fill='white', font=('Consolas', 10, 'bold'))

def step():
    global state, trail, phase, agent
    if not running['go']:
        root.after(120, step); return
    if phase == 'learn':
        per_tick = 2 * SPEEDS[running['speed_idx']]  # default x1 = 2 steps/tick (slow, watchable)
        for _ in range(per_tick):
            explorer.step(); rand_learner.step(); q_learner.step(); plain_learner.step()
            if explorer.done:
                break
        explorer._bt = getattr(explorer, '_bt', 0) + 1
        if explorer._bt % 5 == 0:  # write belief embeddings WHILE learning
            write_belief_embeddings(explorer)
        if explorer.done:
            seq = explorer.generated_solution()
            print(f"learned: steps={explorer.steps_total} cells={len(explorer.visited)} generated_len={len(seq) if seq else None}", flush=True)
            agent = build_agent_from_generated(seq, wm=explorer.wm)
            save_beliefs(explorer, seq, agent)
            phase = 'solve'
            state = reset(); agent.reset(); trail = [(state['x'], state['y'])]
        draw(); root.after(running['delay'], step); return
    # solve phase (beginning view only)
    if state['done']:
        state = reset(); agent.reset(); trail = [(state['x'], state['y'])]
        draw(); root.after(1200, step); return
    vis = is_visible(state)
    view = observe_view(state) if vis else None
    a, hv = agent.act_eval(view, vis)
    state = step_env(state, a)
    trail.append((state['x'], state['y']))
    draw()
    root.after(max(15, 120 // SPEEDS[running['speed_idx']]), step)

def _speed(delta):
    running['speed_idx'] = int(np.clip(running['speed_idx'] + delta, 0, len(SPEEDS) - 1))
    draw()

def on_key(e):
    global trail, phase, explorer, rand_learner, q_learner, plain_learner
    if e.keysym == 'space':
        running['go'] = not running['go']; draw()
    if e.keysym == 'r':
        if phase == 'solve':
            global state
            state = reset(); agent.reset(); trail = [(state['x'], state['y'])]; draw()
        else:
            explorer = ScratchExplorer(); rand_learner = RandomLearner(); q_learner = QLearner(); plain_learner = PlainFrontierLearner(); draw()
    if e.keysym in ['plus', 'equal']:
        _speed(+1)
    if e.keysym == 'minus':
        _speed(-1)

def on_click(e):
    for item in canvas.find_overlapping(e.x, e.y, e.x, e.y):
        tags = canvas.gettags(item)
        if 'btn_faster' in tags:
            _speed(+1); return
        if 'btn_slower' in tags:
            _speed(-1); return
        if 'btn_pause' in tags:
            running['go'] = not running['go']; draw(); return

root.bind('<Key>', on_key)
canvas.bind('<Button-1>', on_click)
draw(); root.after(500, step)
root.mainloop()
