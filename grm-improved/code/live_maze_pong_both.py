import os, sys, traceback
import numpy as np
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))

def _load_head(path):
    src = open(path, encoding='utf-8').read()
    head = src.split("# --- Tkinter live demo")[0]
    g = {"__file__": path, "__name__": "__main__"}
    exec(head, g)
    return g

MG = _load_head(os.path.join(HERE, 'maze_adelic_ctm_live.py'))
PG = _load_head(os.path.join(HERE, 'pong_scratch_live.py'))

# --- maze learners (MG namespace) ---
m_explorer = MG['ScratchExplorer']()
m_rand = MG['RandomLearner']()
m_q = MG['QLearner']()
m_agent = None
m_phase = 'learn'
m_state = MG['reset']()
m_trail = [(m_state['x'], m_state['y'])]

# --- pong learners (PG namespace) ---
p_ours = PG['OursLearner']()
p_rand = PG['RandomLearner']()
p_q = PG['QLearner']()
p_phase = 'learn'
p_trail = []

SPEEDS = [1, 2, 4, 8, 16, 32]
running = {'go': True, 'speed_idx': 1}

# --- layout: maze left, pong right, one window ---
CELL_M = 20
MSIZE = MG['SIZE']
MAZE_PX = MSIZE * CELL_M
CELL_P = 26
PW, PH = PG['W'], PG['H']
PONG_W = PW * CELL_P
PONG_H = PH * CELL_P
LEFT_W = MAZE_PX + 16
RIGHT_W = PONG_W + 16
CANVAS_H = max(MAZE_PX + 170, PONG_H + 260)

root = tk.Tk()
root.title("LIVE SIDE-BY-SIDE: Maze (learn-from-scratch)  |  Pong (learn-from-scratch)")
root.configure(bg='#0f172a')
left = tk.Canvas(root, width=LEFT_W, height=CANVAS_H, bg='#0f172a', highlightthickness=0)
right = tk.Canvas(root, width=RIGHT_W, height=CANVAS_H, bg='#0f172a', highlightthickness=0)
left.pack(side='left')
right.pack(side='left')

DIRS_ARROW = {0: '↑', 1: '→', 2: '↓', 3: '←'}
PA_NAMES = {-1: 'DOWN', 0: 'STAY', 1: 'UP'}

def draw_maze():
    c = left
    c.delete('all')
    grid = MG['grid']
    for i in range(MSIZE):
        for j in range(MSIZE):
            x0, y0 = j * CELL_M, i * CELL_M
            if grid[i][j] == '#':
                c.create_rectangle(x0, y0, x0 + CELL_M, y0 + CELL_M, fill='black', outline='')
            else:
                fill = 'white'
                if m_phase == 'learn' and (i, j) in m_explorer.visited_true:
                    fill = '#fde68a'
                c.create_rectangle(x0, y0, x0 + CELL_M, y0 + CELL_M, fill=fill, outline='')
    c.create_rectangle(1, 1, MAZE_PX - 1, MAZE_PX - 1, outline='black', width=3)
    if m_phase == 'solve' and len(m_trail) > 1:
        pts = []
        for (ti, tj) in m_trail:
            pts.extend((tj * CELL_M + CELL_M // 2, ti * CELL_M + CELL_M // 2))
        c.create_line(pts, fill='#f59e0b', width=3, smooth=True)
    gx, gy = MG['GOAL'][1] * CELL_M + CELL_M // 2, MG['GOAL'][0] * CELL_M + CELL_M // 2
    c.create_text(gx, gy, text='★', fill='#16a34a', font=('Consolas', 14, 'bold'))
    for (ei, ej) in [MG['ENTRANCE'], MG['EXIT']]:
        cx, cy = ej * CELL_M + CELL_M // 2, ei * CELL_M + CELL_M // 2
        c.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill='#ef4444', outline='#991b1b', width=2)
    cur = m_explorer.s if m_phase == 'learn' else m_state
    cx, cy = cur['y'] * CELL_M + CELL_M // 2, cur['x'] * CELL_M + CELL_M // 2
    arrow = '?' if m_phase == 'learn' else DIRS_ARROW.get(m_agent.last_action if m_agent else None, '•')
    c.create_oval(cx - 9, cy - 9, cx + 9, cy + 9, fill='#2563eb', outline='white', width=3)
    c.create_text(cx, cy, text=arrow, fill='white', font=('Consolas', 12, 'bold'))
    y0 = MAZE_PX + 8
    c.create_text(8, y0, anchor='nw', fill='#fbbf24', font=('Consolas', 11, 'bold'),
        text=f"MAZE [{m_phase}] ours: steps={m_explorer.steps_total} cells={len(m_explorer.visited)} found={m_explorer.done}")
    c.create_text(8, y0 + 22, anchor='nw', fill='#f472b6', font=('Consolas', 10),
        text=f"  random: steps={m_rand.steps_total} cells={len(m_rand.visited_true)} found={m_rand.done}")
    c.create_text(8, y0 + 42, anchor='nw', fill='#a78bfa', font=('Consolas', 10),
        text=f"  tabularQ: steps={m_q.steps_total} states={len(m_q.Q)} eps={m_q.episodes} found={m_q.done}")
    if m_phase == 'solve' and m_agent is not None:
        c.create_text(8, y0 + 62, anchor='nw', fill='#93c5fd', font=('Consolas', 9),
            text=f"  solve trace: {m_agent.last_prim} GRM1|.|={m_agent.last_grm1_norm:.2f} GRM2e={m_agent.last_grm2_e:.2f}")
    c.create_text(8, y0 + 82, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
        text="beliefs live -> maze_beliefs_embeddings.npz")

def draw_pong():
    c = right
    c.delete('all')
    s = p_ours.s
    c.create_rectangle(0, 0, PONG_W, PONG_H, fill='#052e16', outline='white', width=3)
    c.create_rectangle(0, 0, 10 * CELL_P, PONG_H, fill='#0f172a', stipple='gray25', outline='')
    c.create_text(5 * CELL_P, 12, text='BALL HIDDEN TO AGENT (bx<10 & left)', fill='#e2e8f0', font=('Consolas', 10, 'bold'))
    for yy in range(0, PONG_H, 24):
        c.create_line(PONG_W // 2, yy, PONG_W // 2, min(PONG_H, yy + 12), fill='white', width=3)
    for (tx, ty) in p_trail:
        cx, cy = tx * CELL_P + CELL_P // 2, ty * CELL_P + CELL_P // 2
        c.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill='#f59e0b', outline='')
    px0, py0 = CELL_P - 6, s['py'] * CELL_P - CELL_P // 2
    c.create_rectangle(px0, py0, px0 + 12, py0 + CELL_P, fill='#38bdf8', outline='white', width=2)
    cx, cy = s['bx'] * CELL_P + CELL_P // 2, s['by'] * CELL_P + CELL_P // 2
    hidden = not PG['visible_for_state'](s)
    c.create_oval(cx - 10, cy - 10, cx + 10, cy + 10, fill='#9ca3af' if hidden else 'white', outline='#111827', width=2)
    if hidden:
        c.create_text(cx, cy, text='?', fill='#111827', font=('Consolas', 12, 'bold'))
    y0 = PONG_H + 8
    c.create_text(8, y0, anchor='nw', fill='#fbbf24', font=('Consolas', 11, 'bold'),
        text=f"PONG [{p_phase}] ours: hits={p_ours.hits}/{PG['GOAL_HITS']} steps={p_ours.steps_total} sees={p_ours.last_vis}")
    c.create_text(8, y0 + 22, anchor='nw', fill='#f472b6', font=('Consolas', 10),
        text=f"  random: hits={p_rand.hits} steps={p_rand.steps_total} found={p_rand.found_step}")
    c.create_text(8, y0 + 42, anchor='nw', fill='#a78bfa', font=('Consolas', 10),
        text=f"  tabularQ: hits={p_q.hits} steps={p_q.steps_total} found={p_q.found_step}")
    c.create_text(8, y0 + 62, anchor='nw', fill='#93c5fd', font=('Consolas', 9),
        text=f"  trace: {p_ours.last_prim} GRM1|.|={p_ours.last_grm1_norm:.2f} GRM2e={p_ours.last_grm2_e:.2f} pred_err={p_ours.last_err:.2f}")
    c.create_text(8, y0 + 82, anchor='nw', fill='#9ca3af', font=('Consolas', 9),
        text="beliefs live -> pong_beliefs_embeddings.npz")

def draw_all():
    draw_maze(); draw_pong()
    sp = SPEEDS[running['speed_idx']]
    left.create_text(8, CANVAS_H - 12, anchor='sw', fill='#e5e7eb', font=('Consolas', 10, 'bold'),
        text=f"speed x{sp}  keys: +/- speed  Space pause  R restart both")

_tick = {'m_bt': 0, 'p_bt': 0}

def tick():
    global m_agent, m_phase, m_state, m_trail, p_phase
    if not running['go']:
        root.after(100, tick); return
    try:
        sp = SPEEDS[running['speed_idx']]
        # --- maze side ---
        if m_phase == 'learn':
            for _ in range(2 * sp):
                m_explorer.step(); m_rand.step(); m_q.step()
                if m_explorer.done:
                    break
            _tick['m_bt'] += 1
            if _tick['m_bt'] % 5 == 0:
                MG['write_belief_embeddings'](m_explorer)
            if m_explorer.done:
                seq = m_explorer.generated_solution()
                m_agent = MG['build_agent_from_generated'](seq, wm=m_explorer.wm)
                MG['save_beliefs'](m_explorer, seq, m_agent)
                m_phase = 'solve'
                m_state = MG['reset'](); m_agent.reset(); m_trail = [(m_state['x'], m_state['y'])]
                print(f"MAZE learned: steps={m_explorer.steps_total} generated={len(seq) if seq else None}", flush=True)
        else:
            if m_state['done']:
                m_state = MG['reset'](); m_agent.reset(); m_trail = [(m_state['x'], m_state['y'])]
            else:
                vis = MG['is_visible'](m_state)
                a, _hv = m_agent.act_eval(MG['observe_view'](m_state) if vis else None, vis)
                m_state = MG['step_env'](m_state, a)
                m_trail.append((m_state['x'], m_state['y']))
        # --- pong side ---
        if p_phase == 'learn':
            for _ in range(2 * sp):
                p_ours.step(); p_rand.step(); p_q.step()
                if p_ours.done:
                    break
            _tick['p_bt'] += 1
            if _tick['p_bt'] % 5 == 0:
                PG['write_pong_belief_embeddings'](p_ours)
            p_trail.append((p_ours.s['bx'], p_ours.s['by']))
            if len(p_trail) > 24: p_trail.pop(0)
            if p_ours.done:
                PG['write_pong_belief_embeddings'](p_ours)
                p_phase = 'play'; p_trail.clear()
                print(f"PONG learned: ours found at {p_ours.found_step} steps", flush=True)
        else:
            p_ours.step(greedy=True)
            p_trail.append((p_ours.s['bx'], p_ours.s['by']))
            if len(p_trail) > 24: p_trail.pop(0)
    except Exception:
        traceback.print_exc()
    draw_all()
    root.after(40, tick)

def on_key(e):
    global m_explorer, m_rand, m_q, p_ours, p_rand, p_q, m_phase, p_phase, m_agent, m_state, p_trail, m_trail
    if e.keysym == 'space':
        running['go'] = not running['go']
    elif e.keysym in ['plus', 'equal']:
        running['speed_idx'] = min(len(SPEEDS) - 1, running['speed_idx'] + 1)
    elif e.keysym == 'minus':
        running['speed_idx'] = max(0, running['speed_idx'] - 1)
    elif e.keysym == 'r':
        m_explorer = MG['ScratchExplorer'](); m_rand = MG['RandomLearner'](); m_q = MG['QLearner']()
        p_ours = PG['OursLearner'](); p_rand = PG['RandomLearner'](); p_q = PG['QLearner']()
        m_phase = 'learn'; p_phase = 'learn'; m_agent = None
        m_state = MG['reset'](); m_trail = [(m_state['x'], m_state['y'])]; p_trail = []
    draw_all()

root.bind('<Key>', on_key)
draw_all()
root.after(400, tick)
root.mainloop()
