import os, traceback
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

# maze learners
m_explorer = MG['ScratchExplorer'](); m_rand = MG['RandomLearner'](); m_q = MG['QLearner']()
m_agent = None; m_phase = 'learn'; m_state = MG['reset'](); m_trail = [(m_state['x'], m_state['y'])]
# pong learners
p_ours = PG['OursLearner'](); p_rand = PG['RandomLearner'](); p_q = PG['QLearner']()
p_phase = 'learn'; p_trail = []

SPEEDS = [1, 2, 4, 8, 16, 32]
running = {'go': True, 'speed_idx': 1}
_tick = {'m_bt': 0, 'p_bt': 0}

# layout (fits 1280x720 screen)
WIN_W, WIN_H = 1250, 685
CELL_M = 14
MAZE_PX = MG['SIZE'] * CELL_M          # 350
CELL_P = 18
PONG_W, PONG_H = PG['W'] * CELL_P, PG['H'] * CELL_P   # 360 x 216
COL_X = [10, 380, 750]
MAZE_Y = 34
PONG_Y = 432
COL_W = 360

root = tk.Tk()
root.title("Maze + Pong, 3 models each playing simultaneously (Ours | Random | Tabular-Q)")
root.configure(bg='#0f172a')
canvas = tk.Canvas(root, width=WIN_W, height=WIN_H, bg='#0f172a', highlightthickness=0)
canvas.pack()

MGRID = MG['grid']; MSIZE = MG['SIZE']
GOAL_M = MG['GOAL']; ENTR_M = MG['ENTRANCE']; EXIT_M = MG['EXIT']

def draw_maze_mini(x0, color, pos, visited_true=None, label='', sub=''):
    y0 = MAZE_Y
    for i in range(MSIZE):
        for j in range(MSIZE):
            cx0, cy0 = x0 + j * CELL_M, y0 + i * CELL_M
            if MGRID[i][j] == '#':
                fill = 'black'
            else:
                fill = 'white'
                if visited_true is not None and (i, j) in visited_true:
                    fill = '#fde68a'
            canvas.create_rectangle(cx0, cy0, cx0 + CELL_M, cy0 + CELL_M, fill=fill, outline='')
    canvas.create_rectangle(x0 + 1, y0 + 1, x0 + MAZE_PX - 1, y0 + MAZE_PX - 1, outline='black', width=2)
    gx, gy = x0 + GOAL_M[1] * CELL_M + CELL_M // 2, y0 + GOAL_M[0] * CELL_M + CELL_M // 2
    canvas.create_text(gx, gy, text='★', fill='#16a34a', font=('Consolas', 11, 'bold'))
    for (ei, ej) in [ENTR_M, EXIT_M]:
        cx, cy = x0 + ej * CELL_M + CELL_M // 2, y0 + ei * CELL_M + CELL_M // 2
        canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill='#ef4444', outline='#991b1b', width=1)
    ax, ay = x0 + pos['y'] * CELL_M + CELL_M // 2, y0 + pos['x'] * CELL_M + CELL_M // 2
    canvas.create_oval(ax - 6, ay - 6, ax + 6, ay + 6, fill=color, outline='white', width=2)
    canvas.create_text(x0 + 4, MAZE_Y - 20, anchor='nw', fill=color, font=('Consolas', 11, 'bold'), text=label)
    canvas.create_text(x0 + 4, MAZE_Y + MAZE_PX + 4, anchor='nw', fill='#e5e7eb', font=('Consolas', 9), text=sub)

def draw_pong_mini(x0, color, s, label='', sub=''):
    y0 = PONG_Y
    canvas.create_rectangle(x0, y0, x0 + PONG_W, y0 + PONG_H, fill='#052e16', outline='white', width=2)
    canvas.create_rectangle(x0, y0, x0 + 10 * CELL_P, y0 + PONG_H, fill='#0f172a', stipple='gray25', outline='')
    for yy in range(y0, y0 + PONG_H, 18):
        canvas.create_line(x0 + PONG_W // 2, yy, x0 + PONG_W // 2, min(y0 + PONG_H, yy + 9), fill='white', width=2)
    px0, py0 = x0 + CELL_P - 4, y0 + s['py'] * CELL_P - CELL_P // 2
    canvas.create_rectangle(px0, py0, px0 + 8, py0 + CELL_P, fill=color, outline='white', width=1)
    bx = x0 + s['bx'] * CELL_P + CELL_P // 2; by = y0 + s['by'] * CELL_P + CELL_P // 2
    hidden = not PG['visible_for_state'](s)
    canvas.create_oval(bx - 6, by - 6, bx + 6, by + 6, fill='#9ca3af' if hidden else 'white', outline='#111827', width=1)
    if hidden:
        canvas.create_text(bx, by, text='?', fill='#111827', font=('Consolas', 9, 'bold'))
    canvas.create_text(x0 + 4, PONG_Y - 20, anchor='nw', fill=color, font=('Consolas', 11, 'bold'), text=label)
    canvas.create_text(x0 + 4, PONG_Y + PONG_H + 4, anchor='nw', fill='#e5e7eb', font=('Consolas', 9), text=sub)

def draw_all():
    canvas.delete('all')
    canvas.create_text(10, 4, anchor='nw', fill='#f8fafc', font=('Consolas', 13, 'bold'),
        text="TOP: MAZE - 3 models playing simultaneously        BOTTOM: PONG - 3 models playing simultaneously")
    # maze minis: ours shows explorer while learning, solve-agent state afterwards
    m_ours_pos = m_explorer.s if m_phase == 'learn' else m_state
    draw_maze_mini(COL_X[0], '#38bdf8', m_ours_pos,
                   visited_true=m_explorer.visited_true if m_phase == 'learn' else None,
                   label=f"OURS maze [{m_phase}]",
                   sub=f"steps={m_explorer.steps_total} cells={len(m_explorer.visited)} found={m_explorer.done}")
    draw_maze_mini(COL_X[1], '#f472b6', m_rand.s, label="RANDOM maze",
                   sub=f"steps={m_rand.steps_total} cells={len(m_rand.visited_true)} found={m_rand.done}")
    draw_maze_mini(COL_X[2], '#a78bfa', m_q.s, label="TABULAR-Q maze",
                   sub=f"steps={m_q.steps_total} states={len(m_q.Q)} eps={m_q.episodes} found={m_q.done}")
    # pong minis
    draw_pong_mini(COL_X[0], '#38bdf8', p_ours.s, label=f"OURS pong [{p_phase}]",
                   sub=f"hits={p_ours.hits}/{PG['GOAL_HITS']} steps={p_ours.steps_total} found={p_ours.found_step}")
    draw_pong_mini(COL_X[1], '#f472b6', p_rand.s, label="RANDOM pong",
                   sub=f"hits={p_rand.hits} steps={p_rand.steps_total} found={p_rand.found_step}")
    draw_pong_mini(COL_X[2], '#a78bfa', p_q.s, label="TABULAR-Q pong",
                   sub=f"hits={p_q.hits} steps={p_q.steps_total} found={p_q.found_step}")
    sp = SPEEDS[running['speed_idx']]
    extra = ''
    if m_phase == 'solve' and m_agent is not None:
        extra += f"  maze-solve: {m_agent.last_prim}"
    if p_phase == 'play':
        extra += f"  pong-play: {p_ours.last_prim}"
    canvas.create_text(10, WIN_H - 22, anchor='nw', fill='#e5e7eb', font=('Consolas', 10, 'bold'),
        text=f"speed x{sp} | Space pause | R restart both | +/- speed | beliefs -> *_beliefs_embeddings.npz{extra}")

def tick():
    global m_agent, m_phase, m_state, m_trail, p_phase, p_trail
    if not running['go']:
        root.after(100, tick); return
    try:
        sp = SPEEDS[running['speed_idx']]
        # maze learners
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
                m_phase = 'solve'; m_state = MG['reset'](); m_agent.reset()
                m_trail = [(m_state['x'], m_state['y'])]
                print(f"MAZE ours done at {m_explorer.steps_total}, generated={len(seq) if seq else None}", flush=True)
        else:
            for _ in range(2 * sp):
                m_rand.step(); m_q.step()
            if m_state['done']:
                m_state = MG['reset'](); m_agent.reset(); m_trail = [(m_state['x'], m_state['y'])]
            else:
                vis = MG['is_visible'](m_state)
                a, _hv = m_agent.act_eval(MG['observe_view'](m_state) if vis else None, vis)
                m_state = MG['step_env'](m_state, a)
                m_trail.append((m_state['x'], m_state['y']))
        # pong learners
        if p_phase == 'learn':
            for _ in range(2 * sp):
                p_ours.step(); p_rand.step(); p_q.step()
                if p_ours.done:
                    break
            _tick['p_bt'] += 1
            if _tick['p_bt'] % 5 == 0:
                PG['write_pong_belief_embeddings'](p_ours)
            if p_ours.done:
                PG['write_pong_belief_embeddings'](p_ours)
                p_phase = 'play'
                print(f"PONG ours done at {p_ours.found_step}", flush=True)
        else:
            p_ours.step(greedy=True)
            for _ in range(2 * sp):
                p_rand.step(); p_q.step()
    except Exception:
        traceback.print_exc()
    try:
        draw_all()
    except Exception:
        traceback.print_exc()
    root.after(40, tick)

def on_key(e):
    global m_explorer, m_rand, m_q, p_ours, p_rand, p_q, m_phase, p_phase, m_agent, m_state, m_trail, p_trail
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
    try:
        draw_all()
    except Exception:
        traceback.print_exc()

root.bind('<Key>', on_key)
draw_all()
root.after(400, tick)
root.mainloop()
