import os, traceback
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'maze_adelic_ctm_live.py'), encoding='utf-8').read()
MG = {"__file__": os.path.join(HERE, 'maze_adelic_ctm_live.py'), "__name__": "__main__"}
exec(src.split("# --- Tkinter live demo")[0], MG)

explorer = MG['ScratchExplorer'](); rand_l = MG['RandomLearner'](); q_l = MG['QLearner']()
agent = None; phase = 'learn'
state = MG['reset'](); trail = [(state['x'], state['y'])]
SPEEDS = [1, 2, 4, 8, 16, 32]
running = {'go': True, 'speed_idx': 1}
_bt = [0]

SIZE = MG['SIZE']; GRID = MG['grid']; GOAL = MG['GOAL']
CELL = 16
MAZE_PX = SIZE * CELL
COL_X = [10, 420, 830]
WIN_W, WIN_H = 1240, 500

root = tk.Tk()
root.title("MAZE ONLY: 3 models playing simultaneously (Ours | Random | Tabular-Q)")
root.configure(bg='#0f172a')
canvas = tk.Canvas(root, width=WIN_W, height=WIN_H, bg='#0f172a', highlightthickness=0)
canvas.pack()

def draw_mini(x0, color, pos, visited_true, label, sub):
    y0 = 30
    for i in range(SIZE):
        for j in range(SIZE):
            cx0, cy0 = x0 + j * CELL, y0 + i * CELL
            if GRID[i][j] == '#':
                fill = 'black'
            else:
                fill = '#fde68a' if (visited_true is not None and (i, j) in visited_true) else 'white'
            canvas.create_rectangle(cx0, cy0, cx0 + CELL, cy0 + CELL, fill=fill, outline='')
    canvas.create_rectangle(x0 + 1, y0 + 1, x0 + MAZE_PX - 1, y0 + MAZE_PX - 1, outline='black', width=2)
    gx, gy = x0 + GOAL[1] * CELL + CELL // 2, y0 + GOAL[0] * CELL + CELL // 2
    canvas.create_text(gx, gy, text='★', fill='#16a34a', font=('Consolas', 12, 'bold'))
    for (ei, ej) in [MG['ENTRANCE'], MG['EXIT']]:
        cx, cy = x0 + ej * CELL + CELL // 2, y0 + ei * CELL + CELL // 2
        canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill='#ef4444', outline='#991b1b', width=1)
    ax, ay = x0 + pos['y'] * CELL + CELL // 2, y0 + pos['x'] * CELL + CELL // 2
    canvas.create_oval(ax - 7, ay - 7, ax + 7, ay + 7, fill=color, outline='white', width=2)
    canvas.create_text(x0 + 2, 8, anchor='nw', fill=color, font=('Consolas', 12, 'bold'), text=label)
    canvas.create_text(x0 + 2, y0 + MAZE_PX + 6, anchor='nw', fill='#e5e7eb', font=('Consolas', 10), text=sub)

def draw_all():
    canvas.delete('all')
    ours_pos = explorer.s if phase == 'learn' else state
    draw_mini(COL_X[0], '#38bdf8', ours_pos,
              explorer.visited_true if phase == 'learn' else None,
              f"OURS (GRM-H) [{phase}]",
              f"steps={explorer.steps_total} cells={len(explorer.visited)} found={explorer.done}")
    draw_mini(COL_X[1], '#f472b6', rand_l.s, None, "RANDOM",
              f"steps={rand_l.steps_total} cells={len(rand_l.visited_true)} found={rand_l.done}")
    draw_mini(COL_X[2], '#a78bfa', q_l.s, None, "TABULAR-Q",
              f"steps={q_l.steps_total} states={len(q_l.Q)} eps={q_l.episodes} found={q_l.done}")
    sp = SPEEDS[running['speed_idx']]
    extra = f" | solve trace: {agent.last_prim}" if (phase == 'solve' and agent is not None) else ""
    canvas.create_text(10, WIN_H - 24, anchor='sw', fill='#e5e7eb', font=('Consolas', 11, 'bold'),
        text=f"speed x{sp} | Space pause | R restart | +/- speed | beliefs -> maze_beliefs_embeddings.npz{extra}")

def tick():
    global agent, phase, state, trail
    if not running['go']:
        root.after(100, tick); return
    try:
        sp = SPEEDS[running['speed_idx']]
        if phase == 'learn':
            for _ in range(2 * sp):
                explorer.step(); rand_l.step(); q_l.step()
                if explorer.done:
                    break
            _bt[0] += 1
            if _bt[0] % 5 == 0:
                MG['write_belief_embeddings'](explorer)
            if explorer.done:
                seq = explorer.generated_solution()
                agent = MG['build_agent_from_generated'](seq, wm=explorer.wm)
                MG['save_beliefs'](explorer, seq, agent)
                phase = 'solve'; state = MG['reset'](); agent.reset()
                trail = [(state['x'], state['y'])]
                print(f"OURS done at {explorer.steps_total} steps, generated={len(seq) if seq else None}", flush=True)
        else:
            for _ in range(2 * sp):
                rand_l.step(); q_l.step()
            if state['done']:
                state = MG['reset'](); agent.reset(); trail = [(state['x'], state['y'])]
            else:
                vis = MG['is_visible'](state)
                a, _hv = agent.act_eval(MG['observe_view'](state) if vis else None, vis)
                state = MG['step_env'](state, a)
                trail.append((state['x'], state['y']))
    except Exception:
        traceback.print_exc()
    try:
        draw_all()
    except Exception:
        traceback.print_exc()
    root.after(40, tick)

def on_key(e):
    global explorer, rand_l, q_l, phase, agent, state, trail
    if e.keysym == 'space':
        running['go'] = not running['go']
    elif e.keysym in ['plus', 'equal']:
        running['speed_idx'] = min(len(SPEEDS) - 1, running['speed_idx'] + 1)
    elif e.keysym == 'minus':
        running['speed_idx'] = max(0, running['speed_idx'] - 1)
    elif e.keysym == 'r':
        explorer = MG['ScratchExplorer'](); rand_l = MG['RandomLearner'](); q_l = MG['QLearner']()
        phase = 'learn'; agent = None; state = MG['reset'](); trail = [(state['x'], state['y'])]
    try:
        draw_all()
    except Exception:
        traceback.print_exc()

root.bind('<Key>', on_key)
draw_all()
root.after(400, tick)
root.mainloop()
