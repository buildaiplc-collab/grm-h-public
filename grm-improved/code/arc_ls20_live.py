import os, sys, traceback, importlib.util
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("arc_ls20_test", os.path.join(HERE, "arc_ls20_test.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
FrontierAgent = mod.FrontierAgent; make_env = mod.make_env; frame_grid = mod.frame_grid; state_hash = mod.state_hash
ActiveInferenceAgent = mod.ActiveInferenceAgent
GameAction = mod.GameAction; GameState = mod.GameState
ACTION_BY_ID = mod.ACTION_BY_ID

PALETTE = ['#000000','#0074D9','#FF4136','#2ECC40','#FFDC00','#AAAAAA','#F012BE','#FF851B',
           '#7FDBFF','#870C25','#111827','#374151','#6B7280','#D1D5DB','#F9FAFB','#F472B6']
CELL = 9
env, frame = make_env()
grid = frame_grid(frame)
agent = ActiveInferenceAgent(seed=0)
prev_hv = None; prev_a = None
steps = 0; levels = int(frame.levels_completed); win_levels = int(frame.win_levels)
running = {'go': True, 'per_tick': 2}
status = 'playing'

root = tk.Tk()
root.title(f"ARC-AGI-3 ls20 LIVE - GRM-H frontier agent (levels {levels}/{win_levels})")
root.configure(bg='#0f172a')
canvas = tk.Canvas(root, width=64 * CELL, height=64 * CELL + 92, bg='#0f172a', highlightthickness=0)
canvas.pack()

def draw():
    canvas.delete('all')
    g = grid
    h, w = g.shape
    for i in range(h):
        for j in range(w):
            try:
                col = PALETTE[int(g[i, j]) % len(PALETTE)]
            except Exception:
                col = '#888888'
            canvas.create_rectangle(j * CELL, i * CELL, (j + 1) * CELL, (i + 1) * CELL, fill=col, outline='')
    canvas.create_text(8, 64 * CELL + 8, anchor='nw', fill='#e5e7eb', font=('Consolas', 11, 'bold'),
        text=f"step={steps} levels={levels}/{win_levels} state={frame.state} visited={len(agent.visited)} tried={len(agent.tried)}")
    canvas.create_text(8, 64 * CELL + 32, anchor='nw', fill='#9ca3af', font=('Consolas', 10),
        text=f"GRM-H frontier+WM | CTM ticks={agent.last_ticks} GRM2 surprise={agent.last_grm2_e:.2f} | guidance: {getattr(agent,'last_guidance','-')} | {status}")
    canvas.create_text(8, 64 * CELL + 54, anchor='nw', fill='#9ca3af', font=('Consolas', 10),
        text="Space pause | +/- speed | R reset agent+env")

def tick():
    global frame, grid, prev_hv, prev_a, steps, levels, status
    if not running['go']:
        root.after(100, tick); return
    try:
        for _ in range(running['per_tick']):
            avail = list(frame.available_actions) or [1, 2, 3, 4]
            a, hv, cur_sh = agent.choose(grid, avail)
            agent._apply_grm(a)
            if prev_hv is not None:
                _e, tk_ = agent.wm.observe(prev_hv, prev_a, hv); agent.last_ticks = tk_
            lv_before = int(frame.levels_completed)
            frame = env.step(ACTION_BY_ID[int(a)])
            grid = frame_grid(frame); steps += 1
            prev_hv, prev_a = hv, a
            levels = int(frame.levels_completed)
            if hasattr(agent, 'observe_transition'):
                agent.observe_transition(cur_sh, a, state_hash(grid), goal=(levels > lv_before))
            if frame.state == GameState.WIN or levels >= win_levels:
                status = f"WIN at step {steps}!"
                print(f"ls20 WIN at step {steps}", flush=True)
                break
            if frame.state == GameState.GAME_OVER:
                frame = env.reset(); grid = frame_grid(frame); prev_hv = None; prev_a = None
                status = 'game over -> reset, beliefs retained'
        root.title(f"ARC-AGI-3 ls20 LIVE - GRM-H frontier agent (levels {levels}/{win_levels}) steps={steps}")
    except Exception:
        traceback.print_exc()
    try:
        draw()
    except Exception:
        traceback.print_exc()
    root.after(60, tick)

def on_key(e):
    global env, frame, grid, agent, prev_hv, prev_a, steps, status
    if e.keysym == 'space':
        running['go'] = not running['go']
    elif e.keysym in ['plus', 'equal']:
        running['per_tick'] = min(32, running['per_tick'] * 2)
    elif e.keysym == 'minus':
        running['per_tick'] = max(1, running['per_tick'] // 2)
    elif e.keysym == 'r':
        env, frame = make_env(); grid = frame_grid(frame)
        agent = ActiveInferenceAgent(seed=0); prev_hv = None; prev_a = None; steps = 0; status = 'playing'
    draw()

root.bind('<Key>', on_key)
draw()
root.after(400, tick)
root.mainloop()
