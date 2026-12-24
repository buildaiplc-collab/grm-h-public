# GRM-H Improved: How It Works (Maze + Pong, Learn-From-Scratch)

This report explains the current live systems in this folder: a maze agent and a
Pong agent that **learn from scratch** (no expert/BFS teacher), race against
Random and Tabular-Q baselines, generate their solution from their own
experience, and write their beliefs as embeddings while learning.

Code: `maze_adelic_ctm_live.py`, `maze_3models_live.py`, `pong_scratch_live.py`,
`live_maze_pong_both.py`, `live_both_3models.py` (in repo root `prh/v2_3/` and
copied under `grm-improved/code/`).

---

## 1. Shared architecture (both games)

```
sensor view (no x,y after start / when hidden)
  -> HDC encode (hypervector of the local view / observation)
  -> GRM-1 context (ctxA/ctxB, decaying matrices per emitted primitive)
  -> GRM-2 delta-rule state S (surprise e_t read before each update)
  -> Adelic world model (real key + p-adic prefix routing; prediction-error writes)
  -> CTM ticks (extra refinement when prediction is uncertain)
  -> action primitive (UP/DOWN/LEFT/RIGHT/STAY) generated from trace memory
  -> reward (hit/goal) reinforces the experienced segment only
```

- **No runtime LLM, no backprop.** Learning is local: prediction-error-gated
  world-model writes, segment reinforcement on reward, GRM context updates.
- **Beliefs are written while learning** as embeddings:
  `maze_beliefs_embeddings.npz` (one 1024-d HDC embedding per learned cell +
  relative positions) and `pong_beliefs_embeddings.npz` (visited-state
  embeddings), plus `maze_beliefs.json` at the end of maze learning.

## 2. Maze: learn from scratch, generate (no BFS)

1. **Explore:** a frontier/random explorer wanders using only its local view
   (here + 4 neighbours). Relative pose is dead-reckoned from its own actions
   and the view's wall information — it never receives global x,y.
2. **Learn:** it records a relative map (141/144 cells in the measured run,
   729 steps) and world-model transitions with prediction-error gating.
3. **Generate:** the solution is *generated from its own successful episode*
   by loop-pruning (cutting cycles when a pose repeats): 128-step episode ->
   clean 60-step generated sequence. **No BFS/planning over the true maze.**
4. **Solve:** beginning view only; each step the trace memory
   (start view + action history + GRM-1 ctx + GRM-2 state) generates the next
   primitive; the adelic world model traces the imagined HDC state (CTM ticks).

Measured (headless): learned goal in 729 steps; solve 10/10, 60 steps each.

### Maze race (same maze, from scratch, lockstep steps)
| Learner | Result |
|---|---|
| GRM-H explorer (ours) | **goal at 729 steps** (141 cells) |
| Random walk | not found in 200,000 steps |
| Tabular-Q (local-view state) | not found in 200,000 steps; only 13 aliased states |

### GRM-1 vs GRM-2 as the maze trace key (20 eval episodes each)
| Key | Wins | Avg steps | Keys |
|---|---:|---:|---:|
| explicit history (baseline) | 20/20 | 30.0 | 30 |
| GRM-1 ctxB only | 20/20 | 30.0 | 30 |
| GRM-2 S[:128] only | 0/20 | 601 | 7 (collapse) |
| both (+history) | 20/20 | 30.0 | 30 |

GRM-1's decaying context preserved the action-prefix history; GRM-2's
delta-rule state (beta=0.85) mostly encodes recent actions (targeted
replacement), so prefixes collided. (Earlier maze, 7x7, path length 30;
current 25x25 maze path length 60.)

## 3. Pong: temporal reasoning under occlusion

- The ball is **hidden while approaching the paddle** (`vx<0, bx<10`).
  The agent then receives no ball coordinates — only last-seen/imagined state
  + current paddle position. This is the temporal-reasoning test: the agent
  must carry state forward in time.
- Current code advances an **imagined ball** one physics tick per hidden step
  (visual-primitive trace with wall bounces) instead of a frozen last-seen.
  (An earlier frozen-memory version produced the race numbers below; the
  freeze-vs-advance A/B was interrupted before completing — treat the
  advancing trace as implemented-but-not-yet-measured.)
- **Learning is reward-only:** random/frontier exploration, segment
  reinforcement when a hit occurs, small penalty on the last actions of a
  missed segment. No expert actions anywhere.

### Pong 10-seed final (train to 50 hits, then greedy eval 10k steps; advancing-trace code)
| Learner | Steps to 50 hits (mean±std) | Greedy eval hits/10k (mean±std) |
|---|---:|---:|
| GRM-H (ours) | **5,900.4 ± 714.0** | **193.5 ± 29.8** |
| Tabular-Q (coarse bins) | 6,159.6 ± 465.4 | 91.5 ± 19.7 |
| Random | — | 52.9 ± 5.2 |

Race-to-50 is essentially tied (ours faster on 5/10 seeds), but retained
policy quality clearly favors ours: ~2.1x Q's eval hits, ahead on every seed.
(Earlier single-seed frozen-memory run: ours 50th hit at 5,571 steps, Q at
47 hits then; greedy 20k: ours 221 / Q 207 / Random 101.)

Honest limits: best rally stayed at 1 in greedy eval for ours/Q (no long
rallies yet). Free-form text generation remains incoherent without a language
constraint layer (see earlier reports).

## 3b. Maze ablations: plain frontier baseline + darkness/guidance

**PlainFrontier baseline** (same sensor/frontier policy/dead-reckoning map, NO
HDC/GRM/world-model), radius-1 sensor, 10 seeds:

| Metric | GRM-H explorer | PlainFrontier |
|---|---:|---:|
| Steps to goal | 23,699.8 ± 34,676.7 | identical seed-for-seed |
| Solve length when found | generated 60 (9/10) | BFS-on-map 60 (9/10) |
| Solve after map erasure | trace replay still works | BFS fails 0/10 |

Exploration tie is expected: GRM recording is passive during exploration.
GRM-H's deltas are representational (trace-memory solve, beliefs-as-embeddings).

**Darkness (radius-2 sensor, rest of maze dark) + guidance**, 5 seeds,
steps-to-goal (plain column is the same plain frontier with radius-2 sensor):

| Seed | Plain | Max-error curiosity | Min-error (uncertainty reduction) |
|---|---:|---:|---:|
| 0 | 2,259 | 823 | 809 |
| 1 | 739 | 24,616 | 7,157 |
| 2 | 37,189 | 63,601 | 63,629 |
| 3 | 11,907 | DNF@80k | DNF@80k |
| 4 | 78,047 | DNF@80k | 6,266 |

Neither guidance direction reliably beats plain frontier (min-error wins 2/5,
max-error 1/5; both high-variance). The frontier+map policy dominates;
prediction-error ordering mostly reshuffles luck on this maze.

## 3c. ARC-AGI-3 ls20 (live test, in progress)

Wrapper: pip `arc-agi` 0.9.8 (`Arcade.make('ls20')`, downloaded locally).
Game: LS20, 7 levels (`win_levels=7`), available actions ACTION1-4.
Live viewer: `code/arc_ls20_live.py` (frame `(1,64,64)` stack; `GameAction`
must be constructed via an id->member map — `GameAction(1)`/`from_id` fail
before enum iteration).

Headless comparison (15,000-step cap each, same harness):
| Agent | Level 1 completed at | Levels by cap | Visited states |
|---|---:|---:|---:|
| GRM-H frontier+WM (ours) | **1,427 steps** | 1 (stalls on L2, visited plateaus at 1,555) | 1,555 |
| PlainFrontier (no HDC/GRM/WM) | 2,544 steps | 1 (still expanding: 2,532 visited) | 2,532 |
| Random | never | 0 | — |

Ours solves level 1 ~1.8x faster than plain frontier (min-prediction-error
frontier ordering); Random never solves it. Neither frontier agent finishes
level 2 within the cap — ours cycles known transitions there, plain is still
expanding its visited set at cap. Full-game (7 levels) completion: not yet
achieved by any agent here.

**Guidance ablation** (stop at level 1, cap 6,000 steps; 5 agent seeds):
guidance-on (ours) / guidance-off (world model records, random frontier
choice) / plain (no world model):

| Seed | Ours (guidance) | Ours no-guide | Plain |
|---|---:|---:|---:|
| 0 | **1,427** | DNF | 2,544 |
| 1 | DNF | DNF | DNF |
| 2 | DNF | DNF | DNF |
| 3 | DNF | DNF | DNF |
| 4 | DNF | DNF | DNF |

Only seed 0 was solved by anyone within cap. Guidance-on was fastest there,
but with a single success cell total the world-model guidance effect is
**not established** — ls20 level-1 completion under frontier exploration is
seed-luck dominated at this cap. (Note no-guide still differs from plain in
the all-tried fallback, so the three arms are not perfectly matched.)

**Active-inference variant** (action chosen by argmin expected free energy
from the learned transition counts: ambiguity − epistemic novelty −
pragmatic novelty; world-model prior for unseen pairs; no coin flips except
ties), same cap/protocol:

| Seed | Active-inference | Best previous (any variant) |
|---|---:|---:|
| 0 | DNF (2,915 visited) | ours-guidance 1,427 |
| 1 | **4,428** | DNF (all) |
| 2 | **3,898** | DNF (all) |
| 3 | DNF | DNF |
| 4 | DNF | DNF |

Active inference is the only variant to solve seeds 1–2 (2/5 vs 1/5 for
guidance-frontier and plain), but it DNF'd seed 0 where both frontier
variants solved. With rare-event counts this small, treat it as promising,
not proven: EFE selection changes *which* states get explored (active
visited ~2,900–3,000 in DNF seeds) rather than guaranteeing faster coverage.

## 4. Earlier results preserved in this repo

- Pong control (expert-trained, critical occlusion): adelic_mixed_strict
  (real fine state + p-adic routing, last-seen memory, no fallback, no hidden
  access) **303 hits / 17 misses / 7.58** vs stateless 269/61/6.72.
- GRM-1 Pong integration (matrix/control-digit keys): 299/33/7.05.
- World-model text cosine improved with GRM-2/adelic selectors
  (0.45 -> 0.67 -> 0.81 for the adelic NN), but decoded text is not coherent.
- Memory (v2.3 exact-key): 1.000/0.987/0.987/0.967/0.963 @100..10000.

## 5. Run it

```powershell
cd C:\Users\ola\downloads\grm\zero_transfer
python prh/v2_3/maze_3models_live.py        # maze: 3 models playing
python prh/v2_3/pong_scratch_live.py        # pong: race + play
python prh/v2_3/live_both_3models.py        # both games, 3 models each, one window
```

Controls: `+`/`-` speed, `Space` pause, `R` restart.

## 6. What is NOT claimed

- Not a general pathfinder at solve time: the maze solution is generated from
  the agent's own experienced trajectory (loop-pruned), then replayed via
  trace memory. It does not search a true map (no BFS teacher/planner).
- Pong PLAY is a learned exact-state policy; it does not plan long rallies.
- No coherent free-form text generation; no PRH proof.
