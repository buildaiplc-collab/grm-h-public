#!/usr/bin/env python3
"""
GRM-1 explainer video  ->  MP4

Renders an animated, camera-driven explainer (zooms, pans, subtitles, fast-forward)
of the GRM-1 pipeline, using the REAL data of your worker.med + model.wmm:
real codes, real MR matrices, real contexts, real hidden activations, real
fourth-decimal control digits.

    pip install pillow numpy imageio-ffmpeg        (ffmpeg on PATH also works)
    python make_video.py                           # -> grm1_explainer.mp4  (1080p, 30 fps)
    python make_video.py --preview                 # fast 540p draft
    python make_video.py --prompt "what is a matrix" --lang en
    python make_video.py --still 30.5 frame.png    # render a single frame (debug / thumbnail)

Options: --fps --width --ss (anti-aliasing factor) --speed (global time compression)
         --lang fr|en --workers N --range A:B (frame range) --out file.mp4
"""
import argparse, math, os, random, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grm1                                                     # noqa: E402

F32 = np.float32
LANG = "fr"

# ----------------------------------------------------------------------------
# palette / maths
# ----------------------------------------------------------------------------
BG = (10, 15, 26); PANEL = (20, 29, 46); PANEL2 = (28, 41, 66); LINE = (54, 72, 104)
TEXT = (232, 238, 248); MUTED = (132, 148, 176)
BLUE = (91, 156, 255); VIOLET = (172, 138, 255); GREEN = (79, 209, 161)
ORANGE = (255, 180, 84); RED = (255, 107, 107); YEL = (255, 214, 102)

def clamp(x, a=0.0, b=1.0): return a if x < a else b if x > b else x
def prog(t, a, b): return clamp((t - a) / (b - a)) if b > a else (1.0 if t >= a else 0.0)
def smooth(x): x = clamp(x); return x * x * (3 - 2 * x)
def smoother(x): x = clamp(x); return x * x * x * (x * (x * 6 - 15) + 10)
def lerp(a, b, t): return a + (b - a) * t
def mix(c1, c2, t): return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))
def rgba(c, a=255): return (c[0], c[1], c[2], int(clamp(a, 0, 255)))

RAMP = [(0.0, (26, 38, 60)), (0.35, (48, 92, 170)), (0.7, (91, 156, 255)), (1.0, (255, 214, 120))]
def heat(v, vmax=1.0):
    t = clamp(v / vmax if vmax else 0.0) ** 0.6
    for (a, ca), (b, cb) in zip(RAMP, RAMP[1:]):
        if t <= b:
            return mix(ca, cb, (t - a) / (b - a))
    return RAMP[-1][1]

# ----------------------------------------------------------------------------
# texts (FR / EN)
# ----------------------------------------------------------------------------
TX = {
    "t1": ("01 · ENCODEUR", "01 · ENCODER"),
    "t2": ("02 · DÉCOMPOSITION & DÉCODEURS", "02 · SPLIT & DECODERS"),
    "t3": ("03 · PRODUIT EXTERNE", "03 · OUTER PRODUCT"),
    "t4": ("04 · CONTEXTE", "04 · CONTEXT"),
    "t5": ("05 · RÉSEAU  W1 · ReLU · W2", "05 · NETWORK  W1 · ReLU · W2"),
    "t6": ("06 · TABLE DES NID", "06 · NID TABLE"),
    "t7": ("07 · CONTRÔLE 4e DÉCIMALE", "07 · 4th-DECIMAL CHECK"),
    "t8": ("08 · SORTIE & DÉCODEUR", "08 · OUTPUT & DECODER"),
    "text": ("texte", "text"),
    "tok": ("tokens → NID → code 32 bits", "tokens → NID → 32-bit code"),
    "toasm": ("codes u32 → cerveau ASM", "u32 codes → ASM brain"),
    "medline": ("worker.med : mot ↔ NID ↔ code 32 bits", "worker.med: word ↔ NID ↔ 32-bit code"),
    "block": ("BLOC", "BLOCK"),
    "dec": ("DÉCODEUR", "DECODER"),
    "mrdef": ("MR[i][j] = R1[i] × R2[j]", "MR[i][j] = R1[i] × R2[j]"),
    "ctxs": ("horizon court", "short horizon"),
    "ctxl": ("horizon long", "long horizon"),
    "xvec": ("x = [ MR | ctxA | ctxB ]   (48 nombres)", "x = [ MR | ctxA | ctxB ]   (48 numbers)"),
    "scores": ("scores (softmax = affichage seulement)", "scores (softmax for display only)"),
    "hid": ("neurones cachés", "hidden neurons"),
    "tbl": ("NID          mot             code 32 bits", "NID          word            32-bit code"),
    "tosend": ("→ sortie  +  ré-encodage", "→ output  +  re-encoding"),
    "mrof": ("MR de", "MR of"),
    "scaled": ("× 10 000  →", "× 10 000  →"),
    "rounded": ("arrondi", "rounded"),
    "measured": ("chiffre mesuré", "measured digit"),
    "reference": ("référence (<bos>)", "reference (<bos>)"),
    "same": ("IDENTIQUE  →  CONTINUER", "SAME  →  CONTINUE"),
    "changed": ("CHANGÉ  →  STOP", "CHANGED  →  STOP"),
    "decoded": ("décodeur Python → texte", "Python decoder → text"),
    "out": ("SORTIE", "OUTPUT"),
    "fast": ("ACCÉLÉRÉ", "FAST-FORWARD"),
    "endl1": ("prototype Python + assembleur x86-64", "Python + x86-64 assembly prototype"),
    "endl3": ("Concept non validé : aucune revendication de vitesse ou de qualité.",
              "Unvalidated concept: no speed or quality claim."),
}
def tr(k): return TX[k][0 if LANG == "fr" else 1]
def Q(x): return f"« {x} »" if LANG == "fr" else f"“{x}”"

# ----------------------------------------------------------------------------
# data: run the real model on the prompt
# ----------------------------------------------------------------------------
class Run:
    def __init__(self, prompt, med, wmm, max_steps=14):
        self.prompt = prompt
        self.w = w = grm1.Worker.load(med)
        self.m = m = grm1.load_wmm(wmm)
        self.wmm_kb = os.path.getsize(wmm) / 1024
        da, db = m["da"], m["db"]
        self.ref = m["ref"]
        self.states, self.cycles = [], []
        ca = np.zeros(16, F32); cb = np.zeros(16, F32)

        def feed(nid):
            nonlocal ca, cb
            code = int(w.codes[nid]); mr = grm1.matrix_rep(code).ravel()
            pca, pcb = ca.copy(), cb.copy()
            ca = (da * ca + mr).astype(F32); cb = (db * cb + mr).astype(F32)
            self.states.append(dict(code=code, word=w.words[nid], nid=nid, mr=mr,
                                    ca=ca.copy(), cb=cb.copy(), pca=pca, pcb=pcb))

        for c in w.encode_prompt(prompt):
            feed(w.c2id[c])
        for _ in range(max_steps):
            x = np.concatenate([self.states[-1]["mr"], ca, cb]).astype(F32)
            hid = np.maximum(m["W1"] @ x + m["b1"], 0)
            logits = m["W2"] @ hid + m["b2"]
            e = np.exp(logits - logits.max()); probs = e / e.sum()
            sel = int(np.argmax(logits))
            feed(sel)
            mr = self.states[-1]["mr"]
            s = F32(0)
            for v in mr:
                s = F32(s + v)
            N = int(np.rint(F32(s * F32(10000))))
            self.cycles.append(dict(x=x, hidden=hid, probs=probs, sel=sel, fed=len(self.states) - 1,
                                    csum=float(s), N=N, digit=N % 10, stop=(N % 10 != self.ref)))
            if N % 10 != self.ref:
                break
        self.outs = [c["sel"] for c in self.cycles]
        self.final_text = w.decode_codes([int(w.codes[i]) for i in self.outs])

# ----------------------------------------------------------------------------
# fonts
# ----------------------------------------------------------------------------
_FP = {
    ("sans", False): ["C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    ("sans", True): ["C:/Windows/Fonts/segoeuib.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
    ("mono", False): ["C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                      "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"],
    ("mono", True): ["C:/Windows/Fonts/consolab.ttf", "/System/Library/Fonts/Menlo.ttc",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"],
}
_FC = {}
def font(kind, bold, px):
    key = (kind, bold, px)
    if key not in _FC:
        f = None
        for p in _FP[(kind, bold)]:
            if os.path.exists(p):
                try:
                    f = ImageFont.truetype(p, px); break
                except Exception:
                    pass
        _FC[key] = f or ImageFont.load_default(px)
    return _FC[key]

# ----------------------------------------------------------------------------
# camera-aware frame renderer (world units: 1 unit = 1 px of a 1920x1080 view at zoom 1)
# ----------------------------------------------------------------------------
class AD(ImageDraw.ImageDraw):
    """ImageDraw whose text() honours the alpha channel of `fill` (Pillow ignores it on RGB images)."""
    def text(self, xy, text, fill=None, font=None, anchor=None, **kw):
        a = fill[3] if fill is not None and len(fill) == 4 else 255
        if a <= 2: return
        if a >= 252:
            return super().text(xy, text, fill=tuple(fill[:3]), font=font, anchor=anchor, **kw)
        x0, y0, x1, y1 = [int(v) for v in self.textbbox(xy, text, font=font, anchor=anchor)]
        pad = 3
        mask = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
        ImageDraw.Draw(mask).text((xy[0] - x0 + pad, xy[1] - y0 + pad), text, font=font, fill=int(a), anchor=anchor)
        self.pimg.paste(tuple(fill[:3]), (x0 - pad, y0 - pad), mask)

class Fr:
    def __init__(self, W, H, ss, cam):
        self.W, self.H, self.ss = W, H, ss
        self.PW, self.PH = W * ss, H * ss
        self.img = Image.new("RGB", (self.PW, self.PH), BG)
        self.d = AD(self.img, "RGBA"); self.d.pimg = self.img
        cx, cy, z = cam
        self.z = z
        self.k = z * W / 1920 * ss
        self.ox = self.PW / 2 - cx * self.k
        self.oy = self.PH / 2 - cy * self.k
        self.u = W / 1920 * ss                      # screen-space unit (HUD)
        self.lod = z < 0.45                         # zoomed out: big simplified visuals

    def sx(self, x): return x * self.k + self.ox
    def sy(self, y): return y * self.k + self.oy
    def off(self, x0, y0, x1, y1): return x1 < 0 or y1 < 0 or x0 > self.PW or y0 > self.PH

    def rect(self, x, y, w, h, fill=None, outline=None, width=2, r=0):
        x0, y0, x1, y1 = self.sx(x), self.sy(y), self.sx(x + w), self.sy(y + h)
        if self.off(x0, y0, x1, y1): return
        lw = max(1, round(width * self.k)) if outline else 0
        if r and min(x1 - x0, y1 - y0) > 4:
            self.d.rounded_rectangle([x0, y0, x1, y1], radius=min(r * self.k, (y1 - y0) / 2, (x1 - x0) / 2),
                                     fill=fill, outline=outline, width=lw)
        else:
            self.d.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=lw)

    def circle(self, x, y, rad, fill=None, outline=None, width=2):
        cx, cy, R = self.sx(x), self.sy(y), rad * self.k
        if self.off(cx - R, cy - R, cx + R, cy + R): return
        lw = max(1, round(width * self.k)) if outline else 0
        self.d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=fill, outline=outline, width=lw)

    def glow(self, x, y, rad, color, a=60):
        for i in range(6, 0, -1):
            self.circle(x, y, rad * (1 + i * 0.45), fill=rgba(color, a / i))
        self.circle(x, y, rad, fill=rgba(color, 255))

    def line(self, pts, fill, width=3):
        P = [(self.sx(x), self.sy(y)) for x, y in pts]
        xs, ys = [p[0] for p in P], [p[1] for p in P]
        if self.off(min(xs), min(ys), max(xs), max(ys)): return
        self.d.line(P, fill=fill, width=max(1, round(width * self.k)), joint="curve")

    def arrow(self, pts, fill, width=4, head=26):
        self.line(pts, fill, width)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        a = math.atan2(y1 - y0, x1 - x0)
        tri = [(x1, y1), (x1 - head * math.cos(a - .4), y1 - head * math.sin(a - .4)),
               (x1 - head * math.cos(a + .4), y1 - head * math.sin(a + .4))]
        self.d.polygon([(self.sx(x), self.sy(y)) for x, y in tri], fill=fill)

    def text(self, x, y, s, size, fill=TEXT, anchor="la", kind="sans", bold=False):
        px = int(round(size * self.k))
        if px < 5: return
        X, Y = self.sx(x), self.sy(y)
        if X < -px * len(s) or X > self.PW + px * len(s) or Y < -px * 2 or Y > self.PH + px: return
        self.d.text((X, Y), s, font=font(kind, bold, px), fill=fill, anchor=anchor)

# ----------------------------------------------------------------------------
# world layout
# ----------------------------------------------------------------------------
PW_, PH_ = 1800, 1000
ST = {"S1": (-2000, 0), "S2": (0, 0), "S3": (2000, 0), "S4": (4000, 0),
      "S8": (0, 1400), "S6": (2000, 1400), "S5": (4000, 1400), "S7": (2000, -1400)}
BADGE = {"S1": ("PYTHON · worker.med", YEL), "S2": ("ASM", GREEN), "S3": ("ASM", GREEN), "S4": ("ASM", GREEN),
         "S5": ("ASM · model.wmm", GREEN), "S6": ("ASM · model.wmm", GREEN), "S7": ("ASM", GREEN),
         "S8": ("PYTHON · worker.med", YEL)}
ZS = 0.86
def SC(name, dx=0, dy=105): return (ST[name][0] + 900 + dx, ST[name][1] + 500 + dy)

CONN = {
    "enc": [(-200, 500), (0, 500)],
    "dec_out": [(1800, 500), (2000, 500)],
    "mr_ctx": [(3800, 500), (4000, 500)],
    "ctx_net": [(4900, 1000), (4900, 1400)],
    "net_nid": [(4000, 1900), (3800, 1900)],
    "loop": [(2900, 1400), (2900, 1200), (900, 1200), (900, 1000)],
    "nid_out": [(2000, 1900), (1800, 1900)],
    "mr_ctl": [(2900, 0), (2900, -400)],
}

def path_point(pts, u):
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    d = clamp(u) * sum(seg)
    for (a, b), l in zip(zip(pts, pts[1:]), seg):
        if d <= l:
            f = d / l if l else 0
            return (lerp(a[0], b[0], f), lerp(a[1], b[1], f))
        d -= l
    return pts[-1]

def panel(r, name, act, title):
    ox, oy = ST[name]
    r.rect(ox, oy, PW_, PH_, fill=PANEL, outline=mix(LINE, BLUE, act), width=3 + 5 * act, r=30)
    if act > 0.02:
        r.rect(ox - 8, oy - 8, PW_ + 16, PH_ + 16, outline=rgba(BLUE, 90 * act), width=6, r=36)
    big = 1.35 if r.lod else 1.0
    r.text(ox + 44, oy + 24, tr(title), 50 * big, TEXT, bold=True)
    txt, col = BADGE[name]
    if r.lod:
        txt = txt.split(" · ")[0]
    fs = 28 * big
    bw = 34 * big + len(txt) * 17 * big
    r.rect(ox + PW_ - bw - 36, oy + 26, bw, 54 * big, fill=rgba(col, 40), outline=rgba(col, 200), width=2 * big, r=14)
    r.text(ox + PW_ - bw / 2 - 36, oy + 26 + 27 * big, txt, fs, col, anchor="mm", kind="mono", bold=True)

def heatmap(r, x, y, cs, mat, vmax, a=1.0, label=None, numbers=False):
    for i in range(4):
        for j in range(4):
            v = float(mat[i][j])
            c = heat(v, vmax)
            r.rect(x + j * cs, y + i * cs, cs - 4, cs - 4, fill=rgba(c, 255 * a), r=6)
            if numbers and a > .5:
                r.text(x + j * cs + (cs - 4) / 2, y + i * cs + (cs - 4) / 2, f"{v:.3f}", cs * .26,
                       rgba((255, 255, 255) if v / vmax < .7 else (10, 15, 26), 255 * a), "mm", "mono")
    if label:
        r.text(x + 2 * cs - 2, y - 14, label, 28, rgba(MUTED, 255 * a), "ms")

def wcode(code): return f"0x{code:08X}"

# ----------------------------------------------------------------------------
# stations
# ----------------------------------------------------------------------------
def draw_S1(r, run, sch, t):
    s = sch.seg("S1", t); ox, oy = ST["S1"]
    panel(r, "S1", s[2] if s else 0, "t1")
    if not s: return
    if r.lod: return lod_draw(r, run, "S1", s)
    _, p, _ = s
    r.text(ox + 60, oy + 122, tr("text"), 28, MUTED)
    r.rect(ox + 60, oy + 170, 420, 110, fill=PANEL2, outline=LINE, r=18)
    n = int(len(run.prompt) * smooth(prog(p, 0, .22)) + .999) if p > 0 else 0
    cur = "|" if int(t * 3) % 2 == 0 and p < .3 else ""
    r.text(ox + 90, oy + 225, run.prompt[:n] + cur, 54, TEXT, "lm", "mono", True)
    r.arrow([(ox + 490, oy + 225), (ox + 556, oy + 225)], rgba(MUTED, 220), 4, 22)
    ids = [st for st in run.states[:len(run.w.encode_prompt(run.prompt))]]
    for i, st in enumerate(ids):
        a = smooth(prog(p, .26 + .16 * i, .38 + .16 * i))
        if a <= 0: continue
        x, y = ox + 580 + i * 400 - (1 - a) * -30, oy + 130
        special = st["word"].startswith("<")
        col = MUTED if special else BLUE
        r.rect(x, y, 370, 330, fill=rgba(col, 28 * a + 10), outline=rgba(col, 230 * a), width=3, r=22)
        r.text(x + 185, y + 62, st["word"], 62, rgba(TEXT, 255 * a), "mm", "mono", True)
        r.text(x + 185, y + 132, f"NID-{st['nid']:03d}", 34, rgba(col, 255 * a), "mm", "mono")
        r.text(x + 185, y + 200, f"{st['code'] >> 16:04X} | {st['code'] & 0xFFFF:04X}", 46, rgba(TEXT, 255 * a), "mm", "mono", True)
        r.text(x + 185, y + 256, wcode(st["code"]), 30, rgba(MUTED, 255 * a), "mm", "mono")
        r.text(x + 185, y + 300, f"u32 #{i}", 26, rgba(MUTED, 200 * a), "mm", "mono")
    a = smooth(prog(p, .75, .95))
    r.text(ox + 60, oy + 560, tr("tok"), 38, rgba(TEXT, 255 * a))
    r.arrow([(ox + 60, oy + 640), (ox + 1700, oy + 640)], rgba(GREEN, 200 * a), 6, 30)
    r.text(ox + 1700, oy + 690, tr("toasm"), 34, rgba(GREEN, 255 * a), "ra", "mono")
    r.text(ox + 60, oy + 900, tr("medline"), 32, rgba(MUTED, 255 * a), "la", "mono")

def draw_S2(r, run, sch, t):
    s = sch.seg("S2", t); ox, oy = ST["S2"]
    panel(r, "S2", s[2] if s else 0, "t2")
    if not s: return
    if r.lod: return lod_draw(r, run, "S2", s)
    i, p, _ = s; st = run.states[i]; code = st["code"]
    r1, r2 = grm1.r_vectors(code); nib = grm1.nibbles(code)
    a0 = smooth(prog(p, 0, .1))
    r.text(ox + 60, oy + 120, f"token {Q(st['word'])}   NID-{st['nid']:03d}   {wcode(code)}", 40,
           rgba(TEXT, 255 * a0), "la", "mono", True)
    split = smooth(prog(p, .22, .36))
    gap = 44 * split
    for k in range(32):
        a = smooth(prog(p, .02 + k * .004, .09 + k * .004))
        if a <= 0: continue
        bit = (code >> (31 - k)) & 1
        half = 0 if k < 16 else 1
        x = ox + 115 + k * 46 + (k // 4) * 14 + (-gap / 2 if half == 0 else gap / 2)
        col = BLUE if half == 0 else VIOLET
        r.rect(x, oy + 215, 42, 66, fill=rgba(col, (70 if bit else 22) * a), outline=rgba(col, 170 * a), width=2, r=8)
        r.text(x + 21, oy + 248, str(bit), 36, rgba(TEXT, 255 * a), "mm", "mono", True)
    for h in (0, 1):
        a = smooth(prog(p, .24, .36))
        col = BLUE if h == 0 else VIOLET
        x0 = ox + 115 + (0 if h == 0 else 16 * 46 + 4 * 14) + (-gap / 2 if h == 0 else gap / 2)
        x1 = x0 + 16 * 46 + 3 * 14 - 4
        r.line([(x0, oy + 300), (x0, oy + 318), (x1, oy + 318), (x1, oy + 300)], rgba(col, 230 * a), 4)
        blk = (code >> 16) if h == 0 else (code & 0xFFFF)
        r.text((x0 + x1) / 2, oy + 350, f"{tr('block')} {h + 1} · 16 bits · {blk:04X}", 30, rgba(col, 255 * a), "mm", "mono", True)
    for h in (0, 1):
        col = BLUE if h == 0 else VIOLET
        hx0 = ox + 120 + h * 840
        R = r1 if h == 0 else r2
        da = smooth(prog(p, .38, .46))
        r.rect(hx0, oy + 395, 720, 190, fill=rgba(col, 22 * da), outline=rgba(col, 200 * da), width=3, r=20)
        r.text(hx0 + 22, oy + 406, f"{tr('dec')} {h + 1}", 26, rgba(col, 255 * da), "la", "mono", True)
        for c in range(4):
            cx = hx0 + 90 + c * 180
            a = smooth(prog(p, .42 + c * .025, .5 + c * .025))
            v = nib[h][c]
            r.rect(cx - 70, oy + 440, 140, 92, fill=rgba(PANEL2, 255 * a), outline=rgba(col, 255 * a), width=2, r=14)
            r.text(cx, oy + 482, f"{v:X}", 66, rgba(TEXT, 255 * a), "mm", "mono", True)
            r.text(cx, oy + 556, f"{v:04b}", 24, rgba(MUTED, 255 * a), "mm", "mono")
            b = smooth(prog(p, .56 + c * .02, .64 + c * .02))
            r.arrow([(cx, oy + 590), (cx, oy + 656)], rgba(MUTED, 220 * b), 4, 18)
            r.text(cx + 18, oy + 612, "÷ 15", 24, rgba(MUTED, 255 * b), "la", "mono")
            cnt = smooth(prog(p, .62 + c * .03, .8 + c * .03))
            val = float(R[c]) * cnt
            r.rect(cx - 80, oy + 665, 160, 112, fill=rgba(heat(val), 255 * b), outline=rgba(col, 255 * b), width=2, r=14)
            r.text(cx, oy + 721, f"{val:.4f}", 38, rgba((255, 255, 255) if val < .6 else (10, 15, 26), 255 * b), "mm", "mono", True)
        a = smooth(prog(p, .84, .96))
        r.text(hx0 + 360, oy + 840, f"R{h + 1} = [" + ", ".join(f"{float(v):.4f}" for v in R) + "]", 30,
               rgba(col, 255 * a), "mm", "mono", True)

def draw_S3(r, run, sch, t):
    s = sch.seg("S3", t); ox, oy = ST["S3"]
    panel(r, "S3", s[2] if s else 0, "t3")
    if not s: return
    if r.lod: return lod_draw(r, run, "S3", s)
    i, p, _ = s; st = run.states[i]
    r1, r2 = grm1.r_vectors(st["code"]); mr = st["mr"].reshape(4, 4)
    r.text(ox + 60, oy + 140, "MR = R1^T · R2", 48, BLUE, "la", "mono", True)
    r.text(ox + 60, oy + 215, tr("mrdef"), 30, MUTED, "la", "mono")
    r.text(ox + 60, oy + 830, "4 × 4 · FP32", 40, VIOLET, "la", "mono", True)
    gx, gy, cw, ch = ox + 700, oy + 300, 240, 150
    kcur = int(clamp((p - .08) / .8) * 16 - 1e-6)
    ic, jc = kcur // 4, kcur % 4
    for j in range(4):
        r.rect(gx + j * cw + 10, oy + 210, cw - 20, 72, fill=heat(float(r2[j])), outline=rgba(YEL, 255 if (jc == j and p < .92) else 60), width=3, r=12)
        r.text(gx + j * cw + cw / 2, oy + 246, f"{float(r2[j]):.4f}", 34, (255, 255, 255) if r2[j] < .6 else (10, 15, 26), "mm", "mono", True)
        r.text(gx + j * cw + cw / 2, oy + 196, f"R2[{j}]", 24, MUTED, "ms", "mono")
    for i2 in range(4):
        r.rect(ox + 470, gy + i2 * ch + 10, 200, ch - 20, fill=heat(float(r1[i2])), outline=rgba(YEL, 255 if (ic == i2 and p < .92) else 60), width=3, r=12)
        r.text(ox + 570, gy + i2 * ch + ch / 2 + 14, f"{float(r1[i2]):.4f}", 36, (255, 255, 255) if r1[i2] < .6 else (10, 15, 26), "mm", "mono", True)
        r.text(ox + 570, gy + i2 * ch + 30, f"R1[{i2}]", 24, (200, 210, 230), "mm", "mono")
    for k in range(16):
        a = smooth(prog(p, .08 + .8 * k / 16, .08 + .8 * k / 16 + .05))
        if a <= 0: continue
        i2, j = k // 4, k % 4; v = float(mr[i2][j])
        cur = (k == kcur and p < .92)
        r.rect(gx + j * cw + 5, gy + i2 * ch + 5, cw - 10, ch - 10, fill=rgba(heat(v), 255 * a),
               outline=YEL if cur else rgba(LINE, 255 * a), width=6 if cur else 2, r=14)
        r.text(gx + j * cw + cw / 2, gy + i2 * ch + ch / 2, f"{v:.4f}", 42,
               rgba((255, 255, 255) if v < .6 else (10, 15, 26), 255 * a), "mm", "mono", True)
    if 0 < p < .92:
        r.text(ox + 60, oy + 330, f"R1[{ic}] = {float(r1[ic]):.4f}", 34, TEXT, "la", "mono")
        r.text(ox + 60, oy + 385, f"R2[{jc}] = {float(r2[jc]):.4f}", 34, TEXT, "la", "mono")
        r.text(ox + 60, oy + 450, f"→ {float(mr[ic][jc]):.4f}", 44, YEL, "la", "mono", True)

def draw_S4(r, run, sch, t):
    s = sch.seg("S4", t); ox, oy = ST["S4"]
    panel(r, "S4", s[2] if s else 0, "t4")
    if not s: return
    if r.lod: return lod_draw(r, run, "S4", s)
    i, p, _ = s; st = run.states[i]
    da, db = run.m["da"], run.m["db"]
    rows = [("ctxA", .5 if abs(da - .5) < 1e-6 else float(da), st["pca"], st["ca"], 2.0, tr("ctxs"), (0.0, .12, .2, .4)),
            ("ctxB", float(db), st["pcb"], st["cb"], 4.0, tr("ctxl"), (.38, .48, .52, .68))]
    for n, (name, dec, prev, new, vmax, hz, (a0, a1, a2, a3)) in enumerate(rows):
        y = oy + 150 + n * 300; cs = 62
        ap = smooth(prog(p, a0, a1 + .06)); am = smooth(prog(p, a1, a1 + .1)); an = smooth(prog(p, a2, a3))
        heatmap(r, ox + 80, y, cs, prev.reshape(4, 4), vmax, ap, f"{name} (avant)")
        r.text(ox + 410, y + 124, f"× {dec:g}  +", 38, rgba(TEXT, 255 * am), "mm", "mono", True)
        heatmap(r, ox + 520, y, cs, st["mr"].reshape(4, 4), 1.0, am, "MR")
        r.text(ox + 850, y + 124, "=", 48, rgba(TEXT, 255 * an), "mm", "mono", True)
        heatmap(r, ox + 920, y, cs, new.reshape(4, 4), vmax, an, f"{name} (après)")
        r.text(ox + 1250, y + 70, f"{name} ← {dec:g} · {name} + MR", 34, rgba(YEL, 255 * an), "la", "mono", True)
        r.text(ox + 1250, y + 125, hz, 30, rgba(MUTED, 255 * an), "la")
    ax = smooth(prog(p, .68, .8))
    r.text(ox + 80, oy + 715, tr("xvec"), 36, rgba(TEXT, 255 * ax), "la", "mono", True)
    xv = np.concatenate([st["mr"], st["ca"], st["cb"]])
    for k in range(48):
        a = smooth(prog(p, .72 + k * .005, .78 + k * .005))
        seg = k // 16; vmax = (1.0, 2.0, 4.0)[seg]
        r.rect(ox + 84 + k * 34, oy + 780, 32, 64, fill=rgba(heat(float(xv[k]), vmax), 255 * a), r=5)
    for sgi, (nm, col) in enumerate([("MR · 16", BLUE), ("ctxA · 16", VIOLET), ("ctxB · 16", GREEN)]):
        a = smooth(prog(p, .9, 1.0)); x0 = ox + 84 + sgi * 16 * 34
        r.line([(x0, oy + 860), (x0 + 16 * 34 - 4, oy + 860)], rgba(col, 255 * a), 5)
        r.text(x0 + 8 * 34, oy + 900, nm, 30, rgba(col, 255 * a), "mm", "mono", True)

def draw_S5(r, run, sch, t):
    s = sch.seg("S5", t); ox, oy = ST["S5"]
    panel(r, "S5", s[2] if s else 0, "t5")
    if not s: return
    if r.lod: return lod_draw(r, run, "S5", s)
    j, p, _ = s; cy = run.cycles[j - 1]
    x, hid, probs = cy["x"], cy["hidden"], cy["probs"]
    H = len(hid); cols = 16; rows = (H + cols - 1) // cols
    ax = smooth(prog(p, 0, .15))
    xm = max(float(x.max()), 1e-6)
    for k in range(48):
        cx, cyy = ox + 70 + (k % 6) * 56, oy + 250 + (k // 6) * 56
        r.rect(cx, cyy, 50, 50, fill=rgba(heat(float(x[k]), xm), 255 * ax), r=8)
    r.text(ox + 70 + 3 * 56 - 3, oy + 215, "x · 48", 32, rgba(TEXT, 255 * ax), "mm", "mono", True)
    hx0, hy0, sp = ox + 520, oy + 270, 40
    rng = random.Random(7)
    al = smooth(prog(p, .12, .3))
    for _ in range(70):
        a = (ox + 70 + rng.randrange(6) * 56 + 25, oy + 250 + rng.randrange(8) * 56 + 25)
        b = (hx0 + rng.randrange(cols) * sp, hy0 + rng.randrange(rows) * sp)
        r.line([a, b], rgba(BLUE, 26 * al), 2)
    hm = max(float(hid.max()), 1e-6)
    for n in range(H):
        c, rr = n % cols, n // cols
        a = smooth(prog(p, .2 + c * .016, .3 + c * .016))
        v = float(hid[n]) / hm
        r.circle(hx0 + c * sp, hy0 + rr * sp, 14, fill=rgba(heat(v) if v > 0 else (30, 42, 66), 255 * a))
    r.text(hx0 + (cols - 1) * sp / 2, oy + 215, f"{H} {tr('hid')}", 32, rgba(TEXT, 255 * al), "mm", "mono", True)
    top = list(np.argsort(-probs)[:10])
    pb = smooth(prog(p, .48, .74)); win = smooth(prog(p, .76, .9))
    bx = ox + 1500
    r.text(ox + 1280, oy + 150, tr("scores"), 24, rgba(MUTED, 255 * pb), "la")
    for n, nid in enumerate(top):
        y = oy + 210 + n * 62
        a = pb; w_ = 250 * float(probs[nid]) * a
        isw = (nid == cy["sel"])
        col = GREEN if (isw and win > 0) else BLUE
        for q in range(4):
            if isw and win > 0:
                r.rect(bx - 4 * q, y - 4 * q, max(w_, 6) + 8 * q, 44 + 8 * q, fill=rgba(GREEN, 18 * win), r=10)
        r.rect(bx, y, max(w_, 4), 44, fill=rgba(col, 255 * a), r=8)
        r.text(bx - 16, y + 22, run.w.words[nid], 32, rgba(TEXT if not isw else GREEN, 255 * a), "rm", "mono", isw)
        r.text(bx + max(w_, 4) + 12, y + 22, f"{100 * float(probs[nid]):.0f}%", 26, rgba(MUTED, 255 * a), "lm", "mono")
    for _ in range(40):
        a = (hx0 + rng.randrange(cols) * sp, hy0 + rng.randrange(rows) * sp)
        r.line([a, (bx - 150, oy + 210 + rng.randrange(10) * 62 + 22)], rgba(BLUE, 24 * pb), 2)
    r.text(hx0 - 20, oy + 830, "h = ReLU(W1·x + b1)", 32, rgba(TEXT, 255 * al), "la", "mono")
    r.text(ox + 1250, oy + 830, "logits = W2·h + b2", 32, rgba(TEXT, 255 * pb), "la", "mono")
    if win > 0:
        r.text(ox + 1250, oy + 885, f"argmax → NID-{cy['sel']:03d}  {Q(run.w.words[cy['sel']])}", 36,
               rgba(GREEN, 255 * win), "la", "mono", True)

def draw_S6(r, run, sch, t):
    s = sch.seg("S6", t); ox, oy = ST["S6"]
    panel(r, "S6", s[2] if s else 0, "t6")
    if not s: return
    if r.lod: return lod_draw(r, run, "S6", s)
    j, p, _ = s; cy = run.cycles[j - 1]; sel = cy["sel"]; V = len(run.w.words)
    pos = sel - 26 * (1 - smoother(prog(p, 0, .45)))
    r.text(ox + 80, oy + 135, tr("tbl"), 28, MUTED, "la", "mono")
    for idx in range(int(pos) - 5, int(pos) + 7):
        if idx < 0 or idx >= V: continue
        yc = oy + 560 + (idx - pos) * 84
        if yc < oy + 190 or yc > oy + 930: continue
        isel = (idx == sel); hl = smooth(prog(p, .45, .6)) if isel else 0
        fade = clamp(1 - abs(idx - pos) / 6)
        r.rect(ox + 60, yc - 36, 1100, 72, fill=rgba(GREEN, 40 * hl) if isel else rgba(PANEL2, 150 * fade),
               outline=rgba(GREEN, 255 * hl) if isel else None, width=3, r=14)
        c = GREEN if (isel and hl > 0) else TEXT
        w = run.w
        r.text(ox + 90, yc, f"NID-{idx:03d}", 36, rgba(c, 255 * max(fade, hl)), "lm", "mono", isel)
        r.text(ox + 340, yc, w.words[idx], 38, rgba(c, 255 * max(fade, hl)), "lm", "mono", True)
        r.text(ox + 720, yc, wcode(w.codes[idx]), 36, rgba(c, 255 * max(fade, hl)), "lm", "mono")
    ch = smooth(prog(p, .68, .85))
    if ch > 0:
        x, y = ox + 1230, oy + 380
        r.rect(x, y, 500, 230, fill=rgba(GREEN, 30 * ch), outline=rgba(GREEN, 255 * ch), width=4, r=24)
        r.text(x + 250, y + 70, run.w.words[sel], 66, rgba(TEXT, 255 * ch), "mm", "mono", True)
        r.text(x + 250, y + 150, wcode(run.w.codes[sel]), 38, rgba(GREEN, 255 * ch), "mm", "mono", True)
        r.text(x + 250, y + 200, f"NID-{sel:03d}", 26, rgba(MUTED, 255 * ch), "mm", "mono")
        r.text(x + 250, y + 270, tr("tosend"), 28, rgba(GREEN, 255 * ch), "mm", "mono")

def draw_S7(r, run, sch, t):
    s = sch.seg("S7", t); ox, oy = ST["S7"]
    panel(r, "S7", s[2] if s else 0, "t7")
    if not s: return
    if r.lod: return lod_draw(r, run, "S7", s)
    j, p, _ = s; cy = run.cycles[j - 1]; st = run.states[cy["fed"]]
    mr = st["mr"]
    kk = int(prog(p, 0, .38) * 16 + .999)
    r.text(ox + 80, oy + 130, f"{tr('mrof')} {Q(st['word'])}", 32, MUTED, "la", "mono")
    heatmap(r, ox + 80, oy + 180, 78, mr.reshape(4, 4), 1.0, 1.0)
    s_part = F32(0)
    for v in mr[:kk]:
        s_part = F32(s_part + v)
    if 0 < kk < 16:
        k = kk - 1; r.rect(ox + 80 + (k % 4) * 78 - 4, oy + 180 + (k // 4) * 78 - 4, 82, 82, outline=YEL, width=5, r=8)
    r.text(ox + 460, oy + 200, "Σ MR", 38, MUTED, "la", "mono")
    r.text(ox + 460, oy + 255, f"{float(s_part):.6f}", 64, TEXT, "la", "mono", True)
    b = smooth(prog(p, .4, .55))
    r.text(ox + 460, oy + 360, f"{tr('scaled')} {float(s_part) * 10000:,.2f}".replace(",", " "), 36, rgba(TEXT, 255 * b), "la", "mono")
    r.text(ox + 460, oy + 415, f"{tr('rounded')} = {cy['N']}", 40, rgba(YEL, 255 * b), "la", "mono", True)
    c = smooth(prog(p, .55, .7))
    txt = f"{cy['N'] / 10000:.4f}"
    for n, ch in enumerate(txt):
        x = ox + 1160 + n * 78
        if n == len(txt) - 1:
            r.rect(x - 6, oy + 150, 76, 130, fill=rgba(YEL, 60 * c), outline=rgba(YEL, 255 * c), width=4, r=14)
        r.text(x + 32, oy + 215, ch, 100, rgba(YEL if n == len(txt) - 1 else TEXT, 255 * c), "mm", "mono", True)
    d_ = smooth(prog(p, .7, .84))
    for k, (lab, val, col) in enumerate([(tr("measured"), cy["digit"], YEL), (tr("reference"), run.ref, BLUE)]):
        x = ox + 300 + k * 700
        r.rect(x, oy + 540, 400, 230, fill=rgba(col, 28 * d_), outline=rgba(col, 255 * d_), width=4, r=24)
        r.text(x + 200, oy + 590, lab, 30, rgba(MUTED, 255 * d_), "mm", "mono")
        r.text(x + 200, oy + 680, str(val), 110, rgba(col, 255 * d_), "mm", "mono", True)
    r.text(ox + 850, oy + 655, "≠" if cy["stop"] else "=", 80, rgba(RED if cy["stop"] else TEXT, 255 * d_), "mm", "mono", True)
    v = smooth(prog(p, .86, .98))
    col = RED if cy["stop"] else GREEN
    r.rect(ox + 300, oy + 820, 1200, 120, fill=rgba(col, 40 * v), outline=rgba(col, 255 * v), width=5, r=26)
    r.text(ox + 900, oy + 880, tr("changed") if cy["stop"] else tr("same"), 62, rgba(col, 255 * v), "mm", "mono", True)

def draw_S8(r, run, sch, t):
    s = sch.seg("S8", t); ox, oy = ST["S8"]
    panel(r, "S8", s[2] if s else 0, "t8")
    if not s: return
    if r.lod: return lod_draw(r, run, "S8", s)
    n, p, _ = s
    final = (n == "final")
    cnt = len(run.outs) if final else n
    x, y = ox + 60, oy + 150
    for k in range(cnt):
        nid = run.outs[k]; word = run.w.words[nid]
        w_ = 60 + 30 * len(word)
        if x + w_ > ox + 1740:
            x, y = ox + 60, y + 100
        a = smooth(p / .5) if (k == cnt - 1 and not final) else 1.0
        col = ORANGE if word.startswith("<") else BLUE
        r.rect(x, y + (1 - a) * 30, w_, 78, fill=rgba(col, 40 * a), outline=rgba(col, 255 * a), width=3, r=18)
        r.text(x + w_ / 2, y + 39 + (1 - a) * 30, word, 40, rgba(TEXT, 255 * a), "mm", "mono", True)
        x += w_ + 16
    if final:
        a = smooth(prog(p, .1, .3))
        r.text(ox + 60, oy + 560, tr("decoded"), 34, rgba(MUTED, 255 * a), "la", "mono")
        txt = run.final_text; m_ = int(len(txt) * smooth(prog(p, .2, .85)))
        words = txt[:m_].split(" "); line = ""; yy = oy + 630
        for wd in words:
            if len(line) + len(wd) > 30:
                r.text(ox + 60, yy, line, 64, GREEN, "la", "mono", True); yy += 90; line = ""
            line += (" " if line else "") + wd
        r.text(ox + 60, yy, line, 64, GREEN, "la", "mono", True)

def lod_draw(r, run, name, s):
    """Simplified, large visuals used when the camera is zoomed out."""
    pl, p, act = s; ox, oy = ST[name]; a = smooth(prog(p, 0, .25)) * 255
    cx = ox + 900
    if name == "S1":
        r.text(cx, oy + 420, Q(run.prompt), 170, rgba(TEXT, a), "mm", "mono", True)
        r.text(cx, oy + 700, tr("toasm"), 70, rgba(GREEN, a), "mm", "mono")
    elif name == "S2":
        st = run.states[pl]
        r.text(cx, oy + 330, wcode(st["code"]), 120, rgba(TEXT, a), "mm", "mono", True)
        r.text(cx, oy + 540, f"{st['code'] >> 16:04X}  |  {st['code'] & 0xFFFF:04X}", 150, rgba(BLUE, a), "mm", "mono", True)
        r.text(cx, oy + 760, "hex ÷ 15  →  R1, R2", 90, rgba(MUTED, a), "mm", "mono")
    elif name == "S3":
        heatmap(r, ox + 540, oy + 200, 180, run.states[pl]["mr"].reshape(4, 4), 1.0, a / 255)
    elif name == "S4":
        st = run.states[pl]
        heatmap(r, ox + 130, oy + 290, 170, st["ca"].reshape(4, 4), 2.0, a / 255)
        heatmap(r, ox + 1000, oy + 290, 170, st["cb"].reshape(4, 4), 4.0, a / 255)
        r.text(ox + 130 + 340, oy + 240, "ctxA", 80, rgba(VIOLET, a), "ms", "mono", True)
        r.text(ox + 1000 + 340, oy + 240, "ctxB", 80, rgba(GREEN, a), "ms", "mono", True)
    elif name == "S5":
        cy = run.cycles[pl - 1]; hid = cy["hidden"]; hm = max(float(hid.max()), 1e-6)
        for n in range(len(hid)):
            v = float(hid[n]) / hm
            r.circle(ox + 120 + (n % 16) * 54, oy + 260 + (n // 16) * 54, 21, fill=rgba(heat(v) if v > 0 else (30, 42, 66), a))
        w = smooth(prog(p, .72, .88))
        r.text(ox + 1370, oy + 420, "argmax", 70, rgba(MUTED, 255 * w), "mm", "mono")
        r.text(ox + 1370, oy + 600, run.w.words[cy["sel"]], 190, rgba(GREEN, 255 * w), "mm", "mono", True)
    elif name == "S6":
        cy = run.cycles[pl - 1]; sel = cy["sel"]; w = smooth(prog(p, .45, .65))
        r.text(cx, oy + 330, f"NID-{sel:03d}", 110, rgba(MUTED, 255 * w), "mm", "mono")
        r.text(cx, oy + 560, run.w.words[sel], 230, rgba(GREEN, 255 * w), "mm", "mono", True)
        r.text(cx, oy + 810, wcode(run.w.codes[sel]), 100, rgba(TEXT, 255 * w), "mm", "mono", True)
    elif name == "S7":
        cy = run.cycles[pl - 1]; w = smooth(prog(p, .6, .8)); col = RED if cy["stop"] else GREEN
        r.text(cx, oy + 430, f"{cy['digit']}  {'≠' if cy['stop'] else '='}  {run.ref}", 300, rgba(col, 255 * w), "mm", "mono", True)
        r.text(cx, oy + 760, tr("changed") if cy["stop"] else tr("same"), 90, rgba(col, 255 * w), "mm", "mono", True)
    elif name == "S8":
        cnt = len(run.outs) if pl == "final" else pl
        words = [run.w.words[i] for i in run.outs[:cnt]]
        txt = grm1.detokenize([x for x in words if not x.startswith("<")]) + (" <eos>" if words and words[-1] == "<eos>" else "")
        lines, cur = [], ""
        for wd in txt.split(" "):
            if len(cur) + len(wd) > 17:
                lines.append(cur); cur = wd
            else:
                cur = (cur + " " + wd).strip()
        lines.append(cur)
        for n, l in enumerate(lines[:5]):
            r.text(ox + 80, oy + 190 + n * 150, l, 120, rgba(GREEN if pl == "final" else TEXT, 255), "la", "mono", True)

DRAW = [draw_S1, draw_S2, draw_S3, draw_S4, draw_S5, draw_S6, draw_S7, draw_S8]

# ----------------------------------------------------------------------------
# schedule: tracks, pulses, camera, subtitles
# ----------------------------------------------------------------------------
class Sched:
    def __init__(self, run):
        self.run = run
        T = self.tracks = {k: [] for k in ST}
        self.pulses, self.badges = [], []
        n = len(run.cycles)
        add = lambda st, a, b, pl: T[st].append((a, b, pl))
        P = lambda a, b, c: self.pulses.append((a, b, c))

        # --- detailed walk-through ------------------------------------------------
        add("S1", 10.0, 15.0, None)
        add("S2", 16.5, 26.5, 1); add("S3", 28.0, 34.0, 1); add("S4", 35.5, 39.8, 1)
        add("S2", 39.9, 40.5, 2); add("S3", 40.2, 40.8, 2); add("S4", 40.0, 41.8, 2)
        add("S5", 43.0, 51.5, 1); add("S6", 53.0, 56.6, 1)
        add("S8", 58.0, 59.2, 1)
        i3 = run.cycles[0]["fed"]
        add("S2", 59.6, 60.3, i3); add("S3", 60.2, 60.9, i3); add("S4", 60.8, 61.5, i3)
        add("S7", 62.5, 67.5, 1)
        for a, b, c in [(15.4, 16.4, "enc"), (27, 28, "dec_out"), (34.5, 35.5, "mr_ctx"), (42, 43, "ctx_net"),
                        (52, 53, "net_nid"), (57, 58, "nid_out"), (58.6, 59.6, "loop"), (60.3, 60.9, "dec_out"),
                        (60.9, 61.9, "mr_ctl"), (60.9, 61.6, "mr_ctx")]:
            P(a, b, c)

        # --- fast-forward cycles ------------------------------------------------------
        t0 = 70.0
        durs = [1.8, 1.5, 1.2, 1.0, 0.9, 0.8, 0.8, 0.8]
        ref_detail = 67.5 - 43.0
        j = 2
        for d in durs:
            if j > n - 1: break
            self._cycle(j, t0, d); self.badges.append((t0, t0 + d, round(ref_detail / d)))
            t0 += d; j += 1
        # last (stop) cycle: slower, with the control check in detail
        if n >= 2:
            s0 = t0 + 0.2
            self._cycle(n, s0, 3.0, detail_ctl=(s0 + 3.0, s0 + 6.0))
            self.stop_t = s0 + 3.0
            self.end_ctl = s0 + 6.0
        else:
            self.stop_t = 62.5; self.end_ctl = 67.5
        self.t_dec = self.end_ctl + 0.6
        add("S8", self.t_dec, self.t_dec + 3.4, "final")
        self.t_card = self.t_dec + 4.0
        self.total = self.t_card + 5.0
        self.fast0 = 70.0; self.fast1 = s0 if n >= 2 else 70.0
        self.build_camera()
        self.build_subs()

    def _cycle(self, j, s, d, detail_ctl=None):
        run, T, P = self.run, self.tracks, lambda a, b, c: self.pulses.append((a, b, c))
        idx = run.cycles[j - 1]["fed"]
        w = [("S5", 0, .22), ("S6", .22, .38), ("S8", .34, .46), ("S2", .40, .54), ("S3", .52, .66),
             ("S7", .62, .80), ("S4", .66, .84)]
        for st, a, b in w:
            pl = j if st in ("S5", "S6", "S7") else (j if st == "S8" else idx)
            if st == "S7" and detail_ctl:
                T[st].append((detail_ctl[0], detail_ctl[1], pl)); continue
            T[st].append((s + a * d, s + b * d, pl))
        for a, b, c in [(.16, .26, "net_nid"), (.32, .40, "nid_out"), (.34, .46, "loop"), (.5, .58, "dec_out"),
                        (.6, .7, "mr_ctl"), (.62, .72, "mr_ctx"), (.78, 1.04, "ctx_net")]:
            P(s + a * d, s + b * d, c)

    def seg(self, st, t):
        cur = None
        for a, b, pl in self.tracks[st]:
            if a <= t: cur = (a, b, pl)
            else: break
        if not cur: return None
        a, b, pl = cur
        act = 1.0 if t <= b else clamp(1 - (t - b) / .6)
        return (pl, prog(t, a, b), act)

    def build_camera(self):
        OV = (1900, 600); Z0 = .228
        S2c = SC("S2")
        kf = [(0, *OV, .20), (4, *OV, .23), (9, *OV, Z0),
              (10, *SC("S1"), ZS), (15.5, *SC("S1"), ZS),
              (16.5, *S2c, ZS), (18, 900, 520, 1.05), (26.5, 900, 520, 1.05), (27.5, *S2c, ZS),
              (28, *SC("S3"), ZS), (30, *SC("S3"), ZS), (31.5, 3150, 560, 1.3), (33.5, 3150, 560, 1.3),
              (34.5, *SC("S3"), ZS), (35.5, *SC("S4"), ZS), (41.8, *SC("S4"), ZS),
              (43, *SC("S5"), ZS), (48.5, *SC("S5"), ZS), (50, 5300, 1990, 1.4), (52, 5300, 1990, 1.4),
              (53, *SC("S6"), ZS), (57, *SC("S6"), ZS),
              (58, *SC("S8"), ZS), (59.2, *SC("S8"), ZS),
              (59.6, 1900, 500, .5), (61.5, 1900, 500, .5),
              (62.5, *SC("S7"), ZS), (67.5, *SC("S7"), ZS),
              (69.3, *OV, Z0), (self.fast1, *OV, Z0),
              (self.fast1 + 1.2, 2900, 700, .42),
              (self.stop_t - .3, 2900, 700, .42), (self.stop_t + .3, *SC("S7"), ZS), (self.end_ctl, *SC("S7"), ZS),
              (self.t_dec, *SC("S8"), ZS), (self.t_dec + 3.4, *SC("S8"), ZS),
              (self.t_card, *OV, Z0), (self.total, *OV, Z0 * 1.05)]
        self.kf = sorted(kf, key=lambda k: k[0])

    def cam(self, t):
        kf = self.kf
        if t <= kf[0][0]: return kf[0][1:]
        for a, b in zip(kf, kf[1:]):
            if t <= b[0]:
                u = smoother(prog(t, a[0], b[0]))
                return (lerp(a[1], b[1], u), lerp(a[2], b[2], u), math.exp(lerp(math.log(a[3]), math.log(b[3]), u)))
        return kf[-1][1:]

    def build_subs(self):
        r = self.run; q = r.prompt
        S = [
            (0.4, 3.9, "Un modèle génératif qui raisonne avec des matrices 4×4", "A generative model that reasons with 4×4 matrices"),
            (4.0, 9.0, "Python encode et décode le texte ; le cerveau, en assembleur, fait tout le calcul.",
             "Python encodes and decodes text; the brain, in assembly, does all the computing."),
            (9.5, 15.5, f"Étape 1 — « {q} » devient des tokens. Chacun a un NID et un code de 32 bits (worker.med).",
             f"Step 1 — “{q}” becomes tokens. Each has a NID and a 32-bit code (worker.med)."),
            (16.6, 21.0, "Le code de 32 bits est coupé en deux blocs de 16 bits.", "The 32-bit code is split into two 16-bit blocks."),
            (21.2, 26.8, "Chaque bloc → 4 chiffres hexa, divisés par 15 : les vecteurs R1 et R2.",
             "Each block → 4 hex digits, divided by 15: the vectors R1 and R2."),
            (28.0, 34.2, "Produit externe : MR = R1ᵀ·R2, une matrice 4×4 en FP32.", "Outer product: MR = R1ᵀ·R2, a 4×4 FP32 matrix."),
            (35.5, 40.0, "Le contexte garde les tokens passés : ctx ← décroissance·ctx + MR, sur deux horizons.",
             "The context keeps past tokens: ctx ← decay·ctx + MR, over two horizons."),
            (40.0, 42.0, "Le token <sep> passe par le même chemin.", "The <sep> token follows the same path."),
            (43.0, 48.5, "MR + les deux contextes = 48 nombres, envoyés dans le réseau.", "MR + both contexts = 48 numbers fed to the network."),
            (48.5, 52.5, "ReLU(W1·x+b1), puis W2·h+b2 : un score par NID. Le plus grand gagne.",
             "ReLU(W1·x+b1), then W2·h+b2: one score per NID. The highest wins."),
            (53.0, 57.5, "Le NID gagnant est retrouvé dans la table : on récupère son code de 32 bits.",
             "The winning NID is looked up in the table: we get its 32-bit code."),
            (58.0, 59.5, "Le code part vers la sortie…", "The code goes to the output…"),
            (59.6, 62.0, "…et repasse par le même chemin : décodeurs, produit externe, contexte.",
             "…and goes back through the same path: decoders, outer product, context."),
            (62.6, 67.6, "Contrôle : on somme MR, on regarde la 4e décimale. Même chiffre que la référence : on continue.",
             "Check: sum MR and read the 4th decimal. Same digit as the reference: keep going."),
            (70.0, self.fast1, "La boucle tourne à pleine vitesse : un token par tour.", "The loop runs at full speed: one token per turn."),
            (self.fast1 + .3, self.stop_t - .2, "Le dernier token choisi est <eos>…", "The last chosen token is <eos>…"),
            (self.stop_t + .3, self.end_ctl, "Sa 4e décimale change : arrêt immédiat.", "Its 4th decimal changes: immediate stop."),
            (self.t_dec, self.t_dec + 3.6, "Python décode les codes en texte : « " + r.final_text + " »",
             "Python decodes the codes into text: “" + r.final_text + "”"),
        ]
        self.subs = [(a, b, fr if LANG == "fr" else en) for a, b, fr, en in S]

# ----------------------------------------------------------------------------
# HUD / overlays (screen space)
# ----------------------------------------------------------------------------
def wrap(d, s, f, maxw):
    lines, cur = [], ""
    for w in s.split(" "):
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > maxw and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    lines.append(cur)
    return lines

def hud(r, run, sch, t, tf_total):
    d, u, W, H = r.d, r.u, r.PW, r.PH
    # subtitle
    for a, b, text in sch.subs:
        if a <= t <= b:
            al = smooth(prog(t, a, a + .35)) * smooth(prog(b - t, 0, .3))
            f = font("sans", False, int(38 * u)); lines = wrap(d, text, f, W * .74)
            lh = 50 * u; bh = len(lines) * lh + 30 * u; y0 = H - bh - 58 * u
            bw = max(d.textlength(l, font=f) for l in lines) + 70 * u
            d.rounded_rectangle([W / 2 - bw / 2, y0, W / 2 + bw / 2, y0 + bh], radius=22 * u, fill=(6, 10, 18, int(215 * al)))
            for n, l in enumerate(lines):
                d.text((W / 2, y0 + 15 * u + lh * (n + .5)), l, font=f, fill=(255, 255, 255, int(255 * al)), anchor="mm")
            break
    # progress bar
    d.rectangle([0, H - 8 * u, W, H], fill=(255, 255, 255, 25))
    d.rectangle([0, H - 8 * u, W * t / sch.total, H], fill=rgba(BLUE, 230))
    # brand
    d.text((34 * u, H - 24 * u), "GRM-1", font=font("sans", True, int(30 * u)), fill=rgba(TEXT, 200), anchor="ls")
    # speed badge
    for a, b, f_ in sch.badges:
        if a <= t <= b:
            txt = f"{tr('fast')}  ×{f_}"
            fo = font("mono", True, int(34 * u)); w_ = d.textlength(txt, font=fo) + 50 * u
            d.rounded_rectangle([W - w_ - 36 * u, 30 * u, W - 36 * u, 90 * u], radius=14 * u, fill=rgba(ORANGE, 60), outline=rgba(ORANGE, 255), width=int(3 * u))
            d.text((W - w_ / 2 - 36 * u, 60 * u), txt, font=fo, fill=rgba(ORANGE), anchor="mm")
            break
    # output tape when zoomed out
    if r.z < .7:
        k = sum(1 for st in sch.tracks["S8"] if isinstance(st[2], int) and st[0] <= t)
        k = min(k, len(run.outs))
        if k:
            words = [run.w.words[i] for i in run.outs[:k]]
            txt = grm1.detokenize([w for w in words if not w.startswith("<")]) + (" <eos>" if words and words[-1] == "<eos>" else "")
            d.text((36 * u, 46 * u), f"{tr('out')} :  " + txt, font=font("mono", True, int(40 * u)), fill=rgba(GREEN), anchor="lm")
    # title card
    if t < 4.3:
        al = 1 - smooth(prog(t, 3.0, 4.3))
        d.rectangle([0, 0, W, H], fill=(10, 15, 26, int(150 * al)))
        d.text((W / 2, H * .40), "GRM-1", font=font("sans", True, int(190 * u)), fill=rgba(TEXT, 255 * al), anchor="mm")
        d.text((W / 2, H * .55), "Generative Matrix Representation Model", font=font("sans", False, int(50 * u)), fill=rgba(BLUE, 255 * al), anchor="mm")
    # end card
    if t > sch.t_card:
        al = smooth(prog(t, sch.t_card, sch.t_card + 1.2))
        d.rectangle([0, 0, W, H], fill=(10, 15, 26, int(225 * al)))
        d.text((W / 2, H * .30), "GRM-1", font=font("sans", True, int(170 * u)), fill=rgba(TEXT, 255 * al), anchor="mm")
        d.text((W / 2, H * .46), tr("endl1"), font=font("sans", False, int(46 * u)), fill=rgba(BLUE, 255 * al), anchor="mm")
        d.text((W / 2, H * .57), f"worker.med  ·  model.wmm ({run.wmm_kb:.0f} KB, {len(run.cycles[0]['hidden'])} hidden, {len(run.w.words)} NID)  ·  grm1_brain (x86-64 ASM)",
               font=font("mono", False, int(30 * u)), fill=rgba(TEXT, 230 * al), anchor="mm")
        d.text((W / 2, H * .69), tr("endl3"), font=font("sans", False, int(34 * u)), fill=rgba(MUTED, 255 * al), anchor="mm")

# ----------------------------------------------------------------------------
# frame
# ----------------------------------------------------------------------------
def render(run, sch, t, W, H, ss):
    cam = sch.cam(t)
    r = Fr(W, H, ss, cam)
    if r.k * 200 > 14:                                # dotted world grid
        step = 200; x0 = math.floor((-r.ox / r.k) / step) * step; y0 = math.floor((-r.oy / r.k) / step) * step
        for gx in range(int(x0), int(x0 + r.PW / r.k + step), step):
            for gy in range(int(y0), int(y0 + r.PH / r.k + step), step):
                r.circle(gx, gy, 3, fill=(255, 255, 255, 22))
    # connectors
    for name, pts in CONN.items():
        r.arrow(pts, rgba(LINE, 255), 6, 30)
    for a, b, name in sch.pulses:
        if a <= t <= b + .25:
            u = prog(t, a, b); x, y = path_point(CONN[name], u)
            for tr_ in range(5):
                xx, yy = path_point(CONN[name], max(0, u - tr_ * .04))
                r.circle(xx, yy, 14 - tr_ * 2, fill=rgba(YEL, 160 - tr_ * 30))
            r.glow(x, y, 16, YEL)
    for fn in DRAW:
        fn(r, run, sch, t)
    hud(r, run, sch, t, sch.total)
    img = r.img
    if ss > 1:
        img = img.resize((W, H), Image.LANCZOS if ss == 2 else Image.BOX)
    return img

# ----------------------------------------------------------------------------
# multiprocessing glue + ffmpeg
# ----------------------------------------------------------------------------
_G = {}
def _init(args):
    global LANG
    LANG = args["lang"]
    run = Run(args["prompt"], args["med"], args["wmm"])
    _G.update(run=run, sch=Sched(run), a=args)

def _work(i):
    a = _G["a"]
    t = i / a["fps"] * a["speed"]
    return i, render(_G["run"], _G["sch"], t, a["W"], a["H"], a["ss"]).tobytes()

def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        e = shutil.which("ffmpeg")
        if not e: sys.exit("ffmpeg not found: pip install imageio-ffmpeg   (or install ffmpeg)")
        return e

def main():
    global LANG
    ap = argparse.ArgumentParser(description="GRM-1 explainer video (MP4)")
    ap.add_argument("--prompt", default="hi")
    ap.add_argument("--med", default=os.path.join(HERE, "worker.med"))
    ap.add_argument("--wmm", default=os.path.join(HERE, "model.wmm"))
    ap.add_argument("--out", default=os.path.join(HERE, "grm1_explainer.mp4"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--ss", type=int, default=2, help="anti-aliasing: 1 fast, 2 good")
    ap.add_argument("--speed", type=float, default=1.0, help=">1 compresses the whole timeline")
    ap.add_argument("--lang", choices=["fr", "en"], default="fr")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--range", help="frame range A:B (partial render)")
    ap.add_argument("--preview", action="store_true", help="540p, ss=1, 20 fps")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--still", nargs=2, metavar=("SECONDS", "PNG"), help="render one frame")
    a = ap.parse_args()
    if a.preview: a.width, a.ss, a.fps = 960, 1, 20
    LANG = a.lang
    W = a.width - a.width % 2; H = int(round(W * 9 / 16)); H -= H % 2
    args = dict(prompt=a.prompt, med=a.med, wmm=a.wmm, lang=a.lang, W=W, H=H, ss=a.ss, fps=a.fps, speed=a.speed)

    if a.still:
        _init(args)
        render(_G["run"], _G["sch"], float(a.still[0]), W, H, a.ss).save(a.still[1])
        print("saved", a.still[1], "| total base duration %.1fs" % _G["sch"].total); return

    _init(args)
    total_frames = int(math.ceil(_G["sch"].total / a.speed * a.fps))
    f0, f1 = 0, total_frames
    if a.range:
        s, e = a.range.split(":"); f0, f1 = int(s or 0), min(int(e or total_frames), total_frames)
    print(f"{W}x{H} @ {a.fps} fps  ss={a.ss}  frames {f0}..{f1} of {total_frames}  ({total_frames / a.fps:.1f}s)  workers={a.workers}")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(a.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time(); n = 0
    if a.workers > 1:
        import multiprocessing as mp
        with mp.Pool(a.workers, initializer=_init, initargs=(args,)) as pool:
            for i, b in pool.imap(_work, range(f0, f1), chunksize=2):
                ff.stdin.write(b); n += 1
                if n % 30 == 0: print(f"\r{n}/{f1 - f0} frames  {n / (time.time() - t0):.1f} fps", end="", flush=True)
    else:
        for i in range(f0, f1):
            ff.stdin.write(_work(i)[1]); n += 1
            if n % 30 == 0: print(f"\r{n}/{f1 - f0} frames  {n / (time.time() - t0):.1f} fps", end="", flush=True)
    ff.stdin.close(); ff.wait()
    print(f"\nwrote {a.out}  ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    main()
