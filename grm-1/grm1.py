#!/usr/bin/env python3
"""
GRM-1 prototype - Python side.

Python does everything that is NOT the brain:
  * tokenizer + encoder/decoder  -> worker.med   (matrix encoder-decoder)
  * training on data             -> model.wmm    (weights matrix model)
  * glue: encode text -> u32 codes -> ASM brain -> u32 codes -> decode text

The ASM program brain/grm1_brain.asm is the brain: it decomposes each code into
two 16-bit blocks, decodes them (R1, R2), builds MR = R1^T.R2, keeps the context,
runs the network, picks the next NID and applies the fourth-decimal stop check.

Commands
    python3 grm1.py build-brain      # (Windows: python grm1.py build-brain)
    python3 grm1.py build        # corpus -> worker.med
    python3 grm1.py train        # corpus + worker.med -> model.wmm
    python3 grm1.py chat         # interactive      (or: chat -p "hello")
    python3 grm1.py inspect hi   # show NID / code / R1 / R2 / MR / control digit
    python3 grm1.py selftest     # ASM brain vs. Python reference
"""
import argparse, os, random, re, struct, subprocess, sys, time
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F32 = np.float32
IN_DIM = 48                      # [MR(16) | ctxA(16) | ctxB(16)]
SPECIALS = ["<bos>", "<sep>", "<eos>", "<unk>"]
TOKEN_RE = re.compile(r"\w+(?:-\w+)*|[^\w\s]")
WMM_MAGIC, MED_MAGIC = b"WMM1", b"MED1"


# --------------------------------------------------------------------------
# 01-03  block decomposition, decoders, outer product (reference version of
#        what the ASM brain does; used for building tables and for self-tests)
# --------------------------------------------------------------------------
def nibbles(code):
    hi, lo = (code >> 16) & 0xFFFF, code & 0xFFFF
    f = lambda b: [(b >> s) & 0xF for s in (12, 8, 4, 0)]
    return f(hi), f(lo)

def r_vectors(code):
    a, b = nibbles(code)
    return (np.array(a, F32) / F32(15)), (np.array(b, F32) / F32(15))

def matrix_rep(code):
    r1, r2 = r_vectors(code)
    return (r1[:, None] * r2[None, :]).astype(F32)          # MR = R1^T . R2

def control_digit(mr):
    """4th decimal digit of the control value (= sum of MR, FP32, row-major),
    rounded to nearest-even at 4 decimals. Identical arithmetic to the ASM."""
    s = F32(0)
    for v in mr.ravel():
        s = F32(s + v)
    n = int(np.rint(F32(s * F32(10000))))
    return n % 10


# --------------------------------------------------------------------------
# Tokenizer / detokenizer
# --------------------------------------------------------------------------
def tokenize(text):
    return TOKEN_RE.findall(text.lower())

def detokenize(words):
    out = ""
    for w in words:
        if out and not re.fullmatch(r"[,.!?;:]", w):
            out += " "
        out += w
    return out

def load_corpus(path):
    """path = un fichier .txt, ou un dossier dont tous les .txt sont lus."""
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path)
                       if f.lower().endswith(".txt"))
    else:
        files = [path]
    pairs, seen = [], set()
    for name in files:
        before = len(pairs)
        for num, line in enumerate(open(name, encoding="utf-8-sig"), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.count("|||") != 1:
                print(f"  ignoree (format) : {name} ligne {num}")
                continue
            q, a = (tokenize(t) for t in line.split("|||"))
            # une seule reponse par question (1re rencontree)
            if q and a and tuple(q) not in seen:
                seen.add(tuple(q))
                pairs.append((q, a))
        print(f"{name} : {len(pairs) - before} paires")
    if not pairs:
        sys.exit(f"aucune paire trouvee dans {path}")
    return pairs


# --------------------------------------------------------------------------
# worker.med  -  matrix encoder-decoder
# --------------------------------------------------------------------------
class Worker:
    """text <-> tokens <-> NIDs <-> 32-bit codes.  Serialized as worker.med."""

    def __init__(self, words, codes, ref_digit, seed):
        self.words, self.codes = list(words), list(codes)
        self.ref_digit, self.seed = ref_digit, seed
        self.w2id = {w: i for i, w in enumerate(self.words)}
        self.c2id = {c: i for i, c in enumerate(self.codes)}
        self.bos, self.sep, self.eos, self.unk = (self.w2id[s] for s in SPECIALS)

    # ---- build -----------------------------------------------------------
    @classmethod
    def build(cls, pairs, seed=1):
        cnt = Counter(w for q, a in pairs for w in q + a)
        vocab = SPECIALS + [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
        rng = random.Random(seed)
        rnd = lambda: rng.getrandbits(32)
        def nonzero():                       # every nibble 1..15 -> no empty rows/cols
            while True:
                c = rnd()
                if all(n for blk in nibbles(c) for n in blk):
                    return c
        codes, seen_codes, seen_mr = [], set(), set()
        bos = nonzero()
        ref = control_digit(matrix_rep(bos))
        for w in vocab:
            while True:
                c = bos if w == "<bos>" else nonzero()
                if c in seen_codes:
                    continue
                a, b = nibbles(c)
                key = tuple(np.outer(a, b).ravel())      # exact integer MR
                if key in seen_mr:
                    continue
                d = control_digit(matrix_rep(c))
                # stop rule by construction: only <eos> changes the 4th decimal
                if (w == "<eos>") == (d == ref):
                    continue
                break
            codes.append(c); seen_codes.add(c); seen_mr.add(key)
        return cls(vocab, codes, ref, seed)

    # ---- file I/O --------------------------------------------------------
    def save(self, path):
        with open(path, "wb") as f:
            f.write(MED_MAGIC)
            f.write(struct.pack("<9I", 1, len(self.words), self.ref_digit, self.bos,
                                self.sep, self.eos, self.unk, self.seed, 0))
            for w, c in zip(self.words, self.codes):
                b = w.encode("utf-8")
                f.write(struct.pack("<IH", c, len(b)) + b)

    @classmethod
    def load(cls, path):
        d = open(path, "rb").read()
        assert d[:4] == MED_MAGIC, "not a worker.med file"
        ver, V, ref, *_rest, seed, _ = struct.unpack_from("<9I", d, 4)
        off, words, codes = 40, [], []
        for _ in range(V):
            c, n = struct.unpack_from("<IH", d, off); off += 6
            words.append(d[off:off + n].decode("utf-8")); codes.append(c); off += n
        return cls(words, codes, ref, seed)

    # ---- encoder / decoder -----------------------------------------------
    def encode_prompt(self, text):
        ids = [self.bos] + [self.w2id.get(w, self.unk) for w in tokenize(text)] + [self.sep]
        return [self.codes[i] for i in ids]

    def decode_codes(self, codes):
        words = []
        for c in codes:
            i = self.c2id.get(c)
            if i is None or self.words[i] in SPECIALS:
                continue
            words.append(self.words[i])
        return detokenize(words)


# --------------------------------------------------------------------------
# model.wmm  -  weights matrix model
# --------------------------------------------------------------------------
DECAY_A, DECAY_B = 0.5, 0.85

def save_wmm(path, worker, W1, b1, W2, b2, max_len=48):
    V, H = W2.shape
    hdr = bytearray(64)
    hdr[0:4] = WMM_MAGIC
    struct.pack_into("<7I", hdr, 4, 1, V, H, IN_DIM, worker.ref_digit, worker.bos, worker.eos)
    struct.pack_into("<I", hdr, 32, max_len)
    struct.pack_into("<2f", hdr, 36, DECAY_A, DECAY_B)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(np.array(worker.codes, "<u4").tobytes())
        for a in (W1, b1, W2, b2):
            f.write(np.ascontiguousarray(a, "<f4").tobytes())

def load_wmm(path):
    d = open(path, "rb").read()
    assert d[:4] == WMM_MAGIC, "not a model.wmm file"
    _, V, H, IN, ref, bos, eos = struct.unpack_from("<7I", d, 4)
    max_len, = struct.unpack_from("<I", d, 32)
    da, db = struct.unpack_from("<2f", d, 36)
    off = 64
    codes = np.frombuffer(d, "<u4", V, off); off += 4 * V
    def take(n, shape):
        nonlocal off
        a = np.frombuffer(d, "<f4", n, off).reshape(shape).copy(); off += 4 * n
        return a
    W1 = take(H * IN, (H, IN)); b1 = take(H, (H,))
    W2 = take(V * H, (V, H)); b2 = take(V, (V,))
    return dict(V=V, H=H, ref=ref, bos=bos, eos=eos, max_len=max_len, da=F32(da), db=F32(db),
                codes=codes, W1=W1, b1=b1, W2=W2, b2=b2)


# --------------------------------------------------------------------------
# Reference brain (Python/NumPy) - same math as the ASM, for training & tests
# --------------------------------------------------------------------------
class RefBrain:
    def __init__(self, m):
        self.m = m
        self.ctxa = self.ctxb = None
    def reset(self):
        self.ctxa = np.zeros(16, F32); self.ctxb = np.zeros(16, F32)
    def feed(self, code):
        mr = matrix_rep(code).ravel()
        self.ctxa = (self.m["da"] * self.ctxa + mr).astype(F32)
        self.ctxb = (self.m["db"] * self.ctxb + mr).astype(F32)
        self.mr = mr
        return mr
    def x(self):
        return np.concatenate([self.mr, self.ctxa, self.ctxb]).astype(F32)
    def next_nid(self):
        h = np.maximum(self.m["W1"] @ self.x() + self.m["b1"], 0)
        return int(np.argmax(self.m["W2"] @ h + self.m["b2"]))
    def generate(self, prompt_codes, max_len=None):
        m = self.m
        max_len = max_len or m["max_len"]
        self.reset()
        for c in prompt_codes:
            self.feed(c)
        out = []
        while True:
            code = int(m["codes"][self.next_nid()])
            out.append(code)
            self.feed(code)
            if control_digit(self.mr.reshape(4, 4)) != m["ref"] or len(out) >= max_len:
                return out


# --------------------------------------------------------------------------
# Training (Python): MLP on [MR | ctxA | ctxB]  ->  next NID
# --------------------------------------------------------------------------
def make_dataset(worker, pairs):
    X, Y = [], []
    for q, a in pairs:
        ids = ([worker.bos] + [worker.w2id.get(w, worker.unk) for w in q] + [worker.sep]
               + [worker.w2id[w] for w in a] + [worker.eos])
        ctxa = np.zeros(16, F32); ctxb = np.zeros(16, F32)
        sep_pos = 1 + len(q)
        for t, i in enumerate(ids[:-1]):
            mr = matrix_rep(worker.codes[i]).ravel()
            ctxa = (F32(DECAY_A) * ctxa + mr).astype(F32)
            ctxb = (F32(DECAY_B) * ctxb + mr).astype(F32)
            if t >= sep_pos:                         # from <sep> on, the brain must predict
                X.append(np.concatenate([mr, ctxa, ctxb])); Y.append(ids[t + 1])
    return np.array(X, np.float64), np.array(Y)

def train_batches(X, Y, V, hidden, epochs, batch=512, lr=0.005, seed=0, log=True):
    """Meme reseau que train(), mais par petits lots : la memoire ne depend plus de N x V."""
    N = len(X)
    mu, sd = X.mean(0), X.std(0) + F32(1e-6)
    Z = (X - mu) / sd
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / IN_DIM), (hidden, IN_DIM)).astype(F32)
    W2 = rng.normal(0, np.sqrt(1 / hidden), (V, hidden)).astype(F32)
    b1, b2 = np.zeros(hidden, F32), np.zeros(V, F32)
    P = [W1, b1, W2, b2]
    M = [np.zeros_like(p) for p in P]; S = [np.zeros_like(p) for p in P]
    step = 0
    steps = (N + batch - 1) // batch
    for ep in range(1, epochs + 1):
        order = rng.permutation(N)
        total = good = 0.0
        t0 = time.time()
        for n, start in enumerate(range(0, N, batch), 1):
            idx = order[start:start + batch]
            z, y, m = Z[idx], Y[idx], len(idx)
            rows = np.arange(m)
            A = z @ W1.T + b1; H = np.maximum(A, 0)
            L = H @ W2.T + b2
            L -= L.max(1, keepdims=True)
            np.exp(L, out=L); L /= L.sum(1, keepdims=True)      # L = probabilites
            total += -np.log(L[rows, y] + 1e-12).sum()
            good += (L.argmax(1) == y).sum()
            L[rows, y] -= 1; L /= m                              # L = gradient
            dA = (L @ W2) * (A > 0)
            grads = [dA.T @ z, dA.sum(0), L.T @ H, L.sum(0)]
            step += 1
            for k, (p, g) in enumerate(zip(P, grads)):
                M[k] *= 0.9; M[k] += 0.1 * g
                S[k] *= 0.999; S[k] += 0.001 * g * g
                p -= lr * (M[k] / (1 - 0.9 ** step)) / (np.sqrt(S[k] / (1 - 0.999 ** step)) + 1e-8)
            if log and (n % 20 == 0 or n == steps):
                print(f"  epoch {ep}/{epochs}  lot {n}/{steps}", end="\r", flush=True)
        if log:
            print(f"  epoch {ep:3d}/{epochs}  loss {total / N:.4f}  acc {good / N * 100:5.1f}%"
                  f"  ({time.time() - t0:.0f} s)")
    W1f = W1 / sd[None, :]
    b1f = b1 - W1 @ (mu / sd)
    return W1f.astype(F32), b1f.astype(F32), W2, b2

def train(worker, pairs, hidden=192, epochs=4000, lr=0.01, seed=0, log=True):
    assert hidden % 4 == 0
    X, Y = make_dataset(worker, pairs)
    V, N = len(worker.words), len(X)
    if len(X) > 4000:                       # grand corpus : par petits lots
        return train_batches(X.astype(F32), Y, len(worker.words), hidden,
                             min(epochs, 20), seed=seed, log=log)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / IN_DIM), (hidden, IN_DIM)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(1 / hidden), (V, hidden));      b2 = np.zeros(V)
    P = [W1, b1, W2, b2]
    M = [np.zeros_like(p) for p in P]; S = [np.zeros_like(p) for p in P]
    onehot = np.zeros((N, V)); onehot[np.arange(N), Y] = 1
    for ep in range(1, epochs + 1):
        A = Z @ W1.T + b1; Hh = np.maximum(A, 0)
        L = Hh @ W2.T + b2
        L -= L.max(1, keepdims=True)
        E = np.exp(L); Pr = E / E.sum(1, keepdims=True)
        loss = -np.log(Pr[np.arange(N), Y] + 1e-12).mean()
        acc = (Pr.argmax(1) == Y).mean()
        dL = (Pr - onehot) / N
        gW2 = dL.T @ Hh; gb2 = dL.sum(0)
        dA = (dL @ W2) * (A > 0)
        gW1 = dA.T @ Z; gb1 = dA.sum(0)
        for k, (p, g) in enumerate(zip(P, [gW1, gb1, gW2, gb2])):
            M[k] = 0.9 * M[k] + 0.1 * g
            S[k] = 0.999 * S[k] + 0.001 * g * g
            p -= lr * (M[k] / (1 - 0.9 ** ep)) / (np.sqrt(S[k] / (1 - 0.999 ** ep)) + 1e-8)
        if log and (ep % 250 == 0 or ep == 1):
            print(f"  epoch {ep:5d}  loss {loss:.4f}  next-token acc {acc*100:5.1f}%")
        if acc == 1.0 and loss < 0.01:
            if log: print(f"  converged at epoch {ep}: loss {loss:.4f}, acc 100%")
            break
    # fold the input standardisation into layer 1 so the ASM needs no extra step
    W1f = W1 / sd[None, :]
    b1f = b1 - W1 @ (mu / sd)
    return W1f.astype(F32), b1f.astype(F32), W2.astype(F32), b2.astype(F32)


# --------------------------------------------------------------------------
# ASM brain glue
# --------------------------------------------------------------------------
IS_WIN = os.name == "nt"
BRAIN_SRC = os.path.join(HERE, "brain", "grm1_brain_win64.asm" if IS_WIN else "grm1_brain.asm")
BRAIN_BIN = os.path.join(HERE, "brain", "grm1_brain.exe" if IS_WIN else "grm1_brain")

def kernel32_x64():
    """Chemin du kernel32.lib 64 bits, meme depuis une invite Visual Studio x86."""
    import glob
    kits = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                        "Windows Kits", "10", "Lib")
    libs = glob.glob(os.path.join(kits, "*", "um", "x64", "kernel32.lib"))
    if not libs:
        sys.exit("kernel32.lib x64 introuvable : installez le SDK Windows (x64)")
    return max(libs)

def build_brain(cross_windows=False):
    """Assemble + link the ASM brain.
    Linux  : nasm -f elf64 + ld
    Windows: nasm -f win64 + MinGW gcc (or MSVC link.exe)
    cross_windows: build grm1_brain.exe from Linux with x86_64-w64-mingw32-gcc"""
    import shutil
    win = IS_WIN or cross_windows
    src = os.path.join(HERE, "brain", "grm1_brain_win64.asm" if win else "grm1_brain.asm")
    out = os.path.join(HERE, "brain", "grm1_brain.exe" if win else "grm1_brain")
    obj = out + (".obj" if win else ".o")
    if not shutil.which("nasm"):
        sys.exit("nasm not found - install it from https://www.nasm.us/ and add it to PATH")
    if not win:
        subprocess.check_call(["nasm", "-f", "elf64", "-o", obj, src])
        subprocess.check_call(["ld", "-static", "-o", out, obj])
        os.chmod(out, 0o755)
    else:
        subprocess.check_call(["nasm", "-f", "win64", "-o", obj, src])
        gcc = "x86_64-w64-mingw32-gcc" if cross_windows else "gcc"
        if shutil.which(gcc):
            subprocess.check_call([gcc, "-nostdlib", "-nostartfiles", "-Wl,-e,start",
                                   "-Wl,--subsystem,console", "-o", out, obj, "-lkernel32"])
        elif shutil.which("link"):
            subprocess.check_call(["link", "/nologo", "/subsystem:console", "/entry:start",
                                   "/nodefaultlib", "/machine:x64", "/out:" + out, obj,
                                   kernel32_x64()])
        else:
            sys.exit("no linker found: install MinGW-w64 (gcc) or run from a Visual Studio x64 prompt")
    os.remove(obj)
    print("built", out)

def run_brain(wmm_path, prompt_codes, max_len=None):
    if not os.path.exists(BRAIN_BIN):
        build_brain()
    cmd = [BRAIN_BIN, wmm_path] + ([str(max_len)] if max_len else [])
    r = subprocess.run(cmd, input=np.array(prompt_codes, "<u4").tobytes(), capture_output=True)
    if r.returncode:
        raise RuntimeError(f"brain exited with code {r.returncode}")
    return [int(c) for c in np.frombuffer(r.stdout, "<u4")]

def reply(worker, wmm_path, text, max_len=None):
    return worker.decode_codes(run_brain(wmm_path, worker.encode_prompt(text), max_len))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="GRM-1 prototype")
    ap.add_argument("cmd", choices=["build-brain", "build-brain-win", "build", "train", "chat", "inspect", "selftest"])
    ap.add_argument("word", nargs="?")
    ap.add_argument("--corpus", default=os.path.join(HERE, "data"))
    ap.add_argument("--med", default=os.path.join(HERE, "worker.med"))
    ap.add_argument("--wmm", default=os.path.join(HERE, "model.wmm"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("-p", "--prompt")
    a = ap.parse_args()

    if a.cmd == "build-brain":
        build_brain()
    elif a.cmd == "build-brain-win":
        build_brain(cross_windows=True)

    elif a.cmd == "build":
        w = Worker.build(load_corpus(a.corpus), a.seed)
        w.save(a.med)
        print(f"{a.med}: {len(w.words)} NIDs, reference digit = {w.ref_digit}")

    elif a.cmd == "train":
        w = Worker.load(a.med)
        pairs = load_corpus(a.corpus)
        print(f"training on {len(pairs)} pairs, vocab {len(w.words)}, hidden {a.hidden}")
        W1, b1, W2, b2 = train(w, pairs, a.hidden, a.epochs)
        save_wmm(a.wmm, w, W1, b1, W2, b2)
        print(f"wrote {a.wmm} ({os.path.getsize(a.wmm)/1024:.1f} KiB)")

    elif a.cmd == "chat":
        w = Worker.load(a.med)
        if a.prompt:
            print(reply(w, a.wmm, a.prompt, a.max_len)); return
        print("GRM-1 chat  (empty line to quit)")
        while True:
            try:
                t = input("you > ").strip()
            except EOFError:
                break
            if not t:
                break
            print("grm >", reply(w, a.wmm, t, a.max_len))

    elif a.cmd == "inspect":
        w = Worker.load(a.med)
        word = (a.word or "hi").lower()
        i = w.w2id.get(word)
        if i is None:
            sys.exit(f"'{word}' not in worker.med")
        c = w.codes[i]
        r1, r2 = r_vectors(c); mr = matrix_rep(c)
        np.set_printoptions(precision=4, suppress=True)
        print(f"word {word!r}  NID-{i:03d}  code 0x{c:08X}  blocks {c>>16:04X} | {c&0xFFFF:04X}")
        print("R1 =", r1); print("R2 =", r2); print("MR =\n", mr)
        d = control_digit(mr)
        print(f"control value {float(mr.sum()):.6f} -> 4th decimal digit {d} "
              f"(reference {w.ref_digit}) -> {'CONTINUE' if d == w.ref_digit else 'STOP'}")

    elif a.cmd == "selftest":
        w = Worker.load(a.med); m = load_wmm(a.wmm); rb = RefBrain(m)
        pairs = load_corpus(a.corpus)
        big = len(pairs) > 500
        if big:                      # trop long et non memorisable : echantillon
            pairs = pairs[:100]
        ok_ref = ok_asm = same = 0
        for q, ans in pairs:
            text = " ".join(q)
            pc = w.encode_prompt(text)
            asm = run_brain(a.wmm, pc); ref = rb.generate(pc)
            target = detokenize(ans)
            ok_asm += w.decode_codes(asm) == target
            ok_ref += w.decode_codes(ref) == target
            same += asm == ref
        n = len(pairs)
        print(f"ASM brain reproduces training replies : {ok_asm}/{n}")
        print(f"Python reference reproduces them      : {ok_ref}/{n}")
        print(f"ASM output == Python reference output : {same}/{n}")
        sys.exit(0 if same == n and (big or ok_asm == n) else 1)

if __name__ == "__main__":
    main()
