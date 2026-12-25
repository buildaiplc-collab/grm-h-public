"""MAPMEM live demo (no HDC): EC map + competitive HC memory bank.

EC: entity codes in R^D, relations = per-block rotations (grid-like modules).
HC: slot bank of seen facts; retrieval = top-k cosine over slot keys.
Zero-shot test: grandparent = parent∘parent (never trained as a relation).

Run live:  python -m mapmem.family_demo
Headless test: python -m mapmem.family_demo --test
"""
from __future__ import annotations
import math, random, sys
import numpy as np
import torch
import torch.nn.functional as F

# ---------------- family graph (ground truth) ----------------
NAMES = ["Adam","Eve","Cain","Abel","Seth","Awan","Azura","Enoch","Enosh","Beta","Gamma","Lamech","Noa"]
IDX = {n:i for i,n in enumerate(NAMES)}
PARENTS = {
    "Cain": ["Adam","Eve"], "Abel": ["Adam","Eve"], "Seth": ["Adam","Eve"],
    "Enoch": ["Cain","Awan"], "Enosh": ["Seth","Azura"],
    "Lamech": ["Enoch","Beta"], "Noa": ["Enosh","Gamma"],
}
SPOUSES = [("Adam","Eve"),("Cain","Awan"),("Seth","Azura"),("Enoch","Beta"),("Enosh","Gamma")]

def build_edges():
    edges = []  # (a, relation, b) seen primitives only
    for child, ps in PARENTS.items():
        for p in ps:
            edges.append((p, "parent_of", child))
            edges.append((child, "child_of", p))
    for a,b in SPOUSES:
        edges.append((a,"spouse_of",b)); edges.append((b,"spouse_of",a))
    kids = list(PARENTS.keys())
    for i,a in enumerate(kids):
        for b in kids[i+1:]:
            if set(PARENTS[a]) & set(PARENTS[b]) and (a,b) not in SPOUSES and (b,a) not in SPOUSES:
                edges.append((a,"sibling_of",b)); edges.append((b,"sibling_of",a))
    return edges

EDGES = build_edges()
RELATIONS = ["parent_of","child_of","spouse_of","sibling_of"]
RIDX = {r:i for i,r in enumerate(RELATIONS)}

def true_answers(anchor, chain):
    cur = {anchor}
    graph = {}
    for a,r,b in EDGES:
        graph.setdefault((a,r), set()).add(b)
    for r in chain:
        nxt=set()
        for x in cur: nxt |= graph.get((x,r), set())
        cur=nxt
        if not cur: break
    return cur

# ---------------- model ----------------
class MAPMEM:
    def __init__(self, dim=32, seed=0):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.dim=dim; self.blocks=dim//2
        n=len(NAMES)
        self.emb = torch.nn.Parameter(torch.randn(n, dim)*0.3)
        self.theta = torch.nn.Parameter(torch.zeros(len(RELATIONS), self.blocks))
        self.edges = [(IDX[a], RIDX[r], IDX[b]) for a,r,b in EDGES]
        self.slots = []  # HC bank: (key_code np, target_idx, fact_text)

    def _rot(self, x, theta_r):
        # x: [..., dim], theta_r: [blocks]
        pairs = x.reshape(*x.shape[:-1], self.blocks, 2)
        c, s = torch.cos(theta_r), torch.sin(theta_r)
        x0, x1 = pairs[...,0], pairs[...,1]
        out = torch.stack([x0*c - x1*s, x0*s + x1*c], dim=-1)
        return out.reshape(*x.shape[:-1], self.dim)

    def codes(self):
        e = self.emb.reshape(len(NAMES), self.blocks, 2)
        e = F.normalize(e, dim=-1)
        return e.reshape(len(NAMES), self.dim).detach()

    def train_ec(self, epochs=2500, lr=0.03, margin=1.0):
        opt = torch.optim.Adam([self.emb, self.theta], lr=lr)
        ea = torch.tensor([e[0] for e in self.edges]); eb = torch.tensor([e[2] for e in self.edges])
        er = torch.tensor([e[1] for e in self.edges])
        n=len(NAMES)
        for epoch in range(epochs):
            codes = F.normalize(self.emb.reshape(n,self.blocks,2), dim=-1).reshape(n,self.dim)
            pred = self._rot(codes[ea], self.theta[er])
            pos_d = ((pred - codes[eb])**2).sum(-1)
            # contrastive over ALL entities (directly optimizes nearest-neighbour decode)
            d_all = torch.cdist(pred, codes)  # [E, N]
            ce = F.cross_entropy(-d_all*3.0, eb)
            loss = pos_d.mean() + ce
            opt.zero_grad(); loss.backward(); opt.step()
            if epoch in (0, epochs//2, epochs-1):
                pass
        # build HC slot bank from seen facts (keys = EC-predicted target codes)
        self.slots=[]
        codes=self.codes()
        for (a,r,b),(_,rs,_) in zip(self.edges, EDGES):
            with torch.no_grad():
                key = self._rot(codes[a:a+1], self.theta[r:r+1])[0].numpy()
            self.slots.append((key, b, f"{NAMES[a]} -{rs}-> {NAMES[b]}"))
        return float(loss.item())

    def predict_code(self, anchor_idx, chain):
        with torch.no_grad():
            code = self.codes()[anchor_idx:anchor_idx+1]
            for r in chain:
                code = self._rot(code, self.theta[RIDX[r]:RIDX[r]+1])
            return code[0].numpy()

    def decode(self, code):
        codes=self.codes().numpy()
        sims = codes @ code / (np.linalg.norm(codes,axis=1)*np.linalg.norm(code)+1e-9)
        return int(np.argmax(sims)), sims

    def hc_retrieve(self, code, k=3):
        scored=[]
        for key,tgt,fact in self.slots:
            s=float(key@code/(np.linalg.norm(key)*np.linalg.norm(code)+1e-9))
            scored.append((s,tgt,fact))
        scored.sort(reverse=True)
        return scored[:k]

def evaluate(model: MAPMEM):
    codes=model.codes()
    seen_ok=0
    for a,r,b in model.edges:
        p,_=model.decode(model.predict_code(a,[RELATIONS[r]]))
        seen_ok += int(p==b)
    # zero-shot: grandparent (parent∘parent), great-grandparent (x3), grandchild (child∘child)
    def zs(chain, label):
        ok=tot=0
        for name in NAMES:
            ans=true_answers(name, chain)
            if not ans: continue
            p,_=model.decode(model.predict_code(IDX[name], chain))
            ok += int(NAMES[p] in ans); tot+=1
        print(f"zero-shot {label}: {ok}/{tot}")
        return ok,tot
    print(f"seen edges: {seen_ok}/{len(model.edges)}")
    zs(["parent_of","parent_of"], "grandparent_of")
    zs(["parent_of"]*3, "great-grandparent_of")
    zs(["child_of","child_of"], "grandchild_of")
    zs(["sibling_of","parent_of"], "parent-of-sibling(=parent)")

def pca2(codes):
    X=codes-codes.mean(0)
    _,_,Vt=np.linalg.svd(X, full_matrices=False)
    return X@Vt[:2].T, Vt[:2]

# ---------------- live GUI ----------------
def run_live():
    import tkinter as tk
    model=MAPMEM(dim=32)
    loss=model.train_ec(epochs=2500)
    codes=model.codes().numpy()
    coords, Vt = pca2(codes)
    # normalize coords to canvas
    mn, mx = coords.min(0), coords.max(0)
    def to_xy(p2):
        u=(p2-mn)/(mx-mn+1e-9)
        return 30+u[0]*440, 30+u[1]*360
    pt_xy=[to_xy(c) for c in coords]

    root=tk.Tk(); root.title("MAPMEM live (EC map + HC memory, no HDC) - zero-shot relational retrieval")
    canvas=tk.Canvas(root,width=500,height=420,bg="#0b1020",highlightthickness=0); canvas.pack(side="left")
    panel=tk.Frame(root,bg="#0b1020",width=360); panel.pack(side="right",fill="y")
    title=tk.Label(panel,text="MAPMEM LIVE",fg="#7cf4a5",bg="#0b1020",font=("Consolas",14,"bold")); title.pack(pady=4)
    sub=tk.Label(panel,text=f"EC trained (loss {loss:.3f}) • HC slots={len(model.slots)}\nClick relations to build a query path.\nGrandparent (parent∘parent) was NEVER trained.",fg="#d7e2ff",bg="#0b1020",font=("Consolas",9),justify="left"); sub.pack(padx=6)
    var=tk.StringVar(value="Enoch"); tk.OptionMenu(panel,var,*NAMES).pack(pady=4)
    chain=[]; chain_var=tk.StringVar(value="query: —")
    tk.Label(panel,textvariable=chain_var,fg="#ffd36e",bg="#0b1020",font=("Consolas",10,"bold")).pack(pady=2)
    def add_rel(r):
        chain.append(r); chain_var.set("query: "+" ∘ ".join(chain)); draw()
    for r in ["parent_of","child_of","spouse_of","sibling_of"]:
        tk.Button(panel,text=f"+ {r}",command=lambda r=r: add_rel(r),width=22).pack(pady=1)
    def preset(name, ch):
        chain.clear(); chain.extend(ch); chain_var.set("query: "+" ∘ ".join(chain)); var.set(name); draw(); do_query()
    tk.Button(panel,text="▶ grandparent: Enoch→parent∘parent",command=lambda: preset("Enoch",["parent_of","parent_of"])).pack(pady=2)
    tk.Button(panel,text="▶ great-grandparent: Lamech→parent³",command=lambda: preset("Lamech",["parent_of"]*3)).pack(pady=2)
    tk.Button(panel,text="▶ grandchild: Adam→child∘child",command=lambda: preset("Adam",["child_of","child_of"])).pack(pady=2)
    tk.Button(panel,text="CLEAR",command=lambda: (chain.clear(), chain_var.set("query: —"), draw())).pack(pady=2)
    tk.Button(panel,text="QUERY",command=lambda: do_query(),fg="#0b1020",bg="#ffd36e",font=("Consolas",11,"bold")).pack(pady=6)
    result=tk.Label(panel,text="pick anchor + relations, then QUERY",fg="#eaf2ff",bg="#0b1020",font=("Consolas",10),justify="left",wraplength=350); result.pack(padx=6)
    state={"pred_xy":None,"true_set":set(),"anchor":None}
    def draw():
        canvas.delete("all")
        for i,(x,y) in enumerate(pt_xy):
            canvas.create_oval(x-4,y-4,x+4,y+4,fill="#7cb7ff",outline="")
            canvas.create_text(x,y-11,text=NAMES[i],fill="#d7e2ff",font=("Consolas",8))
        a=var.get()
        if a in IDX:
            x,y=pt_xy[IDX[a]]; canvas.create_oval(x-9,y-9,x+9,y+9,outline="#7cf4a5",width=2)
        for name in state["true_set"]:
            if name in IDX:
                x,y=pt_xy[IDX[name]]; canvas.create_oval(x-13,y-13,x+13,y+13,outline="#ffd36e",width=2)
        if state["pred_xy"]:
            x,y=state["pred_xy"]; canvas.create_text(x,y,text="★",fill="#ff8ea1",font=("Consolas",18))
        canvas.create_text(250,405,text="EC map (PCA of entity codes) • green=anchor • gold=true answers • ★=predicted code",fill="#9fb0d6",font=("Consolas",9))
    def do_query():
        if not chain: return
        a=var.get(); code=model.predict_code(IDX[a], chain)
        pidx,sims=model.decode(code); pred=NAMES[pidx]
        ans=true_answers(a, chain); ok = pred in ans
        p2=((code-codes.mean(0))@Vt.T)
        state["pred_xy"]=to_xy(p2); state["true_set"]=ans; state["anchor"]=a
        recs=model.hc_retrieve(code,3)
        rec_txt="\n".join(f"  {s:.2f}  {fact}" for s,_,fact in recs)
        result.config(text=f"{a}: {' ∘ '.join(chain)}\nPREDICTED: {pred}   {'✓ CORRECT' if ok else '✗ wrong'}\nTRUE: {', '.join(sorted(ans)) if ans else '∅'}\nHC retrieved (top-3 slots):\n{rec_txt}")
        draw()
    draw(); root.mainloop()

if __name__=="__main__":
    if "--test" in sys.argv:
        m=MAPMEM(dim=32); print("loss", m.train_ec(epochs=2500)); evaluate(m)
    else:
        run_live()
