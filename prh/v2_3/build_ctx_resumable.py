#!/usr/bin/env python
from __future__ import annotations
import json,os,sys,time,urllib.request,argparse
import numpy as np

def get_batch(url, texts):
    body=json.dumps({'content':texts}).encode()
    req=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=600) as resp:
        data=json.loads(resp.read())
    # llama.cpp /embedding returns list of {index, embedding:[[...]]}
    data=sorted(data,key=lambda d:d.get('index',0))
    embs=[]
    for d in data:
        emb=d['embedding']
        if isinstance(emb[0],list): emb=emb[0]
        embs.append(emb)
    return np.asarray(embs,dtype=np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True, help='output npz path')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--url', default='http://127.0.0.1:8099/embedding')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=500)
    args=ap.parse_args()
    rows=[json.loads(l) for l in open(args.input,'r',encoding='utf-8') if l.strip()]
    if args.limit>0: rows=rows[:args.limit]
    texts=[r['text'] for r in rows]; cats=[r.get('category','') for r in rows]
    N=len(texts)
    ck=args.checkpoint or (args.out+'.ckpt.npz')
    start=0; ctx=None
    if os.path.exists(ck):
        d=np.load(ck,allow_pickle=True)
        ctx=d['ctx'].astype(np.float32); start=int(d['done'])
        print(f'resume from {start}/{N}', flush=True)
    else:
        ctx=None
    t0=time.perf_counter(); done=start
    for i in range(start,N,args.batch):
        batch=texts[i:i+args.batch]
        embs=get_batch(args.url,batch)
        if ctx is None:
            dim=embs.shape[1]
            ctx=np.zeros((N,dim),dtype=np.float32)
        ctx[i:i+len(embs)]=embs
        done=i+len(embs)
        if done%max(args.save_every,args.batch)==0 or done==N:
            np.savez_compressed(ck, ctx=ctx[:done], done=np.array([done]), dim=np.array([ctx.shape[1]]))
            dt=time.perf_counter()-t0; rate=(done-start)/max(dt,1e-6)
            eta=(N-done)/max(rate,1e-6)
            print(f'progress {done}/{N}  {rate:.2f} items/s  eta {eta/60:.1f} min', flush=True)
    # finalize
    X=ctx[:N]
    # simple L2 normalize save (map build can be separate)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    np.savez_compressed(args.out, texts=np.array(texts), categories=np.array(cats), embeddings=X)
    print('saved', args.out, X.shape, flush=True)

if __name__=='__main__':
    main()
