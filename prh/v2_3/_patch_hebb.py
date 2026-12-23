p=r'C:\Users\ola\downloads\grm\zero_transfer\prh\v2_3\world_model_hebbian_demo.py'
s=open(p,encoding='utf-8').read()
s=s.replace(
"lam=1.0\nXtX=X.T@X + lam*np.eye(D,dtype=np.float32)\nXtY=X.T@Y\nW = np.linalg.solve(XtX, XtY).astype(np.float32)  # (D,D)\nprint('transition lines', count, 'uni',len(uni),'bi',len(bi),'tri',len(tri),'train_pairs',len(X))",
"""lam=1.0
XtX=X.T@X + lam*np.eye(D,dtype=np.float32)
XtY=X.T@Y
W = np.linalg.solve(XtX, XtY).astype(np.float32)  # (D,D)
# Hebbian/associative online learning (local, no backprop)
W_hebb=np.zeros((D,D),dtype=np.float32)
eta_hebb=0.02
print('transition lines', count, 'uni',len(uni),'bi',len(bi),'tri',len(tri),'train_pairs',len(X))""")
old="""    # linear world-model prediction from learned embedding pairs (math, no backprop)
    wm_pred=l2(W @ ctx)
    # combine: CTM/GRM thought + world-model matrix prediction
    pred=l2(0.45*thought + 0.35*wm_pred + 0.20*ctx)
    pred_h=to_hv(pred)
    return pred, pred_h"""
new="""    # linear world-model prediction + Hebbian associative memory (local learning)
    wm_pred=l2(W @ ctx + W_hebb @ ctx)
    # combine: CTM/GRM thought + world-model matrix prediction
    pred=l2(0.45*thought + 0.35*wm_pred + 0.20*ctx)
    pred_h=to_hv(pred)
    return pred, pred_h, ctx"""
assert old in s
s=s.replace(old,new)
old2="""def generate(prompt,max_new=14):
    ws=[w for w in toks(prompt) if w in word2i] or ['hello']
    grm.reset_context(); nlm.reset()
    for w in ws[-6:]:
        v=V[word2i[w]]; m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(v, relation_vec=l2(rel), steps=2)
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else ''; prev1=out[-1]
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+2.5*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.0*c
        if not cands:
            for w,c in sorted(uni.items(), key=lambda x:-x[1])[:300]:
                if w in word2i: cands[w]=c
        pred,pred_h = world_model_predict(out)
        # context hv
        hv_parts=[]
        if prev1 in word_hv: hv_parts.append(bind(role_prev,word_hv[prev1]))
        if prev2 in word_hv: hv_parts.append(bind(role_prev2,word_hv[prev2]))
        hv_parts.append(bind(role_ctx,pred_h))
        qhv=bundle(hv_parts)
        pick=active_inference_pick(list(cands.items())[:700], pred, pred_h, qhv, set(out[-10:]), prev1)
        out.append(pick)
        if pick in word2i:
            v=V[word2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)"""
new2="""def generate(prompt,max_new=14):
    ws=[w for w in toks(prompt) if w in word2i] or ['hello']
    grm.reset_context(); nlm.reset()
    for w in ws[-6:]:
        v=V[word2i[w]]; m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(v, relation_vec=l2(rel), steps=2)
    out=ws[:]
    for _ in range(max_new):
        prev2=out[-2] if len(out)>=2 else ''; prev1=out[-1]
        cands={}
        if (prev2,prev1) in tri:
            for w,c in tri[(prev2,prev1)].items(): cands[w]=cands.get(w,0)+2.5*c
        if prev1 in bi:
            for w,c in bi[prev1].items(): cands[w]=cands.get(w,0)+1.0*c
        if not cands:
            for w,c in sorted(uni.items(), key=lambda x:-x[1])[:300]:
                if w in word2i: cands[w]=c
        pred,pred_h,ctx_vec = world_model_predict(out)
        # context hv
        hv_parts=[]
        if prev1 in word_hv: hv_parts.append(bind(role_prev,word_hv[prev1]))
        if prev2 in word_hv: hv_parts.append(bind(role_prev2,word_hv[prev2]))
        hv_parts.append(bind(role_ctx,pred_h))
        qhv=bundle(hv_parts)
        pick=active_inference_pick(list(cands.items())[:700], pred, pred_h, qhv, set(out[-10:]), prev1)
        # Hebbian / prediction-error local learning (no backprop): update association context->observed next
        if pick in word2i:
            target=V[word2i[pick]]
            err = target - pred
            global W_hebb
            W_hebb = W_hebb + eta_hebb * np.outer(err.astype(np.float32), ctx_vec.astype(np.float32))
            # small decay to keep stable
            W_hebb *= 0.999
        out.append(pick)
        if pick in word2i:
            v=V[word2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    return ' '.join(out)"""
assert old2 in s
s=s.replace(old2,new2)
open(p,'w',encoding='utf-8').write(s)
print('ok')
