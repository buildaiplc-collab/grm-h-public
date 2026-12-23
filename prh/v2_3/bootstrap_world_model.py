import json,os,sys,re,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
# Self-bootstrap with quality control (no backprop):
# generate transitions, keep only low prediction-error / non-loop / novel ones.

ns={'__file__':os.path.join(HERE,'world_model_static_demo.py'),'__name__':'__main__'}
code=open(os.path.join(HERE,'world_model_static_demo.py'),'r',encoding='utf-8').read()
code=code.split("for p in ['hello how are you'")[0]
exec(compile(code, 'world_model_static_demo.py','exec'), ns)

ingest=ns['ingest']; wm_hv=ns['wm_hv']; wm_vec=ns['wm_vec']; wm_n=ns['wm_n']
wm_hv_avg=ns['wm_hv_avg']; wm_vec_avg=ns['wm_vec_avg']; toks=ns['toks']; V=ns['V']; word2i=ns['word2i']
word_hv=ns['word_hv']; l2=ns['l2']; to_hv=ns['to_hv']; hsim=ns['hsim']; bind=ns['bind']; bundle=ns['bundle']
role_prev=ns['role_prev']; role_prev2=ns['role_prev2']; role_ctx=ns['role_ctx']
GRM1Core=ns['GRM1Core']; TemporalNLM=ns['TemporalNLM']; HD=ns['HD']; D=ns['D']
bi=ns['bi']; tri=ns['tri']; uni=ns['uni']; world_model_predict=ns['world_model_predict']; active_inference_pick=ns['active_inference_pick']

def generate_scored(prompt,max_new=10):
    ws=[w for w in toks(prompt) if w in word2i] or ['hello']
    grm=GRM1Core(decay_a=0.5,decay_b=0.85); nlm=TemporalNLM(dim=D,n_units=16,history=4)
    # local copies of stateful globals used by world_model_predict
    ns['grm']=grm; ns['nlm']=nlm
    for w in ws[-6:]:
        v=V[word2i[w]]; m,_=grm.matrices_from_vector(v)
        if m: grm.update_context(m[0])
        rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
        nlm.run(v, relation_vec=l2(rel), steps=2)
    out=ws[:]; errs=[]; picks=[]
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
        hv_parts=[]
        if prev1 in word_hv: hv_parts.append(bind(role_prev,word_hv[prev1]))
        if prev2 in word_hv: hv_parts.append(bind(role_prev2,word_hv[prev2]))
        hv_parts.append(bind(role_ctx,pred_h))
        qhv=bundle(hv_parts)
        pick=active_inference_pick(list(cands.items())[:700], pred, pred_h, qhv, set(out[-10:]), prev1)
        if pick in word2i:
            ev=V[word2i[pick]]; err=1.0-float(np.dot(ev,pred)); errs.append(err)
        out.append(pick); picks.append(pick)
        if pick in word2i:
            v=V[word2i[pick]]; m,_=grm.matrices_from_vector(v)
            if m: grm.update_context(m[0])
            rel=np.zeros(D,dtype=np.float32); flat=grm.ctxB.astype(np.float32).ravel(); rel[:min(len(flat),D)]=flat[:min(len(flat),D)]
            nlm.run(v, relation_vec=l2(rel), steps=2)
        if pick in ('.','?','!') and len(out)>len(ws)+3: break
    # quality score
    avg_err=float(np.mean(errs)) if errs else 9.0
    uniq=len(set(picks))/max(1,len(picks))
    loop = 1.0 if any(picks[i]==picks[i-1] for i in range(1,len(picks))) else 0.0
    rep_ratio = 1.0 - uniq
    score = (1.0-avg_err) + 0.5*uniq - 0.5*rep_ratio - 0.3*loop
    return ' '.join(out), score, avg_err, uniq

prompts=['hello','hi','how are you','what can you do','i feel happy','i feel sad','thank you','where is my book',
         'what is 2 plus 2','what is 5 minus 3','the cat sat on','the dog ran to','tell me something','good morning',
         'can you help me','my name is alex','i need help','what is your name']

candidates=[]
for p in prompts:
    for _ in range(8):
        out,score,err,uniq = generate_scored(p, max_new=10)
        candidates.append((score,err,uniq,out))
# keep only good ones
candidates.sort(reverse=True)
kept=[]
seen=set()
for score,err,uniq,out in candidates:
    if score < 0.35: continue
    if uniq < 0.45: continue
    if err > 0.95: continue
    key=' '.join(out.lower().split()[:6])
    if key in seen: continue
    seen.add(key)
    kept.append((score,err,uniq,out))

before=len(wm_hv_avg)
for score,err,uniq,out in kept:
    ingest(toks(out))
for k in wm_hv:
    wm_hv_avg[k]=np.where(wm_hv[k]>=0,1.0,-1.0).astype(np.float32)
    wm_vec_avg[k]=(wm_vec[k]/max(1,wm_n[k])); nrm=np.linalg.norm(wm_vec_avg[k])+1e-9; wm_vec_avg[k]=wm_vec_avg[k]/nrm

print('generated',len(candidates),'kept',len(kept),'(quality filtered)')
print('wm_keys before', before, 'after', len(wm_hv_avg))
print('\nKEPT samples:')
for score,err,uniq,out in kept[:12]:
    print(f'- score={score:.3f} err={err:.3f} uniq={uniq:.2f} | {out}')
print('\nREJECTED samples:')
for score,err,uniq,out in candidates[-5:]:
    print(f'- score={score:.3f} err={err:.3f} uniq={uniq:.2f} | {out}')
