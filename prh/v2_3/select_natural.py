import json,random,os
from collections import Counter
random.seed(0)
p=r'prh/v2/data/dataset_manifest.jsonl'
by={}
with open(p,'r',encoding='utf-8') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        o=json.loads(line)
        cat=o.get('category','')
        if cat in ('synthetic_compositional','structured','symbol'): continue
        t=o.get('text','').strip()
        if not (2<=len(t)<=80): continue
        if not any(c.isalpha() for c in t): continue
        by.setdefault(cat,[]).append(t)
selected=[]
quotas={'sentence':400,'reasoning':300,'vocab':200,'relation':60,'ambiguous':20,'conversation':14,'multilingual':6}
for cat,q in quotas.items():
    pool=by.get(cat,[])
    random.shuffle(pool)
    selected.extend([(t,cat) for t in pool[:q]])
if len(selected)<1000:
    rest=[(t,c) for c,pool in by.items() for t in pool if (t,c) not in selected]
    random.shuffle(rest); selected.extend(rest[:1000-len(selected)])
selected=selected[:1000]
random.shuffle(selected)
os.makedirs(r'prh/v2_3',exist_ok=True)
with open(r'prh/v2_3/natural_1000.jsonl','w',encoding='utf-8') as f:
    for t,c in selected:
        f.write(json.dumps({'text':t,'category':c},ensure_ascii=False)+'\n')
print(len(selected), Counter(c for _,c in selected).most_common())
