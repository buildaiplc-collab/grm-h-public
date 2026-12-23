import json,random,os,re
from collections import Counter
random.seed(0)
p=r'prh/v2/data/dataset_manifest.jsonl'
buckets={'reasoning':[],'sentence':[],'conversation':[],'multilingual':[],'vocab':[],'relation':[],'ambiguous':[]}
with open(p,'r',encoding='utf-8') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        o=json.loads(line); cat=o.get('category',''); t=o.get('text','').strip()
        if cat not in buckets: continue
        if len(t)<1 or len(t)>120: continue
        buckets[cat].append((t,cat))
# math/chat mix
quotas={'reasoning':4500,'sentence':3500,'conversation':17,'multilingual':14,'vocab':1500,'relation':119,'ambiguous':35}
sel=[]
for cat,q in quotas.items():
    pool=buckets[cat]; random.shuffle(pool); sel.extend(pool[:q])
# fill remaining from reasoning/sentence
need=10000-len(sel)
if need>0:
    rest=[]
    for cat in ['reasoning','sentence','vocab']:
        rest.extend(buckets[cat][quotas.get(cat,0):])
    random.shuffle(rest); sel.extend(rest[:need])
random.shuffle(sel); sel=sel[:10000]
os.makedirs('prh/v2_3',exist_ok=True)
with open('prh/v2_3/math_chat_10k.jsonl','w',encoding='utf-8') as f:
    for t,c in sel: f.write(json.dumps({'text':t,'category':c},ensure_ascii=False)+'\n')
print(len(sel), Counter(c for _,c in sel).most_common())
