import json,random,os,re
from collections import Counter
random.seed(0)
p=r'prh/v2/data/dataset_manifest.jsonl'
sent=[]; vocab=[]; other=[]
with open(p,'r',encoding='utf-8') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        o=json.loads(line); cat=o.get('category',''); t=o.get('text','').strip()
        if cat in ('sentence','conversation','multilingual') and 3<=len(t)<=90:
            sent.append((t,cat))
        elif cat in ('reasoning',) and 3<=len(t)<=90:
            sent.append((t,cat))
        elif cat in ('vocab','relation','ambiguous') and 1<=len(t)<=40:
            vocab.append((t,cat))
random.shuffle(sent); random.shuffle(vocab)
sel=sent[:1500]+vocab[:500]
random.shuffle(sel)
words=set()
for t,c in sel:
    for w in re.findall(r"[a-zA-Z']+", t.lower()):
        if 1<len(w)<=20: words.add(w)
os.makedirs('prh/v2_3',exist_ok=True)
with open('prh/v2_3/natural_2000_ctx.jsonl','w',encoding='utf-8') as f:
    for t,c in sel: f.write(json.dumps({'text':t,'category':c},ensure_ascii=False)+'\n')
print('selected',len(sel),'words',len(words))
print(Counter(c for _,c in sel).most_common())
