import numpy as np,re
from collections import Counter
d=np.load('prh/v2_3/ctx10k_math_chat_map/ctx10k_math_chat_map.npz',allow_pickle=True)
texts=[str(x) for x in d['texts']]
c=Counter()
for t in texts:
    for w in re.findall(r"[A-Za-z']+", t.lower()): c[w]+=1
for w in ['cat','sat','on','the','mat','dog','ran','a']:
    print(w, c.get(w,0))
