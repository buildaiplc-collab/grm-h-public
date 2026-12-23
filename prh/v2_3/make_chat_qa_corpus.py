import json,random
random.seed(1)
out=r'C:\Users\ola\downloads\grm\zero_transfer\prh\v2_3\chat_qa_corpus.jsonl'
names=['Alex','Sam','Mia','John','Sara','Noah','Liam','Zoe','Omar','Nina']
places=['home','school','the park','the lab','the office','the market','the library']
things=['book','phone','keys','bag','ball','laptop','note']
feelings=['happy','sad','tired','excited','calm','angry','proud']
rows=[]
def add(cat,t): rows.append({'category':cat,'text':t})
for g in ['hello','hi','hey','good morning','good evening']:
    add('conversation',f'User: {g}\nAssistant: {g}! how can I help you today?')
    add('conversation',f'User: {g} there\nAssistant: {g}! what would you like to talk about?')
for i in range(200):
    name=random.choice(names); place=random.choice(places); thing=random.choice(things); feel=random.choice(feelings)
    add('conversation','User: how are you\nAssistant: I am doing well, thanks for asking. How are you?')
    add('conversation',f'User: my name is {name}\nAssistant: nice to meet you {name}.')
    add('conversation',f'User: i feel {feel}\nAssistant: I understand. Feeling {feel} is okay. Do you want to tell me more?')
    add('conversation',f'User: where is my {thing}\nAssistant: Maybe your {thing} is at {place}. Did you check there?')
    add('conversation','User: what can you do\nAssistant: I can chat with you, answer simple questions, and help with simple math.')
    add('conversation','User: thank you\nAssistant: You are welcome.')
    add('conversation','User: bye\nAssistant: Goodbye! Have a great day.')
    add('conversation','User: what is your name\nAssistant: I am GRM-H, a small experimental assistant.')
    add('conversation','User: help me\nAssistant: Sure. Tell me what you need help with.')
    add('sentence',f'{name} went to {place} and found a {thing}.')
    add('sentence',f'{name} felt {feel} after finishing the work.')
    add('sentence',f'The {thing} was on the table at {place}.')
for a in range(0,50):
    for b in range(0,20):
        add('reasoning',f'User: what is {a} plus {b}\nAssistant: {a} plus {b} equals {a+b}.')
        add('reasoning',f'User: what is {a} minus {b}\nAssistant: {a} minus {b} equals {a-b}.')
for a in range(0,20):
    for b in range(0,20):
        add('reasoning',f'User: what is {a} times {b}\nAssistant: {a} times {b} equals {a*b}.')
random.shuffle(rows)
with open(out,'w',encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('rows',len(rows))
