"""Produce masked review packets from primary responses. Never runs generated code."""
import json,random
from collect import D,models,tasks,extra,suffix,plan

rows=[json.loads(l) for l in (D/'observations.jsonl').read_text(encoding="utf8").splitlines()]
rows.extend(json.loads(l) for l in (D/'extra.jsonl').read_text(encoding="utf8").splitlines())
assert [(r['id'],r['arm'],r['trial']) for r in rows]==list(plan())+list(plan(extra))
assert all(r['returned']==models[r['arm']] for r in rows)
rng=random.Random(912)
packets={}
for q,t in (tasks|extra).items():
    answers=[r for r in rows if r['id']==q and r['trial']==1 and r['reason']!='refusal' and r['text'].strip()]
    rng.shuffle(answers)
    packet=dict(id=q,question=t['prompt']+suffix,check=t['check'],answers=[])
    for r in answers:
        r['label']=f'{rng.getrandbits(36):09x}'
        packet['answers'].append(dict(label=r['label'],answer=r['text'],capped=r['reason']=='max_tokens'))
    packets[q]=packet
if __name__=='__main__':
    folder=D/'masked'
    folder.mkdir(exist_ok=True)
    for group in 'MVLRPF':
        lines=[json.dumps(v,ensure_ascii=False) for q,v in packets.items() if q.startswith(group)]
        (folder/(group+'.jsonl')).write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
        print(group,sum(map(len,lines)))
