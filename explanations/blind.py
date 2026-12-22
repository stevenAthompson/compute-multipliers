"""Create masked review packets for first-form paired answers."""
from design import D,topics,areas,prompt
import json,random

def mask():
    pairs={}
    for line in (D/'observations.jsonl').read_text(encoding='utf8').splitlines()[:600]:
        r=json.loads(line)
        if r['task']=='explain' and r['id'] in topics:
            pairs.setdefault(r['id'],[]).append(r)
    assert len(pairs)==150 and all(len(v)==2 for v in pairs.values())
    rng=random.Random(221224)
    ids=sorted(pairs)
    rng.shuffle(ids)
    packets=[[],[],[]]
    lookup={}
    for q in ids:
        pair=pairs[q]
        if not all(r['reason']=='end_turn' and r['text'].strip() for r in pair):continue
        rng.shuffle(pair)
        tag=f'{rng.getrandbits(32):08x}'
        assert tag not in lookup
        lookup[tag]=pair
        packets[min(range(3),key=lambda k:len(packets[k]))].append(dict(tag=tag,question=prompt(q,'explain'),A=pair[0]['text'],B=pair[1]['text']))
    return packets,lookup
if __name__=='__main__':
    for i,packet in enumerate(mask()[0],1):
        (D/f'masked{i}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in packet),encoding='utf8',newline='\n')
        print(i,len(packet))
