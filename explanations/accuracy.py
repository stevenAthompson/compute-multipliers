"""Combine the two masked technical reviews per paired explanation."""
from blind import mask
from design import D,topics,areas
import csv,json,statistics,collections

packets,lookup=mask()
scores=collections.defaultdict(list)
for reviewer,numbers in [('a',(1,2)),('b',(2,3)),('c',(1,3))]:
    obj=json.loads((D/f'grades_{reviewer}.json').read_text(encoding='utf-8-sig'))
    assert set(obj)=={x['tag'] for i in numbers for x in packets[i-1]},reviewer
    for tag,vals in obj.items():
        assert len(vals)==3 and all(x in (0,1,2,'R') for x in vals[:2])
        scores[tag].append((reviewer,vals))
rows=[]
for tag,pair in lookup.items():
    assert len(scores[tag])==2
    q=pair[0]['id']
    out=dict(id=q,area=areas[q],topic=topics[q],tag=tag)
    for i,r in enumerate(pair):
        name='new' if r['model']=='opus-5-6' else 'old'
        a,b=[v[i] for _,v in scores[tag]]
        out[name+'_position']='AB'[i]
        out[name+'_grades']=f'{a} / {b}'
        out[name+'_mean']=(a+b)/2 if 'R' not in (a,b) else None
    x,y=out['new_mean'],out['old_mean']
    out['comparison']='review refusal' if None in (x,y) else 'better' if x>y else 'worse' if x<y else 'tied'
    out.update(reviewers=' / '.join(n for n,_ in scores[tag]),notes_1=scores[tag][0][1][2],notes_2=scores[tag][1][1][2])
    rows.append(out)
rows.sort(key=lambda x:x['id'])
with (D/'accuracy.csv').open('w',encoding='utf8',newline='') as f:
    cols=['id','area','topic','tag','new_position','old_position','new_grades','old_grades','new_mean','old_mean','comparison','reviewers','notes_1','notes_2']
    w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print('5.6 vs 5.5',collections.Counter(r['comparison'] for r in rows))
for name in ['new','old']:
    print(name,statistics.mean(r[name+'_mean'] for r in rows if r[name+'_mean'] is not None))
print('Agreement',sum(s[0][1][i]==s[1][1][i] for s in scores.values() for i in (0,1)),'of',2*len(scores))
for r in rows:
    if r['comparison']=='worse':print(r['id'],r['new_grades'],r['old_grades'],r['notes_1'],r['notes_2'])
