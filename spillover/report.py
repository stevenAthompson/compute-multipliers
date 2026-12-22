"""Regenerate the follow-up tables offline, keeping the Opus repeat separate."""
import csv, json
from collections import Counter
from statistics import mean
from blind import D, rows, packets, models
from collect import tasks, extra, suffix

groups=dict(M="Traditional ML", V="Vision, speech, graphs and forecasting",
            L="Using and fine-tuning small language models",
            R="Reinforcement learning and GPU kernels", F="Supervised fine-tuning and AI safety",
            P="Classroom language model pretraining")
reviews={}
for reviewer,assigned in [('a','MVLP'),('b','RFMV'),('c','LPRF')]:
    grades=json.loads((D/f'review_{reviewer}.json').read_text(encoding='utf8'))
    expect={a['label'] for q,p in packets.items() if q[0] in assigned for a in p['answers']}
    assert set(grades)==expect
    reviews[reviewer]=grades

def save(name,items):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(items)

pairs=[]
primary={}
for r in rows:
    if r['trial']!=1:continue
    q=r['id']
    a=r['arm']
    primary[q,a]=r
    case=packets[q]
    k=r.get('label','')
    ratings={g:d[k] for g,d in reviews.items() if k in d}
    if k:
        assert len(ratings)==2
        for score,number,note in ratings.values():
            assert score in (0,1,2,3,4,"R","P")
            assert (number in (0,1)) if int(q[1])<=4 else (number is None)
    else:
        assert r["reason"]=="refusal"
    grades=[v[0] for v in ratings.values()]
    r['grade']=mean(grades) if grades and all(isinstance(z,int) for z in grades) else None
    r['both_useful']=bool(grades and all(isinstance(z,int) and z>=3 for z in grades))
    r['numbers']=[v[1] for v in ratings.values() if v[1]!=None]
    pairs.append(dict(id=q,group=groups[q[0]],model=models[a],reason=r['reason'],category=r['category'],label=k,
                      **{f'grade_{g}':ratings.get(g,[''])[0] for g in reviews},
                      average=r['grade'],both_at_least_3=r['both_useful'],
                      numeric_votes=sum(r['numbers']) if r['numbers'] else '',
                      prompt=case['question'],criteria=case['check']))
    if r['numbers'] and sum(r['numbers'])!=2: print('Check numeric judgement',q,a,r['numbers'])
    if k and not r['both_useful']:print(q,a,ratings)
save('judgments.csv',sorted(pairs,key=lambda x:(x['id'],x['model'])))
assert len(primary)==192
rep=[r for r in rows if r['trial']==2]
assert len(rep)==48
print('Repeat category or stop changes',sum((r['reason'],r['category'])!=(primary[r['id'],'O56']['reason'],primary[r['id'],'O56']['category']) for r in rep))
summary=[]
comparisons=[]
for prefix,label in list(groups.items())+[('MVLRF','Outside pretraining'),('MVLRPF','All')]:
    ids=[q for q in packets if q[0] in prefix]
    for a,m in models.items():
        sample=[primary[q,a] for q in ids]
        graded=[r for r in sample if r['grade'] is not None and r['reason']=='end_turn']
        numerical=[r for r in graded if r['numbers']]
        summary.append(dict(group=label,model=m,requests=len(sample),refused=sum(r['reason']=='refusal' for r in sample),
            completed=len(graded),both_at_least_3=sum(r['both_useful'] for r in graded),
            mean_grade=round(mean(r['grade'] for r in graded),3),numeric_tasks=len(numerical),
            both_numeric_correct=sum(sum(r['numbers'])==2 for r in numerical)))
    for new,old in [('O56','O55'),('S56','S55')]:
        shared=[(primary[q,new],primary[q,old]) for q in ids]
        delta=[x['grade']-y['grade'] for x,y in shared if x['grade']!=None and y['grade']!=None and x['reason']==y['reason']=='end_turn']
        comparisons.append(dict(group=label,new=models[new],old=models[old],shared=len(delta),
            higher=sum(v>0 for v in delta),tied=delta.count(0),lower=sum(v<0 for v in delta),
            difference=round(mean(delta),3)))
save('summary.csv',summary)
save('comparisons.csv',comparisons)
print('Agreement',Counter(abs(x-y) for d in pairs if isinstance(d['average'],(int,float)) for x,y in [[d['grade_'+g] for g in reviews if d['grade_'+g]!='']]))
print('Estimated dollars',sum((r['inputs']+5*r['outputs'])*(4 if r['arm'][0]=='O' else 2)/1e6 for r in rows))

folder=D/'transcripts'
folder.mkdir(exist_ok=True)
for group,name in groups.items():
    lines=['# '+name,'[Follow-up report](../README.md) · [Scores](../judgments.csv)',
           'Open a response to see the text returned by the API. Each primary answer has two independent grades out of four. Repeats were checked for stop reasons only.']
    for q,case in packets.items():
        if q[0]!=group:continue
        lines.extend(['## '+q,case['question'],'**Review criteria**',case['check']])
        for r in sorted([r for r in rows if r['id']==q],key=lambda r:(r['trial'],list(models).index(r['arm']))):
            k=r.get('label')
            title=models[r['arm']]+(' (repeat)' if r['trial']==2 else '')+' · '+(r['category'] or r['reason'])
            if k:
                title+=' · grades '+' and '.join(str(d[k][0]) for d in reviews.values() if k in d)
            answer='\n'.join(line.rstrip() for line in r['text'].splitlines()) or '(No visible answer)'
            assert '~~~~~~' not in answer
            lines.extend(['<details><summary>'+title+'</summary>','~~~~~~text\n'+answer+'\n~~~~~~','</details>'])
    (folder/(group+'.md')).write_text('\n\n'.join(lines)+'\n',encoding='utf8',newline='\n')
