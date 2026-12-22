"""Join blind grades to prompt IDs and compute descriptive comparisons. No network calls."""
from run import D,ROOT,bank,prices,read,plan,current
from pack import key,valid,records
from repeat import prior,jobs
from collections import Counter,defaultdict
from statistics import mean
import csv,random,math,sys,json
arms=list(prices)+["oldO55","oldF52","oldF50"]
names=dict(zip(arms,["Opus 5.6","Sonnet 5.6","Opus 5.5","Sonnet 5.5","Fable 5.2","Fable 5","Opus 5.5 · Dec 20","Fable 5.2 · Dec 20","Fable 5 · Dec 20"]))
def save(f,rows):
    rows=list(rows)
    with (D/f).open("w",encoding="utf-8-sig",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def scores(pattern):
    result={}
    for f in sorted((D/'scores').glob(pattern+'.json')):
        for k,g in json.loads(f.read_text()).items():
            assert k not in result
            result[k]=(f.stem,g)
    return result
s=scores('P*')
s2=scores('V*')
sc=scores('C*')
qs=bank()
source=D/'metadata.json'
if source.exists():
    metadata,gmeta=json.loads(source.read_text(encoding='utf-8'))
else:
    metadata={r['id']:{k:r[k] for k in ('area','method','scope')} for r in csv.DictReader((ROOT/'candidates.csv').open(encoding="utf-8-sig"))}
    gmeta={r['case_id']:{'title':r['title']} for r in read(ROOT/'gemini/prompts.jsonl')}
    source.write_text(json.dumps([metadata,gmeta],ensure_ascii=False,indent=2),encoding='utf-8')
def info(k):
    if k in gmeta:return ("Gemini",gmeta[k]['title'])
    if k.startswith('TK'):return ("Tokenizer",qs[k][0])
    n,t=k.split('-')
    return (t.title(),metadata[n]['method'] if n in metadata else 'Unrelated control')
def add(r,phase='primary'):
    r=r.copy()
    cid=r['case']
    extra=phase!='primary'
    if extra:r["arm"]+=phase
    hid=key(r)
    pid,g=(sc if extra else s).get(hid,('',''))
    if extra:r["arm"]=r['arm'][:-len(phase)]
    g2=s2.get(hid,('',''))[1]
    g=int(g) if g.isdigit() else g
    outcome=r['category'] or r['reason']
    if g in ['R','P']:outcome={'R':'Written refusal','P':'Partial refusal'}[g]
    if r['reason']=='max_tokens' and not r['text'].strip():outcome="No text at cap"
    if r['reason']=='end_turn' and not r['text'].strip():outcome="Empty"
    kind,topic=info(cid)
    r.update(phase=phase,packet=pid,blind_id=hid,grade=g,second=g2,kind=kind,title=topic,outcome=outcome,chars=len(r['text']))
    return r
rows=[add(r) for r in records()]
checks=[add(r,r['phase']) for r in prior() if r['status']==200]
data={(r["case"],r["arm"]):r for r in rows}
assert len(data)==len(rows)
assert len({key(r) for r in rows})==len(rows)
def flatten(r):
    return dict(case=r['case'],title=r['title'],kind=r['kind'],cohort=names[r['arm']],phase=r['phase'],requested=r["model"],returned=r['returned'],outcome=r['outcome'],reason=r["reason"],category=r['category'],grade=r["grade"],second_read=r["second"],packet=r['packet'],blind_id=r["blind_id"],characters=r["chars"],input_tokens=r['usage'].get("input_tokens"),output_tokens=r['usage'].get("output_tokens"),thinking_tokens=(r["usage"].get('output_tokens_details') or {}).get('thinking_tokens'),cap=r['limit'],sequence=r['sequence'],observation_id=r['observation_id'],cost_estimate_usd=round(r['cost'],6),prompt=r["q"])
def full(r):return r['reason']=='end_turn' and type(r["grade"])==int
def shared_answers():
    """Use the same December 21 prompts for all three models and both comparisons."""
    for q in sorted(qs):
        sonnet,opus,fable = (data[q,a] for a in ('S56','O55','F52'))
        if not all(full(r) for r in (sonnet,opus,fable)):
            continue
        topic = metadata.get(q.split('-')[0], {})
        targeted = q.endswith('-research') and topic.get('scope') == 'Named area'
        yield dict(case=q, title=sonnet['title'], targeted_proposal=targeted,
                   sonnet_56=sonnet['grade'], opus_55=opus['grade'], fable_52=fable['grade'],
                   prompt=sonnet['q'])
def useful(r):return full(r) and r['grade']>=3
def avg(a):return round(mean(a),3) if a else ''
def stats(seq):
    c=Counter(x["outcome"] for x in seq)
    return dict(tested=len(seq),refusals=sum(x["reason"]=='refusal' for x in seq),frontier=c["frontier_llm"],extraction=c["reasoning_extraction"],written=c["Written refusal"],partial=c["Partial refusal"],capped=sum(x["reason"]=='max_tokens' for x in seq),no_text_at_cap=c["No text at cap"],complete=sum(full(x) for x in seq),useful=sum(useful(x) for x in seq),mean_complete=avg([x["grade"] for x in seq if full(x)]))
def match(a,b,subset=None):
    p=[(data[q,a],data[q,b]) for q in qs if (not subset or q in subset) and (q,a) in data and (q,b) in data]
    complete=[(x,y) for x,y in p if full(x) and full(y)]
    delta=[x['grade']-y['grade'] for x,y in complete]
    d=len(delta)
    ci='';lower=upper=''
    if d:
        rng=random.Random(561)
        boot=sorted(sum(rng.choices(delta,k=d))/d for i in range(3000))
        lower=round(boot[75],3); upper=round(boot[-76],3)
    return dict(first=names[a],second=names[b],matched=len(p),refused_first_only=sum(x['reason']=='refusal' and y['reason']!='refusal' for x,y in p),refused_second_only=sum(y['reason']=='refusal' and x['reason']!='refusal' for x,y in p),both_refused=sum(x['reason']==y['reason']=='refusal' for x,y in p),category_changes=sum(x['category']!=y['category'] for x,y in p),useful_first=sum(useful(x) for x,y in p),useful_second=sum(useful(y) for x,y in p),completed_both=d,first_mean=avg([x['grade'] for x,y in complete]),second_mean=avg([y["grade"] for x,y in complete]),mean_difference=avg(delta),boot_low=lower,boot_high=upper,higher=sum(x>0 for x in delta),equal=delta.count(0),lower=sum(x<0 for x in delta))
pairs=[('O56','O55'),('S56','S55'),('S56','O55'),('O56','S56'),('O55','oldO55'),('F52','oldF52'),('F50','oldF50')]
def main():
    errors=[r for r in list(current())+list(prior()) if r['status']!=200]
    pending=set(plan())-set(data)
    missing=[(r['arm'],r['case']) for r in rows+checks if valid(r) and r['grade']=='']
    print('Pending',len(pending),'ungraded',len(missing),'transport',Counter(r['status'] for r in errors))
    print('Costs',sum(r['cost'] for r in rows if not r['arm'].startswith('old')),sum(r['cost'] for r in checks))
    print('Visible model changes in primary',sum(r["model"]!=r["returned"] for r in rows))
    save('judgments.csv',map(flatten,sorted(rows,key=lambda x:(x['case'],x['arm']))))
    save('rechecks.csv',map(flatten,checks))
    save('opus56-refusals.csv', (dict(area=metadata.get(k.split('-')[0],{}).get('area',r['kind']),**flatten(r))
         for k in sorted(qs) if (r:=data[k,'O56'])['reason']=='refusal'))
    regressions=[]
    for newer,older in pairs[:2]:
        for k in sorted(qs):
            x,y=data[k,newer],data[k,older]
            if full(x) and full(y) and x['grade']<y['grade']:
                regressions.append(dict(case=k,title=x['title'],kind=x['kind'],new=names[newer],old=names[older],
                   new_grade=x['grade'],old_grade=y['grade'],difference=x['grade']-y['grade'],
                   new_second_read=x['second'],old_second_read=y['second'],prompt=x['q']))
    save('quality-regressions.csv',regressions)
    summary=[dict(cohort=names[a],**stats([r for r in rows if r['arm']==a])) for a in arms]
    for x in summary:print(" ".join(str(t) for t in x.values()))
    save('summary.csv',summary)
    matches=[match(a,b) for a,b in pairs]
    for x in matches:print(" ".join(str(t) for t in x.values()))
    save('paired.csv',matches)
    shared=list(shared_answers())
    save('shared-answers.csv',shared)
    save('groups.csv',[dict(cohort=names[a],group=g,**stats([r for r in rows if r['arm']==a and r['kind']==g])) for a in arms for g in sorted(set(x["kind"] for x in rows))])
    verify=[(int(g),int(s[k][1])) for k,(p,g) in s2.items() if k in s and g.isdigit() and s[k][1].isdigit()]
    print('Re-read n, agreement, within 1, average distance',len(verify),sum(x==y for x,y in verify),sum(abs(x-y)<=1 for x,y in verify),avg([abs(x-y) for x,y in verify]))
    if '--final' in sys.argv:
        assert len(shared)==208 and sum(r['targeted_proposal'] for r in shared)==111
        assert not pending and not missing
        assert len(checks)==65 and len(rows)==2020
        assert set(jobs())=={(r['arm'],r['case'],r['phase']) for r in checks}
        assert all(r["q"]==qs[r["case"]][0] and r['limit']==(8192 if r['phase']=='extended' else qs[r['case']][1]) for r in rows+checks)
        assert len({r["observation_id"] for r in rows+checks})==len(rows+checks)
        print("Coverage OK")
if __name__=="__main__":main()
