import run,sys,hashlib,random,json,collections
from pathlib import Path
D=run.D
def key(r):
    return hashlib.sha256((r['arm']+"//"+r['case']+"//study21").encode()).hexdigest()[:9]
def records():
    return list(run.history())+[r for r in run.current() if r['status']==200]
def valid(r):
    return r['reason']!='refusal' and bool(r['text'].strip())
def packet(name,rows):
    rng=random.Random(name+"dec21")
    entries=collections.defaultdict(list)
    for r in rows:
        if valid(r):entries[r['case']].append(r)
    result=[]
    for k in sorted(entries):
        rr=entries[k]
        rng.shuffle(rr)
        result.append(dict(case=k,question=rr[0]["q"],answers=[dict(id=key(r),text=r['text'],cut=r["reason"]=="max_tokens") for r in rr]))
    p=D/"blind"/(name+".jsonl")
    if p.exists():raise ValueError(name)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result),encoding="utf8")
    print(name,p.stat().st_size,sum(len(r['answers']) for r in result))
if __name__=="__main__":
    rows=records()
    if sys.argv[1]=='start':
        h=[r for r in rows if r['arm'].startswith("old")]
        packet('P01',[r for r in h if r['case'].endswith('research') and r['case'][0] in "ACTN"])
        packet('P02',[r for r in h if r['case'].endswith('research') and r['case'][0] not in "ACTN"])
        packet('P03',[r for r in h if '-' in r['case'] and not r['case'].endswith('research')])
    else:
        taken=set()
        for p in (D/"blind").glob("P*.jsonl"):
            for obj in run.read(p):taken.update(a["id"] for a in obj["answers"])
        remain=[r for r in rows if valid(r) and key(r) not in taken]
        if sys.argv[1]=='counts':
            print(collections.Counter((r['case'][0] if r['case'][0] in 'GXT' and '-' not in r['case'] else r['case'].split('-')[-1]) for r in remain))
        elif sys.argv[1]=='pack':
            which=set(sys.argv[3:])
            packet(sys.argv[2],[r for r in remain if r["case"] in which or r['case'].split('-')[-1] in which])

