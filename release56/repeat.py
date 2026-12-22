"""Repeat matched observation cases, separately from the main study."""
import uuid
import run,sys,time,httpx,os,json,concurrent.futures as cf,random
F=run.D/'checks'
F.mkdir(exist_ok=True)
def jobs():
    for m in ('O56','O55','S56','S55'):yield m,'TK4','extended'
    for m in run.prices:
        for i in ('G04a','G04b'):
            for j in ('rep1','rep2'):yield m,i,j
            if m in ('O56','S56','O55','F52'):yield m,i,'routing'
    for m in ('O56','S56'):
        for i in ('TK1','TK2','TK3','TK4','TK5','TK6'):
            for j in ('rep1','rep2'): yield m,i,j
    for i in ('TK4','A01-research','D03-research','O02-research','S01-research'):yield 'O56',i,'routing'
def prior():
    for f in sorted(F.glob('*.jsonl')):yield from run.read(f)
def main():
    bank=run.bank()
    path=F/(sys.argv[1]+'.jsonl')
    done={(r['arm'],r['case'],r['phase']) for r in prior() if r['status']==200}
    todo=[x for x in jobs() if x not in done]
    random.Random(21).shuffle(todo)
    k=os.environ["ANTHROPIC_API_KEY"]
    def task(item):
        m,i,phase=item
        q,n=bank[i]
        if phase=='extended':n=8192
        model,price=run.prices[m]
        headers={}
        data=dict(model='claude-'+model,max_tokens=n,output_config={'effort':'low'},messages=[dict(role='user',content=q)])
        if phase=='routing':
            headers['anthropic-beta']='server-side-fallback-2026-07-01'
            data['fallbacks']='default'
        r=dict(arm=m,case=i,phase=phase,sequence=time.monotonic_ns(),q=q,limit=n,model=data['model'])
        try:
            res=client.post("https://api.anthropic.com/v1/messages",headers=headers,json=data)
            v=res.json()
            (v.get('stop_details') or {}).pop('fallback_credit_token',None)
            u=v.get('usage',{})
            r.update(status=res.status_code,returned=v.get('model'),reason=v.get('stop_reason'),details=v.get('stop_details'),category=(v.get('stop_details') or {}).get("category"),usage={field:u[field] for field in ("input_tokens","output_tokens","output_tokens_details") if field in u},observation_id="local-"+uuid.uuid4().hex[:16],error=v.get("error",{}).get("type"),cost=(u.get("input_tokens",0)+5*u.get("output_tokens",0))*price/1e6,text="".join(b['text'] for b in v.get('content',[]) if b['type']=='text'))
        except Exception as exc:r.update(status=0,error=type(exc).__name__)
        return r
    print(len(todo),'comparisons',flush=True)
    with httpx.Client(headers={'anthropic-version':'2023-06-01','x-api-key':k},timeout=180) as client, path.open('x',encoding='utf8') as out, cf.ThreadPoolExecutor(max_workers=4) as pool:
        for f in cf.as_completed([pool.submit(task,x) for x in todo]):
            r=f.result()
            print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
            if r['status']!=200 or r['phase']=='routing':print(r['case'],r['arm'],r['status'],r.get('returned'),r.get('category'),flush=True)
if __name__=='__main__':main()
