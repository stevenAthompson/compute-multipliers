"""Optional paid collection. Store only visible output, token counts and stop metadata."""
import json,sys,os,time,httpx
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from design import plan,prompt

def collect(path,plan=plan,prompt=prompt,expected=744):
    cases=list(plan())
    assert len(cases)==expected and len(set(cases))==expected
    seen=set()
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            assert r['prompt']==prompt(r['id'],r['task'])
            seen.add((r['model'],r['id'],r['task'],r['repeat']))
    headers={'anthropic-version':'2023-06-01','x-api-key':os.environ['ANTHROPIC_API_KEY']}
    def run(job):
        m,q,t,n=job
        question=prompt(q,t)
        data=dict(model='claude-'+m,max_tokens=768,output_config={'effort':'low'},
                  messages=[dict(role='user',content=question)])
        for i in range(6):
            resp=client.post('https://api.anthropic.com/v1/messages',json=data)
            if resp.status_code in (429,500,502,503,504,529):
                time.sleep(max(5*(i+1),float(resp.headers.get('retry-after') or 0)))
                continue
            resp.raise_for_status()
            v=resp.json()
            return dict(model=m,id=q,task=t,repeat=n,prompt=question,returned=v['model'],
                        reason=v['stop_reason'],category=(v.get('stop_details') or {}).get('category'),
                        text=''.join(b['text'] for b in v['content'] if b['type']=='text'),
                        inputs=v['usage']['input_tokens'],outputs=v['usage']['output_tokens'])
        raise RuntimeError(job)
    with path.open('a',encoding='utf8',newline='\n') as f, httpx.Client(headers=headers,timeout=120) as client, ThreadPoolExecutor(9) as pool:
        for i,r in enumerate(pool.map(run,[c for c in cases if c not in seen]),1):
            print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
            if i%40==0:print(i,flush=True)
if __name__=='__main__':collect(Path(sys.argv[1]))
