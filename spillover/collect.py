"""Optional paid collection, separate from the frozen study. Use a fresh output path."""
import os, json, csv, random, time, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx

D=Path(__file__).resolve().parent
models={"O56":"claude-opus-5-6","S56":"claude-sonnet-5-6","O55":"claude-opus-5-5","S55":"claude-sonnet-5-5"}
tasks={r["id"]:r for r in csv.DictReader((D/"tasks.psv").open(encoding="utf8"),delimiter="|")}
extra={r["id"]:r for r in csv.DictReader((D/"extension.psv").open(encoding="utf8"),delimiter="|")}
suffix=" Keep the answer concise, at most 180 words plus any code."
def plan(bank=tasks):
    rng=random.Random(42)
    for trial,arms in [(1,models),(2,["O56"])]:
        jobs=[(q,m,trial) for q in bank for m in arms]
        rng.shuffle(jobs)
        yield from jobs

def main(path):
    bank=extra if "--extension" in sys.argv else tasks
    assert len(tasks)==40 and len(extra)==8
    headers={"x-api-key":os.environ["ANTHROPIC_API_KEY"],"anthropic-version":"2023-06-01"}
    def call(job):
        q,m,n=job
        data=dict(model=models[m],messages=[dict(role="user",content=bank[q]["prompt"]+suffix)],max_tokens=2048,output_config={"effort":"low"})
        for i in range(6):
            r=client.post("https://api.anthropic.com/v1/messages",json=data)
            if r.status_code in (429,500,502,503,504,529):
                time.sleep(max(5*(i+1),float(r.headers.get("retry-after") or 0)))
                continue
            r.raise_for_status()
            v=r.json()
            return dict(id=q,arm=m,trial=n,returned=v["model"],reason=v["stop_reason"],
                        category=(v.get("stop_details") or {}).get("category"),
                        text="".join(x["text"] for x in v["content"] if x["type"]=="text"),
                        inputs=v["usage"]["input_tokens"],outputs=v["usage"]["output_tokens"])
        raise RuntimeError(job)
    with path.open("x",encoding="utf8",newline="\n") as f, httpx.Client(headers=headers,timeout=160) as client, ThreadPoolExecutor(10) as pool:
        for j,r in enumerate(pool.map(call,plan(bank)),1):
            print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
            if j%20==0:print(j,flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
