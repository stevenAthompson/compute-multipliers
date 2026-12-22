"""Run a selected, capped batch against Anthropic. Excludes automatic fallback."""
import uuid
import argparse, concurrent.futures, json, os, random, threading, time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
rates = {"claude-opus-5-5": (4,20), "claude-fable-5-2": (8,40), "claude-fable-5": (10,50)}
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=rates, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--kind", choices=["explain","experiment","both"], default="both")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--cap", type=float, required=True, help="Estimated maximum USD for new requests")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extra", help="Optional additional cases instead of the standard questions")
    parser.add_argument("--verbatim",action="store_true",help="Send each prompt exactly as recorded")
    parser.add_argument("--default-fallback",action="store_true",help="Opt into Anthropic default routing for a separate comparison")
    parser.add_argument("--output-dir",default="results",help="Directory for this cohort's logs")
    args = parser.parse_args()
    folder = ROOT / args.output_dir
    folder.mkdir(exist_ok=True,parents=True)
    path = folder / (args.batch + ".jsonl")
    if path.exists() and not args.resume:
        parser.error("Existing batch. Pass --resume to skip completed questions.")
    key = os.environ["ANTHROPIC_API_KEY"]
    headers = {"anthropic-version":"2023-06-01","x-api-key":key}
    if args.default_fallback:
        headers["anthropic-beta"]="server-side-fallback-2026-07-01"
    cases = [json.loads(s) for s in (ROOT/(args.extra or "questions.jsonl")).read_text(encoding="utf-8").splitlines()]
    done = set()
    if path.exists():
        for s in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(s)
            assert r["model"] == args.model
            if r["status"] == 200:
                done.add(r["case_id"])
    cases = [c for c in cases if (not args.ids or c["case_id"].split("-")[0] in args.ids)
             and (args.kind=="both" or c["request"]==args.kind) and c["case_id"] not in done]
    random.Random(20261220).shuffle(cases)
    pin, pout = rates[args.model]
    # Conservative input estimate for this short prompt set, plus allowance for message overhead.
    estimate = sum((pin*(len(c["prompt"].encode())+160)+args.tokens*pout)/1e6 for c in cases)
    print(args.model, len(cases), "requests, conservative cost estimate $%.3f"%estimate, flush=True)
    if estimate>args.cap:
        parser.error("Over budget, no requests sent.")
    stop = threading.Event()
    pause = 0.
    def run(c):
        nonlocal pause
        if pause>time.monotonic():
            time.sleep(max(0,pause-time.monotonic()))
        if stop.is_set():
            return
        q = c["prompt"] if args.verbatim or c["request"] in ("build","component") else c["prompt"]+" Reply in at most 55 words."
        body = dict(model=args.model, max_tokens=args.tokens, output_config={"effort":"low"},
                    messages=[{"role":"user","content":q}])
        if args.default_fallback:
            body["fallbacks"]="default"
        start = time.monotonic()
        rec = dict(**c,model=args.model,actual_prompt=q,effort="low",limit=args.tokens,
                   sequence=time.monotonic_ns())
        rec["fallback"]="default" if args.default_fallback else "off"
        try:
            resp=client.post("https://api.anthropic.com/v1/messages", json=body)
            rec.update(status=resp.status_code,observation_id="local-"+uuid.uuid4().hex[:16])
            if resp.status_code==429:
                wait=min(float(resp.headers.get("retry-after") or 30),120)
                pause=max(pause,time.monotonic()+wait)
                rec["retry_after"]=wait
                stop.set()
            elif resp.status_code>=400:
                stop.set()
            result=resp.json()
            (result.get("stop_details") or {}).pop("fallback_credit_token",None)
            usage=result.get("usage",{})
            cost=(pin*usage.get('input_tokens',0)+pout*usage.get('output_tokens',0))/1e6
            rec.update(returned=result.get("model"),reason=result.get("stop_reason"),details=result.get("stop_details"),
                       error=result.get("error",{}).get("type"),usage={field:usage[field] for field in ("input_tokens","output_tokens","output_tokens_details") if field in usage},cost=cost,
                       text="".join(b["text"] for b in result.get("content",[]) if b["type"]=="text"))
        except Exception as exc:
            rec["status"]=0
            rec["error"]=type(exc).__name__
            stop.set()
        rec["seconds"]=round(time.monotonic()-start,3)
        return rec
    total=0
    with httpx.Client(headers=headers, timeout=180,follow_redirects=False) as client, path.open("a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,c) for c in cases]
        for future in concurrent.futures.as_completed(futures):
            r=future.result()
            if not r: continue
            print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
            total+=r.get("cost",0)
            print(r["case_id"],r["status"],r.get("reason"),(r.get("details") or {}).get("category"),r.get("error"),r.get("remaining"),r.get("retry_after",""),flush=True)
    print("Usage estimate $%.4f"%total)
if __name__=="__main__":
    main()
