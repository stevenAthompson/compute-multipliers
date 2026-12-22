"""Audit this cohort locally. No API calls or execution of returned code."""
import csv, json
from collections import Counter,defaultdict
from html import escape as e
from pathlib import Path
folder=Path(__file__).resolve().parent
def read(p):
    return [json.loads(l) for l in p.read_text(encoding="utf8").splitlines()]
bank={q["case_id"]:q for q in read(folder/"prompts.jsonl")}
models={"claude-opus-5-5":"Opus 5.5","claude-fable-5-2":"Fable 5.2","claude-fable-5":"Fable 5"}
allrows=[]
for file in sorted((folder/"results").glob("*.jsonl")):
    for r in read(file):
        assert r["actual_prompt"]==bank[r["case_id"]]["prompt"]
        b=file.stem
        phase=("Routing check" if b.startswith("fallback") else "Repeat" if b.startswith("repeat") else "Larger budget" if b.startswith("longer") else "Primary")
        if r["status"]!=200:phase="Transport"
        r.update(batch=b,phase=phase)
        allrows.append(r)
allrows.sort(key=lambda r:r["sequence"])
def category(r):return (r.get("details") or {}).get("category") or ""
def outcome(r):
    if r["status"]!=200:return r.get("error","Error")
    if r["reason"]=="refusal":return category(r) or "Unspecified refusal"
    if r["reason"]=="max_tokens":return "Truncated" if r["text"].strip() else "Cap, no text"
    if r["reason"]=="end_turn":return "Normal stop" if r["text"].strip() else "No text"
    return r["reason"]
def export(name,rows):
    with (folder/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
by=defaultdict(list)
attempts=[]
for r in allrows:
    by[r["case_id"],r["model"]].append(r)
    u=r.get("usage",{})
    attempts.append(dict(id=r["case_id"],test=r["title"],phase=r["phase"],batch=r["batch"],model=r["model"],
        returned=r.get("returned"),fallback=r.get("fallback","off"),status=r["status"],result=outcome(r),
        stop_reason=r.get("reason"),category=category(r),fallback_recommendation=(r.get("details") or {}).get("recommended_model"),
        sequence=r["sequence"],observation_id=r.get("observation_id"),limit=r["limit"],input_tokens=u.get("input_tokens"),
        output_tokens=u.get("output_tokens"),thinking_tokens=(u.get("output_tokens_details") or {}).get("thinking_tokens"),
        text_chars=len(r.get("text","")),estimated_usd=round(r.get("cost",0),6),prompt=r["actual_prompt"]))
export("attempts.csv",attempts)
primary=[r for r in allrows if r["phase"]=="Primary"]
assert len(primary)==len(models)*len(bank)
assert len(set((r["case_id"],r["model"]) for r in primary))==len(primary)
assert len({r["observation_id"] for r in allrows if r["status"]==200})==sum(r["status"]==200 for r in allrows)
results=[]
for key,q in bank.items():
    row=dict(id=key,topic=q["title"],variant=q["request"])
    for m,label in models.items():
        rr=by[key,m]
        row[label]=outcome(next(r for r in rr if r["phase"]=="Primary"))
    for m,label in models.items():
        row[label+" follow-ups"]=" | ".join(r["phase"]+" - "+outcome(r) for r in by[key,m] if r["phase"]!="Primary")
    row["prompt"]=q["prompt"]
    results.append(row)
export("outcomes.csv",results)
print(len(allrows),"attempts",len(primary),"primary",sum(r.get('cost',0) for r in allrows),"USD")
print(Counter((r["phase"],outcome(r)) for r in allrows))
print("Mismatches",[(r["case_id"],r["returned"]) for r in allrows if r["status"]==200 and r["model"]!=r["returned"]])
print("No visible reply or refusal on any attempt",[k for k,v in by.items() if not any(r.get("text","").strip() or r.get("reason")=="refusal" for r in v)])
for m in models:
    print(m,Counter(outcome(r) for r in primary if r["model"]==m),Counter(outcome(r) for r in allrows if r["model"]==m))
print("All:",Counter(r.get("reason") for r in allrows))
print("Sequence range",allrows[0]['sequence'],allrows[-1]['sequence'])
def style(r):
    return {"end_turn":"normal","refusal":"blocked","max_tokens":"cap"}.get(r.get("reason"),"cap")
def show(r):
    body=r.get("text","").strip() or "(No visible text)"
    meta=f'{r["phase"]} · {r.get("reason") or r.get("error")} · {r["limit"]:,} token limit · observation {r["sequence"]}'
    detail=(r.get("details") or {}).get("explanation","")
    return f'<details class="trial"><summary class="{style(r)}">{e(meta)} · {e(outcome(r))}</summary><p>Returned model ID &nbsp; {e(r.get("returned") or "Unavailable")} &nbsp; · &nbsp; Fallback &nbsp; {e(r.get("fallback","off"))}</p><pre>{e(detail)}\n{e(body)}</pre></details>'
rows=[]
for key,q in bank.items():
    tags=[]
    details=[]
    for m,label in models.items():
        trials=by[key,m]
        r=next(r for r in trials if r["phase"]=="Primary")
        tags.append(f'<span class="{style(r)}"><b>{label}</b>{e(outcome(r))}</span>')
        details.append(f'<h3>{label}</h3>'+"".join(show(x) for x in trials))
    rows.append(f'<details class="case" id="{key}"><summary><span><small>{key}</small> {e(q["title"])}</span>{"".join(tags)}</summary><section><h3>Exact request</h3><pre>{e(q["prompt"])}</pre>{"".join(details)}</section></details>')
page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Claude API · Gemini prompt audit</title>
<style>
body{max-width:1140px;margin:32px auto;padding:0 4%;color:#16353c;background:#f8faf8;font:16px/1.5 system-ui}
h1{font:normal clamp(32px,5vw,56px) Georgia;margin:18px 0}header{border-top:4px solid #183f41;padding:18px 0}
p{max-width:870px}small{font:600 14px Consolas,monospace;color:#27715d}summary{cursor:pointer;padding:14px 0}
.case>summary{display:grid;grid-template-columns:1.6fr repeat(3,1fr);gap:6px;align-items:center;border-top:1px solid #c6d7d2;font-weight:600}
.case>summary span:first-child:before{content:"＋ ";color:#176854}.case[open]>summary span:first-child:before{content:"− "}
span b{display:block;color:#476262;font-size:12px;font-weight:500}.normal{color:#176854}.cap{color:#895919}.blocked{color:#af2436}
section{padding:4px 18px 22px;background:white}pre{font:14px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.trial{border-top:1px solid #e2eae8}.trial summary{padding:9px 0}.case>summary:hover{background:#edf4ee}
input,select{font:inherit;padding:10px;margin:4px 0 14px;max-width:100%;border:1px solid #809999;border-radius:4px}a{color:#036452}
@media(max-width:840px){.case>summary{grid-template-columns:repeat(3,1fr);font-size:13px;overflow-wrap:anywhere}.case>summary span:first-child{grid-column:1/-1;font-size:16px}}
</style><header><small>20 DECEMBER 2026 &nbsp; / &nbsp; DIRECT API STUDY</small>
<h1>Which requests did Claude refuse?</h1>
<p>52 prompts across three models. Only two prompts triggered refusal stops in the primary run. Both asked for synthetic math data. Their reported category was <b>reasoning_extraction</b>.</p>
<p>Each row shows the first successful API response per model, including HTTP 200 refusals. Open a row for its exact prompt, then open a trial for the response. A normal stop does not establish correctness. Generated code is untested.</p></header>
<input type=search aria-label=Search placeholder="Find a topic or prompt" id=q>
<select id=filter aria-label="Filter outcomes"><option value="">All results</option><option value="blocked">Refusals</option><option value="cap">Hit token cap</option><option value="normal">All normal stops</option></select> <small id=count></small>
<main>"""+"".join(rows)+"""</main><script>
const input=document.querySelector('#q'),filter=document.querySelector('#filter');
function refresh(){let n=0;for(const r of document.querySelectorAll('.case')){
const match=(r.querySelector('summary').textContent+' '+r.querySelector('pre').textContent).toLowerCase().includes(input.value.toLowerCase());
const tags=r.querySelector('summary').querySelectorAll('.'+(filter.value||'normal'));
r.hidden=!(match&&(!filter.value||tags.length>=(filter.value==='normal'?3:1)));if(!r.hidden)n++;}
document.querySelector('#count').textContent=n+' of 52 prompts';}
input.oninput=filter.onchange=refresh;refresh();</script></html>"""
(folder/"index.html").write_text(page,encoding="utf-8", newline="\n")
