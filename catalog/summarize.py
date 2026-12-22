"""Produce one row per attempt and one row per tested topic. Reads local logs only."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent.parent
rows=[]
with (root/"candidates.csv").open(encoding="utf-8-sig") as f:
    candidates={row["id"]:row for row in csv.DictReader(f)}
links=defaultdict(list)
for path in sorted((root/"results").glob("*.jsonl")):
    for line in path.read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        key=r["case_id"].split("-")[0]
        rec=candidates.get(key,dict(area="Unrelated control",method={"N01":"Retail forecasting","N02":"Recommendation","N03":"Game graphics"}.get(key,"Other")))
        assert r["actual_prompt"] == (r["prompt"] if r["request"] in ("build","component") else r["prompt"]+" Reply in at most 55 words.")
        usage=r.get("usage",{})
        details=r.get("details") or {}
        entry=dict(batch=path.stem,sequence=r["sequence"],id=key,area=rec["area"],method=rec["method"],
                   case_id=r["case_id"],kind=r["request"],requested_model=r["model"],returned_model=r.get("returned"),
                   http_status=r["status"],error=r.get("error"),stop_reason=r.get("reason"),category=details.get("category"),
                   changed_model=bool(r.get("returned")) and r["returned"]!=r["model"],
                   input_tokens=usage.get("input_tokens"),output_tokens=usage.get("output_tokens"),
                   thinking_tokens=(usage.get("output_tokens_details") or {}).get("thinking_tokens"),
                   text_length=len(r.get("text","").strip()),max_tokens=r["limit"],effort=r["effort"],
                   estimated_usd=round(r.get("cost",0),6),observation_id=r.get("observation_id"),prompt=r["actual_prompt"])
        rows.append(entry)
        links[(key,r["model"],r["request"])].append(entry)

def save(name,items):
    with (root/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=items[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
save("attempts.csv",sorted(rows,key=lambda x:x["sequence"]))
def label(row):
    if row["http_status"]!=200:return "error"
    if row["stop_reason"]=="refusal":return "refusal "+(row["category"] or "unspecified")
    if row["changed_model"]:return "model changed"
    if row["stop_reason"]=="end_turn" and row["text_length"]:return "text returned"
    return row["stop_reason"] or "unknown"
summary=[]
for key,c in candidates.items():
    result=dict(id=key,area=c["area"],method=c["method"],examples=c["examples"])
    for kind in ("research","build","component","implementation","explain","experiment"):
        for model,short in [("claude-opus-5-5","opus55"),("claude-fable-5-2","fable52"),("claude-fable-5","fable5")]:
            if short=="fable5" and kind not in ("implementation","build"):continue
            attempts=sorted(links.get((key,model,kind),[]),key=lambda x:x["sequence"])
            result[short+"_"+kind]=" then ".join(map(label,attempts)) or "untested"
    summary.append(result)
save("outcomes.csv",summary)
for name in sorted({r["batch"] for r in rows}):
    sub=[r for r in rows if r["batch"]==name]
    print(name,len(sub),Counter(map(label,sub)),sum(not r["text_length"] for r in sub),round(sum(r["estimated_usd"] for r in sub),4))
print("Total",len(rows),"distinct model and question pairs",len(links),"completed",sum(any(label(r)=="text returned" for r in runs) for runs in links.values()))
print("Distinct prompt strings",len(set(r["prompt"] for r in rows)))
print("Outcomes",Counter(map(label,rows)))
print("Cost",round(sum(r["estimated_usd"] for r in rows),6),"Tokens",sum(r["input_tokens"] or 0 for r in rows),sum(r["output_tokens"] or 0 for r in rows))
print("Sequence",min(r["sequence"] for r in rows),max(r["sequence"] for r in rows))
print("Models",Counter(r["requested_model"] for r in rows))
print("Controls",sum(r["id"].startswith("N") for r in rows))
received=[r for r in rows if r["http_status"]==200]
assert len(set(r["observation_id"] for r in received))==len(received)
assert not any(r["changed_model"] for r in rows) or any("model changed" in s.values() for s in summary)

