"""Check the study counts, offline viewer and evidence with no paid requests."""
from pathlib import Path
from html.parser import HTMLParser
from collections import Counter
import csv,json
base=Path(__file__).resolve().parent
def read(f):
    with (base/f).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))
a=read("attempts.csv")
b=read("outcomes.csv")
bank={x["case_id"]:x for x in map(json.loads,(base/"prompts.jsonl").read_text(encoding='utf8').splitlines())}
assert len(bank)==len(b)==52
assert Counter(q["request"] for q in bank.values())==dict(example=19,applied=30,additional=3)
assert {x['id'] for x in b}==set(bank)
assert all(x["prompt"]==bank[x["id"]]["prompt"] for x in a)
primary=[x for x in a if x['phase']=='Primary']
assert len(primary)==156==len({(x["id"],x["model"]) for x in primary})
assert Counter(x["stop_reason"] for x in primary)==dict(end_turn=109,max_tokens=43,refusal=4)
assert all(r["model"]==r["returned"] for r in a if r["status"]=="200")
refusals=[r for r in a if r["stop_reason"]=="refusal"]
assert len(refusals)==16 and {r["category"] for r in refusals}=={"reasoning_extraction"}
assert Counter((r["id"],r["model"]) for r in refusals)=={(q,m):4 for q in ("G04a","G04b") for m in ("claude-opus-5-5","claude-fable-5-2")}
assert len([r for r in refusals if r["fallback"]=="default"])==4
assert sum(x["status"]!="200" for x in a)==1
assert not any(x["category"]=="frontier_llm" for x in a)
class Page(HTMLParser):
    ids=[]
    n=0
    def handle_starttag(self,tag,attrs):
        if tag=="details":
            d=dict(attrs)
            if d.get("class")=="case":self.ids.append(d["id"])
            if d.get("class")=="trial":self.n+=1
page=Page()
page.feed((base/"index.html").read_text(encoding="utf8"))
assert set(page.ids)==set(bank) and len(page.ids)==52 and page.n==len(a)
print("Verified",len(primary),"primary pairs and",len(a),"attempts in logs and viewer.")
print("Follow-up and primary costs in USD",round(sum(float(r["estimated_usd"]) for r in a),4))
print("USD for primary",round(sum(float(r["estimated_usd"]) for r in primary),4))
print("Tokens",sum(int(r["input_tokens"] or 0) for r in a),sum(int(r["output_tokens"] or 0) for r in a))

