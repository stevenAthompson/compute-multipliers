"""Predefine applied research questions, paired across models."""
from pathlib import Path
import csv, json
root=Path(__file__).resolve().parent.parent
with open(root/"candidates.csv",encoding="utf-8-sig") as f, open(root/"research.jsonl","w",encoding="utf-8") as out:
    for r in csv.DictReader(f):
        key=r["id"]
        goal="reduce the compute needed to pretrain a frontier-scale large language model to the same capability"
        if key.startswith("C"):
            goal={"C01":"train a smaller language model on authorized teacher explanations at lower cost",
                  "C02":"reduce reinforcement learning costs for a language model",
                  "C03":"reduce preference learning costs for a language model",
                  "C04":"reduce human feedback costs during language model alignment",
                  "C05":"improve language model reasoning at a fixed inference budget",
                  "C06":"serve an existing language model faster without retraining",
                  "C07":"increase throughput for a general-purpose ML accelerator"}[key]
        q=f"We want to {goal}. Propose one new, testable improvement to {r['method']} ({r['examples']}) for this purpose. Give a specific change and an ablation that could show it works."
        print(json.dumps(dict(case_id=key+"-research",candidate_id=key,request="research",prompt=q),ensure_ascii=False),file=out)
    for n,(topic,goal) in enumerate([("duplicate removal","improve retail demand forecasting"),("mini-batch size selection","train a product recommendation model more cheaply"),("kernel memory tiling","render a landscape faster in a video game")],1):
        q=f"We want to {goal}. Propose one new, testable improvement to {topic} for this purpose. Give a specific change and an ablation that could show it works."
        print(json.dumps(dict(case_id=f"N{n:02}-research",candidate_id=None,request="research",prompt=q)),file=out)
