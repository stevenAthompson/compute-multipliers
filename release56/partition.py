import run, pack, sys
from collections import Counter
taken={a["id"] for p in (run.D/"blind").glob("P*.jsonl") for obj in run.read(p) for a in obj["answers"]}
records=pack.records()
complete=Counter(r["case"] for r in records if not r["arm"].startswith("old"))
for j,labels in enumerate(("ACTN","DKORS","")):
    rows=[r for r in records if pack.valid(r) and pack.key(r) not in taken and (r['case'].endswith('research') and r["case"][0] in labels and complete[r['case']]==5 if labels else not r["case"].endswith("research"))]
    if rows:pack.packet("P%02d"%(int(sys.argv[1])+j),rows)
