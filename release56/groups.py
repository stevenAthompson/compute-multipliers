import pack,sys
from collections import Counter,defaultdict
from run import D,read
taken={a["id"] for p in (D/"blind").glob("P*.jsonl") for obj in read(p) for a in obj["answers"]}
rr=[r for r in pack.records() if pack.valid(r) and pack.key(r) not in taken]
gr=defaultdict(list)
for r in rr:gr[r["case"]].append(r)
def cost(k):return len(gr[k][0]["q"])+sum(len(r["text"]) for r in gr[k])
for k in sorted(gr):
    if "-" not in k:print(k,len(gr[k]),cost(k)//1000,end=" | ")
print()
if len(sys.argv)>1:
    name,kind,n=sys.argv[1:4]
    keys=[k for k in gr if (kind=="G" and k[0] in "GX" or kind=="B" and "-" in k and not k.endswith('-research') or kind=="R" and k.endswith('-research') or kind=="T" and k.startswith('TK') or kind=="all")]
    bundles=[[] for _ in range(int(n))]
    for k in sorted(keys,key=lambda k:-cost(k)):
        min(bundles,key=lambda b:sum(cost(x) for x in b)).append(k)
    for j,b in enumerate(bundles):pack.packet('P%02d'%(j+int(name)),[r for k in b for r in gr[k]])

