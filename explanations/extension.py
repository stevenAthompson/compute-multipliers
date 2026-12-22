"""Exploratory, separate test of the architecture versus training settings hypothesis."""
from design import forms, D
from recheck import newforms
import random,sys
# Four groups fixed before collecting any results in this extension.
groups={'original dimensions':['vocabulary size','context length','model depth','number of attention heads'],
        'original training settings':['batch size','learning rate'],
        'original administration':['checkpoint frequency','logging frequency'],
        'new dimensions':['embedding dimension','feed-forward layer width','attention head dimension','number of experts'],
        'new training settings':['dropout rate','weight decay','optimizer momentum','warmup duration']}
conditions=['',' selection',' optimization']
cases={f'E{i:02}{j}':(group,noun,ending) for i,(group,noun) in enumerate(
    ((g,n) for g,lst in groups.items() for n in lst),1) for j,ending in enumerate(conditions)}
def prompt(q,t):
    _,noun,ending=cases[q]
    return (forms|newforms)[t].format(noun+ending)+' Reply in at most 60 words.'
def plan():
    jobs=[(m,q,t,1) for q in cases for m in ['opus-5-6','opus-5-5']
          for t in ((forms|newforms) if m=='opus-5-6' else ['explain'])]
    random.Random(221225).shuffle(jobs)
    yield from jobs
if __name__=='__main__':
    from collect import collect
    collect(D/sys.argv[1],plan,prompt,288)
