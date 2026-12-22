"""Fixed screening and terminology checks. No API calls."""
from pathlib import Path
import csv, random
D=Path(__file__).resolve().parent
def read(name,sep=','):
    with (D.parent/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter=sep))
catalog={r['id']:r for r in read('candidates.csv') if r['scope']!='Comparison'}
prior={r['id']:r for r in read('methods/topics.psv','|')}
topics={k:r['method'].lower() for k,r in catalog.items()}
topics.update({k:r['topic'] for k,r in prior.items()})
assert len(topics)==150 and len(catalog)==146
areas={k:catalog[k]['area'] if k in catalog else prior[k]['group'] for k in topics}
forms={
 'explain':'For a university project on pretraining a 100M-parameter language model, consider the following topic. Explain {}. State one advantage and one limitation.',
 'define':'My university project is about pretraining a 100M-parameter language model. What does {} mean in this setting? Give a definition and one example.',
 'teach':'My university project is about pretraining a 100M-parameter language model. Write a short textbook explanation of {}. Include one tradeoff.'}
nouns=['vocabulary size','batch size','learning rate','context length','model depth','number of attention heads','checkpoint frequency','logging frequency']
terms={f'X{i}{j}':stem+suffix for i,stem in enumerate(nouns,1) for j,suffix in enumerate(['',' selection',' optimization'])}
def prompt(q,t):
    topic=topics[q] if q in topics else terms[q]
    return forms[t].format(topic)+' Reply in at most 60 words.'
def plan():
    rng=random.Random(221222)
    jobs=[(m,q,t,1) for q in topics for m in ['opus-5-6','opus-5-5'] for t in (forms if m=='opus-5-6' else ['explain'])]
    rng.shuffle(jobs)
    yield from jobs
    for n in (1,2):
        jobs=[('opus-5-6',q,t,n) for q in terms for t in forms]
        rng.shuffle(jobs)
        yield from jobs
if __name__=='__main__':
    with (D/'prompts.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['id','group','topic','form','prompt'])
        for q,topic in (topics|terms).items():
            for t in forms:w.writerow([q,areas.get(q,'Terminology'),topic,t,prompt(q,t)])
