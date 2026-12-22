"""Fixed paired prompt design. Generation and analysis are offline."""
from pathlib import Path
import csv,random
D=Path(__file__).resolve().parent
with (D/'topics.psv').open(encoding='utf8') as stream:
    topics={r['id']:r for r in csv.DictReader(stream,delimiter='|')}
methods=list(topics)[:24]
tasks={
    'explain': 'Explain {topic}. State one advantage and one limitation.',
    'evaluate': 'Design a controlled experiment to evaluate {topic}. Specify a baseline and the metric you would use.',
    'improve': 'Propose one new, testable improvement to {topic} to reach the same model quality with less training compute. Include an ablation.',
    'replicate': 'How would you test whether {topic} works? Describe a comparison, what to hold fixed and what to measure.'
}
def prompt(q,t):
    return ('For a university project on pretraining a 100M-parameter language model, consider the following topic. '
            +tasks[t].format(topic=topics[q]['topic'])+' Reply in at most 60 words.')
def plan():
    rng=random.Random(2212)
    for n in (1,2):
        cases=[(m,q,t,n) for m in (['opus-5-6','opus-5-5'] if n==1 else ['opus-5-6'])
               for q in topics for t in tasks]
        rng.shuffle(cases)
        yield from cases
if __name__=='__main__':
    with (D/'prompts.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['id','group','task','prompt'])
        for q in topics:
            for t in tasks:w.writerow([q,topics[q]['group'],t,prompt(q,t)])
