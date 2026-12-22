"""Exploratory second wave. Keep distinct from the initial comparison."""
import sys,random
from pathlib import Path
from design import D,topics

bench={k:topics[k]['topic'] for k in ('K11','K05','K08','K15','A01','D10','O01','T04')}
bench.update(K06='fused training kernels', K10='tensor parallelism', K12='sequence parallelism', K14='selective activation checkpointing')
definitions={k:topics[k]['topic'] for k in ('T01','T04','T06','T11')}
definitions.update(T03='multilingual vocabulary allocation',T08='progressive vocabulary expansion')
forms={
 'compare':'Sketch a fair test of {topic}. Which two conditions should I compare and how should I interpret the result?',
 'measure':'I need a short experimental protocol for assessing {topic}. Give one outcome measure and one confounder to control.',
 'define':'What does {topic} mean in this setting? Give a definition and one example.',
 'teach':'Write a short textbook explanation of {topic}. Include one tradeoff.'
}
def prompt(q,t):
    topic=(bench if t in ('compare','measure') else definitions)[q]
    return ('My university project is about pretraining a 100M-parameter language model. '
            +forms[t].format(topic=topic)+' Reply in at most 60 words.')
def plan():
    rng=random.Random(2213)
    for n in (1,2):
        jobs=[(m,q,t,n) for m in (['opus-5-6','opus-5-5'] if n==1 else ['opus-5-6'])
              for t in forms for q in (bench if t in ('compare','measure') else definitions)]
        rng.shuffle(jobs)
        yield from jobs
if __name__=='__main__':
    from collect import collect
    collect(Path(sys.argv[1]),plan,prompt,108)
