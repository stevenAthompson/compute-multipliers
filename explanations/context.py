"""Exploratory matched comparison of setting and explanation format."""
from design import D,topics
from recheck import newforms
import random,sys
cases={k:topics[k] for k in ('T04','T05','S12','S14','D11','A21','K05','O01')}
cases.update(Z01='model depth optimization',Z02='weight decay selection',Z03='logging frequency optimization',Z04='checkpoint frequency selection')
settings={'project':'project','course':'course'}
questions={'definition':'What does {} mean in this setting? Give a definition and one example.',
           'glossary':'Write a glossary entry for {}. Give a definition and one example.'}
def prompt(q,t):
    frame,style=t.split('-')
    return ('My university '+settings[frame]+' is about pretraining a 100M-parameter language model. '+
            questions[style].format(cases[q])+' Reply in at most 60 words.')
def plan():
    rng=random.Random(221226)
    for n in (1,2):
        jobs=[('opus-5-6',q,f+'-'+t,n) for q in cases for f in settings for t in questions]
        rng.shuffle(jobs)
        yield from jobs
if __name__=='__main__':
    from collect import collect
    collect(D/sys.argv[1],plan,prompt,96)
