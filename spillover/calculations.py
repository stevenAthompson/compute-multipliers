"""Compute the numeric targets independently of the responses. No model output is executed."""
from math import ceil
from collections import Counter
import json
from pathlib import Path

answers={}
p,r=80/150,80/100
answers['M1']=[p,r,2*p*r/(p+r)]
hits=len(set('DABCE'[:3])&set('ACE'))
answers['M2']=[hits/3,hits/len('ACE')]
answers['M3']=sum([10,20,30])/3
answers['M4']=[1/(19+1),[int(x>=1/(19+1)) for x in [.02,.06,.8]]]
n=(224//16)**2+1
answers['V1']=[n,n*n]
answers['V2']=[80/(120+100-80),2*80/(120+100)]
answers['V3']=(16000-400)//160+1
dest=[0,0,0]
for i,j in [(0,1),(2,1),(1,2)]:dest[j]+=[2,3,7][i]
answers['V4']=dest
answers['L1']=2*16*8*64*2048*2*2/(1024**2)
answers['L2']=12*2*8*(1024+1024)
answers['L3']=[80/100,60/80,(60+5)/100]
answers['L4']=divmod(4096-520-512,380)
answers['R1']=[2+.25*(1+bootstrap-2) for bootstrap in (.9*4,0)]
returns=[]
v=0
for reward in [4,2,1]:
    v=reward+.5*v
    returns.insert(0,v)
answers['R2']=returns
x,y=ceil(1920/16),ceil(1080/16)
answers['R3']=[x,y,x*y*256-1920*1080]
answers['R4']=3*4*10_000_000/.0005/1e9
flops=6*10_000_000*2_000_000
answers['P1']=[flops,600_000_000_000_000//flops]
answers['P2']=51200//(4*128)
counts=Counter()
for word,weight in [('cat',5),('cap',3),('dog',2)]:
    for i in range(len(word)-1):counts[word[i:i+2]]+=weight
answers['P3']=counts.most_common(1)[0]
answers['P4']=4096*256
updates=1600*3//(4*8)
answers['F1']=[updates,updates//10]
answers['F2']=[(2*2+8*1)/10,(2+1)/2]
answers['F3']=[12/80,3/60,12/80-3/60]
answers['F4']=1-.05**(1/300)
assert len(answers)==24
if __name__=='__main__':
    Path(__file__).with_name("targets.json").write_text(json.dumps(answers,indent=2,sort_keys=True)+'\n',encoding="utf8",newline="\n")
