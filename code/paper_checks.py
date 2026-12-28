"""Check the paper's focal comparisons against the individual observations and labels."""
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations
from sklearn.metrics import adjusted_rand_score
from math import comb
P=Path(__file__).resolve().parents[1]
R=P/'results'
def load(x):return pd.read_csv(R/(x+'.csv'))
d=load('profiles')
t=d.query("sample=='current'").set_index('seat')
v=t[t['rank']<=43]
assert t.votes.sum()==3732976 and t.m.sum()==493
assert t['gap'].idxmin()=='Johor|2026|N51'
assert t.loc['Johor|2026|N51','rank']==152
assert len(v)==43 and (v.m==2).sum()==31
assert sorted(v.raw.value_counts().to_list())==sorted(v.root.value_counts().to_list())==[6,17,20]
assert (t.close*t.below).sum()==5
assert set(v[v.close==1].name)=={'REPAH','PELAGUS','TANJONG BATU'}
assert list(t[t.close==1].m.eq(2).value_counts())==[7,3]
assert (v.gap<2).sum()==0 and (v.gap<10).sum()==7
assert [(t.gap<k).sum() for k in [2,5,10]]==[4,10,20]
for state,a,b,c,e in [('Johor',7,14,7,42),('Melaka',4,11,2,17),('Negeri Sembilan',7,11,1,25),('Sarawak',13,29,2,24)]:
    block=t[t.state==state]
    assert [(block['rank']<=43)[block.m==2].sum(),(block.m==2).sum(),(block['rank']<=43)[block.m>=3].sum(),(block.m>=3).sum()]==[a,b,c,e]
    print(state,'two-candidate retention',a,b,'others',c,e)
def diag(frame):
    u=frame.raw.values;v=frame.root.values
    return int(np.triu((u[:,None]==u)!=(v[:,None]==v),1).sum()),comb(len(u),2),round(float(adjusted_rand_score(u,v)),3)
assert diag(t)==(4480,14878,.328) and diag(v)==(76,903,.821)
baseline=load('comparison/pooled_memberships').pivot(index='contest_id',columns='configuration',values='cluster')
for sc,label in [('raw','raw'),('sqrt','root')]:baseline[label]=baseline[sc+'__pam__k3']
assert diag(baseline)==(5543,14878,.166)
print('Pair disagreements (count, denominator, ARI): PAM',diag(baseline),'ensemble',diag(t),'selected',diag(v))
nn=load('neighbours').query("sample=='current' and fixed==False").pivot(index='seat',columns='method',values='neighbour')
assert (nn.raw!=nn.root).groupby(t.m==2).sum().tolist()==[47,1]
assert t.loc[nn.loc['Johor|2026|N51',['gap','raw','root']].tolist()].name.tolist()==['SIMPANG JERAM','STULANG','SRI TANJUNG']
h=d.query("sample=='history'")
assert set(h[h.m==2].state)=={'Negeri Sembilan'}
for samp,n,groups in [('history',30,[16,14]),('Negeri Sembilan',9,[9])]:
    b=d[(d['sample']==samp)&(d['rank']<=n)]
    assert b.raw.value_counts().tolist()==b.root.value_counts().tolist()==groups
s=load('seed_blocks')
for n,wins in [(43,1),(87,17),(130,9)]:
    z=s[s.n==n].pivot(index='first_seed',columns='strategy',values='ari')
    assert (z.m>z['all']).sum()==wins
assert s.query("n==43 and strategy=='all' and below==0").shape[0]==19
for n,cts in [(48,[4,11,200,6,200,200,200,200,1]),(120,[8,24,200,1,200,200,200,200,0])]:
    root=P/'toolkit'/'results'/('extended_validation_n'+str(n))
    tab=pd.read_csv(root/'benchmark_summary_with_intervals.csv').query("rule=='joint_protocol'")
    a=pd.read_csv(root/'benchmark_runs.csv').query("rule=='joint_protocol'")
    assert len(a)==1800 and len(tab)==9 and tab.retained.tolist()==cts
    assert a.groupby('case').retained.sum().loc[tab.case].tolist()==cts
print('All manuscript spot checks passed.')

