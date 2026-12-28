"""Seed-block sensitivity and exact random-selection benchmarks, holding election returns fixed."""
from analysis import *
from math import comb
from fractions import Fraction
def run():
    data=load()
    cur=data.query('year==2026').reset_index(drop=True)
    rows=[]
    for i in range(20):
        d=generate(cur.copy(),'seedcheck',50*i) if i else pd.read_csv(R/'profiles.csv').query("sample=='current'").reset_index(drop=True)
        for n in (43,87,130):
            for method in ('all','m','state','joint'):
                ix=quota(d,n,method)
                rows.append(dict(first_seed=i*50,n=n,strategy=method,**score(d,ix),
                                 near_zero=sum(d.confidence.iloc[ix]<1e-12)))
    z=pd.DataFrame(rows);z.to_csv(R/'seed_blocks.csv',index=False)
    for n in (43,87,130):
        a=z[z.n==n].pivot(index='first_seed',columns='strategy',values='ari')
        print(n,'count quota > unrestricted:',sum(a.m>a['all']),'median delta:',(a.m-a['all']).median(),'range:',(a.m-a['all']).min(),(a.m-a['all']).max())
    selection=pd.read_csv(R/'selected.csv')
    stats=[]
    for samp,g in pd.read_csv(R/'profiles.csv').groupby('sample'):
        for (n,rule),x in selection[selection['sample']==samp].groupby(['n','strategy']):
            g=g.reset_index(drop=True)
            keep=g.seat.isin(x.seat)
            if keep.all():continue
            for by in ['all','state','m','joint']:
                prob=Fraction(1);expectation=0
                for _,block in g.groupby(groups(g,by)):
                    N=len(block);w=int(block.below.sum());draws=int(keep.loc[block.index].sum())
                    prob*=Fraction(comb(N-w,draws),comb(N,draws))
                    expectation+=draws*w/N
                stats.append(dict(sample=samp,n=n,rule=rule,condition=by,expected_below=expectation,p_zero_below=float(prob)))
    pd.DataFrame(stats).to_csv(R/'exact_zero.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
