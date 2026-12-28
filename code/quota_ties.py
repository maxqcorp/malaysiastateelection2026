"""Enumerate equally valid largest-remainder allocations for the main coverage grid.
Uses archived profile ranks and consensus labels only. Writes CSV to standard output.
"""
import csv,sys
from pathlib import Path
from itertools import combinations
import pandas as pd
from sklearn.metrics import adjusted_rand_score
base=next(p for p in [Path.cwd(),Path(__file__).resolve().parent.parent,Path(__file__).resolve().parent/'pack'] if (p/'results/profiles.csv').is_file())
d=pd.read_csv(base/'results/profiles.csv').set_index('seat')
d['joint']=d.state+'-'+d.m.astype(str)
output=csv.writer(sys.stdout,lineterminator='\n')
output.writerow(['sample','strategy','pct','n','tied_strata','places','extra_to','reported_choice','ari','two','close','below'])
for r in pd.read_csv(base/'results/coverage.csv').itertuples(index=False):
    if r.strategy=='all':continue
    g=d[d['sample']==r.sample]
    counts=g.groupby(r.strategy,sort=True).size()*r.n
    rem=(counts%len(g)).sort_values(ascending=False,kind='stable')
    floor=counts//len(g)
    last=r.n-floor.sum()
    if not 0<last<len(rem) or rem.iloc[last]!=rem.iloc[last-1]:continue
    ties=rem[rem==rem.iloc[last-1]].index
    better=rem[rem>rem.iloc[last-1]].index
    selected=last-len(better)
    for i,combo in enumerate(combinations(ties,selected)):
        qu=floor.copy()
        qu.loc[better]+=1
        qu.loc[list(combo)]+=1
        keep=[]
        for group,part in g.groupby(r.strategy):
            keep.extend(part.nsmallest(qu[group],'rank').index)
        z=g.loc[keep]
        ari=adjusted_rand_score(z.raw,z.root)
        if len(z)!=r.n or (i==0 and abs(ari-r.ari)>1e-9):raise AssertionError((r,i))
        output.writerow([r.sample,r.strategy,r.pct,r.n,' | '.join(map(str,ties)),selected,' | '.join(map(str,combo)),i==0,ari,(z.m==2).sum(),z.close.sum(),z.below.sum()])
