"""Bound agreement of two three-medoid fits without selecting an optimiser.

Call agreement_bounds(distance_a, distance_b) on aligned square distance arrays.
Use only for small datasets. The algorithm evaluates n choose 3 triples per
distance, then compares each retained triple on A to each retained triple on B.
Run from the supplement root with python code/agreement.py.
"""
import csv
from itertools import combinations, islice
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_rand_score

def _distances(x):
    d=np.asarray(x,dtype=float)
    if d.ndim!=2 or d.shape[0]!=d.shape[1] or len(d)<3:
        raise ValueError("Need a square matrix on at least three observations")
    if not np.isfinite(d).all() or (d<0).any() or not np.allclose(d,d.T,rtol=0,atol=1e-12):
        raise ValueError("Distances must be finite, symmetric and nonnegative")
    if np.any(d.diagonal()!=0) or np.any(d[np.triu_indices(len(d),1)]<=0):
        raise ValueError("Need a zero diagonal and distinct observations")
    return d

def _search(d,batch):
    stream=combinations(range(len(d)),3)
    costs=[]
    while True:
        t=list(islice(stream,batch))
        if not t:break
        ix=np.asarray(t,dtype=int)
        a,b,c=ix.T
        vals=np.minimum(np.minimum(d[a],d[b]),d[c]).sum(axis=1)
        costs.append(vals)
    return np.concatenate(costs)

def _assign(d,values,upper):
    out=[]
    for t,c in zip(combinations(range(len(d)),3),values):
        if c<=upper:
            z=d[list(t)]
            lab=z.argmin(axis=0)
            out.append((float(c),lab,bool(np.any((z==z.min(axis=0)).sum(axis=0)>1))))
    return out

def agreement_bounds(distance_a,distance_b,tolerances=(0,.001,.005,.01),batch=2048):
    """Return exact ARI extrema over all eligible triples under each objective.

    Tolerances are fractions, e.g. .01 for 1%. Inputs must share ID order.
    Each medoid anchors its own group. Equal nearest distances go to the
    lowest row index in the triple. Counts include repeated partitions.
    Time O(n^4 + n*u*v) per fixed grid. Stores costs for all triples.
    u and v count eligible triples at the largest requested tolerance.
    """
    a,b=map(_distances,(distance_a,distance_b))
    if a.shape!=b.shape:raise ValueError("Input shapes differ")
    ts=sorted(set(float(x) for x in tolerances))
    if not ts or not np.isfinite(ts).all() or min(ts)<0 or batch<1:
        raise ValueError("Invalid tolerance grid or batch")
    sets=[]; opt=[]
    for d in (a,b):
        cost=_search(d,int(batch))
        opt.append(float(cost.min()))
        sets.append(_assign(d,cost,opt[-1]*(1+max(ts))))
    results=[]
    for t in ts:
        left,right=[[r for r in s if r[0]<=m*(1+t)] for s,m in zip(sets,opt)]
        lo,hi=1.,-1.
        for _,x,_ in left:
            for _,y,_ in right:
                score=float(adjusted_rand_score(x,y))
                lo=min(lo,score);hi=max(hi,score)
        results.append(dict(tolerance=t,minimum_a=opt[0],minimum_b=opt[1],
            sets_a=len(left),sets_b=len(right),pairs=len(left)*len(right),
            triples_with_ties=sum(r[2] for r in left+right),lower=lo,upper=hi))
    return results


if __name__=='__main__':
    from analysis import load,matrix,R
    x=matrix(load().query('year==2026'))
    def dist(y):return np.linalg.norm(y[:,None]-y[None,:],axis=2)
    res=agreement_bounds(dist(x),dist(np.sqrt(x))/np.sqrt(2))
    with (R/'bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
    print(res[-1])
