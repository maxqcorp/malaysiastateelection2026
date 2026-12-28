"""Exploratory reference sensitivity for pooled 2026 reporting screen (V10).

Change only the continuous reference generator, leaving the empirical data,
candidate counts, complete configuration search, common evaluation geometry,
and reporting thresholds unchanged. Never modify the source package.
Usage: python reference_sensitivity.py --root PACKAGE_ROOT --out OUTPUT_DIR
       python reference_sensitivity.py --root PACKAGE_ROOT --out OUTPUT_DIR --verify
The --verify path independently reconstructs observed statistics, summary fields,
and selected simulation scores. The full generator reruns all 995 search maxima.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

MODELS = [
    ('dirichlet_a0.5','dirichlet',0.5),
    ('dirichlet_a1','dirichlet',1.0),
    ('dirichlet_a2','dirichlet',2.0),
    ('dirichlet_a4','dirichlet',4.0),
    ('logistic_normal_sd0.8','logistic_normal',0.8),
]
REPEATS = 199

def seed_for(parent,*keys):
    return int(np.random.SeedSequence([int(parent),*map(int,keys)]).generate_state(1,dtype=np.uint32)[0])

def reference_data(counts,seed,distribution,parameter):
    rng=np.random.default_rng(seed)
    shares=np.zeros((len(counts),int(counts.max())))
    for i,m in enumerate(counts):
        if distribution=='dirichlet':
            p=rng.dirichlet(np.full(int(m),parameter))
        else:
            logits=rng.normal(0.0,parameter,int(m))
            p=np.exp(logits-logits.max());p/=p.sum()
        shares[i,:m]=np.sort(p)[::-1]
    assert np.allclose(shares.sum(1),1,rtol=0,atol=1e-14)
    assert np.all((shares>0).sum(1)==counts)
    return shares

def baseline(base):
    record=json.loads((base/'results/comparison/protocol_applications.json').read_text())['pooled173']
    rows=pd.read_csv(base/'data/candidates.csv').query("status=='Contested'").copy()
    rows['seat']=rows.state+'|2026|'+rows.code
    groups=rows.groupby('seat',sort=False)
    values=[]
    counts=[]
    ids=record['contest_ids']
    assert len(ids)==len(set(ids))==len(groups)==173
    for area in ids:
        votes=np.sort(groups.get_group(area).votes.to_numpy(dtype=float))[::-1]
        assert len(votes)>=2 and np.all(votes>0) and np.all(votes==votes.astype(int))
        counts.append(len(votes))
        values.append(votes/votes.sum())
    shares=np.zeros((len(ids),max(counts)))
    for i,p in enumerate(values):shares[i,:len(p)]=p
    counts=np.asarray(counts)
    assert np.array_equal(counts,record['calibration']['candidate_counts'])
    assert len(record['calibration']['statistics'])==REPEATS
    return record,shares,counts

def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(rows,obs,rc):
    results=[]
    score=obs['search_statistic']
    agreement=obs['cross_representation_ari']
    agree=agreement>=obs['thresholds']['agreement']
    bstable=all(x['median_ari']>=obs['thresholds']['stability'] for x in obs['stability'].values())
    for name,dist,param in MODELS:
        z=np.asarray([x['maximum_hellinger_silhouette'] for x in rows if x['model']==name])
        assert len(z)==REPEATS and np.all(np.isfinite(z))
        tail=int(np.count_nonzero(z>=score))
        p=(1+tail)/(REPEATS+1)
        passed=(p<=obs['thresholds']['alpha'])
        results.append(dict(model=name,distribution=dist,parameter=param,n=173,replicates=len(z),
            reference_seed=rc,observed_maximum_hellinger_silhouette=score,reference_min=float(z.min()),
            reference_median=float(np.median(z)),reference_max=float(z.max()),exceed_or_equal=tail,
            monte_carlo_tail_probability=p,reference_screen_pass=passed,
            observed_cross_representation_ari=agreement,agreement_screen_pass=agree,
            both_stability_screen_pass=bstable,joint_protocol_pass=passed and agree and bstable))
    return results

def independent_search(shares,method,ks,n_init,seed,fit_profiles):
    candidates=[]
    for r,representation in enumerate(('raw','sqrt')):
        for k in sorted(ks):
            fit=fit_profiles(shares,representation=representation,method=method,k=int(k),
                seed=seed_for(seed,r,k),n_init=n_init)
            # Recalculate common score using independently implemented sklearn metric.
            score=silhouette_score(np.sqrt(shares),np.asarray(fit.labels))
            assert abs(score-fit.diagnostics['hellinger_silhouette'])<1e-10
            candidates.append((representation,k,float(score),np.asarray(fit.labels)))
    return candidates

def verify(base,out,record,shares,counts,fit_profiles):
    c=record['calibration'];obs=record['assessment']
    rows=pd.read_csv(out/'reference_sensitivity_draws.csv',float_precision='round_trip').to_dict('records')
    assert len(rows)==len(MODELS)*REPEATS
    assert [(x['model'],int(x['replicate'])) for x in rows]==[(name,b) for name,_,_ in MODELS for b in range(REPEATS)]
    test_summaries=summarize(rows,obs,c['seed'])
    pd.testing.assert_frame_equal(pd.DataFrame(test_summaries),pd.read_csv(out/'reference_sensitivity_summary.csv',float_precision='round_trip'),rtol=0,atol=1e-12)
    archived=np.asarray(c['statistics'])
    regenerated=np.asarray([x['maximum_hellinger_silhouette'] for x in rows if x['model']=='dirichlet_a2'])
    np.testing.assert_allclose(archived,regenerated,rtol=1e-12,atol=1e-12)
    candidates=independent_search(shares,c['method'],c['ks'],c['n_init'],
                                  seed_for(record['seeds']['evaluation'],0),fit_profiles)
    selected={}
    for rep in ('raw','sqrt'):
        selected[rep]=max([x for x in candidates if x[0]==rep],key=lambda x:x[2])
        spec=obs['representation_selections'][rep]
        assert selected[rep][1]==spec['k'] and np.isclose(selected[rep][2],spec['score'],rtol=0,atol=1e-12)
        assert adjusted_rand_score(selected[rep][3],spec['labels'])==1
    assert abs(max(x[2] for x in candidates)-obs['search_statistic'])<1e-12
    assert abs(adjusted_rand_score(selected['raw'][3],selected['sqrt'][3])-obs['cross_representation_ari'])<1e-12
    for name,dist,param in MODELS:
        for b in (0,99,198):
            row=next(x for x in rows if x['model']==name and int(x['replicate'])==b)
            x=reference_data(counts,seed_for(c['seed'],b,0),dist,param)
            candidates=independent_search(x,c['method'],c['ks'],c['n_init'],
                seed_for(c['seed'],b,1),fit_profiles)
            assert abs(max(x[2] for x in candidates)-row['maximum_hellinger_silhouette'])<1e-12
    print('Verified observed search and agreement, all 199 regenerated baseline scores, all 5 summaries, and 15 independently scored regenerated reference maxima.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    base=args.root.resolve();out=args.out.resolve()
    sys.path.insert(0,str(base/'toolkit/src'))
    from electoral_profiles import fit_profiles
    from electoral_profiles.benchmark import _search
    record,shares,counts=baseline(base)
    c=record['calibration'];obs=record['assessment']
    if args.verify:
        verify(base,out,record,shares,counts,fit_profiles)
        return
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,dist,param in MODELS:
        z=[]
        for b in range(REPEATS):
            x=reference_data(counts,seed_for(c['seed'],b,0),dist,param)
            s=_search(x,c['ks'],c['method'],seed_for(c['seed'],b,1),c['n_init'])['statistic']
            z.append(float(s))
            rows.append(dict(model=name,replicate=b,maximum_hellinger_silhouette=float(s)))
        if name=='dirichlet_a2':
            np.testing.assert_allclose(c['statistics'],z,rtol=1e-12,atol=1e-12)
        p=(1+sum(np.asarray(z)>=obs['search_statistic']))/(REPEATS+1)
        print(name,'completed',len(z),'observed',obs['search_statistic'],'median',float(np.median(z)),'p',p,flush=True)
    write_csv(out/'reference_sensitivity_draws.csv',rows)
    write_csv(out/'reference_sensitivity_summary.csv',summarize(rows,obs,c['seed']))
    verify(base,out,record,shares,counts,fit_profiles)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
