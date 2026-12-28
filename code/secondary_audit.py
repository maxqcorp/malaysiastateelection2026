"""Independent electoral verification. Run with Python 3 from the extracted archive.
Only data/ and results/ are read. No project modules or intermediate calculations are loaded.
Requires NumPy, pandas, SciPy, scikit-learn and threadpoolctl. Writes to stdout only.
"""
from pathlib import Path
from itertools import combinations, permutations
from math import comb, sqrt, erfc
import os
import sys
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[v]='1'
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

def audit(condition,*message):
    if not condition:
        raise AssertionError(message)

base=next(p for p in [Path.cwd(),Path(__file__).resolve().parent.parent,Path(__file__).resolve().parent/'pack'] if (p/'data/candidates.csv').is_file())
def read(stem,folder='results',**kwargs):
    return pd.read_csv(base/folder/(stem+'.csv'),float_precision='round_trip',**kwargs)
def check(a,b,*message,eps=5e-10):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if not np.allclose(a,b,rtol=eps,atol=eps,equal_nan=True):
        i=np.where(~np.isclose(a,b,rtol=eps,atol=eps,equal_nan=True).reshape(-1))[0][0]
        raise AssertionError((*message,'first discrepancy',i,a.reshape(-1)[i],b.reshape(-1)[i]))

def reconstruct():
    now=read('candidates','data')
    audit(len(now)==522 and len(now.groupby(['state','code']))==202,'2026 input')
    un=now[now.status=='Uncontested']
    audit(len(un)==29 and un.state.eq('Sarawak').all() and un.votes.isna().all(),'unopposed')
    present=now[now.status=='Contested'].copy()
    present['key']=present.state+'|'+present.year.astype(str)+'|'+present.code
    old=read('historical_ballots','data')
    stat=read('historical_stats','data')
    audit(len(old)==434 and len(stat)==120,'historic input')
    for t in [old,stat]:
        t['key']=t.state+'|'+t.date.str[:4]+'|N'+t.seat.str.extract(r'N\.([0-9]+)')[0]
    auth=read('gazette_vote_check','data').set_index('DUN')
    hist=stat.set_index('key')
    all_data={}
    for key,values in pd.concat([present,old]).groupby('key'):
        counts=sorted(values.votes,reverse=True)
        audit(all(float(i).is_integer() and i>=0 for i in counts),key)
        counts=list(map(int,counts))
        v=sum(counts)
        m=len(counts)
        diff=counts[0]-counts[1]
        if key in hist.index:
            h=hist.loc[key]
            check([v,m,diff],[h.votes_valid,h.n_candidates,h.majority],key,'history')
        else:
            a=auth.loc[key]
            check([v,m,diff],[a['Valid votes'],a.Candidates,a.Majority],key,'gazette')
            audit(a['Ranked Form 16 votes (matched)']=='/'.join(map(str,counts)),key)
        data=dict(state=key.split('|')[0],year=int(key.split('|')[1]),m=m,votes=v,winner=100*counts[0]/v,
                  gap=100*diff/v,minor=100*sum(counts[2:])/v,enc=v*v/sum(t*t for t in counts),
                  below=int(2*counts[0]<v),close=int(20*diff<v),multi=int(m>2))
        data.update({'p'+str(j+1):c/v for j,c in enumerate(counts+[0]*(7-m))})
        all_data[key]=data
    df=pd.DataFrame.from_dict(all_data,orient='index').sort_index()
    df.index.name='seat'
    groups={'current':df[df.year==2026].copy(),'history':df[df.year<2026].copy()}
    groups['history_2to5']=groups['history'].query('m<=5').copy()
    for st,d in groups['history'].groupby('state'):
        groups[st]=d.copy()
    groups['held_runs']=groups['current'].copy()
    audit([len(d) for d in groups.values()]==[173,120,111,56,28,36,173],'cohort sizes')
    print('Ballots: 522 current records including 29 unopposed. Ranked counts and sums agree with 173 archived gazette comparisons. 434 historical ballots agree with 120 constituency summary totals and margins.')
    return groups

def ari(a,b):
    # Count each distinct unordered pair once, independently of cluster label names.
    i,j=np.triu_indices(len(a),1)
    aa,bb=a[i]==a[j],b[i]==b[j]
    same=int((aa & bb).sum()); x=int(aa.sum()); y=int(bb.sum()); total=len(i)
    top=2*(total*same-x*y); bot=total*(x+y)-2*x*y
    return top/bot if bot else 1.

def scales(d,key,scale,labels,block=None):
    x=d[['p'+str(i) for i in range(1,8)]].to_numpy()
    if scale=='root': x=np.sqrt(x)
    first=(50 if key=='held_runs' else 0) if block is None else block
    runs=np.asarray([KMeans(n_clusters=3,random_state=seed,n_init=1,init='random',algorithm='lloyd').fit_predict(x) for seed in range(first,first+50)])
    if not first:
        file=read(key+'_'+scale+'_runs',index_col='seed')
        audit(file.index.to_list()==list(range(50)) and d.index.equals(file.columns),key,scale,'ordering')
        check(file,runs,key,scale,'k-means runs')
    # Calculate per-observation silhouette scores from mean distances rather than a packaged silhouette score.
    distances=cdist(x,x)
    silhouettes=[]
    for r in runs:
        members=r[:,None]==np.arange(3)
        sizes=members.sum(axis=0)
        means=distances@members/sizes
        own=means[np.arange(len(x)),r]*sizes[r]/np.maximum(sizes[r]-1,1)
        means[members]=np.inf
        nearest=means.min(axis=1)
        silhouettes.append(np.where(sizes[r]>1,(nearest-own)/np.maximum(own,nearest),0))
    geometry=np.maximum(np.mean(silhouettes,axis=0)-np.std(silhouettes,axis=0),0)
    # There are six permutations. Test every one rather than relying on a single label order.
    perms=np.array(list(permutations([0,1,2])))
    maps=np.empty((50,50,3),dtype=int)
    counts=np.zeros(len(x)); obj=np.zeros(50,dtype=int)
    ambiguities=0
    for a,r in enumerate(runs):
        p=perms[:,runs]
        matches=(p==r).sum(axis=2)
        obj[a]=matches.max(axis=0).sum()
        maps[a]=perms[matches.argmax(axis=0)]
        for b in np.where((matches==matches.max(axis=0)).sum(axis=0)>1)[0]:
            cm=np.bincount(3*r+runs[b],minlength=9).reshape((3,3))
            _,dest=linear_sum_assignment(cm,maximize=True)
            maps[a,b]=np.argsort(dest)
            ambiguities+=1
        if a<49:
            counts+=(maps[a,a+1:][np.arange(49-a)[:,None],runs[a+1:]]==r).sum(axis=0)
    confidence=geometry*counts/comb(50,2)
    if labels is not None: check(confidence,labels[scale+'_score'],key,scale,'assignment confidence')
    refset=np.flatnonzero(obj==max(obj))
    ref={'raw':9,'root':43}[scale] if key=='current' else refset[0]
    audit(ref in refset,key,scale,'reference not optimal')
    solutions=[]
    for anchor in refset:
        lbl=maps[anchor][np.arange(50)[:,None],runs]
        votes=(lbl[:,:,None]==np.arange(3)).sum(axis=0)
        group=votes.argmax(axis=1)
        if anchor==ref:
            if labels is not None: check(group,labels[scale],key,scale,'consensus')
            d[scale]=group
            d[scale+'_score']=confidence
            mode_ties=((votes==votes.max(axis=1)[:,None]).sum(axis=1)>1).sum()
        if not any(np.all((group[:,None]==group)==(old[:,None]==old)) for old in solutions):
            solutions.append(group)
    if block is None: print(f'{key} {scale}: reference seed {first+ref}, optimal references {len(refset)}, unique partitions {len(solutions)}, modal ties {mode_ties}, ordered alignment ties {ambiguities}.')
    return solutions

def compare_models(grps):
    allprofiles=read('profiles')
    references={}
    for key,d in grps.items():
        b=read('independent_seeds') if key=='held_runs' else allprofiles[allprofiles['sample']==key]
        b=b.set_index('seat').sort_index()
        audit(d.index.equals(b.index) and d.state.equals(b.state),key,'profile order')
        for c in d.columns.drop('state'):
            check(d[c],b[c],key,c,'raw ballots')
        references[key]=[scales(d,key,side,b) for side in ['raw','root']]
        d['confidence']=d[['raw_score','root_score']].min(axis=1)
        d['rank']=d.confidence.rank(method='first',ascending=False)
        d['joint']=d.state+'-'+d.m.astype(str)
        d['all']='all'
        check(d.confidence,b.confidence,key,'paired score')
        check(d['rank'],b['rank'],key,'rank')
        print(f'{key}: {len(d)} profiles, {(d.confidence==0).sum()} scores at zero. Overall ARI {ari(d.raw.to_numpy(),d.root.to_numpy()):.6f}.')
    previous=read('previous_assignments','data').set_index('seat').sort_index()
    d=grps['current']
    audit(previous.index.equals(d.index),'previous assignments')
    for k,v in [('rank','rank'),('confidence','minimum_score'),('raw','raw_group'),('root','root_group')]:
        check(d[k],previous[v],k,'archived assignments')
    return references

def neighbours(grps):
    data=read('neighbours')
    audit(len(data)==6*sum(len(d) for k,d in grps.items() if k!='held_runs'),'nearest comparison row count')
    total=0; ties=0
    for (sample,method,fixed),tab in data.groupby(['sample','method','fixed']):
        d=grps[sample]
        tab=tab.set_index('seat').sort_index()
        audit(tab.index.equals(d.index),sample,'nearest rows')
        vec=d[['p'+str(i) for i in range(1,8)]].to_numpy()
        xs={'gap':d[['gap']].to_numpy(),'raw':vec,'root':np.sqrt(vec)}[method]
        matrix=np.linalg.norm(xs[:,None,:]-xs[None,:,:],axis=2)
        np.fill_diagonal(matrix,np.inf)
        m=d.m.to_numpy()
        if fixed: matrix[m[:,None]!=m]=np.inf
        best=matrix.min(axis=1)
        audit(np.isfinite(best).all(),'no eligible neighbour')
        isbest=np.abs(matrix-best[:,None])<=1e-12
        j=isbest.argmax(axis=1)
        ties+=int((isbest.sum(axis=1)>1).sum())
        check(tab.ties,isbest.sum(axis=1),'ties')
        audit((tab.neighbour.to_numpy()==d.index.to_numpy()[j]).all(),sample,method,fixed,'nearest IDs')
        check(tab.m,m,'candidate counts')
        check(tab.same_m,m==m[j],'same count')
        for k in ['gap','minor','enc','winner','below','close']:
            vals=d[k].to_numpy()
            check(tab[k],abs(vals-vals[j]),sample,method,fixed,k,'pair discrepancy')
        total+=len(d)
    print(f'Nearest neighbours: verified {total} searches, ties within 1e-12 for {ties}.')
    for (sample,fixed),t in data.groupby(['sample','fixed']):
        p=t.pivot(index='seat',columns='method',values='neighbour')
        print(f'{sample} same candidate count required={fixed}: {sum(p.raw!=p.root)}/{len(p)} changes.')

def quota(d,n,strategy):
    # Integer arithmetic implements proportional allocation without floating point tiebreaks.
    group=d.groupby(strategy,sort=True).size()
    num=n*group
    seats=num//len(d)
    rem=(num%len(d)).sort_values(ascending=False,kind='stable')
    left=int(n-seats.sum())
    seats.loc[rem.index[:left]]+=1
    tie=int(0<left<len(rem) and rem.iloc[left-1]==rem.iloc[left])
    return seats,tie

def pick(d,n,strategy):
    seats,tie=quota(d,n,strategy)
    ids=[];ties=0
    for g,s in d.groupby(strategy,sort=True):
        s=s.sort_values('rank')
        h=int(seats[g]); ids.extend(s.index[:h])
        if 0<h<len(s) and s.confidence.iloc[h-1]==s.confidence.iloc[h]:
            ties+=1
    return d.index.isin(ids),ties,tie

def metrics(d,idx):
    y=d[idx]
    return dict(ari=ari(y.raw.values,y.root.values),close=y.close.sum(),below=y.below.sum(),multi=y.multi.sum(),
                medgap=y.gap.median(),medenc=y.enc.median(),two=(y.m==2).sum(),overlap=(y.close*y.below).sum(),
                gap2=(y.gap<2).sum(),gap10=(y.gap<10).sum(),minor=y.minor.median(),winner=y.winner.median())

def coverage(grps,refs):
    full=read('coverage'); held=read('new_seeds'); selected=read('selected'); comp=read('strata',dtype={'group':str})
    cols=['sample','pct','strategy']
    masks={}; tr=0; strata_rows=0; tie_total=0; rem_total=0
    expected_grid=[]
    for name in grps:
        if name=='held_runs': continue
        rates=[90,80,75,70,60,50,40,30,25,20,10] if name=='current' else [75,50,25]
        options=['all','state','m','joint'] if name in ['current','history'] else ['all','m']
        expected_grid.append((name,100,'all'))
        expected_grid.extend((name,pct,strategy) for pct in rates for strategy in options)
    audit(set(expected_grid)==set(full[cols].itertuples(index=False,name=None)) and len(full)==len(expected_grid),'main grid')
    audit(set(row for row in expected_grid if row[0]=='current')==set(held[cols].itertuples(index=False,name=None)) and len(held)==45,'fresh grid')
    for isold,grid in [(True,full),(False,held)]:
        for y in grid.itertuples(index=False):
            key=(y.sample,y.pct,y.strategy)
            d=grps[y.sample if isold else 'held_runs']
            audit(y.n==(len(d)*y.pct+50)//100,'size',key)
            mask,ties,rem=pick(d,y.n,y.strategy)
            if ties: print('Within-stratum score ties split at cutoff:',key,'primary' if isold else 'held runs',ties)
            rem_total+=rem; tie_total+=ties
            audit(mask.sum()==y.n,'number selected',key)
            if isold:
                masks[key]=mask
                actual=selected[(selected['sample']==y.sample)&(selected.pct==y.pct)&(selected.strategy==y.strategy)]
                audit(len(actual)==y.n and (actual.n==y.n).all(),key,'selected row count')
                audit(set(d.index[mask])==set(actual.seat),key,'selected IDs',set(d.index[mask])^set(actual.seat))
                tr+=len(actual)
                details=comp[(comp['sample']==y.sample)&(comp.pct==y.pct)&(comp.strategy==y.strategy)]
                for variable in ['state','m','joint','multi','below','close']:
                    dt=d[variable].astype(str)
                    target=details[details.variable==variable]
                    audit(set(dt)==set(target.group) and target.group.is_unique,'subgroup keys',variable,key)
                    for r in target.itertuples(index=False):
                        member=(dt==r.group).to_numpy(); g=member.sum(); h=(mask&member).sum(); q=h/g
                        q2=(y.n-h)/(len(d)-g) if len(d)>g else np.nan
                        check([r.base,r.kept,r.retention,r.share_change,r.retention_difference,r.retention_ratio],
                          [g,h,q,h/y.n-g/len(d),q-q2,q/q2 if q2>0 else np.nan],key,'strata',r.variable,r.group)
                        strata_rows+=1
            else:
                check(y.overlap_with_first,(mask&masks[key]).sum(),key,'overlap')
            scores=metrics(d,mask)
            for col,v in scores.items():
                if hasattr(y,col): check(v,getattr(y,col),key,col)
            if isold and y.sample=='current':
                check(metrics(grps['held_runs'],mask)['ari'],y.ari_on_fresh_runs,key,'held labels on initial seats')
            if isold and y.pct in [100,75,50,25] and (y.sample=='current' or (y.pct==25 and y.sample!='current')):
                a1,a2=refs[y.sample]
                aris=[ari(a[mask],b[mask]) for a in a1 for b in a2]
                print(f'{y.sample} {y.pct}% {y.strategy} n={y.n}, two={y.two}, close={y.close}, below={y.below}, overlap={y.overlap}, ARI={y.ari:.6f} range for optimal references [{min(aris):.6f},{max(aris):.6f}]')
    audit(tr==len(selected) and strata_rows==len(comp),'all main rows visited')
    print(f'Coverage: {len(full)} primary rows, {len(held)} fresh rows, {tr} seat choices, {strata_rows} stratum rows. Split confidence ties in {tie_total} strata. Equal quota remainders at {rem_total} allocation boundaries.')
    return masks

def significance(d,retention):
    # Absolute pair comparisons give Cliff's delta. Tie-corrected normal approximation with continuity correction.
    rows=read('tests')
    audit(set(rows.feature)==set(['m','gap','winner','enc','minor','multi','close','below']) and len(rows)==8,'tests')
    p=[]
    for r in rows.itertuples(index=False):
        x=d[r.feature].to_numpy()
        a=x[retention]; b=x[~retention]
        na=len(a); nb=len(b); n=na+nb
        if r.feature in ['multi','close','below']:
            y,z=a.mean(),b.mean(); eff=y-z
            # Two-sided Fisher exact test from the complete conditional mass table.
            probs=[comb(int(x.sum()),i)*comb(int(n-x.sum()),na-i) for i in range(na+1)]
            pv=sum(u for u in probs if u<=probs[int(a.sum())])/comb(n,na)
        else:
            y,z=np.median(a),np.median(b)
            signs=np.sign(a[:,None]-b[None,:]); eff=signs.mean()
            sizes=np.unique(x,return_counts=True)[1]
            sd=sqrt(na*nb/12*(n+1-((sizes**3-sizes).sum()/(n*(n-1)))))
            pv=erfc(max(abs(signs.sum())-1,0)/2/sd/sqrt(2))
        check([r.retained,r.excluded,r.effect],[y,z,eff],r.feature,'group comparison')
        check(r.p,pv,r.feature,'unadjusted p',eps=1e-13)
        p.append(pv)
    ranked=np.argsort(p)
    corrected=np.minimum(1,np.maximum.accumulate(np.array(p)[ranked]*np.arange(len(p),0,-1)))
    check(rows.holm.to_numpy()[ranked],corrected,'Holm',eps=1e-13)
    print('Retained versus excluded: all 8 effect sizes, two-sided tests and Holm adjustments agree.')

def count_distribution(d,idx,column,match):
    dist=np.array([1.])
    for v,group in d.groupby(match):
        left=int(idx[d[match].values==v].sum())
        pmf=np.array([comb(int(group[column].sum()),i)*comb(int(len(group)-group[column].sum()),left-i)/comb(len(group),left) for i in range(left+1)])
        dist=np.convolve(dist,pmf)
    check(sum(dist),1.,'conditional pmf sum')
    return dist

def zero_count(grps,masks):
    table=read('exact_zero')
    keys={(s,int(idx.sum()),t,u):idx for (s,p,t),idx in masks.items() for u in ['all','state','m','joint'] if p!=100}
    audit(set(keys)==set(table[['sample','n','rule','condition']].itertuples(index=False,name=None)) and len(keys)==len(table),'zero grid')
    largest=0
    for row in table.itertuples(index=False):
        key=(row.sample,row.n,row.rule,row.condition)
        z=count_distribution(grps[row.sample],keys[key],'below',row.condition)
        if not z[0]: audit(row.p_zero_below==0.,key,'impossible result')
        else: check(row.p_zero_below/z[0],1.,key,'probability of zero')
        check(row.expected_below,z@np.arange(len(z)),key,'expected below')
        largest=max(largest,abs(z[0]-row.p_zero_below))
        if row.sample=='current' and row.n==43 and row.rule=='all':
            print(f'43 highest scores, matching by {row.condition}: probability of zero submajority winners = {z[0]:.8f}.')
    print(f'Exact absence probabilities: {len(table)} independently convolved conditional distributions. Maximum absolute difference {largest:.3g}.')

def draw_metrics(d,mask,match,rng,repeats):
    # Each group is randomly ordered without replacement. Keep the same group totals as the observed selection.
    parts=[]
    for group in d.groupby(match).indices.values():
        count=int(mask[group].sum())
        if count:
            rank=rng.random((repeats,len(group))).argsort(axis=1)
            parts.append(group[rank[:,:count]])
    idx=np.concatenate(parts,axis=1)
    x,y=d.raw.to_numpy()[idx],d.root.to_numpy()[idx]
    def chords(z,k):
        sizes=np.array([(z==j).sum(1) for j in range(k)])
        return (sizes*(sizes-1)).sum(axis=0)
    n=idx.shape[1]
    ab=chords(3*x+y,9); a=chords(x,3); b=chords(y,3)
    obs=n*(n-1)*ab-a*b; den=n*(n-1)*(a+b)-2*a*b
    return {'ari':np.divide(2*obs,den,out=np.ones(repeats),where=den!=0),
            'medgap':np.median(d.gap.to_numpy()[idx],axis=1),
            'medenc':np.median(d.enc.to_numpy()[idx],axis=1)}

def random_checks(grps,masks):
    # Independent Monte Carlo stream for ARI and medians. Exact distributions for the three counts.
    rng=np.random.default_rng(93278)
    table=read('random_comparisons'); reps=10000
    keys=['sample','pct','n','strategy','match']; q=[.025,.5,.975]
    audit(len(table)==252 and table.groupby(keys).ngroups==42,'number of random reference rows')
    maxmean=maxtail=maxq=0.
    for key,t in table.groupby(keys):
        sample,pct,n,rule,match=key
        mask=masks[sample,pct,rule]
        audit(n==mask.sum() and set(t.measure)=={'ari','medgap','medenc','below','multi','close'},key)
        d=grps[sample]; obs=metrics(d,mask)
        comp=draw_metrics(d,mask,match,rng,reps)
        for r in t.itertuples(index=False):
            check(obs[r.measure],r.observed,key,r.measure,'observed')
            audit(r.draws==10000,key,r.measure,'draw count')
            if r.measure in comp:
                values=comp[r.measure]
                mass=np.full(reps,1/reps)
                frac=1/reps+1/r.draws
            else:
                mass=count_distribution(d,mask,r.measure,match)
                values=np.arange(len(mass))
                frac=1/r.draws
            mean=mass@values
            sd=sqrt(mass@((values-mean)**2))
            maxmean=max(maxmean,abs(r.mean-mean)/(sd*sqrt(frac)+1e-11))
            audit(abs(r.mean-mean)<=6*sd*sqrt(frac)+1e-10,key,r.measure,'mean',mean,r.mean)
            for calc,saved in [(mass[values<=r.observed+1e-10].sum(),r.fraction_le),
                               (mass[values>=r.observed-1e-10].sum(),r.fraction_ge)]:
                p=min(1.,(calc+saved)/2) if r.measure in comp else min(1.,calc)
                maxtail=max(maxtail,abs(calc-saved))
                audit(abs(calc-saved)<=6*sqrt(p*(1-p)*frac)+1e-3,key,r.measure,'tail',calc,saved)
            for qq,cut in zip(q,[r.q025,r.median,r.q975]):
                lo=mass[values<cut-1e-10].sum()
                hi=mass[values<=cut+1e-10].sum()
                maxq=max(maxq,lo-qq,qq-hi)
                audit(lo<=qq+.04 and hi>=qq-.04,key,r.measure,'quantile',lo,hi,qq)
    print(f'Random reference: {len(table)} observed statistics agree. Count distributions were evaluated exactly and ARI and median distributions were checked against {reps} new draws for each design with seed 93278.')
    print(f'Maximum mean difference in Monte Carlo standard errors {maxmean:.3f}. Maximum absolute tail and quantile probability discrepancies {maxtail:.4f} and {maxq:.4f}.')
    print('Checks use six Monte Carlo standard errors plus rounding for means and tails, and a 0.04 CDF allowance for quantiles. These are consistency checks, not a replay of the original random stream.')

def blocks(grps):
    t=read('seed_blocks')
    expected={(j,n,s) for j in range(0,1000,50) for n in [43,87,130] for s in ['all','m','state','joint']}
    audit(set(t[['first_seed','n','strategy']].itertuples(index=False,name=None))==expected and len(t)==len(expected),'seed blocks')
    for first,tab in t.groupby('first_seed'):
        if first in [0,50]:
            d=grps['current' if first==0 else 'held_runs']
        else:
            d=grps['current'].copy()
            for side in ['raw','root']:
                scales(d,'extra',side,None,first)
            d['confidence']=d[['raw_score','root_score']].min(axis=1)
            d['rank']=d.confidence.rank(method='first',ascending=False)
        for r in tab.itertuples(index=False):
            mask=pick(d,r.n,r.strategy)[0]
            values=metrics(d,mask)
            for k in ['ari','close','below','multi','medgap','medenc']:
                check(values[k],getattr(r,k),first,r.n,r.strategy,k)
            check((d[mask].confidence<=1e-12).sum(),r.near_zero,first,r.n,r.strategy,'zero scores among retained')
    print(f'Seed sensitivity: all {len(t)} rows from 20 disjoint blocks of 50 starts in both representations agree.')

def optima(d):
    # Enumerate the 173 choose 3 triples on four-state data. Root distances use the Hellinger factor.
    t=read('bounds')
    check(t.tolerance,[0,.001,.005,.01],'objective tolerances')
    triples=np.array(list(combinations(range(len(d)),3)))
    x=d[['p'+str(i) for i in range(1,8)]].to_numpy()
    audit(len(triples)==848046,'number of medoid triples')
    costs=[]; matrices=[]
    for mat in [cdist(x,x),cdist(np.sqrt(x),np.sqrt(x))/sqrt(2)]:
        costs.append(np.concatenate([np.minimum(np.minimum(mat[i],mat[j]),mat[k]).sum(axis=1)
                      for i,j,k in map(np.transpose,np.array_split(triples,200))]))
        matrices.append(mat)
    for r in t.itertuples(index=False):
        labels=[];ties=0
        for a,mat in zip(costs,matrices):
            sub=triples[a<=a.min()*(1+r.tolerance)]
            arr=mat[sub]
            ties+=(((abs(arr-arr.min(axis=1,keepdims=True))<1e-12).sum(axis=1)>1).any(axis=1)).sum()
            labels.append(np.argmin(arr,axis=1))
        aa,bb=labels
        z=[ari(l,m) for l in aa for m in bb]
        check([r.minimum_a,r.minimum_b,r.sets_a,r.sets_b,r.pairs,r.triples_with_ties,r.lower,r.upper],
              [costs[0].min(),costs[1].min(),len(aa),len(bb),len(z),ties,min(z),max(z)],'medoid results',r.tolerance)
    print('Medoid verification: all 848,046 triples per representation. Both minima and all four agreement ranges agree.')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}.')
        grps=reconstruct()
        refs=compare_models(grps)
        neighbours(grps)
        masks=coverage(grps,refs)
        significance(grps['current'],masks['current',25,'all'])
        zero_count(grps,masks)
        random_checks(grps,masks)
        blocks(grps)
        optima(grps['current'])
        print('All reported checks passed.')
