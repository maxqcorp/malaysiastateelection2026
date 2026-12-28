"""Election study v7. Rebuild the paired fits, selection comparisons and sensitivity tables offline."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, fisher_exact, hypergeom
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples,adjusted_rand_score as ari
from threadpoolctl import threadpool_limits

BASE=Path(__file__).resolve().parents[1]
D=BASE/'data'
R=BASE/'results'
R.mkdir(exist_ok=True)
def load():
    a=pd.read_csv(D/'candidates.csv')
    b=pd.read_csv(D/'historical_ballots.csv')
    b['code']=b.seat.str.extract(r'N\.(\d+)')[0].astype(int).map(lambda n:f'N{n:02d}')
    b['name']=b.seat.str.split(' ',n=1).str[-1]
    b['year']=b.date.str[:4].astype(int)
    assert len(a)==522 and len(b)==434
    g=pd.read_csv(D/'gazette_vote_check.csv').set_index('DUN')
    h=pd.read_csv(D/'historical_stats.csv').set_index(['state','seat'])
    tot=[]
    for data in (a,b):
        for (st,year,code),z in data.groupby(['state','year','code']):
            seat=f'{st}|{year}|{code}'
            if len(z)==1:
                assert year==2026 and z.votes.isna().all() and z.status.eq('Uncontested').all()
                continue
            assert z.votes.notna().all() and (z.votes>=0).all() and z.votes.eq(z.votes.astype(int)).all()
            votes=sorted(z.votes.astype(int).tolist(),reverse=True)
            n=sum(votes)
            if year==2026:
                assert '/'.join(map(str,votes))==g.loc[seat,'Ranked Form 16 votes (matched)']
            else:
                hist=h.loc[(st,z.seat.iloc[0])]
                assert n==hist.votes_valid and votes[0]-votes[1]==hist.majority and len(votes)==hist.n_candidates
            p=np.array(votes)/n
            tot.append(dict(seat=seat,state=st,year=year,name=z.name.iloc[0],m=len(z),votes=n,winner=p[0]*100,
                            gap=100*(votes[0]-votes[1])/n,minor=100*sum(votes[2:])/n,enc=1/sum(p*p),
                            below=int(2*votes[0]<n),close=int(100*(votes[0]-votes[1])<5*n),
                            **{'p'+str(i+1):v for i,v in enumerate(p)}))
    df=pd.DataFrame(tot).fillna(0).sort_values('seat').reset_index(drop=True)
    assert len(df)==293 and df.seat.is_unique
    return df

def align(a,b):
    _,c=linear_sum_assignment(-np.bincount(3*a+b,minlength=9).reshape(3,3))
    return np.argsort(c)[b]

def fit(x,start,keep=None):
    labs=np.array([KMeans(3,init="random",n_init=1,algorithm="lloyd",random_state=i).fit_predict(x) for i in range(start,start+50)])
    sil=np.vstack([silhouette_samples(x,l) for l in labs])
    geom=np.maximum(0,sil.mean(0)-sil.std(0,ddof=0))
    st=np.mean([a==align(a,b) for a,b in combinations(labs,2)],axis=0)
    totals=[sum((a==align(a,b)).sum() for b in labs) for a in labs]
    anchor=np.argmax(totals) if keep is None else keep
    assert totals[anchor]==max(totals)
    aligned=np.vstack([align(labs[anchor],b) for b in labs])
    labels=np.argmax(np.stack([(aligned==j).sum(0) for j in range(3)]),axis=0)
    return labels,geom*st,labs,anchor

def matrix(df):
    return df[['p'+str(i) for i in range(1,int(df.m.max())+1)]].to_numpy()
def generate(df,sample,seed=0):
    p=matrix(df)
    for name,x in [('raw',p),('root',np.sqrt(p))]:
        labels,score,runs,anchor=fit(x,seed, (9 if name=="raw" else 43) if sample=="current" and seed==0 else None)
        df[name]=labels
        df[name+'_score']=score
        if seed==0:pd.DataFrame(runs,columns=df.seat).to_csv(R/(sample+'_'+name+'_runs.csv'),index_label='seed')
    df['confidence']=df[['raw_score','root_score']].min(axis=1)
    df['rank']=df.confidence.rank(method='first',ascending=False).astype(int)
    df['sample']=sample
    return df
if __name__=='__main__' and __import__('sys').argv[-1]=='fit':
    with threadpool_limits(limits=1):
        df=load()
        x=generate(df[df.year==2026].reset_index(drop=True),'current')
        print(x.sort_values('rank').head(3)[['seat','confidence']])
        for n in [173,130,87,43]:
            g=x[x['rank']<=n]
            print(n,ari(g.raw,g.root),g.close.sum(),g.below.sum())
    raise SystemExit

def groups(df,k):
    if k=='all':return np.zeros(len(df),int)
    if k=='joint':return (df.state+'-'+df.m.astype(str)).values
    return df[k].values
def quota(df,n,k):
    # Largest remainders with ties broken in ascending stratum order
    key=groups(df,k)
    labels,count=np.unique(key,return_counts=True)
    amounts=n*count//len(df)
    for idx in np.argsort(-(n*count%len(df)),kind='stable')[:n-sum(amounts)]:
        amounts[idx]+=1
    return np.concatenate([np.flatnonzero(key==lab)[np.argsort(-df.confidence.values[key==lab],kind='stable')[:amt]]
                           for lab,amt in zip(labels,amounts)])
def sim(df,rng,sel,k,B=10000):
    strata=groups(df,k)
    # Draw independent uniform permutations without replacement within each stratum
    ix=[]
    for val in np.unique(strata):
        cells=np.where(strata==val)[0]
        size=sum(strata[sel]==val)
        if not size: continue
        ix.append(cells[np.argpartition(rng.uniform(size=(B,len(cells))),size-1,axis=1)[:,:size]])
    sets=np.hstack(ix)
    z=(df.raw*3+df.root).values
    tbl=np.stack([(z[sets]==i).sum(1) for i in range(9)],axis=1).reshape(-1,3,3)
    pair=lambda a:(a*(a-1)//2).sum(axis=1)
    a,b=pair(tbl.sum(1)),pair(tbl.sum(2))
    n=len(sel)
    c=pair(tbl.reshape(B,9)); expected=a*b/(n*(n-1)/2)
    ar=np.divide(c-expected,(a+b)/2-expected,out=np.ones(B),where=((a+b)/2!=expected))
    assert np.isclose(ar[0],ari(df.raw.values[sets[0]],df.root.values[sets[0]]))
    return dict(ari=ar,close=df.close.values[sets].sum(1),below=df.below.values[sets].sum(1),
                multi=(df.m.values[sets]>2).sum(1),medgap=np.median(df.gap.values[sets],1),
                medenc=np.median(df.enc.values[sets],1))
def score(df,idx):
    x=df.iloc[idx]
    return dict(ari=ari(x.raw,x.root),close=x.close.sum(),below=x.below.sum(),multi=(x.m>2).sum(),
                medgap=x.gap.median(),medenc=x.enc.median())
def contrasts(df,sel):
    inc,exc=df.iloc[sel],df.drop(sel)
    out=[]
    for variable in ('m','gap','winner','enc','minor','multi','close','below'):
        x=inc[variable]; y=exc[variable]
        if variable in ('multi','close','below'):
            p=fisher_exact([[sum(x),len(x)-sum(x)],[sum(y),len(y)-sum(y)]]).pvalue
            effect=x.mean()-y.mean()
            l,r=x.mean(),y.mean()
        else:
            u,p=mannwhitneyu(x,y,method='asymptotic')
            effect=2*u/len(x)/len(y)-1
            l,r=x.median(),y.median()
        out.append(dict(feature=variable,retained=l,excluded=r,effect=effect,p=p))
    tmp=0
    for j,i in enumerate(sorted(range(len(out)),key=lambda i:out[i]['p'])):
        tmp=max(tmp,min(1,(len(out)-j)*out[i]['p']))
        out[i]['holm']=tmp
    return out
def neighbours(df):
    p=matrix(df)
    rows=[]
    for k,src in [('gap',df[['gap']].values),('raw',p),('root',np.sqrt(p))]:
        dist=cdist(src,src); np.fill_diagonal(dist,np.inf)
        for fixed in (False,True):
            d=dist.copy()
            if fixed:d[df.m.values[:,None]!=df.m.values[None,:]]=np.inf
            for i,j in enumerate(d.argmin(axis=1)):
                if not np.isfinite(d[i,j]):continue
                row=dict(method=k,fixed=fixed,seat=df.seat[i],neighbour=df.seat[j],m=df.m[i],same_m=int(df.m[i]==df.m[j]),ties=int((d[i]==d[i,j]).sum()))
                for f in ['gap','minor','enc','winner','below','close']:
                    row[f]=abs(df[f][i]-df[f][j])
                rows.append(row)
    return pd.DataFrame(rows)
def main():
    full=load()
    full['multi']=(full.m>2).astype(int)
    cur=full[full.year==2026]; hist=full[full.year!=2026]
    samples={'current':cur,'history':hist,'history_2to5':hist[hist.m<=5],**{st:sub for st,sub in hist.groupby('state')}}
    filters=['all','m','state','joint']
    rng=np.random.default_rng(26122026)
    coverage=[]; selected=[]; random=[];strata=[];tests=[];comp=[];samples_out=[]; sensitivity=[]
    for name,sub in samples.items():
        d=generate(sub.reset_index(drop=True).copy(),name)
        N=len(d)
        if name=='current':
            prev=pd.read_csv(D/'previous_assignments.csv').set_index('seat').loc[d.seat]
            assert np.array_equal(d['rank'],prev['rank'])
            for col in ('raw','root'):
                assert np.allclose(d[col+'_score'],prev[col+'_score'],rtol=0,atol=1e-10)
                assert np.array_equal(d[col],prev[col+'_group'])
            test=generate(sub.reset_index(drop=True).copy(),'held_runs',50)
            test.to_csv(R/'independent_seeds.csv',index=False)
        samples_out.append(d)
        nb=neighbours(d);nb['sample']=name;comp.append(nb)
        for pct in ([100,90,80,75,70,60,50,40,30,25,20,10] if name=='current' else [100,75,50,25]):
            size=(pct*N+50)//100
            for k in filters if (pct<100 and (name in ['current','history'])) else ['all','m'] if pct<100 else ['all']:
                idx=quota(d,size,k)
                assert len(idx)==len(set(idx))==size
                x=d.iloc[idx]
                out=dict(sample=name,pct=pct,n=size,strategy=k)
                stat=score(d,idx)
                cov={**out,**stat,'two':(x.m==2).sum(),'overlap':(x.below*x.close).sum(),'gap2':(x.gap<2).sum(),'gap10':(x.gap<10).sum(),'minor':x.minor.median(),'winner':x.winner.median()}
                if name=='current':
                    cov['ari_on_fresh_runs']=score(test,idx)['ari']
                    idx2=quota(test,size,k)
                    sensitivity.append({**out,**score(test,idx2),'overlap_with_first':len(set(idx)&set(idx2))})
                coverage.append(cov)
                for j in idx:selected.append({**out,'seat':d.seat[j]})
                for col in ['state','m','joint','multi','below','close']:
                    g=groups(d,col)
                    for val in np.unique(g):
                        base=int(sum(g==val));ret=int(sum(g[idx]==val))
                        alt=(size-ret)/(N-base) if N!=base else 0
                        strata.append({**out,'variable':col,'group':val,'base':base,'kept':ret,'retention':ret/base,'share_change':ret/size-base/N,'retention_difference':ret/base-alt if N>base else None,'retention_ratio':ret/base/alt if alt else None})
                if name=='current' and pct==25 and k=='all':
                    tests=contrasts(d,idx)
                if pct in {25,50,75} and name in {'current','history'}:
                    for match in (filters if k=='all' else [k]):
                        replicates=sim(d,rng,idx,match)
                        for metric,z in replicates.items():
                            v=stat[metric]
                            random.append({**out,'match':match,'measure':metric,'observed':v,'mean':z.mean(),'q025':np.quantile(z,.025),'median':np.median(z),'q975':np.quantile(z,.975),'fraction_le':np.mean(z<=v+1e-12),'fraction_ge':np.mean(z>=v-1e-12),'draws':len(z)})
    for fname,rows in [('coverage',coverage),('selected',selected),('random_comparisons',random),('strata',strata),('tests',tests),('new_seeds',sensitivity)]:
        pd.DataFrame(rows).to_csv(R/(fname+'.csv'),index=False)
    pd.concat(comp).to_csv(R/'neighbours.csv',index=False)
    pd.concat(samples_out).to_csv(R/'profiles.csv',index=False)
    print('Completed',len(coverage),'selections,',len(random),'random comparison summaries.')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
