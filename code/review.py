"""Read-only independent numerical review. 
Run python3 review.py /path/to/replication.zip [optional-source-v6.zip].
A directory containing data/ and results/ can replace replication.zip.
This file does not import the analysis toolkit. Requires NumPy and SciPy.
"""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import permutations, combinations, product
from math import comb, erfc, sqrt, prod
from fractions import Fraction
from zipfile import ZipFile
import sys, re, json, csv, io, platform
import numpy as np
import scipy
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
print('Review environment',platform.python_version(),'NumPy', np.__version__, 'SciPy',scipy.__version__,flush=True)
def accessor(p):
    if p.is_dir():
        return lambda f:(p/f).read_text(encoding='utf-8-sig')
    z=ZipFile(p)
    prefix=next(f[:-len('data/candidates.csv')] for f in z.namelist() if f.endswith('data/candidates.csv')) if 'candidate_records_corrected.csv' not in z.namelist() else ''
    return lambda f:z.read(prefix+f).decode('utf-8-sig')
def csvrows(s):
    return list(csv.DictReader(io.StringIO(s)))
read=accessor(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
def csv_result(name):
    return csvrows(read('results/'+name+'.csv'))
def data(name):
    return csvrows(read('data/'+name+'.csv'))
def dist(a,b,what=''):
    try:np.testing.assert_allclose(np.array(a,float),np.array(b,float),rtol=1e-9,atol=1e-10)
    except Exception as e:raise AssertionError(what) from e
def ari(a,b):
    def edges(x):return sum(n*(n-1)//2 for n in Counter(x).values())
    N=comb(len(a),2)
    u,v=edges(a),edges(b)
    both=edges(zip(a,b))
    den=(u+v)*N-2*u*v
    return (2*(N*both-u*v)/den if den else 1.), u+v-2*both
def byseat(g):
    return {r['seat']:r for r in g}
# Inputs and individual return checks
ballots=data('candidates')
history=data('historical_ballots')
historical_stats=data('historical_stats')
if len(sys.argv)>2:
    prior=accessor(Path(sys.argv[2]))
    cf=csvrows(prior('candidate_records_corrected.csv'))
    ext='research/electoral_profiles/external_validation_data/'
    xf=csvrows(prior(ext+'historical_ballots.csv'))
    xs=csvrows(prior(ext+'historical_stats.csv'))
    def tuples(g,cols):return Counter(tuple(r[k].strip() for k in cols) for r in g)
    assert tuples(cf,['State','Election year','DUN code','Constituency','Contest status','Party','Candidate votes','Registered voters','Election date'])==tuples(ballots,['state','year','code','name','status','party','votes','registered','date'])
    assert tuples(xf,history[0])==tuples(history,history[0])
    assert tuples(xs,historical_stats[0])==tuples(historical_stats,historical_stats[0])
    print('Compared all 522 current and 434 historical ballot rows plus 120 historical aggregate rows to the antecedent corrected data.')
elect=defaultdict(list)
names={}
for r in ballots+history:
    st=r['state'];yr=r['date'][:4]
    code='N'+re.match(r'N\.(\d+)',r['seat'])[1] if 'seat' in r else r['code']
    seat='|'.join((st,yr,code))
    elect[seat]
    names[seat]=r['seat'].split(' ',1)[1] if 'seat' in r else r['name']
    if r['votes']:elect[seat].append(int(r['votes']))
    else:assert st=='Sarawak' and r['status']=='Uncontested' and yr=='2026'
for k in elect:elect[k].sort(reverse=True)
for r in historical_stats:
    z=elect['|'.join((r['state'],r['date'][:4],r['seat'].split(' ')[0].replace('.','')))]
    assert [sum(z),len(z),z[0]-z[1]]==list(map(int,(r['votes_valid'],r['n_candidates'],r['majority'])))
now=sorted(k for k in elect if '|2026|' in k and elect[k])
past=sorted(k for k in elect if '|2026|' not in k)
assert (len(now),len(past),len(elect))==(173,120,322)
assert sum(sum(elect[i]) for i in now)==3732976
sets={'current':now,'history':past,'history_2to5':[i for i in past if len(elect[i])<=5]}
for st in ('Johor','Melaka','Negeri Sembilan'):sets[st]=[i for i in past if i.split('|')[0]==st]
def mat(keys):
    mx=max(map(lambda x:len(elect[x]),keys))
    return np.array([[v/sum(elect[k]) for v in elect[k]]+[0.]*(mx-len(elect[k])) for k in keys])
# Custom Lloyd implementation. Recreate scikit-learn's weighted-without-replacement initialization.
def lloyd(x,seed):
    n=len(x)
    a=x-x.mean(0)
    tolerance=1e-4*np.var(a,axis=0).mean()
    initial=np.random.RandomState(seed).choice(n,3,replace=False,p=np.full(n,1/n))
    c=a[initial]
    for _ in range(300):
        label=cdist(a,c,'sqeuclidean').argmin(1)
        assert len(np.unique(label))==3
        next_c=np.array([a[label==j].mean(0) for j in range(3)])
        shift=np.square(next_c-c).sum()
        c=next_c
        if shift<=tolerance:break
    return cdist(a,c,'sqeuclidean').argmin(1)
perms=np.array(list(permutations(range(3))))
def ensemble(x,first,reference=None):
    runs=np.array([lloyd(x,s) for s in range(first,first+50)])
    D=cdist(x,x)
    sil=[]
    labels=np.arange(3)
    for part in runs:
        total=(part[:,None]==labels).astype(float)
        n_g=total.sum(axis=0)
        within=D@total/np.maximum(1.,n_g-total)
        a=within[np.arange(len(x)),part].copy()
        within[np.arange(len(x)),part]=np.inf
        b=within.min(axis=1)
        sil.append(np.where(n_g[part]==1,0.,(b-a)/np.maximum(a,b)))
    sil=np.array(sil)
    strength=np.maximum(0,sil.mean(0)-np.sqrt(np.mean(np.square(sil-sil.mean(0)),axis=0)))
    per_case=np.zeros(len(x),int);refs=[]
    allrels=perms[:,runs]
    for i,r in enumerate(runs):
        matches=(r==allrels).sum(axis=2)
        rel=perms[matches.argmax(axis=0)]
        for j in np.where((matches==matches.max(axis=0)).sum(axis=0)>1)[0]:
            m=np.zeros((3,3),int)
            np.add.at(m,(r,runs[j]),1)
            _,mapping=linear_sum_assignment(-m)
            rel[j]=mapping.argsort()
        translated=rel[np.arange(50)[:,None],runs]
        per_case+=(translated[i+1:]==r).sum(axis=0)
        refs.append(((translated==r).sum(),(translated[:,:,None]==labels).sum(axis=0).argmax(axis=1)))
    scores=[v[0] for v in refs]
    if reference is None:reference=scores.index(max(scores))
    assert scores[reference]==max(scores)
    return runs,refs[reference][1],strength*per_case/1225,[lab for v,lab in refs if v==max(scores)]
def group_var(keys):
    m=np.array(list(map(lambda k:len(elect[k]),keys)))
    st=np.array([k.split('|')[0] for k in keys])
    mn=np.array([[elect[k][0],elect[k][1],sum(elect[k])] for k in keys])
    winner,runner,tot=mn.T
    below=(2*winner<tot)
    close=(20*(winner-runner)<tot)
    gap=100*(winner-runner)/tot
    enc=1/np.square(mat(keys)).sum(axis=1)
    v={'gap':gap,'enc':enc,'m':m,'multi':m>2,'below':below,'close':close,'minor':100*(tot-winner-runner)/tot,'winner':100*winner/tot}
    g={'m':m,'state':st,'joint':np.array([s+'-'+str(t) for s,t in zip(st,m)]),'all':np.ones(len(m))}
    return v,g
def select(n,g,ranking):
    # Round by exact largest remainder, breaking ties by group name.
    N=len(g)
    counts=Counter(g)
    order=sorted(counts,key=lambda h:(-(n*counts[h]%N),h))
    quota={h:(n*counts[h])//N for h in counts}
    for h in order[:n-sum(quota.values())]:quota[h]+=1
    targets=[]
    for row in ranking:
        if quota[g[row]]>0:
            quota[g[row]]-=1
            targets.append(row)
    assert len(targets)==n and not any(quota.values())
    return np.array(targets)
def summarize(ix,v,raw,root):
    return [ari(raw[ix],root[ix])[0],v['close'][ix].sum(),v['below'][ix].sum(),v['multi'][ix].sum(),np.median(v['gap'][ix]),np.median(v['enc'][ix])]
def observed(row):
    return [row[n] for n in ['ari','close','below','multi','medgap','medenc']]
def fit(keys,first=0,current=False):
    p=mat(keys)
    a,b=[ensemble(x,first,t if current and not first else None) for x,t in [(p,9),(np.sqrt(p),43)]]
    score=np.minimum(a[2],b[2])
    rank=np.lexsort((np.arange(len(keys)),-score))
    return a,b,score,rank
report=csv_result('coverage')
seeds=csv_result('seed_blocks')
values=csv_result('profiles')
choices=defaultdict(set)
for r in csv_result('selected'):choices[r['sample'],int(r['n']),r['strategy']].add(r['seat'])
matches=csv_result('neighbours')
fitted={};cases=0;trials=0
for name,keys in sets.items():
    a,b,score,rank=fit(keys,current=name=='current')
    v,g=group_var(keys)
    p=mat(keys)
    fitted[name]=(a,b,score,rank,v,g)
    for side,res in [('raw',a),('root',b)]:
        tab=csv_result(f'{name}_{side}_runs')
        archived=np.array([[int(r[k]) for k in keys] for r in tab])
        assert np.array_equal(res[0],archived),(name,side,np.where(np.any(res[0]!=archived,axis=1)))
    recs=byseat(r for r in values if r['sample']==name)
    for field,arr in {**v,'confidence':score,'rank':np.argsort(rank)+1,'raw_score':a[2],'root_score':b[2],'raw':a[1],'root':b[1]}.items():
        dist(arr,[recs[k][field] for k in keys],(name,field))
    for r in report:
        if r['sample']!=name:continue
        n=int(r['n'])
        idx=select(n,g[r['strategy']],rank)
        dist(summarize(idx,v,a[1],b[1]),observed(r),r)
        assert set(keys[i] for i in idx)==choices[name,n,r['strategy']]
        assert [str(np.sum(v['gap'][idx]<j)) for j in (2,10)]==[r['gap2'],r['gap10']]
        cases+=len(idx)
        trials+=1
    for method,x in [('gap',v['gap'][:,None]),('raw',p),('root',np.sqrt(p))]:
        D=cdist(x,x);np.fill_diagonal(D,np.inf)
        for same in (False,True):
            if same:D[v['m'][:,None]!=v['m']]=np.inf
            rmap=byseat(t for t in matches if t['sample']==name and t['method']==method and t['fixed']==str(same))
            assert len(rmap)==len(keys)
            for i,j in enumerate(np.argmin(D,axis=1)):
                assert np.isfinite(D[i,j]) and (np.isclose(D[i],D[i,j],atol=1e-12,rtol=0)).sum()==1
                assert keys[j]==rmap[keys[i]]['neighbour']
    ix=rank[:(len(keys)+2)//4]
    print(name,'full and quarter ARI',ari(a[1],b[1]),ari(a[1][ix],b[1][ix]),'quarter group sizes',sorted(Counter(a[1][ix]).values()),sorted(Counter(b[1][ix]).values()),flush=True)
assert cases==5746 and trials==86 and len(matches)==3144
print('Reproduced 600 initial Lloyd partitions, confidence and consensus, all',cases,'seat inclusions across',trials,'selections, and',len(matches),'nearest-neighbor searches.')
a,b,score,rank,v,g=fitted['current']
bounds=[ari(x,y)[0] for x in a[3] for y in b[3]]
print('Across',len(bounds),'anchor combinations, full ARI:',min(bounds),max(bounds))
for n in (43,87,130):
    ix=rank[:n]
    assert np.ptp([ari(x[ix],y[ix])[0] for x in a[3] for y in b[3]])<1e-12
    q=select(n,g['m'],rank)
    print('At n =',n,'(ARI, close, below, multi, gap, effective count)')
    for ids in [ix,q]:
        print('Observed',list(map(float,summarize(ids,v,a[1],b[1]))),'close',sorted(names[now[i]] for i in ids if v['close'][i]))
    if n==87:assert {names[now[i]] for i in set(q)-set(ix) if v['close'][i]}=={'SIMANGGANG','JEMENTAH'}
wins=Counter()
for first in range(0,1000,50):
    raw,root,scores,ranks=fit(now,first,True) if first else (a,b,score,rank)
    for n in (43,87,130):
        out={}
        for r in seeds:
            if int(r['first_seed'])!=first or int(r['n'])!=n:continue
            ii=select(n,g[r['strategy']],ranks)
            st=summarize(ii,v,raw[1],root[1])
            dist(st,observed(r),r)
            out[r['strategy']]=st[0]
        wins[n]+=int(out['m']>out['all'])
    if first==50:
        new=csv_result('new_seeds')
        assert len(new)==45
        for row in new:
            ii=select(int(row['n']),g[row['strategy']],ranks)
            dist(summarize(ii,v,raw[1],root[1]),observed(row))
            initial=select(int(row['n']),g[row['strategy']],rank)
            assert len(set(initial)&set(ii))==int(row['overlap_with_first'])
            earlier=next(r for r in report if r['sample']=='current' and r['n']==row['n'] and r['strategy']==row['strategy'])
            dist(ari(raw[1][initial],root[1][initial])[0],earlier['ari_on_fresh_runs'])
assert wins=={43:1,87:17,130:9}
print('Recreated 2,500 Lloyd partitions across distinct data/seed pairs, 45 fresh selections and all 240 seed-block comparisons. Quota wins',dict(wins),flush=True)

# Eight retained-versus-omitted comparisons, via exact count distributions and tie-adjusted Gaussian U
nr=43
kept=rank[:nr]; rest=rank[nr:]
counts=nr*len(rest); n=len(now)
checks=csv_result('tests')
raw_p=[]
for r in checks:
    key=r['feature'];z=v[key]
    if key in ('multi','close','below'):
        N=int(z.sum());keep_n=int(z[kept].sum())
        freq=[comb(N,i)*comb(n-N,nr-i) for i in range(min(N,nr)+1)]
        p=sum(h for h in freq if h<=freq[keep_n])/comb(n,nr)
        x,y=z[kept].mean(),z[rest].mean();effect=x-y
    else:
        pairs=z[kept,None]-z[rest]
        effect=np.sign(pairs).mean()
        delta=abs(np.sign(pairs).sum())/2
        ties=sum(t**3-t for t in Counter(z).values())
        variance=counts/12*(n+1-ties/(n*(n-1)))
        p=min(1.,erfc((delta-.5)/sqrt(2*variance)))
        x,y=np.median(z[kept]),np.median(z[rest])
    dist([x,y,effect,p],[r['retained'],r['excluded'],r['effect'],r['p']],key)
    raw_p.append(p)
for j,r in enumerate(checks):
    adjusted=max((8-i)*x for i,x in enumerate(sorted(raw_p)) if x<=raw_p[j])
    dist(min(1,adjusted),r['holm'])
print('Eight effects, two-sided p values and Holm adjustments reconstructed from cross-set differences and exact margins.')
zeros=csv_result('exact_zero')
for row in zeros:
    name=row['sample'];keys=sets[name];vv,gg=fitted[name][-2:]
    chosen=choices[name,int(row['n']),row['rule']]
    groups=gg[row['condition']]
    tags=np.array([k in chosen for k in keys])
    probs=[];ex=Fraction(0)
    for h in set(groups):
        count=int((groups==h).sum()); btot=int(((groups==h)&vv['below']).sum())
        select_n=int(((groups==h)&tags).sum())
        ex+=Fraction(btot*select_n,count)
        probs.append(Fraction(comb(count-btot,select_n),comb(count,select_n)))
    dist([float(ex),float(prod(probs))],[row['expected_below'],row['p_zero_below']])
print('Verified exact expected minority-winner counts and absence probabilities for',len(zeros),'designs.')
# Reconstruct pseudo-random selections by independent full sorting instead of partial ranks.
rng=np.random.default_rng(26122026)
allrand=csv_result('random_comparisons')
rand_groups=defaultdict(list)
for row in allrand:rand_groups[row['sample'],int(row['n']),row['strategy'],row['match']].append(row)
for (name,n,strat,how),group in rand_groups.items():
    ids=sets[name];lhs,rhs,_,ranks,vv,gg=fitted[name]
    sel=select(n,gg[strat],ranks); by=gg[how]
    draws=[]
    for h in sorted(set(by)):
        nt=int((by[sel]==h).sum())
        if not nt:continue
        avail=np.flatnonzero(by==h)
        sample=rng.random((10000,len(avail))).argsort(axis=1)[:,:nt]
        draws.append(avail[sample])
    idx=np.column_stack(draws)
    def edge_codes(vals,k):
        return sum((vals==j).sum(axis=1)*((vals==j).sum(axis=1)-1) for j in range(k))//2
    pi,pj=lhs[1][idx],rhs[1][idx]
    nx,ny=edge_codes(pi,3),edge_codes(pj,3)
    both=edge_codes(pi*3+pj,9);den=comb(n,2)
    q=(nx+ny)*den-2*nx*ny
    calc={'ari':np.divide(2*(both*den-nx*ny),q,out=np.ones(len(q)),where=q!=0)}
    for var in ('multi','close','below'):calc[var]=vv[var][idx].sum(axis=1)
    for var in ('gap','enc'):calc['med'+var]=np.median(vv[var][idx],axis=1)
    for row in group:
        val=calc[row['measure']]
        dist([val.mean(),*np.quantile(val,[.025,.5,.975])],[row['mean'],row['q025'],row['median'],row['q975']],(row['sample'],row['n'],row['strategy'],row['match'],row['measure']))
print('Recomputed',len(allrand),'random-reference means and quantile summaries using full rank ordering of',len(rand_groups)*10000,'random subsets.')
# Exact medoid search. For each path i < j compute all k > j using rowwise minima.
def exhaustive(x):
    nextset=[]
    minimum=np.inf
    N=len(x)
    for i in range(N-2):
        for j in range(i+1,N-1):
            best_two=np.minimum(x[i],x[j])
            costs=np.minimum(x[j+1:],best_two).sum(axis=1)
            minimum=min(minimum,float(costs.min()))
            nextset.extend((float(costs[t]),[i,j,j+t+1]) for t in np.flatnonzero(costs<=minimum*1.0100000001))
    candidates=[]
    for cost,trip in nextset:
        if cost>minimum*1.0100000001:continue
        close=np.sort(x[trip],axis=0)
        assert (close[0]<close[1]).all()
        candidates.append((cost/minimum-1,x[trip].argmin(axis=0)))
    return minimum,candidates
p=mat(now)
best1,L=exhaustive(cdist(p,p))
best2,H=exhaustive(cdist(np.sqrt(p),np.sqrt(p))/sqrt(2))
for s in csv_result('bounds'):
    epsilon=float(s['tolerance'])+1e-12
    u=[x for cost,x in L if cost<=epsilon];w=[y for cost,y in H if cost<=epsilon]
    results=[ari(x,y) for x,y in product(u,w)]
    dist([best1,best2,len(u),len(w),len(results),min(results)[0],max(results)[0]],[s[k] for k in ['minimum_a','minimum_b','sets_a','sets_b','pairs','lower','upper']])
    print('Allowance',s['tolerance'],'triple counts',len(u),len(w),'ARI range',min(results)[0],max(results)[0])
    if len(results)==1:assert results[0][1]==5543
print('All',comb(len(now),3),'triples per scale enumerated independently.')

# Recalculate medoids by sequential global build and evaluate every replacement directly
# (different arithmetic from the toolkit's vectorized swap deltas).
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
def pam(D,k):
    M=[D.sum(axis=1).argmin()]
    while len(M)<k:
        costs=np.minimum(D,D[M].min(axis=0)).sum(axis=1)
        costs[M]=np.inf
        M.append(costs.argmin())
    for _ in range(200):
        old=D[M].min(axis=0).sum()
        trials=np.array([np.minimum(D,D[M[:j]+M[j+1:]].min(axis=0)).sum(axis=1) for j in range(k)])
        trials[:,M]=np.inf
        if trials.min()>=old-32*np.finfo(float).eps*old:break
        outgoing,incoming=np.unravel_index(trials.argmin(),trials.shape)
        M[outgoing]=incoming
    else:raise RuntimeError('Swap convergence')
    return np.array(sorted(M))
def silhouette(D,lab):
    A=np.array([(lab==j) for j in range(int(max(lab))+1)])
    sizes=A.sum(axis=1)
    avg=(A@D)/np.maximum(1,sizes[:,None]-A)
    own=avg[lab,np.arange(len(lab))]
    avg[lab,np.arange(len(lab))]=np.inf
    alt=avg.min(axis=0)
    return np.where(sizes[lab]==1,0.,(alt-own)/np.maximum(alt,own)).mean()
def record(fname):
    return json.loads(read('results/comparison/'+fname+'.json'))
comp_order=list(dict.fromkeys(r['contest_id'] for r in csv_result('comparison/pooled_memberships')))
assert sorted(comp_order)==now
def distances(keys,prior=False):
    x=mat(keys)
    if prior:
        x[keys.index('Melaka|2026|N02')]=0.
        x[keys.index('Melaka|2026|N02'),:2]=np.array([10079,1464])/11543
    return x,{'raw':cdist(x,x),'sqrt':cdist(np.sqrt(x),np.sqrt(x))}
original={}
arid={}
sources={(x['scenario'],x['configuration']):x for x in csv_result('comparison/source_sensitivity_summary')}
for scenario in ['pooled_four_state_comparison','sarawak_comparison','exclude_melaka_n02','exclude_both_flagged','prior_input_melaka_n02']:
    current=comp_order[:]
    if scenario.startswith('sarawak'):current=[i for i in current if i.startswith('Sarawak|')]
    if scenario.startswith('exclude'):current.remove('Melaka|2026|N02')
    if 'both' in scenario:current.remove('Johor|2026|N16')
    prior_case=scenario.startswith('prior')
    x,dm=distances(current,prior_case)
    m=np.count_nonzero(x,axis=1)
    file=scenario if scenario.endswith('comparison') else 'source_sensitivity_'+scenario
    loaded=record(file)
    labels={}
    dendro={sc:linkage(squareform(D),method='average') for sc,D in dm.items()}
    for result in loaded['configurations']:
        sc=result['representation'];D=dm[sc];k=result['k'];method=result['method']
        ys=np.array(result['labels']);labels[method,k,sc]=ys
        dist(silhouette(D,ys),result['native_silhouette'])
        dist(silhouette(dm['sqrt'],ys),result['hellinger_silhouette'])
        dist(ari(m,ys)[0],result['candidate_count_ari'])
        if method=='pam':
            meds=pam(D,k)
            assert sorted(meds)==sorted(result['diagnostics']['medoid_indices'])
            assert ari(D[meds].argmin(axis=0),ys)[0]==1.
            dist(D[meds].min(axis=0).sum(),result['diagnostics']['cost'])
        elif method=='kmeans':
            X=x if sc=='raw' else np.sqrt(x)
            centroids=np.array([X[ys==j].mean(axis=0) for j in range(k)])
            assert np.array_equal(cdist(X,centroids).argmin(axis=1),ys)
            dist(np.square(X-centroids[ys]).sum(),result['diagnostics']['sse'])
        else:
            assert method=='average_linkage'
            tree_lab=cut_tree(dendro[sc],n_clusters=[k]).ravel()
            assert ari(tree_lab,ys)[0]==1.
        if scenario=='pooled_four_state_comparison':
            original[result['id']]=dict(zip(current,ys))
        if scenario.endswith('comparison'):
            s=result['stability'];t=result['stress']
            assert len(s['reference_aris'])==100 and len(t['aris'])==20
            dist(np.quantile(s['reference_aris'],[.025,.5,.975]),[s['reference_ari_q025'],s['reference_ari_median'],s['reference_ari_q975']])
            dist([np.median(t['aris']),min(t['aris'])],[t['ari_median'],t['ari_min']])
        else:
            old=np.array([original[result['id']][z] for z in current]);info=sources[scenario,result['id']]
            dist(ari(ys,old)[0],info['ari_against_original_shared'])
            counts=np.zeros((k,k),int);np.add.at(counts,(old,ys),1)
            assert len(old)-counts[linear_sum_assignment(-counts)].sum()==int(info['aligned_changed'])
    for r in loaded['representation_comparisons']:
        ar=ari(labels[r['method'],r['k'],'raw'],labels[r['method'],r['k'],'sqrt'])[0]
        dist(ar,r['ari'])
        arid[scenario,r['method'],r['k']]=ar
print('150 grid partitions checked via 50 PAM refits, 50 fresh average-linkage cuts, and 50 centroid/SSE reconstructions. Checked 75 between-scale scores, 90 source comparisons, and stability and stress summaries of 6,000 and 1,200 archived scores.')
assert sum(int(row['aligned_changed'])>0 for row in sources.values())==23
assert round(min(float(r['ari_against_original_shared']) for r in sources.values()),3)==.559
assert round(max(z for (s,_,_),z in arid.items() if s.startswith('pooled')),3)==.367
print('Source sensitivity,',sum(int(row['aligned_changed'])>0 for row in sources.values()), 'changes.')
# Holdouts via independent medoid search
medoids=record('leave_one_state_out_medoids')
hold_rows=csv_result('comparison/leave_one_state_out_assignments')
assert len(medoids)==24 and len(hold_rows)==346
x,dm=distances(comp_order)
summary=csv_result('comparison/leave_one_state_out_summary')
for st in sorted(set(g['state'])):
    train=[i for i,s in enumerate(comp_order) if s.split('|')[0]!=st]
    test=[i for i,s in enumerate(comp_order) if s.split('|')[0]==st]
    both=[]
    for sc,D in dm.items():
        m=np.array(train)[pam(D[np.ix_(train,train)],3)]
        med=sorted([r for r in medoids if r['held_out_state']==st and r['representation']==sc],key=lambda r:r['cluster'])
        ordered=[comp_order.index(r['training_medoid_id']) for r in med]
        assert sorted(m)==sorted(ordered)
        records={r['contest_id']:r for r in hold_rows if r['held_out_state']==st and r['representation']==sc}
        pred=D[np.ix_(test,ordered)]
        Y=pred.argmin(axis=1)
        both.append(Y)
        for i,j in enumerate(test):
            r=records[comp_order[j]]
            assert int(r['assigned_cluster'])==Y[i]
            dist(np.sort(pred[i])[:2],[r['nearest_distance'],r['second_distance']])
    for r in summary:
        if r['held_out_state']==st:dist(ari(*both)[0],r['raw_vs_sqrt_transfer_ari'])
    print('Three-state medoid transfer to',st,round(ari(*both)[0],6))
# Dataset reporting rule
for tag,z in record('protocol_applications').items():
    test=z['assessment'];ref=z['calibration']['statistics']
    assert len(ref)==199
    keys=z['contest_ids']
    x,dm=distances(keys)
    fits={};stable=[]
    for sc,D in dm.items():
        candidates=[]
        for k in [2,3,4]:
            labels=D[pam(D,k)].argmin(axis=0)
            candidates.append((silhouette(dm['sqrt'],labels),k,labels))
        best=max(candidates,key=lambda c:(c[0],-c[1]))
        fits[sc]=best
        record_sc=test['representation_selections'][sc]
        assert record_sc['k']==best[1] and ari(best[2],record_sc['labels'])[0]==1
        dist(best[0],record_sc['score'])
        v_st=test['stability'][sc]
        assert len(v_st['aris'])==20
        dist(np.median(v_st['aris']),v_st['median_ari'])
        stable.append(v_st['median_ari'])
    stat=max(x[0] for x in fits.values());agreement=ari(fits['raw'][2],fits['sqrt'][2])[0]
    tail=(1+sum(q>=stat for q in ref))/200
    dist([stat,tail,agreement],[test['search_statistic'],test['reference_tail_probability'],test['cross_representation_ari']])
    assert tail==1. and not test['decisions']['joint_protocol'] and test['status']=='no_supported_grouping'
print('Refitted 42 reporting candidates over seven datasets. Each empirical maximum was below the 199 archived reference maxima or equal to them. Labels withheld in all seven.')
for N in [48,120]:
    folder='toolkit/results/extended_validation_n'+str(N)+'/'
    rep=csvrows(read(folder+'benchmark_runs.csv'))
    abl=csvrows(read(folder+'ablation_runs.csv'))
    rows=[r for r in rep if r['rule']=='joint_protocol']
    assert len(rep)==7200 and len(rows)==1800 and len(abl)==7200
    count=Counter((r['case'],r['repeat']) for r in rows);assert len(count)==1800
    settings=Counter(r['case'] for r in rows);assert set(settings.values())=={200}
    abls={(r['case'],r['repeat']):r for r in abl if r['rule']=='joint'}
    outcomes={k:0 for k in settings}
    for r in rows:
        checkrow=abls[r['case'],r['repeat']]
        ref=float(r['reference_tail_probability'])<=.05
        agree=float(r['cross_representation_ari'])>=.8
        stable=min(float(r[x]) for x in ['raw_stability','sqrt_stability'])>=.8
        assert ref==(checkrow['reference_supported']=='True')
        assert agree==(checkrow['agreement_pass']=='True')
        assert stable==(checkrow['both_stabilities_pass']=='True')
        assert (ref and agree and stable)==(r['retained']=='True')==(checkrow['support']=='True')
        outcomes[r['case']]+=int(ref and agree and stable)
    for r in csvrows(read(folder+'benchmark_summary_with_intervals.csv')):
        if r['rule']=='joint_protocol':assert outcomes[r['case']]==int(r['retained'])
    print('Verified 1,800 simulated reporting decisions, n =',N,outcomes)
print('All independent numerical review checks passed. This review evaluates archived stochastic arrays and simulation outcomes without rerunning those random processes.')

