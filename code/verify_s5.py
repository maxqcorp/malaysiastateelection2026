"""Recreate Table S5 and test its 2026 cases. Python 3.9+; no external packages.
Run python code/verify_s5.py to check the stored table, or add --write to export.
The source ledger is an independent transcription. See S5_SOURCE_NOTES.md.
"""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations, permutations
from math import comb, dist, fsum, isclose, sqrt
from pathlib import Path
from statistics import pstdev

CASES = ['BUKIT BATU','SIMPANG JERAM','STULANG','PERLING','JEMENTAH','REPAH',
         'SRI TANJUNG','TANJUNG BIDARA','GEDONG','SIMANGGANG','PELAGUS',
         'TANJONG BATU','KOTA SENTOSA']
UNOPPOSED = {3,4,5,6,7,8,15,16,24,25,26,27,28,29,33,35,36,37,41,42,43,45,56,
             57,62,63,71,72,82}
def check(condition, *message):
    if not condition:
        raise ValueError(message)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def verify_sources(root, ledger):
    grouped=defaultdict(list)
    for r in read(root/'data/candidates.csv'):
        grouped['|'.join(r[k] for k in ('state','year','code'))].append(r)
    source=read(ledger)
    check(len(grouped)==len(source)==202 and set(grouped)=={r['seat'] for r in source},'seat list')
    seats={}
    for r in source:
        key=r['seat']
        ballot=grouped[key]
        name=ballot[0]['name']
        check(name.replace(chr(96),"'")==r['source_name'].replace(chr(96),"'"),key,'name')
        check(all(s['name']==name for s in ballot),key,'ballot names')
        if r['record'].startswith('SPR'):
            check(key in {f'Sarawak|2026|N{i:02d}' for i in UNOPPOSED}, key,'nomination')
            check(len(ballot)==1 and ballot[0]['status']=='Uncontested'
                  and ballot[0]['party']==r['party_order']=='GPS' and not ballot[0]['votes']
                  and not r['valid'] and not r['lead_votes'] and not r['votes_descending'],key,'unopposed')
            continue
        v=sorted(((int(b['votes']),b['party']) for b in ballot),reverse=True)
        votes=[x[0] for x in v]
        labels=[x[1] for x in v]
        check(all(b['registered']==r['electors_polled_areas'] and b['status']=='Contested' for b in ballot),key,'electorate')
        check('|'.join(map(str,votes))==r['votes_descending'] and '|'.join(labels)==r['party_order'],key,'ballot')
        n=sum(votes)
        delta=votes[0]-votes[1]
        m=len(votes)
        check(n==int(r['valid']) and int(r['lead_votes'])==delta,key,'valid/margin')
        seats[key]=dict(name=name,m=m,votes=n,winner=100*votes[0]/n,gap=100*delta/n,
                        minor=100*sum(votes[2:])/n,close=int(20*delta<n),below=int(2*votes[0]<n),
                        raw_votes=votes,labels=labels,p=[t/n for t in votes]+[0.]*(5-m))
    check(set(grouped)-set(seats)=={f'Sarawak|2026|N{i:02d}' for i in UNOPPOSED},'all unopposed seats')
    check(len(seats)==173 and sum(v['m'] for v in seats.values())==493,'contests/candidates')
    check(sum(v['votes'] for v in seats.values())==3732976,'valid votes')
    check(Counter(v['m'] for v in seats.values())=={2:65,3:74,4:29,5:5},'field counts')
    print('Source check passed for 173 polled seats, 493 candidate labels and votes, 29 unopposed GPS returns.')
    return grouped,seats

def recompute_scores(rows,distance,ids,anchor):
    # Direct silhouette and explicit enumeration of 3! assignments on every pair.
    check([int(row['seed']) for row in rows]==list(range(50)),'seed identifiers')
    runs=[[int(row[key]) for key in ids] for row in rows]
    sil=[[] for _ in ids]
    for y in runs:
        groups=[[j for j,c in enumerate(y) if c==k] for k in range(3)]
        for j,c in enumerate(y):
            same=groups[c]
            a=fsum(distance[j][k] for k in same)/(len(same)-1) if len(same)>1 else 0.
            b=min(fsum(distance[j][k] for k in gs)/len(gs) for t,gs in enumerate(groups) if c!=t)
            sil[j].append((b-a)/max(a,b) if len(same)>1 else 0.)
    agree=[0]*len(ids)
    maxscores=[0]*len(runs)
    aligned=[runs[anchor]]
    for i,j in combinations(range(len(runs)),2):
        left,right=runs[i],runs[j]
        mat=Counter(zip(left,right))
        trials=sorted((sum(mat[(mapping[h],h)] for h in range(3)),mapping) for mapping in permutations(range(3)))
        check(trials[-1][0]>trials[-2][0],'unexpected non-unique alignment',i,j)
        score,perm=trials[-1]
        maxscores[i]+=score
        maxscores[j]+=score
        if anchor==i:aligned.append([perm[v] for v in right])
        if anchor==j:aligned.append([perm.index(v) for v in left])
        for k,(a,b) in enumerate(zip(left,right)):
            agree[k]+=int(a==perm[b])
    check(maxscores[anchor]==max(maxscores) and len(aligned)==50,'reference')
    consensus=[max(range(3),key=col.count) for col in zip(*aligned)]
    score=[max(0.,fsum(vec)/len(vec)-pstdev(vec))*agree[i]/comb(50,2) for i,vec in enumerate(sil)]
    return dict(zip(ids,score)),dict(zip(ids,consensus))

def compare_profiles(root,seats):
    ids=sorted(seats)
    inputs=root/'results'
    table=[v for v in read(inputs/'profiles.csv') if v['sample']=='current']
    base={v['seat']:v for v in table}
    check(len(table)==len(base)==173 and set(base)==set(ids),'profile list')
    for k,seat in seats.items():
        for measure in ('m','votes','winner','gap','minor','close','below'):
            check(isclose(float(base[k][measure]),seat[measure],rel_tol=0,abs_tol=1e-10),k,measure)
    differences=defaultdict(dict)
    scores={}
    labels={}
    for key in ['raw','root','gap']:
        x=[seats[k]['p'] for k in ids]
        if key=='root':x=[[sqrt(v) for v in t] for t in x]
        if key=='gap':x=[[seats[k]['gap']] for k in ids]
        d=[[dist(a,b) for b in x] for a in x]
        for i,k in enumerate(ids):
            best=sorted((v,ids[j]) for j,v in enumerate(d[i]) if i!=j)
            check(best[1][0]-best[0][0]>1e-12,'tied neighbour',key,k)
            differences[key][k]=best[0][1]
        if key=='gap':continue
        scores[key],labels[key]=recompute_scores(read(inputs/('current_'+key+'_runs.csv')),d,ids,9 if key=='raw' else 43)
        for k in ids:
            check(abs(scores[key][k]-float(base[k][key+'_score']))<1e-10,k,key,'confidence')
            check(labels[key][k]==int(base[k][key]),k,key,'consensus')
    switch=[k for k in ids if differences['raw'][k]!=differences['root'][k]]
    check(len(switch)==48 and sum(seats[k]['m']==2 for k in switch)==1,'nearest changes')
    bukit='Johor|2026|N51'
    matched=[seats[differences[key][bukit]]['name'] for key in ('gap','raw','root')]
    check(matched==['SIMPANG JERAM','STULANG','SRI TANJUNG'],'Bukit Batu matches')
    check(min(ids,key=lambda k:seats[k]['gap'])==bukit,'closest gap')
    confidence={k:min(scores['raw'][k],scores['root'][k]) for k in ids}
    order=sorted(ids,key=lambda k:(-confidence[k],k))
    for i,k in enumerate(order):
        check(int(base[k]['rank'])==i+1 and abs(confidence[k]-float(base[k]['confidence']))<1e-10,k,'rank')
        seats[k]['rank']=i+1
    print('Recalculated all 173 ranks and both consensus partitions from 100 saved K-means runs.')
    print('Bukit Batu nearest by margin, raw shares and square-root shares:',', '.join(matched))
    return order,labels

def ari(subset,labels):
    def together(items):return sum(comb(v,2) for v in Counter(items).values())
    a,b=([labels[key][k] for k in subset] for key in ('raw','root'))
    same_a,same_b,both=together(a),together(b),together(zip(a,b))
    expected=same_a*same_b/comb(len(subset),2)
    return (both-expected)/((same_a+same_b)/2-expected)

def quota(order,seats,n):
    group=defaultdict(list)
    for key in order:group[seats[key]['m']].append(key)
    size={m:len(v)*n//len(seats) for m,v in group.items()}
    order_by_remainder=sorted(size,key=lambda m:(-(len(group[m])*n%len(seats)),m))
    for m in order_by_remainder[:n-sum(size.values())]:size[m]+=1
    return {k for m,block in group.items() for k in block[:size[m]]}

def check_selection(root,seats,order,labels):
    stored=[r for r in read(root/'results/selected.csv') if r['sample']=='current']
    expected={(173,'all'):(65,10,9,.328),(43,'all'):(31,3,0,.821),(43,'m'):(16,1,2,.630),
              (87,'all'):(49,5,3,.468),(87,'m'):(33,7,5,.523),(130,'all'):(59,7,6,.382),(130,'m'):(49,9,8,.317)}
    selections={}
    for (n,rule),goal in expected.items():
        keep=set(order[:n]) if rule=='all' else quota(order,seats,n)
        published=[r['seat'] for r in stored if int(r['n'])==n and r['strategy']==rule]
        check(len(published)==len(keep)==n and keep==set(published),n,rule,'membership')
        obs=(sum(seats[k]['m']==2 for k in keep),sum(seats[k]['close'] for k in keep),
             sum(seats[k]['below'] for k in keep),round(ari(keep,labels),3))
        check(obs==goal,n,rule,obs,goal)
        selections[(n,rule)]=keep
        print('Size',n,rule,'two, close, below half, ARI:',obs)
    def close(keys):return {seats[k]['name'] for k in keys if seats[k]['close']}
    check(close(selections[43,'all'])=={'REPAH','PELAGUS','TANJONG BATU'},'three global close seats')
    check(close(selections[43,'m'])=={'SIMPANG JERAM'},'one quota close seat')
    first,second=selections[87,'all'],selections[87,'m']
    check(len(first&second)==71 and close(second-first)=={'JEMENTAH','SIMANGGANG'}
          and not close(first-second),'87-seat turnover')
    print('87-seat comparison: 71 overlap and 16 replacements. Jementah and Simanggang are the two additional close races.')
    return selections

def export(grouped,seats,selections):
    out=[['state','code','constituency','status','candidate_count','winner','winner_votes',
        'runner_up','runner_up_votes','valid_votes','lead_votes','lead_pp','winner_pct','other_votes',
        'other_pct','confidence_rank','global_43','count_43','global_87','count_87']]
    keys={r[0]['name']:k for k,r in grouped.items() if r[0]['name'] in CASES}
    check(len(keys)==13,'named seats')
    for name in CASES:
        k=keys[name]
        row=grouped[k][0]
        values=[row['state'],row['code'],name.title(),row['status'],len(grouped[k])]
        if k not in seats:
            check(name=='GEDONG','expected unopposed')
            values+=[row['party']]+['NA']*14
        else:
            s=seats[k]
            votes=s['raw_votes']
            values+=[s['labels'][0],votes[0],s['labels'][1],votes[1],s['votes'],votes[0]-votes[1],
                     f"{s['gap']:.2f}",f"{s['winner']:.2f}",sum(votes[2:]),f"{s['minor']:.2f}",s['rank']]
            for n in (43,87):
                for rule in ('all','m'):values.append('Yes' if k in selections[n,rule] else 'No')
        check(len(values)==len(out[0]),name,'column count')
        out.append([str(v) for v in values])
    return out

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    args.add_argument('--ledger',type=Path)
    args.add_argument('--output',type=Path)
    args.add_argument('--write',action='store_true')
    a=args.parse_args()
    ledger=a.ledger or a.root/'data/v8_source_ledger.csv'
    dest=a.output or a.root/'tables/Table_S5.csv'
    grouped,seats=verify_sources(a.root,ledger)
    order,labels=compare_profiles(a.root,seats)
    selection=check_selection(a.root,seats,order,labels)
    rows=export(grouped,seats,selection)
    if a.write:
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('w',encoding='utf-8-sig',newline='') as out: csv.writer(out).writerows(rows)
    with dest.open('r',encoding='utf-8-sig',newline='') as f:
        check(list(csv.reader(f))==rows,'S5 does not match regenerated cells')
    print('Table S5 verified. 13 constituencies, 20 columns including identifiers and four memberships.')

