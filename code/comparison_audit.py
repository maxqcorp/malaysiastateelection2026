"""Check archived comparison outputs independently of the fitting programs.
Run from the supplement root with Python. Reads data/ and results/ only.
Validates archived labels, distances, selected summaries and raw result arrays.
Does not regenerate the original random draws or prove global k-means optimality.
"""
from pathlib import Path
from itertools import permutations
from collections import Counter
import os
import json
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score,adjusted_rand_score
from threadpoolctl import threadpool_limits

base=next(p for p in [Path.cwd(),Path(__file__).resolve().parent.parent,Path(__file__).resolve().parent/'pack'] if (p/'data/candidates.csv').is_file())
directory=base/'results'/'comparison'
def audit(ok,*message):
    if not ok: raise AssertionError(message)
def check(a,b,*message):
    if not np.allclose(a,b,rtol=1e-9,atol=1e-10): raise AssertionError((*message,str(a)[:100],str(b)[:100]))
def obj(f):return json.loads((directory/(f+'.json')).read_text())
def csv(f):return pd.read_csv(directory/(f+'.csv'),float_precision='round_trip')
def freqs(x):return {str(i):n for i,n in Counter(x).items()}
def unpack():
    b=pd.read_csv(base/'data/candidates.csv').query("status=='Contested'").copy()
    b['seat']=b.state+'|2026|'+b.code
    g=b.groupby('seat',sort=False)
    num=g.size(); data=[]
    for seat,rows in g:
        v=sorted(map(int,rows.votes),reverse=True)
        data.append(np.array(v+[0]*(5-len(v)))/sum(v))
    return pd.DataFrame(data,index=num.index),num,g.state.first()

def verify_pam(mat,medoids):
    # A complete one-swap check at the archived medoids.
    dist=cdist(mat,mat); medoids=np.asarray(medoids)
    d=dist[:,medoids]
    cost=d.min(axis=1).sum()
    for j in range(len(medoids)):
        other=np.delete(d,j,1).min(axis=1)
        swap=np.minimum(dist,other[:,None]).sum(axis=0)
        audit(swap.min()>=cost-1e-9,'improving one-medoid swap',cost,swap.min())
    return d.argmin(axis=1),cost

def fit_grid(name,raw,num,also_csv):
    record=obj(name)
    audit(len(record['configurations'])==30 and len(record['representation_comparisons'])==15,name,'grid')
    audit(record['metadata']['n_profiles']==len(raw),name,'profile count')
    all_labels={}
    if also_csv:
        stem=name.replace('_comparison','')
        output=csv(stem+'_metrics').set_index('configuration')
        runs=csv(stem+'_resampling_runs')
        audit(len(output)==30 and len(runs)==3000,name,'summary counts')
    for spec in record['configurations']:
        cid=spec['id']; k=spec['k']; y=np.array(spec['labels']); mode=spec['method']
        audit(len(y)==len(raw) and set(y)==set(range(k)),name,cid,'labels')
        d=spec['diagnostics']; side=spec['representation']; geom=raw.to_numpy()
        if side=='sqrt':geom=np.sqrt(geom)
        if mode=='kmeans':
            centers=np.array([geom[y==j].mean(axis=0) for j in range(k)])
            errs=cdist(geom,centers,'sqeuclidean')
            check(errs.argmin(1),y,name,cid,'nearest centroid')
            check(errs.min(1).sum(),d['sse'],name,cid,'squared error')
        elif mode=='pam':
            mapping=d['cluster_to_medoid_index_0_based']
            order=[mapping[str(j)] for j in range(k)]
            audit(sorted(order)==sorted(d['medoid_indices']),cid,'medoid IDs')
            nearest,cost=verify_pam(geom,order)
            check(nearest,y,name,cid,'nearest medoid')
            check(cost,d['cost'],name,cid,'medoid cost')
        else:
            audit(mode=='average_linkage',name,mode)
            fresh=cut_tree(linkage(geom,method='average'),n_clusters=k).ravel()
            check(adjusted_rand_score(fresh,y),1,name,cid,'average linkage')
        audit(d['cluster_sizes']==freqs(y),cid,'counts')
        checks={'native_silhouette':silhouette_score(geom,y),'hellinger_silhouette':silhouette_score(np.sqrt(raw.to_numpy()),y),'candidate_count_ari':adjusted_rand_score(num.loc[raw.index],y)}
        for key,val in checks.items():check(spec[key],val,name,cid,key)
        if also_csv:
            line=output.loc[cid]
            audit(json.loads(line.cluster_sizes)==freqs(y) and line.representation==side and line.method==mode and line.k==k,cid,'summary fields')
            for key,val in checks.items():check(line[key],val,name,cid,key)
            a=spec['stability']; b=spec['stress']; small=runs[runs.configuration==cid].sort_values('repeat')
            audit(len(small)==100 and small.repeat.tolist()==list(range(100)) and len(b['aris'])==20,cid,'repeat counts')
            check(small.n,136 if len(raw)==173 else 42,name,cid,'subsample size')
            check(a['reference_aris'],small.ari,name,cid,'individual resamples')
            stat=np.quantile(small.ari,[.025,.5,.975])
            check(stat,[line.resample_ari_q025,line.resample_ari_median,line.resample_ari_q975],name,cid,'resampling distribution')
            check(stat,[a['reference_ari_q025'],a['reference_ari_median'],a['reference_ari_q975']],name,cid,'JSON resampling distribution')
            check([np.median(b['aris']),min(b['aris'])],[line.stress_ari_median,line.stress_ari_min],name,cid,'stress distribution')
        all_labels[cid]=pd.Series(y,index=raw.index)
    reps=record['representation_comparisons']
    for row in reps:
        key=row['method']+'__k'+str(row['k'])
        z=adjusted_rand_score(all_labels['raw__'+key],all_labels['sqrt__'+key])
        check(row['ari'],z,name,key,'cross-scale ARI')
    if also_csv:
        c=csv(stem+'_representation_comparisons').set_index(['method','k'])
        for row in reps: check(c.loc[(row['method'],row['k']),'ari'],row['ari'],name,'cross-scale summary')
    print(f'{name}: 30 partitions and 15 cross-scale agreements verified.')
    return all_labels

def sensitivity(raw,num,all_labels):
    tests=csv('source_sensitivity_summary')
    audit(len(tests)==90,'sensitivity rows')
    for scenario,t in tests.groupby('scenario'):
        data=raw.copy()
        if scenario=='exclude_melaka_n02': data=data.drop('Melaka|2026|N02')
        elif scenario=='exclude_both_flagged':data=data.drop(['Melaka|2026|N02','Johor|2026|N16'])
        elif scenario=='prior_input_melaka_n02':
            # Historical count variant intentionally retained only for the sensitivity comparison.
            counts=np.array([10079,1464],float)
            data.loc['Melaka|2026|N02']=[*list(counts/counts.sum()),0.,0.,0.]
        else:raise AssertionError('unknown scenario')
        comp=fit_grid('source_sensitivity_'+scenario,data,num,False)
        for row in t.itertuples(index=False):
            audit(row.n==len(data),row.configuration,'sample size')
            old=all_labels[row.configuration].loc[data.index].values
            new=comp[row.configuration].values
            check(row.ari_against_original_shared,adjusted_rand_score(old,new),scenario,row.configuration,'shared ARI')
            orders=np.array(list(permutations(range(len(set(old))))))
            errors=orders[:,new]!=old
            dist=errors.sum(axis=1);opt=dist.min()
            audit(row.aligned_changed==opt,scenario,row.configuration,'number changed')
            changed=set(json.loads(row.changed_contest_ids))
            audit(any(set(data.index[s])==changed for s in errors[dist==opt]),scenario,row.configuration,'specific changes')
    print('All 90 sensitivity rows verified by exhaustive relabeling.')

def holdout(raw,num,state,pooled):
    members=csv('pooled_memberships')
    audit(len(members)==len(raw)*30,'pooled membership count')
    for cid,labels in pooled.items():
        tab=members[members.configuration==cid].set_index('contest_id').loc[raw.index]
        check(tab.cluster,labels,cid,'member labels')
        check(tab.candidate_count,num,cid,'member candidate counts')
        audit((tab.state==state).all(),cid,'member states')
    records=csv('leave_one_state_out_assignments')
    sums=csv('leave_one_state_out_summary').set_index(['held_out_state','representation'])
    med=pd.DataFrame(obj('leave_one_state_out_medoids'))
    audit(len(records)==346 and len(sums)==8 and len(med)==24,'holdout row counts')
    for area in state.unique():
        test=raw.index[state==area]; train=raw.index[state!=area]
        out=[]
        for transform in ['raw','sqrt']:
            line=sums.loc[(area,transform)]
            audit((line.training_n,line.test_n,line.held_state_in_training)==(len(train),len(test),False),area,'split')
            pv=records[(records.held_out_state==area)&(records.representation==transform)].set_index('contest_id').loc[test]
            for s in pv.training_contest_ids.unique(): audit(sorted(json.loads(s))==sorted(train),area,'training ids')
            centers=med[(med.held_out_state==area)&(med.representation==transform)].set_index('cluster').loc[[0,1,2]]
            ids=centers.training_medoid_id
            audit(set(ids)<=set(train),area,'medoid membership')
            check(raw.loc[ids],np.stack(centers.ranked_shares),area,'medoid shares')
            x=raw if transform=='raw' else np.sqrt(raw)
            verify_pam(x.loc[train],train.get_indexer(ids))
            mat=cdist(x.loc[test],x.loc[ids]);nearest=mat.argmin(axis=1)
            a,b=np.sort(mat,axis=1).T[:2]
            check(np.stack([nearest,a,b,b-a]),np.stack([pv.assigned_cluster,pv.nearest_distance,pv.second_distance,pv.distance_gap]),area,transform,'assignments')
            check([np.median(a),np.median(b-a)],[line.nearest_distance_median,line.distance_gap_median],area,'summary distances')
            check(adjusted_rand_score(nearest,pooled[transform+'__pam__k3'].loc[test]),line.held_vs_pooled_k3_ari,area,'pooled agreement')
            audit(json.loads(line.assignment_counts)==freqs(nearest),area,'counts')
            out.append(nearest)
        check(sums.loc[area].raw_vs_sqrt_transfer_ari,adjusted_rand_score(*out),area,'held agreement')
    print('All 5,190 pooled labels, 24 training medoids and 346 out-of-state assignments verified.')

def screens(raw,num,state):
    summ=csv('protocol_applications_summary').set_index('case')
    tests=obj('protocol_applications')
    audit(len(summ)==7 and len(tests)==7,'protocol size')
    for case,sub in tests.items():
        ids=sub['contest_ids']; line=summ.loc[case]; cal=sub['calibration']; cert=sub['assessment']
        if case.startswith('state_'): group=raw.index[state==case[6:].replace('_',' ')]
        elif case=='pooled173':group=raw.index
        elif case=='pooled_without_melaka_n02_172':group=raw.drop('Melaka|2026|N02').index
        elif case=='pooled_without_both_flagged_171':group=raw.drop(['Melaka|2026|N02','Johor|2026|N16']).index
        else:raise AssertionError(case)
        audit(set(group)==set(ids) and len(group)==len(ids)==line.n==sub['n'],case,'protocol membership')
        check(num.loc[ids],cal['candidate_counts'],case,'reference supports')
        audit(freqs(num.loc[ids])==sub['candidate_count_histogram'],case,'histogram')
        parts=cert['representation_selections']; a=[];scores=[]; stability=[]
        for rep in ['raw','sqrt']:
            winner=parts[rep]; y=winner['labels']
            audit(winner['k']==len(set(y)) and winner['k'] in cal['ks'],case,'screening group count')
            val=silhouette_score(np.sqrt(raw.loc[ids].to_numpy()),y)
            check(val,winner['score'],case,'screen silhouette')
            scores.append(val)
            a.append(y)
            runs=cert['stability'][rep]['aris']
            audit(len(runs)==20,case,'n stability')
            med=np.median(runs)
            check([cert['stability'][rep]['median_ari'],line[rep+'_stability']],med,case,'stability')
            stability.append(med)
        z=adjusted_rand_score(*a)
        check([cert['cross_representation_ari'],line.cross_representation_ari],z,case,'reference agreement')
        best=max(scores); which=['raw','sqrt'][int(np.argmax(scores))]
        check(best,cert['search_statistic'],case,'selected score')
        audit(which==cert['selected_representation']==line.selected_representation and parts[which]['k']==cert['selected_k']==line.selected_k,case,'winning specification')
        check(parts[which]['labels'],cert['selected_labels'],case,'winning memberships')
        refs=np.asarray(cal['statistics'])
        audit(len(refs)==cert['reference_replicates']==line.reference_replicates==199,case,'calibration length')
        prob=(1+sum(refs>=best))/(1+len(refs))
        check([cert['reference_tail_probability'],line.reference_tail_probability],prob,case,'reference tail')
        t=cert['thresholds']
        passed=[bool(best>=t['score']),bool(min(stability)>=t['stability']),bool(prob<=t['alpha'])]
        for field,yes in zip(['score_screen','stability_screen','reference_screen'],passed):
            audit(line[field]==cert['decisions'][field]==yes,case,'screen status')
        ok=all(passed[1:]) and z>=t['agreement']  # The score-only comparator is separate.
        audit(ok==cert['decisions']['joint_protocol']==line.joint_supported and line.status==cert['status'],case,'joint outcome')
    print('Seven screening outcomes checked against selected partitions, 280 archived stability scores and 1,393 reference statistics.')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        raw,num,state=unpack()
        pooled=fit_grid('pooled_four_state_comparison',raw,num,True)
        fit_grid('sarawak_comparison',raw.loc[state=='Sarawak'],num,True)
        print('Resampling and stress summaries verified from 6,000 and 1,200 archived results, respectively.')
        sensitivity(raw,num,pooled)
        holdout(raw,num,state,pooled)
        screens(raw,num,state)
        print('All comparison checks passed. Random draws were checked from saved arrays, not regenerated in this audit.')
