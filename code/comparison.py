"""Reproduce fixed-k, resampled, transferred and screened groupings from vote counts."""
from pathlib import Path
import sys, csv, json, itertools
from collections import Counter
import numpy as np
import pandas as pd
from analysis import load,matrix
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'/'comparison'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(BASE/'toolkit'/'src'))
from electoral_profiles import adjusted_rand_index, compare_profiles, fit_profiles, validate_ranked_shares, __version__
from electoral_profiles.benchmark import calibrate_reference, evaluate_protocol
SETTINGS = {
    'reference_date': '2026-12-23', 'seed': 20261120,
    'representations': ['raw', 'sqrt'], 'methods': ['kmeans', 'pam', 'average_linkage'],
    'ks': [2, 3, 4, 5, 6], 'full_fit_n_init': 30, 'resample_n_init': 5,
    'resamples': 100, 'subsample_fraction': .8,
    'stress_replicates': 20, 'stress_total_variation_bound': .01,
    'illustrative_k': 3, 'transfer_dimension': 7,
    'transfer_assignment': 'nearest fixed medoid; Euclidean distance in raw or square-root coordinates; argmin tie rule',
    'transfer_old_models': 'unchanged saved three-state k3 PAM; no refit',
    'leave_one_state_out': 'all four states; train only other three, k3 PAM raw/sqrt, no held-state tuning',
    'gate': {'method': 'pam', 'ks': [2, 3, 4], 'reference_replicates': 199,
             'stability_resamples': 20, 'alpha': .05, 'agreement_threshold': .8,
             'stability_threshold': .8, 'score_threshold': .35, 'n_init': 10,
             'support_domain': [2, 5], 'reference': 'count-preserving symmetric Dirichlet(2)',
             'interpretation': 'DATASET-level conditional reference support, not per-area classification accuracy'},
    'protocol_case_order': ['state_Johor', 'state_Negeri_Sembilan', 'state_Melaka', 'state_Sarawak',
                            'pooled173', 'pooled_without_melaka_n02_172', 'pooled_without_both_flagged_171'],
    'gate_evaluation_seed_start': 20261223, 'gate_calibration_seed_start': 20262223,
    'source_alternative': {'Melaka|2026|N02': [10079, 1464]},
    'source_sensitivity': ['exclude_melaka_n02', 'exclude_both_flagged', 'prior_input_melaka_n02'],
    'continuous_descriptions': ['winner_share', 'runner_up_share', 'top_two_gap', 'tail_beyond_two', 'effective_candidates', 'concentration'],
    'descriptive_cutpoints': {'close_gap_strictly_below': .05, 'winner_share_at_least': .75},
    'weighted_summaries': ['one contested seat one unit', 'equal weighting of four state means', 'valid-candidate-vote weighting'],
    'no_population_inference': True, 'no_political_ground_truth': True,
}

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def write_csv(path, rows):
    if not rows:
        return
    headers = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v for k,v in row.items()})

def distances(x,medoids,rep):
    transform = np.sqrt if rep=='sqrt' else lambda p:p
    return np.linalg.norm(transform(x)[:,None,:]-transform(medoids)[None,:,:],axis=2)

def perturb_shares(shares, rng, epsilon=.01):
    """Blend within each observed support; total-variation change is <= epsilon."""
    altered=np.zeros_like(shares)
    for i,p in enumerate(shares):
        support=p>0
        q=rng.dirichlet(np.ones(int(support.sum())))
        values=(1-epsilon)*p[support]+epsilon*q
        altered[i,:len(values)]=np.sort(values)[::-1]
    tv=.5*np.sum(np.abs(altered-shares),axis=1)
    if np.any(tv>epsilon+1e-12) or not np.allclose(altered.sum(axis=1),1):
        raise RuntimeError("Composition stress exceeded its declared bound")
    return altered,tv
def subset_samples(states):
    rng=np.random.default_rng(SETTINGS['seed'])
    samples=[]
    for _ in range(SETTINGS['resamples']):
        chosen=[]
        for state in np.unique(states):
            ids=np.flatnonzero(states==state)
            chosen.extend(rng.choice(ids,max(1,int(np.floor(.8*len(ids)))),replace=False).tolist())
        samples.append(np.array(sorted(chosen),int))
    return samples

def compare(name,x,counts,states):
    result=compare_profiles(x,ks=SETTINGS['ks'],methods=SETTINGS['methods'],
        representations=SETTINGS['representations'],seed=SETTINGS['seed'],n_init=30,
        candidate_counts=counts,states=states,resamples=0)
    samples=subset_samples(states);runs=[]
    rng=np.random.default_rng(SETTINGS['seed']+77)
    stressed=[perturb_shares(x,rng,.01)[0] for _ in range(20)]
    for cfg in result['configurations']:
        full=np.asarray(cfg['labels']);values=[];stress=[]
        for b,ids in enumerate(samples):
            fit=fit_profiles(x[ids],method=cfg['method'],representation=cfg['representation'],k=cfg['k'],
                             seed=SETTINGS['seed']+b+1,n_init=5)
            value=adjusted_rand_index(full[ids],fit.labels);values.append(value)
            runs.append({'configuration':cfg['id'],'repeat':b,'n':len(ids),'ari':value})
        for b,altered in enumerate(stressed):
            fit=fit_profiles(altered,method=cfg['method'],representation=cfg['representation'],k=cfg['k'],
                             seed=SETTINGS['seed']+b+200,n_init=5)
            stress.append(adjusted_rand_index(full,fit.labels))
        cfg['stability']={'requested':100,'completed':100,'skipped':0,
            'reference_ari_median':float(np.median(values)), 'reference_ari_q025':float(np.quantile(values,.025)),
            'reference_ari_q975':float(np.quantile(values,.975)),'reference_aris':values,
            'interpretation':'analytic reproducibility under paired state-stratified80%subsampling, not population confidence'}
        cfg['stress']={'replicates':20,'total_variation_bound':.01,'ari_median':float(np.median(stress)),
                       'ari_min':float(min(stress)),'aris':stress,'interpretation':'bounded compositional scenario, not source-error probability'}
        print('Completed',name,cfg['id'],flush=True)
    result['metadata'].update({'resamples':100,'resample_n_init':5,'stress_replicates':20,
                               'exploratory_refit':True,'source_provisional':True})
    write_json(OUT/f'{name}_comparison.json',result)
    metrics=[{'configuration':c['id'],'representation':c['representation'],'method':c['method'],'k':c['k'],
              'native_silhouette':c['native_silhouette'],'hellinger_silhouette':c['hellinger_silhouette'],
              'candidate_count_ari':c['candidate_count_ari'],'resample_ari_median':c['stability']['reference_ari_median'],
              'resample_ari_q025':c['stability']['reference_ari_q025'],'resample_ari_q975':c['stability']['reference_ari_q975'],
              'stress_ari_median':c['stress']['ari_median'],'stress_ari_min':c['stress']['ari_min'],
              'cluster_sizes':c['diagnostics']['cluster_sizes']} for c in result['configurations']]
    write_csv(OUT/f'{name}_metrics.csv',metrics)
    write_csv(OUT/f'{name}_resampling_runs.csv',runs)
    write_csv(OUT/f'{name}_representation_comparisons.csv',result['representation_comparisons'])
    return result

def loso(contests,x,counts,states,pooled):
    summaries=[];assignments=[];prototypes=[]
    for state in sorted(set(states)):
        train=np.flatnonzero(states!=state);test=np.flatnonzero(states==state);labels={}
        for rep in SETTINGS['representations']:
            fit=fit_profiles(x[train],method='pam',representation=rep,k=3,seed=SETTINGS['seed'],n_init=30)
            mapping=fit.diagnostics['cluster_to_medoid_index_0_based']
            medoidindices=[train[int(mapping[str(c)] if str(c) in mapping else mapping[c])] for c in range(3)]
            medoids=x[medoidindices]
            trainlab=np.argmin(distances(x[train],medoids,rep),axis=1)
            assert np.array_equal(trainlab,fit.labels)
            d=distances(x[test],medoids,rep);lab=np.argmin(d,axis=1);labels[rep]=lab
            pooledlab=np.asarray(next(c['labels'] for c in pooled['configurations'] if c['method']=='pam' and c['k']==3 and c['representation']==rep))
            summaries.append({'held_out_state':state,'representation':rep,'training_n':len(train),'test_n':len(test),
                'held_state_in_training':False,'assignment_counts':dict(Counter(str(v) for v in lab)),
                'held_vs_pooled_k3_ari':adjusted_rand_index(lab,pooledlab[test]),
                'nearest_distance_median':float(np.median(d.min(axis=1))),
                'distance_gap_median':float(np.median(np.sort(d,axis=1)[:,1]-np.sort(d,axis=1)[:,0])),
                'interpretation':'agreement with exploratory pooled reference, not predictive accuracy'})
            for cl,mid in enumerate(medoidindices):
                prototypes.append({'held_out_state':state,'representation':rep,'cluster':cl,
                                   'training_medoid_id':contests[mid]['id'],'ranked_shares':x[mid].tolist()})
            for j,i in enumerate(test):
                ordered=np.sort(d[j])
                assignments.append({'held_out_state':state,'contest_id':contests[i]['id'],'representation':rep,
                    'assigned_cluster':int(lab[j]),'nearest_distance':float(ordered[0]),'second_distance':float(ordered[1]),
                    'distance_gap':float(ordered[1]-ordered[0]),'training_contest_ids':[contests[t]['id'] for t in train]})
        ari=adjusted_rand_index(labels['raw'],labels['sqrt'])
        for row in summaries[-2:]:row['raw_vs_sqrt_transfer_ari']=ari
    write_csv(OUT/'leave_one_state_out_summary.csv',summaries)
    write_csv(OUT/'leave_one_state_out_assignments.csv',assignments)
    write_json(OUT/'leave_one_state_out_medoids.json',prototypes)
    return summaries

def aligned_changed(a,b,k):
    table=np.zeros((k,k),int)
    np.add.at(table,(b,a),1)
    choices=list(itertools.permutations(range(k)))
    best=max(choices,key=lambda p:sum(table[j,p[j]] for j in range(k)))
    return np.asarray(best)[b]!=a

def sensitivity(contests,x,counts,states,pooled):
    n02=next(i for i,c in enumerate(contests) if c['id']=='Melaka|2026|N02')
    n16=next(i for i,c in enumerate(contests) if c['id']=='Johor|2026|N16')
    alternate=x.copy();alternate[n02]=0;alternate[n02,:2]=np.array([10079,1464])/11543
    cases={'exclude_melaka_n02':(np.flatnonzero(np.arange(len(x))!=n02),x[np.arange(len(x))!=n02]),
           'exclude_both_flagged':(np.flatnonzero(~np.isin(np.arange(len(x)),[n02,n16])),x[~np.isin(np.arange(len(x)),[n02,n16])]),
           'prior_input_melaka_n02':(np.arange(len(x)),alternate)}
    summaries=[]
    for name,(ids,z) in cases.items():
        result=compare_profiles(z,ks=SETTINGS['ks'],methods=SETTINGS['methods'],representations=['raw','sqrt'],
            seed=SETTINGS['seed'],n_init=30,candidate_counts=counts[ids],states=states[ids],resamples=0)
        write_json(OUT/f'source_sensitivity_{name}.json',result)
        for cfg in result['configurations']:
            baseline=next(c for c in pooled['configurations'] if c['id']==cfg['id'])
            a=np.asarray(baseline['labels'])[ids];b=np.asarray(cfg['labels']);changed=aligned_changed(a,b,cfg['k'])
            summaries.append({'scenario':name,'configuration':cfg['id'],'n':len(ids),
                'ari_against_original_shared':adjusted_rand_index(a,b),'aligned_changed':int(changed.sum()),
                'changed_contest_ids':[contests[i]['id'] for i,v in zip(ids,changed) if v]})
    write_csv(OUT/'source_sensitivity_summary.csv',summaries)
    return summaries

def gate(contests,x,counts,states):
    masks={f'state_{s.replace(" ","_")}':states==s for s in ['Johor','Negeri Sembilan','Melaka','Sarawak']}
    masks['pooled173']=np.ones(len(x),bool)
    masks['pooled_without_melaka_n02_172']=np.array([c['id']!='Melaka|2026|N02' for c in contests])
    masks['pooled_without_both_flagged_171']=np.array([c['id'] not in {'Melaka|2026|N02','Johor|2026|N16'} for c in contests])
    results={};summary=[]
    for j,name in enumerate(SETTINGS['protocol_case_order']):
        mask=masks[name];z=x[mask];cc=counts[mask];g=SETTINGS['gate']
        calibrationseed=SETTINGS['gate_calibration_seed_start']+j
        evalseed=SETTINGS['gate_evaluation_seed_start']+j
        calibration=calibrate_reference(cc,ks=g['ks'],method='pam',replicates=199,seed=calibrationseed,n_init=10)
        assessment=evaluate_protocol(z,cc,calibration,seed=evalseed,stability_resamples=20,
            alpha=.05,agreement_threshold=.8,stability_threshold=.8,score_threshold=.35,subsample_fraction=.8)
        results[name]={'n':len(z),'contest_ids':[c['id'] for c,keep in zip(contests,mask) if keep],
            'candidate_count_histogram':dict(Counter(str(int(m)) for m in cc)),
            'calibration':calibration,'assessment':assessment,
            'seeds':{'evaluation':evalseed,'calibration':calibrationseed},
            'interpretation':'DATASET-level conditional support status, not per-area certainty'}
        summary.append({'case':name,'n':len(z),'status':assessment['status'],
            'reference_tail_probability':assessment['reference_tail_probability'],
            'cross_representation_ari':assessment['cross_representation_ari'],
            'raw_stability':assessment['stability']['raw']['median_ari'],
            'sqrt_stability':assessment['stability']['sqrt']['median_ari'],
            'selected_k':assessment['selected_k'],'selected_representation':assessment['selected_representation'],
            'score_screen':assessment['decisions']['score_screen'],'stability_screen':assessment['decisions']['stability_screen'],
            'reference_screen':assessment['decisions']['reference_screen'],'joint_supported':assessment['decisions']['joint_protocol'],
            'reference_replicates':199,'scope':'dataset, not individual areas'})
        write_json(OUT/'protocol_applications.json',results)
        write_csv(OUT/'protocol_applications_summary.csv',summary)
        print('Completed dataset-level gate',name,assessment['status'],flush=True)
    return summary


if __name__=='__main__':
    d=load().query("year==2026").set_index('seat',drop=False)
    orig=pd.read_csv(BASE/'data'/'candidates.csv')
    orig=orig[orig.status=='Contested']
    ix=(orig.state+'|2026|'+orig.code).unique()
    d=d.loc[ix]
    x=matrix(d)
    states=d.state.values
    contests=[dict(id=row.seat,state=row.state) for row in d.itertuples()]
    counts=d.m.values
    sar=states=='Sarawak'
    sr=compare('sarawak',x[sar],counts[sar],states[sar])
    pooled=compare('pooled_four_state',x,counts,states)
    member=[]
    for cfg in pooled['configurations']:
        for c,m,label in zip(contests,counts,cfg['labels']):
            member.append(dict(contest_id=c['id'],state=c['state'],candidate_count=int(m),configuration=cfg['id'],cluster=label))
    write_csv(OUT/'pooled_memberships.csv',member)
    loso(contests,x,counts,states,pooled)
    sensitivity(contests,x,counts,states,pooled)
    gate(contests,x,counts,states)
