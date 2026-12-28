import hashlib,json,math,platform,time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import electoral_profiles.benchmark as bench

base=Path.cwd(); study=base.parent/'research_design_2026'
receipt_path=study/'protocol_v2_2_extension_frozen.json'
receipt=json.loads(receipt_path.read_text())
ablations_path=study/'protocol_v2_2_ablation_plan.json'
assert ablations_path.exists()
receipt_text=receipt_path.read_text()
source_files=['src/electoral_profiles/benchmark.py','src/electoral_profiles/core.py','src/electoral_profiles/_algorithms.py']
source_hashes={n:hashlib.sha256((base/n).read_bytes()).hexdigest() for n in source_files}
for name,value in source_hashes.items():
 assert value in receipt_text, 'Frozen implementation mismatch: '+name

def now(): return datetime.now(timezone.utc).isoformat()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def wilson(k,n):
 z=1.959963984540054
 d=1+z*z/n
 c=(k/n+z*z/(2*n))/d
 h=z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/d
 return max(0.,c-h),min(1.,c+h)

def export_ablations(report,out):
 rows=[]; summary=[]
 raw={(r['case'],r['repeat']):r for r in report['runs'] if r['rule']=='joint_protocol'}
 for detail in report['details']:
  a=detail['assessment']; p=a['reference_tail_probability']<=report['effective_config']['alpha']
  agreement=a['cross_representation_ari']>=report['effective_config']['agreement_threshold']
  stability=all(v['median_ari']>=report['effective_config']['stability_threshold'] for v in a['stability'].values())
  recovery=raw[(detail['case'],detail['repeat'])]['recovery_ari']
  decisions={'reference_only':p,'reference_and_agreement':p and agreement,
             'reference_and_stability':p and stability,'joint':p and agreement and stability}
  for rule,support in decisions.items():
   rows.append({'case':detail['case'],'repeat':detail['repeat'],'rule':rule,'support':bool(support),
    'reference_supported':bool(p),'agreement_pass':bool(agreement),'both_stabilities_pass':bool(stability),
    'recovery_ari':recovery,'selected_k':a['selected_k']})
 for case in report['effective_config']['cases']:
  cname=case['case']
  for rule in ['reference_only','reference_and_agreement','reference_and_stability','joint']:
   data=[r for r in rows if r['case']==cname and r['rule']==rule]
   retained=[r for r in data if r['support']]; removed=[r for r in data if not r['support']]
   k=len(retained);n=len(data);low,high=wilson(k,n)
   def avg(sub):
    vals=[r['recovery_ari'] for r in sub if r['recovery_ari'] is not None]
    return float(np.mean(vals)) if vals else None
   summary.append({'case':cname,'rule':rule,'n_datasets':n,'supported':k,'support_rate':k/n,
    'conditional_wilson95_low':low,'conditional_wilson95_high':high,
    'reference_supported':sum(r['reference_supported'] for r in data),
    'reference_only_losses':sum(r['reference_supported'] and not r['support'] for r in data),
    'reference_only_gains':sum(not r['reference_supported'] and r['support'] for r in data),
    'removed_reference_fail_agreement':sum(r['reference_supported'] and not r['support'] and not r['agreement_pass'] for r in data),
    'removed_reference_fail_stability':sum(r['reference_supported'] and not r['support'] and not r['both_stabilities_pass'] for r in data),
    'removed_reference_fail_both':sum(r['reference_supported'] and not r['support'] and not r['agreement_pass'] and not r['both_stabilities_pass'] for r in data),
    'mean_recovery_retained':avg(retained),'mean_recovery_removed':avg(removed),
    'retained_recovery_below_point8':sum(r['recovery_ari'] is not None and r['recovery_ari']<.8 for r in retained),
    'removed_recovery_at_least_point8':sum(r['recovery_ari'] is not None and r['recovery_ari']>=.8 for r in removed)})
 bench._write_csv(out/'ablation_runs.csv',rows)
 bench._write_csv(out/'ablation_summary.csv',summary)
 (out/'ablation_summary.json').write_text(json.dumps({'summary':summary,'interval_scope':'95% Wilson intervals conditional on fixed reference pool; not unconditional nominal error control'},indent=2)+'\n')
 for row in report['summary']:
  lo,hi=wilson(row['retained'],row['replicates'])
  row['conditional_wilson95_low']=lo;row['conditional_wilson95_high']=hi
 bench._write_csv(out/'benchmark_summary_with_intervals.csv',report['summary'])
 return summary

for n in (48,120):
 config=base/f'configs/extended_n{n}.json';cfg=json.loads(config.read_text())
 assert digest(config) in receipt_text
 for name,value in source_hashes.items(): assert digest(base/name)==value
 out=base/f'results/extended_validation_n{n}';out.mkdir(parents=True,exist_ok=True)
 manifest={'started_at_utc':now(),'status':'running','configuration_sha256':digest(config),
  'frozen_extension_receipt_sha256':digest(receipt_path),'frozen_ablation_plan_sha256':digest(ablations_path),
  'implementation_sha256':source_hashes,'runner_sha256':digest(Path(__file__)),
  'runtime':{'python':platform.python_version(),'numpy':np.__version__},
  'checkpoint_instrumentation':'Pass-through wrappers record completed assessments and progress; no statistical inputs or decisions changed.',
  'interpretation':'Postpilot extension; all prior streams retained; conditional reference-pool rates, not nominal error-control or political-truth guarantees.'}
 (out/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 original_generate=bench.generate_profiles;original_evaluate=bench.evaluate_protocol
 counter=[0];last={};started=time.perf_counter()
 checkpoint=(out/'completed_assessments.jsonl').open('w',buffering=1)
 def traced_generate(*args,**kwargs):
  result=original_generate(*args,**kwargs)
  last['truth']=result[2].tolist() if result[2] is not None else None
  last['seed']=kwargs.get('seed');return result
 def traced_evaluate(*args,**kwargs):
  value=original_evaluate(*args,**kwargs)
  index=counter[0];case=cfg['cases'][index//cfg['repeats']]['case'];repeat=index%cfg['repeats']
  checkpoint.write(json.dumps({'case':case,'repeat':repeat,'data_seed':last.get('seed'),'truth':last.get('truth'),'assessment':value},allow_nan=False)+'\n')
  counter[0]+=1
  if counter[0]%100==0: print('PROGRESS',n,counter[0],'/',cfg['repeats']*len(cfg['cases']),'elapsed',round(time.perf_counter()-started,1),flush=True)
  return value
 bench.generate_profiles=traced_generate;bench.evaluate_protocol=traced_evaluate
 print('START',n,'evaluation_root',cfg['evaluation_seed'],'at',now(),flush=True)
 try:
  report=bench.run_benchmark(config=config,output=out)
 finally:
  bench.generate_profiles=original_generate;bench.evaluate_protocol=original_evaluate;checkpoint.close()
  manifest['completed_assessments']=counter[0]
  manifest['last_update_at_utc']=now()
  (out/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 for name,value in source_hashes.items(): assert digest(base/name)==value
 ablation=export_ablations(report,out)
 manifest.update(status='complete',completed_at_utc=now(),elapsed_seconds=report['runtime']['elapsed_seconds'])
 manifest['output_sha256']={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='evaluation_manifest.json'}
 (out/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('COMPLETE',n,'seconds',round(manifest['elapsed_seconds'],2),flush=True)
 for r in ablation:
  if r['rule']=='joint':print('JOINT',n,r['case'],r['supported'], '/',r['n_datasets'],'CI',round(r['conditional_wilson95_low'],3),round(r['conditional_wilson95_high'],3),'retainedARI',r['mean_recovery_retained'],'removed_vs_ref',r['reference_only_losses'],flush=True)
