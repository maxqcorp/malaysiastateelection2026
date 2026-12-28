"""Run with Python 3.12. 'check' is read only, 'rebuild' writes to a new directory."""
from pathlib import Path
import sys, os, hashlib, time, shutil, subprocess
root=Path(__file__).resolve().parent
def hashes():
    f=root/'SHA256SUMS'
    if not f.exists(): raise SystemExit('Missing SHA256SUMS')
    lines=f.read_text(encoding='utf8').splitlines()
    for line in lines:
        h,fil=line.split('  ',1)
        if hashlib.sha256((root/fil).read_bytes()).hexdigest()!=h:raise SystemExit('Checksum mismatch: '+fil)
    print(len(lines),'file checksums passed',flush=True)
def run(args,cwd=None,to=None):
    tick=time.monotonic()
    print('Starting',args,flush=True)
    with open(to,'w',encoding='utf8') if to else __import__('contextlib').nullcontext() as out:
        subprocess.run([sys.executable,*args.split()],cwd=base if cwd is None else base/cwd,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','LOKY_MAX_CPU_COUNT':'2','PYTHONPATH':str(base/'toolkit'/'src')},check=True,stdout=out)
    print('Completed',args,'after',round(time.monotonic()-tick,1),'seconds',flush=True)
if __name__=='__main__':
    start=time.monotonic()
    job=sys.argv[1] if len(sys.argv)>1 else 'check'
    if job not in ['check','hashes','tests','rebuild']:raise SystemExit('Choose hashes, tests, check, or rebuild')
    hashes()
    if job=='hashes':sys.exit()
    base=root
    if job=='tests':
        run('-m unittest discover -s tests','toolkit')
        sys.exit()
    needed=(root/'data'/'candidates.csv',root/'data'/'previous_assignments.csv',root/'results'/'profiles.csv',root/'tables'/'Table_1.csv')
    if any(not f.exists() for f in needed):
        raise SystemExit('This code-first release requires the additional research inputs and expected outputs described in INPUTS_REQUIRED.md. Use tests for standalone toolkit verification.')
    if job=='rebuild':
        base=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else root.parent/'reproduced'
        if root in base.parents or base.exists():raise SystemExit('Choose a new directory outside the archive')
        shutil.copytree(root,base,ignore=shutil.ignore_patterns('SHA256SUMS','audit','tables','figures','results','external_results.json','__pycache__'))
    run('code/verify_election_sources.py')
    run('-m unittest discover -s tests','toolkit')
    if job=='rebuild':
        for code in ('analysis','sensitivity','agreement','comparison','figures'):run('code/'+code+'.py')
        run('code/quota_ties.py',to=base/'results'/'quota_ties.csv')
        run('benchmarks/external.py')
        run('code/tables.py')
        run('code/verify_s5.py --write')
        run('../research_design_2026/run_extended_validation.py','toolkit')
    if job=='rebuild':
        run('code/reference_sensitivity.py --root . --out results/reference_sensitivity')
    else:
        run('code/reference_sensitivity.py --root . --out results/reference_sensitivity --verify')
    run('code/secondary_audit.py')
    run('code/comparison_audit.py')
    run("code/paper_checks.py")
    run("code/verify_s5.py")
    run("code/review.py .")
    if job=='rebuild':
        import pandas as pd
        from pandas.testing import assert_frame_equal
        files=sorted((root/'results').rglob('*.csv'))+sorted((root/'toolkit'/'results').rglob('*.csv'))
        for f in files:
            other=base/f.relative_to(root)
            assert_frame_equal(pd.read_csv(f),pd.read_csv(other),atol=1e-9,rtol=1e-9,check_exact=False)
        print('Verified',len(files),'numeric output tables')
        import csv
        tables=sorted((root/'tables').glob('Table_*.csv'))
        def rows(p):
            with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
        for t in tables:
            if rows(t)!=rows(base/t.relative_to(root)):raise SystemExit('Export mismatch: '+t.name)
        print('Verified',len(tables),'article and supplement table exports')
    print('Total elapsed',round(time.monotonic()-start,1),'seconds')

