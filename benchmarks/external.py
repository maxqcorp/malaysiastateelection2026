"""Reproduce the exploratory external checks. Run from the supplement root."""
import csv, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
def load(file):
    return np.loadtxt(HERE / file, skiprows=1, delimiter=",")[:,1:]

def fit(d, triples):
    # Distinct row IDs may have identical compositions. Keep them distinct.
    vals = np.empty(len(triples), dtype=float)
    for j in range(0, len(triples), 2048):
        z = triples[j:j+2048]
        vals[j:j+len(z)] = d[z].min(axis=1).sum(axis=1)
    minima = np.where(np.abs(vals - vals.min()) <= 1e-12)[0]
    ids = triples[minima[0]]
    cost = d[ids]
    ties = int((np.sum(np.abs(cost-cost.min(axis=0))<=1e-12,axis=0)>1).sum())
    return cost.argmin(axis=0), dict(optima=len(minima), medoids=(ids+1).tolist(),
        tied_rows=ties, minimum=float(vals.min()), next_gap=float(np.min(vals[vals>vals.min()+1e-12])-vals.min()))

def compare(x, triples):
    p = x/x.sum(axis=1,keepdims=True)
    f,a = fit(cdist(p,p),triples)
    g,b = fit(cdist(np.sqrt(p),np.sqrt(p))/np.sqrt(2),triples)
    n = len(f)
    pairs = int(np.count_nonzero((f[:,None]==f)!=(g[:,None]==g))//2)
    ari = float(adjusted_rand_score(f,g))
    return dict(n=n, triples=len(triples),raw=a,root=b, ARI=ari,disagree=pairs,pairs=math.comb(n,2),
                raw_labels=f.tolist(),root_labels=g.tolist())

def run():
    out={}
    glass=load('glass_components.csv')
    digits=load('digit_quadrants.csv')
    assert glass.shape==(214,8) and digits.shape==(1797,4)
    assert np.all(glass>=0) and np.all(digits>=0)
    ids=np.random.default_rng(2026).permutation(len(digits))[:1730].reshape(10,173)
    for name,x,ix in [('glass',glass,[np.arange(214)]),('digits',digits,ids)]:
        n=len(ix[0])
        t=np.array(list(itertools.combinations(range(n),3)),dtype='int32')
        for order in ('named','ranked'):
            batches=[]
            for subset in ix:
                sub=x[subset]
                if order=='ranked': sub=np.sort(sub,axis=1)[:,::-1]
                result=compare(sub,t)
                result['source_rows']=(subset+1).tolist()
                batches.append(result)
            out[name+'_'+order]=batches
            aris=[r['ARI'] for r in batches]
            print(name,order,'ARI',min(aris),np.median(aris),max(aris),'disagree',[r['disagree'] for r in batches],
                  'optima/ties',set((r[k]['optima'],r[k]['tied_rows']) for r in batches for k in ('raw','root')),flush=True)
    (HERE/'external_results.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):run()

