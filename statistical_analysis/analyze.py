"""Summarize measured multi-seed CSVs and optionally group-paired bootstrap differences."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t as tdist

def summarize(path,metric='AP50_95'):
    groups=defaultdict(list)
    with open(path,newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get(metric,'').strip():groups[row['model']].append(float(row[metric]))
    result={}
    for model,vs in groups.items():
        x=np.array(vs);n=len(x);sd=float(x.std(ddof=1)) if n>1 else None
        delta=float(tdist.ppf(.975,n-1)*sd/n**.5) if n>1 else None
        result[model]={'n':n,'mean':float(x.mean()),'sd':sd,'CI95':([float(x.mean()-delta),float(x.mean()+delta)] if delta is not None else None)}
    return result

def paired_group_bootstrap(path,model_a,model_b,metric='AP50_95',iters=10000,seed=42):
    table=defaultdict(dict)
    with open(path,newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):table[row['group']][row['model']]=float(row[metric])
    diffs=np.array([v[model_a]-v[model_b] for v in table.values() if model_a in v and model_b in v],dtype=float)
    if len(diffs)<2:raise ValueError('at least two paired independent groups required')
    rng=np.random.default_rng(seed);sample=np.array([diffs[rng.integers(len(diffs),size=len(diffs))].mean() for _ in range(iters)])
    return {'groups':len(diffs),'mean_difference':float(diffs.mean()),'bootstrap_CI95':np.quantile(sample,[.025,.975]).tolist(),'two_sided_p_approx':float(min(1.,2*min(np.mean(sample<=0),np.mean(sample>=0))))}

def holm_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float);order=np.argsort(p);adjusted=np.empty(len(p));running=0.
    for rank,i in enumerate(order):running=max(running,min(1.,p[i]*(len(p)-rank)));adjusted[i]=running
    return adjusted.tolist()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--metric',default='AP50_95');p.add_argument('--model-a');p.add_argument('--model-b');p.add_argument('--bootstrap',action='store_true');p.add_argument('--out');a=p.parse_args()
    result=paired_group_bootstrap(a.csv,a.model_a,a.model_b,a.metric) if a.bootstrap else summarize(a.csv,a.metric)
    s=json.dumps(result,indent=2);print(s)
    if a.out:Path(a.out).write_text(s)
