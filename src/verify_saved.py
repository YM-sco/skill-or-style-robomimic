"""Read-only check of saved tables. Does not access raw demonstrations or refit."""
from pathlib import Path
from collections import Counter
import csv,math
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score
from scipy.stats import rankdata

root=Path(__file__).resolve().parents[1]
folder=root/'reference/valid'
def check(b):
    if not b: raise ValueError('inconsistent tables')
def read(name,where=folder):
    with open(where/(name+'.csv')) as f:return list(csv.DictReader(f))
def keyed(data):return {(r['task'],r['demo']):r for r in data}
from base import verify
verify()
x=keyed(read('features'))
y=keyed(read('evaluation_labels'))
check(x.keys()==y.keys() and len(x)==90 and len(read('evaluation_labels'))==len(read('features'))==90)
if (root/'results/features.csv').exists():
    check(not (set(x)&set(keyed(read('features',root/'results')))))
sizes=Counter((k[0],r['tier'],r['operator']) for k,r in y.items())
check(len(sizes)==18 and set(sizes.values())=={5})
for r in read('fixed'):
    keys=[k for k in x if k[0]==r['task'] and y[k]['tier']!='okay']
    ranks=rankdata([-float(x[k][r['metric']]) for k in keys])
    val=(sum(v for k,v in zip(keys,ranks) if y[k]['tier']=='better')-55)/100
    check(math.isclose(val,float(r['auc'])))
for r in read('matched'):
    def group(level,num):
        return [k for k,v in y.items() if k[0]==r['task'] and v['tier']==level and v['operator']==num]
    pairs=[(i,j) for i in group('better',r['pair'][1]) for j in group('worse',r['pair'][3])
           if abs(math.log(int(x[i]['T'])/int(x[j]['T'])))<float(r['window'])]
    m=r['metric']
    check(len(pairs)==int(r['n']) and sum(float(x[i][m])<float(x[j][m]) for i,j in pairs)==int(r['wins']))
    check(len({i for i,j in pairs})==int(r['nb']) and len({j for i,j in pairs})==int(r['nw']))
clusters=read('clusters')
for r in read('ami'):
    vals=[]
    for seed in range(5):
        d=keyed([v for v in clusters if r['task']==v['task'] and v['space']==r['space'] and int(v['seed'])==seed])
        check(len(d)==30)
        vv=[]
        for tier in ['better','okay','worse']:
            keys=[k for k in d if y[k]['tier']==tier]
            vv.append(adjusted_mutual_info_score([y[k]['operator'] for k in keys],[d[k]['cluster'] for k in keys]))
        vals.append(np.mean(vv))
    check(np.allclose([np.mean(vals),np.std(vals,ddof=1)],[float(r['mean']),float(r['sd'])],atol=1e-10))
for a in read('coverage'):
    sub=[]
    for p in read('phases'):
        l=y['can',p['demo']]
        if a['group'] in ('all',l['tier'],l['tier']+l['operator']):sub.append(p)
    check(int(a['n'])==len(sub) and sum(not p['reason'] for p in sub)==int(a['valid_phases']))
print('Saved table checks passed. 90 distinct keys, 18 groups of 5, 12 AUROCs, 144 matching cells, 60 AMI evaluations, 10 coverage rows.')
