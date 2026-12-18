from base import *
from collections import Counter
import itertools

verify()
table=[]
for t in TASKS:
    rows=features(t)
    y,o=identities(rows)
    for r,a,b in zip(rows,y,o):
        table.append(dict(task=t,demo=r['demo'],op='WOB'[a]+str(b),seconds=r['seconds']))
save('durations',table)
check(len(read('gmm_cv'))==9000 and len(read('refits'))==180,'fit counts')
check(len(read('null'))==12000,'permutation counts')
check(len(read('folds'))==600,'comparison counts')
check(all(float(r['ari'])==1 for r in read('ward_check')),'Ward')
check(len(read('regression'))==22,'regression')
for r in read('regression'):
    check(float(r['prediction_err'])<=1e-5 and float(r['loss_err'])<=1e-7,'SciPy')
check(all(int(r['n'])==5 for r in read('ami') if r['method']=='GMM'),'missing seed')
for t in TASKS:
    d=[r for r in read('cluster_split') if r['task']==t]
    check(len(index(d))==270 and list(Counter(a['fold'] for a in d).values())==[54]*5,'KFold')
    for s in SEEDS:
        for kind in ['operator','random']:
            d=[r for r in read('splits') if r['task']==t and r['kind']==kind and int(r['seed'])==s]
            check(len(index(d))==180 and list(Counter(a['fold'] for a in d).values())==[36]*5,'folds')
    for space in ['X','time','plus','residual']:
        g=[r for r in read('grid') if r['task']==t and r['space']==space and r['ll']]
        a,=[r for r in read('ami') if r['task']==t and r['space']==space and r['role']=='selected']
        check(any(r['k']==a['k'] and r['cov']==a['cov'] and float(r['ll'])==max(float(v['ll']) for v in g) for r in g),'selection')
        null=[float(r['ami']) for r in read('null') if r['task']==t and r['space']==space]
        check(np.isclose(np.quantile(null,.95),float(a['q95'])),'quantile')
    for kind in ['strict','mixed']:
        f=[r for r in read('folds') if r['task']==t and r['kind']==kind]
        a,=[r for r in read('transfer') if r['task']==t and r['kind']==kind and r['pair']=='all']
        means=[np.mean([float(r['seen'])-float(r['unseen']) for r in f if int(r['seed'])==s]) for s in SEEDS]
        check(np.allclose(stats(means),[float(a[k]) for k in ['gap','gap_sd']]),'gap')
print('Source labels, split counts, CV selection, null quantiles, transfer scores and numerical checks passed.')
