from base import *
import sys,time,warnings
from itertools import product
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import cdist
from scipy.special import xlogy
from sklearn.metrics import adjusted_mutual_info_score as ami, adjusted_rand_score
from sklearn.metrics.cluster import expected_mutual_information, contingency_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold

SPACES=['X','time','plus','residual']
COV=['diag','tied','full']
def transform(x,l,fit,space):
    z=x.copy()
    if space=='time': z=l[:,None]
    if space=='plus': z=np.c_[x,l]
    if space=='residual':
        b=np.c_[np.ones(len(l)),l]
        z-=b@np.linalg.lstsq(b[fit],x[fit],rcond=None)[0]
    keep=np.ptp(z[fit],axis=0)>1e-12
    z=z[:,keep]
    check(z.shape[1]>0,'no features')
    return (z-z[fit].mean(0))/z[fit].std(0),','.join(map(str,np.flatnonzero(~keep)))

def one(z,tr,te,k,c,seed):
    d=z.shape[1]
    npar=int(k-1+k*d+dict(diag=k*d,tied=d*(d+1)/2,full=k*d*(d+1)/2)[c])
    r=dict(k=k,cov=c,seed=seed,dim=d,params=npar,ok=0,ll=None,aic=None,bic=None,
           weight=None,min_eff=None,max_condition=None,iters=None,note='')
    m=GaussianMixture(n_components=k,covariance_type=c,reg_covar=1e-5,n_init=1,
                      init_params='kmeans',random_state=seed,tol=1e-3,max_iter=300)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m.fit(z[tr])
            ll=m.score(z[te])
            cv=m.covariances_
            cond=(cv.max(1)/cv.min(1)).max() if c=='diag' else np.max(np.linalg.cond(cv))
            r.update(ok=int(m.converged_ and np.isfinite(ll)),ll=ll,aic=m.aic(z[tr]),bic=m.bic(z[tr]),
                     weight=m.weights_.min(),min_eff=m.predict_proba(z[tr]).sum(0).min(),
                     max_condition=cond,iters=m.n_iter_,note=' | '.join(str(w.message) for w in caught))
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as e:
        r.update(ok=0,note=str(e))
    return r,m

def ward(z,ks):
    # Ward merge cost (increase in within-cluster sum of squares).
    n=len(z)
    mu=z.copy()
    size=np.ones(n)
    labels=np.arange(n)
    cost=cdist(mu,mu,'sqeuclidean')/2
    np.fill_diagonal(cost,np.inf)
    tie_count=0; partitions={}; heights=[]
    for count in range(n,1,-1):
        a,b=np.unravel_index(cost.argmin(),cost.shape)
        v=cost[a,b]
        tie_count+=int(np.sum(cost==v)>2)
        heights.append(np.sqrt(2*v))
        mu[a]=(size[a]*mu[a]+size[b]*mu[b])/(size[a]+size[b])
        size[a]+=size[b];size[b]=0
        labels[labels==b]=a
        new=size*size[a]/(size+size[a])*np.sum((mu-mu[a])**2,axis=1)
        new[size==0]=np.inf;new[a]=np.inf
        cost[b,:]=cost[:,b]=np.inf
        cost[a,:]=cost[:,a]=new
        if count-1 in ks:
            partitions[count-1]=np.unique(labels,return_inverse=True)[1]
    tree=linkage(z,method='ward')
    error=np.max(abs(tree[:,2]-heights))
    checks=[]
    for k,lab in partitions.items():
        lib=cut_tree(tree,n_clusters=k).ravel()
        ari=adjusted_rand_score(lib,lab)
        checks.append(dict(k=k,ari=ari,tied_merges=tie_count,height_err=error))
        check(tie_count>0 or (ari>1-1e-10 and error<1e-7),'Ward mismatch')
    return partitions,checks

def permutations(y,o):
    p=np.empty((1000,len(y)),int)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for tier in range(3):
            idx=np.flatnonzero(y==tier)
            p[seed*200:(seed+1)*200,idx]=rng.permuted(np.tile(o[idx],(200,1)),axis=1)
    return p

def within(z,y,o,p=None):
    vals=[]; null=[]
    for tier in range(3):
        ii=(y==tier)
        a,b=o[ii],z[ii]
        if len(set(b))==1:
            vals.append(0.)
            if p is not None: null.append(np.zeros(len(p)))
            continue
        vals.append(ami(a,b,average_method='arithmetic'))
        if p is None: continue
        # Fixed margins give the same expected MI across within-tier permutations.
        n=len(a)
        mat=contingency_matrix(a,b)
        em=expected_mutual_information(mat,n)
        col=mat.sum(axis=0)/n
        denom=(-np.sum(xlogy(col,col))+np.log(2))/2-em
        membership=(b[:,None]==np.unique(b)).astype(float)
        perm=np.vstack([a,p[:,ii]])
        check(np.all((perm==1).sum(axis=1)==n//2),'unbalanced')
        first=(perm==1)@membership/n
        second=np.maximum(0,col-first)
        mi=(xlogy(first,2*first/col)+xlogy(second,2*second/col)).sum(1)
        v=(mi-em)/denom
        for j in [0,1,200,999]:
            check(abs(v[j]-ami(perm[j],b,average_method='arithmetic'))<1e-9,'AMI mismatch')
        null.append(v[1:])
    return vals,np.mean(null,axis=0) if null else None

def pilot():
    start=time.monotonic()
    rows=features('can')
    x,l=arrays(rows)
    r=np.random.default_rng(2026).permutation(len(rows))
    z,_=transform(x,l,r[:60],'X')
    check(one(z,r[:60],r[60:75],3,'diag',0)[0]['ok'],'pilot failed')
    ward(z[r[:60]],[1,3,6])
    start_cv=time.monotonic()
    n=0
    for space,k,c,seed in product(SPACES,[1,5,10],COV,SEEDS):
        z,_=transform(x,l,r[:216],space)
        one(z,r[:216],r[216:],k,c,seed)
        n+=1
    elapsed=time.monotonic()-start_cv
    # Extra margin for refits, reference checks and permutations.
    estimate=elapsed/n*9000*1.6+60
    record=dict(fits=n,seconds=elapsed,estimate_seconds=estimate)
    print(record,flush=True)
    (OUT/'pilot.json').write_text(json.dumps(record))
    check(estimate<=900,'request permission first')

if __name__=='__main__' and '--smoke' in sys.argv:
    pilot()

def run():
    verify()
    check(json.loads((OUT/'pilot.json').read_text())['estimate_seconds']<=900,'budget')
    start=time.monotonic()
    cv=[];grid=[];split=[];refits=[];assign=[];checks=[]
    for t in TASKS:
        rows=features(t)
        x,l=arrays(rows)
        allidx=np.arange(len(x))
        splits=list(KFold(5,shuffle=True,random_state=2026).split(x))
        for f,(train,test) in enumerate(splits):
            check(len(train)==216 and len(test)==54 and not np.intersect1d(train,test).size,t)
            split.extend(dict(task=t,demo=rows[i]['demo'],fold=f) for i in test)
        for space in SPACES:
            meta=dict(task=t,space=space)
            prep=[transform(x,l,tr,space) for tr,te in splits]
            candidates=[]
            for k,c in product(range(1,11),COV):
                ll=[]
                for f,(tr,te) in enumerate(splits):
                    z,dropped=prep[f]
                    for seed in SEEDS:
                        r,_=one(z,tr,te,k,c,seed)
                        cv.append(dict(**meta,fold=f,dropped=dropped,**r))
                        if r['ok']:ll.append(r['ll'])
                # Exactly 54 held-out demos in every fold.
                valid=len(ll)==25
                item=dict(**meta,k=k,cov=c,params=r['params'],converged=len(ll),
                          ll=np.mean(ll) if valid else None)
                grid.append(item)
                if valid:candidates.append(item)
            z,dropped=transform(x,l,allidx,space)
            ks={3,6}
            for role,forced in [('selected',None),('k3',3),('k6',6)]:
                choices=[r for r in candidates if forced in (None,r['k'])]
                if not choices:
                    print('No eligible candidate',t,space,role,flush=True)
                    continue
                chosen=min(choices,key=lambda a:(-a['ll'],a['params'],a['k'],COV.index(a['cov'])))
                k,c=chosen['k'],chosen['cov']
                ks.add(k)
                for seed in SEEDS:
                    r,m=one(z,allidx,allidx,k,c,seed)
                    refits.append(dict(**meta,role=role,dropped=dropped,**r))
                    if r['ok']:
                        assign.extend(dict(**meta,method='GMM',role=role,k=k,cov=c,seed=seed,
                                           demo=row['demo'],cluster=cl)
                                      for row,cl in zip(rows,m.predict(z),strict=True))
            partitions,control=ward(z,ks)
            checks.extend(dict(**meta,**item) for item in control)
            for k,part in partitions.items():
                assign.extend(dict(**meta,method='Ward',role='same_k',k=k,cov='',seed='fixed',
                                   demo=row['demo'],cluster=cl) for row,cl in zip(rows,part,strict=True))
            print(t,space,len(cv),round(time.monotonic()-start,1),'s',flush=True)
    for name,data in [('gmm_cv',cv),('grid',grid),('cluster_split',split),('refits',refits),
                       ('clusters',assign),('ward_check',checks)]:
        save(name,data)
    evaluate()
    print('Total E2 seconds',time.monotonic()-start)

def evaluate():
    from collections import defaultdict
    group=defaultdict(list)
    for r in read('clusters'):
        group[tuple(r[k] for k in ['task','space','method','role','k','cov','seed'])].append(r)
    metrics=[];results=[];nulls=[];agg=defaultdict(list);references=defaultdict(list)
    for t in TASKS:
        rows=features(t)
        y,o=identities(rows)
        perms=permutations(y,o)
        for key,data in group.items():
            task,space,method,role,k,cov,seed=key
            if task!=t: continue
            check([a['demo'] for a in data]==[a['demo'] for a in rows],'alignment')
            z=np.array([int(a['cluster']) for a in data])
            v,null=within(z,y,o,perms if role=='selected' else None)
            meta=dict(task=t,space=space,method=method,role=role,k=k,cov=cov)
            d=dict(**meta,seed=seed,identity=ami(2*y+o,z),level=ami(y,z),
                   worse=v[0],okay=v[1],better=v[2],conditional=np.mean(v))
            metrics.append(d)
            agg[key[:-1]].append(d)
            if null is not None: references[key[:-1]].append(null)
    for key,ds in agg.items():
        a={f:ds[0][f] for f in ['task','space','method','role','k','cov']}
        a.update(n=len(ds))
        for f in ['conditional','identity','level','worse','okay','better']:
            vals=[d[f] for d in ds]
            a[f],a[f+'_sd']=stats(vals) if len(ds)>1 else (vals[0],None)
        a.update(null_mean=None,q95=None)
        if key in references:
            v=np.mean(references[key],axis=0)
            a.update(null_mean=v.mean(),q95=np.quantile(v,.95))
            nulls.extend(dict(task=a['task'],space=a['space'],iteration=b,ami=h) for b,h in enumerate(v))
        results.append(a)
    save('ami_seeds',metrics);save('ami',results);save('null',nulls)

if __name__=='__main__' and '--smoke' not in sys.argv:
    run()
