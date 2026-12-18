"""Post hoc training controls. Never reads the HDF5 files."""
from base import *
from itertools import product
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings,sys,time
warnings.simplefilter('error', ConvergenceWarning)
DIR=ROOT/'followup'

def write(folder,name,rows):
    check(len(rows)>0,name)
    path=folder/(name+'.csv')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def classify(z,y,tr,te):
    check(len(tr)==len(set(tr))==72 and len(te)==18 and not set(te)&set(tr),'split')
    z=z[:,np.ptp(z[tr],axis=0)>0]
    scaler=StandardScaler().fit(z[tr])
    model=LogisticRegression(C=1,tol=1e-8,solver='lbfgs',max_iter=2000)
    model.fit(scaler.transform(z[tr]),y[tr]==2)
    return roc_auc_score(y[te]==2,model.decision_function(scaler.transform(z[te])))

def s1(smoke):
    split=read('splits')
    reference={(r['task'],r['pair'],int(r['seed']),int(r['fold'])):r
               for r in read('folds') if r['kind']=='strict'}
    out=[];summary=[]
    for t in (TASKS[:1] if smoke else TASKS):
        rows=features(t)
        x,lt=arrays(rows)
        y,o=identities(rows)
        for seed in ([0] if smoke else SEEDS):
            ids={r['demo']:int(r['fold']) for r in split if r['task']==t and
                 r['kind']=='operator' and int(r['seed'])==seed}
            block=np.array([ids.get(r['demo'],-1) for r in rows])
            check(np.array_equal(block==-1,y==1),'tier')
            for i,j,k in product([1,2],[1,2],range(1 if smoke else 5)):
                pair=f'B{i}W{j}'
                target=((y==2)&(o==i))|((y==0)&(o==j))
                a=np.flatnonzero(target&(block!=k))
                b=np.flatnonzero((~target)&(block>=0)&(block!=k))
                te=np.flatnonzero(target&(block==k))
                for space,z in [('X',x),('no_freq',x[:,:4]),('time',lt[:,None])]:
                    seen,unseen=[classify(z,y,tr,te) for tr in (a,b)]
                    ref=reference[t,pair,seed,k]
                    if space=='X':
                        check(abs(seen-float(ref['seen']))+abs(unseen-float(ref['unseen']))<1e-10,'S1 baseline')
                    out.append(dict(task=t,space=space,pair=pair,seed=seed,fold=k,seen=seen,
                             unseen=unseen,gap=seen-unseen,change=seen-unseen-float(ref['gap'])))
    if smoke:return
    for t,space,pair in product(TASKS,['X','no_freq','time'],['all','B1W1','B1W2','B2W1','B2W2']):
        sel=[r for r in out if r['task']==t and r['space']==space and pair in ['all',r['pair']]]
        row=dict(task=t,space=space,pair=pair)
        for m in ['seen','unseen','gap','change']:
            v=[np.mean([r[m] for r in sel if r['seed']==s]) for s in SEEDS]
            row[m],row[m+'_sd']=stats(v)
        summary.append(row)
    write(DIR,'s1_folds',out);write(DIR,'s1',summary)

def estimates(x,y):
    # Same fixed-scale equations as E3. Check all reference coefficients before resampling.
    ols,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    check(rank==4 and np.isfinite(ols).all(),'rank')
    r=y-x@ols
    scale=1.4826*np.median(abs(r-np.median(r)))
    check(scale>1e-12,'scale')
    b=ols.copy()
    for _ in range(500):
        sw=np.sqrt(1.345/np.maximum(1.345,abs((y-x@b)/scale)))
        nb=np.linalg.lstsq(x*sw[:,None],y*sw,rcond=None)[0]
        if np.linalg.norm(nb-b)<=1e-9*(1+np.linalg.norm(b)):
            return ols[-1],nb[-1]
        b=nb
    raise ValueError('convergence')

def s2(smoke):
    rows=[r for r in read('phases') if not r['reason'] and r['dev']=='0']
    y,o=identities(rows)
    op=2*y+o-1
    people=np.arange(6)
    a=np.array([float(r['response']) for r in rows])
    l=np.log([int(r['T']) for r in rows])
    single=np.array([int(r['single'])==1 for r in rows])
    counts=np.bincount(op[~single])
    check(counts.sum()==24 and len(rows)==258,'counts')
    def deltas(mask,spec=None):
        vals=[]
        for i in [-1,*people]:
            use=mask&(op!=i)
            x=np.c_[np.ones(sum(use)),l[use]-l[use].mean(),y[use]==1,y[use]==2]
            vals.append(estimates(x,a[use]))
            if spec:
                name='all' if i==-1 else 'drop_'+LEVELS[i//2]+str(1+i%2)
                r,=[r for r in read('regression') if r['sample']==name and r['spec']==spec]
                check(np.allclose(vals[-1],[float(r['ols']),float(r['huber'])],atol=1e-10,rtol=0),'E3 baseline')
        v=np.asarray(vals)
        d,h=np.max(abs(v[1:]-v[0]),axis=0)
        flips=int(np.sum(np.sign(v[1:,1])!=np.sign(v[0,1])))
        valid=min(d,abs(v[0,1]))>1e-6
        return dict(ols=d,huber=h,absolute=d-h,relative=1-h/d if valid else None,
                    flips=flips,pass20=int(h<=.8*d and not flips) if valid else None,
                    status='ok' if valid else 'near zero')
    main=deltas(np.ones(len(rows),bool),'main')
    observed=deltas(single,'single')
    out=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for rep in range(1 if smoke else 100):
            rem=np.concatenate([rng.choice(np.flatnonzero(op==i),size=counts[i],replace=False) for i in people])
            keep=np.ones(len(rows),bool);keep[rem]=False
            check(np.array_equal(np.bincount(op[keep]),np.bincount(op[single])),'operator counts')
            try: d=deltas(keep)
            except (ValueError,np.linalg.LinAlgError) as err:
                d={k:None for k in main};d['status']=str(err)
            out.append(dict(seed=seed,rep=rep,removed=' '.join(rows[i]['demo'] for i in rem),**d))
    if smoke:
        check(all(r['status']=='ok' for r in out),'S2 smoke')
        return
    write(DIR,'s2_draws',out)
    summary=[]
    for m in ['absolute','relative','ols','huber','flips','pass20']:
        valid=[r for r in out if r['status']=='ok']
        v=np.array([r[m] for r in valid])
        mu,sd=stats([np.mean([r[m] for r in valid if r['seed']==s]) for s in SEEDS])
        summary.append(dict(metric=m,main=main[m],single=observed[m],n=len(v),mean=mu,
                       seed_sd=sd,q05=np.quantile(v,.05),median=np.median(v),q95=np.quantile(v,.95),
                       le_single=sum(v<=observed[m])))
    write(DIR,'s2',summary)

if __name__=='__main__':
    verify()

    for f in [s1,s2]:
        start=time.monotonic()
        f('--smoke' in sys.argv)
        print(f.__name__,time.monotonic()-start,flush=True)
