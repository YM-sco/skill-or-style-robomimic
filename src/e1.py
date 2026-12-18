from base import *
import sys,warnings
from itertools import product
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
warnings.simplefilter('error', ConvergenceWarning)

def auc(a,b):
    v=np.mean((a[:,None]>b)+0.5*(a[:,None]==b))
    check(abs(v-roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]))<1e-10,'auc')
    return v

def fixed(t,rows,y,o,output):
    full,matched,degrees=output
    lt=arrays(rows)[1]
    for metric in ('T','delta3','delta1','position3'):
        s=-np.array([float(r[metric]) for r in rows])
        pooled=auc(s[y==2],s[y==0])
        vals=[]
        for i,j in product([1,2],repeat=2):
            b=np.flatnonzero((y==2)&(o==i))
            w=np.flatnonzero((y==0)&(o==j))
            pair=f'B{i}W{j}'
            val=auc(s[b],s[w])
            vals.append(val)
            diff=lt[b,None]-lt[w]
            for window in [.10,.15,.20]:
                mask=np.abs(diff)<window
                mb,mw=mask.sum(1),mask.sum(0)
                nb,nw=sum(mb>0),sum(mw>0)
                win=(s[b,None]>s[w])&mask
                ties=((s[b,None]==s[w])&mask).sum()
                n=mask.sum()
                def balanced(d,m):
                    return np.mean(d[m>0]/m[m>0])
                eq=(balanced(win.sum(1),mb)+balanced(win.sum(0),mw))/2 if n else None
                q=np.quantile(diff[mask],[.25,.5,.75]) if n else [None]*3
                matched.append(dict(task=t,metric=metric,pair=pair,auc=val,window=window,n=n,
                    nb=nb,nw=nw,eligible=int(min(nb,nw)>=10),wins=win.sum(),ties=ties,
                    rate=win.sum()/n if n else None,equal_demo=eq,q25=q[0],median=q[1],q75=q[2]))
                if metric=='T':
                    for ix,count in zip(np.r_[b,w],np.r_[mb,mw]):
                        degrees.append(dict(task=t,pair=pair,window=window,demo=rows[ix]['demo'],count=count))
        check(abs(np.mean(vals)-pooled)<1e-12,'decomposition')
        full.append(dict(task=t,metric=metric,auc=pooled,worst=min(vals),below_half=sum(v<.5 for v in vals)))

def diagnostic(t,rows,y,o,seeds,output):
    folds,parts,baselines=output
    x,_=arrays(rows)
    def score(train,test):
        check(not np.intersect1d(train,test).size and len(set(train))==len(train),'overlap')
        keep=np.ptp(x[train],axis=0)>0
        z=StandardScaler().fit(x[train][:,keep])
        m=LogisticRegression(C=1,solver='lbfgs',tol=1e-8,max_iter=2000)
        m.fit(z.transform(x[train][:,keep]),y[train]==2)
        return roc_auc_score(y[test]==2,m.decision_function(z.transform(x[test][:,keep])))
    idx=np.flatnonzero(y!=1)
    for seed in seeds:
        rng=np.random.default_rng(seed)
        groups={(l,i):rng.permutation(np.flatnonzero((y==l)&(o==i))).reshape(5,-1)
                for l in [0,2] for i in [1,2]}
        for (l,i),g in groups.items():
            for k,block in enumerate(g):
                parts.extend(dict(task=t,seed=seed,kind='operator',demo=rows[a]['demo'],fold=k) for a in block)
        cv=StratifiedKFold(5,shuffle=True,random_state=seed)
        for k,(a,b) in enumerate(cv.split(x[idx],y[idx])):
            parts.extend(dict(task=t,seed=seed,kind='random',demo=rows[a0]['demo'],fold=k) for a0 in idx[b])
            baselines.append(dict(task=t,kind='random',seed=seed,split=k,auc=score(idx[a],idx[b])))
        for i,j in product([1,2],repeat=2):
            target=np.c_[groups[2,i],groups[0,j]]
            other=np.c_[groups[2,3-i],groups[0,3-j]]
            check(not np.intersect1d(other,target).size,'operator split')
            pair=f'B{i}W{j}'
            if seed==0:
                baselines.append(dict(task=t,kind='whole_pair',seed='fixed',split=pair,
                                      auc=score(other.ravel(),target.ravel())))
            for k,test in enumerate(target):
                a=target[np.arange(5)!=k].ravel()
                b=other[np.arange(5)!=k].ravel()
                for kind,tr1,tr2 in [('strict',a,b),('mixed',np.r_[a,other[k]],other.ravel())]:
                    check(len(tr1)==len(tr2),'train size')
                    seen,unseen=score(tr1,test),score(tr2,test)
                    folds.append(dict(task=t,kind=kind,pair=pair,seed=seed,fold=k,ntrain=len(tr1),
                        ntest=len(test),seen=seen,unseen=unseen,gap=seen-unseen))

def summary(folds):
    out=[]
    for t,kind,pair in product(TASKS,['strict','mixed'],['B1W1','B1W2','B2W1','B2W2','all']):
        selected=[a for a in folds if a['task']==t and a['kind']==kind and pair in (a['pair'],'all')]
        r=dict(task=t,kind=kind,pair=pair)
        for key in ['seen','unseen','gap']:
            v=[np.mean([a[key] for a in selected if a['seed']==s]) for s in SEEDS]
            r[key],r[key+'_sd']=stats(v)
        out.append(r)
        if pair=='all': print(r)
    save('transfer',out)

def run(smoke):
    verify()
    full,matched,degrees,folds,parts,baselines=[],[],[],[],[],[]
    for t in (TASKS[:1] if smoke else TASKS):
        rows=features(t)
        y,o=identities(rows)
        if smoke:
            ix=np.concatenate([np.flatnonzero((y==a)&(o==b))[:10] for a,b in product([0,2],[1,2])])
            rows=[rows[i] for i in ix];y,o=y[ix],o[ix]
        fixed(t,rows,y,o,(full,matched,degrees))
        diagnostic(t,rows,y,o,[0] if smoke else SEEDS,(folds,parts,baselines))
    if smoke:
        print('40 demo smoke passed',len(folds),'paired fits')
        return
    original=read('reference_pairs',ROOT/'reference')
    for a,b in zip([d for d in matched if d['metric']=='delta3' and d['window']==.15],original,strict=True):
        check(a['task']==b['task'] and a['pair']=='B'+b['better']+'W'+b['worse'] and
              a['n']==int(b['n_pairs']) and a['wins']==int(b['wins']),'reference mismatch')
    for name,data in zip(['fixed','matched','degree','folds','splits','baselines'],
                         [full,matched,degrees,folds,parts,baselines]):
        save(name,data)
    summary(folds)
if __name__=='__main__':
    run('--smoke' in sys.argv)
