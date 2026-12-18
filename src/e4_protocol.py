"""Historical inference and evaluation functions for the single holdout pass.

For inspection only. There is deliberately no command-line entry point.
Use verify_saved.py for the independent check of archived predictions.
"""
import sys,h5py
from collections import defaultdict
from datetime import datetime,timezone
from base import *
from e0 import extract
from e1 import fixed
from e2 import SPACES,within,one,transform,GaussianMixture
from e3 import segment
from supplement import DIR,write

MODEL=DIR/'model.json'
LOCK=DIR/'e4.sha256'
FINAL=DIR/'valid'
MOCK=DIR/'rehearsal'

def verify_list(file):
    for line in file.read_text().splitlines():
        sha,name=line.split(maxsplit=1)
        check(digest(ROOT/name)==sha,'changed '+name)

def representation(x,l,space,beta=None):
    if space=='time':return l[:,None]
    if space=='plus':return np.c_[x,l]
    if space=='residual':return x-np.c_[np.ones(len(l)),l]@beta
    return x

def predict(state,x,l):
    raw=representation(x,l,state['space'],state['beta'])
    z=(raw[:,state['keep']]-state['mean'])/state['std']
    out=[]
    for seed,model in enumerate(state['models']):
        m=GaussianMixture(n_components=state['k'],covariance_type=state['cov'])
        m.n_features_in_=z.shape[1]
        for k,v in model.items():setattr(m,k,np.array(v))
        out.append(m.predict(z))
    return np.array(out)

def prepare():
    check(not FINAL.exists() and not LOCK.exists(),'already frozen')
    models=[]
    old=defaultdict(list)
    for r in read('clusters'):
        if r['role']=='selected':
            old[r['task'],r['space'],int(r['seed'])].append((r['demo'],int(r['cluster'])))
    for t in TASKS:
        rows=features(t)
        x,l=arrays(rows);idx=np.arange(len(x))
        for space in SPACES:
            info,=[r for r in read('ami') if r['task']==t and r['space']==space and r['role']=='selected']
            k,c=int(info['k']),info['cov']
            beta=np.linalg.lstsq(np.c_[np.ones(len(l)),l],x,rcond=None)[0] if space=='residual' else None
            raw=representation(x,l,space,beta)
            keep=np.ptp(raw,axis=0)>1e-12
            clean=raw[:,keep]
            state=dict(task=t,space=space,beta=None if beta is None else beta.tolist(),
                       keep=keep.tolist(),mean=clean.mean(0).tolist(),std=clean.std(0).tolist(),k=k,cov=c,models=[])
            z,_=transform(x,l,idx,space)
            for s in SEEDS:
                r,m=one(z,idx,idx,k,c,s)
                check(r['ok'],'GMM did not converge')
                state['models'].append({n:getattr(m,n).tolist() for n in
                        ['means_','weights_','precisions_cholesky_','covariances_']})
            models.append(state)
    MODEL.write_text(json.dumps(models,allow_nan=False))
    count=0
    for st in json.loads(MODEL.read_text()):
        t=st['task'];rows=features(t)
        for s,cl in enumerate(predict(st,*arrays(rows))):
            check(old[t,st['space'],s]==[(r['demo'],v) for r,v in zip(rows,cl,strict=True)],'serialized mismatch')
            count+=len(cl)
    check(count==16200,'count')
    print(count,'train assignments matched archived outputs')

def audit(folder,real):
    models=json.loads(MODEL.read_text())
    check(len(models)==12,'models')
    rows=[];phase=[];assignment=[];counts=[];files={}
    split='valid' if real else 'train'
    for t in TASKS:
        files[t]=DATA/t/'mh/low_dim.hdf5'
        with h5py.File(files[t],'r') as f:
            names=set(f['mask'][split].asstr()[:])
            tr={r['demo'] for r in features(t)}
            if real:
                check(not names&tr and len(names)==30,'train overlap')
            else:
                check(names==tr,'train index')
                names=set()
                for lev in LEVELS:
                    for i in [1,2]:
                        names.update(f['mask'][f'{lev}_operator_{i}_train'].asstr()[:5])
            check(len(names)==30,'n')
            for d in sorted(names):
                row,g,w,_=extract(f['data'][d],t,d)
                rows.append(row)
                if t=='can':phase.append(dict(task=t,demo=d,**segment(g,w,1)))
        sub=[r for r in rows if r['task']==t]
        for state in models:
            if state['task']!=t:continue
            for seed,z in enumerate(predict(state,*arrays(sub))):
                assignment.extend(dict(task=t,demo=r['demo'],space=state['space'],seed=seed,
                     k=state['k'],cluster=v) for r,v in zip(sub,z,strict=True))
    check(len(index(rows))==90 and len(assignment)==1800,'coverage')
    for name,data in [('features',rows),('clusters',assignment),('phases',phase)]:write(folder,name,data)
    # Only now attach tier and operator to the saved predictions.
    label=[];full=[];matched=[];degrees=[];metrics=[];summary=[]
    for t in TASKS:
        sub=[r for r in rows if r['task']==t]
        target={r['demo'] for r in sub}
        lab={}
        with h5py.File(files[t],'r') as f:
            for a,lev in enumerate(LEVELS):
                for i in [1,2]:
                    ids=target&set(f['mask'][f'{lev}_operator_{i}_{split}'].asstr()[:])
                    check(len(ids)==5 and not ids&set(lab),'labels')
                    lab.update({d:(a,i) for d in ids})
        y,o=np.asarray([lab[r['demo']] for r in sub]).T
        label.extend(dict(task=t,demo=r['demo'],tier=LEVELS[a],operator=i) for r,a,i in zip(sub,y,o))
        fixed(t,sub,y,o,(full,matched,degrees))
        for space in SPACES:
            vals=[]
            for s in SEEDS:
                a=[d for d in assignment if d['task']==t and d['space']==space and d['seed']==s]
                check([d['demo'] for d in a]==[r['demo'] for r in sub],'order')
                parts,_=within(np.array([r['cluster'] for r in a]),y,o)
                vals.append(np.mean(parts))
                metrics.append(dict(task=t,space=space,seed=s,k=a[0]['k'],worse=parts[0],okay=parts[1],
                                    better=parts[2],conditional=vals[-1]))
            mean,sd=stats(vals)
            summary.append(dict(task=t,space=space,k=a[0]['k'],mean=mean,sd=sd))
        if t=='can':
            check([p['demo'] for p in phase]==[r['demo'] for r in sub],'phase order')
            groups=[('all',np.ones(30,bool))]
            for i,lev in enumerate(LEVELS):
                groups.append((lev,y==i))
                for j in [1,2]:groups.append((lev+str(j),(y==i)&(o==j)))
            for group,mask in groups:
                good=[p for p,u in zip(phase,mask) if u and not p['reason']]
                med=lambda v: np.median(v) if good else None
                counts.append(dict(group=group,n=sum(mask),valid_phases=len(good),rate=len(good)/sum(mask),
                    approach=med([p['t1'] for p in good]),closed=med([p['t2']-p['t1'] for p in good]),
                    end=med([p['T']-p['t2'] for p in good])))
    for r in matched:r.pop('eligible')
    for name,data in [('evaluation_labels',label),('fixed',full),('matched',matched),('degree',degrees),
                      ('ami_seeds',metrics),('ami',summary),('coverage',counts)]:
        write(folder,name,data)
    check(len(full)==12 and len(matched)==144 and len(metrics)==60,'incomplete')
    (folder/'complete.json').write_text(json.dumps(dict(records=len(rows),models=len(metrics),
        split=split,completed=datetime.now(timezone.utc).isoformat()),indent=2))

