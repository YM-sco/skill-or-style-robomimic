from base import *
from collections import Counter
import h5py,sys,platform,importlib.metadata
from scipy.stats import spearmanr

def events(g):
    s=np.sign(g)
    nz=np.flatnonzero(s)
    if not len(nz): return []
    starts=nz[np.r_[True,np.diff(s[nz])!=0]]
    return [(int(a),int(b),int(s[a])) for a,b in zip(starts,np.r_[starts[1:],len(s)])]

def extract(d,task,key):
    a=d['actions'][:].astype(float)
    p=d['obs/robot0_eef_pos'][:].astype(float)
    q=d['obs/robot0_gripper_qpos'][:].astype(float)
    n=int(d.attrs['num_samples'])
    for z,b in [(a,7),(p,3),(q,2)]:
        check(z.shape==(n,b) and n>3 and np.isfinite(z).all(),task+key)
    def variation(z,k):
        return np.linalg.norm(np.diff(z,n=k,axis=0),axis=1).mean()
    g=a[:,6]
    nc=max(0,len(events(g))-1)
    norm=np.linalg.norm(a[:,:6],axis=1)
    row=dict(task=task,demo=key,T=n,seconds=n/20,delta1=variation(a[:,:6],1),
             delta3=variation(a[:,:6],3),position3=variation(p,3)*20**3,
             amplitude=norm.mean(),low=(norm<.05).mean(),changes=nc,frequency=100*nc/n,
             cmd_min=a.min(),cmd_max=a.max(),zero_grip=int(sum(g==0)))
    return row,g,abs(q[:,0]-q[:,1]),hashlib.sha256(a.tobytes()).hexdigest()

def run(smoke):
    verify()
    rows=[]; traces=[]; seen=set()
    sources=json.loads((ROOT/'sources.json').read_text())
    for item in sources:
        t=item['task']
        path=DATA/t/'mh/low_dim.hdf5'
        check(path.stat().st_size==item['bytes'] and digest(path)==item['sha256'],t+' fingerprint')
        with h5py.File(path,'r') as f:
            check(json.loads(f['data'].attrs['env_args'])['env_kwargs']['control_freq']==20,t)
            names=sorted(f['mask/train'].asstr()[:],key=lambda s:int(s.split('_')[1]))
            check(len(set(names))==len(names)==270,t)
            dev=set(np.random.default_rng(2026).choice(names,10,replace=False))
            for key in (names[::45] if smoke else names):
                r,g,w,h=extract(f['data'][key],t,key)
                check(h not in seen,'duplicate array '+t+key)
                seen.add(h)
                rows.append(r)
                if t=='can':
                    traces.extend(dict(demo=key,step=j,command=c,width=v,dev=int(key in dev))
                                  for j,(c,v) in enumerate(zip(g,w)))
    check(events(np.array([0,1,0,1,-1,0]))==[(1,4,1),(4,6,-1)],'zero commands')
    if smoke:
        print('Smoke passed',len(rows),'train demos')
        return
    save('features',rows)
    save('gripper',traces)
    refs=[];eda=[];groups=[]
    for t in TASKS:
        with h5py.File(DATA/t/'mh/low_dim.hdf5','r') as f:
            for tier in LEVELS:
                for i in [1,2]:
                    op=tier+'_operator_'+str(i)
                    ids=f['mask'][op+'_train'].asstr()[:]
                    check(len(set(ids))==len(ids)==45,'operator mask')
                    refs.extend(dict(task=t,demo=d,operator=op,level=tier) for d in ids)
    ref=index(refs)
    check(ref.keys()==index(rows).keys(),'train mask mismatch')
    save('train_labels',refs)
    for t in TASKS:
        sub=features(t)
        _,lt=arrays(sub)
        for k in X+['changes','position3','cmd_min','cmd_max','T','zero_grip']:
            v=np.array([float(r[k]) for r in sub])
            eda.append(dict(task=t,feature=k,min=v.min(),median=np.median(v),max=v.max(),
                            rho_logT=spearmanr(v,lt).statistic if np.ptp(v)>0 else None))
        for n,c in sorted(Counter(int(r['changes']) for r in sub).items()):
            groups.append(dict(task=t,changes=n,count=c))
    save('eda',eda);save('changes',groups)
    env={p:importlib.metadata.version(p) for p in ['numpy','scipy','h5py','scikit-learn','matplotlib']}
    (OUT/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),arch=platform.machine(),
        packages=env,unique=len(seen),verified_labels=len(ref)),indent=2))
    print(len(rows),'unique demos. Verified train masks and feature dimensions.')
if __name__=='__main__':
    run('--smoke' in sys.argv)
