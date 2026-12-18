from base import *
from e0 import events
from collections import defaultdict
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor
from sklearn.exceptions import ConvergenceWarning
import sys,warnings

def segment(g,w,sign):
    ev=events(g)
    seq=[a for a in ev if a[1]-a[0]>=3]
    one=next((x for x in seq if x[2]==sign),None)
    two=next((x for x in seq if one and x[0]>one[0] and x[2]==-sign),None)
    reason=''
    if not one: reason='no_close'
    elif one[0]==0: reason='starts_closed'
    elif not two: reason='no_release'
    a=one[0] if one else None
    b=two[0] if two else None
    def change(e,sgn):
        if not e:return None
        i,j,_=e
        return float(np.max(sgn*(w[i:min(i+6,j+1)]-w[i])))
    dc,do=change(one,-1),change(two,1)
    return dict(T=len(g),t1=a,t2=b,reason=reason,single=int(len(ev)==3 and not reason),
                decrease=dc,increase=do,align=int(not reason and min(dc,do)>=.001),
                response=np.log((a+1)/(b-a+1)) if not reason else None)

def read_traces():
    traces=defaultdict(list); dev=set()
    for r in read('gripper'):
        traces[r['demo']].append((float(r['command']),float(r['width'])))
        if int(r['dev']):dev.add(r['demo'])
    check(len(dev)==10,'dev')
    return {k:np.array(a).T for k,a in traces.items()},dev

def blind():
    traces,dev=read_traces()
    out=[]
    for s in [1,-1]:
        out.extend(dict(demo=k,sign=s,**segment(*traces[k],s)) for k in sorted(dev))
    save('blind',out)
    print([(s,sum(a['align'] for a in out if a['sign']==s)) for s in [1,-1]])
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(5,2,figsize=(10,8),layout='constrained')
    for ax,k in zip(axes.flat,sorted(dev)):
        g,w=traces[k]
        ax.plot(w,color='#006c72')
        ax.set_title(k.replace('_',' '),fontsize=10)
        right=ax.twinx()
        right.step(range(len(g)),g,where='post',color='#d46232',lw=1,alpha=.8)
        right.set_ylim(-1.3,1.3)
        ax.tick_params(labelsize=8);right.tick_params(labelsize=8)
    fig.suptitle('Can   /   Finger separation (teal, left) and command (orange, right)')
    fig.savefig(ROOT/'figures/blind.png',dpi=105)
    plt.close(fig)

def fit(x,y):
    check(len(y)>x.shape[1] and np.linalg.matrix_rank(x)==x.shape[1] and
          np.isfinite(x).all() and np.isfinite(y).all(),'invalid inputs')
    ols=np.linalg.lstsq(x,y,rcond=None)[0]
    r=y-x@ols
    scale=1.4826*np.median(abs(r-np.median(r)))
    check(scale>1e-12,'zero scale')
    delta=1.345
    b=ols.copy()
    for i in range(500):
        u=(y-x@b)/scale
        sw=np.sqrt(delta/np.maximum(delta,abs(u)))
        new=np.linalg.lstsq(x*sw[:,None],y*sw,rcond=None)[0]
        converged=np.linalg.norm(new-b)<=1e-9*(1+np.linalg.norm(b))
        b=new
        if converged:break
    check(converged,'IRLS failed')
    def objective(a):
        u=(y-x@a)/scale
        psi=np.clip(u,-delta,delta)
        return (u*psi-.5*psi**2).sum(),-x.T@psi/scale
    # Normalize by sample size for the optimizer only. Compare the original summed loss below.
    def averaged(a):
        f,g=objective(a)
        return f/len(y),g/len(y)
    opt=minimize(averaged,ols,jac=True,method='BFGS',options={'gtol':1e-7,'maxiter':1000})
    err=np.max(abs(x@(opt.x-b)))
    gap=abs(objective(b)[0]-objective(opt.x)[0])/abs(objective(opt.x)[0])
    check(opt.success and err<=1e-5 and gap<=1e-7,f'optimizer {opt.message}, {err}, {gap}')
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        lib=HuberRegressor(alpha=0,epsilon=delta,tol=1e-8,max_iter=2000).fit(x[:,1:],y)
    return dict(ols=ols[-1],huber=b[-1],scipy=opt.x[-1],sklearn=lib.coef_[-1],scale=scale,
                iters=i+1,prediction_err=err,loss_err=gap,coeff_ols=json.dumps(ols.tolist()),
                coeff_huber=json.dumps(b.tolist()))

def smoke():
    for s in SEEDS:
        rng=np.random.default_rng(s)
        x=np.c_[np.ones(40),rng.normal(size=(40,3))]
        y=x@np.array([.5,1,2,-1])+rng.normal(size=40)
        y[0]+=30
        print(s,fit(x,y)['prediction_err'])
    check(segment(np.r_[-np.ones(5),np.ones(5),-np.ones(5)],
        np.r_[np.ones(5),np.zeros(5),np.ones(5)],1)['t1']==5,'segment')
    blind()

def run():
    verify()
    traces,dev=read_traces()
    votes={s:sum(int(a['align']) for a in read('blind') if int(a['sign'])==s) for s in [1,-1]}
    sign=max(votes,key=votes.get)
    if votes[sign]<8 or votes[1]==votes[-1]:
        raise ValueError('blind sign unresolved, descriptive only')
    rows=[dict(task='can',demo=k,dev=int(k in dev),**segment(*v,sign)) for k,v in traces.items()]
    save('phases',rows)
    y,o=identities(rows)
    op=np.array([LEVELS[i]+str(j) for i,j in zip(y,o)])
    valid=np.array([not r['reason'] for r in rows])
    T=np.array([r['T'] for r in rows])
    a=np.array([r['response'] for r in rows],float)
    include=valid & np.array([not r['dev'] for r in rows])
    single=include & np.array([bool(r['single']) for r in rows])
    coverage=[]
    for group,mask in [('all',np.ones(len(rows),bool))]+[(l,y==i) for i,l in enumerate(LEVELS)]+[(s,op==s) for s in sorted(set(op))]:
        good=valid&mask
        coverage.append(dict(group=group,total=mask.sum(),segmented=good.sum(),rate=good.sum()/mask.sum(),
                           main=(include&mask).sum(),single=(single&mask).sum(),
                           approach=np.median([r['t1'] for r,u in zip(rows,good) if u]),
                           closed=np.median([r['t2']-r['t1'] for r,u in zip(rows,good) if u]),
                           end=np.median([r['T']-r['t2'] for r,u in zip(rows,good) if u])))
    save('coverage',coverage)
    fits=[];support=[];stability=[]
    for spec,mask in [('main',include),('single',single)]:
        lo=max(T[mask&(y==l)].min() for l in range(3))
        hi=min(T[mask&(y==l)].max() for l in range(3))
        shared=mask&(T>=lo)&(T<=hi)
        enough=all(any(shared&(y==l)) for l in range(3)) and valid.mean()>=.8
        for l in range(3):
            use=mask&(y==l)
            support.append(dict(spec=spec,level=LEVELS[l],n=sum(use),min=T[use].min(),max=T[use].max(),
                                lo=lo,hi=hi,shared=sum(use&shared),enough=int(enough)))
        print(spec,'common support',lo,hi,sum(shared),'eligible',enough)
        if not enough: continue
        tests=[('all',mask)]+[('drop_'+s,mask&(op!=s)) for s in sorted(set(op))]
        tests+=[(f'B{i}W{j}',mask&(((y==2)&(o==i))|((y==0)&(o==j)))) for i in [1,2] for j in [1,2]]
        for name,use in tests:
            lt=np.log(T[use])
            z=np.c_[np.ones(len(lt)),lt-lt.mean(),y[use]==1,y[use]==2]
            if name.startswith('B'): z=z[:,[0,1,3]]
            fits.append(dict(spec=spec,sample=name,n=sum(use),**fit(z,a[use])))
        part=[d for d in fits if d['spec']==spec]
        for method in ['ols','huber']:
            b=part[0][method]
            shifts=np.array([d[method] for d in part[1:7]])-b
            stability.append(dict(spec=spec,method=method,coef=b,D=np.max(abs(shifts)),
                             flips=int(sum(np.sign(b+shifts)!=np.sign(b))),worst=part[1+np.argmax(abs(shifts))]['sample']))
    save('support',support)
    if fits:
        save('regression',fits)
        save('stability',stability)
        print(stability)
if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:run()
