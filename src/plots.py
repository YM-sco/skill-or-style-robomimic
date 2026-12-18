"""Render only from archived numerical results."""
from base import OUT,ROOT,read,TASKS,np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib as mpl
F=ROOT/'figures'
F.mkdir(exist_ok=True)
ink='#142D42';teal='#00786E';rust='#B74022';slate='#536A80';gold='#AD761D'
gray='#D6DFE4'
mpl.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':gray,'axes.labelcolor':ink,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':0,
    'ytick.major.size':0,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlesize':11,
    'axes.axisbelow':True,'grid.color':'#E3EAEE','pdf.fonttype':42,'axes.labelsize':11})
def export(fig,name):
    for fmt in ['png','pdf']:
        fig.savefig(F/(name+'.'+fmt),dpi=160,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def line(ax):
    ax.axvline(.5,ls='--',lw=1,c=slate,zorder=1)
    ax.set_xticks([0,.5,1],['0','.5','1'])
    ax.set_xlim(-.04,1.04)
def handles(labels,colors):
    return [Line2D([],[],marker='o',ms=7,ls='None',color=c,label=l) for l,c in zip(labels,colors)]
def plot1():
    fig,axes=plt.subplots(1,3,figsize=(6.3,2.1),sharey=True,layout='constrained')
    d=read('durations')
    for ax,t in zip(axes,TASKS):
        for j,op in enumerate(['W2','W1','O2','O1','B2','B1']):
            v=[float(r['seconds']) for r in d if r['task']==t and r['op']==op]
            c=[rust,gold,teal][j//2]
            ax.scatter(v,[j]*len(v),color=c,alpha=.27,s=12,linewidth=0)
            q=np.quantile(v,[.25,.5,.75])
            ax.plot(q[[0,2]],[j,j],lw=3,c=c)
            ax.scatter(q[1],j,marker='|',s=110,color=ink,zorder=4)
        ax.set_title(t.title())
        ax.set_yticks(range(6),['W2','W1','O2','O1','B2','B1'])
        ax.set_xscale('log')
        ax.set_xticks([2,5,10,20,50],['2','5','10','20','50'])
        ax.set_xlim(1.7,62)
        ax.minorticks_off()
        ax.grid(axis='x')
    fig.supxlabel('Duration in seconds  ·  log scale',fontsize=11)
    export(fig,'01_duration')
def plot2():
    d=[r for r in read('matched') if r['window']=='0.15' and r['metric'] in ['T','delta3']]
    fig,axes=plt.subplots(1,3,figsize=(6.4,4.0),sharey=True,gridspec_kw={'width_ratios':[1,1,.75]})
    for i,r in enumerate([r for r in d if r['metric']=='delta3']):
        j=11-i
        t=r['task']
        a,=[q for q in d if q['task']==t and q['pair']==r['pair'] and q['metric']=='T']
        for ax in axes:
            if t=='can': ax.axhspan(j-.5,j+.5,fc='#EDF3F5',zorder=-1)
        for key,ax in [('auc',axes[0]),('rate',axes[1])]:
            if r[key]:
                for item,c,offset in [(a,slate,-.09),(r,teal,.09)]:
                    hollow=key=='rate' and r['eligible']=='0'
                    ax.scatter(float(item[key]),j+offset,s=33,facecolor='white' if hollow else c,
                               edgecolor=c,lw=1.3,zorder=3)
            else: ax.text(.5,j,'NA',ha='center',va='center',color=slate,backgroundcolor='white')
        axes[2].text(.5,j,r['nb']+' / '+r['nw'],ha='center',va='center',
                     color=ink if r['eligible']=='1' else slate)
    for ax,title in zip(axes,['All · AUROC','Matched · wins','Unique B/W']):
        ax.set_title(title,pad=10)
        ax.set_ylim(-.5,11.5)
    for ax in axes[:2]:line(ax)
    axes[2].set_xlim(0,1);axes[2].axis('off')
    axes[0].set_yticks(range(11,-1,-1),[t.title()+'  '+p for t in TASKS for p in ['B1W1','B1W2','B2W1','B2W2']])
    fig.legend(handles=handles(['−Duration','−Third variation'],[slate,teal]),loc='lower center',
               ncol=2,frameon=False,bbox_to_anchor=(.5,-.075))
    fig.subplots_adjust(left=.215,right=.98,wspace=.18)
    export(fig,'02_pairs')
def plot3():
    fig,axes=plt.subplots(1,3,figsize=(6.3,2.45),sharey=True)
    for t,ax in zip(TASKS,axes):
        line(ax)
        d=[r for r in read('transfer') if r['kind']=='strict' and r['task']==t]
        for j,r in enumerate(d[::-1]):
            if j==0:ax.axhspan(-.42,.42,color='#E7F1F1')
            ax.plot([float(r[q]) for q in ['seen','unseen']],[j+.12,j-.12],color=gray,lw=2,zorder=1)
            for q,c in [('seen',teal),('unseen',rust)]:
                ax.errorbar(float(r[q]),j+(.12 if q=='seen' else -.12),xerr=float(r[q+'_sd']),fmt='o',ms=5,c=c,capsize=2)
        ax.set_yticks(range(5),['Mean','B2W2','B2W1','B1W2','B1W1'])
        ax.set_ylim(-.48,4.48)
        ax.set_title(t.title())
    fig.legend(handles=handles(['Seen','Unseen'],[teal,rust]),ncol=2,loc='lower center',
        bbox_to_anchor=(.52,-.18),frameon=False,title='Operator exposure  ·  AUROC')
    fig.subplots_adjust(left=.14,bottom=.22,right=.995,wspace=.12)
    export(fig,'03_transfer')
def plot4():
    fig,axes=plt.subplots(1,3,figsize=(6.45,2.15),sharey=True)
    for t,ax in zip(TASKS,axes):
        d=[r for r in read('ami') if r['task']==t and r['role']=='selected']
        for j,space in enumerate(['plus','time','residual','X']):
            r,=[r for r in d if r['space']==space]
            ax.scatter(float(r['q95']),j,c=rust,marker='|',s=100)
            ax.errorbar(float(r['conditional']),j,xerr=float(r['conditional_sd']),fmt='o',c=teal,capsize=3)
        ax.set_yticks(range(4),['X + time','Time','Residual X','X'])
        ax.grid(axis='x');ax.set_xlim(-.025,.61);ax.set_xticks([0,.2,.4,.6],['0','.2','.4','.6'])
        ax.set_ylim(-.45,3.55)
        ax.set_title(t.title())
    fig.subplots_adjust(left=.18,right=.99,wspace=.16,bottom=.27)
    fig.legend(handles=[Line2D([],[],c=teal,marker='o',label='Within-tier AMI ± SD'),
                        Line2D([],[],c=rust,marker='|',ms=11,ls='',label='Permutation 95th percentile')],
               ncol=2,loc='lower center',bbox_to_anchor=(.5,-.13),frameon=False)
    export(fig,'04_identity')
def plot5():
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.9),sharey=True)
    for ax,spec,title in zip(axes,['main','single'],['All cycles','Single cycle']):
        d=[r for r in read('regression') if r['spec']==spec][:7]
        ax.axhspan(5.58,6.42,color='#E7F1F1')
        for j,r in enumerate(d[::-1]):
            ax.plot([float(r['ols']),float(r['huber'])],[j+.13,j-.13],lw=2,c=gray,zorder=1)
            for k,c in [('ols',slate),('huber',teal)]:
                ax.scatter(float(r[k]),j+(.13 if k=='ols' else -.13),c=c,s=32,zorder=3)
        ax.set_yticks(range(7),['Drop W2','Drop W1','Drop O2','Drop O1','Drop B2','Drop B1','Full'])
        ax.set_ylim(-.48,6.48)
        ax.set_title(title+'  ·  n = '+d[0]['n'])
        ax.set_xlim(-.025,.52);ax.set_xticks([0,.1,.2,.3,.4,.5])
        ax.grid(axis='x')
    fig.legend(handles=handles(['OLS','Huber'],[slate,teal]),ncol=2,loc='lower center',
               bbox_to_anchor=(.55,-.12),frameon=False,title='Better coefficient relative to worse')
    fig.subplots_adjust(left=.19,right=.99,bottom=.23)
    export(fig,'05_can')
def diagnostics():
    fig,axes=plt.subplots(3,3,figsize=(9,7),layout='constrained')
    data=[r for r in read('gmm_cv') if r['space']=='X']
    for i,t in enumerate(TASKS):
        for j,field in enumerate(['ll','aic','bic']):
            ax=axes[i,j]
            for cov,c in zip(['diag','full','tied'],[teal,rust,slate]):
                v=[np.mean([float(r[field]) for r in data if r['task']==t and r['cov']==cov and int(r['k'])==k]) for k in range(1,11)]
                ax.plot(range(1,11),v,color=c,label=cov)
            if i==0:ax.set_title(['Held-out log density','Fit-fold AIC','Fit-fold BIC'][j])
            if j==0:ax.set_ylabel(t.title())
            if i==2:ax.set_xlabel('Components')
            ax.set_xticks([1,3,5,7,10])
            ax.grid(axis='y')
    axes[0,0].legend(frameon=False,fontsize=9)
    export(fig,'S1_selection')
for func in [plot1,plot2,plot3,plot4,plot5,diagnostics]:func()
