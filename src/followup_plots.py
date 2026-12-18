"""Plot archived controls and E4 results. No HDF5 or fitting."""
from base import read,ROOT,TASKS,np,check
import matplotlib.pyplot as plt
import sys
from matplotlib.ticker import PercentFormatter

DIR=ROOT/'followup'
teal,rust,ink,muted='#00786E','#B74022','#142D42','#536A80'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.edgecolor':'#d6dfe4','xtick.major.size':0,'ytick.major.size':0,
        'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.axisbelow':True,
        'grid.color':'#E3EAEE','pdf.fonttype':42,'axes.titlesize':11,'axes.titleweight':'bold'})
def export(fig,folder,name):
    for fmt in ['png','pdf']:
        fig.savefig(folder/(name+'.'+fmt),dpi=160,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def panel(ax,offset):
    ax.set_yticks([2,1,0],[t.title() for t in TASKS])
    ax.set_ylim(-.48,2.48);ax.grid(axis='x')
    ax.set_xlim(-.025,offset)
def controls():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.8,2.95),layout='constrained')
    d=[r for r in read('s1',DIR) if r['pair']=='all']
    panel(ax,.61)
    for n,key,c,title in [(0,'X',muted,'All features'),(1,'no_freq',teal,'Rate removed')]:
        v=[r for r in d if r['space']==key]
        ax.errorbar([float(r['gap']) for r in v],np.arange(2,-1,-1)+.07-.14*n,
                    xerr=[float(r['gap_sd']) for r in v],fmt='o',ms=6,color=c,capsize=3,label=title)
    ax.set_xlabel('Seen minus unseen AUROC')
    ax.set_title('A   Operator transfer')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.59),frameon=False)
    v=[float(r['relative']) for r in read('s2_draws',DIR) if r['status']=='ok']
    r,=[r for r in read('s2',DIR) if r['metric']=='relative']
    bx.hist(v,bins=23,color='#9acbc5',edgecolor='white')
    for key,c,title in [('main',muted,'All cycles'),('single',rust,'Single cycle')]:
        bx.axvline(float(r[key]),ls='--',c=c,lw=2,label=title)
    bx.set_title('B   Matched random deletions')
    bx.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    bx.set_xlabel('Reduction in maximum shift')
    bx.set_ylabel('Draws')
    bx.legend(loc='lower center',bbox_to_anchor=(.5,-.59),frameon=False)
    export(fig,DIR,'S2_controls')
def replication(folder):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.8,2.95),layout='constrained')
    panel(ax,1.04);panel(bx,1.04)
    ax.axvline(.5,ls='--',lw=1,c=muted)
    for n,metric,c,name in [(0,'T',muted,'−Duration'),(1,'delta3',teal,'−Third variation')]:
        rows=[r for r in read('fixed',folder) if r['metric']==metric]
        ax.scatter([float(r['auc']) for r in rows],np.arange(2,-1,-1)+.085-.17*n,c=c,s=42,label=name)
    for n,key,c,name in [(0,'X',teal,'All features'),(1,'residual',rust,'Residual features')]:
        rows=[r for r in read('ami',folder) if r['space']==key]
        bx.errorbar([float(r['mean']) for r in rows],np.arange(2,-1,-1)+.085-.17*n,
                    xerr=[float(r['sd']) for r in rows],fmt='o',color=c,capsize=3,label=name)
    left=min(-.025,min(float(r['mean'])-float(r['sd'])-.025 for r in read('ami',folder)))
    bx.set_xlim(left,1.06)
    ax.set_title('A   Fixed scores')
    bx.set_title('B   Frozen GMMs')
    ax.set_xlabel('AUROC   /   10 better, 10 worse')
    bx.set_xlabel('Within-tier AMI   /   10 per tier')
    for a in [ax,bx]:
        a.legend(loc='lower center',bbox_to_anchor=(.5,-.59),frameon=False)
    if folder.name=='rehearsal':fig.suptitle('Training rehearsal only')
    export(fig,DIR,'S3_replication')

if __name__=='__main__':
    if sys.argv[1:] == ['rehearsal']:
        controls();replication(DIR/'rehearsal')
    elif sys.argv[1:]==['results']:
        controls();replication(ROOT/'reference/valid')
    else: raise SystemExit('Specify rehearsal or results')
