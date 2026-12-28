"""All six graphics from saved numeric results. No generated image data."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
base=Path(__file__).resolve().parents[1]
R=base/'results'
out=base/'figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9.4,'ytick.labelsize':9.4,'axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':9.3,'lines.linewidth':1.6,'axes.axisbelow':True,'axes.grid':True,'grid.color':'#dedede','grid.linewidth':.5,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42})
b,o,k,g='#005b97','#bd4600','#202020','#4c7435'
def save(fig,n):
    fig.savefig(out/f'Figure_{n}.png',dpi=420,bbox_inches='tight',pad_inches=.07)
    fig.savefig(out/f'Figure_{n}.pdf',bbox_inches='tight',pad_inches=.07,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
d=pd.read_csv(R/'profiles.csv').query("sample=='current'")
p=pd.read_csv(R/'coverage.csv').query("sample=='current'")
states=['Johor','Negeri Sembilan','Melaka','Sarawak']
fig,ax=plt.subplots(figsize=(7.6,2.7));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
def box(x,y,w,t,s,c):
    ax.add_patch(Rectangle((x,y),w,1.44,color='black',linewidth=1,fill=False))
    ax.text(x+w/2,y+1.105,t,ha='center',va='center',fontsize=10.2,weight='bold',color='black')
    ax.text(x+w/2,y+.48,s,ha='center',va='center',fontsize=9.6,linespacing=1.22)
def arr(x,y,u,v):
    ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color='black',linewidth=1,shrinkA=0,shrinkB=2))
box(.04,1.27,2.16,'173 contests','Ranked shares\nper seat',k)
for y,t,s,tt,ss,c in [(2.43,'Hold seats fixed','Vary the weight of\nsmaller vote shares','Compare groupings','Closest match, stability\nand attainable agreement',b),(.11,'Hold labels fixed','Vary how many and\nwhich seats remain','Check coverage','Agreement and the races\nretained or omitted',o)]:
    box(3.02,y,3.0,t,s,c);box(6.65,y,3.29,tt,ss,c)
    arr(6.02,y+.72,6.64,y+.72)
    ax.plot([2.2,2.6,2.6],[1.99,1.99,y+.72],color='black',lw=1)
    arr(2.6,y+.72,3.02,y+.72)
save(fig,1)
fig,a=plt.subplots(figsize=(7.15,3.14))
a.plot([0,100],[50,100],lw=.9,color='#777777')
a.axhline(50,color=k,lw=.8,ls='--');a.axvline(5,color=k,lw=.8,ls=':')
for num,marker,c in [(2,'o',b),(3,'s',o),(4,'^',g),(5,'D',k)]:
    z=d[d.m==num]
    a.scatter(z.gap,z.winner,marker=marker,facecolors='none' if num in (2,4) else c,edgecolors=c,label=f'{num} candidates',s=22,linewidths=.85)
a.set(xlim=(-2,100),ylim=(35,100),xticks=range(0,101,10),xlabel='Winning margin (percentage points)',ylabel='Winning share (%)')
a.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=4,handletextpad=.2,columnspacing=1.15)
z=d[d.name=='BUKIT BATU'].iloc[0]
a.annotate('Bukit Batu',(z.gap,z.winner),(19,39),fontsize=9.5,arrowprops=dict(arrowstyle='->',color='black',lw=.8))
save(fig,2)
q=R/'comparison'
z=pd.read_csv(q/'pooled_four_state_metrics.csv')
w=pd.read_csv(q/'pooled_four_state_representation_comparisons.csv')
fig,aa=plt.subplots(1,3,figsize=(7.65,2.92),sharey=True,gridspec_kw={'wspace':.12})
for a,m,l in zip(aa,['pam','kmeans','average_linkage'],['Medoids','K-means','Average linkage']):
    for sc,h,c,marker in [('raw','Raw stability',b,'o-'),('sqrt','Square-root stability',o,'s--')]:
        t=z[(z.method==m)&(z.representation==sc)]
        a.plot(t.k,t.resample_ari_median,marker,label=h,c=c,ms=5,mfc='white')
    t=w[w.method==m]
    a.plot(t.k,t.ari,'^-',label='Between scales',c=k,ms=5)
    a.set(xticks=range(2,7),ylim=(-.035,1.045),yticks=np.arange(0,1.01,.2),xlim=(1.75,6.25))
    a.set_title(l,fontsize=10.5,fontweight='bold')
aa[0].set_ylabel('Adjusted Rand index')
fig.legend(*aa[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.51,1.2))
fig.text(.515,-.025,'Number of groups',ha='center')
save(fig,3)
fig,aa=plt.subplots(1,2,figsize=(7.25,2.9),gridspec_kw={'wspace':.34})
for method,label,col,marker in [('all','Global ranking',b,'o-'),('m','Candidate-count quotas',o,'s--')]:
    t=p[(p.strategy==method)|(p.pct==100)].sort_values('n')
    for a,values in zip(aa,[t.ari,t.two/t.n*100]):
        a.plot(t.n,values,marker,ms=4.7,c=col,label=label,mfc='white')
for a,title in zip(aa,['Adjusted Rand index','Two-candidate races (%)']):
    a.set(xlim=(12,178),xlabel='Seats retained',xticks=[17,43,87,130,173])
    a.set_title(title,fontsize=10.5,fontweight='bold')
aa[0].set(ylim=(0,1.04),yticks=np.arange(0,1.01,.2));aa[1].set(ylim=(0,103))
fig.legend(*aa[0].get_legend_handles_labels(),ncol=2,loc='upper center',bbox_to_anchor=(.5,1.22))
save(fig,4)
fig,a=plt.subplots(figsize=(6.65,2.85))
for i,(lab,marker,col) in enumerate([('Two candidates','o',b),('Three or more','s',o)]):
    for j,st in enumerate(states):
        y=3-j+.145*(-1)**i
        t=d[(d.state==st)&(d.multi==i)]
        kept=(t['rank']<=43).sum(); pc=100*kept/len(t)
        a.plot([0,pc],[y,y],color=col,lw=1.3,ls='-' if i==0 else '--')
        a.plot(pc,y,marker,c=col,label=lab if j==0 else None,ms=6)
        a.text(pc+2,y,f'{kept}/{len(t)}',va='center',fontsize=9.2)
a.set(ylim=(-.5,3.5),xlim=(0,80),yticks=[3,2,1,0],yticklabels=states,xlabel='Contests retained within each field size (%)')
a.yaxis.grid(False);a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.2))
save(fig,5)
s=pd.read_csv(R/'seed_blocks.csv')
fig,a=plt.subplots(figsize=(7,2.6))
a.axvline(0,color=k,lw=1.05)
for i,n in enumerate([43,87,130]):
    t=s[s.n==n].pivot(columns='strategy',index='first_seed',values='ari')
    vals=(t.m-t['all']).values
    y=2-i
    a.scatter(vals,y+np.linspace(-.24,.24,20),s=24,marker='o',facecolor='none',edgecolor=b,linewidth=.9,label='Each block of 50 starts' if i==0 else None)
    a.scatter(np.median(vals),y,c=o,marker='D',s=38,label='Median change' if i==0 else None,zorder=4)
a.set(ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=['43 seats','87 seats','130 seats'],xticks=np.arange(-.30,.21,.1),xlim=(-.31,.21),xlabel='Difference in agreement (candidate-count quotas minus global ranking)')
a.yaxis.grid(False);a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.23))
save(fig,6)

