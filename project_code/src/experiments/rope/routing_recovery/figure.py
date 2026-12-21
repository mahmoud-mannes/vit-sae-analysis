"""Regenerate the discussion figure from the checked tables."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
def table(file):
    with open(file+'.csv') as f:return list(csv.DictReader(f))
def find(rows,**kw):
    hits=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    assert len(hits)==1,(len(hits),kw)
    return hits[0]
def interval(rows,**kw):
    r=find(rows,**kw)
    return [float(r[k]) for k in ['estimate','low','high']]
def dense(model,c='M-CZ',win='recover',size=224,n=768):
    return interval(d,model=model,region='all',contrast=c,window=win,size=size,n=n)
def classification(model,c,win):
    return interval(a,model=model,contrast=c,window=win,metric='acc_pp')
d=table('dense_effects')
a=table('classification_effects')
s=table('spatial')
ink='#162636'
muted='#475a68'
colors={'small':'#00746D','base':'#BE5118'}
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(2,2,figsize=(12.2,8.55))
fig.subplots_adjust(left=.145,right=.975,top=.803,bottom=.145,wspace=.38,hspace=.82)
fig.text(.03,.935,'Which attention pathway restores task performance?',fontsize=20,weight='bold')
fig.text(.03,.887,'RoPE disabled in blocks 0–5 during recovery     /     Six RB-7 heads per model     /     Row edits',fontsize=11,color=muted)
legend=[Line2D([],[],marker='o',ls='none',color=c,label=label,markersize=8) for c,label in zip(colors.values(),['ViT-S','ViT-B'])]
fig.legend(handles=legend,ncol=2,loc='center right',bbox_to_anchor=(.98,.895),frameon=False)
def style(ax,title,axis):
    ax.set_title(title,loc='left',weight='bold',fontsize=12,pad=14)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color='#DBE3E7',lw=.8)
    ax.tick_params(length=0,pad=6)
for i,(title,get,measure) in enumerate([('A    Pet segmentation  ·  768 images',dense,'mIoU points'),('B    ImageNet repack  ·  1,024 images',classification,'top-1 points')]):
    ax=axes[0,i]
    style(ax,title,'x')
    ax.axvline(0,color=muted,linewidth=.8)
    xmax=0
    for j,(name,c) in enumerate(colors.items()):
        for k,(contrast,window) in enumerate([('M-CZ','recover'),('control_M-CZ','recover'),('M-CZ','intact')]):
            mean,lo,hi=get(name,contrast,window)
            y=2-k+.12-j*.24
            xmax=max(xmax,hi)
            ax.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],marker='o',c=c,capsize=3,lw=1.6,ms=6)
            ax.annotate(f'{mean:+.1f}',(hi,y),xytext=(6,0),textcoords='offset points',va='center',color=c,fontsize=9,weight='bold')
    ax.set_yticks([2,1,0],['Recovery','Matched heads','Early RoPE intact'])
    ax.set_ylim(-.43,2.43)
    ax.set_xlim(-.09*xmax,1.20*xmax)
    ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    ax.set_xlabel('Patch mixing minus CLS weight  ('+measure+')',labelpad=8)
ax=axes[1,0]
style(ax,'C    Same 256 pet images across resolutions','y')
for j,(name,c) in enumerate(colors.items()):
    y,l,h=np.array([dense(name,size=res,n=256) for res in [224,320,448]]).T
    ax.errorbar(np.arange(3)+.035*(2*j-1),y,yerr=[y-l,h-y],color=c,marker='o',lw=1.8,capsize=3)
ax.axhline(0,c=muted,lw=.8)
ax.set_xticks(range(3),['224','320','448'])
ax.set_xlim(-.28,2.28)
ax.set_xlabel('Input side  (pixels)',labelpad=8)
ax.set_ylabel('Recovery gap  (mIoU points)',labelpad=8)
ax=axes[1,1]
style(ax,'D    Shuffled patches  ·  512 images','y')
for j,(name,c) in enumerate(colors.items()):
    vals=[float(find(s,model=name,arm='recover_'+k,split='full')['ssdc']) for k in ['none','cz','m','clean']]
    ax.bar(np.arange(4)+.17*(2*j-1),vals,.32,color=c)
ax.set_xticks(range(4),['Neither','CLS weight','Patch mixing','Unedited'])
ax.set_ylabel('Block 11 input SSDC',labelpad=8)
ax.set_xlabel('Component restored during recovery',labelpad=8)
fig.text(.032,.052,'A–C show paired 95% image bootstrap intervals. Matched heads average three control groups. D measures spatial similarity,',fontsize=9.4,color=muted)
fig.text(.032,.028,'which can change independently of downstream performance. Both models use the same fixed set of images within each comparison.',fontsize=9.4,color=muted)
fig.savefig('results.png',dpi=170,facecolor='white')
