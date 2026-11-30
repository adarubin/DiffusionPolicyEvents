"""Regenerate static scientific figures from published counts. No model execution."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/robustness_20261130'
OUT=ROOT/'assets/robustness';OUT.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((DATA/'spatial_ablation.csv').open()))
bands=['0-3','3-6','6-9','9-12','12-18']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
def values(arm):return [float(r['success_pct']) for r in rows if r['arm']==arm]
def finish(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=190,bbox_inches='tight')
    svg=OUT/f'{name}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8',newline='\n')
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
for ax,arms,title in [
 (axes[0],[('rgb_original','RGB reference','#245c86'),('events_original','Events baseline','#d38321'),('events_test_jitter','Events + test jitter','#7f6ab0'),('events_stage4_50','Events train+test jitter','#1c9d91')],'1  Active sensing: a partial recovery'),
 (axes[1],[('rgb_original','RGB reference','#245c86'),('events_stage4_50','Events Stage4, 50 ms','#a1a8ad'),('events_full_50','Events full encoder, 50 ms','#1c9d91'),('events_full_200','Events full encoder, 200 ms','#bc6178')],'2  Encoder adaptation: a larger gain')]:
    for arm,label,color in arms:ax.plot(bands,values(arm),label=label,color=color,marker='o',lw=2.2,ms=5)
    ax.set(title=title,xlabel='Initial cube XY displacement (cm)',ylabel='Sustained success (%)',ylim=(-3,105));ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,fontsize=8.5)
fig.suptitle('Closed-loop Lift robustness: matched spatial development cases',weight='bold',fontsize=15)
fig.supxlabel('150 episodes per band/arm · three fixed training seeds · descriptive rates, no new confidence intervals',fontsize=9)
finish(fig,'robustness_overview')

fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for arm,label,color in [('events_stage4_50','50 ms','#7c8c9c'),('events_stage4_100','100 ms','#df9d45'),('events_stage4_200','200 ms','#287d91')]:axes[0].plot(bands,values(arm),marker='o',label=label,color=color,lw=2)
axes[0].set(title='Longer windows: small, non-uniform gains',xlabel='Initial cube XY displacement (cm)',ylabel='Sustained success (%)',ylim=(-3,105));axes[0].legend(frameon=False);axes[0].grid(axis='y',alpha=.2)
for i,(seed,old,new) in enumerate(zip([42,43,44],[89,87,94],[122,115,122])):
    axes[1].bar(i-.17,old/2.5,.32,color='#a1a8ad',label='Stage4' if i==0 else None)
    axes[1].bar(i+.17,new/2.5,.32,color='#1c9d91',label='Full ResNet18' if i==0 else None)
    axes[1].text(i+.17,new/2.5+1,f'{new}/250',ha='center',fontsize=9)
axes[1].set(title='Full encoder: improvement in all three seeds',xticks=range(3),xticklabels=['42','43','44'],xlabel='Training seed',ylabel='Sustained success (%)',ylim=(0,65));axes[1].legend(frameon=False);axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
fig.supxlabel('Train+test jitter · fixed 4,500 updates · same exposed reset groups · synthetic Events',fontsize=9)
finish(fig,'window_and_encoder')

cont=list(csv.DictReader((DATA/'continuation_seed42_250.csv').open()))[:5]
fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
for key,label,color,offset in [('rgb_pct','RGB reference','#245c86',-.25),('events4500_pct','Events full 50 ms: 4,500','#9ca6ae',0),('events7500_pct','Events full 50 ms: 7,500','#1c9d91',.25)]:
    bars=ax.bar([i+offset for i in range(5)],[float(r[key]) for r in cont],.23,label=label,color=color)
    ax.bar_label(bars,fmt='%.0f',fontsize=8,padding=2)
ax.set(xticks=range(5),xticklabels=bands,xlabel='Initial cube XY displacement (cm)',ylabel='Sustained success (%)',ylim=(0,115),title='Longer training: seed 42, same 250 cases');ax.legend(frameon=False,ncols=3,fontsize=9,loc='upper right');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.supxlabel('4,500: 122/250 (48.8%) → 7,500: 144/250 (57.6%) · 10,000 evaluation still running at snapshot',fontsize=9)
finish(fig,'continuation_seed42')
print('Generated 3 figure sets (PNG/SVG/PDF) from published CSVs.')
