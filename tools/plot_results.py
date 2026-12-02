"""Plot frozen reported or full-campaign results; never run a model or simulator."""
from pathlib import Path
import argparse
import json
import os

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'tmp/cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter,NullLocator

LABELS={'proposed_paired_evidence':'Proposed','cosmo2026':'CoSMO','reevo2024':'ReEvo',
        'coupleevo2026':'CoupleEvo','power4_control':'Power4','proposed_without_paired_evidence':'No pair'}
COLORS=dict(zip(LABELS,['#0072B2','#D55E00','#009E73','#CC79A7','#666666','#E69F00']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope',choices=['reported','full_campaign'],default='reported')
    a=p.parse_args();s=json.loads((ROOT/'results/archive/summary.json').read_text())
    methods=list(s['methodSummary'])
    if a.scope=='reported':methods=json.loads((ROOT/'configs/reporting_scope.json').read_text())['reportedMethods']
    means=s['methodSummary'];labels=[LABELS[m] for m in methods];colors=[COLORS[m] for m in methods]
    out=ROOT/'results/figures'/a.scope;out.mkdir(parents=True,exist_ok=True)
    label='Reported five-arm view: 1,560 episodes' if a.scope=='reported' else 'Full six-arm campaign: 1,920 episodes'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    def finish(fig,name):
        fig.text(.99,.002,label,ha='right',fontsize=6,color='#666666')
        for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=220,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,key,title in zip(axes,['criticalCompletion','ordinaryCompletion'],['Critical tasks','Ordinary tasks']):
        values=[100*means[m][key] for m in methods];ax.bar(labels,values,color=colors)
        ax.set(ylim=(0,100),ylabel='On time / all offered (%)',title=title);ax.tick_params(axis='x',rotation=25)
        for i,v in enumerate(values):ax.text(i,v+1,f'{v:.1f}',ha='center',fontsize=8)
    finish(fig,'01_completion')
    comparisons=[c for c in s['comparisons'] if c['baseline'] in methods]
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for i,c in enumerate(comparisons):
        v=c['criticalCompletion'];lo,hi=np.array(v['ci95'])*100
        ax.plot([lo,hi],[i,i],color='#555555',lw=2);ax.plot(v['difference']*100,i,'o',color='#555555')
        ax.annotate(f'Holm p={c["criticalHolmP"]:.3g}',(hi,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
    ax.axvline(0,color='black',ls='--',lw=.8);ax.margins(x=.5)
    ax.set_yticks(range(len(comparisons)),[LABELS[c['baseline']] for c in comparisons]);ax.invert_yaxis()
    ax.set(xlabel='Proposed minus comparator: critical completion (percentage points)',
           title='95% intervals; original four-comparison adjustment retained')
    finish(fig,'02_primary_contrasts')
    rows=[]
    for path in sorted((ROOT/'results/archive/test').glob('case-*.json')):rows+=json.loads(path.read_text())['rows']
    cases={row['caseIndex']:row for row in rows}
    heat=np.array([[100*s['perCase'][str(i)][m]['criticalCompletion'] for m in methods] for i in range(12)])
    fig,ax=plt.subplots(figsize=(8,6),layout='constrained');im=ax.imshow(heat,cmap='cividis',vmin=0,vmax=100,aspect='auto')
    ax.set_xticks(range(len(methods)),labels)
    ax.set_yticks(range(12),[f'{cases[i]["vehiclesRequested"]} / {cases[i]["load"]:.1f} / {cases[i]["telemetryIpBytesPerSecond"]}' for i in range(12)])
    ax.set_ylabel('Vehicles / offered load / budget (IPv4 bytes/s)')
    for i in range(12):
        for j in range(len(methods)):ax.text(j,i,f'{heat[i,j]:.1f}',ha='center',va='center',color='black' if heat[i,j]>60 else 'white',fontsize=8)
    fig.colorbar(im,ax=ax,label='Critical completion (%)',shrink=.8);finish(fig,'03_all_scenarios')
    fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained')
    for m in methods:
        for seed in ([None] if m=='power4_control' else [91001,91002,91003]):
            own=[r for r in rows if r['methodId']==m and r['policySeed']==seed]
            ax.scatter(np.mean([r['metrics']['telemetryIpBytesPerSecond'] for r in own]),
                100*np.mean([r['metrics']['criticalCompletion'] for r in own]),color=COLORS[m],marker='x',s=35,alpha=.7)
        ax.scatter(means[m]['telemetryIpBytesPerSecond'],100*means[m]['criticalCompletion'],color=COLORS[m],s=90,label=LABELS[m],edgecolor='white')
    ax.set(xlabel='Mean transmitted telemetry IPv4 bytes/s',ylabel='Critical on-time completion (%)',title='Development seeds (crosses) and method means (circles)')
    ax.legend(ncol=2,fontsize=8);finish(fig,'04_signaling_tradeoff')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True,sharey=True)
    for ax,(density,load) in zip(axes.flat,[(75,.7),(75,1.2),(150,.7),(150,1.2)]):
        indices=[i for i in range(12) if cases[i]['vehiclesRequested']==density and cases[i]['load']==load]
        for m in methods:ax.plot([cases[i]['telemetryIpBytesPerSecond'] for i in indices],
            [100*s['perCase'][str(i)][m]['criticalCompletion'] for i in indices],marker='o',ms=3,color=COLORS[m],label=LABELS[m])
        ax.set_xscale('log');ax.set_xticks([240,960,3840],['240','960','3840'])
        ax.xaxis.set_minor_locator(NullLocator());ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set(title=f'{density} vehicles, load {load}',xlabel='Budget (IPv4 bytes/s)',ylabel='Critical completion (%)');ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,ncol=2);finish(fig,'05_budget_sensitivity')
    diagnostics=json.loads((ROOT/'results/archive/generation_audit.json').read_text())['rows']
    llm=[m for m in methods if m not in ['cosmo2026','power4_control']];llabels=[LABELS[m] for m in llm]
    valid=[];invalid=[];changed=[]
    for m in llm:
        own=[r for r in diagnostics if r['method']==m]
        valid.append(sum(r['validGenerated'] for r in own));invalid.append(sum(r['invalidGenerated'] for r in own));changed.append(sum(r['nonSeedRankingCandidates'] for r in own))
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    axes[0].bar(llabels,valid,color='#0072B2',label='Valid');axes[0].bar(llabels,invalid,bottom=valid,color='#D55E00',label='Invalid after repair')
    axes[0].legend(fontsize=8);axes[0].set_ylabel('Generated candidates, three seeds')
    axes[1].bar(llabels,changed,color=[COLORS[m] for m in llm]);axes[1].set_ylabel('Candidates with changed probe rankings')
    for ax in axes:ax.tick_params(axis='x',rotation=20)
    finish(fig,'06_generation_audit')
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,key,title in zip(axes,['completionTokens','inferenceWallSeconds'],['Decoded output tokens','Recorded request hours']):
        values=[sum(r[key] for r in s['developmentCosts'][m])/(3600 if key=='inferenceWallSeconds' else 1) for m in llm]
        ax.bar(llabels,values,color=[COLORS[m] for m in llm]);ax.set_ylabel(title);ax.tick_params(axis='x',rotation=20)
    finish(fig,'07_development_cost')
    print('PLOTS_READY',a.scope,14,'PNG/SVG files')


if __name__=='__main__':main()
