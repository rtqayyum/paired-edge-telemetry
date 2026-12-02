"""Publication figures derived only from the complete audited V2 matrix."""
from __future__ import annotations
import json
from pathlib import Path
import sys

from common import ROOT,require_hpc,save,sha
from controllers.program import Policy,seed_policy
from controllers.diagnostics import routing_signature

METHODS=['proposed_paired_evidence','cosmo2026','reevo2024','coupleevo2026','power4_control','proposed_without_paired_evidence']
LABELS=['Proposed','CoSMO','ReEvo','CoupleEvo','Power4','No pair']
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#666666','#E69F00']


def generated_candidates(candidates):
    """Each completed model generation counts once, at its original evaluation.

    CoupleEvo re-evaluates retained components with another partner and may
    carry forward their generated origin. Those panels are not new calls.
    """
    unique={}
    for item in candidates:
        origin=item.get('origin',{})
        if origin.get('kind')=='generated':
            unique.setdefault(origin['callReceiptSha256'],item)
    return list(unique.values())


def generation_audit():
    seed=seed_policy();reference=routing_signature(seed)
    rows=[]
    for method in [x for x in METHODS if x not in {'cosmo2026','power4_control'}]:
        for policy_seed in [91001,91002,91003]:
            directory=ROOT/'results/generation'/method/f'seed-{policy_seed}'
            data=json.loads((directory/'training_candidates.json').read_text())
            generated=generated_candidates(data['candidates'])
            valid=[x for x in generated if x['valid']]
            calls=[json.loads(p.read_text()) for p in (directory/'model_calls').glob('call-*.json')]
            selection=json.loads((directory/'selection.json').read_text())['selected']['candidate']
            signatures=[routing_signature(Policy(x['document'])) for x in valid]
            rows.append(dict(method=method,policySeed=policy_seed,generatedCandidates=len(generated),
                validGenerated=len(valid),invalidGenerated=len(generated)-len(valid),
                repairCalls=sum(call['identity']['label'].endswith('_repair') for call in calls),
                nonSeedRankingCandidates=sum(x!=reference for x in signatures),
                rankingVariants=len(set(signatures)),
                selectedExactSeedScore=selection['document']['dispatch']['score']==seed.document['dispatch']['score'],
                selectedSameProbeRankings=routing_signature(Policy(selection['document']))==reference,
                selectedPolicySha256=selection['policySha256']))
    value=dict(status='PASS',rows=rows,
        note='Generated candidates exclude seed and retained-component re-evaluations. Ranking equivalence refers only to 128 fixed synthetic histories, not all reachable states or measured performance.')
    save(ROOT/'results/generation_audit.json',value)
    return value


def main():
    require_hpc()
    from result_audit import load_audit
    summary,registration,complete=load_audit(ROOT)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    directory=ROOT/'results/figures';directory.mkdir(parents=True,exist_ok=True)
    files=[]
    def finish(fig,name):
        for ext in ['pdf','png','svg']:
            path=directory/(name+'.'+ext);fig.savefig(path,dpi=250,bbox_inches='tight');files.append(path)
        plt.close(fig)
    means=summary['methodSummary'];x=np.arange(6)
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.7),layout='constrained')
    for axis,metric,title in zip(axes,['criticalCompletion','ordinaryCompletion'],['Critical tasks','Ordinary tasks']):
        values=[100*means[m][metric] for m in METHODS]
        axis.bar(x,values,color=COLORS);axis.set_xticks(x,LABELS,rotation=30,ha='right')
        axis.set_ylim(0,100);axis.set_ylabel('On time / all offered (%)');axis.set_title(title)
        for index,v in enumerate(values): axis.text(index,v+1,f'{v:.1f}',ha='center',fontsize=8)
    finish(fig,'01_completion')
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for index,row in enumerate(summary['comparisons']):
        mean=row['criticalCompletion']['difference']*100;lo,hi=np.array(row['criticalCompletion']['ci95'])*100
        color='#0072B2' if row['overallImprovementSupported'] else '#555555'
        ax.plot([lo,hi],[index,index],color=color,lw=2);ax.plot(mean,index,'o',color=color)
        ax.annotate(f'Holm p={row["criticalHolmP"]:.3g}',(hi,index),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
    ax.axvline(0,color='black',ls='--',lw=.8)
    ax.set_yticks(range(4),[LABELS[METHODS.index(r['baseline'])] for r in summary['comparisons']]);ax.invert_yaxis()
    ax.margins(x=.4);ax.set_xlabel('Proposed minus comparator: critical completion (percentage points)')
    ax.set_title('Registered paired contrasts with 95% crossed-bootstrap intervals')
    finish(fig,'02_primary_contrasts')
    per=summary['perCase'];cases={r['caseIndex']:r for r in registration['rows']}
    heat=np.array([[100*per[str(i)][m]['criticalCompletion'] for m in METHODS] for i in range(12)])
    fig,ax=plt.subplots(figsize=(8.2,6.4),layout='constrained')
    image=ax.imshow(heat,cmap='cividis',vmin=0,vmax=100,aspect='auto')
    ax.set_xticks(x,LABELS);ax.set_yticks(range(12),[f'{cases[i]["vehiclesRequested"]} / {cases[i]["load"]:.1f} / {cases[i]["telemetryIpBytesPerSecond"]}' for i in range(12)])
    ax.set_ylabel('Vehicles / offered load / budget (IPv4 bytes/s)')
    for i in range(12):
        for j in range(6): ax.text(j,i,f'{heat[i,j]:.1f}',ha='center',va='center',color='black' if heat[i,j]>60 else 'white',fontsize=8)
    fig.colorbar(image,ax=ax,label='Critical completion (%)',shrink=.8)
    finish(fig,'03_all_scenarios')
    rows=[]
    for i in range(36): rows+=json.loads((ROOT/'results/test'/f'case-{i:02}.json').read_text())['rows']
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout='constrained')
    for method,label,color in zip(METHODS,LABELS,COLORS):
        for seed in ([None] if method=='power4_control' else [91001,91002,91003]):
            own=[r for r in rows if r['methodId']==method and r['policySeed']==seed]
            ax.scatter(np.mean([r['metrics']['telemetryIpBytesPerSecond'] for r in own]),
                100*np.mean([r['metrics']['criticalCompletion'] for r in own]),color=color,marker='x',s=35,alpha=.7)
        ax.scatter(means[method]['telemetryIpBytesPerSecond'],100*means[method]['criticalCompletion'],color=color,s=90,label=label,edgecolor='white')
    ax.set_xlabel('Mean transmitted telemetry IPv4 bytes/s');ax.set_ylabel('Critical on-time completion (%)')
    ax.set_title('Seed-level outcomes (crosses) and method means (circles)');ax.legend(ncol=2,fontsize=8)
    finish(fig,'04_signaling_tradeoff')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True,sharey=True)
    for ax,(density,load) in zip(axes.flat,[(75,.7),(75,1.2),(150,.7),(150,1.2)]):
        indices=[i for i in range(12) if cases[i]['vehiclesRequested']==density and cases[i]['load']==load]
        for method,label,color in zip(METHODS,LABELS,COLORS):
            ax.plot([cases[i]['telemetryIpBytesPerSecond'] for i in indices],
                [100*per[str(i)][method]['criticalCompletion'] for i in indices],marker='o',ms=3,color=color,label=label)
        ax.set_xscale('log');ax.set_xticks([240,960,3840],['240','960','3840']);ax.set_title(f'{density} vehicles, load {load}')
        ax.set_xlabel('Budget (IPv4 bytes/s)');ax.set_ylabel('Critical completion (%)');ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,ncol=2);finish(fig,'05_budget_sensitivity')
    audit=generation_audit();llm=[m for m in METHODS if m not in {'cosmo2026','power4_control'}]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    valid=[];invalid=[];routes=[]
    for method in llm:
        own=[r for r in audit['rows'] if r['method']==method]
        valid.append(sum(r['validGenerated'] for r in own));invalid.append(sum(r['invalidGenerated'] for r in own))
        routes.append(sum(r['nonSeedRankingCandidates'] for r in own))
    labels=[LABELS[METHODS.index(m)] for m in llm]
    axes[0].bar(labels,valid,label='Valid',color='#0072B2');axes[0].bar(labels,invalid,bottom=valid,label='Invalid after repair',color='#D55E00')
    axes[0].set_ylabel('Generated candidates, all three seeds');axes[0].legend(fontsize=8)
    axes[1].bar(labels,routes,color=[COLORS[METHODS.index(m)] for m in llm]);axes[1].set_ylabel('Valid candidates with non-seed probe rankings')
    for ax in axes: ax.tick_params(axis='x',rotation=25)
    finish(fig,'06_generation_audit')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key,title in zip(axes,['completionTokens','inferenceWallSeconds'],['Generated output tokens','Inference wall hours']):
        values=[sum(r[key] for r in summary['developmentCosts'][m])/(3600 if key=='inferenceWallSeconds' else 1) for m in llm]
        ax.bar(labels,values,color=[COLORS[METHODS.index(m)] for m in llm]);ax.set_ylabel(title);ax.tick_params(axis='x',rotation=25)
    finish(fig,'07_development_cost')
    save(directory/'manifest.json',dict(status='PASS',summarySha256=complete['summarySha256'],
        registrationSha256=complete['registrationSha256'],generationAuditSha256=sha(ROOT/'results/generation_audit.json'),
        files={p.name:sha(p) for p in files},
        note='Seven figures in PDF, PNG and SVG. All six arms and all twelve scenarios are included; scenario plots are descriptive.'))
    print('PUBLICATION_FIGURES_COMPLETE',len(files),'files',flush=True)

if __name__=='__main__': main()
