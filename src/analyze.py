"""Audit the complete registered matrix and report all comparisons on HPC."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import ROOT,config,require_hpc,save,sha
from registration import confirmation
from search.qwen import validate_terminal,charged_tokens


def holm(values):
    order=np.argsort(values); result=np.zeros(len(values)); last=0.
    for rank,index in enumerate(order):
        last=max(last,min(1.,(len(values)-rank)*values[index])); result[index]=last
    return result.tolist()


def main():
    require_hpc(); registration=confirmation(); document=config()
    rows=[]; expected={row['rowId']:row for row in registration['rows']}
    for index in range(36):
        path=ROOT/'results/test'/f'case-{index:02}.json'
        done=json.loads(path.with_suffix('.done').read_text())
        data=json.loads(path.read_text())
        if done['status']!='PASS' or done['resultSha256']!=sha(path) or data['registrationSha256']!=sha(ROOT/'registration.json'):
            raise RuntimeError('Incomplete or changed confirmation array task')
        rows+=data['rows']
    if len(rows)!=1920 or len({row['rowId'] for row in rows})!=1920 or {row['rowId'] for row in rows}!=set(expected):
        raise RuntimeError('Confirmation matrix has missing, duplicate or unexpected cells')
    for row in rows:
        planned=expected[row['rowId']]
        if any(row[key]!=value for key,value in planned.items()): raise RuntimeError('Test metadata differs from registration')
        directory=ROOT/row['directory']; episode=json.loads((directory/'result.json').read_text())
        if episode['metrics']!=row['metrics'] or episode['identity']['split']!='test' or episode['identity']['learning']:
            raise RuntimeError('Test episode is inconsistent or used training')
        if episode['identity']['binarySha256']!=registration['binarySha256']:
            raise RuntimeError('A confirmation episode used another packet engine')
        if episode['identity']['actuationDelaySeconds']!=registration['actuationDelaySeconds']:
            raise RuntimeError('Controller timing differs between methods')
        for name,expected_hash in episode['rawFiles'].items():
            if sha(directory/name)!=expected_hash: raise RuntimeError('Raw confirmation artifact changed')
    methods=document['methodIds']
    metrics=['criticalCompletion','ordinaryCompletion','telemetryIpBytesPerSecond','responseCoverage','meanPolicyAndIpcTimeUs']
    cube={metric:{method:np.full((12,3,10),np.nan) for method in methods} for metric in metrics}
    aliases={}
    for row in rows:
        method=row['methodId']; case=row['caseIndex']; environment=row['environmentId']
        policies=range(3) if method=='power4_control' else [row['policyReplicate']]
        for metric in metrics:
            for policy in policies: cube[metric][method][case,policy,environment]=row['metrics'][metric]
        aliases.setdefault(row['policySha256'],set()).add(method)
    if any(not np.isfinite(values).all() for metric in cube.values() for values in metric.values()):
        raise RuntimeError('Non-finite metric or missing repeated-measures cell')
    rng=np.random.default_rng(20261122); iterations=10000
    policy_indices=rng.integers(0,3,size=(iterations,3))
    environment_indices=rng.integers(0,10,size=(iterations,10))
    proposed='proposed_paired_evidence'; comparisons=[]
    for baseline in document['analysis']['comparisons']:
        values={}
        for metric in ['criticalCompletion','ordinaryCompletion']:
            paired=(cube[metric][proposed]-cube[metric][baseline]).mean(axis=0)
            observed=float(paired.mean())
            draws=paired[policy_indices[:,:,None],environment_indices[:,None,:]].mean(axis=(1,2))
            centered=draws-observed
            values[metric]=dict(difference=observed,ci95=np.quantile(draws,[.025,.975]).tolist(),
                pTwoSided=float((1+np.count_nonzero(np.abs(centered)>=abs(observed)))/(iterations+1)),
                ordinarySimultaneousLower=float(np.quantile(draws,.05/4)))
        comparisons.append(dict(baseline=baseline,**values))
    adjusted=holm([item['criticalCompletion']['pTwoSided'] for item in comparisons])
    for item,pvalue in zip(comparisons,adjusted):
        item['criticalHolmP']=pvalue
        item['overallImprovementSupported']=bool(item['criticalCompletion']['difference']>0 and pvalue<.05
            and item['ordinaryCompletion']['ordinarySimultaneousLower']>-.02)
    method_summary={method:{metric:float(cube[metric][method].mean()) for metric in metrics} for method in methods}
    for method in methods:
        own=[row for row in rows if row['methodId']==method]
        responding=[row for row in own if row['metrics']['responseCount']>0]
        method_summary[method]['meanRespondingLatencySeconds']=float(np.mean([row['metrics']['meanResponseLatency'] for row in responding])) if responding else None
        method_summary[method]['meanPerRunRespondingP95Seconds']=float(np.mean([row['respondingLatencyQuantiles']['0.95'] for row in responding])) if responding else None
    development_costs={}
    for method in document['llmMethodIds']:
        records=[]
        for policy_seed in document['replication']['policySeeds']:
            directory=ROOT/'results/generation'/method/f'seed-{policy_seed}'
            calls=[json.loads(path.read_text()) for path in sorted((directory/'model_calls').glob('call-*.json'))]
            for call in calls: validate_terminal(call)
            budget=json.loads((directory/'evaluation_budget.json').read_text())
            records.append(dict(policySeed=policy_seed,modelCalls=len(calls),
                completionTokens=sum(call['completionTokens'] for call in calls),
                promptTokens=sum(call.get('response',{}).get('usage',{}).get('prompt_tokens',0) for call in calls),
                inferenceWallSeconds=sum(call['wallSeconds'] for call in calls if call.get('wallSeconds') is not None),
                contextRejectedRequests=sum(call['status']=='REJECTED_CONTEXT' for call in calls),
                chargedCompletionTokenCredits=sum(charged_tokens(call) for call in calls),
                unknownRequestDurationCount=sum(call.get('wallSeconds') is None for call in calls),
                chargedTrainingEpisodeSlots=budget['chargedTrainingEpisodeSlots']))
        development_costs[method]=records
    development_costs['cosmo2026']=dict(independentRuns=36,encoderCollectionEpisodes=720,
        jointTrainingEpisodes=2880,encoderEpochsPerRun=50,
        note='Specialized per scenario and development seed; training cost is larger and reported separately.')
    per_case={str(case):{method:{metric:float(cube[metric][method][case].mean()) for metric in metrics}
              for method in methods} for case in range(12)}
    shared=[dict(policySha256=fingerprint,methods=sorted(labels)) for fingerprint,labels in aliases.items() if len(labels)>1]
    summary=dict(status='PASS',physicalTestRuns=1920,registrationSha256=sha(ROOT/'registration.json'),
        methodSummary=method_summary,perCase=per_case,comparisons=comparisons,identicalPolicyAliases=shared,
        developmentCosts=development_costs,
        uncertainty='Paired crossed bootstrap over three development seeds and ten shared environments; twelve fixed scenario strata',
        ordinaryGuard='One-sided Bonferroni lower bounds across four comparisons; margin -2 percentage points',
        scope='One archived Dubai map; simulated NR access with static initial associations; comparator algorithms are disclosed adaptations')
    save(ROOT/'results/summary.json',summary)
    lines=['# Registered telemetry and dispatch results','',
        'Audit: PASS. Complete fixed matrix: 1920 physical held-out episodes. All methods are reported.','',
        '| Method | Critical completion | Ordinary completion | Telemetry IP bytes/s | Response coverage |',
        '| --- | ---: | ---: | ---: | ---: |']
    for method in methods:
        item=method_summary[method]
        lines.append(f'| {method} | {100*item["criticalCompletion"]:.3f}% | {100*item["ordinaryCompletion"]:.3f}% | {item["telemetryIpBytesPerSecond"]:.2f} | {100*item["responseCoverage"]:.3f}% |')
    lines += ['','Latency is conditional on a response and must be read alongside coverage. The JSON summary reports the mean of responding-run means and the mean of per-run p95 values; these are not pooled latency quantiles.']
    lines += ['','Primary comparisons use the prespecified paired bootstrap and Holm adjustment. Ordinary-service guard uses simultaneous lower bounds.','']
    for item in comparisons:
        delta=100*item['criticalCompletion']['difference']
        lines.append(f'- Proposed minus {item["baseline"]}: critical difference {delta:+.3f} percentage points; adjusted p={item["criticalHolmP"]:.5f}; joint improvement criteria met: {item["overallImprovementSupported"]}.')
    if shared: lines += ['','Identical executable policy fingerprints occur across method labels. These aliases do not establish a distinct LLM policy contribution.']
    lines += ['','Results apply to the registered simulated conditions. Original-paper numbers are literature context and are not mixed with these measurements.']
    (ROOT/'results/REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    names=['Proposed','CoSMO','ReEvo','CoupleEvo','Power4','No paired evidence']
    for axis,metric,title in zip(axes,['criticalCompletion','ordinaryCompletion'],['Critical on-time completion','Ordinary on-time completion']):
        axis.bar(names,[100*method_summary[method][metric] for method in methods])
        axis.set_ylabel('Percent of all offered tasks'); axis.set_title(title)
        axis.tick_params(axis='x',rotation=35); axis.set_ylim(0,100)
    figure.savefig(ROOT/'results/completion.png',dpi=220)
    plt.close(figure)
    save(ROOT/'results/COMPLETE.json',dict(status='PASS',physicalTestRuns=1920,
        summarySha256=sha(ROOT/'results/summary.json'),reportSha256=sha(ROOT/'results/REPORT.md'),
        registrationSha256=sha(ROOT/'registration.json'),resultsReady=True))
    print('CAMPAIGN_COMPLETE: all registered results audited.',flush=True)


if __name__=='__main__': main()
