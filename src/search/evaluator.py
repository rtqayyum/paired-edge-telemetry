"""Common packet evaluator and charged intervention evidence for LLM methods."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import random

from common import ROOT,save
from controllers.program import Policy
from network.episode import execute


def aggregate(rows):
    return dict(critical=sum(row['critical'] for row in rows)/len(rows),
                ordinary=sum(row['ordinary'] for row in rows)/len(rows),
                telemetry=sum(row['telemetry'] for row in rows)/len(rows),rows=rows)


def outcome(result,case,environment):
    values=result['metrics']
    return dict(caseIndex=case,environmentId=environment,critical=values['criticalCompletion'],
        ordinary=values['ordinaryCompletion'],telemetry=values['telemetryIpBytesPerSecond'],
        directory=result['directory'])


class Evaluator:
    def __init__(self,method,seed,directory,delay):
        self.method=method; self.seed=seed; self.directory=Path(directory); self.delay=delay
        self.path=self.directory/'evaluation_budget.json'
        self.budget=json.loads(self.path.read_text()) if self.path.exists() else dict(panels={},pairs={})
        self.pair_cases=random.Random(seed).sample(range(12),8)

    def _check(self):
        used=12*len(self.budget['panels'])+2*len(self.budget['pairs'])
        if used>256: raise RuntimeError('Training simulation allowance exhausted')
        self.budget['chargedTrainingEpisodeSlots']=used
        save(self.path,self.budget)

    def reserve_panel(self,slot):
        self.budget['panels'].setdefault(str(slot),dict(reserved=12))
        self._check()

    def panel(self,policy,origin,slot):
        rows=[]
        for case in range(12):
            result=execute(case,'train',0,method=self.method,program=policy,origin=origin,delay=self.delay,
                run_tag=f'{self.method}-{self.seed}-panel-{slot}')
            rows.append(outcome(result,case,0))
        result=aggregate(rows)
        save(self.directory/f'panel-{slot:03}.json',result)
        return result

    def failures(self,candidate):
        result=[]
        worst=sorted(candidate['rows'],key=lambda x:.8*x['critical']+.2*x['ordinary'])[:2]
        for row in worst:
            dispatch={}
            with gzip.open(ROOT/row['directory']/'events.jsonl.gz','rt') as stream:
                for line in stream:
                    event=json.loads(line); request=event['request']
                    if request['op']=='dispatch':
                        dispatch[request['taskId']]=dict(observation=request['obs'],cachedServers=request['servers'])
                    elif request['op']=='terminal':
                        observed=dispatch.pop(request['taskId'],None)
                        if observed and request['status']!='success':
                            result.append(dict(caseIndex=row['caseIndex'],outcome=request['status'],
                                critical=request['critical'],observedBeforeDecision=observed))
                            break
        return result

    def pair(self,candidate,index):
        if not 0<=index<8: raise ValueError('Unexpected intervention number')
        self.budget['pairs'].setdefault(str(index),dict(reserved=2))
        self._check()
        case=self.pair_cases[index]; server=1+index%3; desired=20+4*index
        baseline=next(row for row in candidate['rows'] if row['caseIndex']==case)
        ordinal=0; selected=None
        with gzip.open(ROOT/baseline['directory']/'events.jsonl.gz','rt') as stream:
            for line in stream:
                request=json.loads(line)['request']
                if request['op']=='report' and request['server']==server:
                    ordinal+=1
                    if request['time']>=desired:
                        selected=ordinal; break
        if selected is None: raise RuntimeError('Prespecified intervention event absent')
        results=[]
        for send in [True,False]:
            results.append(execute(case,'train',0,method=self.method,
                program=Policy(candidate['document']),origin=candidate['origin'],delay=self.delay,
                intervention=dict(server=server,decision=selected,send=send),
                run_tag=f'{self.method}-{self.seed}-pair-{index}'))
        refresh,hold=results
        a,b=refresh['observer']['intervention'],hold['observer']['intervention']
        if a['prefixSha256']!=b['prefixSha256']:
            raise RuntimeError('Intervention pair histories do not match')
        difference=lambda key:refresh['metrics'][key]-hold['metrics'][key]
        card=dict(caseIndex=case,server=server,decision=selected,time=a['time'],
            observableServerState=a['observation'],preInterventionPrefixSha256=a['prefixSha256'],
            deltaCritical=difference('criticalCompletion'),deltaOrdinary=difference('ordinaryCompletion'),
            deltaTelemetryIpBytes=difference('controlIpBytesSent'),
            measuredDeltaUtility=.8*difference('criticalCompletion')+.2*difference('ordinaryCompletion'),
            refreshDirectory=refresh['directory'],holdDirectory=hold['directory'],
            rule='Full measured continuations; control cost and delay are included. No benefit is assumed.')
        save(self.directory/f'pair-{index:02}.json',card)
        return card

    def validate(self,candidates):
        evaluated=[]
        for index,candidate in enumerate(candidates[:2]):
            rows=[]
            for case in range(12):
                for environment in [0,1]:
                    result=execute(case,'validation',environment,method=self.method,
                        program=Policy(candidate['document']),origin=candidate['origin'],delay=self.delay,
                        run_tag=f'{self.method}-{self.seed}-validate-{index}')
                    rows.append(outcome(result,case,environment))
            metrics=aggregate(rows)
            evaluated.append(dict(candidate=candidate,metrics=metrics,
                score=.8*metrics['critical']+.2*metrics['ordinary']))
        chosen=sorted(evaluated,key=lambda x:(-x['score'],-x['metrics']['ordinary'],
                      x['metrics']['telemetry'],x['candidate']['policySha256']))[0]
        result=dict(methodId=self.method,policySeed=self.seed,selected=chosen,
                    validationCandidates=evaluated,trainingBudget=self.budget)
        save(self.directory/'selection.json',result)
        return result
