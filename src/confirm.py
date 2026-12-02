"""Freeze selected policies, prepare fresh held-out inputs and execute the fixed matrix."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import ROOT,config,require_hpc,save,sha
from controllers.cosmo import CoSMO
from controllers.program import Policy
from design import seed,test_rows
from mobility.prepare import prepare
from network.episode import execute
from registration import confirmation,development
from search.qwen import validate_terminal,charged_tokens


def freeze():
    registered=development()
    document=config(); selected={}; policies={}; max_p99=registered['initialActuationDelaySeconds']*1e6
    amendments=registered.get('developmentAmendments',[])
    for amendment in amendments: selected[amendment['path']]=amendment['sha256']
    for method in document['llmMethodIds']:
        policies[method]={}
        for policy_seed in document['replication']['policySeeds']:
            directory=ROOT/'results/generation'/method/f'seed-{policy_seed}'
            record=json.loads((directory/'selection.json').read_text())
            coverage=json.loads((directory/'operator_coverage.json').read_text())
            if coverage['status']!='PASS': raise RuntimeError('Search operator qualification did not pass')
            selected[str((directory/'operator_coverage.json').relative_to(ROOT))]=sha(directory/'operator_coverage.json')
            done=json.loads((directory/'done.json').read_text())
            if done['status']!='PASS' or done['selectionSha256']!=sha(directory/'selection.json'):
                raise RuntimeError('LLM selection completion is missing or changed')
            if record['developmentSha256']!=sha(ROOT/'development_registration.json'):
                raise RuntimeError('LLM selection used another development registration')
            program=record['selected']['candidate']
            if Policy(program['document']).sha256!=program['policySha256']:
                raise RuntimeError('Selected program fingerprint mismatch')
            call_files=sorted((directory/'model_calls').glob('call-*.json'))
            if not call_files or len(call_files)>64:
                raise RuntimeError('Invalid real-model call coverage')
            tokens=0
            for path in call_files:
                call=json.loads(path.read_text())
                validate_terminal(call)
                tokens+=charged_tokens(call)
                for name,value in call.get('resolutionEvidence',{}).get('files',{}).items(): selected[name]=value
                selected[str(path.relative_to(ROOT))]=sha(path)
            if tokens>131072: raise RuntimeError('Generated-token budget exceeded')
            for candidate in record['validationCandidates']:
                for row in candidate['metrics']['rows']:
                    episode=json.loads((ROOT/row['directory']/'result.json').read_text())
                    max_p99=max(max_p99,episode['metrics']['maxActorP99PolicyAndIpcUs'])
            name=str((directory/'selection.json').relative_to(ROOT)); selected[name]=sha(directory/'selection.json')
            policies[method][str(policy_seed)]=dict(selection=name,policySha256=program['policySha256'])
    policies['cosmo2026']={}
    for case in range(12):
        policies['cosmo2026'][str(case)]={}
        for policy_seed in document['replication']['policySeeds']:
            directory=ROOT/'results/cosmo'/f'case-{case:02}'/f'seed-{policy_seed}'
            record=json.loads((directory/'selection.json').read_text())
            done=json.loads((directory/'done.json').read_text())
            if done['selectionSha256']!=sha(directory/'selection.json') or record['developmentSha256']!=sha(ROOT/'development_registration.json'):
                raise RuntimeError('CoSMO selection is incomplete or changed')
            candidate=record['selected']; checkpoint=ROOT/candidate['checkpoint']
            if sha(checkpoint)!=candidate['checkpointSha256']: raise RuntimeError('Selected model checkpoint changed')
            import torch
            parameters=torch.load(checkpoint,map_location='cpu',weights_only=False)
            for group in ['encoder','task','update']:
                if any(not torch.isfinite(value).all() for value in parameters[group].values()):
                    raise RuntimeError('A selected CoSMO checkpoint contains non-finite parameters')
            for item in record['candidates']: max_p99=max(max_p99,item['maxActorP99PolicyAndIpcUs'])
            name=str((directory/'selection.json').relative_to(ROOT))
            selected[name]=sha(directory/'selection.json'); selected[candidate['checkpoint']]=sha(checkpoint)
            policies['cosmo2026'][str(case)][str(policy_seed)]=dict(selection=name,**candidate)
    delay=math.ceil(max_p99)/1e6
    registration=dict(status='CONFIRMATION_REGISTERED',studyId=document['studyId'],sources=registered['sources'],
        binarySha256=registered['binarySha256'],developmentSha256=sha(ROOT/'development_registration.json'),
        selectedFiles=selected,policies=policies,actuationDelaySeconds=delay,
        physicalTestRuns=1920,rows=list(test_rows(document)),
        developmentAmendments=amendments,
        timingRule='Common worst observed actor p99 across validation, floored by qualification; no held-out outcome used')
    path=ROOT/'registration.json'
    if path.exists():
        if json.loads(path.read_text())!=registration: raise RuntimeError('A different confirmation registration exists')
    else: save(path,registration)
    for environment in range(10): prepare('test',environment)
    save(ROOT/'results/confirmation_inputs.json',dict(status='PASS',registrationSha256=sha(path)))
    print('CONFIRMATION_FROZEN',1920,'runs; common delay',delay,flush=True)


def run_case(index):
    registration=confirmation(); document=config()
    rows=[row for row in registration['rows'] if row['arrayIndex']==index]
    if not rows: raise ValueError('Empty test array index')
    directory=ROOT/'results/test'; directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'case-{index:02}.json'
    output=json.loads(path.read_text()) if path.exists() else dict(registrationSha256=sha(ROOT/'registration.json'),rows=[])
    if output['registrationSha256']!=sha(ROOT/'registration.json'): raise RuntimeError('Test resume registration differs')
    done={row['rowId'] for row in output['rows']}
    for row in rows:
        if row['rowId'] in done: continue
        method=row['methodId']; policy_seed=row['policySeed']; model=None
        extra={}
        if method in document['llmMethodIds']:
            selected=registration['policies'][method][str(policy_seed)]
            record=json.loads((ROOT/selected['selection']).read_text())
            chosen=record['selected']['candidate']
            extra=dict(program=Policy(chosen['document']),origin=chosen['origin'])
        elif method=='cosmo2026':
            selected=registration['policies'][method][str(row['caseIndex'])][str(policy_seed)]
            model=CoSMO(policy_seed,row['telemetryIpBytesPerSecond'])
            model.load(ROOT/selected['checkpoint'])
            model.begin_episode(row['environmentSeeds']['control'],learning=False)
            extra=dict(runtime=model,fingerprint=model.fingerprint(),semantic=True)
            if extra['fingerprint']!=selected['policySha256']: raise RuntimeError('Loaded model differs from selected fingerprint')
        result=execute(row['caseIndex'],'test',row['environmentId'],method=method,
            delay=registration['actuationDelaySeconds'],run_tag='confirmation-'+row['rowId'],
            purpose='confirmation',**extra)
        if model and model.fingerprint()!=selected['policySha256']: raise RuntimeError('Evaluation changed CoSMO weights')
        output['rows'].append(dict(row,metrics=result['metrics'],directory=result['directory'],
            policySha256=result['identity']['policySha256'],wallSeconds=result['wallSeconds'],
            respondingLatencyQuantiles=result['observer']['respondingLatencyQuantiles']))
        save(path,output); done.add(row['rowId'])
        print('TEST_CELL_VERIFIED',index,len(done),'/',len(rows),flush=True)
    if done!={row['rowId'] for row in rows}: raise RuntimeError('Test array coverage mismatch')
    save(path.with_suffix('.done'),dict(status='PASS',runs=len(rows),resultSha256=sha(path)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['freeze','test'],required=True)
    parser.add_argument('--index',type=int,default=0)
    args=parser.parse_args(); require_hpc()
    if args.stage=='freeze': freeze()
    else:
        if not 0<=args.index<36: raise ValueError('Invalid confirmation array index')
        run_case(args.index)


if __name__=='__main__': main()
