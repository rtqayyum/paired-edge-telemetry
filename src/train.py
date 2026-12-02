"""Registered, resumable LLM search and CoSMO training/selection on HPC."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from common import ROOT,config,digest,require_hpc,save,sha
from controllers.cosmo import CoSMO
from design import cases,seed
from mobility.prepare import prepare
from network.episode import execute
from registration import development
from search.algorithms import Procedures
from search.evaluator import Evaluator
from search.qwen import Qwen


def prepare_development():
    development()
    prepare('train',0)
    for environment in [0,1]: prepare('validation',environment)
    save(ROOT/'results/development_inputs.json',dict(status='PASS',
        developmentSha256=sha(ROOT/'development_registration.json')))


def llm(index):
    registration=development()
    document=config(); methods=document['llmMethodIds']
    method,policy_seed=methods[index//3],document['replication']['policySeeds'][index%3]
    directory=ROOT/'results/generation'/method/f'seed-{policy_seed}'
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (directory/'done.json').exists():
            done=json.loads((directory/'done.json').read_text())
            if sha(directory/'selection.json')!=done['selectionSha256']:
                raise RuntimeError('Selected LLM policy changed')
            return
        evaluator=Evaluator(method,policy_seed,directory,registration['initialActuationDelaySeconds'])
        with Qwen(directory/'model_calls',policy_seed) as model:
            procedure=Procedures(method,policy_seed,model,evaluator,directory)
            finalists=procedure.run()
        if not list((directory/'model_calls').glob('call-*.json')):
            raise RuntimeError('A labelled LLM procedure did not invoke the real model')
        selection=evaluator.validate(finalists)
        selection['developmentSha256']=sha(ROOT/'development_registration.json')
        selection['model']=document['model']
        save(directory/'selection.json',selection)
        save(directory/'done.json',dict(status='PASS',selectionSha256=sha(directory/'selection.json')))
        print('LLM_DEVELOPMENT_COMPLETE',method,policy_seed,flush=True)


def cosmo(index):
    registration=development()
    document=config(); case_index=index//3; replicate=index%3
    case=list(cases(document))[case_index]
    policy_seed=document['replication']['policySeeds'][replicate]
    directory=ROOT/'results/cosmo'/f'case-{case_index:02}'/f'seed-{policy_seed}'
    directory.mkdir(parents=True,exist_ok=True)
    delay=registration['initialActuationDelaySeconds']
    with (directory/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (directory/'done.json').exists():
            done=json.loads((directory/'done.json').read_text())
            if sha(directory/'selection.json')!=done['selectionSha256']:
                raise RuntimeError('Selected CoSMO checkpoint changed')
            return
        progress_path=directory/'progress.json'
        progress=json.loads(progress_path.read_text()) if progress_path.exists() else dict(collect=0,joint=0,pretrained=False)
        model=CoSMO(policy_seed,case['telemetryIpBytesPerSecond'])
        if progress.get('checkpoint'):
            checkpoint=ROOT/progress['checkpoint']
            if sha(checkpoint)!=progress['checkpointSha256']:
                raise RuntimeError('CoSMO progress checkpoint changed')
            model.load(checkpoint)

        def episode(ordinal,phase):
            environment=100000+case_index*1000+replicate*100+ordinal
            prepare('train',environment,case['vehiclesRequested'])
            model.begin_episode(seed(document,'train',case['vehiclesRequested'],environment,'control'),learning=True)
            fingerprint=digest(dict(weights=model.fingerprint(),checkpointSha256=progress.get('checkpointSha256'),
                                    phase=phase,ordinal=ordinal))
            result=execute(case_index,'train',environment,method='cosmo2026',runtime=model,
                fingerprint=fingerprint,learning=True,semantic=True,delay=delay,
                run_tag=f'cosmo-{case_index}-{policy_seed}-{phase}-{ordinal}')
            return result

        def commit(result):
            progress['checkpoint']=str(Path(result['directory'])/'learning.pt')
            progress['checkpointSha256']=result['rawFiles']['learning.pt']

        for ordinal in range(progress['collect'],20):
            result=episode(ordinal,'encoder_collection')
            commit(result)
            progress['collect']=ordinal+1; save(progress_path,progress)
            print('COSMO_COLLECTION',index,ordinal+1,flush=True)
        if not progress['pretrained']:
            model.pretrain(epochs=50)
            pretrained=directory/'pretrained.pt'
            model.save(pretrained)
            progress['checkpoint']=str(pretrained.relative_to(ROOT))
            progress['checkpointSha256']=sha(pretrained)
            progress['pretrained']=True; save(progress_path,progress)
        if not model.encoder_pretrained: raise RuntimeError('CoSMO encoder was not trained')
        for ordinal in range(progress['joint'],80):
            result=episode(20+ordinal,'joint_learning')
            commit(result)
            if ordinal+1 in [40,80]: model.save(directory/f'checkpoint-{ordinal+1:03}.pt')
            progress['joint']=ordinal+1; save(progress_path,progress)
            print('COSMO_JOINT',index,ordinal+1,'EN',model.en_updates,'SN',model.sn_updates,flush=True)
        candidates=[]
        for checkpoint in [directory/'checkpoint-040.pt',directory/'checkpoint-080.pt']:
            model.load(checkpoint)
            values=[]; timings=[]
            fingerprint=model.fingerprint()
            for environment in [0,1]:
                model.begin_episode(seed(document,'validation',case['vehiclesRequested'],environment,'control'),learning=False)
                result=execute(case_index,'validation',environment,method='cosmo2026',runtime=model,
                    fingerprint=fingerprint,semantic=True,delay=delay,
                    run_tag=f'cosmo-{case_index}-{policy_seed}-validate-{checkpoint.stem}')
                values.append(result['metrics']); timings.append(result['metrics']['maxActorP99PolicyAndIpcUs'])
                if model.fingerprint()!=fingerprint: raise RuntimeError('Frozen CoSMO evaluation changed weights')
            critical=sum(x['criticalCompletion'] for x in values)/2
            ordinary=sum(x['ordinaryCompletion'] for x in values)/2
            candidates.append(dict(checkpoint=str(checkpoint.relative_to(ROOT)),checkpointSha256=sha(checkpoint),
                policySha256=fingerprint,critical=critical,ordinary=ordinary,score=.8*critical+.2*ordinary,
                telemetry=sum(x['telemetryIpBytesPerSecond'] for x in values)/2,
                maxActorP99PolicyAndIpcUs=max(timings)))
        chosen=sorted(candidates,key=lambda x:(-x['score'],-x['ordinary'],x['telemetry'],x['policySha256']))[0]
        save(directory/'selection.json',dict(methodId='cosmo2026',caseIndex=case_index,policySeed=policy_seed,
            selected=chosen,candidates=candidates,developmentSha256=sha(ROOT/'development_registration.json'),
            encoderCollectionEpisodes=20,jointLearningEpisodes=80))
        save(directory/'done.json',dict(status='PASS',selectionSha256=sha(directory/'selection.json')))
        print('COSMO_DEVELOPMENT_COMPLETE',case_index,policy_seed,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','llm','cosmo'],required=True)
    parser.add_argument('--index',type=int,default=0)
    args=parser.parse_args(); require_hpc()
    if args.stage=='prepare': prepare_development()
    elif args.stage=='llm':
        if not 0<=args.index<12: raise ValueError('Invalid LLM array index')
        llm(args.index)
    else:
        if not 0<=args.index<36: raise ValueError('Invalid CoSMO array index')
        cosmo(args.index)


if __name__=='__main__': main()
