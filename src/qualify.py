"""Allocated HPC checks of revised bridge, real Qwen and CoSMO learning path."""
from pathlib import Path
import json
import math
import os
import sys

from common import ROOT,require_hpc,save,sha
from controllers.cosmo import CoSMO
from controllers.program import seed_policy
from design import seed
from common import config
from network.check_packets import main as packet_checks
from network.episode import execute
from search.qwen import Qwen
from search.algorithms import Procedures,context


class ProbeEvaluator:
    """Actual packet outcomes only; separate checks never enter search pools."""
    def __init__(self,delay): self.delay=delay; self.results=[]
    def reserve_panel(self,slot): pass
    def panel(self,policy,origin,slot):
        result=execute(0,'train',0,method='program_implementation_check',program=policy,
            delay=self.delay,run_tag='operator-probe-'+str(len(self.results)),
            purpose='implementation_check',origin=origin)
        self.results.append(result)
        m=result['metrics']
        return dict(critical=m['criticalCompletion'],ordinary=m['ordinaryCompletion'],
                    telemetry=m['telemetryIpBytesPerSecond'],rows=[])


def qualify_operators(directory,delay):
    evaluator=ProbeEvaluator(delay)
    base=dict(document=seed_policy().document)
    probes=[('reevo2024',label,None) for label in ['initial','crossover','mutation']]
    probes += [('coupleevo2026',operator,role) for role in ['report','dispatch']
               for operator in ['I1','E1','E2','M1','M2']]
    probes += [('proposed_paired_evidence','role_revision',role) for role in ['report','dispatch']]
    records=[]
    with Qwen(directory/'operator_model_calls',92001,max_calls=32,max_tokens=65536) as qwen:
        for method,label,role in probes:
            procedure=Procedures(method,92001,qwen,evaluator,directory/(method+'_'+label+'_'+str(role)))
            instruction='Interface qualification only; do not infer comparative performance. Return one compact valid policy component using the supplied typed contract.'
            if role=='dispatch': instruction+=' For this execution probe set admit=true and score exactly to ["neg",["var","server_id"]] so the ranking is observably different from the seed.'
            if role=='report': instruction+=' For this probe use an interval of 50 ms.'
            item=procedure.generate(instruction,dict(stage='engineering qualification, not policy search',
                activeRole=role,operator=label,reference=base['document']),
                'qualify_'+method+'_'+label+'_'+str(role),role=role,base=base)
            if not item['valid']: raise RuntimeError('Real-model adapter failed qualification: '+str((method,label,role)))
            if role:
                other='report' if role=='dispatch' else 'dispatch'
                if item['document'][other]!=base['document'][other]: raise RuntimeError('Fixed partner changed')
            if role=='dispatch' and item['document']['dispatch']['score']==base['document']['dispatch']['score']:
                raise RuntimeError('Routing probe retained seed score')
            records.append(dict(method=method,operator=label,role=role or 'whole',
                                policySha256=item['policySha256'],origin=item['origin']))
    save(directory/'operator_checks.json',dict(status='PASS',probes=records,
        actualPacketEpisodes=len(evaluator.results),searchCandidatesReused=False))
    return evaluator.results


def main():
    require_hpc()
    directory=ROOT/'results/qualification'
    directory.mkdir(parents=True,exist_ok=True)
    packet_checks()
    model=CoSMO(91001,240)
    model.begin_episode(seed(config(),'train',75,0,'control'),learning=True)
    collect=execute(0,'train',0,method='cosmo_implementation_check',runtime=model,
        fingerprint=model.fingerprint(),learning=True,semantic=True,
        run_tag='qualification-collect',purpose='implementation_check')
    if not model.collection: raise RuntimeError('The native encoder did not collect physical dynamics')
    model.pretrain(epochs=2)  # Check only; the campaign uses the specified 50 epochs.
    frozen_encoder={key:value.detach().clone() for key,value in model.encoder.state_dict().items()}
    model.begin_episode(seed(config(),'train',75,0,'control'),learning=True)
    joint=execute(0,'train',0,method='cosmo_implementation_check',runtime=model,
        fingerprint=model.fingerprint(),learning=True,semantic=True,
        run_tag='qualification-joint',purpose='implementation_check')
    if not model.en_updates or not model.sn_updates:
        raise RuntimeError('Both CoSMO agents must update from real packet episodes')
    import torch
    if any(not torch.equal(value,model.encoder.state_dict()[key]) for key,value in frozen_encoder.items()):
        raise RuntimeError('Joint RL changed the frozen encoder')
    fingerprint=model.fingerprint()
    model.begin_episode(seed(config(),'train',75,0,'control'),learning=False)
    evaluation=execute(0,'train',0,method='cosmo_implementation_check',runtime=model,
        fingerprint=fingerprint,learning=False,semantic=True,
        run_tag='qualification-inference',purpose='implementation_check')
    if model.fingerprint()!=fingerprint or evaluation['observer']['training']:
        raise RuntimeError('Evaluation changed model weights or exposed privileged training data')
    # Online optimizer work is excluded from deployed controller timing.
    delay=max(.0001,evaluation['metrics']['maxActorP99PolicyAndIpcUs']/1e6,
              collect['metrics']['maxActorP99PolicyAndIpcUs']/1e6)
    delay=math.ceil(delay*1e6)/1e6
    probes=qualify_operators(directory,delay)
    delay=math.ceil(max([delay*1e6]+[r['metrics']['maxActorP99PolicyAndIpcUs'] for r in probes]))/1e6
    save(directory/'qualification.json',dict(status='PASS',slurmJobId=os.environ['SLURM_JOB_ID'],
        realQwenProbe=dict(path='results/qualification/operator_checks.json',sha256=sha(directory/'operator_checks.json')),
        cosmoEncoderPretrainedAndFrozen=True,
        cosmoTaskOptimizerUpdates=model.en_updates,cosmoUpdateOptimizerUpdates=model.sn_updates,
        privilegedOracleAbsentFromEvaluation=True,actuationDelaySeconds=delay,
        qualificationPacketEpisodes=7+len(probes),
        implementationEpisodesUsed=len(list((ROOT/'results/episodes').glob('*/started.json'))),
        mainPerformanceCampaign=False,checkerSha256=sha(Path(__file__)),
        binarySha256=evaluation['identity']['binarySha256']))
    print('METHOD_QUALIFICATION_PASS: real model transport, policy procedures and two-agent learning path.',flush=True)


if __name__=='__main__': main()
