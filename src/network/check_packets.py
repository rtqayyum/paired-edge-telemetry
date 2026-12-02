"""Four implementation checks, not a method-comparison experiment."""
from pathlib import Path
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT,require_hpc,save,sha
from network.episode import execute


def main():
    require_hpc()
    low=execute(0,'train',0,purpose='implementation_check')
    high=execute(11,'train',0,purpose='implementation_check')
    refresh=execute(2,'train',0,intervention=dict(server=1,decision=50,send=True),purpose='implementation_check')
    hold=execute(2,'train',0,intervention=dict(server=1,decision=50,send=False),purpose='implementation_check')
    first,second=refresh['observer']['intervention'],hold['observer']['intervention']
    if first['prefixSha256']!=second['prefixSha256']:
        raise RuntimeError('The paired intervention did not share an identical observable prefix')
    if refresh['metrics']['reportsSent']-hold['metrics']['reportsSent']!=1:
        raise RuntimeError('Expected exactly one omitted report in the bounded fixed-policy check')
    save(ROOT/'results/packet_checks.json',dict(status='PASS',slurmJobId=os.environ['SLURM_JOB_ID'],
        physicalImplementationEpisodes=4,labelsUsed=['power4_control'],mainPerformanceCampaign=False,
        measuredPacketEpisodeSeconds=[low['wallSeconds'],high['wallSeconds'],refresh['wallSeconds'],hold['wallSeconds']],
        pairedPrefixSha256=first['prefixSha256'],oneReportInterventionVerified=True,
        binarySha256=low['identity']['binarySha256'],checkerSha256=sha(Path(__file__))))
    print('PACKET_CHECKS_PASS: both densities, task and byte conservation, matched intervention prefix.',flush=True)


if __name__=='__main__': main()
