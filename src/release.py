"""Attest the real-model/packet qualification and freeze development sources."""
import json
import os
from common import ROOT,require_hpc,save,sha
from registration import freeze_development


def main():
    require_hpc()
    path=ROOT/'results/qualification/qualification.json'
    qualification=json.loads(path.read_text())
    if qualification['status']!='PASS': raise RuntimeError('Method qualification is incomplete')
    probe_path=ROOT/qualification['realQwenProbe']['path']
    if sha(probe_path)!=qualification['realQwenProbe']['sha256']:
        raise RuntimeError('Qualified real-model adapter checks changed')
    probes=json.loads(probe_path.read_text())
    if probes['status']!='PASS' or len(probes['probes'])!=15 or probes['actualPacketEpisodes']!=15 or probes['searchCandidatesReused']:
        raise RuntimeError('All fifteen real-model operator/packet probes are required')
    if sha(ROOT/'src/network/out/gcc-release/libtps.so')!=qualification['binarySha256']:
        raise RuntimeError('Qualified packet binary changed')
    save(ROOT/'results/release_check.json',dict(status='PASS',slurmJobId=os.environ['SLURM_JOB_ID'],
        binarySha256=qualification['binarySha256'],policyProbe=qualification['realQwenProbe'],
        actuationDelaySeconds=qualification['actuationDelaySeconds'],usedForPolicySearch=False,
        implementationEpisodesUsed=qualification['implementationEpisodesUsed'],
        note='The fifteen generated policies already executed in qualification; no additional unqualified model call is introduced at release.'))
    freeze_development()
    print('RELEASE_PASS_AND_DEVELOPMENT_REGISTERED',flush=True)

if __name__=='__main__': main()
