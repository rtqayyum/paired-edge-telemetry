"""Execute one auditable packet episode through the common policy worker."""
from __future__ import annotations

import argparse
import fcntl
import inspect
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT,config,digest,load_environment,require_hpc,save,sha
from controllers.program import Policy,seed_policy
from controllers.worker import Worker
from design import cases,seed


def sites(boundary):
    x0,y0,x1,y1=boundary
    return [(x0+fx*(x1-x0),y0+fy*(y1-y0)) for fy in [.25,.75] for fx in [.25,.75]]


def configuration(directory,case,movement,workload,port,token,training,semantic,delay,environment_seed):
    metadata=json.loads((movement/'manifest.json').read_text())
    boundary=metadata['coordinateBoundaryMeters']
    positions=sites(boundary)
    quote=lambda value:json.dumps(str(value))
    lines=['[General]','network = tps.TpsNetwork','sim-time-limit = 62.5s',
        'seed-set = '+str(environment_seed),'repeat = 1','num-rngs = 1',
        'output-scalar-file = episode.sca','output-vector-file = episode.vec',
        '*.ue[*].app[0].responseLatency.vector-recording = true',
        '**.vector-recording = false','**.routingRecorder.enabled = false',
        '*.configurator.config = xmldoc('+quote(ROOT/'src/network/addressing.xml')+')',
        '**.sctp.nagleEnabled = false','**.sctp.enableHeartbeats = false',
        '**.ueTxPower = 26dBm','**.eNodeBTxPower = 46dBm','**.targetBler = 0.01',
        '**.blerShift = 5','**.fbPeriod = 40tti','**.downlinkInterference = true','**.uplinkInterference = true',
        '**.mobility.initFromDisplayString = false',
        f'**.mobility.constraintAreaMinX = {boundary[0]}m',f'**.mobility.constraintAreaMinY = {boundary[1]}m',
        f'**.mobility.constraintAreaMaxX = {boundary[2]}m',f'**.mobility.constraintAreaMaxY = {boundary[3]}m',
        '**.mobility.constraintAreaMinZ = 0m','**.mobility.constraintAreaMaxZ = 0m',
        '*.carrierAggregation.numComponentCarriers = 1','*.carrierAggregation.componentCarrier[0].numerologyIndex = 0',
        '*.carrierAggregation.componentCarrier[0].carrierFrequency = 2GHz',
        '*.carrierAggregation.componentCarrier[0].numBands = 100',
        '*.gnb[*].cellularNic.numCarriers = 1','*.ue[*].cellularNic.numCarriers = 1',
        '*.gnb[*].cellularNic.channelModel[0].componentCarrierModule = "carrierAggregation.componentCarrier[0]"',
        '*.ue[*].cellularNic.nrChannelModel[0].componentCarrierModule = "carrierAggregation.componentCarrier[0]"',
        '**.dynamicCellAssociation = false','**.enableHandover = false','**.hysteresisFactor = 80',
        f'*.numUe = {metadata["vehiclesExported"]}','*.ue[*].servingNodeId = 0',
        '*.ue[*].mobility.typename = "BonnMotionMobility"',
        '*.ue[*].mobility.traceFile = '+quote(movement/'movements.txt'),'*.ue[*].mobility.nodeId = -1',
        '*.ue[*].numApps = 1','*.edge[*].numApps = 1','**.app[0].typename = "tps.TpsApp"',
        '*.ue[*].app[0].role = "client"','*.edge[0].app[0].role = "broker"','*.edge[1..3].app[0].role = "remote"',
        f'**.app[0].apiPort = {port}','**.app[0].apiToken = '+quote(token),
        '**.app[0].taskDirectory = '+quote(workload),'**.app[0].faultFile = '+quote(workload/'fault.json'),
        '**.app[0].training = '+str(training).lower(),'**.app[0].semantic = '+str(semantic).lower(),
        f'**.app[0].actuationDelay = {delay:.9f}s',
        f'**.app[0].telemetryBudget = {case["telemetryIpBytesPerSecond"]}',
        '**.app[0].workRate = 80','**.app[0].queueCapacity = 256',
        '**.app[0].reportStartTime = 10s','**.app[0].reportStopTime = 60s',
        '*.gnb[*].x2App[*].server.localPort = 5000 + ancestorIndex(1)']
    trace=(movement/'movements.txt').read_text().splitlines()
    for index,(x,y) in enumerate(positions):
        lines += [f'*.gnb[{index}].mobility.initialX = {x:.6f}m',f'*.gnb[{index}].mobility.initialY = {y:.6f}m',
                  f'*.gnb[{index}].numX2Apps = 3']
        peers=[peer for peer in range(4) if peer!=index]
        for app,peer in enumerate(peers):
            gate=index if index<peer else index-1
            lines.append(f'*.gnb[{index}].x2App[{app}].client.connectAddress = "gnb[{peer}]%x2ppp{gate}"')
    for index,line in enumerate(trace):
        fields=line.split()
        x,y=float(fields[1]),float(fields[2])
        nearest=min(range(4),key=lambda j:(x-positions[j][0])**2+(y-positions[j][1])**2)
        lines.append(f'*.ue[{index}].nrServingNodeId = {nearest+1}')
        lines += [f'*.ue[{index}].app[0].accessX = {positions[nearest][0]:.6f}m',
                  f'*.ue[{index}].app[0].accessY = {positions[nearest][1]:.6f}m']
    lines += ['','[Config Episode]']
    path=directory/'episode.ini'
    path.write_text('\n'.join(lines)+'\n')
    return path


def scalar_values(path):
    result={}
    for line in path.read_text().splitlines():
        if not line.startswith('scalar '): continue
        fields=shlex.split(line)
        if len(fields)!=4: raise RuntimeError('Malformed scalar record')
        module,name,value=fields[1:]
        if '.app[0]' not in module: continue
        number=float(value)
        if not math.isfinite(number): raise RuntimeError('Non-finite application scalar')
        if (module,name) in result: raise RuntimeError('Duplicate scalar')
        result[(module,name)]=number
    return result


def summarize(directory,case,expected,worker):
    scalars=scalar_values(directory/'episode.sca')
    total=lambda name:sum(value for (_,key),value in scalars.items() if key==name)
    result={name:total(name) for name in ['offeredCritical','offeredOrdinary','successCritical','successOrdinary',
        'lateCritical','lateOrdinary','rejectedCritical','rejectedOrdinary','unansweredCritical','unansweredOrdinary',
        'responseCount','responseLatencyTotal','controlIpBytesSent','controlIpBytesReceived',
        'reportsSent','reportsReceived','reportsBudgetDenied','acksReceived','decisions','decisionWallUsTotal']}
    for traffic in ['Critical','Ordinary']:
        if result['offered'+traffic]!=expected['offered'+traffic]:
            raise RuntimeError('Packet engine offered a different workload')
        outcomes=sum(result[name+traffic] for name in ['success','late','rejected','unanswered'])
        if outcomes!=result['offered'+traffic]: raise RuntimeError('Task conservation failed')
        result[traffic.lower()+'Completion']=result['success'+traffic]/result['offered'+traffic]
    if result['offeredCritical']+result['offeredOrdinary']!=worker['offered'] or worker['terminal']!=worker['offered']:
        raise RuntimeError('Observer and packet task counters disagree')
    for key in ['success','late','rejected','unanswered']:
        for traffic in ['critical','ordinary']:
            if worker['outcomes'].get(traffic+'_'+key,0)!=result[key+traffic.capitalize()]:
                raise RuntimeError('Observer outcome categories disagree with simulator scalars')
    if result['controlIpBytesSent']>case['telemetryIpBytesPerSecond']*50+1e-6:
        raise RuntimeError('Telemetry byte budget exceeded')
    if result['controlIpBytesReceived']>result['controlIpBytesSent']:
        raise RuntimeError('Received more control bytes than sent')
    offered=worker['offered']
    result['responseCoverage']=result['responseCount']/offered
    result['meanResponseLatency']=result['responseLatencyTotal']/result['responseCount'] if result['responseCount'] else None
    result['telemetryIpBytesPerSecond']=result['controlIpBytesSent']/50
    result['meanPolicyAndIpcTimeUs']=result['decisionWallUsTotal']/result['decisions'] if result['decisions'] else None
    result['maxActorP99PolicyAndIpcUs']=max((value for (_,key),value in scalars.items() if key=='decisionWallUsP99'),default=0)
    return result


def execute(case_index,split,environment_id,method='power4_control',program=None,intervention=None,delay=.0001,
            runtime=None,fingerprint=None,learning=False,semantic=False,run_tag=None,purpose='development',origin=None):
    require_hpc()
    document=config()
    if method not in document['methodIds'] and purpose!='implementation_check':
        raise ValueError('Unknown method outside implementation checks')
    if method in document['llmMethodIds']:
        if program is None or not origin or origin.get('methodId')!=method:
            raise ValueError('A labelled LLM procedure needs its program and generation provenance')
        if origin.get('kind')=='shared_seed':
            if program.sha256!=seed_policy().sha256: raise ValueError('Shared seed policy differs')
        elif not origin.get('callReceiptSha256'):
            raise ValueError('Missing actual model-call provenance')
    if method=='cosmo2026' and (runtime is None or not fingerprint):
        raise ValueError('CoSMO needs a real model state and its fingerprint')
    if split=='test' and not (ROOT/'registration.json').exists():
        raise RuntimeError('Final testing blocked until registration')
    load_environment()
    case=list(cases(document))[case_index]
    density=case['vehiclesRequested']
    movement=ROOT/f'inputs/mobility/{split}/D{density:03}/e{environment_id}'
    workload=ROOT/f'inputs/episodes/{split}/D{density:03}L{round(case["load"]*100):03}/e{environment_id}'
    expected=json.loads((workload/'manifest.json').read_text())
    binary=ROOT/'src/network/out/gcc-release/libtps.so'
    policy=program or seed_policy()
    identity=dict(case=case,split=split,environmentId=environment_id,methodId=method,
        policySha256=fingerprint or policy.sha256,binarySha256=sha(binary),
        networkSourceSha256=digest({str(path.relative_to(ROOT)):sha(path)
            for path in sorted((ROOT/'src/network').rglob('*')) if path.is_file()
            and 'out' not in path.parts and '_m.' not in path.name
            and path.suffix in {'.cc','.msg','.ned','.xml','.sh','.hpp'}}),
        workloadManifestSha256=sha(workload/'manifest.json'),
        runnerSha256=sha(Path(__file__)),workerSha256=sha(ROOT/'src/controllers/worker.py'),
        interpreterSha256=sha(ROOT/'src/controllers/program.py'),
        controllerSourceSha256=sha(Path(inspect.getfile(type(runtime)))) if runtime is not None else sha(ROOT/'src/controllers/program.py'),
        controlSeed=seed(document,split,density,environment_id,'control'),
        networkSeed=seed(document,split,density,environment_id,'network'),
        intervention=intervention,actuationDelaySeconds=delay,learning=learning,semantic=semantic,
        runTag=run_tag,purpose=purpose,origin=origin)
    directory=ROOT/'results/episodes'/digest(identity)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (directory/'result.json').exists():
            saved=json.loads((directory/'result.json').read_text())
            if saved['identity']!=identity or saved['status']!='PASS':
                raise RuntimeError('Episode cache identity mismatch')
            for name,expected_hash in saved['rawFiles'].items():
                if sha(directory/name)!=expected_hash: raise RuntimeError('Cached episode artifact changed')
            if learning:
                runtime.load(directory/'learning.pt')
            return saved
        if (directory/'started.json').exists():
            raise RuntimeError('An incomplete physical episode exists; inspect before retrying')
        if purpose=='implementation_check' and len(list((ROOT/'results/episodes').glob('*/started.json')))>=24:
            raise RuntimeError('Implementation-check episode ceiling reached before campaign registration')
        save(directory/'started.json',dict(identity=identity,slurmJobId=os.environ['SLURM_JOB_ID']))
        token=secrets.token_hex(24)
        worker=Worker(runtime or policy.runtime(identity['controlSeed']),directory,token,
                      training=learning,intervention=intervention)
        ini=configuration(directory,case,movement,workload,worker.port,token,learning,semantic,delay,identity['networkSeed'])
        start=time.monotonic()
        try:
            with (directory/'simulator.log').open('w') as log:
                simulation=subprocess.run(['bash',str(ROOT/'src/network/run.sh'),str(ini)],
                                          stdout=log,stderr=subprocess.STDOUT,timeout=3600,check=False)
        except BaseException:
            worker.close(successful=False)
            raise
        observed=worker.close(successful=simulation.returncode==0)
        if simulation.returncode:
            raise RuntimeError('Packet simulation failed; inspect '+str(directory/'simulator.log'))
        if learning: runtime.save(directory/'learning.pt')
        result=dict(status='PASS',identity=identity,metrics=summarize(directory,case,expected,observed),
            observer=observed,wallSeconds=time.monotonic()-start,
            rawFiles={name:sha(directory/name) for name in ['episode.sca','episode.vec','events.jsonl.gz','worker.json','learning.pt']
                      if (directory/name).is_file()})
        result['directory']=str(directory.relative_to(ROOT))
        save(directory/'result.json',result)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=int,choices=range(12),default=0)
    parser.add_argument('--split',choices=['train','validation','test'],default='train')
    parser.add_argument('--environment',type=int,default=0)
    args=parser.parse_args()
    result=execute(args.case,args.split,args.environment)
    print(json.dumps(dict(status=result['status'],metrics=result['metrics'],wallSeconds=result['wallSeconds']),indent=2))


if __name__=='__main__':
    main()
