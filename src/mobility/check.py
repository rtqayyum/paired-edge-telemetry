"""Audit exogenous training files and replay movement with explicit SUMO data paths."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, config, require_hpc, save, sha


def verify_files(directory,manifest):
    for name,expected in manifest['files'].items():
        path=directory/name
        if not path.resolve().is_relative_to(directory.resolve()) or sha(path)!=expected:
            raise RuntimeError('Input file failed identity check: '+str(path))


def replay(directory,manifest,document):
    import traci
    density=manifest['vehiclesExported']
    duration=document['scenario']['duration']
    vehicles=[str(index) for index in range(density)]
    positions={v:[(0.,None,None)] for v in vehicles}
    last={v:None for v in vehicles}
    home=Path(os.environ['SUMO_HOME'])
    label='tps-audit-'+str(density)
    traci.start([str(home/'bin/sumo'),'-n',str(ROOT/'inputs/map/map.net.xml'),
        '-r',str(directory/'routes.rou.xml'),'--step-length',str(duration['stepSeconds']),
        '--seed',str(manifest['identity']['seed']),'--no-warnings','true',
        '--no-step-log','true','--xml-validation','never'],label=label)
    connection=traci.getConnection(label)
    try:
        for _ in range(round(duration['mobilitySeconds']/duration['stepSeconds'])):
            connection.simulationStep()
            now=round(float(connection.simulation.getTime()),9)
            active=set(connection.vehicle.getIDList())
            for vehicle in vehicles:
                if vehicle in active: last[vehicle]=connection.vehicle.getPosition(vehicle)
                positions[vehicle].append((now,*(last[vehicle] or (None,None))))
    finally:
        connection.close()
    boundary=manifest['coordinateBoundaryMeters']
    center=((boundary[0]+boundary[2])/2,(boundary[1]+boundary[3])/2)
    output=[]
    for vehicle in vehicles:
        first=next(((x,y) for _,x,y in positions[vehicle] if x is not None),center)
        points=[(t,x if x is not None else first[0],y if y is not None else first[1])
                for t,x,y in positions[vehicle]]
        points.append((duration['drainStopSeconds'],points[-1][1],points[-1][2]))
        for _,x,y in points:
            if not math.isfinite(x) or not math.isfinite(y) or not boundary[0]-20 <= x <= boundary[2]+20 or not boundary[1]-20 <= y <= boundary[3]+20:
                raise RuntimeError('Movement is not within the projected network bounds')
        output.append(' '.join(f'{t:.9f} {x:.6f} {y:.6f}' for t,x,y in points)+'\n')
    actual=hashlib.sha256(''.join(output).encode()).hexdigest()
    if actual != manifest['files']['movements.txt']:
        raise RuntimeError('Explicit SUMO/PROJ paths changed the mobility trace')
    return dict(density=density,traceSha256=actual,projectedCoordinatesValid=True,
                replayExactlyMatches=True)


def main():
    require_hpc()
    document=config()
    prepared=json.loads((ROOT/'results/inputs/train-e0-dall.json').read_text())
    results=[]
    for item in prepared['episodes']:
        directory=ROOT/item['path']
        manifest=json.loads((directory/'manifest.json').read_text())
        if sha(directory/'manifest.json') != item['manifestSha256']:
            raise RuntimeError('Input preparation receipt changed')
        verify_files(directory,manifest)
        movement=json.loads((ROOT/manifest['mobilityRelativePath']/'manifest.json').read_text())
        identifiers=set()
        counts=[0,0]
        work=0.
        tasks=document['scenario']['tasks']
        duration=document['scenario']['duration']
        for vehicle in range(movement['vehiclesExported']):
            window=movement['activeWindowsSeconds'][str(vehicle)]
            for line in (directory/f'ue-{vehicle}.tasks').read_text().splitlines():
                if line.startswith('#'): continue
                task_id,created,critical,amount,deadline=line.split()
                task_id,critical=int(task_id),int(critical)
                created,amount,deadline=map(float,[created,amount,deadline])
                if task_id in identifiers or critical not in (0,1) or not all(map(math.isfinite,[created,amount,deadline])):
                    raise RuntimeError('Invalid or duplicate task')
                if window[0] is None or not max(window[0],duration['taskStartSeconds']) <= created < min(window[1],duration['taskStopSeconds']):
                    raise RuntimeError('Task offered while vehicle was inactive')
                expected=tasks['criticalDeadlineSeconds'] if critical else tasks['ordinaryDeadlineSeconds']
                if abs(deadline-created-expected)>1e-8 or deadline>duration['drainStopSeconds']:
                    raise RuntimeError('Incorrect task deadline')
                if not tasks['workUniform'][0] <= amount <= tasks['workUniform'][1]:
                    raise RuntimeError('Task work outside configured bounds')
                identifiers.add(task_id)
                counts[critical]+=1
                work+=amount
        if identifiers != set(range(sum(counts))) or counts != [manifest['offeredOrdinary'],manifest['offeredCritical']] or abs(work-manifest['totalOfferedWork'])>1e-6:
            raise RuntimeError('Exogenous task conservation failed')
        results.append(dict(path=item['path'],tasks=sum(counts),tasksAccountedExactly=True,
                            offeredOnlyWhileActive=True,allFileHashesVerified=True))
    mobility=[]
    for density in document['scenario']['vehiclesRequested']:
        directory=ROOT/f'inputs/mobility/train/D{density:03}/e0'
        manifest=json.loads((directory/'manifest.json').read_text())
        verify_files(directory,manifest)
        mobility.append(replay(directory,manifest,document))
    save(ROOT/'results/foundation/inputs_audit.json',dict(status='PASS',episodes=results,
        mobilityReplays=mobility,slurmJobId=os.environ['SLURM_JOB_ID'],
        sumoHome=os.environ['SUMO_HOME'],projData=os.environ['PROJ_DATA'],
        checkerSha256=sha(Path(__file__)),performanceResultsProduced=False))
    print('INPUT_AUDIT_PASS: task conservation, activity windows, hashes and exact TraCI replays.',flush=True)


if __name__=='__main__':
    main()
