"""Generate new TraCI mobility and immutable exogenous workloads on HPC."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, config, digest, load_environment, require_hpc, save, sha
from design import seed


def validate_files(directory, identity):
    document = json.loads((directory/'manifest.json').read_text())
    if document['identity'] != identity:
        raise RuntimeError('Immutable input identity mismatch: '+str(directory))
    for name, expected in document['files'].items():
        path = directory/name
        if not path.resolve().is_relative_to(directory.resolve()):
            raise RuntimeError('Input manifest path escapes its directory')
        if sha(path) != expected:
            raise RuntimeError('Immutable input changed: '+str(path))
    return document


def mobility(document, split, density, environment_id, sumo_home):
    import traci
    duration = document['scenario']['duration']
    map_directory = ROOT/'inputs/map'
    map_files = {name:sha(map_directory/name) for name in ['map.osm.xml','map.net.xml']}
    identity = dict(studyId=document['studyId'], split=split, density=density,
        environmentId=environment_id, seed=seed(document,split,density,environment_id,'mobility'),
        mapFiles=map_files, duration=duration, generatorSha256=sha(Path(__file__)),
        commonSha256=sha(ROOT/'src/common.py'),seedImplementationSha256=sha(ROOT/'src/design.py'))
    destination = ROOT/'inputs/mobility'/split/f'D{density:03}'/f'e{environment_id}'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination, validate_files(destination,identity)
    staging = Path(tempfile.mkdtemp(prefix='.building-', dir=destination.parent))
    try:
        routes = staging/'routes.rou.xml'
        subprocess.run([sys.executable,str(sumo_home/'tools/randomTrips.py'),
            '-n',str(map_directory/'map.net.xml'),'-r',str(routes),
            '-o',str(staging/'trips.xml'),'-b','0','-e',str(duration['mobilitySeconds']),
            '-p',str(duration['mobilitySeconds']/(4*density)),
            '--seed',str(identity['seed']),'--vehicle-class','passenger',
            '--random-departpos','--random-arrivalpos'], check=True)
        tree = ET.parse(routes)
        candidates = tree.getroot().findall('vehicle')
        if len(candidates) < density:
            raise RuntimeError('Insufficient routes for the declared mobility seed')
        chosen = sorted(random.Random(identity['seed']+90000).sample(range(len(candidates)),density))
        selected = [candidates[index] for index in chosen]
        for item in candidates:
            tree.getroot().remove(item)
        for index, item in enumerate(selected):
            item.set('id',str(index))
            item.set('depart',f'{index*duration["mobilitySeconds"]/density:.9f}')
            tree.getroot().append(item)
        tree.write(routes,encoding='utf-8',xml_declaration=True)
        boundary = [float(x) for x in ET.parse(map_directory/'map.net.xml').getroot().find('location').attrib['convBoundary'].split(',')]
        center = ((boundary[0]+boundary[2])/2,(boundary[1]+boundary[3])/2)
        vehicle_ids = [str(index) for index in range(density)]
        positions = {v:[(0.0,None,None)] for v in vehicle_ids}
        latest = {v:None for v in vehicle_ids}
        windows = {v:[None,None] for v in vehicle_ids}
        label = f'tps-{split}-{density}-{environment_id}-{os.getpid()}'
        trace_seed = identity['seed']
        traci.start([str(sumo_home/'bin/sumo'),'-n',str(map_directory/'map.net.xml'),
            '-r',str(routes),'--step-length',str(duration['stepSeconds']),
            '--seed',str(trace_seed),'--no-warnings','true','--no-step-log','true',
            '--xml-validation','never'],label=label)
        connection = traci.getConnection(label)
        active_counts = []
        try:
            for _ in range(round(duration['mobilitySeconds']/duration['stepSeconds'])):
                connection.simulationStep()
                now = round(float(connection.simulation.getTime()),9)
                active = set(connection.vehicle.getIDList())
                active_counts.append((now,len(active)))
                for vehicle in vehicle_ids:
                    if vehicle in active:
                        latest[vehicle] = connection.vehicle.getPosition(vehicle)
                        if windows[vehicle][0] is None:
                            windows[vehicle][0] = now
                        windows[vehicle][1] = min(duration['mobilitySeconds'],now+duration['stepSeconds'])
                    positions[vehicle].append((now,*(latest[vehicle] or (None,None))))
        finally:
            connection.close()
        trace = staging/'movements.txt'
        with trace.open('w') as stream:
            for vehicle in vehicle_ids:
                first = next(((x,y) for _,x,y in positions[vehicle] if x is not None),center)
                points = [(t,x if x is not None else first[0],y if y is not None else first[1])
                          for t,x,y in positions[vehicle]]
                points.append((duration['drainStopSeconds'],points[-1][1],points[-1][2]))
                stream.write(' '.join(f'{t:.9f} {x:.6f} {y:.6f}' for t,x,y in points)+'\n')
        offer_start,offer_stop = duration['taskStartSeconds'],duration['taskStopSeconds']
        active_seconds = sum(max(0,min(end,offer_stop)-max(start,offer_start))
            for start,end in windows.values() if start is not None)
        metadata = dict(identity=identity,studyOwned=True,vehiclesRequested=density,
            vehiclesExported=density,vehicleIds=vehicle_ids,activeWindowsSeconds=windows,
            meanActiveVehiclesDuringOffer=active_seconds/(offer_stop-offer_start),
            peakActiveVehicles=max(n for _,n in active_counts),coordinateBoundaryMeters=boundary,
            routeCandidates=len(candidates),inactiveMobility='Hold position; offer no tasks outside active window',
            activeWindowResolutionSeconds=duration['stepSeconds'],
            drainMobility='Hold final observed position until the last task deadline has passed',
            files={p.name:sha(p) for p in [routes,trace,staging/'trips.xml']})
        if metadata['meanActiveVehiclesDuringOffer'] <= 0:
            raise RuntimeError('Trace has no active vehicles in the task window')
        save(staging/'manifest.json',metadata)
        staging.rename(destination)
        return destination,validate_files(destination,identity)
    except BaseException:
        shutil.rmtree(staging)
        raise


def workload(document, split, density, load, environment_id, mobility_path, movement):
    scenario = document['scenario']
    duration,tasks = scenario['duration'],scenario['tasks']
    seeds = {name:seed(document,split,density,environment_id,name)
             for name in document['replication']['components']}
    identity = dict(studyId=document['studyId'],split=split,density=density,load=load,
        environmentId=environment_id,seeds=seeds,mobilityManifestSha256=sha(mobility_path/'manifest.json'),
        generatorSha256=sha(Path(__file__)),tasks=tasks,fault=scenario['fault'],
        serverRates=scenario['serverRatesWorkUnitsPerSecond'])
    destination = ROOT/'inputs/episodes'/split/f'D{density:03}L{round(load*100):03}'/f'e{environment_id}'
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        return destination,validate_files(destination,identity)
    staging = Path(tempfile.mkdtemp(prefix='.building-',dir=destination.parent))
    try:
        capacity = sum(scenario['serverRatesWorkUnitsPerSecond'])
        average_work = sum(tasks['workUniform'])/2
        per_active_vehicle_rate = load*capacity/average_work/movement['meanActiveVehiclesDuringOffer']
        records = []
        for vehicle in range(density):
            first,last = movement['activeWindowsSeconds'][str(vehicle)]
            if first is None:
                continue
            start = max(first,duration['taskStartSeconds'])
            stop = min(last,duration['taskStopSeconds'])
            arrival = random.Random(int(digest([seeds['tasks'],vehicle,'arrival']),16))
            marks = random.Random(int(digest([seeds['tasks'],vehicle,'marks']),16))
            time = start
            while start < stop:
                time += arrival.expovariate(per_active_vehicle_rate)
                created = round(time,9)
                if created >= stop:
                    break
                critical = marks.random() < tasks['criticalProbability']
                work = round(marks.uniform(*tasks['workUniform']),9)
                deadline = round(created+(tasks['criticalDeadlineSeconds'] if critical else tasks['ordinaryDeadlineSeconds']),9)
                if not start <= created < stop or deadline > duration['drainStopSeconds']:
                    raise RuntimeError('Task outside active window or simulator drain interval')
                records.append(dict(vehicle=vehicle,created=created,critical=critical,work=work,deadline=deadline))
        records.sort(key=lambda row:(row['created'],row['vehicle']))
        by_vehicle = [[] for _ in range(density)]
        for task_id,row in enumerate(records):
            row['taskId'] = task_id
            by_vehicle[row['vehicle']].append(row)
        files = {}
        for vehicle,rows in enumerate(by_vehicle):
            path = staging/f'ue-{vehicle}.tasks'
            with path.open('w') as stream:
                stream.write('# taskId createdAtSeconds critical workUnits deadlineAtSeconds\n')
                for row in rows:
                    stream.write(f'{row["taskId"]} {row["created"]:.9f} {int(row["critical"])} {row["work"]:.9f} {row["deadline"]:.9f}\n')
            files[path.name] = sha(path)
        fault_rng = random.Random(seeds['fault'])
        fault = dict(serverId=fault_rng.randrange(1,4),
            startSeconds=round(fault_rng.uniform(*scenario['fault']['startUniformSeconds']),9),
            durationSeconds=scenario['fault']['durationSeconds'])
        save(staging/'fault.json',fault)
        files['fault.json'] = sha(staging/'fault.json')
        total_work = sum(row['work'] for row in records)
        critical_count = sum(row['critical'] for row in records)
        metadata = dict(identity=identity,mobilityRelativePath=str(mobility_path.relative_to(ROOT)),
            offeredCritical=critical_count,offeredOrdinary=len(records)-critical_count,
            totalOfferedWork=total_work,actualLoad=total_work/(capacity*(duration['taskStopSeconds']-duration['taskStartSeconds'])),
            expectedLoad=load,perActiveVehicleTaskRate=per_active_vehicle_rate,
            taskTraceSha256=digest(records),files=files,
            faultVisibility='Simulator-only exogenous input; never a controller observation',
            telemetryBudgetIndependent=True)
        save(staging/'manifest.json',metadata)
        staging.rename(destination)
        return destination,validate_files(destination,identity)
    except BaseException:
        shutil.rmtree(staging)
        raise


def prepare(split,environment_id,density_filter=None):
    require_hpc()
    document = config()
    if split == 'test' and not (ROOT/'registration.json').is_file():
        raise RuntimeError('Held-out inputs are generated only after final registration')
    environment = load_environment()
    prepared = []
    for density in document['scenario']['vehiclesRequested']:
        if density_filter is not None and density != density_filter:
            continue
        parent = ROOT/'inputs/locks'
        parent.mkdir(parents=True,exist_ok=True)
        with (parent/f'{split}-d{density}-e{environment_id}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            path, movement = mobility(document,split,density,environment_id,Path(environment['sumoHome']))
            for load in document['scenario']['offeredLoad']:
                target,result = workload(document,split,density,load,environment_id,path,movement)
                print('INPUT_VERIFIED',str(target.relative_to(ROOT)),
                      'tasks='+str(result['offeredCritical']+result['offeredOrdinary']),
                      'actualLoad='+str(round(result['actualLoad'],4)),flush=True)
                prepared.append(dict(path=str(target.relative_to(ROOT)),
                    manifestSha256=sha(target/'manifest.json'),
                    offeredCritical=result['offeredCritical'],offeredOrdinary=result['offeredOrdinary'],
                    actualLoad=result['actualLoad']))
    save(ROOT/'results/inputs'/f'{split}-e{environment_id}-d{density_filter or "all"}.json',
         dict(status='INPUTS_VERIFIED',split=split,environmentId=environment_id,
              generatorSha256=sha(Path(__file__)),episodes=prepared,
              slurmJobId=os.environ['SLURM_JOB_ID'],performanceResultsProduced=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['train','validation','test'],default='train')
    parser.add_argument('--environment',type=int,default=0)
    parser.add_argument('--density',type=int,choices=[75,150])
    args = parser.parse_args()
    if args.environment < 0:
        parser.error('Environment IDs must be nonnegative')
    prepare(args.split,args.environment,args.density)


if __name__ == '__main__':
    main()
