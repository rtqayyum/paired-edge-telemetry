"""Verify externally installed, pinned tools inside an allocated Slurm job."""
from pathlib import Path
import importlib.metadata
import json
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import ROOT,require_hpc,save,sha


def directory(variable):
    value=os.environ.get(variable)
    if not value:raise RuntimeError('Set '+variable+' before setup')
    return Path(value).expanduser().resolve()


def main():
    require_hpc()
    stack=directory('TPS_STACK_ROOT');sumo=directory('TPS_SUMO_HOME')
    runtime=directory('TPS_LLAMA_CPP');models=directory('TPS_MODEL_DIR')
    versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','matplotlib','torch','traci','sumolib']}
    expected=json.loads((ROOT/'provenance/runtime.json').read_text())
    for name,wanted in expected['modules'].items():
        if versions[name].split('+')[0]!=wanted.split('+')[0]:
            raise RuntimeError('Dependency version differs: '+name)
    for folder in ['omnetpp-6.4.0','inet-4.7.0','simu5g-1.8.0']:
        if not (stack/folder/'setenv').is_file():raise RuntimeError('Missing simulator installation: '+folder)
    if not (sumo/'tools/randomTrips.py').is_file():raise RuntimeError('SUMO tools not found')
    sumo_version=subprocess.check_output([str(sumo/'bin/sumo'),'--version'],text=True)
    if '1.28.0' not in sumo_version:raise RuntimeError('SUMO 1.28.0 is required')
    revision=subprocess.check_output(['git','-C',str(runtime),'rev-parse','HEAD'],text=True).strip()
    if revision!=expected['llama']['revision']:raise RuntimeError('llama.cpp revision differs')
    binary=runtime/'build/bin/llama-server'
    model=json.loads((ROOT/'provenance/model_manifest.json').read_text())
    for item in model['files']:
        path=models/item['name']
        if path.stat().st_size!=item['size'] or sha(path)!=item['sha256']:
            raise RuntimeError('Model shard identity differs: '+item['name'])
    result=dict(status='ENVIRONMENT_VERIFIED',slurmJobId=os.environ['SLURM_JOB_ID'],
        modules=versions,sumoHome=str(sumo),sumoVersion=sumo_version,
        simulatorStack=str(stack),modelDirectory=str(models),model=model,
        llamaRuntime=str(runtime),llamaIdentity=dict(expected['llama'],binarySha256=sha(binary)),
        note='Portable execution environment; rebuilt binary hash is recorded rather than claimed identical to the archived binary.')
    save(ROOT/'results/setup/environment.json',result)
    print('ENVIRONMENT_VERIFIED: no model inference or simulation executed')


if __name__=='__main__':main()
