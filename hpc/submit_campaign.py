"""Print a portable Slurm chain; submit only with explicit --submit."""
from pathlib import Path
import argparse
import json
import shlex
import subprocess

ROOT=Path(__file__).resolve().parents[1]
STAGES=[('setup',4,8,'02:00:00',None,[]),('qualify',24,128,'04:00:00',None,['setup']),
 ('release',4,8,'02:00:00',None,['qualify']),('prepare',4,8,'02:00:00',None,['release']),
 ('llm',24,128,'2-00:00:00','0-11%4',['prepare']),
 ('cosmo',4,16,'12:00:00','0-35%8',['prepare']),
 ('freeze',4,8,'02:00:00',None,['llm','cosmo']),
 ('test',2,6,'12:00:00','0-35%10',['freeze']),
 ('analyze',4,8,'02:00:00',None,['test']),('plots',4,8,'02:00:00',None,['analyze'])]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partition',required=True)
    p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    if not (ROOT/'configs/test_plan.jsonl').exists():raise RuntimeError('Materialize the design first')
    receipt=ROOT/'jobs/submission.json'
    if receipt.exists() and a.submit:raise RuntimeError('A submission receipt exists; inspect before submitting again')
    if a.submit:
        if (ROOT/'registration.json').exists() or (ROOT/'development_registration.json').exists():
            raise RuntimeError('Existing frozen run: use a separate clean checkout for a new campaign')
        (ROOT/'logs').mkdir(exist_ok=True);(ROOT/'jobs').mkdir(exist_ok=True)
    jobs={}
    for stage,cpus,memory,wall,array,parents in STAGES:
        command=['sbatch','--parsable','--partition='+a.partition,'--ntasks=1',
            '--cpus-per-task='+str(cpus),'--mem='+str(memory)+'G','--time='+wall,
            '--job-name=tps_'+stage,'--chdir='+str(ROOT),
            '--output='+str(ROOT/'logs/%x_%A_%a.out'),'--error='+str(ROOT/'logs/%x_%A_%a.err')]
        if array:command+=['--array='+array]
        if parents:command+=['--dependency=afterok:'+':'.join(jobs[parent] for parent in parents)]
        command += [str(ROOT/'hpc/run_stage.sh'),stage]
        if a.submit:
            job=subprocess.check_output(command,text=True).strip().split(';')[0]
            if not job.isdigit():raise RuntimeError('Unexpected scheduler receipt')
            jobs[stage]=job;receipt.write_text(json.dumps(jobs,indent=2)+'\n');print(stage,job,flush=True)
        else:
            jobs[stage]='<'+stage+'-job-id>';print(shlex.join(command))


if __name__=='__main__':main()
