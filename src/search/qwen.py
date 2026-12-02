"""Real HPC Qwen inference with durable, bounded, replayable call receipts."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

from common import ROOT,config,digest,load_environment,require_hpc,save,sha


class BudgetExhausted(RuntimeError):
    pass


class RejectedCall(RuntimeError):
    """A verified context rejection, with no fabricated model completion."""
    def __init__(self,message,receipt):
        super().__init__(message)
        self.receipt=receipt


def charged_tokens(record):
    return record['completionTokens'] if record['status']=='COMPLETE' else record['reservedTokens']


def validate_terminal(record):
    if record['status']=='COMPLETE':
        if type(record['completionTokens']) is not int or not 0<=record['completionTokens']<=record['reservedTokens']:
            raise RuntimeError('Invalid completion-token receipt')
    elif record['status']=='REJECTED_CONTEXT':
        if (record['completionTokens']!=0 or record['chargedCompletionTokens']!=record['reservedTokens']
                or record['error']['httpStatus']!=400 or record['error']['kind']!='CONTEXT_WINDOW'
                or 'exceeds the available context size' not in record['error']['body']):
            raise RuntimeError('Invalid context-rejection receipt')
        for name,expected in record.get('resolutionEvidence',{}).get('files',{}).items():
            path=ROOT/name
            if not path.resolve().is_relative_to(ROOT.resolve()) or sha(path)!=expected:
                raise RuntimeError('Context-rejection evidence changed: '+name)
    else:
        raise RuntimeError('Unresolved real-model call')


def http(url,body=None,timeout=60):
    request=urllib.request.Request(url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as response:
        return json.load(response)


class Qwen:
    def __init__(self,directory,seed,max_calls=64,max_tokens=131072):
        require_hpc()
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.seed=seed
        self.max_calls=max_calls
        self.max_tokens=max_tokens
        self.index=0
        self.environment=load_environment()
        self.server=None
        self.log=None
        self.lock=None
        self.replay_only=os.environ.get('TPS_REPLAY_ONLY')=='1'

    def __enter__(self):
        self.lock=(self.directory/'calls.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        environment=self.environment
        wanted=config()['model']
        model=environment['model']
        if model['repo']!=wanted['repository'] or model['revision']!=wanted['revision'] or model['quantization']!=wanted['precision']:
            raise RuntimeError('The available model differs from the experiment')
        binary=Path(environment['llamaRuntime'])/'build/bin/llama-server'
        if sha(binary)!=environment['llamaIdentity']['binarySha256']:
            raise RuntimeError('Pinned llama.cpp binary changed')
        weights=Path(environment['modelDirectory'])
        for shard in model['files']:
            if (weights/shard['name']).stat().st_size!=shard['size']:
                raise RuntimeError('Qwen shard size changed')
        if self.replay_only: return self
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]
        self.endpoint='http://127.0.0.1:'+str(port)
        command=[str(binary),'--model',str(weights/model['firstShard']),
            '--host','127.0.0.1','--port',str(port),'--ctx-size','8192','--parallel','1',
            '--threads',os.environ.get('SLURM_CPUS_PER_TASK','24'),'--n-gpu-layers','0',
            '--alias','tps-qwen72b']
        self.log=(self.directory/'model-server.log').open('a')
        self.server=subprocess.Popen(command,stdout=self.log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+1800
            while True:
                if self.server.poll() is not None:
                    raise RuntimeError('Qwen server exited; inspect '+str(self.directory/'model-server.log'))
                try:
                    http(self.endpoint+'/health',timeout=5)
                    break
                except (OSError,urllib.error.HTTPError):
                    if time.monotonic()>=deadline: raise RuntimeError('Qwen startup timed out')
                    time.sleep(2)
        except BaseException:
            self.close(); raise
        return self

    def chat(self,system,user,label,max_tokens=2048,temperature=.7,json_output=False,schema=None,grammar=None):
        index=self.index
        if index>=self.max_calls: raise BudgetExhausted('Model-call allowance exhausted')
        options=dict(model='tps-qwen72b',messages=[{'role':'system','content':system},
            {'role':'user','content':user}],max_tokens=max_tokens,temperature=temperature,
            top_p=.9,seed=self.seed+index,stream=False)
        if json_output: options['response_format']={'type':'json_object'}
        if schema is not None: options['response_format']={'type':'json_object','schema':schema}
        if grammar is not None:
            options.pop('response_format',None)
            options['grammar']=grammar
        identity=dict(model=self.environment['model'],runtime=self.environment['llamaIdentity'],
            options=options,label=label,callIndex=index)
        path=self.directory/f'call-{index:03}.json'
        if path.exists():
            record=json.loads(path.read_text())
            if record['identity']!=identity:
                raise RuntimeError('Incomplete or changed model call; inspect '+str(path))
            validate_terminal(record)
        else:
            if self.replay_only: raise RuntimeError('Replay-only recovery would require a new model request')
            existing=[json.loads(p.read_text()) for p in self.directory.glob('call-*.json')]
            charged=sum(charged_tokens(r) for r in existing)
            if len(existing)>=self.max_calls or charged+max_tokens>self.max_tokens:
                raise BudgetExhausted('Generated-token or call allowance exhausted')
            save(path,dict(status='STARTED',identity=identity,reservedTokens=max_tokens,
                           slurmJobId=os.environ['SLURM_JOB_ID']))
            start=time.monotonic()
            try:
                response=http(self.endpoint+'/v1/chat/completions',options,timeout=7200)
            except urllib.error.HTTPError as error:
                body=error.read().decode('utf-8',errors='replace')
                if error.code!=400 or 'exceeds the available context size' not in body: raise
                record=dict(status='REJECTED_CONTEXT',identity=identity,reservedTokens=max_tokens,
                    completionTokens=0,chargedCompletionTokens=max_tokens,
                    error=dict(httpStatus=400,kind='CONTEXT_WINDOW',body=body),
                    wallSeconds=time.monotonic()-start,slurmJobId=os.environ['SLURM_JOB_ID'])
                save(path,record)
                self.index+=1
                raise RejectedCall(body,dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
                    callIndex=index,completionTokens=0)) from error
            content=response['choices'][0]['message']['content']
            used=response.get('usage',{}).get('completion_tokens',max_tokens)
            if not isinstance(content,str) or not isinstance(used,int) or not 0<=used<=max_tokens:
                raise RuntimeError('Invalid real-model completion metadata')
            record=dict(status='COMPLETE',identity=identity,reservedTokens=max_tokens,
                completionTokens=used,content=content,response=response,
                wallSeconds=time.monotonic()-start,slurmJobId=os.environ['SLURM_JOB_ID'])
            save(path,record)
        self.index+=1
        receipt=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
            callIndex=index,completionTokens=record['completionTokens'])
        if record['status']=='REJECTED_CONTEXT': raise RejectedCall(record['error']['body'],receipt)
        return record['content'],receipt

    def close(self):
        if self.server is not None:
            self.server.terminate()
            try: self.server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.server.kill(); self.server.wait()
            self.server=None
        if self.log is not None: self.log.close(); self.log=None
        if self.lock is not None: self.lock.close(); self.lock=None

    def __exit__(self,*ignored): self.close()
