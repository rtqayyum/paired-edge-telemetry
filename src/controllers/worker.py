"""Local authenticated simulator bridge and observer; no model inference here."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import socket
import socketserver
import threading
import time

from common import canonical, save


class Worker:
    def __init__(self, runtime, directory, token, training=False, intervention=None):
        self.runtime=runtime
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.token=token
        self.training=training
        self.intervention=intervention
        self.sequence=0
        self.prefix=hashlib.sha256()
        self.intervention_record=None
        self.report_decisions=Counter()
        self.offered={}
        self.terminals={}
        self.decisions=Counter()
        self.decision_times=[]
        self.errors=[]
        self.response_latencies=[]
        self.log=gzip.open(self.directory/'events.jsonl.gz','wt',encoding='utf-8')
        worker=self

        class Handler(socketserver.StreamRequestHandler):
            def setup(self):
                self.request.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                super().setup()

            def handle(self):
                for line in self.rfile:
                    if len(line)>1024*1024:
                        raise ValueError('Simulator message exceeds limit')
                    message=json.loads(line)
                    try:
                        result=worker.handle(message)
                        result.update(ok=True,seq=message['seq'])
                    except Exception as exc:
                        worker.errors.append(repr(exc))
                        result=dict(ok=False,seq=message.get('seq'),error=repr(exc))
                    self.wfile.write((canonical(result)+'\n').encode())
                    self.wfile.flush()

        class Server(socketserver.TCPServer):
            allow_reuse_address=False

        self.server=Server(('127.0.0.1',0),Handler)
        self.port=self.server.server_address[1]
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()

    def handle(self,message):
        if message.get('token')!=self.token or message.get('seq')!=self.sequence+1:
            raise ValueError('Simulator authentication or sequence mismatch')
        self.sequence=message['seq']
        if not self.training and 'oracle' in message:
            raise ValueError('Privileged training data reached an evaluation worker')
        clean={key:value for key,value in message.items() if key!='token'}
        op,role=message['op'],message['role']
        response={}
        start=time.perf_counter_ns()
        if op=='report':
            server=message['server']
            if role!='remote'+str(server): raise ValueError('Reporting role mismatch')
            self.report_decisions[server]+=1
            if hasattr(self.runtime,'report_message'):
                response=self.runtime.report_message(message)
            else:
                response=self.runtime.report(server,message['obs'])
            response['decisionIndex']=self.report_decisions[server]
            match=(self.intervention and server==self.intervention['server'] and
                   self.report_decisions[server]==self.intervention['decision'])
            if match:
                before=self.prefix.copy()
                before.update(canonical(clean).encode())
                self.intervention_record=dict(prefixSha256=before.hexdigest(),
                    server=server,decision=self.report_decisions[server],time=message['time'],
                    observation=message['obs'],naturalSend=response['send'],
                    interventionSend=self.intervention['send'])
                response['send']=bool(self.intervention['send'])
        elif op=='dispatch':
            if role!='broker0': raise ValueError('Dispatch role mismatch')
            if hasattr(self.runtime,'dispatch_message'):
                response=self.runtime.dispatch_message(message)
            else:
                response=self.runtime.dispatch(message['obs'],message['servers'])
        elif op=='report_effect':
            if role!='remote'+str(message['server']): raise ValueError('Actuator role mismatch')
            if self.training and hasattr(self.runtime,'report_effect'):
                self.runtime.report_effect(message)
        elif op=='offered':
            if not role.startswith('client') or message['taskId'] in self.offered:
                raise ValueError('Invalid offered-task event')
            self.offered[message['taskId']]=dict(critical=message['critical'],
                created=message['created'],deadline=message['deadline'],work=message['work'],role=role)
        elif op=='terminal':
            key=message['taskId']
            if not role.startswith('client') or key not in self.offered or key in self.terminals:
                raise ValueError('Missing, duplicate or unauthorized terminal event')
            offered=self.offered[key]
            if offered['role']!=role: raise ValueError('A task changed its originating client')
            if any(offered[name]!=message[name] for name in ['critical','created','deadline']):
                raise ValueError('Task identity changed between offered and terminal events')
            if message['status'] not in {'success','rejected','late','unanswered'}:
                raise ValueError('Unknown terminal outcome')
            self.terminals[key]=clean
            if message['status']!='unanswered': self.response_latencies.append(message['latency'])
            if self.training and hasattr(self.runtime,'observe_terminal'):
                self.runtime.observe_terminal(message)
        else:
            raise ValueError('Unknown simulator operation: '+str(op))
        elapsed=(time.perf_counter_ns()-start)/1000
        if op in {'report','dispatch'}:
            self.decisions[op]+=1
            self.decision_times.append(elapsed)
        record=dict(request=clean,response=response)
        encoded=canonical(record)
        self.prefix.update(encoded.encode())
        self.log.write(encoded+'\n')
        return response

    def close(self,successful=True):
        # The simulator process has exited before shutdown; its TCP fd is closed.
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)
        if self.thread.is_alive(): raise RuntimeError('Policy worker did not terminate')
        if successful and hasattr(self.runtime,'end_episode'):
            self.runtime.end_episode()
        self.log.close()
        if successful and (self.errors or set(self.terminals)!=set(self.offered)):
            raise RuntimeError('Worker errors or incomplete task observer: '+repr(self.errors))
        if successful and self.intervention and self.intervention_record is None:
            raise RuntimeError('Prespecified intervention event was not reached')
        outcomes=Counter((bool(value['critical']),value['status']) for value in self.terminals.values())
        times=sorted(self.decision_times)
        latencies=sorted(self.response_latencies)
        result=dict(status='PASS' if successful and not self.errors else 'FAILED',
            offered=len(self.offered),terminal=len(self.terminals),
            outcomes={('critical' if critical else 'ordinary')+'_'+status:value
                      for (critical,status),value in outcomes.items()},
            decisions=dict(self.decisions),errors=self.errors,
            decisionTimeUs=dict(mean=sum(times)/len(times) if times else 0,
                                p99=times[min(len(times)-1,int(.99*len(times)))] if times else 0),
            intervention=self.intervention_record,eventStreamSha256=self.prefix.hexdigest(),
            respondingLatencyQuantiles={str(q):latencies[min(len(latencies)-1,int(q*len(latencies)))] if latencies else None
                                        for q in [.5,.95,.99]},training=self.training)
        save(self.directory/'worker.json',result)
        return result
