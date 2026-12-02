"""Typed bounded policy expressions; no generated Python code is executed."""
from __future__ import annotations

import hashlib
import json
import math
import random

INTERVALS = (20,25,30,35,40,45,50,100,200)
REPORT_FIELDS = frozenset(('time','queue_work','queue_delay','service_rate','arrival_rate',
    'available','report_age','queue_change','tokens','last_report_queue','last_outcome',
    'idle_resource','head_wait','storage'))
GLOBAL_FIELDS = frozenset(('time','work','critical','slack','local_queue_delay',
    'min_remote_queue_delay','max_remote_age','known_reports','ack_failure_rate',
    'last_response_delay','telemetry_budget','uplink_rate','uplink_trend','remaining_access_time',
    'local_idle_resource','local_head_wait','local_storage'))
SERVER_FIELDS = GLOBAL_FIELDS | frozenset(('server_id','reported_queue_delay','age',
    'known','available','server_rate','local','estimated_path_delay','queue_trend','reported_queue_work'))
NUMERIC_BINARY = frozenset(('add','sub','mul','div','min','max'))
COMPARISONS = frozenset(('lt','le','gt','ge','eq'))


def bounded(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Non-finite program value')
    return max(-1e6,min(1e6,value))


def expression_type(node, fields, counts, depth=1):
    counts[0] += 1
    if depth > 8 or counts[0] > 64:
        raise ValueError('Policy exceeds expression depth or role node limit')
    if type(node) is bool:
        return 'bool'
    if type(node) in (int,float):
        if not math.isfinite(node) or not -1e6 <= node <= 1e6:
            raise ValueError('Invalid numeric constant')
        return 'number'
    if not isinstance(node,list) or not node or not isinstance(node[0],str):
        raise ValueError('Expected a typed expression')
    op,args = node[0],node[1:]
    if op == 'var':
        if len(args) != 1 or not isinstance(args[0],str) or args[0] not in fields:
            raise ValueError('Forbidden or unknown observation: '+str(args))
        return 'number'
    if op == 'm':
        if len(args) != 1 or type(args[0]) is not int or not 0 <= args[0] < 8:
            raise ValueError('Memory index outside [0,7]')
        return 'number'
    arities = {**{name:2 for name in NUMERIC_BINARY|COMPARISONS},
               'and':2,'or':2,'not':1,'neg':1,'abs':1,'log1p':1,'if':3,'clip':3}
    if op not in arities or len(args) != arities[op]:
        raise ValueError('Unknown operation or wrong arity: '+op)
    types = [expression_type(child,fields,counts,depth+1) for child in args]
    if op == 'if':
        if types[0] != 'bool' or types[1] != types[2]:
            raise ValueError('Conditional types do not match')
        return types[1]
    expected = 'bool' if op in {'and','or','not'} else 'number'
    if any(kind != expected for kind in types):
        raise ValueError('Wrong argument type for '+op)
    return 'bool' if op in COMPARISONS or expected == 'bool' else 'number'


def evaluate(node, observations, memory):
    if type(node) is bool:
        return node
    if type(node) in (int,float):
        return float(node)
    op,args = node[0],node[1:]
    if op == 'var':
        return bounded(observations[args[0]])
    if op == 'm':
        return memory[args[0]]
    if op == 'if':
        return evaluate(args[1] if evaluate(args[0],observations,memory) else args[2],observations,memory)
    if op == 'and':
        return evaluate(args[0],observations,memory) and evaluate(args[1],observations,memory)
    if op == 'or':
        return evaluate(args[0],observations,memory) or evaluate(args[1],observations,memory)
    values = [evaluate(child,observations,memory) for child in args]
    if op == 'not': return not values[0]
    if op == 'lt': return values[0] < values[1]
    if op == 'le': return values[0] <= values[1]
    if op == 'gt': return values[0] > values[1]
    if op == 'ge': return values[0] >= values[1]
    if op == 'eq': return values[0] == values[1]
    if op == 'add': result = values[0]+values[1]
    elif op == 'sub': result = values[0]-values[1]
    elif op == 'mul': result = values[0]*values[1]
    elif op == 'div': result = values[0]/values[1] if abs(values[1]) >= 1e-9 else 0.0
    elif op == 'min': result = min(values)
    elif op == 'max': result = max(values)
    elif op == 'neg': result = -values[0]
    elif op == 'abs': result = abs(values[0])
    elif op == 'log1p': result = math.log1p(max(0,values[0]))
    elif op == 'clip': result = max(min(values[1:]),min(max(values[1:]),values[0]))
    else: raise ValueError('Unexpected operation')
    return bounded(result)


class Policy:
    def __init__(self, document):
        # A JSON round trip also removes Python aliases between policy roles.
        self.document = json.loads(json.dumps(document,allow_nan=False))
        document = self.document
        if not isinstance(document,dict) or set(document) != {'version','report','dispatch'} or type(document['version']) is not int or document['version'] != 1:
            raise ValueError('Invalid program schema')
        for role,spec in [('report',{'send':('bool',REPORT_FIELDS),
                                   'intervalMs':('number',REPORT_FIELDS)}),
                          ('dispatch',{'admit':('bool',GLOBAL_FIELDS),
                                       'score':('number',SERVER_FIELDS)})]:
            item = document[role]
            if not isinstance(item,dict) or set(item) != set(spec)|{'memory'}:
                raise ValueError('Invalid '+role+' schema')
            if not isinstance(item['memory'],list) or len(item['memory']) != 8:
                raise ValueError('Each role requires eight memory expressions')
            counts = [0]
            for name,(kind,fields) in spec.items():
                if expression_type(item[name],fields,counts) != kind:
                    raise ValueError('Wrong '+role+' output type')
            memory_fields = REPORT_FIELDS if role == 'report' else GLOBAL_FIELDS
            for node in item['memory']:
                if expression_type(node,memory_fields,counts) != 'number':
                    raise ValueError('Memory values must be numeric')
        encoded = json.dumps(self.document,sort_keys=True,separators=(',',':'),allow_nan=False)
        self.sha256 = hashlib.sha256(encoded.encode()).hexdigest()

    def runtime(self, seed):
        return Runtime(self,seed)


class Runtime:
    def __init__(self, policy, seed):
        self.policy = policy
        self.rng = random.Random(seed)
        self.dispatch_memory = [0.0]*8
        self.report_memory = {}

    def report(self, server, observations):
        if type(server) is not int or server not in (1,2,3):
            raise ValueError('Only remote-server roles produce reports')
        if set(observations) != REPORT_FIELDS:
            raise ValueError('Report observations differ from the role contract')
        memory = self.report_memory.setdefault(server,[0.0]*8)
        program = self.policy.document['report']
        send = evaluate(program['send'],observations,memory)
        proposed = evaluate(program['intervalMs'],observations,memory)
        interval = min(INTERVALS,key=lambda value:(abs(value-proposed),value))
        self.report_memory[server] = [evaluate(node,observations,memory) for node in program['memory']]
        return dict(send=send,intervalMs=interval)

    def dispatch(self, observations, servers):
        if set(observations) != GLOBAL_FIELDS or len(servers) != 4:
            raise ValueError('Dispatch observations differ from the role contract')
        if {server.get('server_id') for server in servers} != {0,1,2,3}:
            raise ValueError('Expected four distinct server observations')
        program,memory = self.policy.document['dispatch'],self.dispatch_memory
        admit = evaluate(program['admit'],observations,memory)
        candidates = []
        for server in servers:
            if set(server) != SERVER_FIELDS-GLOBAL_FIELDS:
                raise ValueError('Server fields cannot override broker/task observations')
            combined = dict(observations,**server)
            if set(combined) != SERVER_FIELDS:
                raise ValueError('Server observations differ from the role contract')
            score = evaluate(program['score'],combined,memory)
            candidates.append((score,int(server['server_id'])))
        best = min(score for score,_ in candidates)
        tied = [server for score,server in candidates if math.isclose(score,best,abs_tol=1e-12,rel_tol=0)]
        selected = self.rng.choice(tied) if admit else -1
        self.dispatch_memory = [evaluate(node,observations,memory) for node in program['memory']]
        return dict(server=selected,scores={str(server):score for score,server in candidates})


def seed_policy():
    """Power4-style starting program shared by every LLM search method."""
    memory = [['m',i] for i in range(8)]
    score = ['add',['var','estimated_path_delay'],['add',
        ['div',['var','work'],['var','server_rate']],
        ['if',['gt',['var','known'],0],
            ['if',['gt',['var','available'],0],
                ['max',0,['sub',['var','reported_queue_delay'],['var','age']]],1e6],1]]]
    return Policy(dict(version=1,report=dict(send=True,intervalMs=100,memory=memory),
                       dispatch=dict(admit=True,score=score,memory=memory)))
