"""Shared policy language and task description for every frozen-model method."""
import json

from controllers.program import GLOBAL_FIELDS,REPORT_FIELDS,SERVER_FIELDS,seed_policy

SYSTEM='You design compact network-control programs. Follow the supplied observation and bounded-program contract exactly. Never invent simulator outcomes.'


def contract(role=None):
    return dict(task='Joint server telemetry and four-server admission/routing under a hard IP-byte budget. Maximize 0.8 critical on-time completion + 0.2 ordinary on-time completion. Rejected and failed tasks remain in denominators.',
        deployment='The program executes without any LLM call. Server 0 is local, 1/2/3 remote. A broker sees remote state only through delivered packets.',
        expressionGrammar={'numericLeaf':'finite number in [-1e6,1e6], ["var",field], or ["m",slot] with slot 0..7',
            'booleanLeaf':'true or false',
            'numericBinary':['add','sub','mul','div','min','max'],
            'comparisonBinary':['lt','le','gt','ge','eq'],
            'booleanOperators':'["and",bool,bool], ["or",bool,bool], ["not",bool]',
            'numericUnary':['neg','abs','log1p'],
            'conditional':'["if",boolean,thenExpression,elseExpression], same branch types',
            'clamp':'["clip",number,lower,upper]',
            'bounds':'At most 64 total expression nodes per role, depth 8; eight numeric memory expressions per role. Every role expression reads old memory, then memory updates simultaneously.',
            'division':'Near-zero denominators return 0; arithmetic is saturated to [-1e6,1e6].'},
        report={'fields':sorted(REPORT_FIELDS),'send':'boolean expression',
            'intervalMs':'numeric expression rounded to nearest of 20,25,30,35,40,45,50,100,200',
            'memory':'array of eight numeric expressions, separate memory for each reporting server',
            'budget':'tokens is local remaining allowance. Raw report + acknowledgment transaction reserves 104 IP bytes. No-send consumes zero; a denied send exposes no fresh state.'},
        dispatch={'admitFields':sorted(GLOBAL_FIELDS),'scoreFields':sorted(SERVER_FIELDS),
            'admit':'boolean expression; false rejects the task',
            'score':'numeric expression evaluated for each server; lowest score wins with seeded randomized ties',
            'memory':'eight numeric expressions using only the global fields, shared by broker decisions',
            'units':'time, age, queue delays, head wait, slack and access-time estimate are seconds; service_rate/server_rate are work/s; queue_work is work units; storage is bytes; uplink rates are bits/s; known/available/critical/local are 0/1.',
            'locality':'local_queue_delay is current. reported_queue_delay/work are the last measured remote values; age is time since measurement, not elapsed since receipt. Unknown remote state has known=0.'},
        commonSeed=seed_policy().document,
        output=('Return exactly {"component": <the '+role+' object>, "thought": <at most 320 characters>}. The evaluator copies the other role unchanged. No program wrapper or other keys.' if role else
                'Return exactly {"program": {"version":1,"report":{send,intervalMs,memory},"dispatch":{admit,score,memory}}, "thought": <at most 320 characters>}. No other keys.'),
        compactness='Keep expressions shallow and compact. The eight memory expressions count toward the 64-node limit for each role. Use ["m",i] to retain memory. No invented fields or variable-arity operations.')


def program_prompt(instruction,context,role=None):
    return json.dumps(dict(contract=contract(role),activeRole=role or 'whole',instruction=instruction,context=context),separators=(',',':'))
