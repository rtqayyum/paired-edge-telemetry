"""Explicit bounded typed GBNF for the pinned llama.cpp server.

Avoids its documented broken prefixItems/nested-ref JSON-schema features.
Policy still checks role-total node counts, numeric bounds and thought length.
"""
import json

from controllers.program import REPORT_FIELDS,GLOBAL_FIELDS,SERVER_FIELDS


def grammar(role=None):
    if role not in (None,'report','dispatch'): raise ValueError('Unknown generation role')
    rules=[]
    def literal(text): return json.dumps(text)
    def token(value): return literal(json.dumps(value,separators=(',',':')))+' ws'
    def seq(*parts): return ' '.join(parts)
    comma=literal(',')+' ws'
    def array(*parts): return seq(literal('['),'ws',(' '+comma+' ').join(parts),literal(']'),'ws')
    def obj(properties):
        parts=[seq(token(name),literal(':'),'ws',value) for name,value in properties]
        return seq(literal('{'),'ws',(' '+comma+' ').join(parts),literal('}'),'ws')
    for scope,fields in [('r',REPORT_FIELDS),('g',GLOBAL_FIELDS),('s',SERVER_FIELDS)]:
        for depth in range(8,0,-1):
            nums=['number',array(token('var'),'('+ ' | '.join(token(f) for f in sorted(fields))+')'),
                  array(token('m'),'memory-index')]
            bools=[token(True),token(False)]
            if depth<8:
                num=f'{scope}-n{depth+1}';boo=f'{scope}-b{depth+1}'
                for op in ['add','sub','mul','div','min','max']: nums.append(array(token(op),num,num))
                for op in ['neg','abs','log1p']: nums.append(array(token(op),num))
                nums.extend([array(token('clip'),num,num,num),array(token('if'),boo,num,num)])
                for op in ['lt','le','gt','ge','eq']: bools.append(array(token(op),num,num))
                for op in ['and','or']: bools.append(array(token(op),boo,boo))
                bools.extend([array(token('not'),boo),array(token('if'),boo,boo,boo)])
            rules.append(f'{scope}-n{depth} ::= '+ ' | '.join(nums))
            rules.append(f'{scope}-b{depth} ::= '+ ' | '.join(bools))
    rules.extend([
        'report ::= '+obj([('send','r-b1'),('intervalMs','r-n1'),('memory',array(*(['r-n1']*8)))]),
        'dispatch ::= '+obj([('admit','g-b1'),('score','s-n1'),('memory',array(*(['g-n1']*8)))]),
        'policy ::= '+obj([('version',token(1)),('report','report'),('dispatch','dispatch')])])
    root=obj([('component',role),('thought','string')]) if role else obj([('program','policy'),('thought','string')])
    return '\n'.join(['root ::= ws '+root]+rules+[
        r'ws ::= [ \t\n\r]*',
        r'number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws',
        r'memory-index ::= [0-7] ws',
        r'string ::= "\"" char{0,320} "\"" ws',
        r'char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})',
    ])+'\n'
