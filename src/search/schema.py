"""Strict shared output parsing; executable bounds are checked by Policy."""
import copy
import json
from controllers.program import Policy


def parse_output(content,role=None,base=None):
    value=json.loads(content)
    key='component' if role else 'program'
    if not isinstance(value,dict) or set(value)!={key,'thought'} or not isinstance(value['thought'],str):
        raise ValueError('Expected exactly '+key+' and thought')
    if len(value['thought'])>320: raise ValueError('Thought exceeds 320 characters')
    if role:
        document=copy.deepcopy(base['document'])
        document[role]=value['component']
    else: document=value['program']
    return Policy(document).document,value['thought']
