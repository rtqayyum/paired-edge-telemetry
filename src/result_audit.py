"""Validate analysis artifacts without any document-building dependency."""
import json
from common import sha

def load_audit(root):
    complete=json.loads((root/'results/COMPLETE.json').read_text())
    if complete['status']!='PASS' or complete['physicalTestRuns']!=1920:
        raise RuntimeError('The full confirmation audit must pass')
    for name,key in [('summary.json','summarySha256'),('REPORT.md','reportSha256')]:
        if sha(root/'results'/name)!=complete[key]: raise RuntimeError('Analysis artifact changed: '+name)
    if sha(root/'registration.json')!=complete['registrationSha256']:
        raise RuntimeError('Confirmation registration changed')
    summary=json.loads((root/'results/summary.json').read_text())
    registration=json.loads((root/'registration.json').read_text())
    if len(registration['rows'])!=1920 or len(summary['comparisons'])!=4:
        raise RuntimeError('Full original coverage is required')
    return summary,registration,complete
