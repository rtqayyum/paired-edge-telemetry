"""Derive the reported five-arm view without refitting tests or changing archives."""
from pathlib import Path
import json
import hashlib

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'results/archive/summary.json';s=json.loads(source.read_text())
    scope=json.loads((ROOT/'configs/reporting_scope.json').read_text());methods=scope['reportedMethods']
    rows=[]
    for p in sorted((ROOT/'results/archive/test').glob('case-*.json')):
        rows += [r for r in json.loads(p.read_text())['rows'] if r['methodId'] in methods]
    assert len(rows)==1560
    output=dict(status='VERIFIED_REPORTING_SUBSET',physicalTestRuns=1560,originalPhysicalTestRuns=1920,
        sourceSummarySha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        methodSummary={m:s['methodSummary'][m] for m in methods},
        comparisons=[c for c in s['comparisons'] if c['baseline'] in methods],
        perCase={i:{m:case[m] for m in methods} for i,case in s['perCase'].items()},
        developmentCosts={m:v for m,v in s['developmentCosts'].items() if m in methods},
        originalComparisonFamilySize=4,reportingDecision=scope['reportingDecision'],
        uncertainty=s['uncertainty'],ordinaryGuard=s['ordinaryGuard'])
    destination=ROOT/'results/reported';destination.mkdir(parents=True,exist_ok=True)
    (destination/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    (destination/'episodes.json').write_text(json.dumps(dict(physicalTestRuns=1560,rows=rows),indent=2)+'\n')
    print('EXPORTED_REPORTED_RESULTS 1560 episodes; original adjusted tests unchanged')


if __name__=='__main__':main()
