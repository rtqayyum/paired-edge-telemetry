"""Verify the released frozen measurements. Standard library only; no simulation."""
from pathlib import Path
import collections
import hashlib
import json
import math
import statistics

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT/name).read_text())


def verify():
    archive=ROOT/'results/archive'
    summary=load('results/archive/summary.json');audit=load('results/archive/audit.json')
    if audit['status']!='PASS' or sha(archive/'summary.json')!=audit['summarySha256']:
        raise RuntimeError('Archived summary differs from its completed audit')
    confirmation=load('provenance/confirmation.json')
    if sha(ROOT/'provenance/confirmation.json')!=audit['registrationSha256']:
        raise RuntimeError('Archived confirmation registration changed')
    rows=[]
    for index in range(36):
        path=archive/'test'/f'case-{index:02}.json'
        done=json.loads(path.with_suffix('.done').read_text())
        data=json.loads(path.read_text())
        if done['status']!='PASS' or done['resultSha256']!=sha(path):
            raise RuntimeError('A test batch changed: '+path.name)
        if data['registrationSha256']!=audit['registrationSha256']:
            raise RuntimeError('Batch belongs to a different confirmation')
        rows+=data['rows']
    expected={row['rowId']:row for row in confirmation['rows']}
    if len(rows)!=1920 or len({r['rowId'] for r in rows})!=1920 or {r['rowId'] for r in rows}!=set(expected):
        raise RuntimeError('Missing, duplicate, or unexpected episode rows')
    for row in rows:
        if any(row[k]!=v for k,v in expected[row['rowId']].items()):
            raise RuntimeError('Episode metadata differs from original registration')
        m=row['metrics']
        for cls in ['Critical','Ordinary']:
            offered=m['offered'+cls]
            if sum(m[k+cls] for k in ['success','late','rejected','unanswered'])!=offered:
                raise RuntimeError('Task conservation failed')
            if not math.isclose(m[cls.lower()+'Completion'],m['success'+cls]/offered,abs_tol=1e-12):
                raise RuntimeError('Completion denominator changed')
        if m['controlIpBytesSent']>50*row['telemetryIpBytesPerSecond']+1e-6:
            raise RuntimeError('Telemetry byte ceiling exceeded')
    counts=collections.Counter(r['methodId'] for r in rows)
    if len(counts)!=6 or counts['power4_control']!=120 or any(n!=360 for m,n in counts.items() if m!='power4_control'):
        raise RuntimeError('Incorrect method replication')
    for method,values in summary['methodSummary'].items():
        own=[r for r in rows if r['methodId']==method]
        for key in ['criticalCompletion','ordinaryCompletion','telemetryIpBytesPerSecond','responseCoverage','meanPolicyAndIpcTimeUs']:
            mean=statistics.mean(r['metrics'][key] for r in own)
            if not math.isclose(mean,values[key],abs_tol=1e-9):raise RuntimeError('Aggregate differs: '+method+'/'+key)
    scope=load('configs/reporting_scope.json');reported=load('results/reported/summary.json')
    methods=scope['reportedMethods'];subset=[r for r in rows if r['methodId'] in methods]
    if len(subset)!=1560 or reported['physicalTestRuns']!=1560 or reported['originalPhysicalTestRuns']!=1920:
        raise RuntimeError('Reporting scope differs')
    if reported['methodSummary']!={m:summary['methodSummary'][m] for m in methods}:
        raise RuntimeError('Reported method means differ from archived values')
    comparisons=[r for r in summary['comparisons'] if r['baseline'] in methods]
    if reported['comparisons']!=comparisons or reported['originalComparisonFamilySize']!=4:
        raise RuntimeError('Original adjusted comparisons were changed')
    if len(comparisons)!=3 or any(r['overallImprovementSupported'] for r in comparisons):
        raise RuntimeError('Unsupported reporting claim')
    for p in (ROOT/'policies').glob('*/seed-*.json'):
        exported=json.loads(p.read_text())
        canonical=json.dumps(exported['program'],sort_keys=True,separators=(',',':'),allow_nan=False)
        if hashlib.sha256(canonical.encode()).hexdigest()!=exported['policySha256']:
            raise RuntimeError('Exported policy fingerprint mismatch: '+str(p))
    archived_receipts=0
    for name,expected_hash in confirmation['selectedFiles'].items():
        if name.startswith(('results/generation/','results/cosmo/')) and not name.endswith('.pt'):
            path=ROOT/name.replace('results/','results/archive/',1)
            if sha(path)!=expected_hash:raise RuntimeError('Original selection/call receipt changed: '+name)
            archived_receipts+=1
    for method,records in summary['developmentCosts'].items():
        if not isinstance(records,list):continue
        for expected_cost in records:
            directory=archive/'generation'/method/('seed-'+str(expected_cost['policySeed']))
            calls=[json.loads(p.read_text()) for p in sorted((directory/'model_calls').glob('call-*.json'))]
            if any(c['status'] not in ['COMPLETE','REJECTED_CONTEXT'] for c in calls):
                raise RuntimeError('Unresolved archived model request')
            measured=dict(modelCalls=len(calls),completionTokens=sum(c['completionTokens'] for c in calls),
                chargedCompletionTokenCredits=sum(c['completionTokens'] if c['status']=='COMPLETE' else c['reservedTokens'] for c in calls),
                contextRejectedRequests=sum(c['status']=='REJECTED_CONTEXT' for c in calls),
                unknownRequestDurationCount=sum(c.get('wallSeconds') is None for c in calls))
            if any(expected_cost[k]!=v for k,v in measured.items()):
                raise RuntimeError('Archived model costs differ: '+method)
    manifest=ROOT/'provenance/release_manifest.json'
    if manifest.exists():
        for name,value in json.loads(manifest.read_text())['files'].items():
            if sha(ROOT/name)!=value:raise RuntimeError('Release file changed: '+name)
    return dict(status='PASS',fullCampaignEpisodes=1920,reportedEpisodes=1560,
                fullCampaignMethods=6,reportedMethods=5,originalComparisonFamilySize=4,
                displayedComparisons=3,sourceSummarySha256=audit['summarySha256'],
                originalSelectionAndCallReceiptsVerified=archived_receipts,
                rawPacketTracesAndNeuralWeightsIncluded=False)


if __name__=='__main__':print(json.dumps(verify(),indent=2))
