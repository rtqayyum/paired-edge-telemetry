"""Source-locked development and confirmation registrations for one campaign."""
from pathlib import Path
import json

from common import ROOT,config,digest,load_environment,require_hpc,save,sha


def source_hashes():
    paths=[]
    for directory in ['src','hpc','tests']:
        for path in (ROOT/directory).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or 'out' in path.parts or '_m.' in path.name:
                continue
            if path.suffix in {'.py','.cc','.msg','.ned','.xml','.hpp','.sh','.txt','.json'} or path.name.startswith('Batch'):
                paths.append(path)
    paths += [ROOT/'configs/experiment.json',ROOT/'configs/test_plan.jsonl',
              ROOT/'inputs/map/map.osm.xml',ROOT/'inputs/map/map.net.xml']
    return {str(path.relative_to(ROOT)):sha(path) for path in sorted(set(paths))}


def verify(document):
    for name,expected in document['sources'].items():
        if sha(ROOT/name)!=expected: raise RuntimeError('Registered source/input changed: '+name)
    if sha(ROOT/'src/network/out/gcc-release/libtps.so')!=document['binarySha256']:
        raise RuntimeError('Registered packet library changed')
    return document


def development():
    require_hpc()
    path=ROOT/'development_registration.json'
    if not path.exists(): raise RuntimeError('Development registration is required before campaign computation')
    document=json.loads(path.read_text())
    amendment_path=ROOT/'amendments/recovery_2026_12_01/amendment.json'
    if amendment_path.exists():
        amendment=json.loads(amendment_path.read_text())
        allowed={'src/search/qwen.py','src/search/algorithms.py','src/registration.py',
                 'src/confirm.py','src/analyze.py'}
        if (amendment['status']!='RECORDED_PRE_TEST_IMPLEMENTATION_CORRECTION'
                or amendment['baseDevelopmentSha256']!=sha(path)
                or set(amendment['sourceCorrections'])!=allowed
                or set(amendment['addedSources'])!={'tests/test_recovery.py'}):
            raise RuntimeError('Invalid pre-test recovery amendment')
        snapshot=amendment['beforeSnapshot']
        if sha(ROOT/snapshot['path'])!=snapshot['sha256']:
            raise RuntimeError('Pre-recovery snapshot changed')
        for name,change in amendment['sourceCorrections'].items():
            if document['sources'][name]!=change['originalSha256']:
                raise RuntimeError('Recovery does not match registered source: '+name)
            document['sources'][name]=change['correctedSha256']
        document['sources'].update(amendment['addedSources'])
        document['developmentAmendments']=[dict(path=str(amendment_path.relative_to(ROOT)),
            sha256=sha(amendment_path)),snapshot]
    return verify(document)


def freeze_development():
    require_hpc()
    qualification=json.loads((ROOT/'results/qualification/qualification.json').read_text())
    release=json.loads((ROOT/'results/release_check.json').read_text())
    if qualification['status']!='PASS' or release['status']!='PASS':
        raise RuntimeError('Method and release checks must both pass')
    qualified=json.loads((ROOT/'jobs/qualify.json').read_text())
    if qualification['slurmJobId']!=qualified['jobId']:
        raise RuntimeError('Qualification artifact belongs to another job')
    for name,expected in qualified['sources'].items():
        if sha(ROOT/name)!=expected: raise RuntimeError('Qualified implementation changed: '+name)
    binary=ROOT/'src/network/out/gcc-release/libtps.so'
    if sha(binary)!=qualification['binarySha256'] or sha(binary)!=release['binarySha256']:
        raise RuntimeError('Qualified and released packet libraries differ')
    document=dict(status='DEVELOPMENT_REGISTERED',studyId=config()['studyId'],
        agreedOn='2026-11-29',sources=source_hashes(),binarySha256=sha(binary),
        configuration=config(),model=load_environment()['model'],
        initialActuationDelaySeconds=release['actuationDelaySeconds'],
        qualificationSha256=sha(ROOT/'results/qualification/qualification.json'),
        releaseCheckSha256=sha(ROOT/'results/release_check.json'),
        rule='All listed procedures, budgets, selection rules and scenarios are fixed before campaign development. Confirmation is locked after selection and before held-out inputs.')
    path=ROOT/'development_registration.json'
    if path.exists():
        if json.loads(path.read_text())!=document: raise RuntimeError('A different development registration exists')
    else: save(path,document)
    return document


def confirmation():
    require_hpc()
    document=verify(json.loads((ROOT/'registration.json').read_text()))
    if document['developmentSha256']!=sha(ROOT/'development_registration.json'):
        raise RuntimeError('Development registration changed')
    for name,expected in document['selectedFiles'].items():
        if sha(ROOT/name)!=expected: raise RuntimeError('Selected policy changed: '+name)
    return document
