"""Validate and materialize the study design; never run models or simulations."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
CONFIG = ROOT / 'configs/experiment.json'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed(document, split, density, environment, component):
    label = '|'.join(map(str, [document['studyId'], split, density, environment, component]))
    return int(hashlib.sha256(label.encode()).hexdigest()[:8], 16) % 2147483646 + 1


def cases(document):
    scenario = document['scenario']
    for index, (density, load, budget) in enumerate(itertools.product(
        scenario['vehiclesRequested'], scenario['offeredLoad'],
        scenario['aggregateTelemetryIpBytesPerSecond'])):
        yield dict(caseIndex=index, caseId=f'D{density:03}L{round(load*100):03}B{budget:04}',
                   vehiclesRequested=density, load=load, telemetryIpBytesPerSecond=budget)


def test_rows(document):
    token = hashlib.sha256(canonical(document).encode()).hexdigest()
    for case in cases(document):
        for policy_index, policy_seed in enumerate(document['replication']['policySeeds']):
            for method in document['methodIds']:
                if method == 'power4_control' and policy_index != 0:
                    continue  # Reuse this control's paired results; do not invent new replicates.
                for environment in document['replication']['testEnvironmentIds']:
                    keys = [document['studyId'],case['caseId'],method,policy_index,environment]
                    row = dict(case, rowId=hashlib.sha256(canonical(keys).encode()).hexdigest()[:24],
                               draftDesignSha256=token, split='test', methodId=method,
                               policyReplicate=None if method == 'power4_control' else policy_index,
                               policySeed=None if method == 'power4_control' else policy_seed,
                               environmentId=environment, arrayIndex=3*case['caseIndex']+policy_index)
                    row['environmentSeeds'] = {component: seed(document, 'test',
                        case['vehiclesRequested'], environment, component)
                        for component in document['replication']['components']}
                    yield row


def check_legacy():
    """Verify the archived map used by this portable release."""
    provenance=json.loads((ROOT/'inputs/map/provenance.json').read_text())
    for name,value in provenance['files'].items():
        if sha(ROOT/'inputs/map'/name)!=value:
            raise ValueError('Archived map changed: '+name)
    return len(provenance['files'])


def validate(document):
    if document['status'] != 'DESIGN_ONLY_NOT_REGISTERED' or document['execution']['submitReady']:
        raise ValueError('This tool handles the unregistered design only')
    if document['methodIds'] != list(dict.fromkeys(document['methodIds'])):
        raise ValueError('Duplicate method labels')
    if len(document['scenario']['serverRatesWorkUnitsPerSecond']) != 4:
        raise ValueError('The scope requires four servers')
    if len(document['replication']['policySeeds']) != 3:
        raise ValueError('Expected three independent development runs')
    if document['model']['perTaskInference']:
        raise ValueError('The fixed method is offline synthesis')
    config_cases = list(cases(document))
    if len(config_cases) != 12:
        raise ValueError('Expected 12 scenario cells')
    rows = list(test_rows(document))
    if len(rows) != 1920 or len({row['rowId'] for row in rows}) != len(rows):
        raise ValueError('Held-out coverage or row identity is wrong')
    by_method = {method: sum(row['methodId'] == method for row in rows)
                 for method in document['methodIds']}
    if by_method['power4_control'] != 120:
        raise ValueError('Power4 must run once per shared environment, not per learned policy')
    if any(by_method[method] != 360 for method in document['learnedMethodIds']):
        raise ValueError('Missing learned-method replication')
    seen = {}
    for split, environments in [('train', [0]), ('validation', [0, 1]), ('test', list(range(10)))]:
        for density, environment, component in itertools.product(
                document['scenario']['vehiclesRequested'], environments,
                document['replication']['components']):
            value = seed(document, split, density, environment, component)
            identity = (split, density, environment, component)
            if value in seen and seen[value] != identity:
                raise ValueError('Seed collision across environment components or splits')
            seen[value] = identity
    for row in rows:
        for component, value in row['environmentSeeds'].items():
            if seen[value] != ('test', row['vehiclesRequested'], row['environmentId'], component):
                raise ValueError('Held-out seed mismatch')
    provenance = json.loads((ROOT / document['scenario']['mapProvenance']).read_text())
    for name, value in provenance['files'].items():
        if sha(ROOT / 'inputs/map' / name) != value:
            raise ValueError('Study-owned map copy changed: ' + name)
    return rows, by_method


def summary(document, rows, by_method):
    ncases = len(list(cases(document)))
    repeats = len(document['replication']['policySeeds'])
    llm = document['development']['llmPerMethodPerReplicate']
    cosmo = document['development']['cosmoPerCasePerReplicate']
    training_llm = len(document['llmMethodIds'])*repeats*llm['maxPhysicalTrainingEpisodes']
    training_cosmo = ncases*repeats*(cosmo['encoderCollectionEpisodes']+cosmo['jointTrainingEpisodes'])
    validation = len(document['learnedMethodIds'])*repeats*ncases*2*2
    total = training_llm+training_cosmo+validation+len(rows)
    max_tokens = len(document['llmMethodIds'])*repeats*llm['maxGeneratedTokens']
    ceilings = document['resources']
    cpu_hours = sum(ceilings[stage]['tasks']*ceilings[stage]['cpus']*
                    ceilings[stage]['wallHoursPerTask']
                    for stage in ['generator', 'cosmo', 'heldOut', 'support'])
    return dict(status=document['status'], submitReady=False, scenarioCells=ncases,
        heldOutPhysicalRuns=len(rows), heldOutByMethod=by_method,
        trainingEpisodeCeilings=dict(llm=training_llm, cosmo=training_cosmo),
        validationEpisodeCeiling=validation, mainEpisodeCeiling=total,
        totalEpisodeCeilingIncludingChecks=total+document['development']['maxPhysicalImplementationCheckEpisodes'],
        llmCallCeiling=len(document['llmMethodIds'])*repeats*llm['maxModelCalls'],
        generatedTokenCeiling=max_tokens, allocationCpuHourCeiling=cpu_hours,
        simulationSerialHoursSensitivity={str(seconds):round(total*seconds/3600, 2)
            for seconds in ceilings['timingScenariosSecondsPerPhysicalEpisode']},
        inferenceSerialHoursSensitivity={str(rate):round(max_tokens/rate/3600, 2)
            for rate in ceilings['tokensPerSecondScenarios']},
        timingMeasured=False, qualificationChecklist=document['readinessRequired'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materialize', action='store_true', help='Write draft held-out plan and design summary')
    args = parser.parse_args()
    if (ROOT/'registration.json').exists():
        raise SystemExit('Registered design exists; this draft tool cannot rewrite it')
    document = json.loads(CONFIG.read_text())
    rows, by_method = validate(document)
    result = summary(document, rows, by_method)
    result['legacyProtectedFilesVerified'] = check_legacy()
    result['draftDesignSha256'] = hashlib.sha256(canonical(document).encode()).hexdigest()
    if args.materialize:
        for name, content in [('test_plan.jsonl', ''.join(canonical(row)+'\n' for row in rows)),
                              ('design_summary.json', json.dumps(result, indent=2)+'\n')]:
            path = ROOT/'configs'/name
            temporary = path.with_suffix(path.suffix+'.tmp')
            temporary.write_text(content)
            temporary.replace(path)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
