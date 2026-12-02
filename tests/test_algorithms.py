"""Synthetic fixtures verify orchestration only; never used as experiment results."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from controllers.program import Policy,seed_policy
from search.algorithms import Procedures,retained_origin


class FixtureModel:
    def __init__(self): self.index=0
    def chat(self,system,user,label,max_tokens=2048,temperature=.7,json_output=False,schema=None,grammar=None):
        self.index+=1
        receipt=dict(sha256=hashlib.sha256((user+label).encode()).hexdigest(),path='unit-test-only')
        if not json_output and grammar is None: return 'Synthetic orchestration-test reflection.',receipt
        request=json.loads(user)
        document=copy.deepcopy(seed_policy().document)
        document['dispatch']['score']=['mul',self.index,['var','server_id']]
        if request['activeRole']!='whole':
            role=request['activeRole']
            component=document[role]
            if role=='report': component['intervalMs']=20+self.index
            return json.dumps(dict(thought='Unit test only',component=component)),receipt
        return json.dumps(dict(program=document,thought='Unit test only')),receipt


class FixtureEvaluator:
    def __init__(self): self.panels=set(); self.pairs=set()
    def reserve_panel(self,slot): self.panels.add(slot)
    def panel(self,policy,origin,slot):
        # Deliberately simple deterministic fitness, not a traffic/network model.
        return dict(critical=.5+slot/1000,ordinary=.8,telemetry=100,rows=[])
    def failures(self,candidate): return []
    def pair(self,candidate,index):
        self.pairs.add(index)
        return dict(unitTestFixture=True,measuredDeltaUtility=0)


class AlgorithmOrchestration(unittest.TestCase):
    def test_registration_enforces_all_sources_without_old_amendments(self):
        import registration
        from common import sha
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'src/check.py'
            path.parent.mkdir(); path.write_text('original')
            binary=root/'src/network/out/gcc-release/libtps.so'
            binary.parent.mkdir(parents=True); binary.write_bytes(b'unit-test-only')
            base=root/'development_registration.json'
            base.write_text(json.dumps(dict(sources={'src/check.py':sha(path)},binarySha256=sha(binary))))
            with patch.object(registration,'ROOT',root),patch.object(registration,'require_hpc'):
                registration.development()
                path.write_text('changed')
                with self.assertRaisesRegex(RuntimeError,'Registered source/input changed'):
                    registration.development()

    def test_retained_seed_component_keeps_generated_partner_provenance(self):
        original=seed_policy().document
        previous=dict(document=original,policySha256=Policy(original).sha256,
            origin=dict(methodId='coupleevo2026',kind='shared_seed'))
        document=copy.deepcopy(original);document['dispatch']['score']=3
        origin=dict(methodId='coupleevo2026',kind='generated',
            callReceiptSha256='unit-test-only',callReceipt='unit-test-only')
        fixed=dict(document=document,policySha256=Policy(document).sha256,origin=origin)
        combined=retained_origin(document,previous,fixed,'report')
        self.assertEqual(combined['kind'],'component_recombination')
        self.assertEqual(combined['callReceiptSha256'],origin['callReceiptSha256'])
        self.assertEqual(combined['componentSources']['report']['origin']['kind'],'shared_seed')
        self.assertEqual(combined['componentSources']['dispatch']['origin'],origin)
        self.assertEqual(retained_origin(original,previous,previous,'report'),previous['origin'])
        self.assertIs(retained_origin(document,fixed,previous,'dispatch'),origin)

    def test_seed_component_does_not_invent_a_model_ancestor(self):
        original=seed_policy().document
        seed=dict(document=original,policySha256=Policy(original).sha256,
            origin=dict(methodId='coupleevo2026',kind='shared_seed'))
        document=copy.deepcopy(original);document['dispatch']['score']=3
        with self.assertRaisesRegex(ValueError,'actual model-call provenance'):
            retained_origin(document,seed,seed,'report')

    def run_method(self,method):
        with tempfile.TemporaryDirectory() as directory:
            model,evaluator=FixtureModel(),FixtureEvaluator()
            algorithm=Procedures(method,91001,model,evaluator,Path(directory))
            finalists=algorithm.run()
            self.assertTrue(finalists)
            self.assertLessEqual(model.index,64)
            self.assertLessEqual(12*len(evaluator.panels)+2*len(evaluator.pairs),256)
            return algorithm,evaluator

    def test_proposed_and_ablation_costs(self):
        _,paired=self.run_method('proposed_paired_evidence')
        _,unpaired=self.run_method('proposed_without_paired_evidence')
        self.assertEqual(len(paired.pairs),8)
        self.assertEqual(len(unpaired.pairs),0)
        self.assertEqual(12*len(paired.panels)+2*len(paired.pairs),256)

    def test_reevo_retains_operators(self):
        algorithm,_=self.run_method('reevo2024')
        operations={item['operation'] for item in algorithm.operations}
        self.assertTrue({'initial_population','short_term_reflection','long_term_reflection','crossover','mutation'}<=operations)

    def test_coupleevo_cycles_both_components(self):
        algorithm,_=self.run_method('coupleevo2026')
        operations={item['operation'] for item in algorithm.operations}
        self.assertTrue({'I1','E1','E2','M1','M2','reevaluate_retained_component'}<=operations)
        self.assertEqual({item['role'] for item in algorithm.operations if 'role' in item},{'report','dispatch'})
        self.assertTrue(any(item.get('round')==1 for item in algorithm.operations))


if __name__=='__main__': unittest.main()
