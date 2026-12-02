"""Regression tests for the observed V1 failures, never performance data."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from controllers.program import Policy,seed_policy,GLOBAL_FIELDS,SERVER_FIELDS
from search.algorithms import Procedures
from search.prompts import program_prompt
from search.schema import parse_output
from search.grammar import grammar
from test_algorithms import FixtureModel,FixtureEvaluator


class Contracts(unittest.TestCase):
    def test_retained_components_do_not_inflate_generation_diagnostics(self):
        from plots import generated_candidates
        first=dict(valid=True,slot=1,origin=dict(kind='generated',callReceiptSha256='first-model-call'))
        retained=dict(valid=True,slot=9,origin=first['origin'])
        second=dict(valid=False,slot=2,origin=dict(kind='generated',callReceiptSha256='second-model-call'))
        seed=dict(valid=True,slot=0,origin=dict(kind='shared_seed'))
        recombined=dict(valid=True,slot=10,origin=dict(kind='component_recombination',callReceiptSha256='first-model-call'))
        self.assertEqual(generated_candidates([seed,first,second,retained,recombined]),[first,second])

    def test_one_role_contract_and_unchanged_partner(self):
        base=dict(document=seed_policy().document)
        for role in ['report','dispatch']:
            request=json.loads(program_prompt('test',{},role))
            self.assertIn('component',request['contract']['output'])
            self.assertNotIn('exactly version',request['contract']['output'])
            component=copy.deepcopy(base['document'][role])
            if role=='dispatch': component['score']=['neg',['var','server_id']]
            else: component['intervalMs']=50
            parsed,_=parse_output(json.dumps(dict(component=component,thought='test')),role,base)
            other='report' if role=='dispatch' else 'dispatch'
            self.assertEqual(parsed[other],base['document'][other])
            with self.assertRaises(ValueError): parse_output(json.dumps(base['document']),role,base)

    def test_wrong_role_and_variadic_operators_remain_invalid(self):
        base=dict(document=seed_policy().document)
        for bad in [['var','server_id'],['add',1,2,3]]:
            component=copy.deepcopy(base['document']['report']);component['intervalMs']=bad
            with self.assertRaises(ValueError):
                parse_output(json.dumps(dict(component=component,thought='test')),'report',base)

    def test_common_charged_repair_keeps_raw_receipts(self):
        class RepairModel(FixtureModel):
            def chat(self,*args,**kwargs):
                if self.index==0:
                    self.index+=1
                    return '{}',dict(sha256='invalid-first',path='unit-test-only')
                return super().chat(*args,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            model=RepairModel(); evaluator=FixtureEvaluator()
            proc=Procedures('reevo2024',91001,model,evaluator,Path(d))
            item=proc.generate('test',{},'unit-only')
            self.assertTrue(item['valid']);self.assertEqual(model.index,2)
            self.assertEqual(len(item['origin']['attempts']),2)
            self.assertEqual(evaluator.panels,{0})

    def test_reevo_never_calls_seed_fallback_a_completed_search(self):
        class InvalidModel(FixtureModel):
            def chat(self,*args,**kwargs):
                self.index+=1
                return '{}',dict(sha256='invalid',path='unit-test-only')
        with tempfile.TemporaryDirectory() as d:
            proc=Procedures('reevo2024',91001,InvalidModel(),FixtureEvaluator(),Path(d))
            with self.assertRaisesRegex(RuntimeError,'fewer than two distinct-fitness'):
                proc.run()

    def test_reevo_keeps_seed_in_initial_parent_pool(self):
        class ScoreEvaluator(FixtureEvaluator):
            def panel(self,policy,origin,slot):
                return dict(critical=1 if slot==0 else 0,ordinary=.8,telemetry=100,rows=[])
        with tempfile.TemporaryDirectory() as d:
            proc=Procedures('reevo2024',91001,FixtureModel(),ScoreEvaluator(),Path(d))
            proc.run()
            self.assertTrue(any(x['operation']=='crossover' for x in proc.operations))

    def test_changed_routing_changes_selected_server_in_real_bridge(self):
        from controllers.worker import Worker
        from collections import Counter
        import hashlib
        import io
        for score,wanted in [(['var','server_id'],0),(['neg',['var','server_id']],3)]:
            document=copy.deepcopy(seed_policy().document);document['dispatch']['score']=score
            obs={field:0 for field in GLOBAL_FIELDS}
            servers=[{field:(i if field=='server_id' else 0) for field in SERVER_FIELDS-GLOBAL_FIELDS} for i in range(4)]
            # Exercise the unmodified handler; actual TCP transport is checked on HPC.
            worker=Worker.__new__(Worker)
            worker.runtime=Policy(document).runtime(1);worker.token='unit-test-only'
            worker.sequence=0;worker.training=False;worker.decisions=Counter()
            worker.decision_times=[];worker.prefix=hashlib.sha256();worker.log=io.StringIO()
            response=worker.handle(dict(token='unit-test-only',seq=1,op='dispatch',role='broker0',obs=obs,servers=servers))
            self.assertEqual(response['server'],wanted)

    def test_grammar_is_finite_and_role_specific(self):
        text=grammar('report')
        self.assertIn('root ::= ws',text)
        line=next(x for x in text.splitlines() if x.startswith('r-n8 ::='))
        self.assertNotIn('r-n9',line)
        self.assertNotIn('server_id',line)
        self.assertIn('queue_work',line)
        self.assertIn('"thought"',json.loads(program_prompt('test',{},'report'))['contract']['output'])


if __name__=='__main__': unittest.main()
