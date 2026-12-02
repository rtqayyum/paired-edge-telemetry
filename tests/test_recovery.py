"""Mechanical recovery regressions. Synthetic fixtures are never results."""
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import save,sha
from search import qwen
from search.algorithms import Procedures
from test_algorithms import FixtureModel,FixtureEvaluator


class Recovery(unittest.TestCase):
    def model(self,directory):
        model=qwen.Qwen.__new__(qwen.Qwen)
        model.directory=directory;model.seed=91001;model.max_calls=64;model.max_tokens=131072
        model.index=0;model.replay_only=False;model.environment=dict(model={},llamaIdentity={})
        model.endpoint='http://unit-test-only.invalid'
        return model

    def rejection(self,message):
        return urllib.error.HTTPError('unit-test-only',400,'Bad Request',{},io.BytesIO(message.encode()))

    def test_context_rejection_is_durable_charged_and_not_fabricated(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);model=self.model(root)
            error=self.rejection('request (12407 tokens) exceeds the available context size (8192 tokens)')
            with patch.object(qwen,'ROOT',root),patch.object(qwen,'http',side_effect=error) as request,patch.dict(os.environ,SLURM_JOB_ID='unit-only'):
                with self.assertRaises(qwen.RejectedCall): model.chat('s','u','repair',max_tokens=2048)
                path=root/'call-000.json';record=json.loads(path.read_text());before=path.read_bytes()
                self.assertEqual(record['status'],'REJECTED_CONTEXT');self.assertEqual(record['completionTokens'],0)
                self.assertEqual(qwen.charged_tokens(record),2048);self.assertNotIn('content',record)
                model.index=0
                with self.assertRaises(qwen.RejectedCall): model.chat('s','u','repair',max_tokens=2048)
                self.assertEqual(model.index,1);self.assertEqual(path.read_bytes(),before);request.assert_called_once()

    def test_accepted_calls_replay_with_identical_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);model=self.model(root)
            response=dict(choices=[dict(message=dict(content='actual fixture completion'))],usage=dict(completion_tokens=3))
            with patch.object(qwen,'ROOT',root),patch.object(qwen,'http',return_value=response) as request,patch.dict(os.environ,SLURM_JOB_ID='unit-only'):
                first=model.chat('s','u','test');data=(root/'call-000.json').read_bytes();model.index=0
                self.assertEqual(model.chat('s','u','test'),first)
                self.assertEqual(set(first[1]),{'path','sha256','callIndex','completionTokens'})
                self.assertEqual((root/'call-000.json').read_bytes(),data);request.assert_called_once()

    def test_unknown_http_errors_and_incomplete_calls_still_stop(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);model=self.model(root)
            with patch.object(qwen,'ROOT',root),patch.object(qwen,'http',side_effect=self.rejection('unknown grammar failure')),patch.dict(os.environ,SLURM_JOB_ID='unit-only'):
                with self.assertRaises(urllib.error.HTTPError):model.chat('s','u','test')
                self.assertEqual(json.loads((root/'call-000.json').read_text())['status'],'STARTED')
                with self.assertRaisesRegex(RuntimeError,'Unresolved'):model.chat('s','u','test')

    def test_replay_only_cannot_add_model_requests(self):
        with tempfile.TemporaryDirectory() as d:
            model=self.model(Path(d));model.replay_only=True
            with self.assertRaisesRegex(RuntimeError,'Replay-only'):model.chat('s','u','test')
            self.assertFalse(list(Path(d).glob('call-*.json')))

    def test_rejected_candidate_reserves_a_panel_without_extra_retry(self):
        class Rejecting(FixtureModel):
            def chat(self,*args,**kwargs):
                self.index+=1
                raise qwen.RejectedCall('fixed context rejected',dict(path='unit-only',sha256='unit-only',callIndex=0,completionTokens=0))
        with tempfile.TemporaryDirectory() as d:
            model=Rejecting();evaluation=FixtureEvaluator();proc=Procedures('reevo2024',91001,model,evaluation,Path(d))
            result=proc.generate('unit-only',{},'test')
            self.assertFalse(result['valid']);self.assertEqual(evaluation.panels,{0});self.assertEqual(model.index,1)

    def test_completed_evolution_can_stop_at_convergence(self):
        class Converging(FixtureEvaluator):
            def panel(self,policy,origin,slot):
                value=(.62 if slot==0 else .66 if slot==2 or slot>=6 else .02)
                return dict(critical=value,ordinary=.8,telemetry=100,rows=[])
        with tempfile.TemporaryDirectory() as d:
            proc=Procedures('reevo2024',91001,FixtureModel(),Converging(),Path(d));finalists=proc.run()
            self.assertTrue(finalists);self.assertLess(proc.slot,21)
            self.assertTrue(any(x['operation']=='stop_fitness_convergence' for x in proc.operations))
            self.assertTrue({'crossover','mutation','short_term_reflection','long_term_reflection'}<={x['operation'] for x in proc.operations})

    def test_invalid_offspring_are_not_mislabeled_as_convergence(self):
        class InvalidChildren(FixtureModel):
            def chat(self,system,user,label,**kwargs):
                if label.startswith(('reevo_crossover_','reevo_mutation_')):
                    self.index+=1
                    return '{}',dict(sha256='unit-only-'+str(self.index),path='unit-only')
                return super().chat(system,user,label,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            proc=Procedures('reevo2024',91001,InvalidChildren(),FixtureEvaluator(),Path(d))
            with self.assertRaisesRegex(RuntimeError,'fewer than two distinct-fitness'):proc.run()

    def test_amendment_preserves_base_and_pins_corrected_sources(self):
        import registration
        names=['src/search/qwen.py','src/search/algorithms.py','src/registration.py','src/confirm.py','src/analyze.py']
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sources={}
            for n in names:
                p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original');sources[n]=sha(p)
            binary=root/'src/network/out/gcc-release/libtps.so';binary.parent.mkdir(parents=True);binary.write_bytes(b'unit-only')
            base=root/'development_registration.json';save(base,dict(sources=sources,binarySha256=sha(binary)));before=base.read_bytes()
            for n in names:(root/n).write_text('corrected')
            added=root/'tests/test_recovery.py';added.parent.mkdir();added.write_text('unit-only')
            snapshot=root/'amendments/recovery_2026_12_01/before.json';save(snapshot,{})
            manifest=dict(status='RECORDED_PRE_TEST_IMPLEMENTATION_CORRECTION',baseDevelopmentSha256=sha(base),
                sourceCorrections={n:dict(originalSha256=sources[n],correctedSha256=sha(root/n)) for n in names},
                addedSources={'tests/test_recovery.py':sha(added)},beforeSnapshot=dict(path=str(snapshot.relative_to(root)),sha256=sha(snapshot)))
            save(snapshot.parent/'amendment.json',manifest)
            with patch.object(registration,'ROOT',root),patch.object(registration,'require_hpc'):
                effective=registration.development();self.assertEqual(len(effective['sources']),6)
                self.assertEqual(base.read_bytes(),before)
                (root/names[0]).write_text('unauthorized change')
                with self.assertRaisesRegex(RuntimeError,'Registered source/input changed'):registration.development()

if __name__=='__main__':unittest.main()
