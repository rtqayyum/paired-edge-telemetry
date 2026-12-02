"""Neural mechanism checks run only in an allocated HPC job."""
import os
from pathlib import Path
import platform
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
ON_HPC=platform.system()=='Linux' and bool(os.environ.get('SLURM_JOB_ID'))
if ON_HPC:
    import numpy as np
    import torch
    from controllers.cosmo import CoSMO,TaskAgent,UpdateAgent


@unittest.skipUnless(ON_HPC,'Neural checks execute on HPC, not the Mac')
class CoSMOMechanism(unittest.TestCase):
    def test_gate_route_reconstruction(self):
        model=TaskAgent()
        q,gate,route=model(torch.randn(8,11),torch.randn(8,24))
        torch.testing.assert_close(q[:,0],gate[:,0])
        torch.testing.assert_close(q[:,1:].max(1).values,gate[:,1])
        torch.testing.assert_close(q[:,1]-q[:,2],route[:,0]-route[:,1])

    def test_recurrent_action_space(self):
        model=UpdateAgent()
        q,state=model(torch.randn(16,2,14))
        self.assertEqual(tuple(q.shape),(16,2,18))
        self.assertEqual(tuple(state.shape),(1,16,32))

    def test_encoder_pretraining_and_checkpoint(self):
        model=CoSMO(88,960)
        before=model.fingerprint()
        rng=np.random.default_rng(88)
        model.collection=[(rng.random(4),rng.random(4)*.1,.5) for _ in range(128)]
        model.pretrain(epochs=2)
        self.assertNotEqual(before,model.fingerprint())
        self.assertTrue(model.encoder_pretrained)
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.pt'
            model.save(path)
            restored=CoSMO(77,960)
            restored.load(path)
            self.assertEqual(restored.fingerprint(),model.fingerprint())
            self.assertEqual(restored.phase,'joint')

    def test_delayed_actuator_cost_is_not_lost(self):
        model=CoSMO(88,960)
        previous=dict(obs=np.zeros(14),action=9,start=10.,end=10.02,nextObs=np.zeros(14),
                      terminal=False,tasks=[],cost=0.,server=1,effectFinalized=False)
        model.closed[1].append(previous)
        model.effects[(1,1)]=previous
        model.phase='joint'
        model._finalize(1)
        self.assertEqual(len(model.closed[1]),1)
        model.report_effect(dict(server=1,decisionIndex=1,sent=True))
        self.assertEqual(len(model.closed[1]),0)
        self.assertAlmostEqual(model.predecessor[1]['reward'],-.1)


if __name__=='__main__': unittest.main()
