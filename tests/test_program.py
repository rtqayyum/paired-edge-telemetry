"""Controller semantics checks; these do not run network or traffic simulations."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from controllers.program import GLOBAL_FIELDS, REPORT_FIELDS, SERVER_FIELDS, Policy, seed_policy


def observations():
    return dict.fromkeys(GLOBAL_FIELDS,0.0)


def servers(delays):
    result=[]
    for index,delay in enumerate(delays):
        row=dict.fromkeys(SERVER_FIELDS-GLOBAL_FIELDS,0.0)
        row.update(server_id=index,reported_queue_delay=delay,known=1,
                   available=1,server_rate=80,local=float(index==0))
        result.append(row)
    return result


class ProgramSemantics(unittest.TestCase):
    def test_elapsed_reports_and_health_change_dispatch(self):
        runtime=seed_policy().runtime(5)
        global_observations=observations()
        global_observations['work']=1.5
        values=servers([1,.8,.3,.4])
        values[1]['age']=.7
        self.assertEqual(runtime.dispatch(global_observations,values)['server'],1)
        values[1]['available']=0
        self.assertEqual(runtime.dispatch(global_observations,values)['server'],2)

    def test_equal_scores_use_reproducible_random_ties(self):
        first,second=seed_policy().runtime(81),seed_policy().runtime(81)
        choices=[first.dispatch(observations(),servers([.1]*4))['server'] for _ in range(100)]
        repeat=[second.dispatch(observations(),servers([.1]*4))['server'] for _ in range(100)]
        self.assertEqual(choices,repeat)
        self.assertEqual(set(choices),{0,1,2,3})

    def test_server_memory_is_private_and_episode_reset(self):
        document=copy.deepcopy(seed_policy().document)
        document['report']['send']=['gt',['var','queue_work'],['m',0]]
        document['report']['memory'][0]=['var','queue_work']
        policy=Policy(document)
        runtime=policy.runtime(5)
        values=dict.fromkeys(REPORT_FIELDS,0.0)
        values['queue_work']=3
        self.assertTrue(runtime.report(1,values)['send'])
        self.assertFalse(runtime.report(1,values)['send'])
        self.assertTrue(runtime.report(2,values)['send'])
        self.assertTrue(policy.runtime(5).report(1,values)['send'])

    def test_future_state_and_cross_role_observations_rejected(self):
        for field in ['future_fault_time','remote_true_queue','slack']:
            document=copy.deepcopy(seed_policy().document)
            document['report']['intervalMs']=['var',field]
            with self.subTest(field=field),self.assertRaises(ValueError):
                Policy(document)

    def test_types_nonfinite_and_depth_rejected(self):
        for value in [float('nan'),['if',1,20,100]]:
            document=copy.deepcopy(seed_policy().document)
            document['report']['intervalMs']=value
            with self.assertRaises(ValueError):
                Policy(document)
        deep=1
        for _ in range(10): deep=['neg',deep]
        document=copy.deepcopy(seed_policy().document)
        document['report']['intervalMs']=deep
        with self.assertRaises(ValueError): Policy(document)

    def test_invalid_runtime_observations_fail_closed(self):
        runtime=seed_policy().runtime(5)
        values=servers([.1]*4)
        values[0]['work']=999
        with self.assertRaises(ValueError): runtime.dispatch(observations(),values)
        values=servers([.1]*4)
        values[0]['reported_queue_delay']=float('nan')
        with self.assertRaises(ValueError): runtime.dispatch(observations(),values)


if __name__=='__main__':
    unittest.main()
