"""Fixed synthetic observation probes; never a fitness or test-data source."""
import hashlib
import json
import math
import random

from controllers.program import GLOBAL_FIELDS


def routing_signature(policy):
    rng=random.Random(20261129)
    runtime=policy.runtime(92001)
    signature=[]
    for i in range(128):
        obs={field:0. for field in GLOBAL_FIELDS}
        obs.update(time=10+i*.35,work=rng.uniform(1,2),critical=i%2,
            slack=.7 if i%2 else 2,local_queue_delay=rng.uniform(0,2),
            min_remote_queue_delay=rng.uniform(0,1),max_remote_age=rng.uniform(0,3),
            known_reports=i%4,ack_failure_rate=(i%5)/10,last_response_delay=rng.uniform(0,2),
            telemetry_budget=[240,960,3840][i%3],uplink_rate=5e6,uplink_trend=0,
            remaining_access_time=rng.uniform(0,60),local_idle_resource=80,
            local_head_wait=rng.uniform(0,2),local_storage=256)
        servers=[dict(server_id=j,reported_queue_delay=obs['local_queue_delay'] if j==0 else rng.uniform(0,2),
            age=0 if j==0 else rng.uniform(0,3),known=1 if j==0 else int(rng.random()>.15),
            available=1 if j==0 else int(rng.random()>.2),server_rate=80,local=int(j==0),
            estimated_path_delay=0 if j==0 else .01,queue_trend=rng.uniform(-1,1),
            reported_queue_work=rng.uniform(0,160)) for j in range(4)]
        response=runtime.dispatch(obs,servers)
        best=min(response['scores'].values())
        signature.append([j for j in range(4) if math.isclose(response['scores'][str(j)],best,abs_tol=1e-12,rel_tol=0)])
    return hashlib.sha256(json.dumps(signature,separators=(',',':')).encode()).hexdigest()
