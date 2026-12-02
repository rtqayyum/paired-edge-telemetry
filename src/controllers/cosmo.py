"""Declared multi-server CoSMO reimplementation; see docs/COMPARATORS.md."""
from __future__ import annotations

from collections import deque
import copy
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from controllers.program import INTERVALS


def tensor(values):
    return torch.as_tensor(np.asarray(values,dtype=np.float32))


class Dueling(nn.Module):
    def __init__(self,size,actions):
        super().__init__()
        self.value=nn.Linear(size,1)
        self.advantage=nn.Linear(size,actions)

    def forward(self,x):
        advantage=self.advantage(x)
        return self.value(x)+advantage-advantage.mean(-1,keepdim=True)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(4,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2))

    def forward(self,x): return self.layers(x)


class TaskAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(11,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.remote=nn.Sequential(nn.Linear(24,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.fusion=nn.Sequential(nn.Linear(64,64),nn.ReLU())
        self.gate=Dueling(64,2)
        self.route=Dueling(64,4)

    def forward(self,local,remote):
        state=self.fusion(torch.cat([self.local(local),self.remote(remote)],dim=-1))
        gate,route=self.gate(state),self.route(state)
        # Action 0 is reject; actions 1..4 select execution server 0..3.
        accepted=gate[...,1:2]+route-route.max(-1,keepdim=True).values
        return torch.cat([gate[...,0:1],accepted],dim=-1),gate,route


class UpdateAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(14,32),nn.ReLU())
        self.gru=nn.GRU(32,32,batch_first=True)
        self.head=Dueling(32,18)

    def forward(self,sequence,hidden=None):
        output,state=self.gru(self.project(sequence),hidden)
        return self.head(output),state


class CoSMO:
    """Separate recurrent actor state; shared SN weights and centralized training utility."""
    def __init__(self,seed,budget,phase='collect'):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.seed=seed
        self.budget=budget
        self.phase=phase
        self.encoder_pretrained=False
        self.encoder=Encoder()
        self.predictor=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,4))
        self.task=TaskAgent()
        self.update=UpdateAgent()
        self.target=copy.deepcopy(self.update)
        self.en_optimizer=torch.optim.Adam(self.task.parameters(),lr=3e-4)
        self.sn_optimizer=torch.optim.Adam(self.update.parameters(),lr=3e-4)
        self.en_replay=deque(maxlen=4096)
        self.sn_replay=deque(maxlen=4096)
        self.collection=[]
        self.en_steps=0
        self.sn_steps=0
        self.en_updates=0
        self.sn_updates=0
        self.finalized_sn=0
        self.replay_rng=random.Random(seed+1000)
        self.begin_episode(seed,learning=phase!='eval')

    def begin_episode(self,seed,learning):
        self.learning=learning
        self.actor_rng={i:random.Random(seed+100003*i) for i in range(4)}
        self.hidden={i:None for i in [1,2,3]}
        self.last_raw={}
        self.current={}
        self.closed={i:deque() for i in [1,2,3]}
        self.predecessor={}
        self.effects={}
        self.pending={}
        self.rewards={}
        self.report_indices={i:0 for i in [1,2,3]}
        self.metrics={'enTransitions':0,'snTransitions':0}

    @staticmethod
    def raw(message):
        return np.clip(np.asarray(message['nativeState'],dtype=np.float32)/
                       np.asarray([80,2,160,307200],dtype=np.float32),-10,10)

    def report_message(self,message):
        server=message['server']
        self.report_indices[server]+=1
        raw=self.raw(message)
        if self.phase=='collect':
            if server in self.last_raw:
                prior,when=self.last_raw[server]
                self.collection.append((prior,raw-prior,(message['time']-when)/.2))
            self.last_raw[server]=(raw,message['time'])
        with torch.no_grad(): semantic=self.encoder(tensor(raw)).numpy()
        if self.phase=='collect':
            action=self.actor_rng[server].randrange(9)+9
        else:
            if not self.encoder_pretrained:
                raise RuntimeError('Joint CoSMO control requires a pretrained frozen encoder')
            obs=message['obs']; cache=message['cache']; feedback=message['localFeedback']
            state=np.asarray([*semantic,cache['z0'],cache['z1'],min(obs['report_age'],20)/2,
                feedback['successRate'],min(feedback['delay'],20)/2,obs['available'],
                min(obs['tokens'],192)/192,self.budget/3840,obs['service_rate']/80,1,0,0],dtype=np.float32)
            with torch.no_grad():
                q,hidden=self.update(tensor(state).view(1,1,-1),self.hidden[server])
                self.hidden[server]=hidden.detach()
                action=int(q[0,-1].argmax())
            if self.learning:
                self.sn_steps+=1
                epsilon=max(.05,1-.95*self.sn_steps/3000)
                if self.actor_rng[server].random()<epsilon:
                    action=self.actor_rng[server].randrange(18)
                old=self.current.get(server)
                if old:
                    old.update(nextObs=state,end=message['time'],terminal=False)
                    self.closed[server].append(old)
                current=dict(obs=state,action=action,start=message['time'],tasks=[],cost=0.,server=server,
                             effectFinalized=action<9)
                self.current[server]=current
                self.effects[(server,self.report_indices[server])]=current
                self._finalize(server)
        return dict(send=action>=9,intervalMs=INTERVALS[action%9],semantic=[float(x) for x in semantic])

    @staticmethod
    def task_observation(message):
        obs=message['obs']
        local=np.asarray([1,obs['work']/2,obs['slack']/2,obs['critical'],
            obs['local_idle_resource']/80,obs['local_head_wait']/2,obs['local_queue_delay']/2,
            obs['local_storage']/307200,obs['uplink_rate']/1e7,obs['uplink_trend']/1e7,
            obs['remaining_access_time']/60],dtype=np.float32)
        remote=[]
        for index in [1,2,3]:
            latent=message['latents'][index]
            remote += [latent['z0'],latent['z1'],min(latent['age'],20)/2,
                       float(latent['known']),float(message['servers'][index]['available'])]
        remote += [1,0,0]*3  # Known fixed-backhaul mean rate / 5 Mbps, sd and trend.
        return np.clip(local,-10,10),np.clip(np.asarray(remote,dtype=np.float32),-10,10)

    def dispatch_message(self,message):
        if self.phase=='collect':
            return dict(server=self.actor_rng[0].randrange(4))
        local,remote=self.task_observation(message)
        with torch.no_grad():
            q,gate,route=self.task(tensor(local).view(1,-1),tensor(remote).view(1,-1))
            action=0 if gate[0,0]>=gate[0,1] else int(route[0].argmax())+1
        if self.learning:
            self.en_steps+=1
            epsilon=max(.05,1-.95*self.en_steps/3000)
            if self.actor_rng[0].random()<epsilon: action=self.actor_rng[0].randrange(5)
            oracle=message['oracle']
            feasible=[bool(item['onTime']) for item in oracle]
            acceptable=any(feasible)
            eligible=[i for i in range(4) if feasible[i]]
            preferred=min(eligible,key=lambda i:oracle[i]['delay']) if eligible else min(range(4),key=lambda i:oracle[i]['delay'])
            transition=dict(local=local,remote=remote,action=action,
                gateLabel=int(acceptable),routeLabel=preferred,feasible=feasible)
            self.pending[message['taskId']]=transition
            for interval in self.current.values(): interval['tasks'].append(message['taskId'])
            if action==0:
                self._reward(message['taskId'],1.0 if not acceptable else -1.5)
        return dict(server=action-1)

    def report_effect(self,message):
        if self.learning and self.phase!='collect':
            interval=self.effects.get((message['server'],message['decisionIndex']))
            if interval:
                interval['effectFinalized']=True
                if message['sent']:
                    interval['cost']+=4*2/80  # Published update weight and semantic dimension, normalized by V.
                self._finalize(message['server'])

    def observe_terminal(self,message):
        if self.phase=='collect' or not self.learning: return
        item=self.pending.get(message['taskId'])
        if item is None: return  # No EN decision, or rejection already finalized.
        reward=1.2 if message['status']=='success' else -5.
        cost=.2*(.15*message['latency']+(.0001*1200 if item['action']>1 else 0))/80
        self._reward(message['taskId'],reward-cost)

    def _reward(self,key,reward):
        item=self.pending.pop(key)
        item['reward']=float(reward)
        self.rewards[key]=float(reward)
        self.en_replay.append(item)
        self.metrics['enTransitions']+=1
        if self.metrics['enTransitions']%4==0 and len(self.en_replay)>=32: self._learn_task()
        for server in [1,2,3]: self._finalize(server)

    def _learn_task(self):
        batch=self.replay_rng.sample(list(self.en_replay),32)
        local=tensor([x['local'] for x in batch]); remote=tensor([x['remote'] for x in batch])
        q,gate,route=self.task(local,remote)
        actions=torch.tensor([x['action'] for x in batch],dtype=torch.long)
        rewards=tensor([x['reward'] for x in batch])
        gate_labels=torch.tensor([x['gateLabel'] for x in batch],dtype=torch.long)
        route_labels=torch.tensor([x['routeLabel'] for x in batch],dtype=torch.long)
        loss=F.smooth_l1_loss(q.gather(1,actions[:,None]).squeeze(1),rewards)
        loss=loss+F.cross_entropy(gate,gate_labels)
        valid=gate_labels.bool()
        if valid.any(): loss=loss+.5*F.cross_entropy(route[valid],route_labels[valid])
        margin=(gate[:,1]-gate[:,0])*(2*gate_labels.float()-1)
        loss=loss+.2*F.relu(.2-margin).mean()
        feasible=torch.tensor([x['feasible'] for x in batch],dtype=torch.bool)
        good=q[:,1:].masked_fill(~feasible,-1e6).max(1).values
        bad=q[:,1:].masked_fill(feasible,-1e6).max(1).values
        boundary=feasible.any(1)&(~feasible).any(1)
        if boundary.any(): loss=loss+.3*F.relu(.2-(good[boundary]-bad[boundary])).mean()
        self.en_optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.task.parameters(),1.)
        self.en_optimizer.step(); self.en_updates+=1

    def _finalize(self,server):
        pending=self.closed[server]
        while pending and pending[0]['effectFinalized'] and all(key in self.rewards for key in pending[0]['tasks']):
            item=pending.popleft()
            item['reward']=sum(self.rewards[key] for key in item['tasks'])-item['cost']
            item['duration']=item['end']-item['start']
            previous=self.predecessor.get(server)
            if previous is not None:
                self.sn_replay.append((previous,item))
                self.finalized_sn+=1; self.metrics['snTransitions']+=1
                if self.finalized_sn%2==0 and len(self.sn_replay)>=16: self._learn_update()
            self.predecessor[server]=item

    def _learn_update(self):
        batch=self.replay_rng.sample(list(self.sn_replay),16)
        states=tensor([[a['obs'],b['obs']] for a,b in batch])
        next_states=tensor([[b['obs'],b['nextObs']] for a,b in batch])
        current,_=self.update(states)
        actions=torch.tensor([b['action'] for _,b in batch],dtype=torch.long)
        with torch.no_grad():
            online,_=self.update(next_states); target,_=self.target(next_states)
            choices=online[:,-1].argmax(1)
            future=target[:,-1].gather(1,choices[:,None]).squeeze(1)
            discount=tensor([0 if b['terminal'] else .99**(b['duration']/.02) for _,b in batch])
            expected=tensor([b['reward'] for _,b in batch])+discount*future
        loss=F.smooth_l1_loss(current[:,-1].gather(1,actions[:,None]).squeeze(1),expected)
        self.sn_optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.update.parameters(),1.)
        self.sn_optimizer.step(); self.sn_updates+=1
        if self.sn_updates%200==0: self.target.load_state_dict(self.update.state_dict())

    def end_episode(self):
        if self.learning and self.phase!='collect':
            if self.pending: raise RuntimeError('CoSMO task-terminal transitions remain incomplete')
            for server,item in self.current.items():
                item.update(nextObs=item['obs'],end=62.5,terminal=True)
                self.closed[server].append(item)
                self._finalize(server)
                if self.closed[server]: raise RuntimeError('CoSMO update rewards remain incomplete')

    def pretrain(self,epochs=50):
        if not self.collection: raise RuntimeError('No physical encoder-collection data')
        states=tensor([x[0] for x in self.collection])
        differences=tensor([x[1] for x in self.collection])
        gaps=tensor([x[2] for x in self.collection]).view(-1,1)
        optimizer=torch.optim.Adam(list(self.encoder.parameters())+list(self.predictor.parameters()),lr=5e-4)
        for _ in range(epochs):
            order=torch.randperm(len(states))
            for indices in order.split(128):
                prediction=self.predictor(torch.cat([self.encoder(states[indices]),gaps[indices]],dim=1))
                loss=F.smooth_l1_loss(prediction,differences[indices])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        for parameter in self.encoder.parameters(): parameter.requires_grad_(False)
        self.collection=[]
        self.encoder_pretrained=True
        self.phase='joint'

    def fingerprint(self):
        result=hashlib.sha256()
        for name,model in [('encoder',self.encoder),('task',self.task),('update',self.update)]:
            result.update(name.encode())
            for key,value in sorted(model.state_dict().items()):
                result.update(key.encode()); result.update(value.detach().numpy().tobytes())
        return result.hexdigest()

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        data={name:getattr(self,name).state_dict() for name in
              ['encoder','predictor','task','update','target','en_optimizer','sn_optimizer']}
        data.update(seed=self.seed,budget=self.budget,phase=self.phase,encoder_pretrained=self.encoder_pretrained,
            en_replay=self.en_replay,sn_replay=self.sn_replay,collection=self.collection,
            en_steps=self.en_steps,sn_steps=self.sn_steps,en_updates=self.en_updates,
            sn_updates=self.sn_updates,finalized_sn=self.finalized_sn,
            replay_rng=self.replay_rng.getstate(),torch_rng=torch.get_rng_state())
        temporary=path.with_suffix('.tmp')
        torch.save(data,temporary); temporary.replace(path)

    def load(self,path):
        data=torch.load(path,map_location='cpu',weights_only=False)
        for name in ['encoder','predictor','task','update','target','en_optimizer','sn_optimizer']:
            getattr(self,name).load_state_dict(data[name])
        for name in ['seed','budget','phase','encoder_pretrained','en_replay','sn_replay','collection','en_steps','sn_steps',
                     'en_updates','sn_updates','finalized_sn']:
            setattr(self,name,data[name])
        self.replay_rng.setstate(data['replay_rng']); torch.set_rng_state(data['torch_rng'])
        if self.phase!='collect':
            for parameter in self.encoder.parameters(): parameter.requires_grad_(False)
