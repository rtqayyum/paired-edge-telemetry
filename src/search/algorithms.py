"""Budgeted procedures with shared policy space and evaluator.

ReEvo and CoupleEvo are declared algorithmic adaptations, not original-domain
reproductions. Their retained mechanisms are documented in COMPARATORS.md.
"""
from __future__ import annotations

import copy
import json
import random

from common import save
from controllers.program import Policy,seed_policy
from controllers.diagnostics import routing_signature
from search.prompts import SYSTEM,contract,program_prompt
from search.schema import parse_output
from search.grammar import grammar
from search.qwen import BudgetExhausted,RejectedCall


def ranked(candidates):
    unique={}
    for item in candidates:
        if item.get('valid'):
            unique[item['policySha256']]=item
    return sorted(unique.values(),key=lambda x:(-x['score'],-x['ordinary'],x['policySha256']))


def context(item):
    return dict(program=item['document'],score=item['score'],critical=item['critical'],
                ordinary=item['ordinary'],telemetryBytesPerSecond=item['telemetry'])


def retained_origin(document,previous,fixed,role):
    """A retained seed component does not make its generated partner a seed."""
    origin=previous['origin']
    if origin.get('kind')!='shared_seed' or Policy(document).sha256==seed_policy().sha256:
        return origin
    if previous['document'][role]!=seed_policy().document[role]:
        raise ValueError('The retained component is not the declared seed component')
    partner=fixed['origin']
    if not partner.get('callReceiptSha256'):
        raise ValueError('A recombined generated partner needs actual model-call provenance')
    other='dispatch' if role=='report' else 'report'
    return dict(methodId=origin['methodId'],kind='component_recombination',
        callReceiptSha256=partner['callReceiptSha256'],callReceipt=partner['callReceipt'],
        operator='reevaluate_retained_component',componentSources={
            role:dict(policySha256=previous['policySha256'],origin=origin),
            other:dict(policySha256=fixed['policySha256'],origin=partner)})


class Procedures:
    def __init__(self,method,seed,model,evaluator,directory):
        self.method=method; self.rng=random.Random(seed)
        self.model=model; self.evaluator=evaluator; self.directory=directory
        self.candidates=[]; self.operations=[]
        self.slot=0
        self.limit=20 if method=='proposed_paired_evidence' else 21
        self.memory=''
        self.last_error=''

    def mark(self,op,**values):
        self.operations.append(dict(operation=op,**values))
        save(self.directory/'operations.json',self.operations)

    def score(self,document,origin,thought=''):
        slot=self.slot; self.slot+=1
        self.evaluator.reserve_panel(slot)
        try:
            policy=Policy(document)
        except (ValueError,TypeError,KeyError) as error:
            self.last_error=str(error)
            item=dict(valid=False,error=self.last_error,slot=slot,thought=thought,
                      document=document,origin=origin)
        else:
            metrics=self.evaluator.panel(policy,origin,slot)
            item=dict(valid=True,document=policy.document,origin=origin,policySha256=policy.sha256,
                slot=slot,thought=thought,score=.8*metrics['critical']+.2*metrics['ordinary'],
                **metrics)
            self.last_error=''
        self.candidates.append(item)
        save(self.directory/f'candidate-{slot:03}.json',item)
        return item

    def initialize(self):
        return self.score(seed_policy().document,dict(methodId=self.method,kind='shared_seed'))

    def generate(self,instruction,information,label,temperature=.7,role=None,base=None):
        prompt=program_prompt(instruction,information,role)
        attempts=[]
        for attempt in range(2):
            try:
                content,receipt=self.model.chat(SYSTEM,prompt,label+('_repair' if attempt else ''),
                    temperature=temperature if attempt==0 else 0,grammar=grammar(role))
            except BudgetExhausted:
                if attempts: self.score({},origin,thought='Invalid output; no allowance remains for repair')
                raise
            except RejectedCall as error:
                attempts.append(error.receipt)
                origin=dict(methodId=self.method,kind='generated',callReceiptSha256=error.receipt['sha256'],
                    callReceipt=error.receipt['path'],operator=label,generationRole=role or 'whole',attempts=attempts[:])
                self.mark('context_rejection',operator=label,attempt=attempt,receipt=error.receipt)
                return self.score({},origin,thought='Request rejected by fixed context window; reserved tokens and candidate panel charged.')
            attempts.append(receipt)
            origin=dict(methodId=self.method,kind='generated',callReceiptSha256=receipt['sha256'],
                        callReceipt=receipt['path'],operator=label,generationRole=role or 'whole',attempts=attempts[:])
            try:
                document,thought=parse_output(content,role,base)
            except (ValueError,KeyError,TypeError,AttributeError,RecursionError) as error:
                self.mark('invalid_generation',operator=label,attempt=attempt,error=str(error),receipt=receipt)
                if attempt==0:
                    prompt=program_prompt('Repair only the invalid output. '+instruction,
                        dict(originalContext=information,invalidOutput=content,validatorError=str(error)),role)
                    continue
                return self.score({},origin,thought='Malformed real-model output after charged repair: '+str(error))
            return self.score(document,origin,thought)

    def reflect(self,instruction,information,label):
        try:
            content,_=self.model.chat(SYSTEM,json.dumps(dict(instruction=instruction,evidence=information)),
                                      label,max_tokens=512,temperature=.7)
        except RejectedCall as error:
            self.mark('reflection_context_rejection',label=label,receipt=error.receipt)
            return 'The reflection request exceeded the fixed context window. No model reflection was generated.'
        return content[:3000]

    def proposed(self,paired):
        self.initialize()
        evidence=[]
        used_pairs=0
        while self.slot<self.limit:
            if paired and self.slot in {1,5,10,15}:
                elite=ranked(self.candidates)[0]
                for _ in range(2):
                    evidence.append(self.evaluator.pair(elite,used_pairs))
                    used_pairs+=1
                self.mark('paired_interventions',count=used_pairs)
            elite=ranked(self.candidates)[:3]
            feedback=dict(elites=[context(x) for x in elite],
                pairedEvidence=evidence[-4:] if paired else [],
                unpairedFailures=self.evaluator.failures(elite[0]),invalidOutput=self.last_error)
            self.memory=self.reflect('Explain which observable conditions support revising reporting and dispatch. Distinguish measured pair effects from hypotheses. Keep useful earlier lessons.',
                dict(feedback=feedback,earlierLessons=self.memory),'evidence_reflection_'+str(self.slot))
            self.mark('evidence_reflection',paired=paired)
            role='dispatch' if self.slot%2 else 'report'
            instruction=('Explore a structurally distinct routing score using delivered state, age, task slack or queue trends; retain simple logic when supported. A constant added equally to all servers does not change routing.' if role=='dispatch' else
                'Revise report send, interval or memory using local observations and measured evidence.')
            self.generate(instruction+' Improve measured utility; do not invent fitness or copy the seed merely to satisfy syntax.',
                dict(feedback=feedback,lessons=self.memory,activeRole=role),
                'policy_revision_'+str(self.slot),role=role,base=elite[0])
        if paired and used_pairs!=8: raise RuntimeError('Paired evidence allowance was not fully accounted')

    def reevo(self):
        self.initialize()
        for index in range(5):
            self.mark('initial_population',index=index)
            self.generate('Create a diverse valid heuristic, using the shared seed as a reference.',
                dict(seed=seed_policy().document),'reevo_initial_'+str(index),temperature=1.)
        population=ranked(self.candidates)[:5]
        generation=0
        while self.slot<self.limit:
            generation+=1
            valid=ranked(population+[ranked(self.candidates)[0]])
            if len({x['score'] for x in valid})<2:
                completed={item['operation'] for item in self.operations}
                required={'short_term_reflection','long_term_reflection','crossover','mutation'}
                diverse_history=len({x['score'] for x in self.candidates if x.get('valid')})>=2
                valid_operators=[x.get('origin',{}).get('operator','') for x in self.candidates if x.get('valid')]
                valid_evolution=(any(op.startswith('reevo_crossover_') for op in valid_operators)
                    and any(op.startswith('reevo_mutation_') for op in valid_operators))
                if required<=completed and diverse_history and valid_evolution:
                    self.mark('stop_fitness_convergence',generation=generation,evaluatedCandidates=self.slot)
                    break
                raise RuntimeError('ReEvo failed: fewer than two distinct-fitness parents; seed fallback is not a completed search')
            children=[]; reflections=[]
            for index in range(5):
                if self.slot>=self.limit: break
                for _ in range(1000):
                    first,second=self.rng.sample(valid,2)
                    if first['score']!=second['score']: break
                else: raise RuntimeError('ReEvo distinct-fitness parent selection failed')
                better,worse=sorted([first,second],key=lambda x:-x['score'])
                reflection=self.reflect('Compare the better and worse program. Explain plausible design differences using their measured fitness, without inventing unobserved results.',
                    dict(better=context(better),worse=context(worse)),'reevo_short_'+str(generation)+'_'+str(index))
                self.mark('short_term_reflection',generation=generation)
                reflections.append(reflection)
                child=self.generate('Crossover the parents using their short-term reflection and retained long-term lessons.',
                    dict(better=context(better),worse=context(worse),reflection=reflection,longTerm=self.memory),
                    'reevo_crossover_'+str(generation)+'_'+str(index))
                self.mark('crossover',generation=generation)
                children.append(child)
            self.memory=self.reflect('Combine the new short-term reflections with the previous lessons for later heuristic mutation.',
                dict(previous=self.memory,reflections=reflections),'reevo_long_'+str(generation))
            self.mark('long_term_reflection',generation=generation)
            for index in range(2):
                if self.slot>=self.limit: break
                elite=ranked(self.candidates)[0]
                children.append(self.generate('Mutate the current elite using the long-term reflection.',
                    dict(elite=context(elite),reflection=self.memory),'reevo_mutation_'+str(generation)+'_'+str(index)))
                self.mark('mutation',generation=generation)
            population=ranked(children+[ranked(self.candidates)[0]])[:5]

    def coupleevo(self):
        seed=self.initialize(); best=seed
        populations={role:[] for role in ['report','dispatch']}
        instructions={
            'I1':'Construct an initial component for this coupled problem.',
            'E1':'Construct a component significantly different from the sampled parents.',
            'E2':'Retain useful parent principles while creating a new structural variation.',
            'M1':'Refine the parent component to improve its full-tuple fitness.',
            'M2':'Adjust component parameters while keeping its main conceptual structure.'}
        for round_index in range(2):
            for role in ['report','dispatch']:
                if self.slot>=self.limit: return
                fixed=copy.deepcopy(best)
                population=[]
                for previous in populations[role]:
                    if self.slot>=self.limit: return
                    document=copy.deepcopy(fixed['document']); document[role]=previous['document'][role]
                    origin=retained_origin(document,previous,fixed,role)
                    item=self.score(document,origin,previous.get('thought',''))
                    population.append(item)
                    self.mark('reevaluate_retained_component',role=role,round=round_index)
                operators=(['I1','I1'] if round_index==0 else [])+['E1','E2','M1','M2']
                for operator in operators:
                    if self.slot>=self.limit: break
                    parents=ranked(population)[:2] or [fixed]
                    self.generate(instructions[operator]+' Evolve only '+role+'; the other component stays fixed.',
                        dict(activeRole=role,fixedTuple=context(fixed),parents=[context(x) for x in parents],
                             earlierThoughts=[x.get('thought','') for x in parents]),
                        f'couple_{round_index}_{role}_{operator}_{self.slot}',role=role,base=fixed)
                    population.append(self.candidates[-1])
                    self.mark(operator,role=role,round=round_index)
                populations[role]=ranked(population+[fixed])[:2]
                best=populations[role][0]

    def run(self):
        try:
            if self.method=='reevo2024': self.reevo()
            elif self.method=='coupleevo2026': self.coupleevo()
            elif self.method in {'proposed_paired_evidence','proposed_without_paired_evidence'}:
                self.proposed(self.method=='proposed_paired_evidence')
            else: raise ValueError('Unknown design procedure')
        except BudgetExhausted as error:
            self.mark('charged_model_budget_exhausted',reason=str(error))
            # Exhaustion is a valid stopping rule only after meaningful operators ran.
        self.check_coverage()
        valid=ranked(self.candidates)
        if not valid: raise RuntimeError('No valid program, including shared seed')
        save(self.directory/'training_candidates.json',dict(methodId=self.method,candidates=self.candidates,
             actualModelCalls=self.model.index,finalists=valid[:2],operations=self.operations))
        return valid[:2]

    def check_coverage(self):
        generated=[x for x in self.candidates if x.get('valid') and x.get('origin',{}).get('kind')=='generated']
        operations={x['operation'] for x in self.operations}
        if not generated: raise RuntimeError('Method failed: no valid generated candidate')
        if self.method=='reevo2024' and not {'crossover','mutation','short_term_reflection','long_term_reflection'}<=operations:
            raise RuntimeError('ReEvo operator coverage failed; cannot report seed fallback as successful search')
        if self.method=='coupleevo2026':
            if not {'I1','E1','E2','M1','M2'}<=operations or {x['origin']['generationRole'] for x in generated}!={'report','dispatch'}:
                raise RuntimeError('CoupleEvo component/operator coverage failed')
        if self.method.startswith('proposed'):
            if self.method=='proposed_paired_evidence' and max([x.get('count',0) for x in self.operations if x['operation']=='paired_interventions'] or [0])!=8:
                raise RuntimeError('The paired method did not complete its eight charged intervention pairs')
            seed_signature=routing_signature(seed_policy())
            if not any(routing_signature(Policy(x['document']))!=seed_signature for x in generated):
                raise RuntimeError('Dispatch exploration failed: no generated policy changes rankings on the fixed observation probes')
        save(self.directory/'operator_coverage.json',dict(status='PASS',validGenerated=len(generated),
            operations=sorted(operations),routingScoreVariants=len({json.dumps(x['document']['dispatch']['score'],sort_keys=True) for x in self.candidates if x.get('valid')}),
            routingProbeVariants=len({routing_signature(Policy(x['document'])) for x in self.candidates if x.get('valid')}),
            routingProbeMeaning='128 fixed synthetic observation histories; diagnostic differences do not prove general equivalence or performance'))
