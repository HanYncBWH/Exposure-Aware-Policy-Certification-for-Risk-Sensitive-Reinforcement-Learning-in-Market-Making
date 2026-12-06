#!/usr/bin/env python3
"""Native ABIDES bridge: independent replay, terminal MV scores, and risk attribution.
The experiment conditions on the complete current simulator state. It is an
interface/estimator audit, not a dealer-posterior or full SPE training experiment.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,sys,time,tempfile,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/native_bridge'
COMPONENTS=['spread','post_fill','inventory_mtm','rebates','fees','terminal']


def initialize(repo:str):
 if repo not in sys.path:sys.path.insert(0,repo)
 from model.bootstrap import bootstrap
 bootstrap()
 import torch
 torch.set_num_threads(1)


def hashed(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()


def rollout(root,obs,action,seed,horizon):
 from model.continuation_service import capture_global_counters,restore_global_counters,_event_hash
 from ai_rl_continuation.conditional_sperl import reseed_future_randomness
 from model.policies import InventoryHeuristicPolicy
 counters=root._benchmark_global_counters
 restore_global_counters(counters)
 E=copy.deepcopy(root)
 reseed_future_randomness(E,int(seed))
 policy=InventoryHeuristicPolicy()
 components=np.zeros(6);rewards=[];actions=[];events=[];maxerr=0.;cur=np.array(obs,copy=True)
 while E.step_index<horizon:
  a=int(action) if not actions else policy.act(cur)
  before=E.raw_state_to_info(E.gym_agent.get_raw_state())
  m0=float(before['midprice']);q0=float(before['exchange_inventory'])
  cur,r,done,info=E.step(a);m1=float(info['midprice']);dm=m1-m0
  fills=[f for f in info['exchange_events'] if f.get('event_type')=='fill']
  spread=sum(float(f.get('signed_fill_quantity',0))*(m0-float(f['fill_price'])) for f in fills)
  post=sum(float(f.get('signed_fill_quantity',0))*dm for f in fills)
  row=np.array([spread,post,q0*dm,float(info['last_step_maker_rebate']),-float(info['last_step_gross_fee']),0.])
  if done:row[-1]=-float(info['terminal_liquidation_cost'])
  err=abs(float(r)-float(row.sum()));maxerr=max(maxerr,err)
  components+=row;rewards.append(float(r));actions.append(a);events.append(_event_hash(info['exchange_events']))
  if done:break
 if not done:
  tr,info=E.finalize_episode();components[-1]+=float(tr);rewards[-1]+=float(tr)
  if abs(float(tr)+float(info['terminal_liquidation_cost']))>1e-6:raise RuntimeError('terminal cost mismatch')
 y=float(sum(rewards))*.01;components*=.01
 maxerr=max(maxerr,abs(y-components.sum()))
 if maxerr>1e-6:raise RuntimeError(f'ledger closure failure {maxerr}')
 return {'x':y,'components':components.tolist(),'actions':actions,'event_hash':hashed(events),'rewards':rewards,'ledger_error':maxerr}


def worker(task):
 repo,profile,scenario,K=task;initialize(repo)
 from ai_rl_continuation.config import make_profile_config
 from ai_rl_continuation.nonclairvoyant import stable_planning_seed
 from model.config import make_environment
 from model.policies import InventoryHeuristicPolicy
 from model.continuation_service import ContinuationQueryService,capture_global_counters,_state_digest
 from abides_fkmm.action_contract import valid_action_mask
 cfg=make_profile_config(profile,checkpoint_interval=3,horizon=12)
 policy=InventoryHeuristicPolicy();E=make_environment(cfg);obs=E.reset(seed=scenario)
 prefix=[];branches={}
 for step in range(9):
  if step==5:branches[5]=(tuple(prefix),np.array(obs,copy=True))
  a=policy.act(obs);prefix.append(a);obs,_,_,_=E.step(a)
 branches[9]=(tuple(prefix),np.array(obs,copy=True))
 rows=[];summary=[]
 with tempfile.TemporaryDirectory() as td:
  S=ContinuationQueryService(cfg,Path(td)/'cache.sqlite',measure_checkpoint_memory=False)
  S.build_checkpoint_ladder(scenario,tuple(prefix),checkpoint_interval=3)
  for stage,(pref,ob) in branches.items():
   ref=S.replay_prefix(scenario,pref)
   restored,steps,cp,fb,gate=S.restore_prefix_environment(scenario,pref)
   mask=valid_action_mask(ob);valid=np.flatnonzero(mask).tolist()
   root_digest=_state_digest(restored)
   for rep in range(K):
    fs=stable_planning_seed(2026110307,profile,scenario,stage,rep)
    for a in valid:
     start=time.perf_counter();rf=rollout(ref,ob,a,fs,12);fullsec=time.perf_counter()-start
     start=time.perf_counter();rt=rollout(restored,ob,a,fs,12);tailsec=time.perf_counter()-start
     exact=rf['x']==rt['x'] and rf['actions']==rt['actions'] and rf['event_hash']==rt['event_hash'] and rf['rewards']==rt['rewards'] and rf['components']==rt['components']
     if not exact:raise RuntimeError(f'replay failure {(profile,scenario,stage,rep,a)}')
     rows.append({'profile':profile,'scenario_seed':scenario,'stage':stage,'replica':rep,'fork_seed':fs,'action':a,'reference_action':policy.act(ob),'terminal_payoff':rt['x'],**dict(zip(COMPONENTS,rt['components'])),'ledger_error':rt['ledger_error'],'full_tail_equal':exact,'event_hash':rt['event_hash'],'action_path':json.dumps(rt['actions']),'full_seconds':fullsec,'tail_seconds':tailsec})
   summary.append({'profile':profile,'scenario_seed':scenario,'stage':stage,'valid_actions':len(valid),'checkpoint_stage':cp,'replayed_prefix_steps':steps,'gate':gate,'root_not_mutated':_state_digest(restored)==root_digest,'reference_action':policy.act(ob)})
  S.close()
 return rows,summary


def audit_scores(df):
 score_rows=[];attr_rows=[];cash=[];pairchecks=[]
 for (prof,seed,stage),d in df.groupby(['profile','scenario_seed','stage']):
  actions=sorted(d.action.unique());n=d.replica.nunique()
  X=d.pivot(index='replica',columns='action',values='terminal_payoff').loc[:,actions].to_numpy()
  mu=X.mean(0);cv=np.cov(X,rowvar=False,ddof=1);var=np.var(X,axis=0,ddof=1)
  for gamma in [0.,1.,2.]:
   Q=mu-gamma/2*var;F=mu-gamma/2*(X*X).mean(0)
   best=int(np.argmax(Q));fb=int(np.argmax(F));ref=int(d.reference_action.iloc[0]);a0=actions.index(ref)
   naive=[]
   for j,a in enumerate(actions):
    C=d[d.action.eq(a)].sort_values('replica')[COMPONENTS].to_numpy();x=C.sum(1)
    co=((C-C.mean(0))*(x-x.mean())[:,None]).sum(0)/(n-1)
    ph=C.mean(0)-gamma/2*co
    closure=float(abs(ph.sum()-Q[j]))
    if closure>1e-8:raise RuntimeError(f'risk attribution {closure}')
    naive.append(float(C.mean(0).sum()-gamma/2*np.var(C,axis=0,ddof=1).sum()))
    for name,mn,rc,p in zip(COMPONENTS,C.mean(0),gamma/2*co,ph):attr_rows.append({'profile':prof,'scenario_seed':seed,'stage':stage,'gamma':gamma,'action':a,'component':name,'mean_contribution':mn,'risk_charge':rc,'risk_adjusted_contribution':p,'risk_closure_error':closure})
   qnaive=np.array(naive);nb=int(np.argmax(qnaive))
   score_rows.append({'profile':prof,'scenario_seed':seed,'stage':stage,'gamma':gamma,'valid_actions':len(actions),'sample_size':n,'reference_action':ref,'full_action':actions[best],'F_only_action':actions[fb],'independent_channel_action':actions[nb],'reference_Q':Q[a0],'full_Q':Q[best],'full_minus_reference':Q[best]-Q[a0],'F_only_sample_regret':Q[best]-Q[fb],'channel_sample_regret':Q[best]-Q[nb],'covariance_abs_score_error':float(np.max(np.abs(qnaive-Q))),'paired_diff_se':float(np.std(X[:,best]-X[:,a0],ddof=1)/np.sqrt(n))})
   for c in [-100.,-10.,0.,10.,100.]:
    shifted=(X+c).mean(0)-gamma/2*np.var(X+c,axis=0,ddof=1)
    shifted_F=(X+c).mean(0)-gamma/2*((X+c)**2).mean(0)
    # All differences are measured relative to the same admissible action.
    e=float(np.max(np.abs((shifted-shifted[a0])-(Q-Q[a0]))))
    f_theory=(F-F[a0])-gamma*c*(mu-mu[a0])
    ef=float(np.max(np.abs((shifted_F-shifted_F[a0])-f_theory)))
    cash.append({'profile':prof,'scenario_seed':seed,'stage':stage,'gamma':gamma,'cash_shift':c,'full_contrast_error':e,'F_formula_error':ef,'full_selected_regret':float(Q.max()-Q[np.argmax(shifted)]),'F_action_changed':bool(np.argmax(F)!=np.argmax(shifted_F))})
  # Empirical sample variance contrast with and without identical permutation.
  pairchecks.append({'profile':prof,'scenario_seed':seed,'stage':stage,'actions':len(actions),'max_abs_payoff':float(np.max(np.abs(X)))})
 return pd.DataFrame(score_rows),pd.DataFrame(attr_rows),pd.DataFrame(cash),pd.DataFrame(pairchecks)


def main(repo,workers,K):
 OUT.mkdir(parents=True,exist_ok=True)
 protocol={'name':'native_terminal_risk_interface_bridge','scenario_seeds':[1500,1502,1504,1506],'profiles':['heterogeneous','high_intensity_thin_liquidity','sparse_baseline'],'horizon':12,'branch_stages':[5,9],'replicas_per_action':K,'risk_coefficients':[0,1,2],'suffix':'InventoryHeuristicPolicy(threshold=0.10)','conditioning':'complete simulator checkpoint; no dealer posterior interpretation','seed':2026110307,'purpose':'independent replay equality, cash-invariant risk scores and covariance-aware component closure','no_bootstrap':True,'source_repo_code_changed':False}
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'protocol.sha256').write_text(hashed(protocol)+'\n')
 tasks=[(str(Path(repo).resolve()),p,s,K) for p in protocol['profiles'] for s in protocol['scenario_seeds']]
 rows=[];states=[];start=time.perf_counter()
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for task,(r,s) in zip(tasks,pool.map(worker,tasks)):
   rows+=r;states+=s
   print('completed',task[1:3],len(r),flush=True)
 df=pd.DataFrame(rows);st=pd.DataFrame(states)
 df.to_csv(OUT/'native_rollouts.csv',index=False);st.to_csv(OUT/'native_states.csv',index=False)
 scores,attrs,cash,pair=audit_scores(df)
 scores.to_csv(OUT/'risk_scores.csv',index=False);attrs.to_csv(OUT/'risk_attribution.csv',index=False);cash.to_csv(OUT/'cash_translation.csv',index=False)
 summary={'scenarios':len(tasks),'branch_states':len(st),'paired_full_tail_rollouts':len(df),'total_terminal_rollouts_executed':2*len(df),'valid_state_actions':len(df)//K,'all_full_tail_equal':bool(df.full_tail_equal.all()),'all_root_not_mutated':bool(st.root_not_mutated.all()),'max_path_ledger_error':float(df.ledger_error.max()),'max_risk_attribution_error':float(attrs.risk_closure_error.max()),'max_cash_contrast_error':float(cash.full_contrast_error.max()),'max_F_translation_identity_error':float(cash.F_formula_error.max()),'cash_shift_changed_F_action_count':int(cash.F_action_changed.sum()),'cash_tests':len(cash),'covariance_omission_action_changes':int((scores.full_action!=scores.independent_channel_action).sum()),'risk_scores':len(scores),'elapsed_seconds':time.perf_counter()-start,'scope':protocol['conditioning']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--replicas',type=int,default=16);a=p.parse_args();main(a.repo,a.workers,a.replicas)
