"""Fresh-tape evaluation of the bridge's fixed candidate-action selections.
All 24 pre-existing states are retained; no tuning or state selection occurs.
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,time,json,tempfile,argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from native_bridge import initialize,rollout,hashed,COMPONENTS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/native_holdout'

def worker(task):
 repo,profile,seed,K,selected=task;initialize(repo)
 from ai_rl_continuation.config import make_profile_config
 from ai_rl_continuation.nonclairvoyant import stable_planning_seed
 from model.config import make_environment
 from model.policies import InventoryHeuristicPolicy
 from model.continuation_service import ContinuationQueryService
 cfg=make_profile_config(profile,checkpoint_interval=3,horizon=12);pol=InventoryHeuristicPolicy()
 E=make_environment(cfg);obs=E.reset(seed=seed);prefix=[];branches={}
 for step in range(9):
  if step==5:branches[5]=(tuple(prefix),obs.copy())
  a=pol.act(obs);prefix.append(a);obs,_,_,_=E.step(a)
 branches[9]=(tuple(prefix),obs.copy());rows=[]
 with tempfile.TemporaryDirectory() as td:
  S=ContinuationQueryService(cfg,Path(td)/'cache.sqlite',measure_checkpoint_memory=False)
  S.build_checkpoint_ladder(seed,tuple(prefix),checkpoint_interval=3)
  for stage,(pref,obs) in branches.items():
   E,_,_,_,gate=S.restore_prefix_environment(seed,pref)
   if not gate:raise RuntimeError('Restoration gate failed')
   acts=sorted({int(r[c]) for r in selected if r['stage']==stage for c in ['reference_action','full_action','F_only_action','independent_channel_action']})
   for k in range(K):
    fs=stable_planning_seed(2026110311,profile,seed,stage,k)
    for a in acts:
     out=rollout(E,obs,a,fs,12)
     rows.append({'profile':profile,'scenario_seed':seed,'stage':stage,'replica':k,'action':a,'fork_seed':fs,'terminal_payoff':out['x'],**dict(zip(COMPONENTS,out['components'])),'ledger_error':out['ledger_error']})
  S.close()
 return rows

def main(repo,workers,K):
 OUT.mkdir(parents=True,exist_ok=True);s=pd.read_csv(ROOT/'results/native_bridge/risk_scores.csv');s=s[s.gamma.gt(0)]
 protocol={'purpose':'independent-future evaluation of already frozen local choices','selection_file_sha256':__import__('hashlib').sha256((ROOT/'results/native_bridge/risk_scores.csv').read_bytes()).hexdigest(),'branch_states':24,'risks':[1,2],'holdout_tapes':K,'seed':2026110311,'all_bridge_states_retained':True,'conditioned_on':'same complete checkpoint and heuristic suffix as bridge','statistical_unit':'scenario within profile, two histories averaged','training_repeated':False}
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'protocol.sha256').write_text(hashed(protocol)+'\n')
 tasks=[(repo,p,int(seed),K,d.to_dict('records')) for (p,seed),d in s.groupby(['profile','scenario_seed'])]
 rows=[];tic=time.perf_counter()
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for task,r in zip(tasks,pool.map(worker,tasks)):
   rows+=r;print('evaluated',task[1:3],len(r),flush=True)
 df=pd.DataFrame(rows);df.to_csv(OUT/'rollouts.csv',index=False)
 vals=[]
 for _,r in s.iterrows():
  d=df[(df.profile==r.profile)&(df.scenario_seed==r.scenario_seed)&(df.stage==r.stage)]
  v={int(a):float(q.terminal_payoff.mean()-r.gamma/2*q.terminal_payoff.var(ddof=1)) for a,q in d.groupby('action')}
  vals.append({'profile':r.profile,'scenario_seed':r.scenario_seed,'stage':r.stage,'gamma':r.gamma,**{m:v[int(r[c])] for m,c in [('Full','full_action'),('F_only','F_only_action'),('Independent_channels','independent_channel_action'),('Reference','reference_action')]}})
 v=pd.DataFrame(vals);v.to_csv(OUT/'local_values.csv',index=False)
 contrasts=[]
 for (p,g),d in v.groupby(['profile','gamma']):
  for comp in ['F_only','Independent_channels','Reference']:
   delta=(d.Full-d[comp]).groupby(d.scenario_seed).mean().to_numpy();se=delta.std(ddof=1)/np.sqrt(len(delta));z=t.ppf(.975,len(delta)-1)
   contrasts.append({'profile':p,'gamma':g,'comparator':comp,'mean_full_minus_comparator':delta.mean(),'paired_t_low':delta.mean()-z*se,'paired_t_high':delta.mean()+z*se,'scenario_clusters':len(delta),'positive_scenarios':int((delta>0).sum())})
 pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
 summary={'terminal_rollouts':len(df),'states':24,'holdout_tapes_per_selected_action':K,'elapsed_seconds':time.perf_counter()-tic,'max_ledger_error':float(df.ledger_error.max()),'scope':'fixed-suffix local update; no multi-stage learned policy deployment'}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--replicas',type=int,default=32);a=p.parse_args();main(a.repo,a.workers,a.replicas)
