"""Complete backward training on native-exchange finite-fork models.

The learner only queries sampled terminal vectors and a design support-range
oracle. Exact moment recursion and direct path enumeration are separate audit
routines. The supplied bank is an explicit scenario model, not unseen-market
validation. All baseline methods get identical oracle access and budgets.
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,gzip,json,sys,time,itertools,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from implementation.risk_revision import decide,exact_support_ranges
OUT=ROOT/'results/revision/backward';OUT.mkdir(parents=True,exist_ok=True)


def support_matrix(bank,nodeid,policy):
 node=bank['nodes'][nodeid];F=bank['forks'];depth=bank['decision_stages']-node['stage']
 tapes=list(itertools.product(range(F),repeat=depth));out=np.zeros((len(tapes),len(node['actions'])))
 for j in range(len(node['actions'])):
  for k,tape in enumerate(tapes):
   nd=node;col=j;value=0.
   for f in tape:
    e=nd['edges'][col][f];value+=e['payoff']
    if e['child'] is not None:
     nd=bank['nodes'][e['child']];col=nd['actions'].index(int(policy[nd['id']]))
   out[k,j]=value
 return out


def all_moments(bank,policy,risk):
 # Independent dynamic first/second-moment computation, not path enumeration.
 values={};chosen_m={};chosen_s={}
 for nd in sorted(bank['nodes'],key=lambda x:x['stage'],reverse=True):
  m=[];s=[]
  for edges in nd['edges']:
   xs=[];ss=[]
   for e in edges:
    r=e['payoff'];cid=e['child'];m2=0. if cid is None else chosen_m[cid];s2=0. if cid is None else chosen_s[cid]
    xs.append(r+m2);ss.append(r*r+2*r*m2+s2)
   m.append(np.mean(xs));s.append(np.mean(ss))
  m=np.array(m);s=np.array(s);q=m-risk/2*(s-m*m);values[nd['id']]=q
  j=nd['actions'].index(int(policy[nd['id']]))
  chosen_m[nd['id']]=m[j];chosen_s[nd['id']]=s[j]
 return values,chosen_m[0],chosen_s[0]-chosen_m[0]**2


def exact_policy(bank,risk):
 pi=np.array([n['reference'] for n in bank['nodes']],int)
 for nd in sorted(bank['nodes'],key=lambda n:n['stage'],reverse=True):
  x=support_matrix(bank,nd['id'],pi);q=x.mean(0)-risk/2*x.var(0);ref=nd['actions'].index(nd['reference'])
  j=ref if q[ref]==q.max() else int(np.argmax(q));pi[nd['id']]=nd['actions'][j]
 return pi


def path_metrics(bank,policy):
 F=bank['forks'];tr=[]
 for tape in itertools.product(range(F),repeat=bank['decision_stages']):
  nd=bank['nodes'][0];rewards=[];qs=[];cc=np.zeros(6);fills=0.;vol=0.
  for k in tape:
   a=nd['actions'].index(int(policy[nd['id']]));e=nd['edges'][a][k];rewards.append(e['payoff']);qs.append(abs(e['inventory']));cc+=e['components'];fills+=e['fill_count'];vol+=e.get('fill_quantity',0)
   if e['child'] is not None:nd=bank['nodes'][e['child']]
  wealth=np.r_[0,np.cumsum(rewards)];dd=np.max(np.maximum.accumulate(wealth)-wealth)
  tr.append([sum(rewards),np.mean(qs),dd,fills,vol,cc[1],-cc[4],-cc[5],cc[3]])
 ar=np.array(tr)
 return dict(zip(['mean_profit','mean_absolute_inventory','mean_drawdown','mean_fills','mean_fill_quantity','mean_postfill','mean_fees','mean_terminal_charge','mean_rebates'],ar.mean(0)))|{'profit_variation':float(ar[:,0].std()),'worst_drawdown':float(ar[:,2].max())}


def train(bank,method,nmax,seed,risk):
 pi=np.array([nd['reference'] for nd in bank['nodes']],int);init_hash=hashlib.sha256(pi.tobytes()).hexdigest();certs={};queries=0;step_rows=[]
 for nd in sorted(bank['nodes'],key=lambda n:n['stage'],reverse=True):
  nid=nd['id'];ref=nd['actions'].index(nd['reference']);x=support_matrix(bank,nid,pi)
  w,qw=exact_support_ranges(x,ref,risk)
  # Shared per-node random tape sequence, independent of all suffix-stage data.
  rg=np.random.default_rng(np.random.SeedSequence([seed,bank['scenario'],nid,919]))
  def sample(k):return x[rg.integers(0,len(x),size=k)]
  res=decide(sample,action_count=x.shape[1],reference=ref,risk=risk,widths=w,score_widths=qw,max_tapes=nmax,method=method,alpha=.05/len(bank['nodes']),tolerance=.02)
  pi[nid]=nd['actions'][res.index];queries+=res.tapes*len(nd['actions']);certs[nid]=res
  truth=x.mean(0)-risk/2*x.var(0);gain=float(truth[res.index]-truth[ref]);regret=float(truth.max()-truth[res.index])
  step_rows.append({'node':nid,'stage':nd['stage'],'reference':nd['reference'],'chosen':int(pi[nid]),'tapes':res.tapes,'gain_against_reference':gain,'regret':regret,'lower':res.lower,'residual_bound':res.residual_bound,'status':res.status})
 vals,mean,var=all_moments(bank,pi,risk);exp=0.;harmful=0;changes=0;lb_fail=0;rb_fail=0
 for nd in bank['nodes']:
  q=vals[nd['id']];j=nd['actions'].index(int(pi[nd['id']]));ref=nd['actions'].index(nd['reference']);exp=max(exp,float(q.max()-q[j]));gain=float(q[j]-q[ref]);changes+=int(j!=ref);harmful+=int(gain< -1e-9)
  c=certs[nd['id']]
  if method in {'paired_certificate','paired_fixed','separate_certificate','risk_delta_gate'}:
   lb_fail+=int(gain < c.lower-1e-8);rb_fail+=int(q.max()-q[j]>c.residual_bound+1e-8)
 return pi,{'method':method,'budget':nmax,'seed':seed,'risk':risk,'root_value':mean-risk/2*var,'max_deviation':exp,'harmful_updates':harmful,'updates':changes,'states':len(bank['nodes']),'terminal_queries':queries,'lower_bound_failures':lb_fail,'residual_bound_failures':rb_fail,'initial_policy_hash':init_hash,**path_metrics(bank,pi)},step_rows


def clean_json(v):
 if isinstance(v,dict):return {k:clean_json(x) for k,x in v.items()}
 if isinstance(v,list):return [clean_json(x) for x in v]
 if isinstance(v,float) and not np.isfinite(v):return None
 return v


def worker(task):
 path,budgets,seeds,methods=task
 bank=json.load(gzip.open(path,'rt'));rows=[];policies=[];audit=[];tic=time.perf_counter()
 for risk in [1.]:
  pi_exact=exact_policy(bank,risk);v,m,var=all_moments(bank,pi_exact,risk)
  maxerr=0.
  for nd in bank['nodes']:
   x=support_matrix(bank,nd['id'],pi_exact);q=x.mean(0)-risk/2*x.var(0);maxerr=max(maxerr,float(np.max(abs(q-v[nd['id']]))))
  audit.append({'risk':risk,'max_direct_dynamic_error':maxerr,'exact_root_value':m-risk/2*var,'exact_policy':pi_exact.tolist()})
  refpi=np.array([n['reference'] for n in bank['nodes']]);vv,mm,vr=all_moments(bank,refpi,risk)
  for n in budgets:
   for seed in seeds:
    for method in methods:
     pi,r,steps=train(bank,method,n,seed,risk);r.update(profile=bank['profile'],scenario=bank['scenario'],reference_root_value=mm-risk/2*vr,exact_root_value=m-risk/2*var);rows.append(r)
     policies.append({'method':method,'seed':seed,'budget':n,'risk':risk,'policy':pi.tolist(),'steps':steps})
 name=f"{bank['profile']}_{bank['scenario']}"
 pd.DataFrame(rows).to_csv(OUT/(name+'_fits.csv'),index=False)
 with gzip.open(OUT/(name+'_policies.json.gz'),'wt') as f:json.dump(clean_json({'policies':policies,'exact_audit':audit}),f,allow_nan=False)
 return {'name':name,'fits':len(rows),'max_direct_dynamic_error':maxerr,'seconds':time.perf_counter()-tic}


def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--pilot',action='store_true');p.add_argument('--max-files',type=int,default=0);a=p.parse_args()
 files=sorted((ROOT/'results/revision/native_trees').glob('*.json.gz'))
 if a.pilot:files=sorted((ROOT/'results/revision/native_development_pilot').glob('*.json.gz'))
 if a.max_files:files=files[:a.max_files]
 budgets=[128,2048];seeds=list(range(32000,32010));methods=['full_greedy','pair_greedy','risk_delta_gate','paired_fixed','separate_certificate','paired_certificate']
 protocol={'banks':[x.name for x in files],'budgets':budgets,'training_seeds':seeds,'methods':methods,'risk':1.,'family_alpha_per_tree':.05,'tolerance':.02,'information':'same complete checkpoints and predeclared finite-fork law','common_initialization':'identical reference policy table; hash recorded for every fit','data':'per-node RNG streams coupled across methods, terminal paths use each final learned suffix','evaluation':'exact expectation under finite-fork contract; training never uses mean or action values','sampling_cost':'oracle terminal queries; bank construction costs reported separately','bound_information':'complete finite-support ranges, identical bound access for certificate baselines; not observed ranges'}
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'protocol.sha256').write_text(hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest())
 tasks=[(str(f),budgets,seeds,methods) for f in files];stats=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for s in pool.map(worker,tasks):stats.append(s);print(s,flush=True)
 dfs=[pd.read_csv(OUT/(s['name']+'_fits.csv')) for s in stats]
 if dfs:pd.concat(dfs,ignore_index=True).to_csv(OUT/'all_fits.csv',index=False)
 (OUT/'execution.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
