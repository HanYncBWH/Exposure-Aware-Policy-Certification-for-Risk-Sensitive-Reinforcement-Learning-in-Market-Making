"""New complete backward fits. Shared banks and streams; one joint .05 budget."""
from pathlib import Path
import sys,json,gzip,time,hashlib,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'analysis'))
from revision_backward_learning import support_matrix,all_moments,path_metrics,clean_json
from implementation.comparison_certificates import complete_pair_support,decide_comparisons
OUT=ROOT/'results/comparison_revision';OUT.mkdir(exist_ok=True)

def train(bank,method,cap,seed):
    pi=np.array([n['reference'] for n in bank['nodes']],int);ih=hashlib.sha256(pi.tobytes()).hexdigest()
    steps=[];queries=0;support_seconds=0.;selection_seconds=0.;support_values=0
    t0=time.perf_counter()
    for nd in sorted(bank['nodes'],key=lambda n:n['stage'],reverse=True):
        nid=nd['id'];ref=nd['actions'].index(nd['reference']);t=time.perf_counter()
        x=support_matrix(bank,nid,pi);sl,su=complete_pair_support(x,1.)
        support_seconds+=time.perf_counter()-t;support_values+=x.size
        rg=np.random.default_rng(np.random.SeedSequence([seed,bank['scenario'],nid,919]))
        def sample(k):return x[rg.integers(0,len(x),size=k)]
        t=time.perf_counter();res=decide_comparisons(sample,actions=x.shape[1],reference=ref,risk=1.,lower_support=sl,upper_support=su,max_tapes=cap,alpha=.05/len(bank['nodes']),tolerance=.02,method=method)
        selection_seconds+=time.perf_counter()-t;pi[nid]=nd['actions'][res.index];queries+=res.tapes*x.shape[1]
        q=x.mean(0)-.5*x.var(0);gain=q[res.index]-q[ref];regret=q.max()-q[res.index]
        steps.append(dict(node=nid,stage=nd['stage'],reference=nd['reference'],chosen=int(pi[nid]),tapes=res.tapes,gain_against_reference=float(gain),regret=float(regret),lower=res.lower,residual_bound=res.residual_bound,status=res.status,positive_available=float(q.max()-q[ref])))
    vals,mean,var=all_moments(bank,pi,1.)
    for nd,st in zip(sorted(bank['nodes'],key=lambda n:n['stage'],reverse=True),steps):
        j=nd['actions'].index(int(pi[nd['id']]));v=vals[nd['id']];assert abs(v.max()-v[j]-st['regret'])<1e-8
    rev=[s for s in steps if s['chosen']!=s['reference']];bound=max(s['residual_bound'] for s in steps);dev=max(s['regret'] for s in steps)
    out=dict(profile=bank['profile'],scenario=bank['scenario'],method=method,budget=cap,seed=seed,risk=1.,root_value=mean-.5*var,max_deviation=dev,harmful_updates=sum(s['gain_against_reference']< -1e-9 for s in steps),updates=len(rev),states=len(steps),terminal_queries=queries,lower_bound_failures=sum(s['gain_against_reference']<s['lower']-1e-8 for s in steps),residual_bound_failures=sum(s['regret']>s['residual_bound']+1e-8 for s in steps),max_certificate=bound,certified_resolved=bound<=.02,true_resolved=dev<=.02,unresolved_nodes=sum(s['residual_bound']>.02 for s in steps),support_seconds=support_seconds,selection_seconds=selection_seconds,support_values=support_values,elapsed_seconds=time.perf_counter()-t0,initial_policy_hash=ih,**path_metrics(bank,pi))
    return out,dict(method=method,seed=seed,budget=cap,risk=1.,policy=pi.tolist(),steps=steps)

def worker(task):
    path,methods,seeds,caps=task;bank=json.load(gzip.open(path,'rt'));rows=[];pol=[]
    for cap in caps:
        for seed in seeds:
            for method in methods:
                r,p=train(bank,method,cap,seed);rows.append(r);pol.append(p)
    name=f"{bank['profile']}_{bank['scenario']}"
    pd.DataFrame(rows).to_csv(OUT/(name+'_fits.csv'),index=False)
    with gzip.open(OUT/(name+'_policies.json.gz'),'wt') as f:json.dump(clean_json(dict(policies=pol)),f,allow_nan=False)
    return {'name':name,'fits':len(rows),'seconds':sum(r['elapsed_seconds'] for r in rows)}

def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--ablation',action='store_true');a=p.parse_args()
    methods=['graph_eb','star_cs','graph_cs'];caps=[128,2048];seeds=list(range(32000,32010))
    if a.ablation:methods=['direct_eb'];caps=[2048];OUT=OUT/'ablation';OUT.mkdir(exist_ok=True)
    folder='native_trees'
    if a.pilot:folder='native_development_pilot';seeds=[32000];OUT=OUT/'pilot';OUT.mkdir(exist_ok=True)
    paths=sorted((ROOT/'results/revision'/folder).glob('*.json.gz'))
    protocol=dict(methods=methods,caps=caps,seeds=seeds,banks=[p.name for p in paths],family_alpha=.05,alpha_scope='joint acceptance and residual per complete fit',edge_weights='uniform across unordered edges, star CS across reference edges',eb_looks='16,32,...,cap; union bound',cs='WSR predictable plug-in EB; tuning cap/2 known before samples; running intersection',closure='Floyd-Warshall upper difference constraints, negative cycle -> abstain',design_tie=1e-10,cost='support values and timings separately recorded; resampling queries not native calls')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'protocol.sha256').write_text(hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest())
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        stats=list(pool.map(worker,[(str(p),methods,seeds,caps) for p in paths]))
    for s in stats:print(s,flush=True)
    pd.concat([pd.read_csv(OUT/(s['name']+'_fits.csv')) for s in stats]).to_csv(OUT/'all_fits.csv',index=False)
    (OUT/'execution.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
