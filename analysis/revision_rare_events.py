"""Predeclared rare-loss mechanism test: a risk-aware normal SE can be zero.
The known finite support is supplied equally to bounded-confidence methods.
No-event lower bounds are analytical, independent of the Monte Carlo outcomes.
"""
from pathlib import Path
import sys,itertools,time,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from implementation.risk_revision import decide,exact_support_ranges
OUT=ROOT/'results/revision/rare_events';OUT.mkdir(exist_ok=True)
METHODS=['full_greedy','pair_greedy','risk_delta_gate','mean_se_gate','paired_fixed','separate_certificate','paired_certificate']
def main():
 protocol={'root_seed':2026110341,'loss_probabilities':[.0025,.01,.04],'budgets':[64,128,512,2048],'replications':600,'signs':[-1,1],'risk':1.,'common_exposure':.2,'loss_size':2.,'mean_increment':'2p+2p(1-p)+sign*p(1-2p)','exact_advantage':'sign*p(1-2p)','methods':METHODS,'family_alpha':.05,'tolerance':.005,'support':'complete four-point paired law'}
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[];tic=time.perf_counter()
 rg=np.random.default_rng(protocol['root_seed'])
 for p,n,sign in itertools.product(protocol['loss_probabilities'],protocol['budgets'],protocol['signs']):
  gap=sign*p*(1-2*p);mu=2*p+2*p*(1-p)+gap
  supp=np.array([[.2*u,.2*u+mu-2*b] for u,b in itertools.product([-1,1],[0,1])]);w,qw=exact_support_ranges(supp,0,1)
  for rep in range(protocol['replications']):
   u=rg.choice([-1.,1.],n);rare=rg.random(n)<p;x=np.column_stack([.2*u,.2*u+mu-2*rare]);no_event=not rare.any()
   for method in METHODS:
    pos=[0]
    def sample(k):a=x[pos[0]:pos[0]+k];pos[0]+=k;return a
    r=decide(sample,action_count=2,reference=0,risk=1,widths=w,score_widths=qw,max_tapes=n,alpha=.05,tolerance=.005,method=method)
    gain=gap*int(r.index==1)
    rows.append(dict(p=p,budget=n,sign=sign,replication=rep,method=method,true_advantage=gap,selected=r.index,no_rare_event=no_event,no_event_probability=(1-p)**n,harmful=gain<0,gain=gain,regret=max(gap,0)-gain,tapes=r.tapes,lower=r.lower))
 pd.DataFrame(rows).to_csv(OUT/'raw.csv',index=False)
 s=pd.DataFrame(rows).groupby(['p','budget','sign','method']).agg(harm_rate=('harmful','mean'),switch_rate=('selected','mean'),mean_regret=('regret','mean'),mean_tapes=('tapes','mean'),no_event_rate=('no_rare_event','mean'),no_event_probability=('no_event_probability','first')).reset_index();s.to_csv(OUT/'summary.csv',index=False)
 (OUT/'execution.json').write_text(json.dumps({'decisions':len(rows),'seconds':time.perf_counter()-tic},indent=2));print(s[(s.p==.01)&(s.budget==128)].to_string(index=False))
if __name__=='__main__':main()
