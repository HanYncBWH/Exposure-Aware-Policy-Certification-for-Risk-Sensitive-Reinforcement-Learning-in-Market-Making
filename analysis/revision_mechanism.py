"""Independent algebraic audit and bounded common-exposure experiments."""
from pathlib import Path
import sys,json,itertools,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from implementation.risk_revision import mv,risk_blocks,exact_support_ranges,decide
OUT=ROOT/'results/revision';OUT.mkdir(parents=True,exist_ok=True)


def algebra_audit():
    rng=np.random.default_rng(2026110301);errors=[]
    for k in range(500):
        n=rng.integers(4,35);x=rng.normal(size=(n,4));la=rng.uniform(0,3);s=x.var(0,ddof=1)
        f=x.mean(0)-la/2*(x*x).mean(0);g=la/2*(x.mean(0)**2-s/n)
        errors.append(('sample_FG',float(np.max(abs(mv(x,la)-f-g)))))
        y=x[:,0];z=x[:,1];d=z-y;m=(z+y)/2
        a=z.mean()-y.mean()-la/2*(z.var(ddof=1)-y.var(ddof=1))
        b=d.mean()-la*np.cov(d,m,ddof=1)[0,1]
        errors.append(('contrast',abs(a-b)))
        e=rng.normal(size=(n,2));u=e[:,1]-e[:,0];v=e.mean(1)
        a2=mv(np.stack([y+e[:,0],z+e[:,1]],axis=1),la)
        defect=u.mean()-la*(np.cov(d,v)[0,1]+np.cov(u,m)[0,1]+np.cov(u,v)[0,1])
        errors.append(('fidelity',abs((a2[1]-a2[0])-a-defect)))
    df=pd.DataFrame(errors,columns=['check','error']);df.to_csv(OUT/'algebra_checks.csv',index=False)
    # Exact-head recurrence counterexamples, current and inherited semantics.
    rows=[]
    for v in [1.,2.,3.]:
        f=v-v*v/2;g=v*v/2
        rows.append({'terminal_payoff':v,'correct_full':v,'printed_legacy_target':f,'corrected_full_target':v-(f-f)-(g-g)})
    pd.DataFrame(rows).to_csv(OUT/'recurrence_counterexample.csv',index=False)
    return df.groupby('check').error.max().to_dict()


def main():
    print('AUDIT',algebra_audit(),flush=True)
    protocol={'seed':2026110302,'model':'X0=M U; Xa=M U+d+eps V; independent symmetric U,V','eps':.2,'lambda':1.,'true_advantages':[-.025,.025],'exposures':[0.,.5,2.,8.], 'tape_budgets':[32,128,512,2048], 'replications':600,
        'methods':['full_greedy','pair_greedy','mean_se_gate','risk_delta_gate','separate_certificate','paired_fixed','paired_certificate'],
        'support':'entire four-point design support; same oracle bound access for valid-certificate methods','alpha':.05,'tolerance':.01}
    (OUT/'mechanism_protocol.json').write_text(json.dumps(protocol,indent=2))
    base=np.array(list(itertools.product([-1,1],repeat=2)));rows=[];vari=[];tic=time.perf_counter()
    for exposure in protocol['exposures']:
      for delta in protocol['true_advantages']:
       e=protocol['eps'];d=e*e/2+delta
       support=np.column_stack([exposure*base[:,0],exposure*base[:,0]+d+e*base[:,1]])
       widths,qwidths=exact_support_ranges(support,0,1.)
       for n in protocol['tape_budgets']:
        vals=[]
        for seed in range(protocol['replications']):
         s=2026110302+seed+int(exposure*100)*100000+int((delta+.03)*10000)*1000+n
         indices=np.random.default_rng(s).integers(0,4,size=n)
         x=support[indices];qa=mv(x,1.);vals.append(qa[1]-qa[0])
         for method in protocol['methods']:
          cursor=[0]
          def sample(k):
           a=cursor[0];cursor[0]+=k;return support[indices[a:a+k]]
          out=decide(sample,action_count=2,reference=0,risk=1.,widths=widths,score_widths=qwidths,max_tapes=n,method=method,alpha=.05,tolerance=.01)
          gain=delta if out.index else 0.
          rows.append({'M':exposure,'true_advantage':delta,'budget':n,'seed':seed,'method':method,'chosen':out.index,'gain':gain,'harmful':gain<0,'regret':max(0,delta)-gain,'tapes':out.tapes,'certificate_lower':out.lower,'residual_bound':out.residual_bound,'status':out.status})
        exact=e*e/n+e**4/(2*n*(n-1))+exposure**2*e**2/(n-1)
        vari.append({'M':exposure,'true_advantage':delta,'n':n,'exact_risk_variance':exact,'observed_risk_variance':np.var(vals,ddof=1),'profit_difference_variance':e*e/n,'variance_ratio':exact/(e*e/n)})
       print('mechanism completed',exposure,delta,flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'mechanism_raw.csv',index=False)
    pd.DataFrame(vari).to_csv(OUT/'mechanism_variances.csv',index=False)
    summary=df.groupby(['M','true_advantage','budget','method']).agg(harm_rate=('harmful','mean'),switch_rate=('chosen','mean'),mean_gain=('gain','mean'),mean_regret=('regret','mean'),mean_tapes=('tapes','mean')).reset_index()
    summary.to_csv(OUT/'mechanism_summary.csv',index=False)
    (OUT/'mechanism_execution.json').write_text(json.dumps({'decisions':len(df),'seconds':time.perf_counter()-tic,'algebra':algebra_audit()},indent=2))
    print('FINISHED',len(df),time.perf_counter()-tic)
if __name__=='__main__':main()
