"""On-demand native futures with pre-sampling bounded utility, no support bank.

This is a frozen-suffix local test, not a new full-state tree or dealer posterior.
All methods value clip(0.01 * incremental net reward,-1,1); clipping changes
raw MV utility.  Actual raw returns and clipping indicators are always retained.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json,time,tempfile,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'analysis')]
from native_bridge import initialize,rollout,hashed
from implementation.comparison_certificates import decide_comparisons
from implementation.risk_revision import decide
OUT=ROOT/'results/streaming_native';OUT.mkdir(exist_ok=True)
REPO=ROOT/'source_data/VMCE'

def worker(task):
    profile,scenario=task;initialize(str(REPO))
    from ai_rl_continuation.config import make_profile_config
    from model.config import make_environment
    from model.policies import InventoryHeuristicPolicy
    from model.continuation_service import ContinuationQueryService,_state_digest
    from abides_fkmm.action_contract import valid_action_mask
    cfg=make_profile_config(profile,checkpoint_interval=3,horizon=8)
    E=make_environment(cfg);ob=E.reset(seed=scenario);pol=InventoryHeuristicPolicy();prefix=[];t=time.perf_counter()
    for k in range(5):
        ac=pol.act(ob);prefix.append(ac);ob,_,done,_=E.step(ac)
        if done:raise RuntimeError('Terminated during prespecified prefix')
    prefix_seconds=time.perf_counter()-t
    ref=int(pol.act(ob));allowed=np.flatnonzero(valid_action_mask(ob)).tolist()
    acts=sorted(set([ref]+[a for a in [0,1,5] if a in allowed]));ridx=acts.index(ref)
    # Three generic design decisions fixed before sampling; neither observed
    # extremes nor finite-support enumeration appear in the interval inputs.
    B=1.;risk=1.;Ylo=min(-B,-risk*B*B);Yhi=B;W=Yhi-Ylo
    sl=np.full((len(acts),len(acts)),-W);su=np.full((len(acts),len(acts)),W);np.fill_diagonal(sl,0);np.fill_diagonal(su,0)
    rows=[];X=[];timings=[];verify=[];t0=time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        S=ContinuationQueryService(cfg,Path(td)/'cache.sqlite',measure_checkpoint_memory=False)
        build_t=time.perf_counter();S.build_checkpoint_ladder(scenario,tuple(prefix),checkpoint_interval=3)
        root,steps,cp,fb,gate=S.restore_prefix_environment(scenario,tuple(prefix));build_s=time.perf_counter()-build_t
        digest=_state_digest(root)
        for phase,nt in [('selection',256),('validation',512)]:
            # New iid future seeds, no prespecified finite catalogue.
            rng=np.random.default_rng(np.random.SeedSequence([20261103,scenario,17 if phase=='selection' else 31]))
            for k in range(nt):
                fs=int(rng.integers(1,2**31-1));values=[]
                for ac in acts:
                    tt=time.perf_counter();r=rollout(root,ob,ac,fs,8);seconds=time.perf_counter()-tt
                    raw=r['x'];bounded=float(np.clip(raw,-B,B));values.append(bounded)
                    rows.append(dict(profile=profile,scenario=scenario,phase=phase,tape=k,fork_seed=fs,action=ac,raw_payoff=raw,payoff=bounded,clipped=raw!=bounded,seconds=seconds,event_hash=r['event_hash'],ledger_error=r['ledger_error']))
                    if phase=='selection' and k==0:
                        rr=S.replay_prefix(scenario,tuple(prefix));tt=time.perf_counter();rf=rollout(rr,ob,ac,fs,8);vtime=time.perf_counter()-tt
                        if r!=rf:raise RuntimeError('Dual replay mismatch')
                        verify.append(dict(action=ac,future_seed=fs,full=rf,tail=r,full_seconds=vtime))
                X.append((phase,values))
        if _state_digest(root)!=digest:raise RuntimeError('Root modified')
        S.close()
    train=np.array([x for p,x in X if p=='selection']);validation=np.array([x for p,x in X if p=='validation']);decisions=[]
    for method in ['full_greedy','risk_delta_gate','paired_certificate','star_cs','graph_cs']:
        pos=0
        def sample(k):
            nonlocal pos
            out=train[pos:pos+k];pos+=k;return out
        tt=time.perf_counter()
        if method in ['star_cs','graph_cs']:
            rr=decide_comparisons(sample,actions=len(acts),reference=ridx,risk=risk,lower_support=sl,upper_support=su,max_tapes=256,alpha=.05,tolerance=.02,method=method)
        else:
            widths=np.full(len(acts),2*W);widths[ridx]=0
            rr=decide(sample,action_count=len(acts),reference=ridx,risk=risk,widths=widths,score_widths=np.full(len(acts),W),max_tapes=256,method=method,alpha=.05,tolerance=.02)
        from implementation.comparison_certificates import prpl_interval
        from implementation.risk_revision import pair_values
        z=pair_values(validation,1.);z=z-z[:,ridx:ridx+1]
        low,high=prpl_interval(z,np.full(len(acts),-W),np.full(len(acts),W),.05/max(1,len(acts)-1),256)
        low[ridx]=high[ridx]=0.
        score=validation.mean(0)-validation.var(0,ddof=1)/2
        decisions.append(dict(profile=profile,scenario=scenario,method=method,reference_action=ref,chosen_action=acts[rr.index],tapes_used=rr.tapes,status=rr.status,residual=rr.residual_bound,lower=rr.lower,independent_advantage_estimate=score[rr.index]-score[ridx],validation_lower=low[rr.index],validation_upper=high[rr.index],decision_seconds=time.perf_counter()-tt,charged_native_rollout_seconds=sum(r['seconds'] for r in rows if r['phase']=='selection' and r['tape']<rr.tapes)))
    name=f'{profile}_{scenario}';pd.DataFrame(rows).to_csv(OUT/(name+'_rollouts.csv'),index=False);pd.DataFrame(decisions).to_csv(OUT/(name+'_decisions.csv'),index=False)
    (OUT/(name+'_verification.json')).write_text(json.dumps(dict(root_digest=digest,dual_payloads=verify),indent=2))
    return dict(profile=profile,scenario=scenario,actions=acts,native_rollouts=len(rows),clipped=sum(r['clipped'] for r in rows),prefix_seconds=prefix_seconds,checkpoint_build_seconds=build_s,sampling_seconds=sum(r['seconds'] for r in rows),verification_seconds=sum(r['full_seconds'] for r in verify),elapsed_seconds=time.perf_counter()-t0,root_fingerprint=hashed(digest))

def main():
    tasks=[(p,s) for p in ['heterogeneous','high_intensity_thin_liquidity','sparse_baseline'] for s in [2600,2602]]
    protocol=dict(tasks=tasks,stage=5,terminal_stage=8,training_tapes=256,validation_tapes=512,action_candidates='reference plus admissible {0,1,5}',risk=1.,payoff='clip(0.01 incremental net reward, -1,1)',design_bound='B=1, pair value in [-1,1], all action contrasts in [-2,2]',future_stream='fresh 31-bit seeds from separate selection/validation streams',no_support_enumeration=True,context_population='six predeclared checkpoints; local fixed-heuristic-suffix, full-state information',failure_rule='abort a failing context; never redraw a rejected future tape')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'protocol.sha256').write_text(hashed(protocol))
    out=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(worker,tasks):out.append(r);print(r,flush=True)
    (OUT/'execution.json').write_text(json.dumps(out,indent=2))
    pd.concat([pd.read_csv(OUT/f'{p}_{s}_decisions.csv') for p,s in tasks]).to_csv(OUT/'all_decisions.csv',index=False)
if __name__=='__main__':main()
