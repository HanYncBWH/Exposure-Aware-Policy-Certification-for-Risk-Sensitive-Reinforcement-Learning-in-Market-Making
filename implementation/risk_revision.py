"""Paired risk-contrast certification with explicit finite-look error spending.

All confidence statements require IID paired terminal outcomes, a fixed suffix,
a declared conditioning law, and valid pre-sampling support ranges. An observed
sample minimum/maximum is NOT a valid support bound. Exact finite-model support
is used in the reproducible benchmarks; native unrestricted-law claims are separate.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np


def mv(x: np.ndarray, risk: float, axis: int=0) -> np.ndarray:
    x=np.asarray(x,float)
    if x.shape[axis]<2: raise ValueError('At least two samples are required.')
    return x.mean(axis=axis)-risk/2*x.var(axis=axis,ddof=1)


def pair_values(x:np.ndarray, risk:float)->np.ndarray:
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[0]%2 or not np.isfinite(x).all() or risk<0:
        raise ValueError('Need finite [even number of independent tapes, actions].')
    a,b=x[::2],x[1::2]
    return (a+b)/2-risk/4*(a-b)**2


def risk_blocks(x:np.ndarray,ref:int,risk:float)->np.ndarray:
    """Stable contrast of symmetric pair scores; each row uses two IID tapes."""
    x=np.asarray(x,float)
    a,b=x[::2],x[1::2]
    d1=a-a[:,ref:ref+1];d2=b-b[:,ref:ref+1]
    s1=a+a[:,ref:ref+1];s2=b+b[:,ref:ref+1]
    return (d1+d2)/2-risk/4*(d1-d2)*(s1-s2)


def exact_support_ranges(support:np.ndarray,ref:int,risk:float):
    """Design-bound oracle for an explicitly finite paired-output law.
    The caller supplies the COMPLETE support, not a random training sample.
    Probabilities/expectations are not returned to the learner.
    """
    x=np.asarray(support,float)
    a=x[:,None,:];b=x[None,:,:]
    d=a-a[:,:,ref:ref+1];e=b-b[:,:,ref:ref+1]
    s=a+a[:,:,ref:ref+1];t=b+b[:,:,ref:ref+1]
    z=(d+e)/2-risk/4*(d-e)*(s-t)
    q=(a+b)/2-risk/4*(a-b)**2
    return np.ptp(z,axis=(0,1)),np.ptp(q,axis=(0,1))


def eb_radius(values:np.ndarray,width:np.ndarray,delta:float)->np.ndarray:
    """Two-sided Maurer--Pontil radius; each column has a known range width."""
    v=np.asarray(values,float);w=np.asarray(width,float);m=len(v)
    if m<2 or not 0<delta<1 or (w<0).any():raise ValueError('Invalid confidence inputs.')
    ell=np.log(4/delta)
    return np.sqrt(2*v.var(axis=0,ddof=1)*ell/m)+7*w*ell/(3*(m-1))


@dataclass
class Decision:
    index:int
    tapes:int
    lower:float
    residual_bound:float
    status:str
    lower_all:np.ndarray
    upper_all:np.ndarray
    score:np.ndarray


def reference_preserving_argmax(scores:np.ndarray, reference:int,
                                score_magnitudes:np.ndarray)->int:
    """Retain the reference when a greedy difference is at roundoff scale.

    ``score_magnitudes`` measures the arithmetic scale before cancellation,
    in the same units as the scores. The 32-epsilon guard is a numerical tie
    convention, not a statistical confidence interval or a decision margin.
    There is no absolute tolerance floor, so a change of payoff units also
    scales this guard. A strictly larger, resolved score uses the original
    lowest-index argmax convention.
    """
    values=np.asarray(scores,float);scale=np.asarray(score_magnitudes,float)
    if (values.ndim!=1 or scale.shape!=values.shape or
            not 0<=reference<len(values) or not np.isfinite(values).all() or
            not np.isfinite(scale).all() or (scale<0).any()):
        raise ValueError('Need finite scores and nonnegative matching scales.')
    best=int(np.argmax(values))
    guard=32*np.finfo(float).eps*(scale[best]+scale[reference])
    return reference if values[best]-values[reference]<=guard else best


def pair_score_magnitudes(x:np.ndarray, risk:float)->np.ndarray:
    """Absolute arithmetic scale of disjoint two-tape scores, per action."""
    x=np.asarray(x,float);a,b=x[::2],x[1::2]
    return ((np.abs(a)+np.abs(b))/2+risk/4*(a-b)**2).mean(axis=0)


def decide(sample:Callable[[int],np.ndarray], *, action_count:int, reference:int,
           risk:float, widths:np.ndarray, score_widths:np.ndarray,
           max_tapes:int, alpha:float=.05, tolerance:float=.01,
           method:str='paired_certificate', fidelity:np.ndarray|None=None,
           min_tapes:int=16)->Decision:
    """All methods maximize the complete MV objective, except explicit diagnostics.

    paired_certificate: sequential paired-risk certificate.
    separate_certificate: valid separate-value bounds, same paired data/looks.
    paired_fixed: same paired certificate at the common maximum budget.
    full_greedy: ordinary unbiased MV score, same maximum budget.
    pair_greedy: mean of pair scores, retaining the reference on numerical ties.
    mean_se_gate: deliberately invalid paired-PnL SE applied to the MV score.
    """
    if max_tapes<4 or max_tapes%2:raise ValueError('Need an even budget >=4.')
    valid={'paired_certificate','separate_certificate','paired_fixed','full_greedy','pair_greedy','mean_se_gate','risk_delta_gate'}
    if method not in valid:raise ValueError(method)
    looks=[];n=min(min_tapes,max_tapes)
    while n<max_tapes:looks.append(n);n*=2
    looks.append(max_tapes)
    if method in {'paired_fixed','full_greedy','pair_greedy','mean_se_gate','risk_delta_gate'}:looks=[max_tapes]
    eta=np.zeros(action_count) if fidelity is None else np.asarray(fidelity,float)
    if (eta<0).any():raise ValueError('Fidelity radii must be nonnegative.')
    delta=alpha/max(1,action_count-1)/len(looks)
    samples=[];used=0
    for n in looks:
        block=sample(n-used)
        if block.shape!=(n-used,action_count):raise ValueError('Sampler shape mismatch')
        samples.append(block);used=n;x=np.concatenate(samples,axis=0)
        z=risk_blocks(x,reference,risk);mu=z.mean(0)
        if method=='full_greedy':
            sc=mv(x,risk);i=reference if sc[reference]==sc.max() else int(np.argmax(sc));return Decision(i,n,float('nan'),float('nan'),'unconditional',mu*0,mu*0,sc-sc[reference])
        if method=='pair_greedy':
            i=reference_preserving_argmax(mu,reference,pair_score_magnitudes(x,risk));return Decision(i,n,float('nan'),float('nan'),'unconditional',mu*0,mu*0,mu)
        if method in {'mean_se_gate','risk_delta_gate'}:
            from scipy.stats import norm
            sc=mv(x,risk);mu=sc-sc[reference]
            if method=='mean_se_gate':se=(x-x[:,reference:reference+1]).std(0,ddof=1)/np.sqrt(n)
            else:
                means=x.mean(0);influence=(1+risk*means)*x-risk/2*x*x
                diff=influence-influence[:,reference:reference+1]
                se=diff.std(0,ddof=1)/np.sqrt(n)
            rad=norm.ppf(1-alpha/(2*max(1,action_count-1)))*se
        elif method=='separate_certificate':
            q=pair_values(x,risk);radq=eb_radius(q,score_widths,delta/2)
            rad=radq+radq[reference]
        else:rad=eb_radius(z,widths,delta)
        lo=mu-rad-eta;hi=mu+rad+eta;lo[reference]=hi[reference]=0.
        b=int(np.argmax(lo));i=b if lo[b]>0 else reference
        residual=float(max(0.,np.max(np.delete(hi,i))-lo[i])) if action_count>1 else 0.
        if residual<=tolerance:
            return Decision(i,n,float(lo[i]),residual,'resolved',lo,hi,mu)
        if n==max_tapes:
            return Decision(i,n,float(lo[i]),residual,'budget_certified' if i!=reference else 'budget_retained',lo,hi,mu)
    raise AssertionError('Unreachable')
