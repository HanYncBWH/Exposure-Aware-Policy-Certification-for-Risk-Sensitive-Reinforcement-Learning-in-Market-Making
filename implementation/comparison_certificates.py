"""Simultaneous risk-difference certificates.

The confidence engines are established bounds (Maurer--Pontil EB and
Waudby-Smith--Ramdas predictable plug-in EB).  Closure is the classical
shortest-path solution of difference constraints, applied to simultaneous
risk-advantage intervals.  This module does not treat overlapping pairs as IID.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .risk_revision import pair_values, eb_radius, Decision

TIE=1e-10

def complete_pair_support(x:np.ndarray, risk:float):
    """Evaluator-only exact support oracle for a declared finite law."""
    x=np.asarray(x,float)
    y=((x[:,None,:]+x[None,:,:])/2-risk/4*(x[:,None,:]-x[None,:,:])**2).reshape(-1,x.shape[1])
    z=y[:,:,None]-y[:,None,:]
    return z.min(0),z.max(0)


def close_upper_bounds(upper:np.ndarray):
    """U[i,j] bounds q_i-q_j; min-plus closure preserves orientation."""
    u=np.asarray(upper,float).copy()
    np.fill_diagonal(u,0.)
    for k in range(len(u)):
        u=np.minimum(u,u[:,k,None]+u[None,k,:])
    if np.min(np.diag(u)) < -1e-8:
        return None  # incompatible confidence constraints: abstain, no certificate
    np.fill_diagonal(u,0.)
    return u


def prpl_interval(z:np.ndarray,lo:np.ndarray,hi:np.ndarray,alpha:float,target_blocks:int):
    """WSR (2024), predictable plug-in empirical Bernstein confidence sequence.

    Range endpoints are fixed before sampling.  All prefixes are intersected.
    The betting fraction is predictable and tuned to a declared horizon; the
    resulting process remains time-uniform.  No fixed-time CI is reused.
    """
    z=np.asarray(z,float);lo=np.asarray(lo,float);hi=np.asarray(hi,float)
    if z.ndim!=2 or not 0<alpha<1 or target_blocks<1:raise ValueError('Invalid CS inputs')
    width=hi-lo;zero=width<=1e-14
    w=np.where(zero,1.,width)
    x=(z-lo)/w
    if ((x[:,~zero]<-1e-8)|(x[:,~zero]>1+1e-8)).any():raise ValueError('Invalid design support')
    x=np.clip(x,0,1);m=len(x);t=np.arange(1,m+1)[:,None]
    current_mean=(.5+np.cumsum(x,0))/(t+1)
    previous_mean=np.vstack([np.full((1,x.shape[1]),.5),current_mean[:-1]])
    current_var=(.25+np.cumsum((x-current_mean)**2,0))/(t+1)
    previous_var=np.vstack([np.full((1,x.shape[1]),.25),current_var[:-1]])
    ell=np.log(2/alpha)
    lam=np.minimum(.5,np.sqrt(2*ell/(target_blocks*np.maximum(previous_var,1e-15))))
    weight=np.cumsum(lam,0);center=np.cumsum(lam*x,0)/weight
    correction=np.cumsum((x-previous_mean)**2*(-np.log1p(-lam)-lam),0)
    radius=(ell+correction)/weight
    lower=np.maximum(0.,np.max(center-radius,axis=0))
    upper=np.minimum(1.,np.min(center+radius,axis=0))
    lower=lo+width*lower;upper=lo+width*upper
    lower[zero]=upper[zero]=lo[zero]
    return lower,upper


def decide_comparisons(sample:Callable[[int],np.ndarray], *, actions:int,reference:int,
                       risk:float,lower_support:np.ndarray,upper_support:np.ndarray,
                       max_tapes:int,alpha:float,tolerance:float=.02,
                       method:str='graph_eb',min_tapes:int=16)->Decision:
    if actions==1:return Decision(0,0,0.,0.,'resolved',np.zeros(1),np.zeros(1),np.zeros(1))
    if max_tapes<4 or max_tapes%2 or not 0<alpha<1:raise ValueError('Invalid sampling specification')
    methods={'graph_eb','direct_eb','star_cs','graph_cs'}
    if method not in methods:raise ValueError(method)
    pairs=[(i,j) for i in range(actions) for j in range(i+1,actions)] if method!='star_cs' else [(i,reference) for i in range(actions) if i!=reference]
    ii=np.array([p[0] for p in pairs]);jj=np.array([p[1] for p in pairs]);E=len(pairs)
    looks=[];n=min(min_tapes,max_tapes)
    while n<max_tapes:looks.append(n);n*=2
    looks.append(max_tapes)
    parts=[];used=0
    for n in looks:
        new=sample(n-used)
        if new.shape!=(n-used,actions):raise ValueError('Sampler shape')
        parts.append(new);used=n;x=np.concatenate(parts,axis=0)
        q=pair_values(x,risk);z=q[:,ii]-q[:,jj]
        sl=lower_support[ii,jj];su=upper_support[ii,jj]
        if method.endswith('cs'):
            l,u=prpl_interval(z,sl,su,alpha/E,max_tapes//2)
        else:
            r=eb_radius(z,su-sl,alpha/(E*len(looks)));l=z.mean(0)-r;u=z.mean(0)+r
            # Known support also bounds its mean.  Coherent for all baselines.
            l=np.maximum(l,sl);u=np.minimum(u,su)
        bounds=np.full((actions,actions),np.inf);np.fill_diagonal(bounds,0.)
        bounds[ii,jj]=u;bounds[jj,ii]=-l
        if method=='direct_eb':
            # Direct edges plus the same reference paths; no general closure.
            bounds=np.minimum(bounds,bounds[:,reference,None]+bounds[None,reference,:])
            np.fill_diagonal(bounds,0.)
            if np.any(l>u+1e-9):bounds=None
        else:bounds=close_upper_bounds(bounds)
        if bounds is None:
            if n<max_tapes:continue
            return Decision(reference,n,0.,float('inf'),'inconsistent_intervals',np.full(actions,-np.inf),np.full(actions,np.inf),q.mean(0)-q[:,reference].mean())
        lower=-bounds[reference,:];upper=bounds[:,reference]
        b=int(np.argmax(lower));b=b if lower[b]>TIE else reference
        residual=float(max(0.,bounds[:,b].max()))
        status='resolved' if residual<=tolerance else ('budget_certified' if b!=reference else 'budget_retained')
        if residual<=tolerance or n==max_tapes:
            return Decision(b,n,float(lower[b]),residual,status,lower,upper,q.mean(0)-q[:,reference].mean())
    raise RuntimeError('Unreachable')
