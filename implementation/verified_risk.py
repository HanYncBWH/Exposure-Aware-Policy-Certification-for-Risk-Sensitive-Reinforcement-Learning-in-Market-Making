"""Decision-level audit of complete mean--variance action values.

Inputs are independent future tapes under one DECLARED conditioning law.
This module does not construct a posterior, train SPERL, or infer independence
from identifiers. See the paper and the native bridge protocol for scope.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True)
class RiskAudit:
    actions: tuple[int, ...]
    reference: int
    values: NDArray[np.float64]
    advantages: NDArray[np.float64]
    mean_components: NDArray[np.float64]
    risk_components: NDArray[np.float64]
    component_advantages: NDArray[np.float64]
    selected_action: int
    path_closure_error: float
    risk_closure_error: float
    conditioning: str
    suffix_id: str
    repetitions: int


def audit_components(components: NDArray, actions: tuple[int,...], reference: int,
                     risk: float, *, terminal_payoffs: NDArray | None = None,
                     conditioning: str, suffix_id: str, tie_tolerance: float=1e-10,
                     closure_tolerance: float=1e-8) -> RiskAudit:
    """Audit [independent tape, action, economic component] arrays.

    Covariance allocation is classical (Colini-Baldeschi et al., 2018).
    Here it closes an executable candidate-action advantage to its event ledger.
    Keeps the reference action in a numerical tie; otherwise uses the smallest ID.
    """
    C=np.asarray(components,dtype=float)
    if C.ndim!=3 or C.shape[0]<2 or C.shape[1]!=len(actions) or C.shape[2]<1:
        raise ValueError('Expected >=2 tapes, one column per action, >=1 component.')
    if not np.isfinite(C).all() or not np.isfinite(risk) or risk<0:
        raise ValueError('Finite components and nonnegative risk coefficient required.')
    if len(set(actions))!=len(actions) or reference not in actions:
        raise ValueError('Actions must be distinct and contain the reference.')
    if not conditioning.strip() or not suffix_id.strip():
        raise ValueError('The conditioning law and frozen suffix must be identified.')
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0 or not np.isfinite(closure_tolerance) or closure_tolerance < 0:
        raise ValueError('Audit tolerances must be finite and nonnegative.')
    X=C.sum(axis=2)
    if terminal_payoffs is None:
        pe=0.
    else:
        observed=np.asarray(terminal_payoffs,dtype=float)
        if observed.shape != X.shape or not np.isfinite(observed).all():
            raise ValueError('Terminal payoffs must be a finite [tape, action] array.')
        pe=float(np.max(np.abs(X-observed)))
    if pe>closure_tolerance:raise ValueError(f'Path ledger does not close: {pe}.')
    mean=C.mean(axis=0);xc=X-X.mean(axis=0);cc=C-mean
    cov=(cc*xc[:,:,None]).sum(axis=0)/(C.shape[0]-1)
    shares=mean-risk/2*cov
    values=X.mean(axis=0)-risk/2*(xc*xc).sum(axis=0)/(C.shape[0]-1)
    j=actions.index(reference);advantages=values-values[j]
    attrib=shares-shares[j]
    re=float(np.max(np.abs(attrib.sum(axis=1)-advantages)))
    if re>closure_tolerance:raise ArithmeticError(f'Risk attribution does not close: {re}.')
    best=[a for a,q in zip(actions,values) if values.max()-q<=tie_tolerance]
    selected=reference if reference in best else min(best)
    return RiskAudit(actions,reference,values,advantages,mean,risk/2*cov,attrib,
                     selected,pe,re,conditioning,suffix_id,C.shape[0])


def certified_improvement(candidate: int, reference: int, values: NDArray,
                          error_bounds: NDArray, actions: tuple[int,...]) -> bool:
    """Sufficient fixed-suffix improvement test under externally valid value bounds.

    It does not manufacture error bounds from observed sample ranges.
    """
    q=np.asarray(values,float);e=np.asarray(error_bounds,float)
    if q.shape!=(len(actions),) or e.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(e).all() or (e<0).any():
        raise ValueError('Need finite values and valid nonnegative bounds per action.')
    i,j=actions.index(candidate),actions.index(reference)
    return bool(q[i]-q[j]>e[i]+e[j])
