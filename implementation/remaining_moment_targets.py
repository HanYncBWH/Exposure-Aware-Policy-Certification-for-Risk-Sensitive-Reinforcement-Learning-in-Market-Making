"""Successor labels and post-regression Full scoring in remaining-payoff units."""
from __future__ import annotations
import numpy as np

def successor_labels(reward, next_mean, next_second):
    r,g,m=np.broadcast_arrays(np.asarray(reward,float),np.asarray(next_mean,float),np.asarray(next_second,float))
    if not all(np.isfinite(x).all() for x in (r,g,m)):raise ValueError('Nonfinite moments')
    return r+g, r*r+2*r*g+m

def full_from_fitted_moments(mean, second, risk):
    if risk<0:raise ValueError('Risk coefficient must be nonnegative')
    g,m=np.broadcast_arrays(np.asarray(mean,float),np.asarray(second,float))
    if not np.isfinite(g).all() or not np.isfinite(m).all():raise ValueError('Nonfinite predictions')
    return g-risk/2*(m-g*g)
