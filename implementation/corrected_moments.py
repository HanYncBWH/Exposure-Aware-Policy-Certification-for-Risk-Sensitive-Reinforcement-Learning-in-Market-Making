"""Correct remaining-payoff moments; all inputs share one frozen suffix."""
from __future__ import annotations
import numpy as np

def remaining_targets(reward,next_mean,next_second):
    r,g,s=np.broadcast_arrays(np.asarray(reward,float),np.asarray(next_mean,float),np.asarray(next_second,float))
    if not (np.isfinite(r).all() and np.isfinite(g).all() and np.isfinite(s).all()):raise ValueError('Nonfinite target')
    return r+g, r*r+2*r*g+s

def full_from_moments(mean,second,risk):
    if risk<0:raise ValueError('Risk must be nonnegative')
    return np.asarray(mean)-risk/2*(np.asarray(second)-np.asarray(mean)**2)

def same_head_adjusted_target(next_full,current_F,next_F,current_G,next_G, cash_increment=0.):
    """Remaining-Q target; unlike the printed legacy recurrence, uses Full next Q."""
    return cash_increment+next_full-(next_F-current_F)-(next_G-current_G)
