"""Deterministic cost interpretation of an existing simultaneous certificate.

The input C is a feasible, closed matrix with C[a,b] >= Q[a] - Q[b].
Charges are expressed in the objective's units, after any declared payoff
transformation. Costs already included in the payoff must not be added again.
This postprocessing preserves the input confidence event. It does not supply
an additional statistical bound or an optimal global sampling policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BudgetDecision:
    action_index: int
    lower_net_gain: float
    net_residual: float
    precision_certified: bool
    economic_stop: bool
    status: str


def price_certificate(upper_closure, *, reference=0, charges=None,
                      tolerance=0., next_block_cost=None) -> BudgetDecision:
    """Price actions and the next sampling block under a fixed local contract.

    An economic stop with residual above tolerance is explicitly unresolved.
    ``next_block_cost`` is an incremental deterministic charge, not sunk cost.
    Feasibility and closure of the input matrix are caller preconditions.
    """
    upper = np.asarray(upper_closure, dtype=float)
    if upper.ndim != 2 or upper.shape[0] == 0 or upper.shape[0] != upper.shape[1]:
        raise ValueError('Expected a nonempty square upper-bound matrix')
    n = len(upper)
    if np.isnan(upper).any() or np.isneginf(upper).any():
        raise ValueError('Bounds may be finite or positive infinity')
    if not np.allclose(np.diag(upper), 0., atol=1e-12, rtol=0.):
        raise ValueError('Closed bounds must have zero diagonal')
    if not isinstance(reference, (int, np.integer)) or not 0 <= reference < n:
        raise ValueError('Invalid reference index')
    fees = np.zeros(n) if charges is None else np.asarray(charges, dtype=float)
    if fees.shape != (n,) or not np.isfinite(fees).all() or (fees < 0).any():
        raise ValueError('Charges must be finite and nonnegative')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Tolerance must be finite and nonnegative')
    if next_block_cost is not None and (
            not np.isfinite(next_block_cost) or next_block_cost < 0):
        raise ValueError('Next-block cost must be finite and nonnegative')

    net = upper - fees[:, None] + fees[None, :]
    lower = -net[reference, :]
    candidate = int(np.argmax(lower))
    chosen = candidate if lower[candidate] > 0. else int(reference)
    residual = float(max(0., np.max(net[:, chosen])))
    precise = bool(residual <= tolerance)
    economic = bool(next_block_cost is not None and residual <= next_block_cost)
    status = ('precision_certified' if precise else
              'cost_limited_unresolved' if economic else 'continue')
    return BudgetDecision(chosen, float(lower[chosen]), residual,
                          precise, economic, status)
