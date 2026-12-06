# Exposure-Aware Policy Certification for Risk-Sensitive Reinforcement Learning in Market Making

Han Yanc · Chi Seng Pun

Research software for subgame-perfect equilibrium reinforcement learning (SPERL), exposure-aware certification of policy revisions and stopping decisions, and executable market-making evaluation.

## Core implementation

| Module | Function |
| --- | --- |
| `implementation/corrected_moments.py` | Remaining-payoff moment targets and complete risk values |
| `implementation/remaining_moment_targets.py` | Successor labels and post-regression mean–variance scoring |
| `implementation/risk_revision.py` | Paired risk contrasts, estimators and revision rules |
| `implementation/comparison_certificates.py` | Simultaneous comparison intervals and residual certificates |
| `implementation/certificate_budget.py` | Cost-aware interpretation of revision and stopping bounds |
| `implementation/verified_risk.py` | Economic-component attribution and risk-value checks |

## Installation

Use Python 3.13.5 for the statistical implementation.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Experimental artifact

The current commit contains the core implementation and dependency specifications. The complete simulation environments, trained policies, experimental records and figure-generation scripts are supplied in the full research artifact.

## Citation

Han Yanc and Chi Seng Pun, *Exposure-Aware Policy Certification for Risk-Sensitive Reinforcement Learning in Market Making*.
