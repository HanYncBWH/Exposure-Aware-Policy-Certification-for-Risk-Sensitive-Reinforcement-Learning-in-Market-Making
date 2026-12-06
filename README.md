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

The core certification implementation is in `implementation/`. The MBT-Gym source, experiment configurations, and training, validation and test CSV records are in `source_data/market_packages/SPERL-mbt/`. These files retain the original experiment-package layout and bytes.

The complete experimental artifact also includes the event-driven simulation packages, trained policies, controlled comparison records and publication-figure scripts. The present repository contains the core implementation and MBT-Gym code and CSV records; the full artifact has not yet been imported.

## Citation

Han Yanc and Chi Seng Pun, *Exposure-Aware Policy Certification for Risk-Sensitive Reinforcement Learning in Market Making*.
