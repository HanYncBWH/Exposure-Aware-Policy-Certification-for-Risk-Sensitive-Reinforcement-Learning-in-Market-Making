# Risk-sensitive market-making research artifact

Research code for subgame-perfect equilibrium reinforcement learning (SPERL), the Verified Market Continuation Engine (VMCE), and exposure-aware certification of risk-sensitive policy revisions and stopping decisions.

## Repository layout

| Directory | Contents |
| --- | --- |
| `implementation/` | Risk objectives, corrected moment targets, paired comparisons, confidence certificates and economic attribution |
| `source_data/VMCE/` | Original VMCE engine, vendored ABIDES runtime, continuation machinery, tests, configuration, licenses and selected experimental records |
| `source_data/market_packages/SPERL-mbt/` | MBT-Gym market-making implementation and existing training/evaluation records |
| `analysis/` | Exposure, rare-loss, native finite-tree and on-demand heuristic-continuation experiment drivers |
| `results/` | Selected original protocols and numerical evidence |
| [`supplementary/`](supplementary/) | Supplementary research documents, including the [Extended-Results Supplement (PDF)](supplementary/extended_results.pdf) |

## Installation

The analysis environment in the supplied research artifact uses Python 3.13.5.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-native.txt
```

VMCE uses its bundled ABIDES runtime. Keep the legacy Python import namespace `abides_fkmm` for compatibility with the original experimental code and recorded artifacts. The public engine name is VMCE.

## Independent risk and native experiments

Run from the repository root:

```bash
python analysis/revision_mechanism.py
python analysis/revision_rare_events.py
python analysis/revision_native_tree.py --workers 4
python analysis/revision_backward_learning.py --workers 4
python analysis/comparison_revision.py --workers 4
python analysis/comparison_revision.py --ablation --workers 4
python analysis/native_bridge.py --repo source_data/VMCE --workers 4
python analysis/native_holdout.py --repo source_data/VMCE --workers 4
python analysis/streaming_native.py
```

The finite-tree generator constructs the explicit model banks from the native simulator. Backward learning and comparison drivers consume those banks. The experiment scripts write new outputs to their original results directories; use a separate checkout to preserve archived observations.

VMCE tests are under `source_data/VMCE/tests/`. See the engine README for its installation and test instructions.

## Data and code availability

This repository includes selected experiment protocols, summary results, continuation-replay and fault-injection evidence, and confirmatory and shuffled-target comparison records. The original research package contains additional full rollout logs, raw simulation data, saved actors, figure drivers and independent audits that are not all published here. In particular, the archived saved-actor stage-118 and stage-112 numerical summaries alone are not a complete runnable reproduction of those studies.

The manuscript and LaTeX sources are not distributed in this repository. Original numerical evidence is retained without recalculation or relabeling; legacy identifiers in data may describe the original implementation.

## Review artifact

An anonymized research artifact for double-anonymous peer review.
