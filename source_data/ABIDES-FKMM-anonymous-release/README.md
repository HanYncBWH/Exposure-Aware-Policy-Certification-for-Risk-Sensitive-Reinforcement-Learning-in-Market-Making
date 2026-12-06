# ABIDES-FKMM

ABIDES-FKMM combines the ABIDES discrete-event market simulator with a two-sided market-making environment, execution-state snapshots, and deterministic transition caching.

## Layout

- `src/abides_fkmm/`: FKMM market-making environment and runtime state helpers.
- `vendor/abides-core/`: discrete-event kernel, messages, latency model, and agent base classes.
- `vendor/abides-markets/`: exchange, order book, orders, market agents, oracles, and market configurations.
- `vendor/abides-gym/`: Gym environment interfaces used by the market-making environment.
- `requirements/`: runtime dependency pins.
- `licenses/`: upstream ABIDES licenses.
- `docs/`: architecture and upstream runtime documentation.
- `integrity/`: file-level SHA-256 manifest.

## Installation

Use Python 3.9 or newer.

```powershell
python -m pip install -r requirements/runtime.txt
python -m pip install -e .
```

## Core environment

The public environment is `abides_fkmm.MarketMakingEnvironment`. It exposes nine discrete quote actions, ABIDES exchange execution, inventory and marked-to-market reward state, maker/taker fill roles, transaction fees, maker rebates, and order-flow audit fields.

The default ABIDES market configuration is `rmsc04`. Configuration values are supplied through the environment constructor, including timestep duration, order size, inventory limit, tick size, transaction fee, maker rebate, quote participation, and cancellation cadence.

## Backtest auditing and output boundaries

The model-neutral trace path records the policy decision, action projection, executable ABIDES action, append-only order lifecycle events, role-exclusive transaction costs, terminal accounting, and linked run artifacts. Model training state and method-specific objectives are accepted only from an explicit experiment provider; they are not inferred from exchange data.

Use `CallablePolicyAdapter` for analytic, fixed, heuristic, or other discrete policies, and `SperlPolicyAdapter` when the policy supplies the three SPERL actor outputs. `TraceRunner` executes the policy without issuing training updates, while `ArtifactExporter` writes the full path, action distribution, maker/taker fills, terminal outcome, runtime, and manifests to an explicit absolute output directory. Tensor FK, index, and shard output exist only when the policy supplies genuine actor input and raw output tensors; a discrete action alone never fabricates them. It does not create best-trade or worst-trade rankings.

The package-level ownership map remains in [Architecture](docs/ARCHITECTURE.md).

## Integrity

`integrity/file_manifest.csv` records the relative path, byte length, and SHA-256 digest of each packaged file other than the manifest itself.

## Systems benchmark

The policy-neutral infrastructure benchmarks, raw-ABIDES adapter comparison, continuation-query performance results, ledger overhead measurements, utility demonstration, multi-seed robustness, scaling, portable-snapshot, and non-degenerate market experiments are in [`experiment_benchmark/`](experiment_benchmark/README.md). Use `python experiment_benchmark/run_all.py --force` for the original suite and `python experiment_benchmark/run_systems_analysis.py --force` for the systems analysis suite.

## Research artifact

The paper-facing experiment index is in
[`EXPERIMENT_PACKAGE_INDEX.md`](EXPERIMENT_PACKAGE_INDEX.md). It links the
frozen action contract, paired continuation datasets, iterative-learning
records, held-out policy evaluation, economic attribution, systems timing,
fault injection, and fresh-process validation. Generated provenance uses
repository-relative paths or stable placeholders; contributor home
directories, account identifiers, and commit identities are not part of the
artifact.

The fresh environment-guided online-policy package is available at
[`experiment_trading_analysis/package/08_environment_guided_online_policy/`](experiment_trading_analysis/package/08_environment_guided_online_policy/README.md).
It includes the locked confirmatory evaluation, full fresh attribution ledger,
matched shuffled-target falsification, planner-seed robustness, and the
non-significant compact-policy result.
