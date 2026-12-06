# Verified Market Continuation Engine (VMCE)

VMCE combines the ABIDES discrete-event market simulator with executable two-sided market making, accounting, execution-state snapshots, deterministic transition caching, and verified paired future continuations.

## Layout

- `src/abides_fkmm/`: native market-making environment and state helpers (the original Python import namespace is retained for compatibility).
- `model/`: continuation service, checkpoint restoration, market configuration and replay.
- `ai_rl_continuation/`: paired branching, policies, value estimates, attribution and control.
- `vendor/`: bundled ABIDES core, markets and Gym interfaces.
- `requirements/`, `licenses/`, `docs/`, `tests/`, `tools/`: dependencies, upstream licenses, architecture, validation and engineering tools.
- `experiment_benchmark/results/` and `experiment_trading_analysis/package/`: selected original experimental records.

## Installation and tests

For the integrated paper experiments, use the repository-root `requirements-native.txt`. The engine also retains its original standalone runtime requirements.

```bash
python -m pip install -r requirements/runtime.txt
python -m pip install -e .
python -m pytest tests -q
```

The public environment class remains `abides_fkmm.MarketMakingEnvironment`. It exposes nine discrete actions, ABIDES exchange execution, inventory and marked-to-market reward state, maker/taker fills, fees and rebates. The continuation service restores execution checkpoints and checks replay equivalence; the native order lifecycle and economic ledger preserve the action-to-outcome link.

The default market configuration is `rmsc04`. The configuration determines timestep duration, order size, inventory limit, tick size, transaction fees, maker rebates, quote participation and cancellation cadence.

## Experimental evidence

The selected benchmark and trading-analysis records retain original field values and historical identifiers. They include mechanism-preservation checks, paired continuation dataset summaries, corrupted-checkpoint faults, systems timing and confirmatory versus shuffled-target controls. Full raw traces and the original standalone benchmark runners are not part of this selected publication.

For the integrated finite-tree experiment, see `analysis/revision_native_tree.py` in the repository root. Exposure and rare-loss controls are independently executable using the root analysis scripts.

See [Architecture](docs/ARCHITECTURE.md) and [experiment index](EXPERIMENT_PACKAGE_INDEX.md).
