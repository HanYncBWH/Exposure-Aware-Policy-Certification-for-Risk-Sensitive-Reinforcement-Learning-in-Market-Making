# Architecture

## Runtime flow

1. A market configuration creates the exchange, background agents, latency model, and oracle.
2. The ABIDES kernel schedules wakeups and messages in nanosecond event time.
3. Trading agents submit, modify, and cancel orders through exchange messages.
4. The exchange applies price-time priority in the order book and emits accepted, cancelled, and executed messages.
5. The trading agent records policy submission separately from exchange acceptance, then appends accepted, fill, cancel, partial-cancel, and unfilled lifecycle records. Only executions carry maker/taker roles; native exchange events carry pre/post order-book hashes.
6. The market-making environment separates requested, projected, and executable actions; advances the kernel; then checks inventory, cashflow, role-exclusive costs, reward, and terminal accounting.
7. At the explicit evaluation horizon, the agent emits `terminal_expire` records for remaining local working quantities before terminal inventory accounting. This closes the evaluation lifecycle without pretending to send an exchange cancellation after the kernel has stopped.
8. The trace recorder links policy input/output when supplied, executable actions, exchange events, state hashes, accounting values, runtime, and run-level outcomes without reconstructing unavailable model state or tensor linkage.
9. Snapshot schemas capture mutable execution, order-book, agent, event-queue, random-state, and reward-prefix state for deterministic continuation.

## Package boundaries

- `abides_core` owns event time, kernel scheduling, messages, latency, and base agents.
- `abides_markets` owns orders, price levels, matching, exchange behavior, trading agents, market makers, oracles, and market configurations.
- `abides_gym` owns the Gym-facing simulation interfaces.
- `abides_fkmm` owns the two-sided market-making action map, quote projection, role-exclusive execution accounting, terminal accounting, model-neutral trace/export adapters, snapshot schemas, and transition cache.

Training algorithms remain outside the simulator boundary. Actor, critic, optimizer, replay, selector, and formal method objectives may be materialized only by an explicit experiment provider that owns those records.

Evaluation-unit identity includes the method, gamma, policy seed, policy signature, and horizon. Run identity additionally includes the scenario seed and episode index. Policies that return only a discrete action produce no tensor FK, tensor row, index, or shard; those artifacts require genuine model-side input and raw output tensors.

## Execution accounting

Execution records distinguish maker and taker liquidity roles. The environment tracks filled quantity and notional by role, transaction fees, maker rebates, net transaction cost, cash, inventory, and marked-to-market value. Exchange inventory changes only through actual fills; accounting inventory may additionally close through the explicit terminal accounting record.

Taker fees apply only to aggressive fill notional and maker rebates apply only to passive fill notional. An explicit terminal accounting step values residual inventory at the touch exactly once; it is an accounting closeout rather than another order-book match.

For the complete formulas, action provenance contract, event lifecycle, seed and ID rules, generic/SPERL output boundary, test scope, and paper-reporting constraints, see [ABIDES-FKMM 回測稽核、會計口徑與輸出邊界](BACKTEST_AUDIT_AND_OUTPUTS_ZH_TW.md).
