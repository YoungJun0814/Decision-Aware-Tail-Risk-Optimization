# Phase 19 Methodology Sources

This note records external methods/resources considered during the overnight Phase 19 work. It is meant to preserve context for later thesis writing and code review.

## Portfolio Analytics And Backtest Tooling

- QuantStats: https://github.com/ranaroussi/quantstats
  - Useful for independent return-series analytics, drawdown tables, Sharpe/Sortino-style checks, and report generation.
  - Important caveat from the project documentation: QuantStats analyzes period return series rather than discrete trade entries/exits. This matches our monthly return-series evaluation, but trade-level claims should remain separate.

- vectorbt: https://github.com/polakowo/vectorbt
  - Useful reference for fast vectorized backtesting, large parameter sweeps, portfolio drawdown/performance analytics, and QuantStats integration.
  - Current Phase 19 code keeps the existing custom simulator because we need PIT regime alignment, monthly-plus-intramonth execution semantics, and realized average executed weights. vectorbt is better treated as an independent validation/reporting candidate rather than a drop-in replacement.

## Sharpe Uncertainty And Selection Bias

- Bailey and Lopez de Prado, "The Sharpe Ratio Efficient Frontier": https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1821643
  - Motivation: report a probabilistic Sharpe check that accounts for finite track record length and non-normality.
  - Phase 19 action: added `psr_sharpe_gt_0` and `psr_sharpe_gt_1` to `scripts/run_phase19_structural_v2_search.py`.

- Bailey and Lopez de Prado, "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality": https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
  - Motivation: same-OOS model search inflates the apparent best Sharpe. DSR or a related multiple-testing correction should be discussed before making final thesis claims.
  - Phase 19 action: the current docs explicitly label the V2 search as a structural same-OOS hypothesis search, not an unbiased final estimate.

## Current Implementation Choice

- The overnight run does not replace the simulator with external libraries.
- The immediate improvement is structural: remove/neutralize the harmful SRB layer, add inflation-crisis specialist routing, and add a slower stop-loss re-entry guard.
- The current validation stack is:
  - full-sample triple target
  - 20 bps transaction-cost stress
  - 2022-2023 inflation-tightening subperiod
  - circular block bootstrap
  - PSR P(SR > 1) and P(SR > 0)
  - fresh upstream R6/R7 regeneration on RunPod
