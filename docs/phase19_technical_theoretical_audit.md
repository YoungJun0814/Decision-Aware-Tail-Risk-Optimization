# Phase 19 Technical And Theoretical Audit

This audit records issues found while preparing the overnight fresh end-to-end validation.

## Current Status

- Fresh RunPod upstream regeneration completed from scratch after the PIT warm-up fix.
- Current fresh-v2 upstream log: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_fresh_upstream_overnight_v2.nohup.log`
- Current fresh-v2 continuation queue log: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_overnight_fresh_queue_v2.nohup.log`
- Fresh overlay quick result: Sharpe 1.077, annual return 10.45%, MDD -10.60%, triple false.
- Fresh overlay seed plus policy cash gate result: Sharpe 1.084, annual return 10.41%, MDD -9.81%, triple true at 10 bps.
- Active refinement run: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_cashgate_refine_fresh_overlay_seed_v1.nohup.log`

## Fixed Issues

### 1. CLI option mismatch

- Issue: `scripts/run_phase17_step1_pit_safe.sh` used `--scaler_type expanding`.
- Actual CLI: `run_walkforward.py` defines `--scaler-type`.
- Impact: fresh upstream could not start.
- Fix: R6 and R7 commands now use `--scaler-type expanding`.

### 2. PIT regime warm-up future backfill

- Issue: `run_walkforward.py` used `regime_aligned.ffill().bfill()` for missing 4-state PIT regime rows.
- Intended PIT policy: early pre-evaluation rows in `regime_4state_pit.csv` remain NaN and should be neutral-filled downstream.
- Risk: early training rows could receive future regime states through `bfill()`.
- Fix: use `ffill()` for available past rows and neutral-fill remaining initial gaps with 25% per state.
- Confirmation: fresh-v2 RunPod log prints `8 missing dates, forward-filling then neutral-filling initial gaps`.

### 3. Single-family winner audit export

- Issue: when a single-family V2 record won, `config_json` stored only that component, so trade-cost sensitivity and component ablation could be empty or incomplete.
- Fix: benchmark outputs now carry `resolved_config_json`, allowing downstream audits to reconstruct the full overlay config.

## Backpropagation Status

- Backpropagation is present in `src/trainer.py`.
- The main training loop performs:
  - `optimizer.zero_grad()`
  - model forward pass
  - loss calculation
  - optional E2E regime KL loss
  - `loss.backward()`
  - gradient clipping
  - `optimizer.step()`
- The Phase 2 trainer path also performs `loss.backward()` and `optimizer.step()`.
- The optional PathMDD mechanism is not a direct differentiable path-level backward pass in the current implementation. It measures detached epoch-level path MDD and adaptively adjusts `lambda_dd` for later epochs.
- Thesis-safe wording: call it an adaptive path-MDD penalty/controller, not a fully differentiable path-MDD backpropagation objective unless implemented separately.

## Timing And Look-Ahead Audit

- Walk-forward folds use expanding train windows and non-overlapping test windows from 2016-07-31 through 2025-12-31.
- Per-fold feature scaling is fitted only on the actual training split before validation/test transformation.
- Macro regime features are off in the current fresh run because `FRED_API_KEY` is not configured, so no FRED macro look-ahead path is active.
- Overlay regime rows are shifted by one month via `shift_regime_to_decision_time()` and neutral-filled for missing rows.
- Intramonth stop-loss logic uses daily returns within the evaluated month to simulate execution. Reported weights are realized average executed weights, not pre-stop target weights.

## Remaining Thesis Risks

- Same-OOS structural search can still overfit. The current structural V2 result should be described as a candidate selected on the OOS evaluation sample, not an unbiased final estimate.
- Bootstrap and PSR diagnostics reduce but do not eliminate selection-bias risk.
- Fresh-v2 validation now shows that the triple target can survive a true end-to-end rerun at 10 bps after adding the policy cash gate, but the result is thin.
- The 20 bps transaction-cost stress still fails for the current cash-gate winner: Sharpe 1.021, return 9.83%, MDD -10.15%.
- Bootstrap triple success remains weak at about 24.6%, so this is a candidate, not a statistically secure final result.
- QuantStats/vectorbt can be useful for independent reporting checks, but the custom simulator remains necessary because of PIT regime timing and realized intramonth execution semantics.

## Policy Cash-Gate Theoretical Check

- The policy cash gate is causal: it uses only prior R6/R7 trailing losses, prior realized volatility, and decision-time PIT regime probabilities.
- It is not a post-hoc return overlay. It changes monthly target weights before daily intramonth stop-loss simulation and therefore flows through transaction costs, realized average weights, and end-of-month drift.
- The gate is economically interpretable as a crash-risk governor: when both upstream sleeves recently lost money and regime/vol stress is elevated, it caps risky exposure and raises the BIL floor.
- The current best gate activates defense in about 8.77% of months and caution in about 0.88% of months, so it is sparse rather than permanently de-risked.
- The `no_policy` ablation fails MDD at -10.60%, while the full policy candidate reaches -9.81% MDD. This supports the claim that the gate addresses the diagnosed multi-asset stress failure mode.
- Thesis wording should avoid saying the cash gate is independently validated. It is a selected structural candidate and still needs cost-stress, subperiod, bootstrap, PSR, and ideally a preregistered holdout or nested-selection discussion.
