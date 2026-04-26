# Phase 19 Technical And Theoretical Audit

This audit records issues found while preparing the overnight fresh end-to-end validation.

## Current Status

- Fresh RunPod upstream regeneration completed from scratch after the PIT warm-up fix.
- Current fresh-v2 upstream log: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_fresh_upstream_overnight_v2.nohup.log`
- Current fresh-v2 continuation queue log: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_overnight_fresh_queue_v2.nohup.log`
- Fresh overlay quick result: Sharpe 1.077, annual return 10.45%, MDD -10.60%, triple false.
- Fresh overlay seed plus policy cash gate result: Sharpe 1.084, annual return 10.41%, MDD -9.81%, triple true at 10 bps.
- Broad cash-gate refinement result: Sharpe 1.125, annual return 11.08%, MDD -9.74%, triple true at 10 bps; 20 bps stress missed MDD by about 6 bps.
- Micro cash-gate result: Sharpe 1.113, annual return 10.79%, MDD -9.64%, triple true at 10 bps.
- Micro cash-gate 20 bps stress result: Sharpe 1.058, annual return 10.28%, MDD -9.76%, triple true.
- Full audit output: `results_runpod/phase19_cashgate_micro_audit_v1`
- Latest growth-floor full audit output: `results_runpod/phase19_growth_floor_audit_v1`
- Latest audited candidate: `PHASE19_STRUCT_02_srb_off`, Sharpe 1.143, annual return 11.16%, MDD -9.57%, 20 bps stress triple true.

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

### Latent optional-feature bfill risk

- Additional `ffill().bfill()` patterns remain in optional feature paths such as VIX term structure, yield-curve features, and macro/VIX alignment inside the data loader.
- The current fresh Phase 19 run uses `--no_nfci`, PIT HMM regimes, R6 E2E, and R7 EA-MIDAS. The FRED macro path is inactive because `FRED_API_KEY` is not configured.
- These bfill paths are therefore not the primary driver of the current micro cash-gate result, but they should be hardened before enabling those optional features in a thesis-final run.
- Recommended hardening policy: replace future backfill with forward fill plus explicit neutral initial fill, median initial fill based only on the training window, or a documented missingness indicator.

## Remaining Thesis Risks

- Same-OOS structural search can still overfit. The current structural V2 result should be described as a candidate selected on the OOS evaluation sample, not an unbiased final estimate.
- Bootstrap and PSR diagnostics reduce but do not eliminate selection-bias risk.
- Fresh-v2 validation now shows that the triple target can survive a true end-to-end rerun after adding the policy cash gate, and the micro cash-gate variant also survives 20 bps transaction-cost stress.
- The result is still a selected candidate, not a statistically secure final result.
- Bootstrap triple success for the latest audited growth-floor candidate is 29.6%, so the full-sample point estimate is materially better than the bootstrap robustness estimate.
- Inflation-tightening and post-2023 subperiods do not independently pass the full triple target, even though their MDD remains controlled.
- QuantStats/vectorbt can be useful for independent reporting checks, but the custom simulator remains necessary because of PIT regime timing and realized intramonth execution semantics.

## Policy Cash-Gate Theoretical Check

- The policy cash gate is causal: it uses only prior R6/R7 trailing losses, prior realized volatility, and decision-time PIT regime probabilities.
- It is not a post-hoc return overlay. It changes monthly target weights before daily intramonth stop-loss simulation and therefore flows through transaction costs, realized average weights, and end-of-month drift.
- The gate is economically interpretable as a crash-risk governor: when both upstream sleeves recently lost money and regime/vol stress is elevated, it caps risky exposure and raises the BIL floor.
- The latest micro gate activates defense in about 9.65% of months and holds about 4.15% average cash, so it is sparse rather than permanently de-risked.
- The latest `no_policy` ablation fails MDD at -10.87%, while the full micro candidate reaches -9.64% MDD. This supports the claim that the gate addresses the diagnosed multi-asset stress failure mode.
- The latest `no_stop` ablation fails MDD at -12.12%, so the cash gate should be framed as complementary to the intramonth stop layer, not as a replacement for it.
- Thesis wording should avoid saying the cash gate is independently validated. It is a selected structural candidate and still needs cost-stress, subperiod, bootstrap, PSR, and ideally a preregistered holdout or nested-selection discussion.

## Previous Audited Candidate

Previous micro cash-gate candidate:

- Label: `micro_lf0.018_sf0.08_r0.60_cf0.32_crisis_only_db005f095`
- Full sample: 2016-07-31 to 2025-12-31, 114 monthly observations.
- 10 bps: Sharpe 1.113302, annual return 10.7936%, MDD -9.6370%, triple true.
- 20 bps stress: Sharpe 1.058167, annual return 10.2812%, MDD -9.7619%, triple true.
- PSR P(SR > 1): 63.37%.
- Bootstrap triple success with 1000 six-month block samples: 27.9%.

Thesis-safe claim:

- A causally timed, non-leveraged, fresh-regenerated structural candidate can meet the stated full-sample triple target under 10 bps and 20 bps cost assumptions.
- The result should be presented with explicit selection-bias caveats, bootstrap uncertainty, and subperiod limitations.

## Latest Audited Candidate

Best current candidate:

- Label: `PHASE19_STRUCT_02_srb_off`.
- Source audit: `results_runpod/phase19_growth_floor_audit_v1`.
- Full sample: 2016-07-31 to 2025-12-31, 114 monthly observations.
- 10 bps: Sharpe 1.142937, annual return 11.1560%, MDD -9.5718%, triple true.
- 20 bps stress: Sharpe 1.081481, annual return 10.6268%, MDD -9.8854%, triple true.
- PSR P(SR > 1): 66.61%.
- Bootstrap triple success with 1000 six-month block samples: 29.6%.
- Independent CSV verification matches audit metadata for Sharpe, annual return, annual volatility, and MDD.
- Interpretation: this supersedes the previous micro cash-gate candidate on full-sample Sharpe, return, MDD, 20 bps stress margin, PSR, and bootstrap triple-success mean.

Updated thesis-safe claim:

- A causally timed, non-leveraged, fresh-regenerated structural candidate can meet the stated full-sample triple target under both 10 bps and 20 bps cost assumptions.
- The latest candidate has improved full-sample margins, but still should be presented with explicit selection-bias caveats, bootstrap uncertainty, and subperiod limitations.

## Independent Verification Status

- Added `scripts/verify_phase19_candidate_independent.py` to recompute metrics directly from saved trace CSVs without importing the overlay/search implementation.
- RunPod output: `results_runpod/phase19_cashgate_micro_audit_v1/independent_verification`.
- Independent recomputation matches audit metadata for Sharpe, annual return, annual volatility, and MDD within `1e-10`.
- Recomputed 10 bps metrics: Sharpe 1.113302, arithmetic annual return 10.7936%, geometric CAGR 10.8356%, annual vol 9.6951%, MDD -9.6370%.
- Trace checks pass: weight sums have zero max error at displayed precision, minimum weight is 0, maximum gross exposure is 1, monthly return diagnostics match the returns trace, and average BIL weight is 4.1450%.
- This is an implementation-confidence check only. It verifies saved-trace consistency, not unbiased model selection.
- Latest growth-floor audit verification output: `results_runpod/phase19_growth_floor_audit_v1/independent_verification`.
- Latest independent recomputation: Sharpe 1.142937, arithmetic annual return 11.1560%, geometric CAGR 11.2277%, annual vol 9.7609%, MDD -9.5718%.
- Latest trace checks pass: weight sums have zero max error at displayed precision, minimum weight is 0, maximum gross exposure is 1, monthly return diagnostics match the returns trace, and average BIL weight is 4.1511%.

## Temporal Selection Audit Status

- Added `scripts/validate_phase19_temporal_selection.py` to replay the top 36 micro cash-gate configs under 10 bps and 20 bps costs.
- RunPod output: `results_runpod/phase19_temporal_selection_audit_v1`.
- All 36 candidates pass the full-sample triple target at both 10 bps and 20 bps.
- All 36 candidates pass the pre-2024 segment at both 10 bps and 20 bps.
- No candidate passes the standalone 2024-2025 or 2022-2023 inflation subperiod triple target at either cost level.
- The misses are mainly return-target misses, not uncontrolled drawdown failures. Example 10 bps pre-2024 selected candidate: 2024-2025 Sharpe 1.136, return 7.98%, MDD -6.66%.
- Thesis-safe implication: claim full-sample triple-target achievement with subperiod limitations, not regime-invariant or every-subperiod triple-target achievement.

## Recovery Growth-Floor Experiment Status

- Added an optional `growth_floor` mechanism to `simulate_overlay_v2_strategy`; configs without `growth_floor` are backward-compatible.
- The floor is causal: it uses trailing R6/R7 returns, decision-time PIT regime probabilities, previous drawdown, previous realized volatility, similarity, and current policy state.
- Default experiment setting requires policy state `benign`, so the floor does not override the cash gate during caution/defense months.
- RunPod output: `results_runpod/phase19_growth_floor_search_v1`.
- Best growth-floor candidate: `gf_m0.24_sf0.015_sc0.060_tc0.45_both`.
- Best growth-floor full-sample 10 bps metrics: Sharpe 1.121, return 10.82%, MDD -9.64%, triple true.
- Best growth-floor 20 bps stress metrics: Sharpe 1.065, return 10.30%, MDD -9.76%, triple true.
- Best growth-floor 2024-2025 metrics: Sharpe 1.181, return 8.00%, MDD -6.16%, triple false.
- Interpretation: mild causal re-risking improves full-sample metrics and slightly improves post-2023 return, but it does not remove the standalone subperiod return limitation.

## Recovery Growth-Floor Full Audit Status

- Full audit output: `results_runpod/phase19_growth_floor_audit_v1`.
- Best audited candidate: `PHASE19_STRUCT_02_srb_off`.
- 10 bps: Sharpe 1.142937, return 11.1560%, MDD -9.5718%, triple true.
- 20 bps: Sharpe 1.081481, return 10.6268%, MDD -9.8854%, triple true.
- Bootstrap triple success: 29.6%.
- Subperiod limitations remain: pre-COVID misses return by about 4 bps, inflation-tightening misses Sharpe, and post-2023 misses return despite strong MDD control.
- Ablation confirms that policy gate, intramonth stop, and S3 conviction scaling are still essential; removing the growth floor only slightly lowers Sharpe/return.

## Canonical Daily-Cache Correction

Issue found:

- The intramonth stop simulator uses daily returns, and `build_context()` previously read or generated those returns from each experiment's `out_dir/cache/daily_returns.csv`.
- The older `phase19_growth_floor_audit_v1` cache differed materially from the current canonical cache, with max absolute daily-return difference 0.044537, mainly in TIP around March 2020.
- Because stop-loss transitions depend on intramonth daily paths, the same monthly overlay config can produce different realized returns when the daily cache differs.
- The older `PHASE19_STRUCT_02_srb_off` result is therefore superseded as the thesis-current best even though its saved trace is internally consistent.

Fix implemented:

- `scripts/run_phase18_paper_safe_ablation.py` now supports `PHASE_DAILY_RETURNS_PATH`.
- Phase 18/19 entry points now support `--daily-returns-path`.
- When a canonical cache is supplied, stale `out_dir` daily caches are ignored and overwritten with the canonical numeric data.
- `scripts/validate_phase19_temporal_selection.py` now skips non-replayable reference rows and prefers `resolved_config_json`.

Canonical cache:

- Path: `results_runpod/phase19_canonical_daily_cache_v1/daily_returns.csv`.
- Source: current yfinance auto-adjusted daily returns generated by the Phase 19 growth-floor search family.
- SHA256 of canonical source file: `d7130b142c4899375f04ed282cbe5def08542775105df0c53f697159b6c07594`.
- Numeric equality check between canonical source and copied audit cache: max absolute difference 0.0.

Canonical current best:

- Output: `results_runpod/phase19_growth_floor_audit_canonical_v1`.
- Label: `PHASE19_STRUCT_05_srb_soft_110_065`.
- Config hash: `ffbc6bcad7cbafcb99a2f9a5eaa2ce1b`.
- 10 bps: Sharpe 1.127266, return 10.8981%, MDD -9.6120%, triple true.
- 20 bps: Sharpe 1.068747, return 10.3653%, MDD -9.8175%, triple true.
- PSR P(SR > 1): 64.92%.
- Bootstrap triple success: 28.6%.
- Independent CSV-level verification: Sharpe 1.127266, arithmetic annual return 10.8981%, CAGR 10.9534%, vol 9.6677%, MDD -9.6120%, triple pass true.

Updated thesis-safe claim:

- A causally timed, non-leveraged, fresh-regenerated structural candidate meets the full-sample triple target under canonical daily data at both 10 bps and 20 bps cost assumptions.
- The claim must be tied to the canonical cache path/hash and the saved trace output.
- The result remains selected on the same OOS span; it is not an unbiased final estimate.
- Standalone 2022-2023 and 2024-2025 triple-target claims are not supported.

Canonical temporal-selection status:

- Output: `results_runpod/phase19_temporal_selection_canonical_v2`.
- Replayable candidates: 31.
- Full 10 bps triples: 13 of 31.
- Full 20 bps triples: 4 of 31.
- Pre-2024 triples: 13 of 31 at 10 bps and 4 of 31 at 20 bps.
- 2024-2025 standalone triples: 0 at both 10 bps and 20 bps.
- 2022-2023 inflation standalone triples: 0 at both 10 bps and 20 bps.
- The limitation is primarily insufficient return/Sharpe in short subperiods, not uncontrolled drawdown.

## Aggressive Growth-Floor Canonical Audit

Purpose:

- Test whether the canonical candidate can participate more in 2024-2025 recoveries without losing the full-sample 10 bps and 20 bps triple target.
- This is a structural sensitivity experiment, not a broad hyperparameter optimization pass.

Search result:

- Output: `results_runpod/phase19_growth_floor_aggressive_canonical_v1`.
- Candidates: 193.
- Full 10 bps triples: 193 of 193.
- Full 20 bps triples: 174 of 193.
- 2024-2025 standalone triples: 0 of 193.
- Best search label: `gf_aggressive_m0.52_min0.05_sf0.020_sc0.035_tc0.65_either`.
- 10 bps: Sharpe 1.131, return 10.84%, MDD -9.61%, triple true.
- 20 bps: Sharpe 1.071, return 10.30%, MDD -9.68%, triple true.
- 2024-2025: Sharpe 1.367, return 8.40%, MDD -4.30%, triple false.

Full audit result:

- Output: `results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1`.
- Best audited label: `PHASE19_STRUCT_01_phase19_seed_config`.
- Config hash: `1101f622a535bd9ff52611ea41ec4f19`.
- 10 bps: Sharpe 1.131432, return 10.8409%, MDD -9.6120%, triple true.
- 20 bps: Sharpe 1.070788, return 10.2961%, MDD -9.6850%, triple true.
- PSR P(SR > 1): 65.32%.
- Bootstrap triple success: 31.2%.
- Independent CSV-level verification: Sharpe 1.131432, arithmetic return 10.8409%, CAGR 10.8992%, vol 9.5816%, MDD -9.6120%, triple pass true.

Updated current-best decision:

- Use `PHASE19_STRUCT_01_phase19_seed_config` from `phase19_growth_floor_aggressive_audit_canonical_v1` as the latest current best.
- Compared with `PHASE19_STRUCT_05_srb_soft_110_065`, it gives up about 0.057 percentage points of annual return at 10 bps, but improves Sharpe, 20 bps MDD, bootstrap triple-success mean, positive month rate, and post-2023 return/drawdown.
- This is a reasonable thesis candidate because it is more robust to the specific post-2023 weakness while preserving the full-sample triple target.

Aggressive temporal-selection status:

- Output: `results_runpod/phase19_temporal_selection_aggressive_canonical_v1`.
- Replayable candidates: 31.
- Full 10 bps triples: 11 of 31.
- Full 20 bps triples: 5 of 31.
- 2024-2025 standalone triples: 0 at both 10 bps and 20 bps.
- 2022-2023 inflation standalone triples: 1 at 10 bps and 0 at 20 bps.
- Holdout return improved to about 8.35%-8.40%, but the 10% standalone annual-return target remains unmet.

Theoretical interpretation:

- The aggressive floor behaves as a causal recovery-participation constraint: it raises the minimum growth budget only when trailing sleeve evidence and PIT regime stress are benign.
- It does not override policy defense months because `require_policy_benign=True`.
- It improves recovery participation without leverage, but cannot fully solve short-window return targets. This supports framing the current result as full-sample triple-target achievement with transparent regime/subperiod limitations.

External-method triage:

- QuantStats remains useful for independent tear sheets, but it should consume saved return traces rather than replace the custom simulator because our simulator has PIT regime timing and stateful intramonth execution.
- vectorbt is useful as a reference for vectorized backtesting and reporting, but direct replacement is risky because the current model uses monthly decisions plus daily stop-state transitions.
- skfolio is relevant for future validation because it exposes walk-forward, combinatorial purged CV, portfolio risk measures, and scikit-learn-compatible model-selection tools.
- Riskfolio-Lib is relevant for future allocation baselines because it includes CVaR/CDaR/drawdown risk measures, HRP/HERC/NCO, and turnover constraints.
- Deflated Sharpe Ratio / Probabilistic Sharpe Ratio literature is directly relevant to selection-bias reporting; current PSR is reported, while DSR/PBO remain recommended next diagnostics if the search space expands.
