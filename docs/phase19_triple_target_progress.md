# Phase 19 Triple-Target Progress Log

## Objective

- Target: Sharpe >= 1.0, annual return >= 10%, MDD >= -10%.
- Style: structural pipeline improvements first; hyperparameter refinement only after the system is close.
- Thesis guardrail: every candidate must preserve PIT timing, realized execution accounting, and reproducible configuration export.

## RunPod Environment

- Pod: `costly_orange_coral`
- SSH: `ssh root@213.192.2.123 -p 40146 -i ~/.ssh/id_ed25519`
- GPU observed on 2026-04-25: NVIDIA GeForce RTX 3090, driver 580.126.20, 24 GB VRAM.
- Python observed on pod: 3.11.10.
- Note: `/workspace` was empty at first inspection, so the repo still needs to be staged to the pod before remote runs.

## 2026-04-25 Initial Audit

Current thesis-safe Phase 18 reference already reports a full-sample triple at 10 bps:

- Source: `results_runpod/phase18_nonleveraged_v2_thesis_safe_audited_final/best_overlay_v2_nonlev.json`
- Label: `UNIFIED_V2_NONLEV PIT`
- Sharpe: 1.016
- Annual return: 11.00%
- MDD: -9.31%
- Known weakness: bootstrap triple success was only 27.6%, 20 bps cost breaks triple, and subperiod stability remains mixed.

Pipeline risks noted before new work:

- Existing staged search selected primarily by triple flag, annual return, Sharpe, then MDD. That can favor brittle candidates with little headroom on one of the three constraints.
- Existing benchmark code already contained RMT crowding, cost-gated switching, and execution-friction logic, but the active V2 grid did not fully expose those structural controls.
- Local working tree already contained uncommitted structural changes around KDE scenario sampling, turnover caps, and group constraints in `run_walkforward.py`, `src/models.py`, `src/optimization.py`, and `src/trainer.py`; these were preserved and compiled.

## Structural Change V1

Implemented in `scripts/run_phase18_nonleveraged_v2_benchmark.py`:

- Added a robust staged-selection rule: triple candidates are ranked by normalized minimum target headroom before the secondary score. This prevents the search from blindly maximizing return while barely satisfying Sharpe or MDD.
- Added `target_margin_sharpe`, `target_margin_return_norm`, `target_margin_mdd_norm`, `target_min_margin`, and `robust_selection_score` to exported records.
- Wired previously available RMT/crowding and execution-aware controls into the active search:
  - cost-aware sleeve switching variants in `mix_v2`
  - `brake_v2` absolute risk brake variants with RMT crowding terms
  - stop-loss variants with cooldowns, transition fractions, turnover budgets, cost floors, and RMT-scaled re-entry
- Updated audit report output to state the selection rule and selected candidate margins.

## Local Tests

### Syntax / compile

Command:

```bash
python -m py_compile run_walkforward.py src/models.py src/optimization.py src/trainer.py src/loss.py scripts/run_phase18_nonleveraged_v2_benchmark.py
```

Result: passed.

### Local expanded quick attempt

Command:

```bash
python scripts/run_phase18_nonleveraged_v2_benchmark.py --quick --top-k 2 --save-top 8 --trade-cost-bps 10 --bootstrap-samples 200 --out-dir results_runpod/phase19_structural_rmt_costaware_quick_local_v1
```

Result: timed out locally after about 15 minutes. The local process was stopped. Interpretation: the expanded structural search is too heavy for local quick iteration and should be pushed to RunPod.

### Local smoke

Command:

```bash
python scripts/run_phase18_nonleveraged_v2_benchmark.py --quick --top-k 1 --save-top 6 --trade-cost-bps 10 --bootstrap-samples 80 --out-dir results_runpod/phase19_structural_rmt_costaware_smoke_local_v1
```

Result: passed in about 164 seconds.

Best smoke candidate:

- Family: `stop_v2`
- Sharpe: 1.064
- Annual return: 10.79%
- MDD: -9.21%
- Triple: true
- Normalized minimum target margin: 0.064
- Bootstrap triple success with 80 samples: 42.5%

Interpretation:

- The selected improvement was not the standalone RMT brake. The first useful effect came from execution-aware stop-loss re-entry: cooldown, transition fractions, turnover budget, cost floor, and RMT-scaled re-entry.
- This is a promising smoke result because it improves Sharpe versus the Phase 18 final reference while keeping return and MDD inside the triple target. It still needs a larger RunPod run and stronger bootstrap.

## Next Run

Completed below.

## 2026-04-25 RunPod Structural V1

RunPod command:

```bash
python scripts/run_phase18_nonleveraged_v2_benchmark.py --quick --top-k 2 --save-top 12 --trade-cost-bps 10 --bootstrap-samples 500 --out-dir results_runpod/phase19_structural_rmt_costaware_quick_runpod_v2
```

Result path:

- `results_runpod/phase19_structural_rmt_costaware_quick_runpod_v2`
- `logs/phase19_structural_rmt_costaware_quick_runpod_v2.log`

Run metadata:

- Mode: quick structural grid, staged `top_k=2`.
- Audited evaluations: 788.
- Trade cost: 10 bps.
- Bootstrap: 500 circular block samples, 6-month block size.
- Upstream PIT snapshot archived in the output directory with hashes.

Best candidate:

- Family: `stop_v2`
- Mechanism: execution-aware stateful stop-loss with cooldown, transition fractions, monthly turnover budget, cost floor, and RMT-scaled re-entry.
- Sharpe: 1.064
- Annual return: 10.79%
- MDD: -9.21%
- Triple: true
- Normalized minimum target margin: 0.064
- Robust selection score: 0.141

Comparison to the Phase 18 thesis-safe audited final:

- Phase 18 final: Sharpe 1.016, return 11.00%, MDD -9.31%, bootstrap triple success 27.6%, 20 bps cost broke the triple.
- Phase 19 Structural V1: Sharpe 1.064, return 10.79%, MDD -9.21%, bootstrap triple success 29.6%, 20 bps cost still triple.
- Interpretation: V1 improves Sharpe, drawdown headroom, and cost robustness, but gives up about 21 bps of annual return versus the Phase 18 final. It is a better structural starting point, not a final thesis-quality victory.

Cost sensitivity:

- 0 bps: Sharpe 1.114, return 11.30%, MDD -8.96%, triple true.
- 5 bps: Sharpe 1.095, return 11.09%, MDD -9.09%, triple true.
- 10 bps: Sharpe 1.064, return 10.79%, MDD -9.21%, triple true.
- 20 bps: Sharpe 1.013, return 10.30%, MDD -9.45%, triple true.

Bootstrap validation:

- Sharpe sample 1.064, 95% CI [0.581, 1.674].
- Annual return sample 10.79%, 95% CI [5.83%, 16.12%].
- MDD sample -9.21%, 95% CI [-17.05%, -7.73%].
- Triple success rate mean 29.6%.
- Interpretation: the full-sample triple is valid, but robustness is still weak. The bootstrap distribution still frequently violates one of the three targets, so this cannot be represented as statistically secure yet.

Subperiod stability:

- Full sample: triple true.
- Pre-COVID expansion: return 8.83%, triple false.
- COVID recovery: triple true.
- Inflation tightening: Sharpe 0.823, triple false.
- Post-2023 extension: triple true.
- Calendar 2025: triple true.
- Interpretation: the inflation-tightening Sharpe failure remains the key structural weakness.

Leave-one-layer-out ablation:

- `no_s1`: Sharpe 0.997, return 10.06%, MDD -10.69%, triple false.
- `no_stop`: Sharpe 1.023, return 10.60%, MDD -10.58%, triple false.
- `no_s3`: Sharpe 1.028, return 10.16%, MDD -9.33%, triple true.
- `no_mix`: Sharpe 1.066, return 10.78%, MDD -9.57%, triple true.
- `no_srb`: Sharpe 1.086, return 11.38%, MDD -9.33%, triple true.
- Interpretation: vol targeting and stop-loss execution are currently essential for drawdown control. SRB is suspect because removing it improved Sharpe and return while preserving the triple.

Technical audit notes:

- Fixed an audit/export bug discovered after the first RunPod run: when a single-family record won, `config_json` stored only the tested component, so trade-cost sensitivity and component ablation were exported as empty CSVs.
- Added resolved full overlay config export via `resolved_config_json`, so single-family winners are reproducible and can be audited with the same downstream tools as full-stack/unified winners.
- Confirmed that RMT standalone brake was not the selected improvement. `brake_v2` best failed MDD slightly at about -10.04%, so RMT crowding should remain a conditional input rather than a standalone brake for now.
- Confirmed that the selected stop-loss logic uses PIT regime data and realized average executed monthly weights; no future backfill is used.

## Next Structural Direction

- Investigate SRB replacement or SRB gating first, because `no_srb` improved Sharpe and return in the V1 ablation without breaking MDD.
- Target inflation-tightening Sharpe specifically, likely through an inflation/stagflation expert, carry-aware commodity/TIPS sleeve, or regime-specific defensive allocation rather than global hyperparameter tuning.
- Keep the robust target-margin selection rule. It correctly rejected higher-return but thinner-MDD-headroom stacks in favor of a candidate with better minimum target cushion.
- Add a stricter robustness gate for future searches: require full-sample triple, 20 bps triple, and improved inflation-tightening Sharpe before spending time on fine hyperparameter optimization.

## 2026-04-26 Overnight Fresh Revalidation And Structural V2

### Fresh upstream regeneration

RunPod fresh upstream regeneration was started from the uploaded repo bundle:

```bash
OUT_DIR=results_runpod/phase17/step1_phase19_fresh_overnight_v1 RUN_BATCH_SIZE=32 PYTHONUNBUFFERED=1 bash scripts/run_phase17_step1_pit_safe.sh
```

Technical execution bug found and fixed before the run could proceed:

- `scripts/run_phase17_step1_pit_safe.sh` used `--scaler_type expanding`.
- `run_walkforward.py` only defines `--scaler-type`.
- Both R6 and R7 fresh upstream commands now use `--scaler-type expanding`.

Observed fresh R6 status/result:

- R6 completed and R7 was running at the time of this note.
- Fresh R6 ensemble after vol targeting: Sharpe 0.898, annual return 4.53%, MDD -7.78%, triple false.
- This is expected because the upstream sleeve is not the final model; the Phase 19 overlay is responsible for the higher return/risk balance.

### Structural V2 search on current upstream snapshot

New runner:

```bash
python scripts/run_phase19_structural_v2_search.py --upstream-dir results_runpod/phase17/step1 --out-dir results_runpod/phase19_structural_v2_current_upstream_local_v1 --bootstrap-samples 300 --save-top 16
```

Best current-upstream structural candidate:

- Label: `PHASE19_STRUCT_15_srb_off_expert_slower_reentry`
- Mechanism: remove SRB, add inflation-crisis specialist routing, and slow re-entry after stop-loss transitions.
- Sharpe: 1.156
- Annual return: 12.08%
- MDD: -9.06%
- Triple: true
- 20 bps stress: Sharpe 1.113, annual return 11.64%, MDD -9.15%, triple true
- Inflation-tightening 2022-01-31 to 2023-12-31: Sharpe 1.144, annual return 15.69%, MDD -7.71%, triple true
- Probabilistic Sharpe Ratio P(SR > 1): 67.0%
- Probabilistic Sharpe Ratio P(SR > 0): 99.94%
- Bootstrap triple success mean with 300 samples: 39.0%

Interpretation:

- This is the strongest structural result so far on the existing upstream snapshot.
- The improvement is not a small hyperparameter effect: the main change is architectural, replacing the harmful SRB layer with an inflation/stress specialist and execution re-entry guard.
- PSR is encouraging but not decisive: P(SR > 1) around 67% still argues for conservative thesis wording and fresh-upstream confirmation.
- It is still not a final thesis claim until the same structure is validated on the fresh RunPod upstream outputs.

### RunPod continuation queue

Uploaded and syntax-checked:

- `scripts/run_phase19_structural_v2_search.py`
- `scripts/run_phase19_overnight_fresh_queue_runpod.sh`

The queue is running on RunPod and waiting for:

- `results_runpod/phase17/step1_phase19_fresh_overnight_v1/ExpA_R6_pit_shifted_returns.csv`
- `results_runpod/phase17/step1_phase19_fresh_overnight_v1/ExpA_R6_pit_shifted_weights.csv`
- `results_runpod/phase17/step1_phase19_fresh_overnight_v1/ExpA_R7_pit_shifted_returns.csv`
- `results_runpod/phase17/step1_phase19_fresh_overnight_v1/ExpA_R7_pit_shifted_weights.csv`
- `results_runpod/phase17/step1_phase19_fresh_overnight_v1/pit_shift_manifest.json`

After those files appear, it will automatically run:

```bash
PHASE17_STEP1_DIR=results_runpod/phase17/step1_phase19_fresh_overnight_v1 python scripts/run_phase18_nonleveraged_v2_benchmark.py --quick --top-k 2 --save-top 12 --trade-cost-bps 10 --bootstrap-samples 500 --out-dir results_runpod/phase19_fresh_upstream_overlay_quick_v1
python scripts/run_phase19_structural_v2_search.py --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 --out-dir results_runpod/phase19_structural_v2_fresh_upstream_v1 --trade-cost-bps 10 --cost-stress-bps 20 --bootstrap-samples 1000 --save-top 24
```

Queue log:

- `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_overnight_fresh_queue_v1.nohup.log`

The key next question is whether `PHASE19_STRUCT_15_srb_off_expert_slower_reentry` remains triple-target on the fresh R6/R7 upstream sleeves.

### PIT warm-up audit correction

A second technical audit issue was found after starting the first fresh regeneration:

- `data/processed/regime_4state_pit.csv` intentionally leaves early pre-evaluation rows as NaN.
- The PIT generator comment says downstream loaders should neutral-fill these rows and avoid future backfill.
- `run_walkforward.py` was instead doing `regime_aligned.ffill().bfill()` after reindexing.
- This could backfill early 2008-2009 training rows from later PIT regime estimates.
- The direct OOS test period starts in 2016, so this was mainly an early training warm-up contamination risk, but it is inconsistent with the thesis-safe PIT claim.

Fix:

- Changed the upstream model regime alignment to `ffill()` followed by neutral `{0.25, 0.25, 0.25, 0.25}` fill for remaining initial gaps.
- Stopped the first fresh RunPod regeneration.
- Removed the partial required upstream artifacts so the queue cannot proceed from invalid mixed outputs.
- Restarted fresh upstream from scratch.

Current fresh-v2 RunPod logs:

- Upstream regeneration: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_fresh_upstream_overnight_v2.nohup.log`
- Queue: `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_overnight_fresh_queue_v2.nohup.log`

Observed confirmation in the new log:

- `8 missing dates, forward-filling then neutral-filling initial gaps`

This v2 regeneration supersedes the earlier v1 fresh run.

### Fresh-v2 final overlay and structural results

The fresh-v2 upstream regeneration completed from scratch after the PIT neutral-fill fix.

Fresh upstream coverage:

- R6 months: 114
- R7 months: 114
- Evaluation span: 2016-07-31 to 2025-12-31
- Coverage validation: passed through 2025-12-31

Fresh overlay quick result:

- Best label: `V2_STACK_MIX {'mode': 'hard', 'high_threshold': 0.82, 'high_mix': 0.75, 'base_mix': 0.5, 'lookback': 3, 'tie_tol': 0.002}`
- Sharpe: 1.077
- Annual return: 10.45%
- MDD: -10.60%
- Triple: false
- Interpretation: fresh end-to-end rerun preserved Sharpe and return, but MDD missed by about 60 bps.

Fresh structural V2 using the previous Phase 19 structural seed:

- Best label: `PHASE19_STRUCT_01_phase19_seed_config`
- Sharpe: 1.061
- Annual return: 10.34%
- MDD: -12.06%
- Triple: false
- Interpretation: the current-upstream `srb_off_expert_slower_reentry` result did not generalize to fresh upstream. Its weakness is MDD, especially around the 2022 inflation-tightening drawdown.

Drawdown diagnosis:

- Fresh overlay/structural failures are no longer primarily a return problem.
- The core failure is the 2022-06 to 2022-09 episode, when SPY, ACWX, VNQ, DBC, TLT, TIP, GLD, and defensive equity sleeves all sold off together.
- In that environment, rotating from growth to bonds/gold/commodities was not sufficient. The strategy needed an explicit BIL/cash governor after observable stress.

### Fresh overlay seed plus policy cash gate

New structural candidate run:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_structural_v2_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_fresh_upstream_overlay_quick_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_structural_cashgate_fresh_overlay_seed_v1 \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --bootstrap-samples 500 \
  --save-top 24
```

Best fresh cash-gate candidate:

- Label: `PHASE19_STRUCT_16_policy_balanced_cash_gate`
- Mechanism: add a monthly policy cash gate to the fresh overlay winner. The gate uses only prior R6/R7 trailing losses plus PIT regime/realized-vol stress to impose risk caps and BIL cash floors in caution/defense states.
- Sharpe: 1.084
- Annual return: 10.41%
- MDD: -9.81%
- Triple: true at 10 bps
- 20 bps stress: Sharpe 1.021, annual return 9.83%, MDD -10.15%, triple false
- Inflation-tightening 2022-01-31 to 2023-12-31: Sharpe 0.701, annual return 8.21%, MDD -9.71%, triple false
- PSR P(SR > 1): 60.1%
- Bootstrap triple success mean with 500 block samples: 24.6%

Layer activity:

- Policy caution rate: 0.88%
- Policy defense rate: 8.77%
- Average policy cash floor: 2.28%
- Soft stop trigger rate: 22.81%
- Hard stop trigger rate: 11.40%
- Average total turnover cost at 10 bps: 0.0507% per month

Ablation:

- Full candidate: Sharpe 1.084, return 10.41%, MDD -9.81%, triple true.
- `no_policy`: Sharpe 1.077, return 10.45%, MDD -10.60%, triple false.
- `no_stop`: Sharpe 1.095, return 10.59%, MDD -12.33%, triple false.
- `no_srb`: Sharpe 1.130, return 11.55%, MDD -10.67%, triple false.
- Interpretation: the policy cash gate is doing the exact missing job: it gives up only about 4 bps of annual return versus the fresh overlay seed while improving MDD by about 79 bps. The stop layer remains essential for drawdown control.

Status:

- A fresh end-to-end triple-target candidate now exists after the PIT fix.
- It is not yet robust enough for final thesis claims because the 20 bps stress test and bootstrap success rate remain weak.
- Next active run: `scripts/run_phase19_cashgate_refine_search.py`, output `results_runpod/phase19_cashgate_refine_fresh_overlay_seed_v1`, log `logs/phase19_cashgate_refine_fresh_overlay_seed_v1.nohup.log`.
- Refinement target: keep the 10 bps triple while improving 20 bps cost-stress return/MDD headroom through policy-gate neighborhood, SRB return-recovery variants, and rebalance guards.

## Fresh micro cash-gate refinement and audit

The broad cash-gate refinement improved the fresh result but still missed the
20 bps stress MDD target by about 6 bps. A narrower stress-first micro search
was then run around that winner.

Micro-search command:

```bash
python scripts/run_phase19_cashgate_micro_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_fresh_upstream_overlay_quick_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_cashgate_micro_fresh_overlay_seed_v1 \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --replay-top 36 \
  --save-top 24
```

Best micro candidate:

- Label: `micro_lf0.018_sf0.08_r0.60_cf0.32_crisis_only_db005f095`
- Mechanism: keep the fresh hard-mix overlay seed, retain the causal trailing-loss policy gate, use a 60% defense risk cap and 32% defense cash floor, keep crisis-only SRB risk reduction, and use a small rebalance deadband.
- 10 bps result: Sharpe 1.113, annual return 10.79%, MDD -9.64%, triple true.
- 20 bps stress result: Sharpe 1.058, annual return 10.28%, MDD -9.76%, triple true.
- Average cash weight: 4.15%.
- Policy defense rate: 9.65%.
- Average monthly turnover cost at 10 bps: 0.0498%.
- Stress-first search coverage: 84 of 144 candidates passed the 20 bps triple target; the replayed top 36 stress candidates all remained triple-target at 10 bps.

Full audit command:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_structural_v2_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_cashgate_micro_fresh_overlay_seed_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_cashgate_micro_audit_v1 \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --bootstrap-samples 1000 \
  --save-top 24
```

Full-audit confirmation:

- Audit winner: `PHASE19_STRUCT_01_phase19_seed_config`
- 10 bps: Sharpe 1.113302, annual return 10.7936%, MDD -9.6370%, triple true.
- 20 bps stress: Sharpe 1.058167, annual return 10.2812%, MDD -9.7619%, triple true.
- 0 bps sensitivity: Sharpe 1.172641, annual return 11.3610%, MDD -9.7248%, triple true.
- 5 bps sensitivity: Sharpe 1.145688, annual return 11.0844%, MDD -9.4803%, triple true.
- 10 bps sensitivity: Sharpe 1.113302, annual return 10.7936%, MDD -9.6370%, triple true.
- 20 bps sensitivity: Sharpe 1.058167, annual return 10.2812%, MDD -9.7619%, triple true.
- PSR P(SR > 1): 63.37%.
- PSR P(SR > 0): 99.96%.
- Bootstrap triple success with 1000 six-month block samples: 27.9%.
- Bootstrap Sharpe 95% CI: [0.585, 1.657].
- Bootstrap annual return 95% CI: [5.62%, 15.89%].
- Bootstrap MDD 95% CI: [-18.27%, -6.76%].

Subperiod behavior:

- Full sample, 2016-07-31 to 2025-12-31, 114 months: Sharpe 1.113, annual return 10.79%, MDD -9.64%, triple true.
- Pre-COVID expansion, 2016-07-31 to 2019-12-31: Sharpe 1.180, annual return 10.51%, MDD -9.51%, triple true.
- COVID recovery, 2020-01-31 to 2021-12-31: Sharpe 1.403, annual return 16.17%, MDD -5.89%, triple true.
- Inflation tightening, 2022-01-31 to 2023-12-31: Sharpe 0.780, annual return 9.01%, MDD -9.64%, triple false.
- Post-2023 extension, 2024-01-31 to 2025-12-31: Sharpe 1.084, annual return 7.70%, MDD -6.76%, triple false.
- Calendar 2025: Sharpe 2.296, annual return 12.34%, MDD -2.10%, triple true.

Ablation:

- Full candidate: Sharpe 1.113, return 10.79%, MDD -9.64%, triple true.
- `no_policy`: Sharpe 1.106, return 10.83%, MDD -10.87%, triple false.
- `no_stop`: Sharpe 1.148, return 11.24%, MDD -12.12%, triple false.
- `no_srb`: Sharpe 1.142, return 11.47%, MDD -9.98%, triple true.
- `no_s3`: Sharpe 1.073, return 10.05%, MDD -9.49%, triple true.
- `no_mix`: Sharpe 1.081, return 10.47%, MDD -9.85%, triple true.
- `no_rebalance`: Sharpe 1.121, return 11.01%, MDD -9.66%, triple true.

Interpretation:

- This is the first Phase 19 candidate that passes the triple target after a true fresh upstream regeneration, after the PIT warm-up fix, and under both 10 bps and 20 bps transaction-cost assumptions.
- The policy cash gate and intramonth stop layer are essential for drawdown control. Removing either breaks the MDD target.
- The candidate is promising but not thesis-final by itself. Bootstrap triple success remains low and two shorter subperiods miss the full triple target, so final paper wording should present it as a selected structural candidate with robustness diagnostics rather than as an unbiased out-of-sample guarantee.
- Next best use of overnight time is independent metric verification, optional bfill/look-ahead hardening in inactive feature paths, and a preregistered/nested-style selection narrative to reduce thesis methodology risk.

## Independent CSV-level verification

An implementation-independent verifier was added at
`scripts/verify_phase19_candidate_independent.py`. It does not import the
overlay/search modules; it reads saved trace CSVs and recomputes metrics,
weights checks, diagnostics consistency, and audit cost sensitivity.

RunPod command:

```bash
python scripts/verify_phase19_candidate_independent.py \
  --trace-dir results_runpod/phase19_cashgate_micro_audit_v1/traces/01_phase19_seed \
  --audit-dir results_runpod/phase19_cashgate_micro_audit_v1 \
  --out-dir results_runpod/phase19_cashgate_micro_audit_v1/independent_verification
```

Output:

- `results_runpod/phase19_cashgate_micro_audit_v1/independent_verification/independent_verification_summary.md`
- `results_runpod/phase19_cashgate_micro_audit_v1/independent_verification/independent_verification_metrics.json`

Independent recomputation:

- Sample: 2016-07-31 to 2025-12-31, 114 months.
- Sharpe: 1.113302.
- Arithmetic annual return: 10.7936%.
- Geometric CAGR: 10.8356%.
- Annual vol: 9.6951%.
- MDD: -9.6370%.
- Sortino: 1.935345.
- Positive month rate: 60.5263%.
- Worst month: -7.2746%.
- Best month: 8.4234%.
- Longest drawdown spell: 15 months.
- Triple pass: true.

Trace consistency checks:

- Metadata comparison versus the audit `meta.json`: all pass.
- Weight sum maximum absolute error: 0.000000.
- Minimum weight: 0.000000.
- Maximum gross exposure: 1.000000.
- Average BIL weight: 4.1450%.
- Monthly return maximum absolute difference between diagnostics and returns trace: 0.000000.
- Average monthly turnover cost: 0.0498%.

Interpretation:

- The saved trace is internally consistent and independently reproduces the full-sample 10 bps triple result.
- The 20 bps triple result is read from the audit cost-sensitivity file because the 20 bps simulator can change execution/cost-floor behavior. It should not be approximated by subtracting the 10 bps cost trace twice.
- This verification strengthens implementation confidence but does not remove selection bias or bootstrap uncertainty.

## Temporal selection audit

To make the selection-bias issue explicit, a temporal selection audit was added
at `scripts/validate_phase19_temporal_selection.py`. It replays the saved
micro cash-gate candidates and evaluates whether choosing on the earlier OOS
segment carries into 2024-2025.

RunPod command:

```bash
PYTHONUNBUFFERED=1 python scripts/validate_phase19_temporal_selection.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --candidate-csv results_runpod/phase19_cashgate_micro_fresh_overlay_seed_v1/leaderboard.csv \
  --out-dir results_runpod/phase19_temporal_selection_audit_v1 \
  --costs 10 20 \
  --limit 36
```

Output:

- `results_runpod/phase19_temporal_selection_audit_v1/temporal_selection_summary.md`
- `results_runpod/phase19_temporal_selection_audit_v1/temporal_selection_metrics.csv`

Candidate counts:

- 10 bps full-sample triples: 36 of 36.
- 10 bps pre-2024 triples: 36 of 36.
- 10 bps 2024-2025 triples: 0 of 36.
- 10 bps 2022-2023 inflation triples: 0 of 36.
- 20 bps full-sample triples: 36 of 36.
- 20 bps pre-2024 triples: 36 of 36.
- 20 bps 2024-2025 triples: 0 of 36.
- 20 bps 2022-2023 inflation triples: 0 of 36.

Pre-2024 selection check:

- At 10 bps, the best pre-2024 selected candidate had pre-2024 Sharpe 1.117, return 11.31%, MDD -9.51%, triple true. Its 2024-2025 holdout had Sharpe 1.136, return 7.98%, MDD -6.66%, triple false. Full sample still passed.
- At 20 bps, the best pre-2024 selected candidate had pre-2024 Sharpe 1.078, return 10.95%, MDD -9.66%, triple true. Its 2024-2025 holdout had Sharpe 1.066, return 7.50%, MDD -6.79%, triple false. Full sample still passed.

Interpretation:

- The latest Phase 19 family is robust in the full 2016-2025 sample and in the earlier OOS selection segment.
- The model controls drawdown in 2024-2025 and 2022-2023, but these shorter windows do not independently meet the annual return target.
- Thesis wording should therefore avoid subperiod-invariant claims. The safer claim is full-sample triple-target achievement with explicit subperiod limitations.

## Recovery growth-floor structural experiment

Temporal diagnostics showed that the 2024-2025 miss is not a drawdown problem.
The policy state is benign throughout 2024-2025, but realized growth budget is
near zero and the portfolio remains mostly in GLD/IEF/TIP/TLT/XLP/XLV. A causal
`growth_floor` mechanism was added to the benchmark simulator to test whether a
small recovery-participation floor can improve post-2023 return without
breaking full-sample drawdown control.

Mechanism:

- The floor is inactive unless configured, so previous configs are backward-compatible.
- It uses only trailing R6/R7 returns, decision-time PIT regime probabilities, previous drawdown, previous realized volatility, similarity, and the current policy state.
- It defaults to `require_policy_benign=True`, so it does not fight the cash gate in caution/defense states.
- If active, it raises the monthly growth-sleeve budget before intramonth stop simulation; transaction costs, stop-loss execution, and realized average weights still apply.

RunPod command:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_growth_floor_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_cashgate_micro_fresh_overlay_seed_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_growth_floor_search_v1 \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --save-top 16
```

Output:

- `results_runpod/phase19_growth_floor_search_v1/growth_floor_summary.md`
- `results_runpod/phase19_growth_floor_search_v1/leaderboard.csv`
- `results_runpod/phase19_growth_floor_search_v1/best_overlay_v2_nonlev.json`

Search result:

- Candidates: 121.
- Full 10 bps triples: 121 of 121.
- Full 20 bps triples: 121 of 121.
- 2024-2025 standalone triples: 0 of 121.
- Best label: `gf_m0.24_sf0.015_sc0.060_tc0.45_both`.
- 10 bps: Sharpe 1.121, annual return 10.82%, MDD -9.64%, triple true.
- 20 bps: Sharpe 1.065, annual return 10.30%, MDD -9.76%, triple true.
- 2024-2025: Sharpe 1.181, annual return 8.00%, MDD -6.16%, triple false.
- 2022-2023: Sharpe 0.780, annual return 9.01%, MDD -9.64%, triple false.
- Growth-floor binding rate: 20.18%.
- Average growth-floor value: 2.72%.

Interpretation:

- The growth floor modestly improves full-sample Sharpe/return and improves 2024-2025 return from roughly 7.70% to about 8.00% while preserving the 10 bps and 20 bps full-sample triple target.
- It does not solve the standalone subperiod return target. The short-window limitation remains.
- This is a useful structural finding: the post-2023 miss is not fixed by a small causal re-risking floor alone. A materially stronger post-2023 return solution would likely need a more explicit trend/recovery sleeve or different upstream signal, not just a mild budget floor.

## Recovery growth-floor full audit

The best growth-floor search candidate was then passed into the same structural
audit harness used for the micro cash-gate candidate.

RunPod command:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_structural_v2_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_growth_floor_search_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_growth_floor_audit_v1 \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --bootstrap-samples 1000 \
  --save-top 24
```

Output:

- `results_runpod/phase19_growth_floor_audit_v1/structural_search_summary.md`
- `results_runpod/phase19_growth_floor_audit_v1/audit_summary.md`
- `results_runpod/phase19_growth_floor_audit_v1/best_overlay_v2_nonlev.json`
- `results_runpod/phase19_growth_floor_audit_v1/independent_verification/independent_verification_summary.md`

Best audited candidate:

- Label: `PHASE19_STRUCT_02_srb_off`.
- Interpretation: growth-floor candidate with SRB disabled. `srb_flat_neutral` and `srb_off_calm_s1` were nearly tied.
- 10 bps: Sharpe 1.142937, annual return 11.1560%, MDD -9.5718%, triple true.
- 20 bps: Sharpe 1.081481, annual return 10.6268%, MDD -9.8854%, triple true.
- 0 bps: Sharpe 1.183151, annual return 11.6131%, MDD -9.7806%, triple true.
- 5 bps: Sharpe 1.150837, annual return 11.3182%, MDD -9.9401%, triple true.
- PSR P(SR > 1): 66.61%.
- Bootstrap triple success with 1000 six-month block samples: 29.6%.
- Bootstrap Sharpe 95% CI: [0.632, 1.685].
- Bootstrap annual return 95% CI: [6.20%, 16.49%].
- Bootstrap MDD 95% CI: [-17.91%, -6.74%].

Independent verification:

- Trace: `results_runpod/phase19_growth_floor_audit_v1/traces/01_phase19_srb`.
- Recomputed Sharpe: 1.142937.
- Recomputed arithmetic annual return: 11.1560%.
- Recomputed geometric CAGR: 11.2277%.
- Recomputed annual vol: 9.7609%.
- Recomputed MDD: -9.5718%.
- Weight sum max absolute error: 0.000000.
- Maximum gross exposure: 1.000000.
- Average BIL weight: 4.1511%.
- Monthly return trace consistency: max absolute difference 0.000000.

Subperiod behavior:

- Full sample, 2016-07-31 to 2025-12-31: Sharpe 1.143, return 11.16%, MDD -9.57%, triple true.
- Pre-COVID expansion, 2016-07-31 to 2019-12-31: Sharpe 1.131, return 9.96%, MDD -9.57%, triple false by about 4 bps of annual return.
- COVID recovery, 2020-01-31 to 2021-12-31: Sharpe 1.388, return 16.85%, MDD -6.74%, triple true.
- Inflation tightening, 2022-01-31 to 2023-12-31: Sharpe 0.946, return 11.12%, MDD -9.35%, triple false by Sharpe.
- Post-2023 extension, 2024-01-31 to 2025-12-31: Sharpe 1.201, return 7.58%, MDD -5.61%, triple false by return.
- Calendar 2025: Sharpe 2.469, return 11.55%, MDD -1.44%, triple true.

Ablation:

- `no_policy` fails MDD at -11.14%, so the policy gate remains essential.
- `no_stop` fails MDD at -12.96%, so the intramonth stop remains essential.
- `no_s3` fails MDD at -10.69%, so conviction scaling remains important.
- `no_growth_floor` remains triple with Sharpe 1.137, return 11.15%, MDD -9.57%; the growth floor adds only a small marginal improvement in the audited winner.
- `no_srb` is identical to full because the selected candidate already disables SRB.

Status:

- This audit supersedes the earlier micro cash-gate candidate as the current best full-sample audited result.
- The full-sample and 20 bps stress margins are better than the micro candidate.
- The same thesis caveat remains: subperiod standalone triple-target achievement is not established, and bootstrap triple success is still only 29.6%.

## Canonical daily-cache rerun

After the growth-floor audit, a reproducibility issue was found in the
intramonth execution layer: the simulator stores `daily_returns.csv` under each
experiment `out_dir`. Because intramonth stop-loss execution depends on those
daily returns, replaying the same monthly overlay config in a different output
directory can change the realized stop path if the daily cache was generated at
a different time or from a different yfinance data snapshot.

Observed issue:

- Same config hash for previous audited best `PHASE19_STRUCT_02_srb_off`: `a9c471ac48f1a19ebf425b4a93e5df1c`.
- Previous audit daily cache: `results_runpod/phase19_growth_floor_audit_v1/cache/daily_returns.csv`.
- Canonical daily cache: `results_runpod/phase19_canonical_daily_cache_v1/daily_returns.csv`.
- Canonical cache SHA256: `d7130b142c4899375f04ed282cbe5def08542775105df0c53f697159b6c07594`.
- Numeric difference between the previous audit cache and canonical cache: max absolute daily-return difference 0.044537, concentrated in TIP around March 2020.
- Same config under canonical data no longer had the same 20 bps MDD margin; the prior `srb_off` winner is therefore not used as the thesis-final current best.

Pipeline fix:

- Added `PHASE_DAILY_RETURNS_PATH` support in `scripts/run_phase18_paper_safe_ablation.py`.
- Added `--daily-returns-path` to the Phase 18/19 benchmark, structural search, cash-gate search, growth-floor search, and temporal audit entry points.
- If a canonical daily-return path is provided, it overrides any stale `out_dir/cache/daily_returns.csv` and is copied into the run output for traceability.
- The temporal audit loader now prefers `resolved_config_json`, falls back to `config_json`, and skips reference rows without a replayable overlay config.

Canonical rerun command:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_structural_v2_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_growth_floor_search_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_growth_floor_audit_canonical_v1 \
  --daily-returns-path results_runpod/phase19_canonical_daily_cache_v1/daily_returns.csv \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --bootstrap-samples 1000 \
  --save-top 24
```

Canonical best candidate:

- Label: `PHASE19_STRUCT_05_srb_soft_110_065`.
- Family: `phase19_srb`.
- Config hash: `ffbc6bcad7cbafcb99a2f9a5eaa2ce1b`.
- Interpretation: standard growth-floor seed with softened SRB: `bull_mult=1.10`, `crisis_mult=0.65`, `correction_alpha=0.30`.
- 10 bps: Sharpe 1.127266, annual return 10.8981%, MDD -9.6120%, triple true.
- 20 bps: Sharpe 1.068747, annual return 10.3653%, MDD -9.8175%, triple true.
- 0 bps: Sharpe 1.182095, annual return 11.4312%, MDD -9.7155%, triple true.
- 5 bps: Sharpe 1.150299, annual return 11.1437%, MDD -9.9291%, triple true.
- PSR P(SR > 1): 64.92%.
- Bootstrap triple success with 1000 six-month block samples: 28.6%.
- Bootstrap Sharpe 95% CI: [0.603, 1.664].
- Bootstrap annual return 95% CI: [5.77%, 15.96%].
- Bootstrap MDD 95% CI: [-18.20%, -6.50%].

Independent verification:

- Trace: `results_runpod/phase19_growth_floor_audit_canonical_v1/traces/01_phase19_srb`.
- Output: `results_runpod/phase19_growth_floor_audit_canonical_v1/independent_verification`.
- Recomputed Sharpe: 1.127266.
- Recomputed arithmetic annual return: 10.8981%.
- Recomputed geometric CAGR: 10.9534%.
- Recomputed annual vol: 9.6677%.
- Recomputed MDD: -9.6120%.
- Sortino: 1.9358.
- Positive month rate: 59.65%.
- Longest drawdown: 15 months.
- Triple pass: true.

Canonical subperiod behavior:

- Full sample, 2016-07-31 to 2025-12-31: Sharpe 1.127, return 10.90%, MDD -9.61%, triple true.
- Pre-COVID expansion, 2016-07-31 to 2019-12-31: Sharpe 1.183, return 10.53%, MDD -9.50%, triple true.
- COVID recovery, 2020-01-31 to 2021-12-31: Sharpe 1.414, return 16.42%, MDD -5.99%, triple true.
- Inflation tightening, 2022-01-31 to 2023-12-31: Sharpe 0.772, return 8.92%, MDD -9.61%, triple false.
- Post-2023 extension, 2024-01-31 to 2025-12-31: Sharpe 1.181, return 8.00%, MDD -6.16%, triple false.
- Calendar 2025: Sharpe 2.576, return 12.43%, MDD -1.41%, triple true.

Canonical temporal-selection audit:

- Output: `results_runpod/phase19_temporal_selection_canonical_v2`.
- Replayable candidates: 31.
- Full 10 bps triples: 13 of 31.
- Full 20 bps triples: 4 of 31.
- Pre-2024 10 bps triples: 13 of 31.
- Pre-2024 20 bps triples: 4 of 31.
- 2024-2025 standalone triples: 0 at both 10 bps and 20 bps.
- 2022-2023 inflation standalone triples: 0 at both 10 bps and 20 bps.
- Best pre-2024 selected at 10 bps: `PHASE19_STRUCT_27_stop_cash_guard`, holdout 2024-2025 Sharpe 1.166, return 7.97%, MDD -6.30%, triple false.
- Best pre-2024 selected at 20 bps: `PHASE19_STRUCT_01_phase19_seed_config`, holdout 2024-2025 Sharpe 1.100, return 7.47%, MDD -6.31%, triple false.

Current thesis-safe status:

- Current best before aggressive-floor audit should be treated as `PHASE19_STRUCT_05_srb_soft_110_065` from `phase19_growth_floor_audit_canonical_v1`, not the older `phase19_growth_floor_audit_v1` winner.
- The full-sample triple target is met under canonical daily data at both 10 bps and 20 bps.
- The result remains a selected same-OOS structural candidate, not an unbiased final estimate.
- Subperiod-invariant triple-target performance is not established; the standalone misses are return/Sharpe limitations rather than uncontrolled MDD failures.

## Aggressive canonical growth-floor audit

To test whether the post-2023 return limitation could be improved without
breaking canonical full-sample robustness, the canonical best was used as the
seed for the `aggressive` growth-floor preset.

Aggressive search command:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_growth_floor_search.py \
  --preset aggressive \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_growth_floor_audit_canonical_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_growth_floor_aggressive_canonical_v1 \
  --daily-returns-path results_runpod/phase19_canonical_daily_cache_v1/daily_returns.csv \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --save-top 16
```

Aggressive search result:

- Candidates: 193.
- Full 10 bps triples: 193 of 193.
- Full 20 bps triples: 174 of 193.
- 2024-2025 standalone triples: 0 of 193.
- Best label: `gf_aggressive_m0.52_min0.05_sf0.020_sc0.035_tc0.65_either`.
- 10 bps: Sharpe 1.131, annual return 10.84%, MDD -9.61%, triple true.
- 20 bps: Sharpe 1.071, annual return 10.30%, MDD -9.68%, triple true.
- 2024-2025: Sharpe 1.367, annual return 8.40%, MDD -4.30%, triple false.
- 2022-2023: Sharpe 0.793, annual return 9.12%, MDD -9.61%, triple false.
- Growth-floor binding rate: 48.25%.
- Average growth-floor value: 12.58%.

The best aggressive candidate was then passed through the full structural audit.

Aggressive audit command:

```bash
PYTHONUNBUFFERED=1 python scripts/run_phase19_structural_v2_search.py \
  --upstream-dir results_runpod/phase17/step1_phase19_fresh_overnight_v1 \
  --seed-result results_runpod/phase19_growth_floor_aggressive_canonical_v1/best_overlay_v2_nonlev.json \
  --out-dir results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1 \
  --daily-returns-path results_runpod/phase19_canonical_daily_cache_v1/daily_returns.csv \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --bootstrap-samples 1000 \
  --save-top 24
```

Latest audited candidate:

- Label: `PHASE19_STRUCT_01_phase19_seed_config`.
- Source audit: `results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1`.
- Config hash: `1101f622a535bd9ff52611ea41ec4f19`.
- Growth floor: `max_floor=0.52`, `min_floor=0.05`, `signal_floor=0.020`, `signal_cap=0.035`, `stress_cap=0.65`, `require_both_positive=false`, `min_activation=0.0`.
- SRB: `bull_mult=1.10`, `crisis_mult=0.65`, `correction_alpha=0.30`.
- 10 bps: Sharpe 1.131432, annual return 10.8409%, MDD -9.6120%, triple true.
- 20 bps: Sharpe 1.070788, annual return 10.2961%, MDD -9.6850%, triple true.
- 0 bps: Sharpe 1.191460, annual return 11.4057%, MDD -9.6507%, triple true.
- 5 bps: Sharpe 1.157330, annual return 11.1098%, MDD -9.8477%, triple true.
- PSR P(SR > 1): 65.32%.
- Bootstrap triple success with 1000 six-month block samples: 31.2%.
- Bootstrap Sharpe 95% CI: [0.627, 1.669].
- Bootstrap annual return 95% CI: [6.05%, 15.82%].
- Bootstrap MDD 95% CI: [-17.77%, -6.42%].

Independent verification:

- Trace: `results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/traces/01_phase19_seed`.
- Output: `results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/independent_verification`.
- Recomputed Sharpe: 1.131432.
- Recomputed arithmetic annual return: 10.8409%.
- Recomputed geometric CAGR: 10.8992%.
- Recomputed annual vol: 9.5816%.
- Recomputed MDD: -9.6120%.
- Sortino: 1.8640.
- Positive month rate: 62.28%.
- Longest drawdown: 15 months.
- Triple pass: true.

Aggressive canonical subperiod behavior:

- Full sample, 2016-07-31 to 2025-12-31: Sharpe 1.131, return 10.84%, MDD -9.61%, triple true.
- Pre-COVID expansion, 2016-07-31 to 2019-12-31: Sharpe 1.156, return 10.26%, MDD -9.40%, triple true.
- COVID recovery, 2020-01-31 to 2021-12-31: Sharpe 1.366, return 16.02%, MDD -5.94%, triple true.
- Inflation tightening, 2022-01-31 to 2023-12-31: Sharpe 0.793, return 9.12%, MDD -9.61%, triple false.
- Post-2023 extension, 2024-01-31 to 2025-12-31: Sharpe 1.367, return 8.40%, MDD -4.30%, triple false.
- Calendar 2025: Sharpe 3.191, return 11.49%, MDD -0.59%, triple true.

Aggressive temporal-selection audit:

- Output: `results_runpod/phase19_temporal_selection_aggressive_canonical_v1`.
- Replayable candidates: 31.
- Full 10 bps triples: 11 of 31.
- Full 20 bps triples: 5 of 31.
- Pre-2024 10 bps triples: 11 of 31.
- Pre-2024 20 bps triples: 5 of 31.
- 2024-2025 standalone triples: 0 at both 10 bps and 20 bps.
- 2022-2023 inflation standalone triples: 1 at 10 bps and 0 at 20 bps.
- Best pre-2024 selected at 10 bps: `PHASE19_STRUCT_27_stop_cash_guard`, holdout 2024-2025 Sharpe 1.374, return 8.35%, MDD -4.13%, triple false.
- Best pre-2024 selected at 20 bps: `PHASE19_STRUCT_01_phase19_seed_config`, holdout 2024-2025 Sharpe 1.267, return 7.82%, MDD -4.55%, triple false.

Final current status:

- Current best is now `PHASE19_STRUCT_01_phase19_seed_config` from `phase19_growth_floor_aggressive_audit_canonical_v1`.
- Compared with `phase19_growth_floor_audit_canonical_v1`, the aggressive candidate slightly lowers full-sample annual return but improves Sharpe, 20 bps MDD margin, bootstrap triple-success mean, positive-month rate, and post-2023 return/MDD.
- It still does not establish subperiod-invariant triple-target performance.
