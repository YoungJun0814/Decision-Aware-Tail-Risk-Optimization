# Phase 19 Overnight Context And Plan

Created: 2026-04-26

## Mission

Run a thesis-safe overnight workflow that does two things in order:

1. Revalidate the current triple-target result from as far upstream as practical on RunPod.
2. Search structural V2 improvements, with priority on SRB replacement/gating and inflation-tightening robustness.

The triple target is:

- Sharpe >= 1.0
- Annual return >= 10%
- MDD >= -10%

## Current Repository State

- Local branch: `main`
- Current HEAD before overnight work: `5d8e46a`
- Last commit: `Add phase19 structural triple-target benchmark`
- Known pre-existing dirty tracked files:
  - `run_walkforward.py`
  - `src/models.py`
  - `src/optimization.py`
  - `src/trainer.py`
- Important rule: do not revert or overwrite the pre-existing dirty files. Treat them as the active working-tree implementation unless a conflict forces a decision.
- Many experiment outputs and scripts are untracked. Stage only files created or intentionally changed during this overnight work.

## RunPod Environment

- Pod name: `costly_orange_coral`
- Direct SSH:
  - `ssh root@213.192.2.123 -p 40146 -i ~/.ssh/id_ed25519`
- Observed GPU:
  - NVIDIA GeForce RTX 3090
  - 24 GB VRAM
  - driver 580.126.20
- Observed Python:
  - 3.11.10
- Working directory on pod:
  - `/workspace/Decision-Aware-Tail-Risk-Optimization`

## Current Data Periods

The current triple-target evaluation is based on monthly OOS data:

- OOS evaluation period: 2016-07-31 to 2025-12-31
- OOS months: 114

Relevant local data ranges:

- `data/cache/asset_monthly_returns_13.csv`: 2007-02-28 to 2026-01-31
- `data/processed/regime_4state_pit.csv`: 2007-04-30 to 2025-12-31
- `data/cache/macro_regime_features.csv`: 2007-07-31 to 2025-12-31
- Phase 19 daily cache: 2016-07-01 to 2026-01-02

## Current Model Architecture Summary

The project has two layers:

1. Upstream learned portfolio sleeves.
   - Implemented through `run_walkforward.py`, `src/models.py`, `src/trainer.py`, `src/loss.py`, and `src/optimization.py`.
   - Uses PyTorch backpropagation in training.
   - `src/trainer.py` calls `loss.backward()` and `optimizer.step()`.
   - Loss functions include decision-aware return/risk/turnover/drawdown terms.
   - Optimization layers include CVaR/cvxpylayers and softmax fallback paths.

2. Downstream non-leveraged overlay.
   - Implemented in `scripts/run_phase18_nonleveraged_v2_benchmark.py`.
   - Uses fixed upstream OOS returns/weights, then applies structural overlays.
   - Main components:
     - sleeve blending
     - S3 similarity/conviction controller
     - SRB regime budget
     - S1 realized-vol target
     - optional S7 drawdown controller
     - optional RMT/crowding brake
     - stateful soft/hard stop-loss and re-entry
     - realized transaction cost accounting
   - The current winning Phase 19 overlay is not trained by backpropagation. It is rule/search based.

## Current Phase 19 Result

Current best result from RunPod Structural V1:

- Output directory: `results_runpod/phase19_structural_rmt_costaware_quick_runpod_v2`
- Command:

```bash
python scripts/run_phase18_nonleveraged_v2_benchmark.py --quick --top-k 2 --save-top 12 --trade-cost-bps 10 --bootstrap-samples 500 --out-dir results_runpod/phase19_structural_rmt_costaware_quick_runpod_v2
```

Best candidate:

- Family: `stop_v2`
- Sharpe: 1.064
- Annual return: 10.79%
- MDD: -9.21%
- Triple: true
- 20 bps cost sensitivity: still triple
- Bootstrap triple success mean: 29.6%

Interpretation:

- This is a real overlay benchmark result on fixed PIT-safe upstream OOS outputs.
- It is not a full fresh retrain from raw upstream training.
- It improves Sharpe, MDD headroom, and cost robustness versus the Phase 18 final reference.
- It is not statistically secure enough to call final because bootstrap triple success remains weak.

## Current Weaknesses

1. Fresh end-to-end reproducibility is not yet proven for Phase 19.
   - The Phase 19 V1 run used existing upstream OOS outputs.
   - Need RunPod regeneration of upstream sleeves, then Phase 19 overlay on the fresh upstream.

2. Inflation-tightening subperiod is weak.
   - Period: 2022-01-31 to 2023-12-31
   - Sharpe: 0.823
   - Return: 10.84%
   - MDD: -9.21%
   - Triple: false because Sharpe < 1

3. Bootstrap robustness is weak.
   - Triple success mean: 29.6%
   - CI is wide.
   - Bootstrap does not remove selection bias from the staged OOS search.

4. SRB is suspicious.
   - Leave-one-layer-out ablation showed `no_srb` improved Sharpe and return while keeping the triple:
     - full: Sharpe 1.064, return 10.79%, MDD -9.21%
     - no_srb: Sharpe 1.086, return 11.38%, MDD -9.33%
   - This makes SRB replacement/gating the first structural V2 target.

## Overnight Work Plan

### Stage 0: Freeze And Audit Context

Record:

- local git status and HEAD
- RunPod GPU/Python/package versions
- data file date ranges and hashes
- upstream snapshot hashes
- exact commands and output paths

Compile locally and remotely:

```bash
python -m py_compile run_walkforward.py src/models.py src/optimization.py src/trainer.py src/loss.py scripts/run_phase18_nonleveraged_v2_benchmark.py scripts/run_phase18_paper_safe_ablation.py
```

### Stage 1: Stage Working Tree To RunPod

Create a compact tar bundle with:

- `run_walkforward.py`
- `src/`
- selected `scripts/`
- `docs/phase19_*.md`
- `data/cache/`
- `data/processed/`
- `requirements.txt`
- existing upstream context if needed

Upload to:

- `/workspace/Decision-Aware-Tail-Risk-Optimization`

Install missing remote dependencies without replacing the existing torch/CUDA stack unless needed.

### Stage 2: Fresh Upstream Regeneration

Primary script:

```bash
OUT_DIR=results_runpod/phase17/step1_phase19_fresh_overnight_v1 bash scripts/run_phase17_step1_pit_safe.sh
```

Expected outputs:

- `ExpA_R6_pit_shifted_returns.csv`
- `ExpA_R6_pit_shifted_weights.csv`
- `ExpA_R7_pit_shifted_returns.csv`
- `ExpA_R7_pit_shifted_weights.csv`
- `pit_shift_manifest.json`

Validation:

- expected OOS start: 2016-07-31
- expected OOS end: 2025-12-31
- expected rows: 114
- no future backfill in PIT regime handling
- compare metrics and hashes to existing `results_runpod/phase17/step1`

If full upstream regeneration fails because of runtime/dependency/code drift, document the exact failure and fall back to an isolated one-pass reproduction script.

### Stage 3: Phase 19 Overlay On Fresh Upstream

Run Phase 19 benchmark with the fresh upstream:

```bash
PHASE17_STEP1_DIR=results_runpod/phase17/step1_phase19_fresh_overnight_v1 python scripts/run_phase18_nonleveraged_v2_benchmark.py --quick --top-k 2 --save-top 12 --trade-cost-bps 10 --bootstrap-samples 500 --out-dir results_runpod/phase19_fresh_upstream_overlay_v1
```

Pass criteria:

- full-sample triple true
- 20 bps cost sensitivity triple true
- bootstrap triple success >= previous 29.6%, or clearly explained if not
- no worse inflation-tightening Sharpe if possible
- all configs exported with `resolved_config_json`

### Stage 4: Structural V2 Search

Priority 1: SRB surgery.

Test families:

- SRB off
- SRB softened
- SRB only in crisis/correction
- SRB gated by inflation/stress signal
- SRB replaced by explicit inflation/stagflation sleeve

Priority 2: Inflation-tightening rescue.

Try structural ideas:

- inflation/stagflation expert allocation
- carry-aware commodity/TIPS/gold energy sleeve
- regime-specific defensive allocation
- RMT/crowding signal as re-entry scale only, not standalone brake

Priority 3: Robustness gates.

Accept only candidates that improve or preserve:

- full-sample triple
- 20 bps triple
- inflation-tightening Sharpe
- bootstrap triple success

### Stage 5: Technical And Theoretical Audit

Review and document:

- PIT alignment and warm-up policy
- whether regime features use future data
- walk-forward split boundaries
- monthly versus intramonth execution semantics
- target weights versus realized executed weights
- transaction cost accounting
- Sharpe/return/MDD formulas
- selection bias and data-snooping limitations
- whether claims are thesis-safe

### Stage 6: Documentation And Commit

Update:

- `docs/phase19_triple_target_progress.md`
- this handoff file
- optionally `docs/phase19_fresh_end_to_end_audit.md`

Commit only tested code/docs that were intentionally changed.

Do not commit large run output directories unless explicitly needed. Prefer summary markdown and small audit CSV/JSON extracts if necessary.

## Decision Rules For The Agent

- Do not chase hyperparameters before structural gates pass.
- Do not call a candidate final unless fresh upstream reproduction is proven.
- Do not hide failed experiments; summarize why they failed.
- Preserve PIT timing and realized execution accounting.
- If an overnight command is too long, keep it running on RunPod and collect logs later.
- If RunPod disconnects, reconnect and inspect logs before restarting.

## First Commands To Run After This File

1. Compile local code.
2. Verify RunPod status.
3. Create and upload bundle.
4. Compile remote code.
5. Run fresh upstream regeneration.
6. Run fresh overlay benchmark.
7. Run structural V2 SRB/inflation experiments.

## Overnight Execution Log

### 2026-04-26 RunPod fresh upstream start

- Local and remote compile checks passed for `run_walkforward.py`, core `src/` modules, Phase 18/19 benchmark scripts, and coverage validation.
- A RunPod bundle was uploaded and extracted at `/workspace/Decision-Aware-Tail-Risk-Optimization`.
- Technical execution bug found before the fresh run: `scripts/run_phase17_step1_pit_safe.sh` used `--scaler_type expanding`, but `run_walkforward.py` defines only `--scaler-type`.
- Fix applied: both R6 and R7 fresh upstream commands now use `--scaler-type expanding`.
- Fresh upstream regeneration was restarted on RunPod with output dir `results_runpod/phase17/step1_phase19_fresh_overnight_v1`.
- Active observed process: `python -u run_walkforward.py --model_type transformer --dist_type t --e2e_regime --assets_13 --scaler-type expanding --pit_hmm ... --label R6_13_e2e_pit_shifted_safe`.
- Log paths:
  - `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_fresh_upstream_overnight_v1.nohup.log`
  - `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase17_step1_pit_safe_R6.log`
  - `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase17_step1_pit_safe_R7.log`

This means the previous Phase 19 triple remains a useful overlay result, but fresh end-to-end validation is now actively being regenerated from the upstream walk-forward sleeves.

### 2026-04-26 Structural V2 current-upstream result

- Added `scripts/run_phase19_structural_v2_search.py`.
- Purpose: test structural hypotheses, not broad hyperparameter tuning.
- Candidate families: SRB off/neutral/soft/crisis-only, inflation-crisis specialist routing, mild drawdown gate, calmer vol target, slower execution re-entry, and defensive sleeve budget.
- Local/current-upstream command:
  - `python scripts/run_phase19_structural_v2_search.py --upstream-dir results_runpod/phase17/step1 --out-dir results_runpod/phase19_structural_v2_current_upstream_local_v1 --bootstrap-samples 300 --save-top 16`
- Best current-upstream candidate:
  - `PHASE19_STRUCT_15_srb_off_expert_slower_reentry`
  - Sharpe 1.156
  - Annual return 12.08%
  - MDD -9.06%
  - 20 bps stress Sharpe 1.113, return 11.64%, MDD -9.15%, triple true
  - Inflation-tightening 2022-01-31 to 2023-12-31 Sharpe 1.144, return 15.69%, MDD -7.71%, triple true
  - Probabilistic Sharpe Ratio P(SR > 1): 67.0%
  - Probabilistic Sharpe Ratio P(SR > 0): 99.94%
  - Bootstrap triple success mean 39.0% with 300 circular block samples
- Key interpretation: removing SRB and replacing it with an inflation-crisis specialist plus slower re-entry is currently a genuine structural improvement. It must still be revalidated on the fresh RunPod upstream.

### 2026-04-26 RunPod continuation queue

- Added and uploaded `scripts/run_phase19_overnight_fresh_queue_runpod.sh`.
- Remote syntax checks passed:
  - `python -m py_compile scripts/run_phase19_structural_v2_search.py`
  - `bash -n scripts/run_phase19_overnight_fresh_queue_runpod.sh`
- Queue is running and waiting for fresh upstream files.
- Queue log:
  - `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_overnight_fresh_queue_v1.nohup.log`
- When fresh upstream is complete, queue will run:
  - quick fresh overlay verification to `results_runpod/phase19_fresh_upstream_overlay_quick_v1`
  - structural V2 fresh-upstream search to `results_runpod/phase19_structural_v2_fresh_upstream_v1`

### 2026-04-26 PIT warm-up correction and fresh v2 restart

- Technical audit found that `run_walkforward.py` used `regime_aligned.ffill().bfill()` for 4-state regime rows after reindexing.
- This contradicted the PIT generator intent: early pre-evaluation rows in `regime_4state_pit.csv` should remain non-future-filled and become neutral downstream.
- Risk: early 2008-2009 training rows could receive future PIT regime states. The direct OOS period starts in 2016, but thesis-safe language should not tolerate this warm-up contamination.
- Fix applied locally and uploaded to RunPod:
  - `ffill()` known past rows
  - fill any remaining initial NaNs with neutral `{Prob_Bull: 0.25, Prob_Sideways: 0.25, Prob_Correction: 0.25, Prob_Crisis: 0.25}`
- The first fresh RunPod regeneration was stopped.
- Partial upstream files in `results_runpod/phase17/step1_phase19_fresh_overnight_v1` were removed before restart to prevent the queue from consuming mixed old/new outputs.
- Fresh v2 regeneration is now running from scratch.
- Fresh v2 log:
  - `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_fresh_upstream_overnight_v2.nohup.log`
- Fresh v2 queue log:
  - `/workspace/Decision-Aware-Tail-Risk-Optimization/logs/phase19_overnight_fresh_queue_v2.nohup.log`
- Confirmed log message:
  - `8 missing dates, forward-filling then neutral-filling initial gaps`
