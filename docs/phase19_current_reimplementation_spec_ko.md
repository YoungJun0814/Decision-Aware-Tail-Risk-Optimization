# Phase 19 Current Architecture Reimplementation Spec

작성일: 2026-07-03

이 문서는 현재 `PHASE19_FINAL_FROZEN_V1` 구조를 처음부터 다시 구현할 수 있도록 만든 재구현 명세다. 목적은 성능 홍보가 아니라, 데이터 입력부터 neural Black-Litterman, CVaR allocation, PIT HMM regime, Phase 19 execution overlay, validation까지의 전체 경로를 명시적으로 고정하는 것이다.

## 1. 현재 공식 후보

공식 frozen candidate:

```text
PHASE19_FINAL_FROZEN_V1
```

원천 structural candidate:

```text
PHASE19_STRUCT_15_srb_off_expert_slower_reentry
```

원천 결과 경로:

```text
results_runpod/phase19_structural_v2_current_upstream_local_v1/
```

공식 frozen config:

```text
configs/final/phase19_final_frozen_v1.yaml
```

공식 재현 결과:

```text
results_final/phase19_final_frozen_v1/reproduction_full_2016_2025/
```

공식 평가 구간:

```text
2016-07-31 to 2025-12-31
```

공식 거래비용 가정:

```text
10 bps per turnover event
```

## 2. 최종 재현 결과

10bps cost-adjusted full reproduction:

| Metric | Value |
|---|---:|
| Months | 114 |
| Sharpe | 1.156376 |
| Annual return | 12.0831% |
| Annual volatility | 10.4491% |
| MDD | -9.0565% |
| Positive month rate | 67.54% |
| Triple target | True |

Cost robustness:

| Cost | Sharpe | Annual return | MDD | Triple |
|---:|---:|---:|---:|---|
| 0 bps | 1.233212 | 12.7565% | -8.9635% | True |
| 5 bps | 1.215045 | 12.5766% | -9.0100% | True |
| 10 bps | 1.156376 | 12.0831% | -9.0565% | True |
| 20 bps | 1.113394 | 11.6367% | -9.1493% | True |
| 50 bps | 0.946396 | 9.9926% | -9.4277% | False |

Important interpretation:

```text
The result is reproducible as a frozen single-config evaluation, but the source candidate was selected through a same-OOS structural hypothesis search. It should not be described as an unbiased final estimate without further untouched holdout validation.
```

## 3. High-Level Architecture

전체 시스템은 한 개의 end-to-end neural model만으로 완성되는 구조가 아니다. 최종 성과는 아래 4개 층의 결합에서 나온다.

```text
Layer 1: Monthly data, features, PIT HMM regime
Layer 2: Neural BL-CVaR upstream allocators R6/R7
Layer 3: Phase 19 execution overlay over R6/R7
Layer 4: Frozen single-config evaluator and validator
```

최종 production-like path:

```text
monthly asset/features
  -> PIT HMM regime probabilities
  -> upstream R6/R7 BL-CVaR weights and returns
  -> Phase 19 overlay
  -> realized average executed monthly weights
  -> monthly portfolio returns
  -> validation and robustness reports
```

## 4. Data and Asset Universe

현재 final path는 13개 자산 universe를 사용한다.

정확한 asset list는 upstream R6/R7 weight file의 columns에서 읽는다. 구현 시 하드코딩보다 아래 파일의 columns를 authoritative source로 둔다.

```text
results_runpod/phase17/step1/ExpA_R6_pit_shifted_weights.csv
results_runpod/phase17/step1/ExpA_R7_pit_shifted_weights.csv
```

cash or bill column:

```text
BIL if present, otherwise the last asset column
```

Daily returns는 monthly stop-loss simulation에 필요하다. frozen evaluator는 아래 cache를 사용할 수 있다.

```text
results_runpod/phase19_structural_v2_current_upstream_local_v1/cache/daily_returns.csv
```

Reimplementation rule:

```text
Never infer the asset universe from a separate list if the R6/R7 weight files are available. Use the weight columns as the executable universe.
```

## 5. PIT HMM Regime

Regime states:

```text
Prob_Bull
Prob_Sideways
Prob_Correction
Prob_Crisis
```

PIT manifest:

```text
results_runpod/phase19_structural_v2_current_upstream_local_v1/upstream_snapshot/pit_shift_manifest.json
```

Timing contract:

```text
Decision-time t-1 PIT regime rows are used for month-t training and inference.
```

Implementation detail:

The Phase 18 paper-safe engine applies decision-time shifting through:

```text
scripts/run_phase18_paper_safe_ablation.py
  shift_regime_to_decision_time(...)
```

Behavior:

```text
shifted = regime.reindex(month_ends).shift(1)
shifted missing values are neutral-filled
```

Neutral fill:

```text
Bull       0.25
Sideways   0.25
Correction 0.25
Crisis     0.25
```

Reimplementation rule:

```text
Do not backfill missing pre-start PIT rows with future regime information. Use neutral fill.
```

## 6. Upstream Neural BL-CVaR Allocators

The final Phase 19 overlay consumes two upstream allocation traces.

R6:

```text
R6_13_e2e_pit_shifted_safe
```

R7:

```text
R7_13_offline_ea_pit_shifted_safe
```

Stored files from PIT manifest:

```text
ExpA_R6_pit_shifted_returns.csv
ExpA_R6_pit_shifted_weights.csv
ExpA_R7_pit_shifted_returns.csv
ExpA_R7_pit_shifted_weights.csv
```

Primary upstream directory:

```text
results_runpod/phase17/step1/
```

Fallback paths exist in `scripts/run_phase18_paper_safe_ablation.py`, but a clean reimplementation should use the PIT-shifted files above when available.

## 7. Neural BL-CVaR Model Logic

The neural model does not directly represent the final Phase 19 overlay. It creates upstream monthly weights through a BL-CVaR allocator.

Core files:

```text
run_walkforward.py
src/models.py
src/optimization.py
src/loss.py
src/trainer.py
```

Default walk-forward settings:

```text
model_type: gru
hidden_dim: 32
omega_mode: learnable
sigma_mode: prior
lambda_risk: 2.0
regime_dim: 4
dist_type: t
t_df: 5.0
seq_length: 12
oos_start: 2016-07-31
test_window_months: 24
```

### 7.1 Encoder

Monthly sequence input:

```text
X[t-11:t] -> GRU encoder -> hidden vector h_t
```

The encoder summarizes trailing monthly information into hidden features.

### 7.2 Learned Black-Litterman Views

The neural heads generate:

```text
Q: view return vector
P: diagonal picking matrix
Omega: view uncertainty matrix
```

Implementation shape:

```text
q_input = concat(hidden_features, regime_probs, dd_state)
Q = tanh(head_q(q_input))
P_diag = sigmoid(head_p_diag(hidden_features))
P = diag(P_diag)
```

Omega modes:

```text
learnable: Omega_diag = softplus(head_omega_diag(hidden)) + 1e-6
formula:   Omega_diag = tau * P_diag^2 * diag(Sigma) + 1e-6
hybrid:    Omega_diag = alpha * tau * P_diag^2 * diag(Sigma) + 1e-6
```

Important wording:

```text
Black-Litterman does not generate views. The neural encoder generates P, Q, and Omega. Black-Litterman combines those learned views with the prior.
```

### 7.3 Black-Litterman Posterior

Prior:

```text
pi: prior expected return
Sigma: prior covariance
tau: 0.05
```

Posterior formula:

```text
posterior_precision = inv(tau * Sigma) + P' inv(Omega) P
Sigma_BL = inv(posterior_precision)
mu_BL = Sigma_BL * [inv(tau * Sigma) pi + P' inv(Omega) Q]
```

Final covariance mode:

```text
sigma_mode = prior
```

Meaning:

```text
The optimizer receives mu_BL, but covariance is usually the prior Sigma, not the full posterior Sigma_BL.
```

This should be described as a stability choice, not as full posterior covariance optimization.

### 7.4 CVaR Optimization Layer

Core file:

```text
src/optimization.py
```

The optimization layer converts posterior expected returns into portfolio weights.

Mean-CVaR transformation:

```text
R_adj = R + mu / lambda_risk
min CVaR(-R_adj * w)
```

Equivalent interpretation:

```text
maximize mu'w - lambda_risk * CVaR(w)
```

Distribution:

```text
t-distribution scenario engine by default
```

Fallback:

```text
If cvxpylayers fails, the implementation falls back to an approximate allocation path.
```

### 7.5 Training Loss

Core losses:

```text
DecisionAwareLoss
SharpeLoss
PathAwareMDDLoss feedback mode
```

Decision-aware objective:

```text
loss = -return + eta * risk + turnover_cost + lambda_dd * drawdown_penalty
```

Regime-aware scaling:

```text
Crisis probability increases risk penalty, turnover restraint, and drawdown penalty.
```

Important limitation:

```text
The final Phase 19 performance is materially influenced by the post-training execution overlay. Do not claim that the neural loss alone produces the final result.
```

## 8. Phase 19 Execution Overlay

Core file:

```text
scripts/run_phase18_nonleveraged_v2_benchmark.py
```

Frozen evaluator file:

```text
scripts/evaluate_phase19_frozen.py
```

Main overlay function:

```text
simulate_overlay_v2_strategy(...)
```

Inputs:

```text
ctx.w6: R6 monthly weights
ctx.w7: R7 monthly weights
ctx.r6: R6 monthly returns
ctx.r7: R7 monthly returns
ctx.daily_by_month: daily returns by month for stop-loss simulation
ctx.pit_regime: shifted PIT regime probabilities
overlay_config: frozen Phase 19 config
```

Output semantics:

```text
returns.csv: realized monthly returns
weights.csv: realized average executed monthly weights
diagnostics.csv: state and execution diagnostics
```

Weights are not merely pre-stop target weights. They are realized average executed monthly weights after stop/reentry logic.

## 9. Frozen Overlay Components

The frozen config contains these active or explicit components:

```text
mix
sleeve
s1
s3
stop
expert
tilt with zero strength
srb: null
```

### 9.1 Mix Layer

Purpose:

```text
Blend R6 and R7 sleeves based on trailing performance and similarity.
```

Frozen mode:

```text
hard mix
base_mix: 0.50
high_mix: 0.65
high_threshold: 0.80
lookback: 3 months
```

### 9.2 Sleeve Layer

Purpose:

```text
Allocate growth, defensive, and cash budgets after regime and execution adjustments.
```

Uses:

```text
cash_bull
cash_sideways
cash_correction
cash_crisis
similarity threshold
```

### 9.3 S1 Vol Target Layer

Purpose:

```text
Scale risk budget based on trailing realized volatility and regime target volatility.
```

Frozen features:

```text
base_target_vol: 10%
bull_scale: 1.2
crisis_scale: 0.7
correction_alpha: 0.5
lookback: 3 months
gross_cap: 1.0
allow_leverage: false
```

### 9.4 S3 Similarity/Conviction Layer

Purpose:

```text
Adjust risk budget when R6/R7 agreement or similarity is high.
```

Frozen behavior:

```text
threshold: 0.82
high: 1.30
low: 0.85
```

Known caveat:

```text
The no_s3 ablation had slightly better Sharpe and MDD. S3 is a candidate for simplification in the next architecture.
```

### 9.5 SRB Regime Budget Layer

Frozen status:

```text
srb: null
```

Known caveat:

```text
SRB is intentionally removed in the best frozen candidate. Do not reintroduce it unless a new validation design justifies it.
```

### 9.6 Expert Router

Purpose:

```text
Specialist routing for inflation and crisis conditions.
```

Activity in best model:

```text
expert_active_rate: 1.0
avg_expert_activation: 0.6122
expert_crisis_rate: 0.5175
expert_inflation_crisis_rate: 0.4737
```

Interpretation:

```text
The expert router is materially important. no_expert reduces Sharpe and return and worsens MDD.
```

### 9.7 Stop/Reentry State Machine

Purpose:

```text
Control intramonth drawdowns using daily returns and stateful reentry.
```

Frozen stop behavior:

```text
soft_sl_thresh: -2.2%
hard_sl_thresh: -4.0%
soft_growth_frac: 0.60
hard_growth_frac: 0.25
reentry_mode: portfolio
reentry_thresh: 0.6%
reentry_fraction: 0.85
reentry_confirm_days: 3
switch_cooldown_days: 4
monthly_turnover_budget: 0.0015
```

Known effect:

```text
no_stop fails the triple target because MDD breaches -10%.
```

Reimplementation rule:

```text
The evaluator must simulate from the frozen full-period start before slicing subperiod outputs. Starting directly at a subperiod changes stop/reentry and trailing state.
```

## 10. State Warm-Up Rule

The frozen evaluator implements state warm-up.

Example:

```text
If requested output period is 2025-01-31 to 2025-12-31,
simulate internally from 2016-07-31 to 2025-12-31,
then slice outputs to 2025 only.
```

Reason:

```text
The overlay depends on ret_history, previous end weights, trailing R6/R7 performance, realized volatility, drawdown state, and stop/reentry state.
```

Without warm-up, subperiod metrics are not comparable to the official subperiod analysis.

## 11. Single-Config Evaluation Commands

Create frozen config:

```powershell
python scripts/create_phase19_frozen_config.py
```

Full reproduction:

```powershell
python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --start 2016-07-31 `
  --end 2025-12-31 `
  --daily-returns-path results_runpod/phase19_structural_v2_current_upstream_local_v1/cache/daily_returns.csv
```

Validate full reproduction:

```powershell
python scripts/validate_phase19_frozen_outputs.py `
  --result-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --expected-source-metrics
```

Pseudo-holdout style audit:

```powershell
python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/pseudo_holdout_2024_2025 `
  --start 2024-01-31 `
  --end 2025-12-31 `
  --daily-returns-path results_runpod/phase19_structural_v2_current_upstream_local_v1/cache/daily_returns.csv
```

Robustness:

```powershell
python scripts/run_phase19_frozen_robustness.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/robustness `
  --daily-returns-path results_runpod/phase19_structural_v2_current_upstream_local_v1/cache/daily_returns.csv `
  --bootstrap-samples 2000
```

## 12. Validator Contract

Validator:

```text
scripts/validate_phase19_frozen_outputs.py
```

Required files:

```text
returns.csv
weights.csv
diagnostics.csv
metrics.json
manifest.json
```

Validation checks:

```text
monthly dates sorted
no duplicate return dates
no NaN or infinite returns
weights row count equals returns row count
weights are numeric
long-only weights
weight sums close to 1.0
diagnostics include stop and turnover columns
metrics recomputed from returns match metrics.json
PIT manifest referenced in output manifest
```

Expected status:

```text
PASS
```

## 13. Reimplementation Acceptance Criteria

A reimplementation is considered correct only if all conditions below hold.

Full reproduction:

```text
Sharpe diff <= 0.005
Annual return diff <= 0.0005
Annual volatility diff <= 0.0005
MDD diff <= 0.0005
Validation report status == PASS
```

Exact current target:

```text
Sharpe: 1.1563761185424786
Annual return: 0.12083101000383883
Annual volatility: 0.10449109772012315
MDD: -0.09056451697758347
```

## 14. Known Limitations

1. The structural v2 candidate was selected through same-OOS structural search.
2. The result is a reproducible frozen result, not an unbiased estimate by itself.
3. Final performance depends heavily on the Phase 19 overlay, not only the neural BL-CVaR upstream model.
4. The stop/reentry logic uses daily returns inside a monthly strategy, so execution timing assumptions must be described clearly.
5. `sigma_mode='prior'` means the optimizer generally uses prior covariance, not posterior covariance.
6. `Q=tanh(...)` may not be fully calibrated in monthly return units.
7. `srb` is removed and `tilt` has zero strength in the frozen best, so they should not be presented as active performance drivers.

## 15. Thesis-Safe Description

Use this wording:

```text
The current Phase 19 system is a reproducible frozen decision-aware allocation pipeline. Neural BL-CVaR upstream models generate monthly base allocations, while a point-in-time HMM regime signal and execution-aware overlay determine realized average monthly weights through volatility targeting, expert routing, and stateful stop/reentry logic. The frozen candidate satisfies the triple objective over 2016-2025 and remains robust through a 20 bps cost stress, but the result should be interpreted with same-OOS selection and bootstrap uncertainty caveats.
```

