# Phase 19 Structural Improvement Plan

작성일: 2026-07-03

목표는 현재 `PHASE19_FINAL_FROZEN_V1`을 무작정 튜닝하는 것이 아니라, 구조적으로 더 강한 시스템으로 발전시키는 것이다. 특히 다음 3개 지표를 동시에 매우 강한 수준으로 끌어올리는 것을 stretch target으로 둔다.

| Metric | Current Frozen V1 | Strong Target | Very Strong Stretch |
|---|---:|---:|---:|
| Sharpe | 1.156 | 1.30+ | 1.50+ |
| Annual return | 12.08% | 12%+ | 12%+ |
| MDD | -9.06% | -8.5% 이내 | -8.0% 이내 |

핵심 판단:

```text
현재 구조를 같은 OOS에서 더 세게 튜닝하면 숫자는 좋아질 수 있지만 과최적화 리스크가 커진다. 매우 강한 결과를 방어 가능하게 만들려면 단일 overlay 튜닝이 아니라 diversified sleeve ensemble + PIT meta-allocator 구조가 필요하다.
```

## 1. Non-Negotiable Rules

다음 규칙은 개선 작업 전체에서 반드시 지킨다.

1. Frozen V1은 baseline으로 보존한다.
2. 기존 `PHASE19_FINAL_FROZEN_V1` config를 직접 수정하지 않는다.
3. 새 구조는 `PHASE20_*` 이름으로 분리한다.
4. 같은 OOS 전체를 보고 parameter를 반복 조정하지 않는다.
5. 모든 candidate는 단일 config로 freeze된 뒤 평가한다.
6. 2016-2023 selection, 2024-2025 validation, 2026 forward evaluation을 분리한다.
7. 성능 개선은 Sharpe만이 아니라 return, MDD, turnover, cost stress, bootstrap stability로 판단한다.
8. 실패한 holdout 결과를 보고 parameter를 재튜닝하지 않는다.

## 2. Target Architecture

새 구조의 핵심은 현재 BL-CVaR + overlay를 하나의 sleeve로 격하하고, 여러 독립 수익원과 방어 수단을 meta-allocator가 조합하는 것이다.

```text
                 ┌──────────────────────┐
                 │ PIT data and features │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Regime v2 probability │
                 └──────────┬───────────┘
                            │
        ┌───────────────────┼────────────────────┐
        │                   │                    │
┌───────▼────────┐  ┌───────▼────────┐   ┌───────▼────────┐
│ BL-CVaR sleeve │  │ Momentum sleeve│   │ Defensive sleeve│
└───────┬────────┘  └───────┬────────┘   └───────┬────────┘
        │                   │                    │
┌───────▼────────┐  ┌───────▼────────┐   ┌───────▼────────┐
│ Inflation sleeve│ │ Crisis trend    │   │ Cash/T-bill     │
└───────┬────────┘  └───────┬────────┘   └───────┬────────┘
        └───────────────────┼────────────────────┘
                            │
                 ┌──────────▼───────────┐
                 │ PIT meta-allocator    │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Execution risk layer  │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Final monthly weights │
                 └──────────────────────┘
```

## 3. New Module Layout

Recommended new files:

```text
src/phase20/
  __init__.py
  data_contract.py
  sleeve_base.py
  sleeves_bl_cvar.py
  sleeves_momentum.py
  sleeves_defensive.py
  sleeves_inflation.py
  sleeves_crisis_trend.py
  regime_v2.py
  meta_allocator.py
  execution_risk.py
  evaluation.py

configs/phase20/
  phase20_sleeve_ensemble_v1.yaml
  phase20_meta_allocator_v1.yaml

scripts/
  create_phase20_frozen_config.py
  evaluate_phase20_frozen.py
  validate_phase20_outputs.py
  run_phase20_selection.py
  run_phase20_forward_eval.py

results_phase20/
  phase20_sleeve_ensemble_v1/
```

## 4. Phase A: Diagnostic Before Any New Model

목적:

```text
현재 모델의 Sharpe와 MDD를 깎는 월을 먼저 찾는다.
```

Required analysis:

1. Worst 20 monthly returns.
2. Worst drawdown episodes.
3. Volatility spike months.
4. Months where R6 and R7 disagreed.
5. Months where stop-loss helped.
6. Months where stop-loss hurt.
7. Asset-level contribution by month.
8. Regime state during losses.
9. Turnover cost contribution.
10. Opportunity cost of de-risking.

Output:

```text
results_phase20/diagnostics/current_v1_loss_attribution.csv
results_phase20/diagnostics/current_v1_drawdown_episodes.csv
docs/phase20_current_v1_failure_modes.md
```

Acceptance:

```text
Do not build Phase 20 until the top 5 recurring failure modes are named.
```

Likely failure modes to verify:

1. Hard stop/reentry path dependency.
2. Too much risk during early drawdown.
3. Missed re-risking after recovery.
4. Inflation/crisis response too coarse.
5. BL view confidence not calibrated.

## 5. Phase B: Sleeve Ensemble

The current system should become one sleeve, not the entire portfolio.

### 5.1 Sleeve 1: Current BL-CVaR Core

Definition:

```text
Use PHASE19_FINAL_FROZEN_V1 monthly weights/returns as the core sleeve.
```

Role:

```text
Main return engine.
```

Expected behavior:

```text
Return around 12%, Sharpe around 1.15, MDD around -9%.
```

### 5.2 Sleeve 2: Cross-Asset Momentum

Purpose:

```text
Boost return in persistent trend regimes.
```

Candidate rules:

```text
12-month momentum excluding most recent month
6-month momentum variant
Top-k assets with volatility scaling
Long-only, max asset cap 25%
Cash fallback if breadth is weak
```

Risk controls:

```text
vol target 8% to 10%
max monthly turnover
skip assets with negative absolute trend
```

Reason:

Momentum already showed high return in existing benchmark, but drawdown was too high. It should be a sleeve, not the whole portfolio.

### 5.3 Sleeve 3: Defensive HRP/Risk-Parity

Purpose:

```text
Reduce volatility and MDD without killing all return.
```

Candidate rules:

```text
HRP over 13 assets
inverse vol with cap
minimum variance with shrinkage
defensive-only subset version
```

Role:

```text
Low-vol ballast used when regime risk rises.
```

Important:

Existing HRP had high Sharpe but too low return. It is useful as a stabilizer, not a standalone winner.

### 5.4 Sleeve 4: Inflation/Commodity Sleeve

Purpose:

```text
Improve 2022-style inflation tightening behavior.
```

Candidate exposures:

```text
commodities
gold
energy-sensitive assets if available
short/intermediate T-bills
inflation trend proxy
```

Trigger:

```text
inflation proxy rising
bond trend weak
commodity trend positive
dollar or rate stress signal
```

### 5.5 Sleeve 5: Crisis Trend/Defensive Sleeve

Purpose:

```text
Replace some hard stop-loss behavior with smoother crisis protection.
```

Candidate rules:

```text
equity trend below moving average -> reduce equity beta
realized correlation spike -> increase defensive sleeve
vol-of-vol spike -> reduce risky budget
drawdown acceleration -> staged de-risk
```

Role:

```text
Lower MDD and reduce need for abrupt stop/reentry.
```

## 6. Phase C: PIT Meta-Allocator

The meta-allocator decides sleeve weights using only information available at decision time.

Inputs:

```text
trailing sleeve returns
trailing sleeve volatility
trailing sleeve drawdown
rolling sleeve correlation
PIT HMM regime probabilities
macro regime v2 probabilities
current portfolio drawdown
turnover from previous sleeve weights
```

Output:

```text
monthly sleeve weights
```

Constraints:

```text
sum weights = 1
long-only sleeves
max sleeve cap
min defensive allocation under crisis
max turnover
```

Initial non-ML allocator:

```text
score_i = trailing_return_i / volatility_i
score_i -= drawdown_penalty_i
score_i -= correlation_crowding_penalty_i
score_i += regime_bonus_i
softmax(score / temperature)
apply caps and turnover smoothing
```

Later ML allocator:

```text
small ridge/logistic model
or shallow neural gating model
trained only inside selection window
```

Do not start with a large neural allocator. A simple transparent allocator is more defensible.

## 7. Phase D: Regime v2

Current regime is useful but too narrow for a very strong target.

### 7.1 Add Feature Groups

Risk:

```text
SPY return
realized volatility
VIX
realized correlation
drawdown speed
```

Rates:

```text
yield curve slope
intermediate bond momentum
long bond momentum
rate volatility proxy
```

Credit:

```text
credit spread proxy if available
high yield vs treasury relative trend if available
```

Inflation:

```text
commodity trend
gold trend
inflation ETF proxy if available
energy proxy if available
```

Liquidity:

```text
BIL/T-bill return
dollar proxy if available
cross-asset correlation spike
```

### 7.2 Regime Models to Compare

Candidate models:

```text
current 4-state hierarchical HMM
HMM with expanded features
Gaussian mixture model with PIT refit
hidden semi-Markov approximation through duration features
simple rule-based regime score
```

Selection principle:

```text
Choose the regime model that improves allocation decisions, not the one with prettiest labels.
```

Validation:

```text
Regime labels must be generated point-in-time.
No same-month future macro data.
No backfill from future dates.
```

## 8. Phase E: BL View Calibration Upgrade

Problem:

```text
Current Q uses tanh output and may not be calibrated directly in monthly excess return units.
```

Upgrade plan:

1. Log current `Q`, `P`, `Omega`, `mu_prior`, `mu_bl`, final weights.
2. Convert Q target to monthly excess return forecast.
3. Train view head with auxiliary forecast calibration loss.
4. Estimate Omega from rolling residual error or quantile calibration.
5. Add relative views, not only diagonal asset views.
6. Compare `sigma_mode=prior` vs `sigma_mode=residual`.
7. Reject upgrades that improve full sample but fail holdout.

Acceptance:

```text
Calibration plot improves.
Forecast residual uncertainty aligns with Omega.
Holdout Sharpe improves without MDD worsening.
```

## 9. Phase F: CVaR Scenario Engine Upgrade

Problem:

```text
Short 12-month covariance windows are noisy for tail-risk optimization.
```

Scenario upgrades:

```text
EWMA covariance with shrinkage
historical block bootstrap scenarios
regime-conditioned scenarios
stress scenario injection for 2020 and 2022-like months
t-copula scenario generator
```

Optimizer upgrades:

```text
transaction-cost-aware objective
turnover budget constraint
group exposure constraints
max contribution-to-risk constraint
```

Acceptance:

```text
Lower realized volatility and MDD without reducing annual return below 12%.
```

## 10. Phase G: Execution Risk Layer v2

Current stop-loss is essential but path-dependent.

Replace part of hard stop behavior with continuous drawdown risk budgeting:

```text
DD 0% to -3%: normal budget
DD -3% to -5%: mild de-risk
DD -5% to -7%: defensive sleeve increase
DD worse than -7%: crisis budget
```

Reentry should depend on:

```text
portfolio recovery
volatility normalization
correlation normalization
regime improvement
positive breadth
```

Acceptance:

```text
no_stop still fails, but execution_v2 has lower MDD than current stop with equal or better Sharpe.
```

## 11. Phase H: Validation Design

Main selection design:

```text
Training/upstream model development: pre-2016 plus walk-forward folds
Architecture selection: 2016-07-31 to 2023-12-31
Frozen validation: 2024-01-31 to 2025-12-31
Forward evaluation: 2026 YTD and beyond
```

Evaluation windows:

```text
full sample
pre-COVID expansion
COVID/recovery
inflation tightening
post-2023
calendar 2025
2026 forward
```

Benchmark set:

```text
SPY buy-and-hold
60/40 SPY/IEF
Equal Weight 13
Inverse Vol 13
Minimum Variance 13
HRP 13
Permanent Portfolio
All Weather Simple
Top-3 Momentum
Current PHASE19_FINAL_FROZEN_V1
```

Statistical checks:

```text
block bootstrap
PSR
DSR
SPA or White Reality Check
factor regression CAPM, FF3, FF5, FF5+MOM
cost stress 0, 5, 10, 20, 50 bps
turnover and capacity checks
```

## 12. Acceptance Gates

### Gate 1: Reproducibility

```text
All scripts run from clean commands.
All outputs have manifest files.
All validators PASS.
```

### Gate 2: Strong Improvement

Minimum acceptable improvement over Frozen V1:

```text
Sharpe >= 1.30
Annual return >= 12%
MDD >= -8.5%
20bps cost stress triple == True
No benchmark or ablation leakage
```

### Gate 3: Very Strong Stretch

Very strong target:

```text
Sharpe >= 1.50
Annual return >= 12%
MDD >= -8.0%
20bps cost stress triple == True
Bootstrap triple success materially higher than Frozen V1
2024-2025 frozen validation passes
```

### Gate 4: Thesis-Safe Upgrade

Only promote Phase 20 over Phase 19 if:

```text
It beats Frozen V1 on validation, not just full sample.
It has lower or equal MDD.
It has lower or equal turnover-adjusted fragility.
It survives 20bps cost.
It remains interpretable enough to defend.
```

## 13. Implementation Order

Recommended sequence:

1. Write current failure-mode diagnostic scripts.
2. Freeze current V1 as baseline in Phase 20 benchmark harness.
3. Implement sleeve interface and deterministic sleeve outputs.
4. Implement momentum sleeve.
5. Implement defensive HRP/risk-parity sleeve.
6. Implement inflation/crisis sleeves.
7. Implement transparent PIT meta-allocator.
8. Run selection only on 2016-2023.
9. Freeze winning Phase 20 config.
10. Evaluate once on 2024-2025.
11. Run robustness and factor tests.
12. Decide whether Phase 20 replaces Phase 19 or remains future work.

## 14. First Concrete Experiment

The first experiment should be intentionally simple:

```text
PHASE20_EXP01_STATIC_SLEEVE_BLEND
```

Sleeves:

```text
60% PHASE19_FINAL_FROZEN_V1
20% Top-3 Momentum with vol target
20% HRP defensive sleeve
```

Rules:

```text
monthly rebalance
long-only
no leverage
10bps cost
same asset universe
state warm-up
```

Why this first:

```text
If a simple diversified blend cannot improve Sharpe and MDD, a complex meta-allocator is unlikely to be robust. If it improves, then dynamic sleeve allocation is worth building.
```

Expected outcome:

```text
Return may slightly fall or stay near 12%.
Volatility should fall.
MDD should improve.
Sharpe should move toward 1.25-1.35.
```

## 15. Second Concrete Experiment

```text
PHASE20_EXP02_REGIME_AWARE_SLEEVE_BLEND
```

Rules:

```text
Bull: higher BL-CVaR and momentum
Sideways: balanced BL-CVaR and defensive
Correction: defensive and crisis trend increase
Crisis: defensive, cash, and crisis trend dominate
Inflation signal: inflation sleeve increase
```

Acceptance:

```text
Must beat static blend on MDD without sacrificing more than 50 bps annual return.
```

## 16. Third Concrete Experiment

```text
PHASE20_EXP03_META_ALLOCATOR
```

Inputs:

```text
trailing 3/6/12 month sleeve return
trailing volatility
current drawdown
PIT regime probabilities
rolling cross-sleeve correlation
turnover from previous sleeve weights
```

Model:

```text
transparent score allocator first
ridge/logistic allocator second
neural allocator only if simple models fail
```

Acceptance:

```text
Selection-period improvement must persist in validation.
```

## 17. Research Claim If Successful

If Phase 20 succeeds, the thesis claim becomes stronger:

```text
The research contribution is not merely a neural BL-CVaR optimizer, but a decision-aware multi-sleeve allocation framework where neural BL-CVaR, trend, defensive, and macro-regime sleeves are combined by a point-in-time meta-allocator under execution and drawdown constraints.
```

This is stronger and more defensible than:

```text
We tuned one strategy until it passed Sharpe 1.5.
```

## 18. Stop Conditions

Stop the structural improvement attempt if:

```text
Validation Sharpe does not exceed 1.30.
MDD does not improve versus Frozen V1.
20bps cost stress fails.
Bootstrap triple success does not improve.
The architecture becomes too complex to explain.
The result depends on one or two months only.
```

In that case, keep `PHASE19_FINAL_FROZEN_V1` as thesis main result and present Phase 20 as future work.

