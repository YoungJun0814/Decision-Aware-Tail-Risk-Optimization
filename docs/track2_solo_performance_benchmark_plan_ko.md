# Track 2 Solo Performance and Benchmark-Dominance Plan

작성일: 2026-07-13
문서 버전: 1.0
상태: Active execution plan
개발 인원: 1명
우선 목표: 전통적 포트폴리오 방법론 대비 검증 가능한 비용 차감 성과 우위

## 0. 문서 역할과 우선순위

이 문서는 혼자 실제로 완수할 Track 2의 활성 실행계획이다.

문서 간 역할:

```text
track2_solo_performance_benchmark_plan_ko.md
  실제 범위, 순서, 성과 기준, 일정

track2_applied_validation_implementation_plan_ko.md
  이론·기술 정확성의 master contract

track2_plan_theoretical_technical_audit_ko.md
  현재 코드와 계획의 위험 근거

phase19_final_frozen_v1_report.md
  교체하지 않는 retrospective incumbent 기록
```

충돌 시 다음 규칙을 따른다.

1. 구현 범위와 순서는 Solo plan이 우선한다.
2. PIT, 비용, 통계, optimizer 정확성은 master contract를 축소하지 않는다.
3. Phase 19 결과와 기존 benchmark 결과는 retrospective 참고 자료다.
4. 성능이 좋다는 이유로 causal/reproducibility Gate를 생략하지 않는다.

## 1. 프로젝트 헌장

### 1.1 한 문장 목표

> 동일한 point-in-time 데이터, 자산 유니버스, 거래시점, 비용과 제약에서 전통적 포트폴리오 방법론보다 비용 차감 투자자 효용이 높고 tail-risk가 통제되는 long-only 포트폴리오 최적화 시스템을 혼자 완성한다.

### 1.2 최적화 목표

개념적 목표:

```text
maximize expected net investor utility

subject to:
  long-only and no leverage
  budget and concentration limits
  turnover and liquidity limits
  one primary tail-risk constraint
  exact causal information and execution clock
```

Sharpe, CAGR, MDD를 동시에 직접 최대화하지 않는다. 세 지표는 서로 종속되고 MDD는 단일 경로에 강하게 의존한다. 모델 선택의 primary metric은 사전등록 utility이며, Sharpe/CAGR/MDD는 해석과 guardrail에 사용한다.

### 1.3 비목표

이번 Solo 프로젝트에서 필수로 하지 않는다.

- 일반 경제이론 또는 minimax lower-bound 증명
- 시장균형과 사회적 후생 분석
- 5개 이상의 외부시장
- neural meta-allocator
- 대규모 multi-sleeve tournament
- 모든 종류의 DRO/conformal 방법 동시 구현
- 수천 개 hyperparameter grid
- 기존 `2016-2025` 성과를 더 좋게 보이도록 반복 튜닝

Track 1 연구는 별도 프로젝트로 유지한다.

## 2. 기본 투자 Mandate

아래 값은 Solo v1의 제안 기본값이다. 잠긴 결과를 보기 전에 `solo_v1_preregistration.yaml`에서 한 번 확정한다.

```yaml
mandate:
  base_currency: USD
  universe: project_13_assets
  assets:
    - SPY
    - QQQ
    - XLV
    - XLP
    - XLE
    - TLT
    - IEF
    - GLD
    - VNQ
    - TIP
    - DBC
    - ACWX
    - BIL
  allocation_frequency: monthly
  daily_layer: risk_governor_only
  long_only: true
  leverage_allowed: false
  shorting_allowed: false
  research_cost_model:
    type: uniform_all_in_linear
    base_bps_per_one_way_turnover: 10
    stress_bps: [0, 5, 10, 20, 50]
  practical_cost_model:
    type: asset_specific_spread_slippage_impact
    double_count_uniform_bps: false
  default_non_cash_asset_cap: 0.35
  asset_cap_overrides:
    BIL_normal_allocator: 0.35
    BIL_risk_governor_override: 1.00
  group_caps:
    equity:
      assets: [SPY, QQQ, XLV, XLP, XLE, ACWX]
      upper: 0.70
    rates:
      assets: [TLT, IEF, TIP]
      upper: 0.70
    real_assets:
      assets: [VNQ, GLD, DBC]
      upper: 0.50
    cash:
      assets: [BIL]
      upper: 1.00
  minimum_cash_weight: 0.00
  monthly_one_way_turnover_cap: 0.30
  turnover_cap_sensitivity: [0.20, 0.50]
  reference_aum_usd: 1000000
  capacity_sensitivity_aum_usd: [1000000, 10000000, 100000000]
  primary_utility: CRRA
  gamma_primary: 5
  gamma_sensitivity: [2, 10]
  primary_tail_measure: ES
  es_alpha: 0.95
  es_horizon: 1_month
  path_risk_diagnostics:
    - CDaR_95
    - MDD
    - time_under_water
```

비현금 자산 cap 35%는 경제 법칙이 아니라 현재 99% 위험자산 집중 문제를 방지하는 운영 기본값이다. `25/35/50%`는 development sensitivity로 보고하되 locked 결과로 선택하지 않는다. 일반 월별 allocator에서는 BIL도 35% cap을 적용해 risk-only benchmark가 현금으로 퇴화하는 것을 방지한다. 사전 정의한 risk-governor `DERISK` 상태에서만 BIL 100%까지 override할 수 있으며 cash weight, opportunity cost와 trigger를 별도 보고한다.

Group taxonomy는 겹치지 않게 고정했다. Group cap도 성능을 보고 바꾸지 않는다. 투자 mandate가 변경되면 새 protocol version으로 올린다.

Turnover cap 30%도 Solo v1의 제안 기본값이며 locked 결과 전에 확정한다. 실무 비용모형은 reference AUM에서 계산하고 AUM sensitivity로 capacity를 별도 보고한다.

### 2.1 현재 Incumbent의 출발점

Phase 19 Frozen V1은 다음 정도의 retrospective 성과를 보였다.

```text
2016-07 to 2025-12, 114 months
10bp legacy comparison cost
CAGR approximately 12.17%
zero-rate Sharpe-like metric 1.156
BIL-proxy excess-return Sharpe approximately 0.962
MDD approximately -9.06%
maximum single-asset weight approximately 99.7%
```

즉 수익률과 MDD 경로는 유망하지만 표준 초과수익 Sharpe, concentration, selection bias, source reproducibility가 해결되지 않았다. Solo 프로젝트는 이 숫자를 더 튜닝하는 것이 아니라 같은 성과 균형을 전통 방법보다 더 신뢰할 수 있게 재현하는 것이 목표다.

### 2.2 Locked external-domain 계약

현재 13자산과 이미 확인한 날짜 구간은 모두 retrospective다. 따라서 Solo v1의 확인용 자료는 알려진 history의 마지막 몇 년을 임의로 떼는 방식이 아니라, S0에서 정의하고 S7 동결 전까지 수익률을 내려받지 않는 별도 자산 도메인으로 둔다.

```yaml
locked_external_domain:
  selection_basis: instrument_metadata_only
  base_currency: USD
  return_convention: unhedged_USD_total_return
  disjoint_risky_instruments_from_main: true
  main_exposure_clone_only_domain_prohibited: true
  minimum_distinct_market_regions: 2
  required_sleeves: [equity, rates, real_assets, cash]
  required_benchmark_roles: [equity_core, rates_intermediate, rates_long, gold, cash]
  preferred_evaluation_months_after_warmup: 120
  hard_minimum_evaluation_months_after_warmup: 60
  access_mode: delayed_download_until_winner_freeze
  evaluations_per_protocol_version: 1
```

S0에서 다음을 결과 열람 전에 커밋한다.

1. 정확한 instrument identifier, sleeve mapping, 거래소, 통화와 total-return source
2. 상장기간·유동성·자료가용성만을 사용한 포함·제외 규칙
3. 고정된 대체 instrument 우선순위와 data-quality rejection rule
4. 다운로드 query, raw snapshot hash 절차와 최초 접근 로그
5. 외부 도메인에서 허용되는 rolling refit와 금지되는 재튜닝의 경계

동결 대상은 한 번 학습된 weight 파일이 아니라 전체 알고리즘이다. Feature schema, asset-role mapping, training window, calibration, optimizer, fallback, hyperparameter와 seed aggregation을 고정한 뒤, 외부 도메인의 각 의사결정 시점에서 그때까지의 과거만 사용해 동일 절차를 rolling refit할 수 있다. 결과를 본 뒤 lookback, cap, feature, universe 또는 benchmark를 바꾸면 `Solo v1` 확인 결과는 폐기되고 새 protocol version으로 시작한다.

Ticker별 embedding이나 고정된 13개 ticker 순서에 의존해 외부 자산에 적용할 수 없는 모델은 external-domain 검증 후보가 될 수 없다. 최종 후보는 순열 불변 asset-level 입력과 사전등록 sleeve metadata로 작동해야 한다. 평가 가능 월이 120개월 미만이면 효과크기와 불확실성은 보고하되 강한 통계적 지배 주장은 낮춘다. 60개월 미만이면 확인평가로 인정하지 않고 prospective evidence를 기다린다.

## 3. 성공의 공식 정의

### 3.1 Primary benchmark

통계적 primary benchmark는 각 도메인의 동일한 eligible assets에 월별로 균등 투자하는 `1/N`이다. Main universe에서는 13자산이고 external domain에서는 사전등록된 `N`을 그대로 사용한다.

선정 이유:

- 기대수익이나 covariance 추정이 필요 없다.
- 동일 universe를 사용해 정보 우위를 제거한다.
- estimation error가 큰 최적화 모델이 OOS에서 넘기 어려운 강한 기준이다.
- 모델이 복잡성을 정당화하려면 최소한 1/N보다 나아야 한다.

60/40은 중요한 practical reference지만 동일 13자산 최적화 문제의 primary statistical benchmark로 사용하지 않는다.

이번 프로젝트의 공식 성능 목표는 `강한 성공`이다. `최소 프로젝트 성공`은 과학적으로 유효한 완료 기준이지만, 이 단계에서는 “전통 방법론 전체보다 우월하다”고 주장하지 않는다.

### 3.2 Primary estimand

월별 순수익 gross wealth를 다음처럼 둔다.

```text
G_model,t = 1 + R_model,t_net
G_1N,t    = 1 + R_1N,t_net
```

CRRA utility:

```text
u(G) = (G^(1-gamma) - 1) / (1-gamma), gamma != 1
```

Primary paired differential:

```text
d_t = u(G_model,t) - u(G_1N,t)
Delta_U = E[d_t]
```

Primary claim:

```text
H0: Delta_U <= 0
H1: Delta_U > 0
```

### 3.3 최소 프로젝트 성공

모든 조건을 만족해야 한다.

1. End-to-end PIT, manifest, future-mutation, solver test 통과
2. One-shot locked external-domain evaluation에서 `Delta_U > 0`
3. Annualized CRRA CE가 1/N보다 최소 `0.50 percentage point` 높음
4. Model이 mandatory traditional panel의 net-utility Pareto frontier에 포함
5. MDD/ES/CDaR가 사전등록 non-inferiority margin을 위반하지 않음
6. Non-cash single-asset cap과 모든 운영 제약 만족
7. 20bp cost stress에서 1/N 대비 utility 우위 방향 유지
8. Unresolved optimizer failure 0회

제안 risk non-inferiority margin:

```text
|MDD_model| <= |MDD_1N| + 0.02
ES95_loss_model <= 1.10 * ES95_loss_1N
CDaR95_loss_model <= 1.10 * CDaR95_loss_1N
```

이 margin은 locked 결과를 보기 전에 mandate에 맞춰 최종 확정한다.

### 3.4 강한 성공

최소 성공에 더해 다음을 만족한다.

아래 순위와 검정은 locked external-domain의 공통 평가월을 기준으로 하며, main-universe nested WFV는 방향과 기제의 재현을 뒷받침하는 자료로 사용한다.

1. Mandatory same-universe panel에서 primary net CE 1위
2. Standard excess Sharpe가 1/N보다 최소 `0.10` 높음
3. Model Confidence Set에서 best set에 포함
4. Full registered family를 고려한 SPA/Reality Check 또는 stepwise inference가 우위를 지지
5. Locked external universe에서도 utility differential 방향이 양수
6. 20bp 비용에서 Pareto frontier 유지

### 3.5 매우 강한 성공

강한 성공에 더해 다음을 만족한다.

1. Model Confidence Set에서 단독 또는 가장 작은 best set에 포함
2. 1/N과 주요 전통전략에 대한 simultaneous utility-difference interval이 0보다 큼
3. Prospective shadow 기간에서도 benchmark 대비 signal·cost·risk 동작이 유지
4. Factor alpha가 양수이고 불확실성을 고려해도 경제적으로 의미 있음

통계 power가 부족하면 단독 best를 입증하지 못할 수 있다. 이 경우 `경쟁력 있음`과 `통계적으로 지배함`을 구분한다.

### 3.6 절대 성과 참고 목표

상대 우위가 공식 성공 기준이며 아래는 secondary reference다.

```text
Net CAGR >= 10%
Academic-RF excess Sharpe >= 1.0
MDD >= -12%
20bp cost stress survives
No leverage
Each non-cash asset <= 35%
```

기존 stretch target인 `12% return / 1.5 Sharpe / -8% MDD`는 연구 선택 Gate가 아니다.

## 4. Benchmark 패널

비교군을 서로 다른 역할의 세 패널로 분리한다.

### 4.1 Panel A: Mandatory same-universe methods

모델 자체의 가치 비교에 사용하는 주 패널이다. 동일한 eligible assets, decision clock, 비용 엔진, long-only/no-leverage, 35% cap을 적용한다.

| ID | 방법 | 핵심 입력 | 역할 |
|---|---|---|---|
| A0 | Equal Weight 1/N | 없음 | Primary benchmark |
| A1 | Inverse Volatility | 과거 변동성 | 단순 risk allocation |
| A2 | Ledoit-Wolf Global Minimum Variance | shrinkage covariance | 안정적 minimum variance |
| A3 | Equal Risk Contribution | shrinkage covariance | 전통 risk parity |
| A4 | Hierarchical Risk Parity | correlation hierarchy | 비역행렬 risk allocation |
| A5 | Shrinkage Mean-Variance | shrunk mean/covariance | 전통 return-risk optimizer |
| A6 | Historical Mean-CVaR | historical scenario distribution | 전통 tail-risk optimizer |

### 4.2 Panel B: Practical policy references

Mandate와 제약이 다르므로 통계적 동일방법 비교보다 실제 투자 대안 비교에 사용한다.

| ID | 방법 | 비중 |
|---|---|---|
| B0 | Cash | cash sleeve 100%, main=BIL |
| B1 | Core Equity Buy and Hold | equity-core 100%, main=SPY |
| B2 | 60/40 | equity-core 60%, intermediate-rates 40%, main=SPY/IEF |
| B3 | Permanent Portfolio | equity-core/long-rates/gold/cash 각 25% |
| B4 | Simple All Weather | 사전 고정 strategic weights |

Core-equity 100%는 35% cap을 적용하지 않는다. 이것은 같은 feasible set의 optimizer 비교가 아니라 투자자가 선택할 수 있는 외부 정책 reference다. External domain에서는 S0에 고정한 role mapping으로 B0-B4를 치환하며, 성과를 본 뒤 더 유리한 대체 ticker를 고르지 않는다.

### 4.3 Panel C: Strong challengers and incumbents

| ID | 방법 | 역할 |
|---|---|---|
| C0 | Top-3 12M Momentum | 강한 단순 active rule |
| C1 | Classical BL adapter | neural BL의 incremental value 분해 |
| C2 | Phase 19 Frozen V1 | 현재 incumbent, retrospective only |

Classical BL은 PIT market/reference weights와 view 정의를 정당화할 수 있을 때만 mandatory로 승격한다. 그렇지 않으면 model ablation으로만 사용한다.

## 5. Benchmark의 정확한 구현 계약

### 5.1 공통 규칙

```text
Evaluation frequency: monthly
Signal cutoff: month-end close
Execution: next eligible open/VWAP, preregistered
Return: fill-to-next-fill total return
Research comparison cost: one shared all-in linear cost, base 10 bps
Practical cost: asset-specific spread/slippage/impact engine, reported separately
Never add the uniform all-in bps again to an already all-in practical cost
Initial allocation cost: explicitly included and separately reported
Cash accrual: BIL investable return
Academic RF: matched one-month T-bill/verified FF RF
Missing returns: never replaced by 0
Eligibility: same monthly eligibility mask for all Panel A methods
```

Research comparison의 10bp 단위는 다음으로 고정해 factor-of-two 오류를 막는다.

```text
TO_t = 0.5 * sum_i |w_post,t,i - w_pre,t,i|
c = 10 / 10000
research_cost_t / NAV_pre,t = c * TO_t
```

즉 `c`는 포트폴리오 100%를 한 방향으로 교체하는 one-way turnover 100%당 all-in 비용이다. Per-leg spread/slippage를 입력으로 받는 practical engine은 `gross_notional = sum_i |q_i|`에서 각 leg 비용을 계산하며 위 research coefficient를 다시 더하지 않는다. 최초 NAV는 해당 도메인의 cash-sleeve instrument 100%에서 시작해 첫 target으로 이동하며 최초 전환비용 포함/제외를 모두 표시하되 primary에는 포함한다. 다만 cash 100% 시작, normal cash cap 35%, turnover cap 30%를 첫 거래에 동시에 적용하면 infeasible하므로 최초 deployment만 turnover cap에서 제외하고 두 번째 리밸런싱부터 cap을 적용한다.

모든 동적 method는 `history.index < decision_period`만 사용한다.

공통 monthly eligibility 기본값:

```text
tradable at decision and execution time
valid total-return observation
at least 36 months of causal return history
no unresolved corporate-action or stale-price flag
```

모델과 Panel A는 같은 mask를 사용한다. 특정 optimizer만 history 부족 자산을 제외하고 1/N은 포함하는 비교를 금지한다.

공통 mask와 제약으로 feasible portfolio를 만들 수 없는 월은 특정 전략에서만 제거하지 않는다. 그 월은 모든 비교 전략에서 함께 제외하고 원인, 제외 전후 표본수와 성과 차이를 보고한다.

Raw-weight method에 common constraint를 적용할 때는 임의 capped redistribution을 사용하지 않는다.

```text
minimize 0.5 * ||w - w_raw||_2^2
subject to common budget, asset, group and turnover constraints
```

이 convex projection을 공통으로 사용하고 projection distance를 기록한다. Projection 실패는 method run 실패다.

전통 전략을 매월 완전 리밸런싱하도록 강제해 candidate의 비용 최적화만 유리해지는 것을 막기 위해 method-agnostic partial-rebalance wrapper도 동일하게 제공한다.

```text
w_partial = w_pretrade + rho * (w_target - w_pretrade)
rho grid = {0.25, 0.50, 1.00}
selection = inner WFV primary utility only
final step = common convex projection
cost = actual trade from drifted pre-trade weights
```

각 방법별 `rho` 선택도 trial ledger에 포함하고 outer fold와 locked domain에서는 다시 선택하지 않는다. Candidate도 같은 wrapper 사용 가능성을 평가하며, native candidate와 wrapper candidate 중 하나를 inner WFV에서 동결한다.

### 5.2 A0 Equal Weight

```text
w_target,i = 1 / N_eligible
```

상장 전·결측 자산은 제외하고 같은 eligibility rule로 재분배한다. 미래에 살아남은 자산이라는 이유로 과거 universe에 넣지 않는다. Primary pair에는 공통 제약과 사전 선택된 partial-rebalance rule을 거친 `A0_common`을 사용한다. 원형에 가까운 월별 완전 리밸런싱 `A0_native`도 함께 보고해 공통 wrapper가 결론을 만든 것인지 확인한다.

### 5.3 A1 Inverse Volatility

```text
lookback: 36 months
minimum history: common 36 months
vol estimator: monthly sample volatility
raw weight: 1 / sigma_i
constraint: common 35% cap
```

Lookback 24/36/60 비교는 development sensitivity이며 locked 결과로 선택하지 않는다. Solo v1 기본은 36개월이다.

### 5.4 A2 Ledoit-Wolf GMV

```text
lookback: 60 months
minimum history: 36 months
covariance: Ledoit-Wolf shrinkage
objective: minimize w' Sigma w
constraints: sum(w)=1, 0<=w<=0.35, common group constraints
```

기존 benchmark의 36개월 raw sample covariance는 교체한다. 13자산에서 짧은 sample covariance는 불안정하므로 shrinkage를 공식 기준으로 둔다.

### 5.5 A3 Equal Risk Contribution

```text
covariance: same Ledoit-Wolf covariance as A2
risk contribution_i = w_i * (Sigma w)_i / portfolio_vol
objective: equalize risk contributions
constraints: common feasible set
```

ERC solution residual과 risk-contribution dispersion을 매 시점 기록한다.

### 5.6 A4 HRP

Native HRP:

```text
lookback: 60 months
distance: sqrt(0.5 * (1-rho))
linkage: single
quasi-diagonalization: original ordering
recursive bisection: inverse cluster variance
```

두 결과를 분리한다.

```text
HRP_native: 원 방법 비중
HRP_common_constraints: common convex projection을 적용한 비중
```

Projection distance와 constraint로 인한 변화량을 보고한다. 현재 benchmark의 비정상적으로 높은 Sharpe·낮은 수익은 BIL 집중 또는 구현 문제인지 다시 감사한다.

### 5.7 A5 Shrinkage Mean-Variance

Plain sample-mean Markowitz는 diagnostic으로만 남기고 공식 benchmark는 mean shrinkage를 사용한다.

```text
mean: sample mean shrunk toward cross-sectional grand mean or zero
covariance: Ledoit-Wolf
gamma: same primary risk aversion mapping, frozen before locked test
objective: maximize mu'w - gamma/2 * w'Sigma w - costs
constraints: common feasible set
```

Mean shrinkage rule은 inner development에서만 선택한다.

### 5.8 A6 Historical Mean-CVaR

```text
forecast mean: expanding historical/shrunk mean
scenario source: shared causal historical scenario engine
alpha: 0.95
objective: maximize mean - lambda * CVaR - costs
constraints: common feasible set
```

모델과 동일 scenario count와 solver tolerance를 사용하되 neural view, regime adjustment, adaptive ambiguity를 사용하지 않는다. 이를 통해 복잡한 forecast의 incremental value를 분리한다.

`S*(1-alpha)` tail scenario 수와 seed convergence를 보고한다.

### 5.9 C0 Momentum

```text
signal: trailing 12-month total return
skip: most recent month sensitivity reported separately, not selected on locked test
selection: top 3 eligible assets
weights: equal among selected assets
execution: common clock and cost
```

Momentum은 전통 optimizer는 아니지만 현재 모델보다 수익률이 높았던 강한 active challenger이므로 반드시 유지한다.

### 5.10 Reference implementation 검증

가능한 방법은 pin된 `PyPortfolioOpt` reference와 대조한다.

```text
GMV: EfficientFrontier.min_volatility
HRP: HRPOpt.optimize
CVaR: EfficientCVaR
BL: BlackLittermanModel, only when specification matches
```

ERC는 analytic risk-contribution fixture와 independent SciPy solve를 비교한다. Library version, solver, tolerance를 manifest에 저장한다.

## 6. 공정한 비교 설계

### 6.1 두 가지 비교표

`Common Constraint Table`:

- Panel A와 우리 모델
- 동일 asset/group cap
- 동일 turnover/cost/liquidity
- 방법 자체의 incremental value 비교
- daily governor OFF

`Native Policy Table`:

- Panel B, native HRP, momentum, Phase 19
- 각 전략의 원래 mandate 유지
- 투자 대안으로서 비교

두 표를 섞어 “모든 전통 방법을 이겼다”고 주장하지 않는다.

### 6.2 Governor 공정성 표

Governor 효과는 세 표로 분리한다.

```text
Allocator-only table:
  Candidate and Panel A, governor OFF
  Primary method-superiority claim

Common-governor table:
  The same pre-registered governor applied to Candidate and every eligible Panel A strategy
  Measures interaction between allocator and common risk control

Full-system table:
  Winning candidate plus its approved operational governor
  Practical deployment result, not pure optimizer claim
```

Governor 입력이 candidate 고유 latent state를 요구하면 common governor로 사용할 수 없다. 이 경우 portfolio/market observable만 사용하는 공통 버전과 candidate-specific 버전을 분리하고 incremental attribution을 보고한다.

### 6.3 동일한 위험 수준 문제

수익률만 비교하면 SPY가 유리하고 MDD만 비교하면 cash가 유리하다. Primary utility와 Pareto frontier를 사용해 위험·수익 균형을 평가한다.

Volatility-matched 분석은 보조자료로만 수행한다.

- Training-only volatility estimate로 high-risk 전략을 BIL과 혼합해 낮출 수 있다.
- No-leverage mandate이므로 low-risk 전략을 leverage해 높이지 않는다.
- Full-sample realized volatility로 사후 scaling하지 않는다.

### 6.4 Pareto dominance

주 평가 벡터:

```text
maximize: net CE, CAGR, excess Sharpe
minimize: ES95, CDaR95, |MDD|, cost, turnover, concentration
```

우리 모델이 모든 지표에서 모든 benchmark를 이길 필요는 없다. 다만 어떤 전통 방법보다 utility가 낮고 위험도 더 크다면 dominated이므로 즉시 탈락한다.

### 6.5 기존 benchmark 결과의 지위

기존 2016-2025 표는 다음 이유로 retrospective diagnostic으로만 사용한다.

- 이전 Phase 19 candidate를 사용
- zero-RF Sharpe 사용
- 현재 Frozen V1과 수치 불일치
- GMV가 raw sample covariance 사용
- method별 cap과 feasible set 불일치
- 결측 return을 0으로 채운 경로 존재
- 2016-2025가 반복 선택에 사용됨

새 benchmark engine 통과 전에는 기존 표의 우위를 공식 성공으로 세지 않는다.

## 7. Solo 모델 구조

### 7.1 최종 목표 구조

```text
Immutable PIT data
  -> simple risk/return prior
  -> optional calibrated residual forecast
  -> optional fixed-view BL adapter
  -> one cost-aware tail-risk optimizer
  -> monthly target portfolio
  -> independent daily risk governor
  -> self-financing execution and evaluation
```

### 7.2 구성 Ladder

한 단계가 이전 단계를 이길 때만 다음으로 간다.

#### M0: Simple Robust Optimizer

```text
Ledoit-Wolf covariance
simple zero/shrunk mean or momentum mean
cost-aware constrained optimizer
no neural
no BL
no regime
no overlay
```

목적: 전통 benchmark engine과 공유할 수 있는 가장 작은 후보다.

#### M1: Calibrated Return Signal

```text
M0
+ pre-registered momentum/factor mean
+ rolling forecast calibration
```

목적: Expected-return information의 순수 incremental value를 확인한다.

#### M2: Neural Residual Challenger

```text
M1 prior
+ shared per-asset temporal encoder
+ masked permutation-invariant cross-asset aggregation
+ small Transformer/GRU residual distribution
+ no ticker embedding and no fixed-N output head
```

현재 Transformer를 그대로 중심 모델로 두지 않는다. 단순 prior의 residual forecast가 OOS proper score와 net utility를 개선할 때만 유지한다.

#### M3: Calibrated BL Adapter

```text
M2 or M1
+ role-based fixed economic P
+ horizon-matched Q
+ rolling OOS-error Omega
+ explicit predictive covariance
```

Direct forecast보다 낫지 않으면 BL을 제거한다.

#### M4: Risk Governor

```text
winning monthly allocator
+ next-eligible daily derisk/reentry state machine
```

S1/S3/specialist router 전체를 가져오지 않는다. Stop/reentry가 동일 비용에서 MDD/ES를 개선하고 utility를 훼손하지 않을 때만 최소 state machine을 사용한다.

### 7.3 Regime Branch

Regime은 기본 경로가 아니다.

```text
R0: no regime
R1: simple volatility/trend state
R2: filtered HMM/HSMM probabilities
```

R1이 R0를 이기고 R2가 R1을 이길 때만 HMM을 유지한다. HMM state는 의사결정 시점의 filtered probability만 사용하고 full-sample smoothed state를 금지한다. Regime은 return direction보다 uncertainty/risk budget 조절에 먼저 사용한다.

### 7.4 제외할 기존 구성

우선 제외:

- S3 similarity/conviction
- 실질 CPI/breakeven 입력이 없는 inflation expert 이름
- 동일 source에 가까운 R6/R7의 복잡한 mixture
- silent optimizer fallback
- learned P/Q/Omega의 무제약 동시 학습
- Transformer에서 실제 연결되지 않은 macro/e2e 기능

Retrospective ablation에서 필요성이 입증되면 새 구현으로 다시 추가할 수 있다.

## 8. 단계별 실행계획

### Phase S0: Scope, Git, and Preregistration

예상 기간: 1-2주

#### 작업

1. 현재 tracked modifications와 untracked source/results를 분류한다.
2. 사용자 변경 4개 핵심 파일의 의도를 보존한다.
3. Phase 19 Frozen V1 artifact와 data hash를 완성한다.
4. 새 `codex/track2-solo-performance` branch를 clean base에서 만든다.
5. Solo mandate와 benchmark panel을 YAML로 freeze한다.
6. 현재 13자산 history는 전부 retrospective임을 기록한다.
7. 한 개의 locked external universe, sleeve mapping, 최소 평가기간과 대체 instrument 순위를 수익률 열람 전에 확정한다.
8. External data source/query와 delayed-download 접근 차단 절차를 등록한다.
9. 외부 도메인에 적용 가능한 permutation-invariant feature contract를 확정한다.
10. Prospective temporal evidence는 최종 winner freeze 이후 새로 도착하는 자료로 정의한다.
11. Structural hypothesis budget을 등록한다.

#### 산출물

```text
configs/track2/solo_v1_preregistration.yaml
docs/track2_solo_workspace_inventory.md
artifacts/phase19_frozen_v1_complete_manifest.json
experiments/track2_solo_registry.jsonl
```

#### Gate S0

- Dirty source가 공식 run에 들어갈 수 없음
- Primary benchmark, utility, cost, constraints 확정
- Trial budget과 locked evaluation 규칙 확정

### Phase S1: Causal Data and Shared Evaluation Engine

예상 기간: 2-4주

#### 작업

1. `DecisionClock`과 `FeatureAvailability` 구현
2. Target-month regime/macro same-row 차단
3. `.bfill()`과 implicit `prob_data.csv` 제거
4. Immutable monthly/daily total-return snapshots 생성
5. Academic RF와 BIL 분리
6. Drifted pre-trade holdings와 exact cost engine 구현
7. Eligibility, missing, inception rule 구현
8. 모든 전략이 공유하는 evaluator 구현

#### 필수 테스트

```text
future mutation
same-row target
macro release lag
implicit feature
asset order
total-return/corporate action
drifted turnover oracle
self-financing identity
RF alignment
cost monotonicity
```

#### Gate S1

모든 causal/cost test 통과 전 benchmark와 모델 성능을 계산하지 않는다.

### Phase S2: Benchmark Engine Rebuild

예상 기간: 2-4주

#### 작업

1. Panel A/B/C interface 구현
2. Equal Weight와 static policies 구현
3. Inverse Vol 구현
4. Ledoit-Wolf GMV 구현
5. ERC 구현
6. HRP native/common 구현
7. Shrinkage Mean-Variance 구현
8. Historical Mean-CVaR 구현
9. Momentum 구현
10. PyPortfolioOpt/reference fixtures와 대조
11. 기존 benchmark 표를 legacy로 표시

#### 산출물

```text
results_track2/solo_v1/benchmarks/weights.parquet
results_track2/solo_v1/benchmarks/returns.parquet
results_track2/solo_v1/benchmarks/metrics.csv
results_track2/solo_v1/benchmarks/constraint_residuals.csv
results_track2/solo_v1/benchmarks/manifest.json
docs/track2_benchmark_validation_report.md
```

#### Gate S2

- Hand fixture와 library reference 일치
- 모든 Panel A method가 동일 feasible set 사용
- Missing=0 없음
- Solver/fallback 숨김 없음
- 각 weight를 해당 시점 정보만으로 재구성 가능

### Phase S3: Phase 19 Truth Audit

예상 기간: 2-4주

#### 작업

1. Frozen V1을 새 evaluator에 adapter로 연결
2. Legacy zero-RF와 academic excess Sharpe 분리
3. Concentration, turnover, cost를 새 engine으로 재계산
4. Full component ablation 실행
5. R6/R7 source similarity 재확인
6. S1/S3/router/stop의 incremental utility 계산
7. Current code의 regime/macro 실제 연결 여부 기록

#### 판정

```text
KEEP:
  utility 또는 risk non-inferiority를 명확히 개선

REMOVE:
  제거 시 utility와 risk가 동시에 개선

UNPROVEN:
  효과가 uncertainty 범위 안이며 경제적 근거 부족
```

#### Gate S3

새 모델에 가져갈 구성은 최대 3개로 제한한다. 설명되지 않는 overlay를 복사하지 않는다.

### Phase S4: M0 and M1

예상 기간: 3-6주

#### 작업

1. M0 covariance와 optimizer 구현
2. 비용·집중·ES constraint 통합
3. M0를 A0-A6와 비교
4. M1 simple signal 추가
5. Forecast calibration과 decision utility 연결
6. Gamma/cap/lookback sensitivity를 development에서만 평가

#### M0 통과 조건

- A2/A3보다 net CE 개선 또는 같은 CE에서 tail risk 개선
- Solver residual 통과
- Weight stability와 turnover 허용

#### M1 통과 조건

- M0 대비 outer-fold Delta_U 양수
- Forecast proper score 또는 tail calibration 개선
- 20bp에서 incremental utility 유지

M1이 실패하면 expected-return model을 복잡하게 만들지 않고 M0 중심으로 간다.

### Phase S5: M2/M3 Limited Performance Research

예상 기간: 4-8주

#### M2 작업

1. 작은 residual model 하나 선택
2. Transformer와 GRU 중 retrospective evidence가 좋은 하나만 주 candidate로 사용
3. Seed aggregation rule 고정
4. Mean/scale/quantile calibration 평가
5. M1 대비 incremental utility 평가

#### M3 작업

1. Fixed P 정의
2. Q/Omega unit calibration
3. BL posterior predictive covariance 검증
4. Direct forecast와 paired comparison

#### Gate S5

```text
M2 survives only if M2 > M1
M3 survives only if M3 > direct M2/M1
```

Primary utility 개선이 없으면 복잡한 모델을 삭제한다. Sharpe 한 지표만 좋아진 것으로 통과시키지 않는다.

### Phase S6: Minimal Risk Governor

예상 기간: 2-4주

#### 작업

1. `NORMAL`, `DERISK`, `RECOVERY`, `REENTRY` 최소 상태 구현
2. Close-after-decision, next-eligible execution 강제
3. State warm-up과 path reconstruction 구현
4. No-governor와 동일 비용 비교
5. 동일 common governor를 Candidate와 Panel A에 적용한 비교
6. Candidate-specific state를 쓰는 기능은 별도 ablation
7. Gap, partial fill, delayed execution stress

#### Gate S6

- ES/CDaR/MDD 중 최소 두 지표 개선
- Annual CE 손실 0.50 percentage point 이내
- Turnover/cost가 사전 limit 이내
- 한두 crash month에만 효과가 집중되지 않음
- Candidate의 개선이 common governor를 전통전략에 적용해도 유지되는지 보고

실패하면 monthly allocator만 최종 후보로 사용한다.

### Phase S7: Model Selection Freeze

예상 기간: 2주

#### 작업

1. 모든 candidate run ledger 집계
2. Nested expanding WFV 결과 집계
3. Primary utility로 candidate 선택
4. Risk non-inferiority 확인
5. Component ablation 최종 확인
6. Winning config와 source/data/environment hash 동결
7. External source의 최초 접근을 기록하는 locked evaluation command를 생성하되 아직 실행하지 않음

#### Gate S7

- Winner가 1/N보다 retrospective outer-fold utility에서 우위
- Mandatory panel Pareto frontier 포함
- Dominated component 없음
- Trial budget 초과 없음
- Locked result를 보기 전 config freeze 완료

### Phase S8: Retrospective Report and One-Shot Locked-Domain Evaluation

예상 기간: 실행 1회, 분석 1-2주

현재 13자산의 알려진 전체 history는 최종 config에서도 retrospective report로만 사용한다. 성공 판정용 one-shot data는 S0에서 봉인한 external universe다.

#### 평가 대상

```text
Main-universe retrospective:
  Frozen Solo candidate
  A0-A6 mandatory traditional methods
  B0-B4 practical policies
  C0 momentum
  C1 classical BL when specification is valid
  C2 Phase 19 incumbent

Locked external domain:
  Frozen Solo algorithm and rolling-refit rule
  A0-A6 mandatory traditional methods
  Role-mapped B0-B4 practical policies
  C0 momentum
  C1 only when its fixed view contract is portable
  C2 excluded because it is a main-universe incumbent
```

두 결과 세트를 분리한다.

```text
Main-universe retrospective report:
  Known history, nested WFV and full-path diagnostics
  No untouched-OOS claim

Locked external-domain report:
  Frozen training/refit rule, feature schema and hyperparameters applied once
  Candidate and benchmarks share the same external assets and evaluation months
  Primary project-success evidence
```

#### 분석 순서

1. Artifact/clock validator
2. Primary Delta_U와 annual CE gain
3. Risk non-inferiority
4. Pareto frontier
5. Standard excess Sharpe and paired difference
6. Cost stress
7. Model Confidence Set
8. SPA/Reality Check/stepwise inference
9. Factor attribution
10. Failure episode attribution

Locked external 결과가 실패하면 같은 데이터로 재튜닝하지 않는다. 실패 원인을 문서화하고 `Solo v2`와 새로운 validation 자원을 정의한다.

사전등록 data-quality rule로 hard minimum 60개월을 확보하지 못하면 성과를 보고 선택한 대체 자산으로 바꾸지 않는다. 미리 고정한 대체 순위를 적용하거나 Solo v1의 confirmatory test를 불완전으로 판정한다.

### Phase S9: Prospective Shadow Evidence

예상 기간: shadow 12개월 이상

#### Shadow

- 매월 실제 decision snapshot
- theoretical/actual fill
- expected/realized cost
- benchmark weights and returns 동시 기록
- manual intervention 기록
- drift/solver/data incidents 기록

Shadow는 운영검증이며 12개월만으로 통계적 우월성을 증명하지 않는다.

Prospective temporal return은 winner config freeze 이후 첫 실행 가능 시점부터 누적한다. 그 전에 이미 확인한 2026 자료는 retrospective로 유지한다.

## 9. Experiment Budget

혼자 진행할수록 실험 수를 제한해야 한다.

```yaml
experiment_budget:
  structural_hypotheses_max: 12
  variants_per_hypothesis_max: 3
  primary_model_families_max: 2
  neural_architectures_max: 2
  primary_random_seeds: [11, 29, 47]
  locked_domain_evaluations_per_version: 1
```

### Structural hypothesis 예시

```text
H01 shrinkage covariance beats raw covariance
H02 simple momentum mean improves M0
H03 neural residual improves M1
H04 fixed-view BL improves direct forecast
H05 no-regime beats/loses to simple regime
H06 HMM adds value beyond simple regime
H07 ES optimizer beats GMV/ERC
H08 cost penalty improves net utility
H09 concentration cap improves robustness
H10 minimal governor improves path risk
H11 scenario calibration improves ES violations
H12 final simplification removes dominated component
```

한 실험에서 여러 구조를 동시에 바꾸지 않는다. 결과가 실패해도 ledger에서 삭제하지 않는다.

## 10. Statistical Comparison Plan

### 10.1 Primary pair

```text
Solo candidate vs A0_common Equal Weight 1/N
loss_t = -CRRA_utility(net_return_t, gamma=5)
```

Confirmatory paired series는 locked external-domain의 공통 평가월만 사용한다. Main-universe outer folds와 external domain을 하나의 표본으로 합치지 않으며, main-universe 결과는 retrospective replication으로 별도 보고한다.

Sample certainty equivalent는 utility 평균을 역변환한다.

```text
CE_monthly = (mean(G_t^(1-gamma)))^(1/(1-gamma)) - 1
CE_annual  = (1 + CE_monthly)^12 - 1
```

`G_t <= 0`가 한 번이라도 발생하면 CRRA 계산을 임의 clipping하지 않고 mandate failure로 기록한다.

보고:

- mean paired utility differential
- stationary-bootstrap one-sided test and two-sided interval
- primary expected block length 12개월, sensitivity 6/24개월
- HAC sensitivity with lag fixed in preregistration
- annualized CE gain
- subperiod effects

### 10.2 Full family

`1/N`을 common benchmark로 두고 모든 registered strategy의 utility differential을 계산한다.

- SPA/Reality Check는 5% 수준에서 registered family data snooping을 평가
- Stepwise/Simultaneous bootstrap은 5% family-wise error control 아래 어떤 전략이 1/N을 이기는지 식별
- Model Confidence Set은 사전등록 90% confidence level에서 통계적으로 best일 수 있는 전략 집합을 제시
- Ledoit-Wolf procedure는 Sharpe difference 보조 검정
- Deflated Sharpe Ratio는 전체 recorded selection trial을 반영한 보조 진단
- PBO/CSCV는 비교 가능한 candidate return panel과 유효한 block partition이 있을 때만 보고

Failure to reject traditional methods does not prove equality. Effect size와 interval을 함께 보고한다.

MCS, SPA, DSR, PBO는 서로 대체 가능한 합격 버튼이 아니다. Primary claim은 paired utility이고 각 검정은 해당 가정과 귀무가설에 맞게 해석한다.

### 10.3 Rank stability

다음 변형에서 ranking을 비교한다.

```text
cost: 0/5/10/20/50 bps
utility gamma: 2/5/10
block length sensitivity
COVID included/excluded diagnostic
inflation period
cap sensitivity
seed aggregation
```

Locked 결과에서 유리한 sensitivity만 본문에 선택하지 않는다.

## 11. 필수 테스트 목록

### Data and timing

- Future mutation
- Same-row target rejection
- Release-time join
- No implicit file loading
- No backward fill
- Asset ordering
- Eligibility/inception
- Total-return and corporate-action snapshot
- Timezone/calendar

### Benchmark

- Equal-weight exact fixture
- Inverse-vol hand calculation
- Ledoit-Wolf covariance reference
- GMV KKT/constraint residual
- ERC risk contribution equality
- HRP reference weights
- Mean-CVaR hand scenario
- Momentum signal lag

### Portfolio accounting

- Drifted holdings
- Initial rebalance cost
- Self-financing identity
- Turnover and cost monotonicity
- Cash accrual
- No double cost

### Model and optimizer

- BL analytical fixture
- Scenario probability sum
- Stress/probability separation
- PSD and condition number
- Solver forced failure
- Post-solve constraint residual
- Gradient check, only if differentiable layer retained

### Evaluation

- Academic RF Sharpe
- CAGR and arithmetic return distinction
- MDD/CDaR/ES fixtures
- CRRA CE inversion
- Paired benchmark alignment
- Trial registry completeness

## 12. Stop and Simplification Rules

즉시 중단 또는 단순화:

1. Causal test 실패
2. Benchmark reference mismatch
3. Solver fallback 발생
4. Candidate가 1/N보다 utility와 risk 모두 열위
5. Improvement가 한두 달에만 의존
6. 20bp 비용에서 우위 소멸
7. Single asset cap 없이는 성과가 유지되지 않음
8. Neural/BL/regime 제거 시 결과 개선
9. Experiment budget 소진
10. One-shot locked external-domain evaluation 실패

선택 규칙:

```text
When two models are statistically and economically indistinguishable,
choose the simpler and cheaper model.
```

10번이 발생하면 Solo v1을 중단하고 같은 external return으로 수정한 모델을 재평가하지 않는다.

## 13. Solo 작업 Ticket 순서

### Sprint 0

1. `SOLO-001` workspace inventory
2. `SOLO-002` current dirty diff ownership map
3. `SOLO-003` Phase 19 complete manifest
4. `SOLO-004` preregistration YAML
5. `SOLO-005` experiment registry

### Sprint 1

6. `SOLO-006` DecisionClock
7. `SOLO-007` FeatureAvailability
8. `SOLO-008` immutable data snapshots
9. `SOLO-009` future-mutation/same-row tests
10. `SOLO-010` drifted self-financing cost engine
11. `SOLO-011` metric and utility contract

### Sprint 2

12. `SOLO-012` benchmark interface
13. `SOLO-013` A0/A1/static policies
14. `SOLO-014` Ledoit-Wolf GMV
15. `SOLO-015` ERC
16. `SOLO-016` HRP
17. `SOLO-017` shrinkage MVO
18. `SOLO-018` historical Mean-CVaR
19. `SOLO-019` reference-library validation

### Sprint 3

20. `SOLO-020` Phase 19 adapter
21. `SOLO-021` full ablation harness
22. `SOLO-022` concentration/cost re-audit
23. `SOLO-023` component keep/remove report

### Sprint 4

24. `SOLO-024` M0
25. `SOLO-025` M1
26. `SOLO-026` M0/M1 comparison

### Sprint 5

27. `SOLO-027` M2 residual model
28. `SOLO-028` M3 optional BL
29. `SOLO-029` regime ladder
30. `SOLO-030` minimal risk governor

### Sprint 6

31. `SOLO-031` nested WFV selection
32. `SOLO-032` final ablation
33. `SOLO-033` winner freeze
34. `SOLO-034` main-universe retrospective report
35. `SOLO-035` one-shot locked external-domain evaluation
36. `SOLO-036` confirmatory statistics and model card

### Sprint 7

37. `SOLO-037` prospective shadow pipeline
38. `SOLO-038` monitoring dashboard/log
39. `SOLO-039` reproducibility and paper package
40. `SOLO-040` production promotion decision

## 14. 예상 일정

| 단계 | 1인 예상 기간 | 누적 |
|---|---:|---:|
| S0 Scope/Git | 1-2주 | 2주 |
| S1 Data/Evaluator | 2-4주 | 6주 |
| S2 Benchmarks | 2-4주 | 10주 |
| S3 Phase 19 audit | 2-4주 | 14주 |
| S4 M0/M1 | 3-6주 | 20주 |
| S5 M2/M3 | 4-8주 | 28주 |
| S6 Governor | 2-4주 | 32주 |
| S7 Freeze | 2주 | 34주 |
| S8 Retrospective report + locked external evaluation | 2-4주 | 38주 |
| Shadow | 12개월 이상 | 병행 |

약 `6-10개월`의 연구·구현 프로젝트로 본다. 단순 모델이 일찍 승리하면 M2/M3를 중단해 기간을 줄인다.

## 15. 최종 산출물

```text
1. Immutable data and run manifests
2. Validated traditional benchmark library
3. Phase 19 truth-audit report
4. Solo candidate source and frozen config
5. Full weights/returns/cost/constraint traces
6. Nested WFV report
7. Main-universe retrospective benchmark report
8. One-shot locked external-domain report
9. Pareto and Model Confidence Set results
10. Factor and failure attribution
11. Shadow operation records
12. Reproducible thesis/paper tables
13. Model card and limitation report
```

## 16. 최종 주장 수준

### 최소 성공 시

> 동일한 point-in-time 정보, 자산 유니버스, 월별 실행시점과 거래비용 아래에서 제안 모델은 1/N 대비 더 높은 비용 차감 투자자 효용을 보였고, 사전등록된 tail-risk non-inferiority와 concentration 제한을 만족했다. 또한 전통적 risk-based allocation 방법군의 utility-risk Pareto frontier에 포함되었다.

### 강한 성공 시

> 제안 모델은 one-shot locked external-domain 평가에서 equal weight, inverse volatility, Ledoit-Wolf minimum variance, equal risk contribution, HRP, shrinkage mean-variance 및 historical Mean-CVaR보다 높은 사전등록 비용 차감 certainty equivalent를 기록했다. Multiple-comparison-aware inference와 Model Confidence Set 결과도 제안 모델을 best-performing set에 포함했다.

### 실패 시

> 엄격한 point-in-time 데이터, self-financing 비용과 전체 benchmark 비교를 적용한 결과, 복잡한 neural BL-CVaR 구조는 가장 강한 전통적 allocation 방법을 안정적으로 능가하지 못했다. 이 결과는 어떤 구성요소가 retrospective 성과를 만들었고 어떤 단순 방법이 더 강건했는지를 밝히는 재현 가능한 negative result로 보고한다.

## 17. 즉시 착수 원칙

실제 구현은 다음 순서로 시작한다.

```text
SOLO-001 workspace inventory
  -> SOLO-003 Phase 19 manifest
  -> SOLO-004 preregistration
  -> SOLO-006 DecisionClock
  -> SOLO-010 cost engine
  -> SOLO-012 benchmark interface
```

첫 10주 동안 새로운 neural model을 학습하지 않아도 정상이다. 전통 benchmark가 정확하지 않으면 모델 우위라는 최종 목표 자체를 측정할 수 없기 때문이다.

## 18. 방법론 기준 문헌

- DeMiguel, Garlappi and Uppal, 1/N benchmark and OOS estimation error: `https://doi.org/10.1093/rfs/hhm075`
- Ledoit and Wolf, well-conditioned covariance shrinkage: `https://doi.org/10.1016/S0047-259X(03)00096-4`
- Maillard, Roncalli and Teiletche, equal risk contribution: `https://doi.org/10.3905/jpm.2010.36.4.060`
- Lopez de Prado, Hierarchical Risk Parity: `https://doi.org/10.3905/jpm.2016.42.4.059`
- Rockafellar and Uryasev, CVaR optimization: `https://uryasev.ams.stonybrook.edu/publications/`
- Hansen, Superior Predictive Ability: `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=264569`
- Hansen, Lunde and Nason, Model Confidence Set: `https://doi.org/10.3982/ECTA5771`
- Romano and Wolf, stepwise multiple testing: `https://doi.org/10.1111/j.1468-0262.2005.00615.x`
- Ledoit and Wolf, robust Sharpe-difference inference: `https://www.ledoit.net/jef_2008pdf.pdf`
- Bailey and Lopez de Prado, Deflated Sharpe Ratio: `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551`
- Bailey et al., Probability of Backtest Overfitting: `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253`

문헌의 성과를 재현했다고 가정하지 않는다. 각 방법을 고정 fixture와 reference implementation으로 검증한 뒤 공식 benchmark로 승격한다.
