# Track 2 Applied and Reproducible Model Implementation Plan

작성일: 2026-07-12
문서 버전: 1.1, adversarial theory/engineering review 반영
상태: 구현 전 기준 문서
적용 대상: `Decision-Aware-Tail-Risk-Optimization`

> Active Solo Scope: 실제 1인 개발 순서와 전통 방법론 대비 성공 기준은 `docs/track2_solo_performance_benchmark_plan_ko.md`를 따른다. 본 문서는 축소하지 않는 이론·기술 정확성 표준과 장기 master checklist로 사용한다.

## 0. 문서의 권한과 목적

이 문서는 기존 `phase19_structural_improvement_plan_ko.md`를 그대로 확장하는 계획이 아니다. 두 문서가 충돌할 경우 이 문서가 Track 2의 우선 기준이다.

가장 중요한 수정은 다음과 같다.

1. `2024-2025`는 이미 모델 선택에 사용되었으므로 frozen validation이나 untouched holdout으로 사용하지 않는다.
2. 기존 `Sharpe 1.156`은 무위험수익률 0 가정의 지표다. 이후 학술 주지표는 matched-horizon Treasury/검증된 RF 초과수익 Sharpe이며 BIL은 투자 가능한 cash benchmark로 분리한다.
3. 수익률, Sharpe, MDD 트리플 통과를 연구 성공의 정의로 사용하지 않는다.
4. 다중 sleeve와 meta-allocator를 바로 추가하지 않는다. 인과성, 재현성, 최소모델, ablation을 먼저 통과한다.
5. 기존 Phase 19는 삭제하거나 수정하지 않고 오염 이력이 있는 retrospective benchmark로 보존한다.

Track 2의 목표는 다음과 같다.

> 실제 의사결정 시점에 이용 가능한 정보만 사용하고, 동일한 비용과 실행 조건에서 단순 benchmark보다 경제적으로 의미 있는 순효용과 tail-risk 통제를 보이며, 제3자가 깨끗한 환경에서 재현할 수 있는 포트폴리오 시스템을 만든다.

완벽한 계획은 오류가 없다고 선언하는 계획이 아니라, 오류가 다음 단계로 전파되기 전에 자동으로 검출하는 Gate를 가진 계획이다.

### 0.1 v1.1 검토에서 바로잡은 핵심 사항

1. BIL은 투자 가능한 cash proxy이지 이론적인 무위험수익률 그 자체가 아니다. 학술 지표의 RF와 투자 가능 cash benchmark를 분리한다.
2. Black-Litterman의 posterior mean uncertainty와 posterior predictive return covariance를 구분한다.
3. 확률이 부여된 predictive scenario와 확률을 해석할 수 없는 hypothetical stress를 별도 제약과 보고서로 분리한다.
4. Wasserstein DRO와 conformal 방법의 보장은 독립·동일분포, exchangeability, mixing, drift budget 등 실제 가정이 충족될 때만 주장한다.
5. CVaR와 CDaR를 자동으로 동시에 넣지 않는다. 사전등록된 주 위험 제약 하나와 보조 진단 지표로 구분한다.
6. turnover와 비용은 이전 target weight가 아니라 수익률로 drift된 pre-trade holding에서 계산한다.
7. certainty equivalent는 임의의 단일 숫자가 아니다. utility, risk-aversion, benchmark, horizon을 결과 열람 전에 고정한다.
8. SPA, Reality Check, DSR, PBO는 서로 다른 귀무가설과 가정을 가지므로 하나의 체크리스트처럼 무조건 적용하지 않는다.
9. `2016-2025`뿐 아니라 사전등록 전에 이미 본 `2026` 데이터도 retrospective로 분류한다.
10. 계획의 "보장"은 `mathematical`, `assumption-conditional`, `empirical calibration`, `operational` 네 수준으로 구분한다.

## 1. 현재 기준선

보존할 공식 기준선:

```text
PHASE19_FINAL_FROZEN_V1
Period: 2016-07-31 to 2025-12-31
Months: 114
Trade cost: 10 bps
Arithmetic annual return: 12.0831%
CAGR: approximately 12.17%
Zero-rate Sharpe-like metric: 1.156376
BIL total-return proxy를 차감한 Sharpe: approximately 0.962
Annual volatility: 10.4491%
MDD: -9.0565%
```

불확실성 및 구조적 사실:

- 블록 부트스트랩 트리플 성공률은 block 3/6/12개월에서 약 `25.35%/37.40%/54.35%`다.
- FF5+MOM alpha는 양수였으나 HAC 기준 통계적으로 유의하지 않았다.
- focused SPA와 Sharpe 차이 검정은 전략 우월성을 지지하지 못했다.
- 평균 최대 단일 자산 비중은 약 `58.9%`, 최대는 약 `99.7%`였다.
- upstream R6/R7은 높은 상관과 유사한 비중을 보여 sleeve 다양성이 약하다.
- 최종 경로는 neural BL-CVaR보다 specialist router, vol target, similarity, stop/reentry overlay의 영향을 크게 받는다.
- `no_s3` ablation이 Sharpe와 MDD를 개선했으므로 일부 구성은 지배당하거나 불필요할 가능성이 있다.
- 동결 trace의 산술 일치는 검증되었지만 upstream 전체의 PIT timing과 원본 코드·체크포인트 재현은 아직 완전히 입증되지 않았다.

이 기준선은 성능 목표가 아니라 비교 및 회귀 테스트용 artifact다.

`0.962`도 최종 학술 표준값으로 확정하지 않는다. BIL에는 보수, 미세한 듀레이션, ETF 가격·NAV 차이가 포함된다. 학술 분석은 해당 기간의 1개월 Treasury bill 또는 검증된 Fama-French RF series를 사용하고, BIL은 실제 매수 가능한 cash sleeve의 순수익 benchmark로 별도 보고한다.

## 2. 비목표

Track 2에서 하지 않을 일:

- 같은 `2016-2025` 경로를 반복해서 보고 숫자를 최대화하지 않는다.
- 새로운 이름의 복잡한 모델을 먼저 만들고 사후에 이유를 붙이지 않는다.
- neural network가 단순 benchmark를 이기지 못하면 복잡성을 정당화하지 않는다.
- 학습된 `P/Q/Omega`를 자동으로 해석 가능한 경제적 view라고 부르지 않는다.
- 단일 MDD, 단일 seed, 단일 시장 결과로 강한 일반화 주장을 하지 않는다.
- optimizer 실패를 softmax/equal-weight fallback으로 숨기지 않는다.
- 이미 확인한 기간을 새 holdout이라고 재명명하지 않는다.
- `yfinance`에서 다시 받은 가변 데이터를 공식 재현 데이터로 사용하지 않는다.

## 3. 목표 시스템

```text
Immutable PIT data and availability contract
  -> deterministic benchmark layer
  -> probabilistic return/covariance forecast
  -> optional calibrated BL adapter
  -> regime/residual/stress scenario engine
  -> pre-registered risk optimizer candidate
       [CVaR / path-CDaR / Wasserstein-DRO variant]
  -> independent daily risk governor
  -> execution simulator and shadow broker adapter
  -> immutable decisions, certificates and experiment registry
```

핵심 원칙은 예측, 불확실성, 결정, 실행의 경계를 명확히 하고 각 블록의 기여를 독립적으로 검증하는 것이다. `DRO`, `CVaR`, `CDaR`, `BL`은 필수 장식이 아니라 각각 독립 후보이며, 더 단순한 모델을 이길 때만 최종 경로에 남는다.

## 4. 권장 모듈 구조

초기에는 기존 코드를 대규모로 이동하지 않는다. 테스트 가능한 새 경계를 만든 뒤 통과한 기능만 단계적으로 옮긴다.

```text
src/track2/
  __init__.py
  contracts/
    availability.py
    dataset_manifest.py
    decision_clock.py
    run_manifest.py
  data/
    snapshots.py
    returns.py
    macro_vintages.py
    validation.py
  benchmarks/
    equal_weight.py
    fixed_mix.py
    shrinkage_minvar.py
    risk_parity.py
    momentum.py
  forecasts/
    factor_prior.py
    covariance.py
    filtered_regime.py
    residual_model.py
    calibration.py
  views/
    fixed_views.py
    bl_adapter.py
  scenarios/
    regime_mixture.py
    block_residual.py
    historical_stress.py
    ambiguity.py
  decisions/
    objective.py
    constraints.py
    optimizer.py
    certificates.py
  execution/
    costs.py
    fills.py
    impact.py
    risk_governor.py
  evaluation/
    metrics.py
    walkforward.py
    statistics.py
    attribution.py
  registry/
    experiments.py
    artifacts.py

tests/track2/
  unit/
  causal/
  property/
  integration/
  regression/

configs/track2/
results_track2/
```

기존 `run_walkforward.py`, `src/models.py`, `src/optimization.py`, `src/trainer.py`는 초기에는 수정하지 않고 기준선 adapter 뒤에서 호출한다. 현재 작업 트리의 사용자 변경을 먼저 별도 검토·커밋한 뒤 새 Track 2 브랜치에서 작업한다.

## 5. 전체 의존 순서

```text
T0 연구·Git 거버넌스
 -> T1 Phase 19 증거 보존
 -> T2 PIT 데이터 계약과 인과성 테스트
 -> T3 지표·비용·benchmark 계약
 -> T4 Phase 19 구성 분해와 최소화
 -> T5 데이터·covariance 기반 모델
 -> T6 예측과 optional BL
 -> T7 시나리오와 ambiguity set
 -> T8 통합 의사결정 최적화
 -> T9 daily risk governor와 실행
 -> T10 사전등록 model selection
 -> T11 다중시장 외부검증
 -> T12 통계·경제성 검정
 -> T13 shadow/live 검증
 -> T14 승격 또는 기각
```

앞 단계 Gate가 실패하면 뒤 단계 구현을 시작하지 않는다.

## 6. T0: 연구·Git 거버넌스

### 목적

현재 매우 큰 dirty worktree와 과거 실험을 새 연구의 일부로 잘못 섞지 않도록 한다.

### 작업

1. 추적 파일의 수정, untracked source, 데이터, 결과, 임시 파일을 분류한다.
2. 사용자 변경인 `run_walkforward.py`, `src/models.py`, `src/optimization.py`, `src/trainer.py`를 별도 diff로 검토한다.
3. 필요한 변경만 명시적으로 커밋하고 원격에 push한다.
4. 대용량 결과와 임시 bundle은 Git 추적 대상과 artifact storage 대상으로 구분한다.
5. 현재 공식 기준선을 가리키는 annotated tag 또는 immutable commit을 만든다.
6. Track 2 구현은 `codex/track2-causal-rebuild` 같은 독립 브랜치에서 시작한다.
7. 모든 이후 실험은 append-only registry에 실행 전 등록한다.

### 산출물

```text
docs/track2_workspace_inventory.md
artifacts/phase19_baseline_manifest.json
experiments/track2_registry.jsonl
```

### Gate T0

- 기준선에 사용된 파일과 사용자 작업의 소유권이 구분되어야 한다.
- 새 브랜치의 시작 commit과 dirty 여부가 manifest에 기록되어야 한다.
- 삭제·이동 없이도 필요한 artifact를 찾을 수 있어야 한다.

## 7. T1: Phase 19 증거 보존

### 목적

Phase 19를 다시 우수하게 보이도록 수정하는 것이 아니라, 향후 모든 모델이 동일 조건에서 비교할 수 있는 불변 benchmark로 보존한다.

### 작업

1. final config의 원본 byte hash와 정규화된 semantic hash를 다른 필드로 저장한다.
2. upstream R6/R7의 raw weights, final weights, asset returns, portfolio returns를 보존한다.
3. daily cache, monthly data, HMM probabilities, macro data의 SHA-256을 기록한다.
4. 정확한 Git commit, dirty diff hash, Python/OS/package/solver 버전을 기록한다.
5. random seed, CVaR scenario seed, fold, execution cost와 state warm-up을 기록한다.
6. optimizer fallback 횟수와 이유를 결과에 필수 기록한다.
7. clean environment에서 가능한 범위까지 재실행하고 동결 trace와 차이를 기록한다.
8. 재현 불가능한 upstream 요소는 `claim_only`, `trace_reproducible`, `end_to_end_reproducible`로 구분한다.

### 필수 manifest 필드

```text
run_id
parent_run_id
created_at_utc
git_commit
git_dirty
git_diff_sha256
config_file_sha256
config_semantic_sha256
data_snapshot_ids
data_file_sha256
upstream_artifact_sha256
daily_cache_sha256
environment_lock_sha256
random_seeds
solver_name_and_version
decision_clock
cost_model
trial_sequence_number
optimizer_fallback_count
```

### 테스트

- 한 byte라도 artifact가 바뀌면 validator가 실패해야 한다.
- 같은 clean environment에서 반복 실행한 결과가 정해진 수치 허용오차 안에서 같아야 한다.
- dirty run은 자동으로 최종 승격 대상에서 제외되어야 한다.

### Gate T1

Phase 19의 재현 수준이 정확히 분류되고 모든 핵심 입력 hash가 존재해야 한다. 재현 불가 요소를 `PASS`로 숨기지 않는다.

## 8. T2: PIT 데이터 계약과 인과성 감사

### 목적

성능을 계산하기 전에 미래 정보가 들어갈 수 없는 구조를 만든다.

### 데이터 불변식

`observation_time`이라는 모호한 단일 필드는 사용하지 않는다. 모든 feature row는 다음을 만족해야 한다.

```text
event_end_time <= availability_time <= decision_time
decision_time <= order_submit_time <= execution_time
feature_vintage is immutable
label_start_time >= execution_time
label_end_time > label_start_time
```

가격처럼 별도 release가 없는 자료는 `availability_time`을 해당 거래소 가격을 실제로 받을 수 있는 시각으로 정의한다. 거시자료는 공식 release timestamp와 vintage를 사용한다. 월말 close를 사용한 feature는 그 close 이후 의사결정에는 사용할 수 있지만 같은 월 수익률을 예측하는 입력으로 사용할 수 없다.

### 작업

1. 모든 데이터 source에 observation, release, revision/vintage, decision, execution 시각을 추가한다.
2. 월말 종가로 계산한 신호가 어느 거래일·가격에 실행되는지 명시한다.
3. HMM/HSMM은 expanding 또는 rolling window로 매 시점 재추정하고 filtered probability만 저장한다. 의사결정 입력은 `P(z_(t+1) | F_t)` 또는 명확히 정의한 `P(z_t | F_t)` 중 하나로 고정한다.
4. 당월 수익을 사용해 만든 당월 상태 확률은 다음 의사결정 이전에 사용할 수 없도록 이동한다. 현재 `y_dates`에 regime/macro row를 same-row 정렬하는 경로는 명시적인 decision-clock 테스트를 통과하기 전까지 사용 금지다.
5. `--pit_hmm`처럼 파싱만 되고 실행 경로에서 사용되지 않는 옵션을 제거하거나 실제 동작과 테스트를 연결한다.
6. `prob_data.csv`가 존재한다는 이유만으로 feature에 자동 추가되는 동작을 금지한다.
7. macro 데이터의 `.bfill()`을 금지하고 release lag와 vintage를 명시한다.
8. VIX, FRED, 가격 결측치는 인과적 forward fill 또는 명시적 missing indicator만 허용한다.
9. 자산의 상장 전, 폐지 후, 데이터 결측 기간을 universe membership 계약으로 관리한다.
10. 공식 연구 데이터는 다운로드 결과가 아니라 content-addressed parquet snapshot으로 고정한다.
11. PIT 파일이 없을 때 non-PIT 파일이나 uniform probability로 자동 전환하지 않고 실행을 실패시킨다. fallback은 별도 smoke-test config에서만 허용한다.
12. HMM 재학습으로 발생하는 label switching은 training-only anchor 또는 permutation-invariant feature로 처리한다. 미래 성과를 보고 Bull/Crisis label을 다시 붙이지 않는다.
13. 가격은 corporate action과 delisting을 포함한 total-return 계약을 사용하고, adjusted-price vendor revision도 snapshot hash로 고정한다.
14. 다중시장에서는 거래소 calendar, timezone, 휴장일, base currency, FX availability를 명시한다. 같은 UTC date라는 이유만으로 아직 마감하지 않은 시장 정보를 사용하지 않는다.

### 필수 테스트

`future_mutation_test`:

- 시점 `t+1` 이후의 모든 입력값을 무작위로 바꿔도 `t` 이전 feature, fitted scaler, state, weight가 변하지 않아야 한다. 결정론 경로는 exact equality, 수치 solver 경로는 사전 정의한 tolerance를 사용한다.

`release_lag_test`:

- macro release 이전 시점의 feature에서 해당 관측치가 보이지 않아야 한다.

`filtered_state_test`:

- smoothed probability와 filtered probability를 의도적으로 다르게 만든 synthetic data에서 모델이 filtered 값만 사용해야 한다.

`decision_clock_test`:

- signal timestamp, order timestamp, fill timestamp, return accrual interval이 겹치거나 역전되면 실패해야 한다.

`implicit_feature_test`:

- 작업 폴더에 임의 CSV를 추가해도 config에 선언하지 않은 feature가 바뀌지 않아야 한다.

`same_row_target_test`:

- target return이 속한 기간의 종가, macro release, regime estimate를 해당 target의 feature로 넣으면 의도적으로 실패해야 한다.

`fold_local_fit_test`:

- scaler, imputer, feature selection, covariance, HMM anchor, calibration이 outer fold의 training subset에서만 fit됐는지 provenance로 검사한다.

### Gate T2

- 모든 causal test가 통과한다.
- feature마다 provenance를 역추적할 수 있다.
- 과거 출력이 미래 데이터 수정에 불변이다.
- 통과 전에는 새로운 모델 성능 실험을 금지한다.

## 9. T3: 지표·비용·benchmark 계약

### 목적

모든 모델이 동일한 경제적 조건에서 평가되도록 한다.

### 표준 지표

학술 RF와 투자 가능한 cash asset을 분리한다.

```text
Academic excess return RF:
  matched-horizon 1-month T-bill total return or audited FF RF

Investable cash sleeve:
  BIL net total return after ETF expense and execution cost

Borrowing/financing rate:
  별도 series, leverage를 허용할 때만 사용
```

주지표:

- matched-horizon academic RF 초과수익 Sharpe
- 비용 차감 CAGR
- 사전등록 utility에 대한 benchmark 대비 paired utility differential
- 동일 utility에서 환산한 certainty equivalent return
- CDaR 또는 expected drawdown
- expected shortfall
- turnover와 total implementation shortfall

보조지표:

- 산술 연환산 수익률과 변동성
- Sortino, Calmar, MDD, time under water
- positive month rate
- effective number of assets
- 최대 자산·그룹 비중과 risk contribution
- beta, factor alpha, tracking error
- break-even transaction cost와 capacity

MDD는 한 경로의 요약 통계이므로 단독 최적화 또는 단독 통과 기준으로 사용하지 않는다.

주 utility는 결과를 보기 전에 정한다. 기본 후보는 gross wealth `G=1+R_net`에 대한 CRRA utility이며 `gamma=1`은 log utility다. 연구 mandate에서 하나의 `gamma_primary`를 고정하고 `2/5/10`은 민감도만 보고한다. 가장 좋아 보이는 gamma를 사후 선택하지 않는다.

### 비용 계약

```text
pre_trade_weights = drift(previous_post_trade_weights, realized_asset_returns)
trade_vector = target_post_trade_weights - pre_trade_weights
one_way_turnover = 0.5 * L1(trade_vector)
net_return = self_financing_return(
    target weights, asset returns, commissions, half-spread,
    slippage, temporary impact, taxes, financing
)
```

기본 비용과 stress 비용을 분리한다. 10bp 고정비용만 사용하는 결과는 비교용으로 보존하되, 실무 주장은 시간·자산·거래규모별 비용모형으로 판단한다.

현재처럼 `target_t - target_(t-1)`로 계산한 turnover는 drift를 무시한 근사치이므로 legacy metric으로만 남긴다. 최종 evaluator는 실제 사전거래 보유비중과 체결 notional을 사용해야 한다.

### 최소 benchmark

```text
Cash/T-bill
SPY buy-and-hold
60/40
1/N current universe
inverse volatility
Ledoit-Wolf minimum variance
risk parity and HRP
simple time-series momentum
simple cross-sectional momentum
Phase 19 Frozen V1
```

모든 benchmark는 동일 데이터 availability, rebalance clock, 비용, universe를 사용한다.

### Gate T3

- 손계산 가능한 2~3개월 toy example과 evaluator 결과가 일치한다.
- Phase 19의 기존 zero-rate 지표와 새로운 excess-return 지표를 혼동 없이 동시에 재현한다.
- 비용 0일 때 gross와 net이 같고, turnover 0일 때 거래비용이 0이어야 한다.

## 10. T4: Phase 19 구성 분해와 최소화

### 목적

새로운 복잡성을 추가하기 전에 현재 성과를 만든 구성과 불필요한 구성을 구분한다.

### factorial ablation

다음 블록을 독립적으로 켜고 끈다.

```text
forecast encoder
learned views
Black-Litterman posterior
CVaR optimizer
regime input
R6/R7 ensemble
S1 volatility target
S3 similarity/conviction
specialist router
stop/reentry
```

필수 비교:

- neural forecast 대 historical/shrinkage forecast
- BL 대 direct forecast
- prior return covariance 대 BL posterior predictive return covariance, 동일 생성모형 기준
- CVaR 대 min-var 대 risk parity
- HMM 대 no-regime 대 단순 volatility state
- current overlay 대 최소 overlay

### 분석

1. 각 블록의 incremental net return, CE, CDaR, turnover를 계산한다.
2. 블록 제거가 두 개 이상의 주요 지표를 개선하면 dominated candidate로 표시한다.
3. 블록 상호작용을 확인하되 전체 OOS에서 새 파라미터를 탐색하지 않는다.
4. 결과는 retrospective diagnosis로만 사용하고 새로운 우월성 증거로 주장하지 않는다.

### Gate T4

- 각 주장된 구성요소에 대응하는 ablation이 존재한다.
- 문서상 이름과 실제 실행 클래스·입력이 일치한다.
- Transformer 경로에서 사용되지 않는 regime/macro 기능을 사용한다고 주장하지 않는다.
- S3처럼 지배당한 구성은 제거하거나 유지 이유를 경제적으로 증명한다.

## 11. T5: 최소 후보 M0와 covariance 기반 재구축

### 목적

복잡한 neural/meta 모델 전에 강하고 해석 가능한 최소 후보를 만든다.

### M0 구조

```text
shrinkage factor covariance
simple expected-return prior
long-only constrained optimizer
explicit turnover and cost penalty
cash asset
no regime
no neural network
no stop overlay
```

### covariance

12개월, 13자산 sample covariance를 공식 추정치로 사용하지 않는다. 후보:

- Ledoit-Wolf shrinkage
- exponentially weighted shrinkage
- dynamic factor covariance
- robust covariance sensitivity

공분산 양의 정부호성, condition number, estimation error를 매 시점 기록한다.

### 초기 연구 IPS 제약

다음은 최종 진리가 아니라 집중 위험을 검증하기 위한 초기 연구 IPS 예시다. 실제 값은 기대성과가 아니라 투자 mandate, 유동성, capacity, 법적·운영 제약에서 도출한다.

```text
long-only
sum weights = 1
single asset cap = 35%
group cap = 60%
minimum cash floor is regime-independent unless explicitly tested
effective N constraint candidate: sum_i(w_i^2) <= 0.25
turnover and liquidity constraints
```

`1 / sum_i(w_i^2) >= 4`는 위의 convex quadratic constraint와 동치다. `when feasible`라는 표현으로 실행 중 조용히 완화하지 않는다. hard constraint, soft penalty, contingency constraint의 우선순위와 infeasibility 정책을 사전에 고정한다. cap은 `25/35/50%` 민감도 분석을 수행하되 holdout 결과로 선택하지 않는다.

### Gate T5

- optimizer constraint 위반이 수치 허용오차 이상이면 실패한다.
- infeasible 또는 solver error는 fail-closed하며 fallback을 성과에 섞지 않는다.
- M0가 모든 시점에서 이유와 risk contribution을 출력한다.
- M0가 단순 benchmark보다 못해도 결과를 보존하고 다음 단계의 비교 기준으로 사용한다.

## 12. T6: 확률 예측과 optional Black-Litterman

### 목적

예측과 view 결합이 결정 품질을 실제로 개선하는지 분리 검증한다.

### 예측 계층

1. factor/state-space prior로 excess return과 covariance를 추정한다.
2. filtered regime belief는 hard label이 아니라 확률로 입력한다.
3. neural model은 prior의 residual distribution만 학습하는 작은 모델부터 시작한다.
4. 예측기는 mean뿐 아니라 quantile, scale 또는 scenario generator를 출력한다.
5. rolling OOS residual로 calibration과 forecast skill을 측정한다.

### BL을 유지할 조건

```text
P: 사전에 정의한 absolute/relative/factor views
Q: 월 또는 해당 horizon의 excess-return 단위
Omega: rolling OOS view forecast error covariance
tau and prior: config에 명시
posterior mean and covariance: 모두 downstream에서 사용 또는 사용하지 않는 이유 명시
```

정확한 Bayesian convention을 고정한다.

```text
Prior on unknown mean:
  mu ~ N(pi, tau * Sigma)

View likelihood:
  q | mu ~ N(P * mu, Omega)

Posterior mean uncertainty:
  M = [(tau*Sigma)^(-1) + P' Omega^(-1) P]^(-1)

Posterior predictive return covariance, under the stated independent innovation model:
  Sigma_predictive = Sigma + M
```

`M`만 미래 수익률 covariance로 사용하는 것과 `Sigma`만 반환하는 것은 서로 다른 모델이다. `prior`, `posterior-mean-uncertainty`, `posterior-predictive`라는 이름을 구분하고 config와 논문에서 정확히 보고한다. 다른 BL 해석을 사용하면 생성모형과 공식을 별도로 명시한다.

자유롭게 학습된 `P/Q/Omega`를 동시에 사용하려면 식별성 제약과 별도 시뮬레이션 검증이 필요하다. 그렇지 않으면 해당 구조를 제거한다.

### 필수 비교

```text
M0
M0 + forecast mean only
M0 + forecast distribution
M0 + fixed-view BL
M0 + learned-view BL, only if identifiable
direct decision policy, diagnostic only
```

### Gate T6

- forecast skill은 OOS calibration, log score/CRPS, direction만이 아니라 최종 CE로 평가한다.
- BL이 direct forecast보다 지속적으로 낫지 않으면 BL을 핵심 모델에서 제외한다.
- 사용되지 않는 입력에 gradient나 이름만 존재하는 상태를 허용하지 않는다.
- P/Q/Omega scale invariance와 permutation을 이용한 identifiability test를 통과하지 못한 learned-view 모델은 해석 가능한 view를 생성한다고 주장하지 않는다.

## 13. T7: 시나리오와 분포 불확실성

### 목적

짧은 표본의 단일 Student-t Monte Carlo에 의존하지 않고 정상·위기·미관측 위험을 함께 표현한다.

### 확률 시나리오

```text
calibrated predictive scenarios with normalized probabilities
stationary/block-bootstrap residual paths
filtered-regime conditional residual paths
```

### 비확률 stress set

```text
historical named episodes
hypothetical inflation shock
liquidity and correlation-break shock
cash/bond failure shock
```

발생확률을 정당화할 수 없는 hypothetical stress를 CVaR empirical distribution에 임의로 섞지 않는다. Stress는 별도 worst-case loss, feasibility constraint, reverse stress test로 사용한다. Historical episode를 확률 시나리오에 넣는 경우 sampling weight의 경제적 의미를 사전에 명시한다.

### ambiguity set

Wasserstein 또는 phi-divergence radius는 full OOS 성과로 튜닝하지 않는다. 각 outer fold의 training 내부 calibration에서만 정한다. ground metric, asset scaling, support, tail assumption, sample dependence를 명시한다.

고전적인 Wasserstein finite-sample guarantee를 serially dependent, regime-switching residual에 자동 적용하지 않는다. 필요한 iid/light-tail 가정이 깨지면 `theoretical guarantee`가 아니라 `empirical robustness procedure`로 명명하고, block 또는 mixing 가정에 맞는 별도 정리가 있을 때만 보장 표현을 사용한다.

### 테스트

- scenario seed 변화에 대한 weight와 risk 민감도
- correlation이 1에 가까운 stress
- 모든 위험자산이 동시에 하락하는 stress
- cash와 bond correlation break
- 짧은 history와 결측 history
- ambiguity radius 0과 매우 큰 값의 경계 동작

### Gate T7

- nominal tail-risk와 realized exceedance의 calibration을 보고한다.
- scenario 수를 늘렸을 때 결정이 수렴하거나 불안정성이 명시되어야 한다.
- stress가 단순히 과거 최악 한 달을 복사한 것이 아니라 경제적 충격으로 설명 가능해야 한다.
- probabilistic scenario weights 합이 1이고 stress set이 그 분포와 분리되어야 한다.

## 14. T8: 통합 의사결정 최적화

### 목적

수익 예측 뒤 여러 heuristic overlay를 붙이는 대신 비용과 위험을 하나의 결정 문제로 통합한다.

### 상태

```text
current wealth
high-water mark and drawdown
current holdings
forecast distribution
regime belief
remaining risk budget
liquidity and cost state
```

### 후보 목적과 위험 제약 선택

```text
maximize expected utility of net wealth
         or its explicitly derived robust counterpart
         - switching penalty

subject to:
  budget and long-only constraints
  asset/group/risk-contribution limits
  turnover and liquidity limits
  one pre-registered primary risk constraint:
    A. horizon loss CVaR/ES, or
    B. scenario-path CDaR/drawdown risk
  cash and solvency requirements
```

CVaR와 CDaR를 동시에 넣으면 같은 하방 위험을 이중으로 벌하고 infeasibility를 만들 수 있다. 먼저 A와 B를 별도 candidate로 비교한다. 둘을 동시에 사용할 경우에는 하나를 hard constraint, 다른 하나를 monitoring limit으로 두고 incremental value와 feasibility를 증명한다.

monthly 또는 weekly receding horizon으로 풀고 첫 행동만 실행한다.

비용의 기준은 `previous target`이 아니라 drifted pre-trade weights다. optimizer와 evaluator가 동일한 self-financing wealth recursion을 공유해야 하며, 비용을 objective에서 한 번, realized return에서 한 번 중복 차감하지 않도록 단일 cost engine을 사용한다.

### solver 정책

1. solve 전 feasibility를 확인한다.
2. optimal/acceptable accuracy 상태만 거래 신호로 승인한다.
3. inaccurate, infeasible, timeout을 각각 기록한다.
4. 실패 시 사전 정의한 `hold_previous` 또는 안전 포트폴리오를 사용한다.
5. 연구 backtest의 solver 실패는 임의 portfolio로 대체하지 않고 해당 candidate run을 실패 처리한다.
6. live 운영에는 `hold_current`, cancel order, approved safe portfolio 같은 contingency가 반드시 있어야 하지만 이는 연구 solver fallback과 별도 통계로 기록한다.
7. 최종 승격 후보의 unresolved research-solver failure는 0회를 원칙으로 한다.

### Gate T8

- 모든 constraint에 property-based test가 있다.
- weight perturbation과 forecast perturbation에 대한 안정성 보고가 있다.
- posterior predictive return covariance를 사용한다고 선언하면 생성모형과 수식이 실제 objective와 risk report에 반영된다.
- concentration, turnover, cost가 예상 가능한 방향으로 반응한다.
- optimizer가 계산한 predicted cost와 evaluator의 realized cost가 동일 거래벡터에서 출발한다.

## 15. T9: 독립 daily risk governor와 실행

### 목적

알파·할당 모델과 운영상 안전장치를 분리한다.

### risk governor 상태기계

```text
NORMAL
SOFT_DERISK
HARD_DERISK
RECOVERY_WAIT
GRADUAL_REENTRY
```

모든 전이는 관측 가능한 일별 데이터로 계산하고 다음 거래 가능한 시점에만 실행한다.

### 작업

- next-open 또는 VWAP 실행 convention 고정
- half-spread, slippage, impact, partial fill, delayed fill 구현
- drawdown, realized volatility, liquidity alarm 구현
- hysteresis와 minimum dwell time으로 불필요한 왕복거래 제한
- 데이터 결측, 가격 stale, broker reject, solver failure에 대한 kill switch 구현
- state와 주문·체결을 immutable event log로 기록

### 필수 테스트

- 각 상태 전이의 단위 테스트
- 당일 저가를 보고 당일 종가에 체결하는 look-ahead 금지 테스트
- gap-open과 limit/no-fill 테스트
- soft/hard stop이 같은 날 중복 비용을 발생시키지 않는 테스트
- recovery/reentry가 warm-up 없이 초기화되지 않는 테스트

### Gate T9

- stop이 성과를 좋게 만드는 사후 overlay가 아니라 독립 운영정책으로 설명된다.
- 비용 2배와 3배 stress에서 파산적 turnover가 발생하지 않는다.
- state reconstruction이 event log에서 완전히 가능하다.

## 16. T10: 사전등록 model selection

### 오염 구간 처리

`2016-2025`와 사전등록 이전에 연구자가 결과를 열람한 모든 `2026` 데이터는 retrospective development evidence로만 취급한다. 진정한 temporal holdout은 사전등록 commit 이후 처음 도착하는 데이터부터 시작한다.

### 데이터 구획

```text
Retrospective development:
  nested expanding walk-forward over known history
  every transform is fitted inside each outer-training window

Locked domain validation:
  사전에 선택하고 결과 접근을 차단한 별도 국가·자산군

Prospective temporal validation:
  protocol freeze 이후 새로 도착하는 시장 데이터
```

### 선택 규칙

1. 주목적은 사전등록한 primary benchmark 대비 paired net utility differential이며 CE는 같은 utility의 해석 단위다.
2. tail-risk, concentration, turnover는 제약으로 둔다.
3. 초과수익 Sharpe, CAGR, MDD는 결과로 보고한다.
4. 모델 family와 hyperparameter budget을 실행 전에 고정한다.
5. trial 하나마다 registry sequence를 증가시킨다.
6. 실패한 trial을 삭제하지 않는다.
7. locked domain 결과는 최종 config 동결 후 한 번만 연다.
8. 실패 후 같은 holdout을 보며 재튜닝하면 새 연구 버전으로 분리하고 기존 실패를 보고한다.
9. label horizon이 H기간이면 outer boundary 직전 겹치는 label을 최소 H-1기간 purge한다. expanding walk-forward에서 미래 자료를 training에 넣지 않는 한 임의의 추가 embargo를 성능에 맞춰 선택하지 않는다.
10. scaler, imputer, PCA, feature selection, regime anchor, covariance, calibration, cost fit을 모두 inner/outer training 경계 안에서 다시 fit한다.

### Gate T10

- protocol 문서와 Git hash가 결과 열람 전에 존재한다.
- 전체 trial 수가 DSR/PBO/SPA 계산에 반영된다.
- holdout 접근 로그가 남는다.
- outer test fold를 사용해 architecture를 반복 수정했다면 그 fold는 더 이상 unbiased test가 아니며 retrospective validation으로 강등한다.

## 17. T11: 다중시장 외부검증

### 권장 시장 계층

```text
Domain A: current US multi-asset ETFs, retrospective only
Domain B: international equity/bond allocation
Domain C: sector or industry portfolios
Domain D: futures-based multi-asset allocation
Domain E: equity cross-section or factor portfolios
```

모든 domain을 한 모델에 억지로 맞추지 않는다. 같은 핵심 결정원리와 사전등록된 calibration 규칙이 유지되는지를 본다.

### 보고 방식

- 시장별 결과와 pooled 결과를 모두 보고한다.
- 한 시장의 대규모 이익이 다른 시장 실패를 가리지 않게 한다.
- 표본 길이, 거래 가능성, survivorship, 통화, 세금 차이를 명시한다.
- 비용과 유동성은 시장별로 추정한다.

### Gate T11

- 최소 3개 domain에서 동일 방향의 utility 또는 risk-adjusted improvement는 일반성 검토의 필요조건일 뿐 통계적 충분조건이 아니다.
- 한 시장에만 성공하면 해당 시장에 한정해 주장한다.
- data vendor를 바꾸면 동일 snapshot protocol을 적용한다.
- 같은 달의 글로벌 충격을 공유하는 시장을 독립 표본으로 세지 않는다. calendar-time cluster, hierarchical model 또는 market-level block으로 dependence를 반영한다.

## 18. T12: 통계·경제성 검정

### 통계 검정

```text
stationary/block bootstrap confidence intervals
probabilistic Sharpe ratio
deflated Sharpe ratio using every recorded trial
White Reality Check
Hansen SPA
Ledoit-Wolf or robust Sharpe-difference test
HAC factor alpha
CSCV/PBO
seed and fold sensitivity
```

검정별 역할을 구분한다.

- `SPA/Reality Check`: 사전등록 candidate family의 paired loss differential이 benchmark보다 우월한지 검사한다. loss는 primary utility와 일치시키고 stationary bootstrap을 사용한다.
- `Ledoit-Wolf`: 동일 기간 두 전략의 초과수익 Sharpe 차이에 대한 studentized time-series bootstrap 신뢰구간이다.
- `DSR`: 비정규성과 선택 편향을 고려하는 진단이다. 실제 전체 trial 수와 trial 간 상관을 무시한 임의 trial count를 사용하지 않는다.
- `PBO/CSCV`: 충분한 candidate panel과 사전 정의된 block partition이 있을 때만 사용한다. 일반 expanding walk-forward 결과에 공식을 기계적으로 적용하지 않는다.
- `HAC factor alpha`: 선형 factor 설명력과 잔차 alpha를 검사하며 경제적 utility 우월성 검정과 동일하지 않다.

모든 검정을 동시에 통과해야 한다는 사후 규칙을 만들지 않는다. primary hypothesis, family-wise error 또는 FDR 처리, 유의수준, bootstrap 방법을 protocol에 먼저 고정한다.

### 경제성 검정

```text
certainty-equivalent gain under multiple risk aversion levels
break-even transaction cost
capacity under spread and impact assumptions
turnover decomposition
asset and factor contribution
concentration and effective N
worst episode attribution
time under water
liquidity stress and delayed execution
```

### 주장 수준

1. `Descriptive`: 한 경로에서 좋은 결과를 보였다.
2. `Robust`: bootstrap, 비용, seed, 구간 변화에서 방향이 유지됐다.
3. `Comparative`: multiple testing을 고려한 benchmark 우월성이 있다.
4. `General`: 잠긴 다중시장과 prospective data에서 유지됐다.

검정이 실패하면 낮은 수준의 주장으로 내려가며 결과를 숨기지 않는다.

### Gate T12

- 강한 comparative claim에는 사전등록한 유의수준과 multiple-testing 보정 통과가 필요하다.
- 유의하지 않더라도 효과크기와 신뢰구간을 보고한다.
- triple target 통과만으로 승격하지 않는다.
- 짧은 월별 표본에서 p-value 하나를 절대적 판정으로 사용하지 않고 paired effect, uncertainty, external evidence를 함께 본다.

## 19. T13: Shadow 및 live 검증

### Shadow 단계

최소 운영 항목:

- 매 의사결정 당시 입력 snapshot 보존
- signal, order, theoretical fill, actual/paper fill 비교
- 예상비용과 실현비용 차이
- data latency와 결측
- solver 상태와 certificate
- drift와 calibration alarm
- 수동 개입과 이유

권장 기간은 최소 `12-24개월`이다. 월별 전략의 12-24개 결정은 통계적 우월성을 입증하기에 부족하므로 이 단계는 주로 데이터·체결·운영 안정성 Gate다. 성과 추론은 더 긴 prospective 누적자료와 독립 시장 증거가 필요하다.

### 승격 전 운영 시험

- broker/API 장애 연습
- stale data 및 잘못된 corporate action 연습
- 주문 거절과 partial fill 연습
- 모델·데이터 rollback 연습
- risk limit breach 및 kill switch 연습
- 동일 의사결정 재구성 시험

### Gate T13

- 실현 비용이 가정 범위 안에 있다.
- 운영 실패가 portfolio limit 위반으로 이어지지 않는다.
- paper와 backtest의 신호 차이를 모두 설명할 수 있다.
- prospective 결과가 나쁠 때 모델을 몰래 수정하지 않는다.

## 20. T14: 승격 또는 기각

새 모델이 Phase 19를 대체하려면 다음을 모두 충족해야 한다.

1. 깨끗한 환경에서 end-to-end 재현 가능하다.
2. causal contract와 future mutation test를 통과한다.
3. 모든 핵심 구성의 ablation과 경제적 이유가 있다.
4. 사전등록 primary benchmark 대비 paired net utility와 동일 utility의 CE가 개선된다.
5. tail-risk와 concentration 제한을 만족한다.
6. 비용·seed·fold·scenario sensitivity가 허용 가능하다.
7. 잠긴 외부 domain 결과가 사전등록 기준을 충족한다.
8. 전체 trial을 고려한 통계적 불확실성을 정직하게 보고한다.
9. unresolved research-solver failure가 없고 별도의 운영 contingency 경로가 검증됐다.
10. shadow 운용에서 데이터, 체결, drift 문제가 관리 가능하다.

하나라도 핵심 Gate가 실패하면 Phase 19를 교체하지 않는다. 실패 후보는 삭제하지 않고 연구 결과로 보존한다.

## 21. 통합 Acceptance Gate 표

| Gate | 질문 | 통과 기준 |
|---|---|---|
| G0 Governance | 무엇을 실행했고 몇 번 시도했는가? | commit, diff, config, data, trial ledger 완전 |
| G1 Reproduction | 같은 결과를 다시 만들 수 있는가? | clean end-to-end 또는 재현 수준의 정직한 분류 |
| G2 Causality | 미래 정보가 과거 결정에 영향을 주는가? | causal/property tests 100% 통과 |
| G3 Metric parity | 비교 조건이 같은가? | clock, RF, 비용, universe 일치 |
| G4 Simplicity | 각 모듈이 필요한가? | full ablation, dominated block 제거 |
| G5 Decision quality | 예측이 순의사결정을 개선하는가? | 사전등록 utility와 위험제약 기준 incremental value |
| G6 External evidence | 본 적 없는 domain에서도 유지되는가? | preregistered locked-domain 기준 통과 |
| G7 Practicality | 실제 비용과 장애를 견디는가? | capacity, execution, shadow, fail-closed 통과 |
| G8 Promotion | Phase 19를 교체할 근거가 있는가? | G0-G7 모두 통과 |

## 22. 첫 구현 Sprint의 정확한 순서

새 모델을 바로 학습하지 않는다. 첫 Sprint는 다음 15개 ticket으로 고정한다.

1. `T2-001`: tracked/untracked/ignored artifact inventory 생성
2. `T2-002`: 사용자 수정 4개 파일의 diff와 의도 문서화
3. `T2-003`: Phase 19 source/result/data hash manifest 생성
4. `T2-004`: 기존 validator가 검증하는 것과 하지 않는 것 목록화
5. `T2-005`: 표준 `DecisionClock` dataclass와 invariant 구현
6. `T2-006`: `FeatureAvailability` schema 구현
7. `T2-007`: future mutation causal test 구현
8. `T2-008`: HMM filtered/shift timing test 구현
9. `T2-009`: implicit feature loading 차단 테스트 구현
10. `T2-010`: academic RF와 investable cash를 분리한 Sharpe/CAGR/CDaR/utility contract 구현
11. `T2-011`: drifted holdings 기반 self-financing turnover-cost toy example과 단위 테스트 구현
12. `T2-012`: benchmark interface와 1/N, 60/40 구현
13. `T2-013`: clean Phase 19 adapter 실행
14. `T2-014`: optimizer fallback audit와 fail-closed 명세 작성
15. `T2-015`: Sprint 결과와 Gate T0-T3 판정 문서 작성

첫 Sprint 종료 시점에도 새 neural model은 없어야 정상이다. 기반이 통과하면 두 번째 Sprint에서 factorial ablation과 M0를 구현한다.

## 23. 후속 Sprint

### Sprint 2: 분해와 최소모델

- factorial ablation harness
- Phase 19 block attribution
- S3 및 router 지배성 검토
- M0 covariance/optimizer
- concentration constraints

종료 Gate: T4-T5

### Sprint 3: 확률 예측과 BL 판정

- factor/state-space prior
- filtered regime belief
- forecast calibration
- fixed-view BL adapter
- direct forecast 대 BL 비교

종료 Gate: T6

### Sprint 4: 분포 강건 의사결정

- scenario mixture
- ambiguity calibration
- pre-registered CVaR, path-CDaR, or justified DRO optimizer candidate
- solver certificate

종료 Gate: T7-T8

### Sprint 5: 실행 안전성

- daily risk governor
- fill/impact simulator
- state-machine tests
- cost and operational stress

종료 Gate: T9

### Sprint 6: 사전등록과 외부검증

- model family와 budget 동결
- locked domain 생성 및 접근 통제
- nested walk-forward
- one-shot external evaluation

종료 Gate: T10-T11

### Sprint 7: 통계·논문 패키지

- 모든 trial 기반 DSR/PBO/SPA
- economic value와 capacity
- model card, data card, limitations
- reproducible paper tables

종료 Gate: T12

### Sprint 8: Shadow 운영

- scheduled inference
- immutable decision log
- broker/paper adapter
- monitoring and incident drills

종료 Gate: T13-T14

## 24. 예상 일정

일정은 Gate 통과를 전제로 한 범위이며, 성능이 좋다는 이유로 테스트 단계를 줄이지 않는다.

| 구간 | 예상 기간 | 핵심 결과 |
|---|---:|---|
| T0-T3 | 4-8주 | 재현성, PIT, 지표, benchmark 기반 |
| T4-T5 | 4-6주 | 구성 분해와 최소모델 |
| T6-T9 | 10-18주 | 후보 예측·결정·실행 시스템 |
| T10-T12 | 8-16주 | 사전등록 다중시장 증거와 통계 |
| T13 | 12-24개월 | prospective shadow evidence |
| T14 | Gate 이후 | 승격, 논문 또는 기각 |

## 25. 최종 연구 주장 형태

가장 강한 주장은 모든 Gate를 통과한 뒤에만 다음처럼 쓸 수 있다.

> 본 연구는 point-in-time 정보, 보정된 분포 예측, 사전등록 절차에서 선택된 tail-risk 의사결정 방식, 명시적 실행비용을 하나의 재현 가능한 시스템으로 연결했다. 선택된 방식이 DRO라면 ambiguity set과 보장 가정을, CVaR/CDaR라면 loss와 path 정의를 정확히 명시한다. 모델 family와 선택 절차를 사전등록했으며, 동일한 비용과 정보 조건에서 단순 benchmark 및 Phase 19 기준선과 비교했다. 개선은 잠긴 다중시장 검증과 prospective shadow evidence에서 평가되었고, 모든 실험 시행과 실패를 포함한 통계적 불확실성을 보고한다.

외부검증이나 통계 Gate가 실패하면 다음처럼 낮춰야 한다.

> 본 연구는 인과적이고 재현 가능한 tail-risk allocation framework를 구현했으며 retrospective 실험에서 경제적으로 유의미한 후보 결과를 확인했다. 다만 독립적인 우월성과 일반성은 아직 입증되지 않았다.

## 26. 즉시 결정 사항

구현에 들어가기 전 다음을 명시적으로 확정한다.

- Track 1과 Track 2의 저장소 및 실험 registry 분리
- Phase 19는 immutable retrospective baseline으로 유지
- 기존 Phase 20 sleeve/meta 계획은 T4 이후 근거가 있을 때만 재검토
- 2024-2025를 validation이라고 부르지 않음
- 사전등록일 이후 데이터만 prospective temporal evidence로 사용
- 주목적은 사전등록 benchmark 대비 paired net utility, CE는 해석 단위, tail risk는 제약
- 표준 Sharpe는 초과수익 기준
- 실패 결과와 전체 trial 수를 영구 보존

이 결정들이 확정되면 실제 첫 구현 작업은 `T2-001`부터 시작한다.

## 27. Formal Research Protocol

이 절은 구현 전에 채워야 하는 protocol template이다. 값이 비어 있으면 locked-domain 평가를 실행할 수 없다.

### 27.1 투자 mandate와 primary benchmark

```yaml
mandate:
  investor_type: null
  base_currency: USD
  rebalance_frequency: monthly
  leverage_allowed: false
  shorting_allowed: false
  liquidity_horizon_days: null
  maximum_drawdown_tolerance: null
  tail_risk_horizon_months: null

primary_benchmark:
  policy_name: null
  economic_reason: null
  selection_date: null
  config_sha256: null

secondary_benchmarks:
  - 1_over_N
  - 60_40
  - shrinkage_minvar
  - risk_parity
  - simple_momentum
  - phase19_frozen_v1
```

Primary benchmark는 결과가 가장 약한 benchmark로 고르지 않는다. 투자 mandate가 balanced allocation이면 사전 고정 60/40 또는 risk-matched simple allocation을, 방법론 자체를 평가하면 1/N 또는 shrinkage min-var를 선택할 수 있다. 이유와 config를 결과 열람 전에 고정한다.

### 27.2 Primary estimand

월 `t`의 모델과 benchmark 순수익을 각각 `R_M,t`, `R_B,t`라 한다. Gross wealth return은 다음과 같다.

```text
G_M,t = 1 + R_M,t
G_B,t = 1 + R_B,t
```

CRRA utility는 다음과 같다.

```text
u_gamma(G) = log(G),                            gamma = 1
u_gamma(G) = (G^(1-gamma) - 1) / (1-gamma),   gamma != 1
```

Primary paired utility differential:

```text
d_t = u_gamma_primary(G_M,t) - u_gamma_primary(G_B,t)
Delta_U = E[d_t]
```

Primary hypothesis:

```text
H0: Delta_U <= 0
H1: Delta_U > 0
```

`gamma_primary`, horizon, benchmark, cost model은 protocol freeze 전에 고정한다. `gamma=2/5/10`은 민감도 표이며 가장 큰 Delta_U를 primary로 재선택하지 않는다.

`G <= 0`이면 CRRA/log utility가 정의되지 않는다. 이를 작은 양수로 clip하지 말고 insolvency event와 `-infinity` utility로 처리하거나, bounded utility를 protocol에서 사전에 선택한다. Long-only/no-leverage라도 instrument failure와 execution loss를 포함해 이 조건을 테스트한다.

위의 `Delta_U`는 한 기간의 paired welfare score다. `gamma != 1`일 때 월별 utility 평균은 terminal wealth의 CRRA expected utility와 일반적으로 같지 않다. 장기 투자자의 후생을 주장하려면 별도로 terminal 또는 recursive utility estimand를 정의한다. 본 계획의 기본 primary inference는 해석이 명확한 per-period paired score로 제한한다.

### 27.3 CE 해석

CE는 primary utility와 동일한 단위로 역변환한다. Mean-variance CE와 CRRA CE를 같은 이름으로 섞지 않는다.

```text
CE_gamma = u_gamma^(-1)(mean_t[u_gamma(G_t)]) - 1
```

월 CE를 연환산할 때 독립성 가정을 암묵적으로 사용하지 않는다. 보고서에는 monthly utility CE와 realized multi-period wealth CE를 구분한다.

### 27.4 Risk estimands

Primary risk measure는 다음 중 하나만 사전 선택한다.

```text
A. ES_alpha of H-period net portfolio loss
B. CDaR_alpha of H-period simulated wealth paths
```

Secondary risk endpoints:

```text
realized MDD
time under water
worst rolling H-period return
realized ES exceedance
liquidity-adjusted loss
```

Risk claim은 superiority보다 non-inferiority가 적합할 수 있다.

```text
H0_risk: Risk_model - Risk_benchmark >= noninferiority_margin
H1_risk: Risk_model - Risk_benchmark < noninferiority_margin
```

Non-inferiority margin은 historical result를 보고 정하지 않고 mandate 또는 economic loss에서 도출한다.

### 27.5 Promotion estimand

Model promotion은 다음 conjunctive rule을 권장한다.

```text
1. Primary utility superiority evidence
2. Pre-registered tail-risk non-inferiority
3. Hard operational and concentration constraints satisfied
4. No unresolved causal or solver failure
```

수익률, Sharpe, MDD 중 우연히 좋아진 조합으로 규칙을 교체하지 않는다.

Utility superiority와 risk non-inferiority를 모두 만족해야 하는 주장은 intersection-union 구조로 사전등록한다. 각각의 component test와 alpha를 고정한다. 여러 utility, 여러 alpha, 여러 benchmark 중 하나만 통과하면 성공으로 보는 union claim에는 별도 multiplicity correction이 필요하다.

## 28. Exact Decision Clock and Return Contract

### 28.1 필수 timestamp

| 필드 | 의미 |
|---|---|
| `event_start_time` | 원자료가 측정되기 시작한 시각 |
| `event_end_time` | 측정구간이 끝난 시각 |
| `availability_time` | 시스템이 합법적으로 해당 값을 받을 수 있는 최초 시각 |
| `revision_vintage` | 당시 공개된 자료 버전 |
| `feature_cutoff_time` | 해당 결정의 feature 입력 마감 |
| `decision_time` | 모델이 target을 생성한 시각 |
| `order_submit_time` | 주문을 제출한 시각 |
| `execution_time` | 체결 또는 simulation fill 시각 |
| `label_start_time` | 평가 수익률이 시작되는 시각 |
| `label_end_time` | 평가 수익률이 끝나는 시각 |

필수 순서:

```text
event_end <= availability <= feature_cutoff <= decision
decision <= order_submit <= execution <= label_start < label_end
```

Execution price가 label의 시작 가격이면 `execution_time == label_start_time`을 허용한다.

### 28.2 월별 표준 clock

권장 convention:

```text
Month t last trading day close:
  prices and features through close(t) become available

After close(t):
  filtered state and target weights w_target,t are computed

First tradable session after month t:
  order submitted and filled at pre-registered next-open/VWAP rule

Holding interval:
  fill(t) to fill(t+1)
```

따라서 `close(t)`를 사용한 regime probability는 `month t` 수익률의 예측값이 아니라 다음 holding interval의 입력이다. 현재 sequence notation `X[t-12:t-1] -> y[t]`와 외부 regime row의 날짜를 합칠 때 이 계약으로 row를 다시 명명해야 한다.

### 28.3 거시자료 clock

예를 들어 observation month가 3월이어도 4월 중 발표되면 3월 말 결정에는 사용할 수 없다. 각 값은 observation period가 아니라 release timestamp 기준으로 join한다. Revision이 있는 자료는 당시 vintage만 허용한다.

### 28.4 Daily governor clock

Daily close trigger:

```text
observe close(d)
update state after close(d)
execute no earlier than next eligible session
```

Intraday trigger를 사용하려면 tick/bar timestamp, order latency, quote availability를 보존한다. OHLC의 daily low와 close만으로 intraday 체결 순서를 추정하지 않는다.

## 29. Self-Financing Wealth, Turnover, and Cost Contract

### 29.1 Drifted pre-trade holdings

이전 post-trade weight가 `w_(t-1)^+`이고 그 이후 자산 총수익률이 `r_t`이면 rebalance 직전 비중은 다음과 같다.

```text
w_t,i^- = w_(t-1),i^+ * (1 + r_t,i)
          / [1 + sum_j w_(t-1),j^+ * r_t,j]
```

배당, corporate action, cash accrual을 `r_t`에 포함한다.

### 29.2 Trade and turnover

비용이 0인 weight-space oracle은 다음과 같다.

```text
Delta_w_t = w_t^+ - w_t^-
one_way_turnover_t = 0.5 * sum_i |Delta_w_t,i|
```

비용이 존재하고 `w_t^+`가 post-cost NAV 기준 목표비중이면 exact dollar trade는 implicit하다.

```text
q_t,i = NAV_t^+ * w_t,i^+ - NAV_t^- * w_t,i^-
C_t = Cost(q_t, market_state_t)
NAV_t^+ = NAV_t^- - C_t
sum_i q_t,i = -C_t
gross_notional_traded_t = sum_i |q_t,i|
one_way_turnover_t = gross_notional_traded_t / (2 * NAV_t^-)
```

Cost가 trade size에 의존하므로 `q_t`와 `NAV_t^+`를 fixed point 또는 동등한 self-financing solve로 계산한다. 작은 비용에서 `0.5*L1(w^+-w^-)`를 근사로 사용할 수 있지만 공식 실무 결과에는 approximation error를 보고한다.

현금 유입·유출이 있으면 external flow를 먼저 분리하고 turnover를 계산한다.

### 29.3 Cost

초기 비용모형:

```text
cost_t =
  sum_i fee_i(q_t,i)
  + sum_i half_spread_i,t * |q_t,i|
  + sum_i impact_i(q_t,i, ADV_i,t, volatility_i,t)
  + taxes_t
```

ETF capacity에서는 화면 거래량만 보지 않고 underlying liquidity와 creation/redemption 구조를 가능한 범위에서 반영한다. Impact parameter는 outer training data 또는 별도 market-microstructure source에서 추정하고 test return으로 역보정하지 않는다.

### 29.4 Net wealth recursion

비용이 rebalance 시작에 발생한다고 가정하면:

```text
NAV_t^+ = NAV_t^- * (1 - cost_t / NAV_t^-)
NAV_(t+1)^- = NAV_t^+ * [1 + (w_t^+)' r_(t+1)]
R_net,t+1 = NAV_(t+1)^- / NAV_t^- - 1
```

Optimizer objective와 evaluator는 동일 cost function을 호출한다. predicted cost와 realized cost는 parameter snapshot만 다르고 수식은 같아야 한다.

### 29.5 비용 테스트 oracle

다음 toy cases를 고정한다.

1. target과 drifted holdings가 같으면 cost와 turnover는 0이다.
2. 비용 0에서 두 자산을 100/0에서 0/100으로 바꾸면 one-way turnover는 100%다.
3. 비용 0에서 가격변동으로 50/50이 60/40이 된 뒤 50/50으로 복귀하면 turnover는 10%다.
4. 비용률을 2배로 하면 linear cost 부분은 정확히 2배다.
5. impact가 convex이면 주문을 키울수록 단위비용이 감소하지 않는다.
6. Exact self-financing solve에서 `sum(q) + Cost(q)`가 tolerance 안에서 0이다.

## 30. Black-Litterman Formal Contract

### 30.1 Dimensions and units

```text
N: assets
K: views
pi: N x 1, horizon-matched excess-return prior
Sigma: N x N, return innovation covariance for same horizon
P: K x N, fixed or separately identified view loading matrix
q: K x 1, view return in same excess-return unit
Omega: K x K, covariance of view forecast error
tau: positive prior-mean uncertainty scale
```

`q`가 월 초과수익이면 `pi`, `Sigma`, `Omega`도 월 horizon에 맞춘다. Annualized mean과 monthly covariance를 같은 식에 넣지 않는다.

`pi`의 출처도 고정한다. Reverse optimization을 사용하면 `pi = delta * Sigma * w_market`의 `delta`, market weights, rebalance date가 모두 PIT여야 한다. Historical/factor forecast를 prior로 쓰면 이를 market-equilibrium return이라고 부르지 않는다.

### 30.2 Posterior

```text
M = [(tau*Sigma)^(-1) + P' Omega^(-1) P]^(-1)
mu_BL = M[(tau*Sigma)^(-1)pi + P'Omega^(-1)q]
```

여기서 `M`은 unknown mean에 대한 posterior uncertainty다. 다음 생성모형을 명시할 때만 predictive covariance를 아래처럼 쓴다.

```text
r_next | mu ~ N(mu, Sigma)
mu | views ~ N(mu_BL, M)
therefore r_next | views ~ N(mu_BL, Sigma + M)
```

다른 convention을 쓰면 이름과 derivation을 새로 정의한다. `sigma_mode=residual` 같은 gradient trick은 Bayesian posterior라고 부르지 않는다.

### 30.3 P, q, Omega governance

- `P`는 absolute, relative, factor view 중 무엇인지 row마다 metadata를 가진다.
- relative view row의 합과 absolute view row의 단위를 테스트한다.
- `q`는 bounded activation의 숫자범위가 아니라 realized return unit으로 calibration한다.
- `Omega`는 training-fold OOS residual로 추정하며 diagonal 가정은 검정 대상이다.
- `tau`와 `Omega`가 비례하도록 정의하면 tau 효과가 상쇄될 수 있으므로 parameterization과 sensitivity를 기록한다.
- P, q, Omega를 함께 학습하면 scale/rotation 비식별성을 분석하고 normalization 또는 structural restriction을 둔다.
- 경제적 해석이 필요 없는 latent Bayesian model로 사용할 수도 있지만 이때 view interpretation 주장은 포기한다.

### 30.4 BL Gate

BL은 다음을 모두 만족할 때만 최종 후보에 남는다.

1. Direct calibrated forecast보다 outer-fold paired utility가 개선된다.
2. View forecast residual이 calibration된다.
3. Posterior convention과 downstream covariance가 일치한다.
4. View scaling에 대한 allocation sensitivity가 안정적이다.
5. Identifiability 또는 제한된 해석 범위를 명시한다.

## 31. Distribution, Scenario, and Guarantee Contract

### 31.1 세 개의 서로 다른 객체

```text
Predictive distribution:
  발생확률을 해석할 수 있는 조건부 미래 분포

Ambiguity set:
  predictive distribution 주변의 가능한 분포 집합

Stress set:
  확률을 부여하지 않은 극단적이지만 경제적으로 가능한 경로 집합
```

세 객체를 하나의 scenario CSV에 넣을 수는 있어도 `scenario_type`, `probability`, `source`, `asof_time`을 구분한다. Stress row의 probability는 null이어야 한다.

### 31.2 Proper scoring

- marginal distribution: CRPS, PIT histogram, quantile coverage
- multivariate distribution: energy score, variogram score, rank diagnostics
- covariance: realized quadratic loss와 condition number
- tail: quantile loss, ES calibration diagnostic
- decision: paired net utility와 constraint violation

Forecast score가 좋아도 decision utility가 나빠질 수 있으므로 두 층을 모두 보고한다.

### 31.3 Guarantee taxonomy

모든 결과 manifest에 다음 필드를 넣는다.

```yaml
guarantee:
  level: none | empirical | assumption_conditional | mathematical
  target: null
  assumptions: []
  theorem_reference: null
  checked_assumptions: []
  known_violations: []
```

예시:

| 방법 | 자동으로 말할 수 없는 것 | 필요한 조건 |
|---|---|---|
| Historical CVaR | 미래 CVaR 보장 | stationary/representative scenario assumption |
| Wasserstein DRO | 비정상 시장의 유한표본 보장 | 해당 theorem의 tail, sampling, support 조건 |
| Split conformal | 시계열 distribution-free coverage | exchangeability 또는 별도 dependence bound |
| Adaptive conformal | 매 시점 조건부 coverage | 적용 알고리즘의 정확한 online assumptions |
| Block bootstrap | true crisis probability | block stationarity와 충분한 effective sample |
| Stress test | 발생확률 | 별도 확률모형 없이는 주장 불가 |

### 31.4 Ambiguity radius

Radius 선택 pipeline:

```text
outer training
  -> inner fit
  -> inner calibration residuals
  -> candidate radius rule
  -> inner validation utility/risk
  -> fixed rule applied to outer test
```

Asset마다 scale이 다르므로 ground metric 전에 training-only scaling을 정의한다. 차원이 높고 표본이 짧으면 factor residual space 또는 structured ambiguity set을 우선 검토한다.

Radius는 두 모드 중 하나만 선택한다.

```text
Theorem mode:
  confidence level과 theorem formula로 radius를 결정
  성능을 보고 radius를 고르지 않음
  모든 theorem assumption을 manifest에서 검사

Empirical mode:
  inner validation에서 utility/risk로 radius rule 선택 가능
  결과는 empirical robustness이며 theorem confidence guarantee를 주장하지 않음
```

두 모드를 섞어 theorem radius 후보 중 성능이 가장 좋은 값을 고른 뒤 동일 confidence guarantee를 주장하지 않는다.

## 32. Nested Walk-Forward Protocol

### 32.1 Outer fold

Outer fold `k`에서:

```text
Train_k: all permitted observations ending at T_k
Purge_k: observations whose labels overlap Test_k
Test_k: next pre-specified contiguous block
```

Expanding training을 기본으로 한다. Rolling training은 structural-break 가설이 사전등록되고 inner selection에서만 선택한다.

### 32.2 Inner fold

Outer training 안에서만 다음을 선택한다.

- architecture family
- feature family
- covariance rule
- BL on/off와 view specification
- risk measure A/B
- ambiguity radius rule
- regularization
- turnover and soft-penalty coefficients

법적·운영 hard constraints는 성능으로 선택하지 않는다.

### 32.3 Fold-local fitting inventory

각 outer fold manifest는 다음 fit cutoff를 저장한다.

```text
imputer_fit_end
scaler_fit_end
feature_selector_fit_end
regime_fit_end
regime_anchor_fit_end
forecast_fit_end
covariance_fit_end
view_calibration_end
scenario_calibration_end
cost_model_fit_end
```

하나라도 outer test에 닿으면 해당 fold를 실패 처리한다.

### 32.4 Purge and embargo

One-step monthly label이면 일반적으로 boundary에서 겹치는 label만 purge하면 된다. Multi-horizon `H`이면 최소 `H-1`기간의 overlap을 제거한다. Training이 항상 test보다 과거인 expanding WFV에서는 test 뒤 embargo가 자동으로 필요하지 않다. CPCV처럼 test 뒤 데이터를 training에 쓰는 설계라면 leakage 구조에 맞는 양방향 purge/embargo를 별도 정의한다.

### 32.5 Randomness

- seed list는 protocol에 고정한다.
- candidate ranking은 best seed가 아니라 seed aggregation rule로 정한다.
- seed를 추가한 것도 trial로 기록한다.
- deterministic solver와 stochastic learner의 variability를 분리한다.

### 32.6 Final rule

Outer folds에서 모델 parameter 하나를 고르는 것이 아니라 model-selection procedure를 평가한다. Locked domain을 열기 전에 outer results로 최종 config 생성 규칙을 고정하고, locked domain에서는 재학습 시점과 calibration rule만 실행한다.

## 33. Statistical Decision Tree

### 33.1 Primary paired inference

Input:

```text
d_t = utility(model net return_t) - utility(primary benchmark net return_t)
```

Output:

- mean effect and annualized economic interpretation
- stationary-bootstrap confidence interval
- HAC sensitivity
- subperiod and market heterogeneity

Bootstrap block rule는 return autocorrelation을 보고 사후 최적화하지 않는다. Automatic block selector 또는 사전 grid 전체 민감도를 사용한다.

Stationary bootstrap과 HAC도 약한 정상성·의존성 및 점근 조건을 가진다. 구조적 단절이 강하면 이 신뢰구간을 distribution-free로 표현하지 않고, regime/episode sensitivity와 prospective evidence를 병행한다. 분석 전에 minimum detectable utility effect와 예상 power를 계산해 `유의하지 않음`과 `효과 없음`을 구분한다.

### 33.2 Multiple candidate inference

SPA/Reality Check의 candidate panel에는 registry에 기록된 해당 research family의 모든 비교 가능한 정책을 포함한다. 주 loss는 `-utility`로 고정한다. Sharpe, MDD, return 중 가장 유리한 loss를 사후 선택하지 않는다.

### 33.3 Sharpe inference

Sharpe는 academic RF 초과수익으로 계산한다. 모델과 benchmark를 같은 달에 pair하고 studentized time-series bootstrap으로 차이의 신뢰구간을 만든다. PSR/DSR은 보조 진단이며 paired utility hypothesis를 대체하지 않는다.

### 33.4 PBO

PBO는 다음 조건이 모두 있을 때만 보고한다.

1. 동일 기간에 평가 가능한 충분한 candidate return panel
2. 사전 정의한 CSCV/block partition
3. 선택 metric의 일관성
4. 시간 의존성을 훼손하지 않는 해석

조건이 없으면 `not applicable`로 기록한다. 숫자를 만들기 위해 부적절한 partition을 사용하지 않는다.

### 33.5 Multi-market aggregation

동일 calendar shock를 공유하므로 market-month를 iid 표본으로 합치지 않는다. 후보 방법:

- calendar-time clustered standard error
- market-level block bootstrap
- hierarchical effect model
- domain별 effect와 prediction interval

강한 일반성 주장은 평균효과뿐 아니라 시장 간 heterogeneity와 실패 domain을 포함한다.

## 34. Optimizer and Numerical Correctness Contract

### 34.1 Convexity declaration

각 optimizer config는 다음을 기록한다.

```yaml
optimization:
  convex: true_or_false
  dcp_verified: true_or_false
  dpp_verified: true_or_false
  solver: null
  solver_version: null
  tolerance: null
  max_iterations: null
  deterministic: null
```

Market impact는 convex approximation을 사용해야 convexity 주장을 유지할 수 있다. 비볼록 objective를 사용하면 global optimum이라고 부르지 않는다.

### 34.2 Covariance numerical contract

- symmetry error 기록
- minimum eigenvalue 기록
- condition number 기록
- PSD projection 크기 기록
- jitter 크기와 단위를 기록
- Cholesky 실패를 대각 covariance로 조용히 대체하지 않음

PSD repair가 threshold를 넘으면 forecast/covariance run을 실패 처리한다.

### 34.3 Constraint residuals

각 결정에 다음 residual을 기록한다.

```text
abs(sum(w)-1)
min(w)
asset cap violation
group lower/upper violation
turnover violation
liquidity violation
tail-risk violation
solver primal and dual residual
```

Post-solve clamp와 renormalization은 기존 constraint를 깨뜨릴 수 있다. 정규화 후 residual을 다시 검사하며 tolerance를 넘으면 승인하지 않는다.

### 34.4 Differentiable layer

Decision-focused training을 사용할 경우:

- optimizer forward와 evaluator objective가 일치해야 한다.
- gradient check를 finite difference와 비교한다.
- solver failure sample을 loss에서 조용히 제외하지 않는다.
- scenario random seed와 reparameterization을 명시한다.
- training-time approximation과 inference-time exact solve 차이를 별도 ablation한다.
- CVaR linear program의 최적해가 비유일하면 gradient가 불안정할 수 있다. 필요한 경우 사전등록된 작은 strongly-convex regularizer를 추가하고 objective 변화와 allocation sensitivity를 보고한다.
- `S * (1-alpha)`의 유효 tail scenario 수와 Monte Carlo error를 기록한다. Scenario 수는 임의 상수가 아니라 CVaR와 weight의 seed/size 수렴 tolerance로 결정한다.

## 35. Optional Sleeve and Meta-Allocator Branch

다중 sleeve는 기본 경로가 아니라 T4-T8 이후의 선택적 Branch S다.

### Branch S 진입조건

1. 최소 두 sleeve가 각각 독립적인 경제적 가설을 가진다.
2. 동일 risk target으로 맞춘 OOS return correlation과 drawdown overlap을 보고한다.
3. 각 sleeve가 단순 benchmark 대비 incremental utility 또는 위기 보호 역할을 가진다.
4. sleeve 정의와 parameter가 locked-domain 결과 전에 고정된다.

### 구현 순서

```text
S0: static equal or risk-budgeted blend
S1: transparent state-dependent rule
S2: regularized linear/online convex allocator
S3: neural gate, only with adequate effective sample and clear incremental evidence
```

각 단계가 이전 단계보다 outer-fold utility를 개선하고 turnover/cost를 악화시키지 않을 때만 다음으로 간다. Monthly observation이 적은 상태에서 neural meta-allocator를 우선 사용하지 않는다.

### Meta feature clock

Sleeve trailing return, volatility, drawdown, correlation은 결정 직전까지 실현된 값만 사용한다. 현재 달 sleeve 성과로 현재 달 sleeve weight를 정하지 않는다. Meta allocator의 selection trial도 전체 trial ledger에 포함한다.

## 36. Threat Model

| 위험 | 공격 예시 | 검출 | 차단 |
|---|---|---|---|
| Temporal leakage | target-month macro/regime same-row join | same-row target test | availability join |
| Revision leakage | 최신 FRED history 사용 | vintage audit | ALFRED/snapshot |
| Hidden feature | 파일 존재로 `prob_data` 자동 로드 | implicit-feature test | explicit schema |
| Selection leakage | 본 outer fold로 구조 재설계 | access/decision log | retrospective 강등 |
| Trial undercount | 실패 config 삭제 | append-only registry | run pre-registration |
| Cost understatement | target-to-target turnover | toy oracle | drifted holdings engine |
| BL mismatch | posterior mean covariance를 return covariance로 사용 | formula unit test | explicit convention |
| Scenario misuse | hypothetical stress에 임의 확률 | scenario schema | stress separation |
| False guarantee | iid theorem을 regime data에 적용 | assumption ledger | guarantee taxonomy |
| Solver concealment | softmax fallback | fallback audit | fail run |
| Constraint break | post-solve normalization | residual recheck | reject decision |
| Concentration | 99% single asset | IPS limits | hard constraint |
| Capacity | ETF screen volume만 사용 | impact stress | underlying liquidity |
| Operational timing | close trigger를 같은 close에 체결 | event replay | next eligible fill |
| Data mutation | vendor history 변경 | content hash | immutable snapshot |

## 37. Requirements Traceability Matrix

모든 requirement는 code, test, artifact까지 연결한다.

| ID | Requirement | 구현 위치 후보 | 필수 테스트 | Gate |
|---|---|---|---|---|
| R-PIT-01 | 미래 자료가 과거 결정에 영향 없음 | `contracts/availability.py` | future mutation | T2 |
| R-PIT-02 | same-row target 입력 금지 | `contracts/decision_clock.py` | same-row target | T2 |
| R-DATA-01 | 명시된 feature만 로드 | `data/snapshots.py` | implicit feature | T2 |
| R-METRIC-01 | academic RF와 BIL 분리 | `evaluation/metrics.py` | RF alignment | T3 |
| R-COST-01 | drifted turnover | `execution/costs.py` | turnover oracle | T3/T9 |
| R-BL-01 | predictive covariance convention | `views/bl_adapter.py` | analytical BL fixture | T6 |
| R-SCEN-01 | stress와 probability 분리 | `scenarios/` | probability schema | T7 |
| R-DRO-01 | 보장 가정 기록 | `decisions/certificates.py` | missing assumption | T7 |
| R-OPT-01 | constraint residual 전부 통과 | `decisions/optimizer.py` | property tests | T8 |
| R-OPT-02 | research fallback 금지 | `decisions/optimizer.py` | forced failure | T8 |
| R-STAT-01 | paired primary utility | `evaluation/statistics.py` | benchmark fixture | T10/T12 |
| R-REG-01 | 모든 trial 기록 | `registry/experiments.py` | crash/restart append | T0/T10 |
| R-OPS-01 | next-eligible execution | `execution/risk_governor.py` | event replay | T9/T13 |

## 38. Revised Definition of Done

Track 2 개발 완료는 코드가 실행되는 시점이 아니다. 다음 artifact가 모두 존재하고 validator를 통과해야 한다.

```text
1. Research protocol hash
2. Investment mandate and primary benchmark hash
3. Immutable data and vintage manifests
4. Feature availability ledger
5. Clean end-to-end reproduction manifest
6. Causal and future-mutation test report
7. Self-financing cost reconciliation
8. Full component ablation report
9. Forecast and scenario calibration report
10. Optimizer residual and numerical stability report
11. Complete experiment/trial registry
12. Nested WFV retrospective report
13. One-shot locked-domain report
14. Multiple-testing-aware statistical report
15. Capacity and execution stress report
16. Shadow operations report
17. Model card, data card, limitation and failure report
```

문서나 artifact가 없으면 성능이 좋아도 완료가 아니다.

## 39. Review Basis

이 계획의 이론적 기준으로 사용한 주요 1차 문헌:

- Rockafellar and Uryasev, CVaR optimization and general loss distributions: `https://uryasev.ams.stonybrook.edu/publications/`
- Chekhlov, Uryasev and Zabarankin, drawdown measures: `https://doi.org/10.1142/S0219024905002767`
- Esfahani and Kuhn, Wasserstein DRO assumptions and finite-sample guarantees: `https://link.springer.com/article/10.1007/s10107-017-1172-1`
- Zaffran et al., adaptive conformal prediction for time series: `https://proceedings.mlr.press/v162/zaffran22a.html`
- Barber and Pananjady, split conformal under time-series dependence: `https://proceedings.mlr.press/v313/barber26a.html`
- White, Reality Check for data snooping: `https://www.ssc.wisc.edu/~bhansen/718/White2000.pdf`
- Hansen, Superior Predictive Ability: `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=264569`
- Bailey and Lopez de Prado, Deflated Sharpe Ratio: `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551`
- Bailey et al., Probability of Backtest Overfitting: `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253`
- Ledoit and Wolf, robust Sharpe-ratio difference inference: `https://www.ledoit.net/jef_2008pdf.pdf`

문헌을 인용했다고 현재 구현이 해당 정리의 가정을 만족하는 것은 아니다. 각 theorem의 가정은 `guarantee` manifest에서 실행별로 다시 검사한다.
