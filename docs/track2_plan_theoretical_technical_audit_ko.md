# Track 2 Plan: Theoretical and Technical Adversarial Audit

작성일: 2026-07-12
검토 대상: `track2_applied_validation_implementation_plan_ko.md` v1.0 및 현재 작업 트리
결과: v1.1 계획에 수정 반영

## 1. 총평

어떠한 연구·소프트웨어 계획도 구현 전부터 오류가 전혀 없다고 증명할 수는 없다. 이번 감사의 목표는 그런 선언을 만드는 것이 아니라, 잘못된 정의나 가정이 성능 실험까지 통과하지 못하도록 계획을 수정하는 것이었다.

v1.0의 큰 방향은 타당했다.

- Phase 19를 immutable retrospective baseline으로 보존
- PIT와 재현성을 성능보다 먼저 검사
- 단순 benchmark와 ablation 우선
- locked domain과 prospective validation 사용
- 실행비용, concentration, solver failure 포함

그러나 그대로 구현하면 이론적 또는 기술적으로 잘못된 주장을 만들 수 있는 지점이 있었다. 주요 수정은 v1.1 본문 27-39절의 formal contract로 반영했다.

## 2. 심각도 기준

```text
P0: 해결하지 않으면 성과 전체가 무효가 될 수 있음
P1: 연구 주장이나 실무 결과를 중대하게 왜곡할 수 있음
P2: 구현 안정성, 해석, 확장성을 약화시킴
```

## 3. P0 Findings

### P0-1. Target-month regime/macro 정렬 위험

현재 sequence는 과거 window로 target month return을 예측하지만 외부 regime와 macro tensor는 `y_dates`에 same-row로 정렬된다. PIT HMM 생성은 current month까지의 feature로 current-month probability를 만든다. 따라서 날짜 label의 의미를 분리하지 않으면 target month 정보가 target prediction에 들어갈 수 있다.

관련 위치:

```text
run_walkforward.py: regime_df.reindex(dates)
src/data_loader.py: macro_df.reindex(y_dates)
src/gen_regime_4state_pit.py: historical_features = features.iloc[:i+1]
```

조치:

- v1.1 28절에 exact monthly decision clock 추가
- `same_row_target_test` 필수화
- `P(z_(t+1)|F_t)`와 `P(z_t|F_t)` 의미를 config에 고정
- current row를 다음 execution interval에만 사용

잔여 위험:

실제 각 regime feature의 availability timestamp를 별도로 확인해야 한다. 단순 `.shift(1)`만으로 모든 macro release lag가 해결되지는 않는다.

### P0-2. PIT flag와 파일 자동선택

`--pit_hmm`은 CLI에서 파싱되지만 regime loader 선택에 직접 사용되지 않는다. PIT 파일이 있으면 자동 선택하고 없으면 non-PIT 파일을 사용할 수 있다. 작업 폴더 상태에 따라 연구 의미가 바뀐다.

조치:

- PIT 모드에서 exact file ID/hash를 config에 요구
- 파일 부재 시 fail-fast
- uniform/non-PIT fallback은 smoke test 전용
- implicit feature test 추가

### P0-3. 미래 backfill과 암묵적 feature

현재 data path에는 macro/VIX/daily series의 `.bfill()`이 있고 `prob_data.csv`가 존재하면 3-state regime feature가 자동 병합된다. 초기 결측치를 미래값으로 채우면 look-ahead가 되고, 작업 폴더 파일 존재 여부가 feature contract를 바꾼다.

조치:

- availability-aware join
- initial missing flag 또는 fold-training statistic만 허용
- config에 없는 feature 자동 로드 금지
- future mutation 및 implicit-feature test

### P0-4. Solver fallback이 제약을 무효화함

현재 CVaR layer는 cvxpylayers 부재 또는 solve failure 시 softmax/equal-weight를 반환할 수 있다. 이 weight는 turnover, group, cash, risk constraint를 만족한다는 보장이 없다. 이후 clamp/renormalization도 제약 residual을 바꿀 수 있다.

조치:

- 연구 backtest solve failure는 run failure
- 운영 contingency와 연구 fallback 분리
- post-solve residual 재검사
- unresolved research-solver failure 0회 Gate

### P0-5. Turnover 기준 비중 오류

현재 turnover-cap inference는 직전 target weight를 다음 시점의 `prev_weights`로 사용한다. 실제 rebalance 직전 비중은 자산수익으로 drift되어 있다. Target-to-target 차이는 실제 거래량과 비용, turnover constraint를 잘못 계산할 수 있다.

조치:

- v1.1 29절에 self-financing wealth recursion 추가
- drifted pre-trade holdings 기준 trade vector 사용
- optimizer와 evaluator가 하나의 cost engine 공유
- 5개 고정 toy oracle 추가

## 4. P1 Findings

### P1-1. BIL은 이론적 RF가 아님

BIL은 투자 가능한 Treasury ETF지만 보수, 거래비용, 미세한 듀레이션과 가격-NAV 차이가 있다. BIL 차감 Sharpe를 academic risk-free Sharpe로 단정하면 정의가 섞인다.

조치:

- matched-horizon 1-month T-bill 또는 audited FF RF를 academic metric에 사용
- BIL은 investable cash sleeve로 별도 평가
- leverage가 있으면 borrowing rate를 별도 사용

### P1-2. BL posterior covariance의 의미 혼동

BL 식의

```text
M = [(tau Sigma)^-1 + P' Omega^-1 P]^-1
```

은 보통 unknown mean의 posterior uncertainty다. 명시한 생성모형에서는 미래 return predictive covariance가 `Sigma + M`이다. `Sigma`, `M`, `Sigma+M`을 모두 posterior covariance라고 부르면 위험을 이중 또는 과소 계산한다.

조치:

- v1.1 30절에 생성모형과 차원·단위 고정
- `prior`, `posterior_mean_uncertainty`, `posterior_predictive` 이름 분리
- analytical fixture test 필수화

### P1-3. Learned P/Q/Omega 비식별성

P, q, Omega를 동시에 자유롭게 학습하면 동일 posterior를 만드는 scale/rotation 조합이 존재할 수 있고 경제적 view 해석이 불안정하다. `tanh(q)`는 return unit calibration도 보장하지 않는다.

조치:

- fixed economic P 우선
- q는 horizon-matched excess-return unit
- Omega는 rolling OOS forecast residual
- learned view는 structural restriction과 identifiability test가 있을 때만 해석

### P1-4. Predictive scenario와 stress의 확률 혼합

Historical/hypothetical stress에 임의 빈도를 주고 CVaR sample에 섞으면 확률분포가 임의적으로 변한다. 반대로 stress를 너무 낮은 확률로 넣으면 아무 효과가 없다.

조치:

- probabilistic distribution, ambiguity set, nonprobabilistic stress set 분리
- stress probability는 null
- reverse stress와 worst-case feasibility로 평가

### P1-5. Wasserstein와 conformal 보장의 과장 가능성

고전적 finite-sample Wasserstein 결과는 tail과 sampling 가정을 가진다. Classical conformal의 distribution-free coverage는 exchangeability에 의존한다. Serial dependence와 regime drift에서 같은 문장을 그대로 사용할 수 없다.

조치:

- `none/empirical/assumption_conditional/mathematical` guarantee taxonomy
- 실행별 theorem reference와 checked assumption 기록
- 가정이 맞지 않으면 empirical robustness로 명명

### P1-6. CE의 utility와 gamma 미정

CE는 utility function과 risk aversion이 없으면 정의되지 않는다. 여러 gamma 중 결과가 좋은 것을 고르면 또 다른 selection bias다.

조치:

- primary paired CRRA utility differential 정의
- `gamma_primary`와 benchmark 사전등록
- gamma grid는 sensitivity only
- CE는 같은 utility의 역변환으로만 사용

### P1-7. CVaR와 CDaR 이중 제약

두 위험측도는 서로 다른 객체지만 하방 위험을 중복 규제할 수 있다. 짧은 표본에서 동시에 hard constraint로 넣으면 infeasibility와 cash degeneration 가능성이 커진다.

조치:

- H-period loss CVaR와 path CDaR를 별도 candidate로 비교
- 하나를 primary hard constraint로 선택
- 동시 사용은 incremental value와 feasibility를 입증할 때만 허용

### P1-8. 통계 검정의 귀무가설 혼용

SPA/Reality Check는 loss differential family를, Ledoit-Wolf는 paired Sharpe difference를, DSR은 selection/non-normality를, PBO는 CSCV panel degradation을 다룬다. 같은 의미의 PASS test가 아니다.

조치:

- primary loss를 `-utility`로 고정
- 검정별 목적과 적용조건 명시
- PBO 조건 불충족 시 `not applicable`
- p-value, effect size, interval, external evidence 병행

### P1-9. Multi-market 독립성 과장

미국, 유럽, 국제 ETF가 같은 calendar shock를 공유하면 세 시장에서 같은 방향이 나왔다고 독립적인 세 표본이 되는 것은 아니다.

조치:

- calendar-time cluster 또는 hierarchical aggregation
- market-level effect와 heterogeneity 보고
- 동일 방향은 필요조건이지 충분조건이 아님

### P1-10. Concentration cap의 사후 튜닝 위험

35% cap과 effective N 4는 유용한 초기값이지만 경제적 법칙은 아니다. 성과가 가장 좋은 cap을 holdout에서 선택하면 selection bias가 생긴다.

조치:

- mandate, capacity, governance에서 hard limit 도출
- 25/35/50은 사전등록 sensitivity
- effective N constraint의 convex form 명시
- silent relaxation 금지

## 5. P2 Findings

### P2-1. Regime label switching

매 fold HMM 재학습 시 state index의 의미가 바뀔 수 있다. 사후 평균수익으로 Bull/Crisis를 붙이면 outer-test 정보가 섞일 수 있다.

조치:

- training-only anchor 또는 permutation-invariant belief 사용
- state mapping provenance 저장

### P2-2. Forecast score의 불완전성

Marginal CRPS만으로 multivariate scenario quality를 평가할 수 없다.

조치:

- marginal CRPS/PIT
- multivariate energy/variogram score
- tail calibration
- decision utility를 분리 보고

### P2-3. 월별 114개 표본의 effective sample

Daily path를 추가해도 독립적인 월별 allocation decision 수가 자동 증가하지 않는다. 월별 통계 검정의 power는 여전히 제한된다.

조치:

- 긴 역사와 독립 domain
- paired inference
- effect size와 uncertainty
- shadow 기간은 운영 검증과 성과 추론을 분리

### P2-4. Purge와 embargo의 기계적 사용

무조건 긴 embargo를 적용하는 것도 정답은 아니다. Label overlap과 training이 test 뒤 데이터를 쓰는지에 따라 필요 범위가 달라진다.

조치:

- horizon H에 따른 boundary purge
- expanding WFV와 CPCV 규칙 분리
- fold별 label interval provenance

### P2-5. Optimizer numerical repair

Cholesky failure 시 diagonal covariance로 교체하거나 solve 후 clamp하면 원래 최적화 문제와 다른 정책이 된다.

조치:

- eigenvalue, condition number, PSD repair norm 기록
- repair threshold 초과 시 run failure
- post-normalization constraint residual 재검사

### P2-6. Per-period utility와 terminal utility 혼동

월별 CRRA utility 평균은 일반적으로 terminal wealth CRRA utility와 동일하지 않다. 또한 gross return이 0 이하이면 log/CRRA utility가 정의되지 않는다.

조치:

- Primary inference를 per-period paired utility score로 명확히 제한
- 장기 후생 주장은 별도 terminal/recursive utility로 평가
- insolvency를 clip하지 않고 failure event로 처리

### P2-7. DRO radius 선택과 theorem guarantee 충돌

Theorem에서 confidence radius를 정한 뒤 OOS 성능을 보고 가장 좋은 radius를 고르면 원래의 보장 해석이 손상될 수 있다.

조치:

- theorem-calibrated mode와 empirical nested-selection mode 분리
- empirical mode에는 mathematical guarantee 표현 금지

### P2-8. CVaR Monte Carlo와 비유일 gradient

`S*(1-alpha)`가 작으면 tail estimate와 weight가 seed에 민감하다. Linear CVaR problem의 해가 비유일하면 differentiable layer gradient도 불안정할 수 있다.

조치:

- tail effective scenario 수와 convergence tolerance 기록
- seed/size sensitivity
- 필요한 경우 작은 strongly-convex regularizer를 사전등록하고 영향 보고

## 6. 현재 코드 변경과 계획의 관계

현재 작업 트리에는 turnover cap과 linear group constraints가 추가되어 있다. 방향은 Track 2와 맞지만 바로 공식 기능으로 승격할 수는 없다.

필수 선행 수정:

1. `prev_weights`를 drifted pre-trade holdings로 교체
2. fallback이 group/turnover constraint를 우회하지 못하도록 처리
3. group constraint의 전체 feasibility 사전 검사
4. solve 후 clamp/normalization 뒤 residual 검사
5. cost와 turnover evaluator를 동일 trade vector에 연결
6. 모든 변경을 dirty worktree가 아닌 clean Track 2 branch에서 재구현

따라서 현재 변경은 폐기 대상이 아니라 prototype이며, T0 inventory에서 의도를 보존한 후 T5/T8 formal contract에 맞춰 옮겨야 한다.

## 7. 계획의 현재 판정

### 이론적 판정

`조건부 통과`다. v1.1은 BL, CVaR/CDaR, DRO, conformal, 통계 검정의 보장 범위를 구분한다. 그러나 실제 mathematical guarantee는 구현이 아니라 선택한 theorem의 가정을 데이터와 알고리즘이 만족할 때만 성립한다.

### 기술적 판정

`구현 시작 가능, 단 T0-T3만`이다. 현재 코드에서 P0 timing과 fallback 문제가 해결되기 전 T4 이후 성능 개발을 시작하면 안 된다.

### 실무적 판정

`아직 운용 불가`다. Self-financing cost, capacity, next-eligible execution, operational contingency, immutable live input이 구현·검증되어야 한다.

## 8. 가장 먼저 실행할 순서

```text
1. T2-001 workspace inventory
2. T2-002 current dirty diff ownership audit
3. T2-003 Phase 19 artifact and data manifest
4. DecisionClock + FeatureAvailability implementation
5. same-row target and future-mutation tests
6. drifted holdings cost/turnover engine
7. RF/cash/utility metric contract
8. only then Phase 19 adapter and ablation
```

이 순서에서 4-7이 핵심이다. 새 neural model, BL 개선, DRO optimizer는 이들이 통과한 후에만 시작한다.

## 9. 잔여 미해결 질문

구현 전에 투자 mandate로 확정해야 한다.

1. Primary investor는 누구인가?
2. Primary benchmark는 60/40, 1/N, risk parity 중 무엇이며 경제적 이유는 무엇인가?
3. Primary CRRA gamma는 얼마인가?
4. Tail-risk horizon과 alpha는 얼마인가?
5. Long-only/no-leverage를 최종 mandate로 유지하는가?
6. Single asset/group cap은 어떤 capacity와 governance에서 나오는가?
7. 월말 결정의 실제 fill convention은 next-open인가 VWAP인가?
8. 공식 academic RF source와 investable cash source는 무엇인가?
9. Locked external domain은 어떤 데이터이며 누가 접근을 통제하는가?
10. 어느 수준의 통계적 증거가 thesis claim과 production promotion에 각각 필요한가?

이 값은 성능 결과를 본 뒤 선택해서는 안 된다. T0-T3 산출물에서 먼저 동결한다.

## 10. 결론

수정된 Track 2 계획은 이전보다 이론적으로 더 정확하고 구현 오류를 조기에 검출할 수 있다. 특히 성과를 무효화할 수 있는 timing, implicit data, turnover, solver fallback 문제를 첫 Sprint로 올렸다.

그러나 계획이 정확하다는 것과 구현이 정확하다는 것은 다르다. 앞으로 각 Gate에서 이 문서를 requirement source로 사용하고, code-test-artifact traceability가 끊기면 다음 단계로 진행하지 않는 것이 최종 안전장치다.
