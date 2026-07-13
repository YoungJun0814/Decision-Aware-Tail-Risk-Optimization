# Track 2 First Corrected Traditional Benchmark Report

작성일: 2026-07-13
프로토콜: `track2_solo_v1` v1.0.1
상태: Development diagnostic, not locked evidence

## 1. 목적

이 보고서는 기존 Phase 19 benchmark 표를 대체할 Track 2 공통 평가엔진의 첫 실행 결과다. Candidate 우위를 판정하는 보고서가 아니라 전통 방법론 자체를 정확하고 공정하게 구현했는지 확인하는 S2 진단이다.

```text
period: 2016-07 to 2025-12
months: 114
main universe: SPY QQQ XLV XLP XLE TLT IEF GLD VNQ TIP DBC ACWX BIL
return: next-month first common adjusted open to next adjusted open
cost: 10 bps per 100% one-way turnover
constraints: long-only, no leverage, 35% asset cap, group caps
turnover cap: 30% after initial deployment
initial deployment: cost included, turnover-cap exempt
rho: 1.0 for every method
academic RF: Ken French monthly RF, BIL과 분리
```

`rho=1.0`은 아직 inner WFV로 선택되지 않았다. 따라서 아래 순위는 개발 진단이며 공식 benchmark rank가 아니다.

## 2. 결과

| 순위 | 방법 | Net CRRA CE | CAGR | Excess Sharpe | MDD | ES95 | CDaR95 | 월평균 turnover | 최대비중 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | A5 Shrinkage MVO | 7.82% | 9.83% | 0.811 | -22.20% | 5.87% | 19.41% | 8.70% | 35.00% |
| 2 | A0 Common 1/N | 6.04% | 7.95% | 0.632 | -13.96% | 5.73% | 9.92% | 2.09% | 7.69% |
| 3 | A4 HRP | 5.36% | 6.27% | 0.628 | -9.75% | 3.98% | 6.86% | 1.72% | 35.00% |
| 4 | A6 Historical Mean-CVaR | 5.35% | 6.28% | 0.625 | -9.88% | 4.00% | 6.89% | 1.72% | 35.00% |
| 5 | A1 Inverse Volatility | 5.05% | 5.83% | 0.607 | -8.78% | 3.67% | 6.47% | 1.72% | 35.00% |
| 6 | A3 Equal Risk Contribution | 4.19% | 4.87% | 0.481 | -11.33% | 3.38% | 9.03% | 1.94% | 32.47% |
| 7 | A2 Ledoit-Wolf GMV | 3.04% | 3.31% | 0.313 | -7.88% | 2.19% | 6.42% | 2.05% | 35.00% |

## 3. 해석

### A5는 CE 1위지만 risk guardrail을 통과하지 못한다

A5는 수익과 CE가 가장 높지만 MDD가 `-22.20%`다. 1/N보다 MDD가 약 `8.24 percentage points` 나쁘므로 사전등록된 `2 percentage point` non-inferiority margin을 크게 위반한다. 높은 CE만 보고 A5를 성공 benchmark로 선택하면 안 된다.

### 1/N은 여전히 강한 기준이다

1/N은 추정모형 없이 CE 2위, CAGR 2위를 기록했다. 다만 MDD `-13.96%`로 절대 참고선 `-12%`는 넘었다. Candidate는 단순히 GMV나 ERC를 이기는 것만으로 충분하지 않고 최소한 1/N의 CE를 넘으면서 path risk를 개선해야 한다.

### A1, A4, A6는 실무적으로 중요한 risk-controlled cluster다

Inverse Vol, HRP, Mean-CVaR는 CAGR 약 `5.8-6.3%`, excess Sharpe 약 `0.61-0.63`, MDD 약 `-8.8~-9.9%`에 모였다. Candidate가 이 cluster보다 수익만 높고 위험이 크게 나쁘다면 Pareto 우위라고 할 수 없다.

### GMV는 안정적이지만 opportunity cost가 크다

A2는 MDD와 ES가 가장 낮지만 CAGR `3.31%`, CE `3.04%`다. Cash-heavy minimum variance가 수치상 안전해 보여도 투자자 효용과 기회비용을 같이 봐야 한다.

## 4. 기존 표와 달라진 점

1. VEU가 섞인 legacy cache를 거부하고 정확한 ACWX 13자산 snapshot을 사용했다.
2. 결측 return을 0으로 채우지 않았다.
3. Raw sample covariance 대신 Ledoit-Wolf shrinkage를 사용했다.
4. A0-A6에 같은 eligibility, asset/group cap, turnover와 비용 엔진을 적용했다.
5. Previous target이 아니라 drifted pre-trade weights에서 turnover를 계산했다.
6. Post-cost target의 exact self-financing fixed point를 풀었다.
7. Academic RF와 BIL investable cash를 분리했다.
8. HRP, MVO, CVaR를 pinned PyPortfolioOpt 1.5.6 reference와 비교했다.
9. Solver 실패 시 equal weight나 softmax로 대체하지 않았다.

## 5. 실행 중 발견하고 수정한 오류

### Initial deployment infeasibility

Cash 100% 시작, cash cap 35%, turnover cap 30%를 첫 거래에 동시에 적용할 수 없었다. v1.0.1에서 초기 비용은 포함하되 최초 deployment만 turnover cap에서 제외했다.

### ERC boundary failure

SLSQP risk-share least-squares가 BIL의 낮은 변동성 때문에 경계해에 붙었다. Convex log-barrier risk-budgeting solve로 교체했고 최대 risk-share residual을 검사한다.

### Weight-sum accounting error

Projection 합계의 약 `1e-10` solver 오차가 dollar self-financing identity에 전파됐다. 검증된 비중을 회계 진입점에서 합계 1로 canonicalize한 뒤 비용 fixed point를 풀도록 수정했다.

## 6. 검증 결과

```text
S0 validator: PASS
S1 validator: PASS
S2 validator: PASS
mandatory methods: 7
method-month portfolios: 798
maximum metric recomputation error: 3.77e-15
maximum constraint residual: 2.65e-10
maximum self-financing residual: 7.33e-16
external returns accessed: false
```

## 7. 아직 주장할 수 없는 것

- Phase 19가 이 benchmark들을 이겼다는 주장
- Candidate가 1/N보다 CE가 높다는 주장
- `rho=1`이 각 benchmark의 최적 execution rule이라는 주장
- Main 2016-2025가 untouched OOS라는 주장
- Yahoo 기반 total-return snapshot만으로 institutional data quality를 완전히 증명했다는 주장

Phase 19 return trace는 현재 snapshot과 execution clock이 다르므로 숫자를 나란히 놓지 않는다. S3 adapter가 동일 evaluator에서 target weights를 재구성한 뒤에만 incumbent 비교를 수행한다.

## 8. 다음 Gate

1. Inner WFV에서 method별 `rho={0.25, 0.50, 1.00}` 선택
2. Cost `0/5/10/20/50bp` stress
3. Phase 19 weight-path adapter와 concentration 재감사
4. M0 robust optimizer 구현
5. Candidate와 A0-A6의 같은-clock paired utility 비교
