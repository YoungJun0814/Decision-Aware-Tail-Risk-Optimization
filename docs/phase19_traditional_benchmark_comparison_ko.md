# Phase 19 전통 벤치마크 비교 메모

작성일: 2026-04-26

## 목적

현재 Phase 19 canonical 후보가 전통적인 자산배분 전략과 비교했을 때 어떤 위치에 있는지 확인하기 위해 동일한 월간 OOS 기간에서 비교 그래프와 지표표를 생성했다.

평가 기간은 2016-07-31부터 2025-12-31까지이며, 현재 모델과 같은 비교가 되도록 전통 벤치마크에는 월간 리밸런싱 시 10 bps 거래비용을 적용했다.

## 추천 비교군

논문용 비교군은 다음 조합이 가장 방어 가능하다.

| 벤치마크 | 추천 이유 |
| --- | --- |
| SPY Buy & Hold | 가장 단순한 주식시장 beta benchmark |
| 60/40 SPY/IEF | 전통적인 주식/채권 balanced portfolio |
| Equal Weight 13 | 예측 없이 같은 유니버스에 균등분산하는 naive baseline |
| Inverse Vol 13 | 고전적 risk parity 계열의 간단하고 재현 가능한 버전 |
| Permanent Portfolio | 주식/장기채/금/현금으로 구성된 방어적 전통 전략 |
| All Weather Simple | 주식/채권/금/원자재를 섞는 단순 all-weather proxy |
| Top-3 Momentum | 예측 모델이 아닌 전통적 cross-sectional momentum active baseline |

이 중 논문 본문 그래프에는 너무 복잡하지 않게 `SPY`, `60/40`, `Equal Weight`, `Inverse Vol`, `Permanent Portfolio`, `Top-3 Momentum`, `Ours` 정도를 넣는 것이 좋다. `All Weather Simple`은 부록 표에 두거나, 방어적 멀티에셋 전략 비교가 필요할 때 포함하면 된다.

피하는 것이 좋은 비교군도 있다.

| 비교군 | 주의점 |
| --- | --- |
| Full-sample mean-variance | 전체 기간 평균/공분산을 쓰면 look-ahead benchmark가 됨 |
| In-sample tangency portfolio | 미래 수익률 평균을 이용하기 쉬워 논문 심사에서 공격받기 쉬움 |
| 너무 많은 변형 benchmark | 그래프가 지저분해지고 핵심 메시지가 흐려짐 |

Mean-variance나 minimum-variance를 넣고 싶다면 반드시 rolling 또는 expanding 방식으로 과거 데이터만 사용해야 한다.

## 생성 파일

| 파일 | 내용 |
| --- | --- |
| `results/phase19_traditional_benchmarks/phase19_vs_traditional_benchmarks.png` | 누적수익, drawdown, risk/return, summary table 그래프 |
| `results/phase19_traditional_benchmarks/phase19_vs_traditional_benchmarks.pdf` | 논문/슬라이드용 PDF 버전 |
| `results/phase19_traditional_benchmarks/phase19_vs_traditional_metrics.csv` | 전략별 성과 지표 |
| `results/phase19_traditional_benchmarks/phase19_vs_traditional_returns.csv` | 월간 수익률 비교 trace |
| `scripts/plot_phase19_traditional_benchmarks.py` | 재생산 스크립트 |

## 결과 요약

| 전략 | Sharpe | 연율 수익률 | MDD | 종료 wealth |
| --- | ---: | ---: | ---: | ---: |
| Phase 19 current | 1.131 | 10.84% | -9.61% | 2.67x |
| Top-3 Momentum | 1.069 | 12.84% | -14.16% | 3.15x |
| SPY Buy & Hold | 0.989 | 15.37% | -23.97% | 3.81x |
| Permanent Portfolio | 0.964 | 7.27% | -16.18% | 1.94x |
| 60/40 SPY/IEF | 0.934 | 9.49% | -20.54% | 2.34x |
| Inverse Vol 13 | 0.891 | 5.57% | -12.04% | 1.67x |
| Equal Weight 13 | 0.846 | 8.06% | -14.11% | 2.06x |
| All Weather Simple | 0.619 | 5.67% | -21.56% | 1.64x |

## 해석

현재 모델은 `SPY`나 `Top-3 Momentum`보다 총 누적수익은 낮다. 하지만 이 두 전략은 MDD가 각각 -23.97%, -14.16%로 triple target의 MDD 조건을 만족하지 못한다.

반대로 60/40, Equal Weight, Inverse Vol, Permanent Portfolio, All Weather 계열은 더 전통적인 분산/방어 전략이지만 Sharpe, 연율 수익률, MDD 중 하나 이상에서 triple target을 놓친다.

따라서 이 비교에서 핵심 메시지는 다음과 같다.

```text
전통 벤치마크 중 일부는 더 높은 절대수익을 얻지만 drawdown이 크고,
방어적 벤치마크는 drawdown 또는 수익률 조건을 동시에 만족하지 못한다.
현재 Phase 19 후보는 같은 기간에서 Sharpe >= 1, return >= 10%, MDD >= -10%를 동시에 만족하는 유일한 비교군이다.
```

논문용 표현은 다음이 안전하다.

```text
Compared with standard static and rule-based allocation benchmarks over the same monthly OOS span, the Phase 19 candidate is the only strategy in this comparison that satisfies all three target constraints simultaneously under the stated 10 bps transaction-cost assumption.
```
