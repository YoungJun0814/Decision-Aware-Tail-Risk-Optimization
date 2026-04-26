# Phase 19 전통 방법론 비교 및 Fama-French Factor Attribution

작성일: 2026-04-26

## 목적

기존 전통 벤치마크 그래프는 `SPY Buy & Hold`와 `Top-3 Momentum`처럼 절대수익률이 높은 비교군을 포함했다. 이 비교는 보조자료로는 유용하지만, 논문 본문에서는 메시지가 흐려질 수 있다. 두 전략은 return은 높지만 MDD가 커서 triple target을 실패한다.

이번 문서는 논문 본문에 더 적합한 두 가지 비교를 정리한다.

1. 전통 자산배분 방법론과의 비교
2. Fama-French/Carhart factor attribution

## 왜 Fama-French는 "전략 벤치마크"가 아니라 "설명력 검증"인가

Fama-French factor는 일반적인 long-only 포트폴리오 벤치마크라기보다, 포트폴리오 수익률이 시장, size, value, profitability, investment, momentum 같은 알려진 risk factor로 설명되는지 확인하는 도구다.

따라서 논문에서는 다음처럼 분리하는 것이 안전하다.

```text
Performance benchmark:
Ours vs 60/40, Equal Weight, Risk Parity, Minimum Variance, HRP, Permanent Portfolio, All Weather

Factor attribution:
Ours excess return ~ Mkt-RF + SMB + HML + RMW + CMA + MOM
```

Fama-French 데이터는 Kenneth French Data Library의 공식 월간 factor 파일을 사용했다.

Source:

- https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library.html
- `F-F_Research_Data_5_Factors_2x3_CSV.zip`
- `F-F_Momentum_Factor_CSV.zip`

## Fama-French를 cumulative growth에 넣을 때의 해석

Fama-French factor도 cumulative growth 그래프에 넣을 수 있다. 다만 해석상 주의가 필요하다.

`Mkt-RF`는 시장 초과수익률이므로 `Mkt-RF + RF`를 사용하면 미국 시장 total-return proxy처럼 볼 수 있다. 반면 `SMB`, `HML`, `RMW`, `CMA`, `MOM`은 long-short factor-mimicking return이다. 따라서 이들을 `Ours`나 `60/40` 같은 long-only 포트폴리오와 완전히 같은 성격의 투자전략으로 보면 안 된다.

이번 그래프에서는 factor에 RF를 더해 collateralized factor-mimicking portfolio처럼 표시했다.

```text
US Market total proxy = Mkt-RF + RF
SMB collateralized factor = SMB + RF
HML collateralized factor = HML + RF
RMW collateralized factor = RMW + RF
CMA collateralized factor = CMA + RF
MOM collateralized factor = MOM + RF
```

그래프 제목/주석에도 “not long-only allocation benchmarks”라고 명시했다. 즉 본문 메인 비교보다는 factor attribution을 보조 설명하는 그림으로 쓰는 것이 안전하다.

Factor cumulative 결과:

| Series | Sharpe | 연율 수익률 | MDD | 종료 wealth |
| --- | ---: | ---: | ---: | ---: |
| Phase 19 current | 1.131 | 10.84% | -9.61% | 2.67x |
| US Market (Mkt-RF+RF) | 0.973 | 15.43% | -24.83% | 3.82x |
| SMB factor + RF | -0.010 | -0.10% | -23.13% | 0.94x |
| HML factor + RF | 0.099 | 1.34% | -48.73% | 1.04x |
| RMW factor + RF | 0.721 | 5.47% | -10.20% | 1.64x |
| CMA factor + RF | 0.108 | 0.91% | -17.09% | 1.05x |
| MOM factor + RF | 0.244 | 3.23% | -25.39% | 1.25x |

해석:

```text
시장 factor는 더 높은 종료 wealth를 보이지만 MDD가 -24.83%로 triple target의 drawdown 조건을 크게 위반한다.
다른 style factor들은 대부분 수익률이 낮거나 drawdown이 크다.
따라서 cumulative factor curve를 보조적으로 제시해도 현재 모델의 "triple constraint balance" 메시지는 유지된다.
```

## 생성 파일

| 파일 | 내용 |
| --- | --- |
| `results/phase19_methodology_benchmarks/methodology_target_region.png` | 전통 방법론 target-region 그래프 |
| `results/phase19_methodology_benchmarks/methodology_target_region.pdf` | 논문/슬라이드용 PDF |
| `results/phase19_methodology_benchmarks/methodology_target_region_ff3_ff5.png` | FF3/FF5 fitted가 포함된 동일 그래프, 이미지 캐시 회피용 명시 파일명 |
| `results/phase19_methodology_benchmarks/methodology_target_region_ff3_ff5.pdf` | FF3/FF5 fitted 포함 PDF |
| `results/phase19_methodology_benchmarks/methodology_benchmark_metrics.csv` | 전통 방법론 지표 |
| `results/phase19_methodology_benchmarks/methodology_benchmark_returns.csv` | 전통 방법론 월간 수익률 |
| `results/phase19_methodology_benchmarks/fama_french_alpha.png` | factor-adjusted alpha 그래프 |
| `results/phase19_methodology_benchmarks/fama_french_alpha.pdf` | factor-adjusted alpha PDF |
| `results/phase19_methodology_benchmarks/fama_french_factor_cumulative.png` | Fama-French factor-mimicking 누적성장 비교 |
| `results/phase19_methodology_benchmarks/fama_french_factor_cumulative.pdf` | Fama-French factor-mimicking 누적성장 PDF |
| `results/phase19_methodology_benchmarks/fama_french_factor_regression_summary.csv` | factor 회귀 요약 |
| `results/phase19_methodology_benchmarks/fama_french_factor_regression_coefficients.csv` | factor 회귀 계수 |
| `scripts/plot_phase19_methodology_and_factor_comparison.py` | 재생산 스크립트 |

## 전통 방법론 비교 결과

평가 기간은 2016-07-31부터 2025-12-31까지다. 전통 방법론 벤치마크에는 월간 리밸런싱 시 10 bps 거래비용을 적용했다. `FF3 fitted`와 `FF5 fitted`는 사용자의 요청에 따라 같은 그래프에 추가했지만, 이는 독립 투자전략이 아니라 Phase 19 월간 초과수익률을 Fama-French 요인으로 ex-post 적합한 설명 모델이다. 따라서 표의 Triple 칸에는 `FIT`로 표시했다.

| 전략 | Sharpe | 연율 수익률 | MDD | Triple |
| --- | ---: | ---: | ---: | --- |
| Phase 19 current | 1.131 | 10.84% | -9.61% | PASS |
| FF3 fitted | 1.964 | 10.84% | -7.32% | FIT |
| FF5 fitted | 1.854 | 10.84% | -7.26% | FIT |
| 60/40 SPY/IEF | 0.934 | 9.49% | -20.54% | FAIL |
| Equal Weight 13 | 0.846 | 8.06% | -14.11% | FAIL |
| Inverse Vol 13 | 0.891 | 5.57% | -12.04% | FAIL |
| Minimum Variance 13 | 0.730 | 3.61% | -8.30% | FAIL |
| HRP 13 | 1.591 | 2.78% | -3.48% | FAIL |
| Permanent Portfolio | 0.964 | 7.27% | -16.18% | FAIL |
| All Weather Simple | 0.619 | 5.67% | -21.56% | FAIL |

핵심 해석:

```text
독립적인 long-only allocation benchmark 중에서는 현재 Phase 19 후보만 Sharpe >= 1, return >= 10%, MDD >= -10%를 동시에 만족한다.
FF3/FF5 fitted는 같은 target 영역에 들어가지만, 이는 Phase 19 수익률을 사후적으로 적합한 설명선이므로 투자전략 benchmark로 PASS 처리하지 않는다.
HRP는 Sharpe와 MDD는 좋지만 return이 너무 낮다.
60/40, Equal Weight, Permanent Portfolio, All Weather는 return 또는 MDD 조건을 충족하지 못한다.
```

이 그래프는 기존 `SPY`/`Top-3 Momentum` 비교보다 논문 본문에 더 적합하다. 이유는 “높은 beta 또는 momentum으로 return을 키운 전략”보다 “전통적인 자산배분 방법론이 같은 triple constraint를 만족하지 못한다”는 메시지가 더 분명하기 때문이다.

## Fama-French Factor Attribution 결과

회귀식은 월간 초과수익률 기준으로 구성했다.

```text
Phase19_return - RF = alpha + beta_factors * factors + error
```

표준오차는 월간 수익률의 자기상관 가능성을 고려해 HAC/Newey-West 3 lag를 사용했다.

| 모델 | 관측월 | 연율 alpha | HAC t-stat | p-value | R-squared |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAPM | 114 | 4.45% | 1.546 | 0.122 | 0.273 |
| FF3 | 114 | 3.47% | 1.225 | 0.221 | 0.324 |
| FF5 | 114 | 3.60% | 1.419 | 0.156 | 0.367 |
| FF5+MOM | 114 | 3.29% | 1.331 | 0.183 | 0.376 |

FF5+MOM 계수 요약:

| 항목 | 계수 | HAC t-stat | p-value |
| --- | ---: | ---: | ---: |
| alpha monthly | 0.274% | 1.331 | 0.183 |
| Mkt-RF | 0.412 | 7.699 | < 0.001 |
| SMB | -0.167 | -2.005 | 0.045 |
| HML | 0.030 | 0.298 | 0.766 |
| RMW | -0.057 | -0.455 | 0.649 |
| CMA | 0.281 | 1.736 | 0.083 |
| MOM | 0.087 | 1.232 | 0.218 |

해석:

```text
현재 모델은 시장 factor에 약 0.41 beta를 가진다.
즉 단순히 100% equity beta를 탄 전략은 아니다.

FF5+Momentum까지 통제해도 연율 alpha는 약 3.29%로 양수다.
하지만 HAC t-stat은 1.33, p-value는 0.183이므로 5% 유의수준에서 통계적으로 강한 alpha라고 주장하면 안 된다.

R-squared는 약 37.6%로, factor들이 수익률의 일부를 설명하지만 대부분을 완전히 설명하지는 못한다.
```

논문용으로 안전한 표현:

```text
The Phase 19 candidate exhibits positive factor-adjusted alpha across CAPM, Fama-French 3-factor, Fama-French 5-factor, and FF5+Momentum specifications. However, the HAC-adjusted alpha estimates are not statistically significant at conventional 5% levels. We therefore interpret the factor regression as evidence that the strategy is not merely a high-beta equity proxy, while avoiding strong claims of statistically significant alpha.
```

한국어 표현:

```text
Fama-French 및 Momentum factor를 통제한 후에도 alpha 추정치는 양수로 남지만, HAC 표준오차 기준으로 전통적 유의수준에서는 통계적으로 강하게 유의하지 않다. 따라서 본 결과는 모델이 단순한 주식 beta 노출만으로 설명되지는 않는다는 보조 증거로 제시하되, 강한 통계적 alpha 주장으로 해석하지 않는다.
```

## 논문 본문 추천 구성

본문에는 다음 순서가 가장 자연스럽다.

1. Target-region plot으로 전통 자산배분 방법론과 비교한다.
2. 현재 모델만 triple target 영역에 들어간다는 점을 강조한다.
3. 별도 표 또는 부록에서 Fama-French factor attribution을 제시한다.
4. Alpha는 양수지만 통계적으로 결정적이지 않다고 정직하게 해석한다.
5. `SPY`, `Top-3 Momentum` 같은 고수익 벤치마크는 부록에 두고, 높은 return 대신 큰 drawdown을 감수한다는 보조 논점으로 사용한다.

## 최종 메시지

현재 가장 좋은 논문용 메시지는 다음이다.

```text
Phase 19는 전통적인 long-only 자산배분 방법론들과 같은 기간, 같은 월간 평가 기준에서 triple target을 유일하게 만족한다.
또한 Fama-French 5-factor와 momentum factor를 통제해도 양의 alpha 추정치를 보이나, 표본 수와 HAC 불확실성을 고려하면 통계적으로 강한 alpha라고 주장하지는 않는다.
```

이 표현이 성과와 한계를 둘 다 살리면서 심사 리스크를 가장 낮춘다.
