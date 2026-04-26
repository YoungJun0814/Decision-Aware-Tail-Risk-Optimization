# 현재 모델 설명서: Phase 19 Canonical Triple-Target Candidate

작성일: 2026-04-26

이 문서는 현재 프로젝트에서 가장 최신 기준으로 사용하는 모델을 한국어로 쉽게 설명하기 위한 문서다. 구현을 다시 이어받거나, 논문 본문/부록을 작성하거나, 나중에 컨텍스트가 압축된 뒤에도 같은 모델을 이해할 수 있도록 파이프라인, 구성 요소, 검증 결과, 한계를 한곳에 정리한다.

## 1. 한 문장 요약

현재 모델은 **두 개의 학습된 포트폴리오 후보(R6/R7)를 먼저 만들고, 그 위에 인과적(causal) 위험관리 오버레이를 얹어서 비중을 조정하는 비레버리지 월간 자산배분 전략**이다.

쉽게 말하면 다음과 같다.

```text
상류 모델: "이번 달에는 어떤 자산 조합이 좋아 보이는가?"
하류 오버레이: "그 조합을 그대로 타도 안전한가? 너무 위험하면 줄이고, 회복장이면 조금 더 참여하자."
실행 시뮬레이터: "월중 손실이 커지면 실제로 중간에 방어 모드로 바꾸고, 거래비용도 반영하자."
```

현재 최신 후보는 `PHASE19_STRUCT_01_phase19_seed_config`이며, `phase19_growth_floor_aggressive_audit_canonical_v1` 감사 결과를 기준으로 한다.

## 2. 목표

프로젝트의 현재 핵심 목표는 다음 세 조건을 동시에 만족하는 것이다.

| 지표 | 목표 |
| --- | --- |
| Sharpe | 1.0 이상 |
| 연율 수익률 | 10% 이상 |
| MDD | -10% 이상, 즉 최대 낙폭이 10%보다 작거나 같아야 함 |

현재 후보는 canonical daily cache와 10 bps 거래비용 기준에서 이 세 조건을 모두 만족한다.

| 기준 | Sharpe | 연율 수익률 | MDD | Triple |
| --- | ---: | ---: | ---: | --- |
| 10 bps | 1.131432 | 10.8409% | -9.6120% | True |
| 20 bps stress | 1.070788 | 10.2961% | -9.6850% | True |
| 0 bps | 1.191460 | 11.4057% | -9.6507% | True |
| 5 bps | 1.157330 | 11.1098% | -9.8477% | True |

여기서 10 bps는 왕복/단위 거래비용 가정의 기본 검증값이고, 20 bps는 비용이 더 높아져도 결과가 무너지지 않는지 확인하기 위한 stress test다.

## 3. 데이터와 평가 기간

현재 평가에 사용한 주요 OOS 기간은 다음과 같다.

| 항목 | 값 |
| --- | --- |
| 평가 시작 | 2016-07-31 |
| 평가 종료 | 2025-12-31 |
| 월간 관측치 | 114개월 |
| 실행용 일간 데이터 | 2016-07-01부터 2026-01-02 부근까지 |
| canonical daily cache | `results_runpod/phase19_canonical_daily_cache_v1/daily_returns.csv` |
| canonical cache SHA256 | `d7130b142c4899375f04ed282cbe5def08542775105df0c53f697159b6c07594` |

자산 유니버스는 13개 자산 모드를 기준으로 한다.

| 그룹 | 자산 |
| --- | --- |
| 주식/성장 | SPY, QQQ, XLV, XLP, XLE, VNQ, ACWX |
| 채권/방어 | TLT, IEF, TIP |
| 실물/인플레이션 방어 | GLD, DBC |
| 현금성 대피처 | BIL |

BIL은 초단기채 ETF로, 모델에서 현금성 방어 자산 또는 위험 축소 시 대피처 역할을 한다.

## 4. 전체 파이프라인

```mermaid
flowchart TD
    A["월간/일간 자산 데이터"] --> B["상류 학습 모델 R6/R7"]
    C["PIT 4-state regime 확률"] --> D["결정 시점으로 1개월 shift"]
    B --> E["R6/R7 월별 수익률과 비중"]
    D --> F["Phase 19 오버레이"]
    E --> F
    F --> G["월초 목표 비중"]
    G --> H["월중 soft/hard stop-loss 실행 시뮬레이션"]
    H --> I["거래비용 차감 후 월간 수익률"]
    I --> J["Sharpe, return, MDD, bootstrap, subperiod 검증"]
```

현재 시스템은 크게 두 층이다.

| 층 | 역할 | 학습 여부 |
| --- | --- | --- |
| 상류 모델 | R6/R7 포트폴리오 후보 비중과 수익률 생성 | PyTorch backpropagation 사용 |
| 하류 오버레이 | R6/R7을 섞고, 위험 예산/현금/stop-loss/거래비용을 적용 | rule/search 기반, 직접 backprop 학습은 아님 |

이 구분이 중요하다. 프로젝트 안에는 backpropagation이 있다. `src/trainer.py`의 학습 루프는 `loss.backward()`와 `optimizer.step()`을 수행한다. 다만 현재 최종 승자 후보를 만드는 Phase 19 오버레이 자체는 신경망 파라미터를 end-to-end로 학습하는 구조가 아니라, 저장된 R6/R7 OOS 결과 위에서 인과적 규칙과 구조 탐색으로 선택된 실행 레이어다.

## 5. 상류 학습 모델: R6/R7

상류 모델의 역할은 “월말 기준으로 다음 기간에 어떤 포트폴리오 비중을 가질지” 후보를 생성하는 것이다. 현재 오버레이는 다음 네 파일 계열을 입력으로 사용한다.

| 입력 | 의미 |
| --- | --- |
| `ExpA_R6_pit_shifted_returns.csv` | R6 후보의 월간 OOS 수익률 |
| `ExpA_R6_pit_shifted_weights.csv` | R6 후보의 월별 자산 비중 |
| `ExpA_R7_pit_shifted_returns.csv` | R7 후보의 월간 OOS 수익률 |
| `ExpA_R7_pit_shifted_weights.csv` | R7 후보의 월별 자산 비중 |

상류 모델 계열은 대략 다음 구조를 가진다.

```text
과거 자산/시장 feature
-> encoder 계열 모델
-> Black-Litterman view 또는 직접 비중 생성
-> CVaR/위험 인식 최적화 레이어
-> 월별 포트폴리오 비중
```

상류 모델의 핵심 아이디어는 “수익률만 맞히는 모델”이 아니라 “투자 의사결정에 맞는 비중을 내는 모델”을 만들려는 것이다. 그래서 손실 함수와 최적화에는 수익, 위험, CVaR, turnover, drawdown 관련 항목이 들어간다.

다만 현재 논문용 표현에서는 다음처럼 분리해서 말하는 것이 안전하다.

```text
상류 모델은 backpropagation으로 학습된다.
최종 Phase 19 후보는 상류 모델의 OOS 산출물을 입력으로 사용하는 비레버리지 구조적 오버레이다.
```

## 6. PIT regime과 look-ahead 방지

현재 모델은 regime 정보를 사용한다. 여기서 regime은 시장 상태를 네 가지 확률로 표현한다.

| Regime | 직관적 의미 |
| --- | --- |
| Bull | 상승/위험선호 |
| Sideways | 중립/횡보 |
| Correction | 조정/인플레이션 또는 스트레스 가능성 |
| Crisis | 위기/강한 방어 필요 |

중요한 점은 regime을 “나중에 알게 된 정보”로 쓰면 안 된다는 것이다. 그래서 현재 파이프라인은 PIT(point-in-time) regime 파일을 사용하고, 오버레이 결정 시점에서는 regime row를 1개월 shift해서 사용한다.

```text
2020년 3월 말 포트폴리오 결정
-> 2020년 3월 전체를 본 regime을 쓰면 look-ahead 위험
-> 직전까지 알 수 있었던 regime 정보만 쓰도록 shift
```

또한 PIT warm-up 구간에서 과거에 값이 없는 초기 row는 미래값으로 backfill하지 않고 neutral 상태로 채운다. 현재 primary path에서는 이 정책이 적용되어 있다.

논문용 표현:

```text
The overlay uses decision-time PIT regime probabilities shifted by one month, with initial missing rows filled neutrally rather than by future backfill.
```

## 7. 하류 오버레이: 현재 모델의 핵심

현재 승자 모델의 가장 중요한 부분은 Phase 19 오버레이다. 이 오버레이는 R6/R7이 만든 기본 비중을 그대로 쓰지 않고, 매월 다음 질문들을 순서대로 던진다.

```text
1. R6와 R7 중 최근에 더 나은 쪽은 어느 쪽인가?
2. 두 모델의 비중이 서로 비슷한가, 아니면 의견이 갈리는가?
3. 현재 regime은 위험을 더 줄여야 하는 상태인가?
4. 최근 손실이나 변동성이 커졌는가?
5. 회복 국면이라면 성장 자산 참여가 너무 낮지는 않은가?
6. 월중에 손실이 커지면 실제로 방어 모드로 전환해야 하는가?
```

현재 활성화된 주요 구성 요소는 다음과 같다.

| 구성 요소 | 역할 | 현재 설정의 직관 |
| --- | --- | --- |
| `mix` | R6/R7을 섞는 방식 | 기본 50:50, 최근 성과와 유사도가 충분하면 우세 sleeve에 75%까지 배정 |
| `s3` | 두 모델의 의견 일치도 기반 conviction 조절 | R6/R7 비중 유사도가 높으면 위험 예산을 키우고, 낮으면 줄임 |
| `srb` | regime 기반 위험 예산 조절 | Bull에서는 위험 예산을 늘리고, Crisis에서는 줄임 |
| `s1` | 변동성 목표화 | 목표 변동성 10%, 위기 regime에서는 더 낮은 위험 예산 |
| `policy` | cash-gate/위험 cap | 최근 손실과 stress가 동시에 커지면 위험자산 cap과 BIL floor 적용 |
| `growth_floor` | 회복장 참여 보강 | 정책 상태가 benign일 때만 성장 예산의 최소 바닥을 올림 |
| `rebalance` | 불필요한 잦은 리밸런싱 완화 | 작은 차이는 일부 유지하고 95%만 목표로 이동 |
| `stop` | 월중 soft/hard stop-loss | 월중 손실이 일정 수준을 넘으면 성장 비중을 줄이고 방어/현금으로 이동 |
| `tilt` | 추가 bull/crisis tilt | 현재 승자 설정에서는 strength가 0이라 실질적으로 중립 |

### 7.1 R6/R7 mix

오버레이는 먼저 R6와 R7의 월별 비중을 받아온다. 그 다음 최근 3개월 성과를 보고 어느 sleeve가 더 나은지 판단한다.

현재 설정:

| 항목 | 값 |
| --- | --- |
| lookback | 3개월 |
| 기본 mix | R6 50%, R7 50% |
| 우세 sleeve mix | 75% |
| 유사도 threshold | 0.82 |
| tie tolerance | 0.002 |

쉽게 말해, 둘 중 하나가 최근에 더 좋고 두 모델의 의견도 어느 정도 일치하면 그 쪽을 더 믿는다. 반대로 차이가 작거나 의견이 애매하면 50:50에 가깝게 간다.

### 7.2 S3: 의견 일치도 기반 conviction 조절

S3는 R6와 R7의 비중이 얼마나 비슷한지를 본다. 두 모델이 비슷한 포트폴리오를 추천하면 “신호가 강하다”고 보고 위험 예산을 키운다. 둘이 서로 다른 말을 하면 확신을 낮춘다.

현재 설정:

| 항목 | 값 |
| --- | --- |
| threshold | 0.82 |
| high factor | 1.30 |
| low factor | 0.85 |

즉 유사도가 0.82 이상이면 위험 예산을 1.30배 쪽으로 밀어주고, 그렇지 않으면 0.85배로 줄인다. 이것은 “모델 간 합의가 있을 때만 더 공격적으로 간다”는 장치다.

### 7.3 SRB: regime 기반 위험 예산

SRB는 regime probability를 보고 기본 위험 예산을 조절한다.

현재 설정:

| 항목 | 값 |
| --- | --- |
| bull multiplier | 1.10 |
| crisis multiplier | 0.65 |
| correction alpha | 0.30 |

Bull 확률이 높으면 위험 예산을 조금 늘리고, Crisis 확률이 높으면 위험 예산을 줄인다. Correction은 중간 상태로 반영한다.

주의할 점도 있다. Ablation에서는 `no_srb`가 Sharpe와 return을 더 높였지만 MDD가 -9.98%까지 밀려서 여유가 얇아졌다. 따라서 현재 모델은 SRB를 완전히 제거하지 않고, canonical/audit 기준에서 더 보수적인 안정성을 선택한 상태다.

### 7.4 S1: 변동성 목표화

S1은 최근 realized volatility를 보고 포트폴리오의 위험 예산을 조절한다.

현재 설정:

| 항목 | 값 |
| --- | --- |
| base target volatility | 10% |
| bull scale | 1.20 |
| crisis scale | 0.70 |
| lookback | 3개월 |
| leverage | 사용 안 함 |
| gross cap | 1.0 |

이 레이어는 변동성이 너무 높으면 위험자산 노출을 줄이고, 변동성이 낮고 regime이 양호하면 조금 더 위험을 허용한다. 하지만 `allow_leverage=false`이므로 총 노출은 100%를 넘지 않는다.

### 7.5 Policy cash-gate

Policy cash-gate는 현재 모델의 drawdown 방어에서 매우 중요하다. 최근 R6/R7 둘 다 손실이 있고, regime stress나 realized volatility가 높고, 두 모델이 위험한 쪽으로 의견이 모이면 caution 또는 defense 상태로 전환한다.

현재 설정 일부:

| 항목 | 값 |
| --- | --- |
| lookback | 2개월 |
| loss floor | 1.8% |
| caution threshold | 0.04 |
| defense threshold | 0.10 |
| caution risk cap | 76% |
| caution cash floor | 13.44% |
| defense risk cap | 60% |
| defense cash floor | 32% |
| defense reentry fraction scale | 0.72 |

쉽게 말하면, “최근 둘 다 아프고 시장도 위험하면 무조건 일부는 BIL로 빼고, 위험자산 총량도 제한하자”는 장치다.

Ablation에서 `no_policy`는 MDD가 -10.8378%까지 악화되어 triple target을 실패했다. 그래서 policy cash-gate는 현재 모델에서 핵심 방어 레이어로 봐야 한다.

### 7.6 Growth floor

Growth floor는 Phase 19 후반에 추가된 구조다. 2024-2025 구간에서 drawdown은 잘 통제되었지만 연율 수익률이 10%에 못 미치는 문제가 있었다. 즉 너무 위험해서 실패한 것이 아니라, 회복장에서 충분히 참여하지 못해서 실패했다.

Growth floor는 이 문제를 줄이기 위해 만든 “회복 참여 최소 예산”이다.

현재 설정:

| 항목 | 값 |
| --- | --- |
| lookback | 3개월 |
| max floor | 52% |
| min floor | 5% |
| signal floor | 0.020 |
| signal cap | 0.035 |
| stress cap | 0.65 |
| require policy benign | true |
| require both positive | false |

중요한 안전장치는 `require_policy_benign=true`다. 즉 policy가 caution/defense라고 판단한 달에는 growth floor가 방어를 무시하고 위험자산을 강제로 늘리지 않는다.

쉽게 말하면 다음 원칙이다.

```text
위험한 달에는 방어를 우선한다.
하지만 위험하지 않고 회복 신호가 있을 때는 성장 자산 참여가 너무 낮아지지 않게 바닥을 깔아준다.
```

### 7.7 Rebalance guard

Rebalance guard는 목표 비중으로 너무 자주, 너무 민감하게 이동하지 않도록 한다.

현재 설정:

| 항목 | 값 |
| --- | --- |
| deadband | 0.5% |
| rebalance fraction | 95% |

이는 거래비용과 불필요한 turnover를 줄이기 위한 실행 현실성 장치다.

### 7.8 월중 soft/hard stop-loss

가장 실행적인 레이어는 월중 stop-loss 시뮬레이터다. 월초에 정한 비중을 한 달 내내 고정했다고 가정하지 않고, 일간 수익률을 사용해 월중 손실이 커지면 중간에 방어 비중으로 전환한다.

현재 설정 일부:

| 항목 | 값 |
| --- | --- |
| soft stop threshold | -2.0% |
| hard stop threshold | -3.5% |
| soft growth fraction | 55% |
| hard growth fraction | 20% |
| hard cash | 5% |
| reentry mode | portfolio |
| reentry threshold | 0.8% |
| reentry fraction | 70% |

Soft stop은 “경고등”에 가깝다. 성장 예산을 줄이되 완전히 빠지지는 않는다. Hard stop은 더 강한 방어 모드로, 성장 예산을 크게 줄인다. 이후 포트폴리오가 일정 수준 회복하면 일부 re-entry를 허용한다.

Ablation에서 `no_stop`은 Sharpe와 return은 올라갔지만 MDD가 -12.0295%까지 악화되어 triple target을 실패했다. 따라서 stop-loss는 현재 모델의 MDD 제어에 필수다.

## 8. 실행과 수익률 계산 방식

현재 결과에서 저장된 weights는 단순한 월초 목표 비중이 아니다.

```text
weights_semantics = realized_average_executed_weights
```

즉 월중 stop-loss, re-entry, 거래비용, 일간 drift가 반영된 “실현 평균 실행 비중”이다. 이 점은 논문에서 중요하다. 단순히 월별 비중을 곱한 백테스트보다 실행 가정이 더 복잡하고 보수적이다.

월별 수익률 계산 흐름은 다음과 같다.

```text
월초 target weights 산출
-> 이전 월말 비중에서 target으로 이동하며 거래비용 차감
-> 월중 일간 수익률을 순서대로 적용
-> soft/hard stop 조건 발생 시 다음 거래일부터 방어 비중 적용
-> re-entry 조건 발생 시 일부 위험자산 복귀
-> 월말 수익률과 실현 평균 비중 저장
```

거래비용은 기본 10 bps로 평가했고, 20 bps stress에서도 triple target을 유지했다.

## 9. 현재 최신 후보의 설정 요약

| 항목 | 값 |
| --- | --- |
| label | `PHASE19_STRUCT_01_phase19_seed_config` |
| source audit | `results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1` |
| config hash | `1101f622a535bd9ff52611ea41ec4f19` |
| family | `phase19_seed` |
| regime source | PIT |
| PIT warmup policy | `pre_start_neutral_no_backfill` |
| weights semantics | `realized_average_executed_weights` |
| 기본 거래비용 | 10 bps |
| stress 거래비용 | 20 bps |
| leverage | 사용 안 함 |

현재 모델은 “공격적인 growth floor”라는 이름이 붙었지만, 실제 의미는 무조건 공격적으로 투자한다는 뜻이 아니다. 정확히는 **policy 상태가 benign일 때만 회복장 참여 예산을 더 열어주는 구조적 sensitivity 실험의 승자**다.

## 10. 검증 결과

### 10.1 독립 trace 검증

저장된 trace CSV를 오버레이 구현을 다시 import하지 않고 독립적으로 재계산했다. 결과는 audit metadata와 일치했다.

| 검증 항목 | 값 |
| --- | ---: |
| Sample | 2016-07-31 to 2025-12-31, 114 months |
| Sharpe | 1.131432 |
| Arithmetic annual return | 10.8409% |
| CAGR | 10.8992% |
| Annual volatility | 9.5816% |
| MDD | -9.6120% |
| Sortino | 1.863965 |
| Positive month rate | 62.2807% |
| Worst month | -7.2699% |
| Best month | 8.4183% |
| Longest drawdown | 15 months |
| Triple target pass | True |

Trace consistency도 통과했다.

| 항목 | 값 |
| --- | ---: |
| Weight sum max absolute error | 0.000000 |
| Minimum weight | 0.000000 |
| Max gross exposure | 1.000000 |
| Average BIL weight | 4.1476% |
| Monthly return max absolute diff | 0.000000 |
| Average monthly turnover cost | 0.0518% |

### 10.2 Subperiod 결과

| 구간 | 기간 | Sharpe | 연율 수익률 | MDD | Triple |
| --- | --- | ---: | ---: | ---: | --- |
| Full sample | 2016-07-31 to 2025-12-31 | 1.131 | 10.84% | -9.61% | True |
| Pre-COVID expansion | 2016-07-31 to 2019-12-31 | 1.156 | 10.26% | -9.40% | True |
| COVID recovery | 2020-01-31 to 2021-12-31 | 1.366 | 16.02% | -5.94% | True |
| Inflation tightening | 2022-01-31 to 2023-12-31 | 0.793 | 9.12% | -9.61% | False |
| Post-2023 extension | 2024-01-31 to 2025-12-31 | 1.367 | 8.40% | -4.30% | False |
| Calendar 2025 | 2025-01-31 to 2025-12-31 | 3.191 | 11.49% | -0.59% | True |

중요한 해석은 다음과 같다.

```text
Full sample triple target은 달성했다.
하지만 모든 subperiod에서 triple target을 달성한 것은 아니다.
실패한 subperiod의 주요 원인은 대체로 drawdown 폭발이 아니라 return/Sharpe 부족이다.
```

이것은 논문에서 반드시 투명하게 써야 한다.

### 10.3 Bootstrap과 PSR

| 검증 | 값 |
| --- | ---: |
| PSR P(SR > 1) | 65.32% |
| PSR P(SR > 0) | 99.97% 부근 |
| Bootstrap triple success | 31.2% |
| Bootstrap Sharpe 95% CI | [0.627, 1.669] |
| Bootstrap annual return 95% CI | [6.05%, 15.82%] |
| Bootstrap MDD 95% CI | [-17.77%, -6.42%] |

해석:

```text
점추정치 기준으로는 목표를 만족한다.
하지만 bootstrap 분포에서는 triple target을 항상 안정적으로 만족하지 않는다.
따라서 "통계적으로 완전히 안전한 모델"이라고 표현하면 안 된다.
```

논문용으로는 “selected structural candidate with robustness diagnostics”라고 표현하는 것이 안전하다.

### 10.4 Component ablation

| Ablation | Sharpe | 연율 수익률 | MDD | Triple | 해석 |
| --- | ---: | ---: | ---: | --- | --- |
| full | 1.131 | 10.84% | -9.61% | True | 현재 모델 |
| no_mix | 1.091 | 10.43% | -9.82% | True | mix는 성능에 도움 |
| no_s3 | 1.083 | 10.04% | -9.38% | True | conviction 조절은 return에 도움 |
| no_srb | 1.152 | 11.42% | -9.98% | True | 성능은 좋아지지만 MDD 여유가 매우 얇아짐 |
| no_s1 | 1.109 | 10.77% | -9.50% | True | vol targeting은 안정성에 기여 |
| no_stop | 1.157 | 11.21% | -12.03% | False | stop-loss 없으면 MDD 실패 |
| no_policy | 1.129 | 10.91% | -10.84% | False | cash-gate 없으면 MDD 실패 |
| no_growth_floor | 1.120 | 10.87% | -9.61% | True | growth floor는 Sharpe/회복참여 개선 |
| no_rebalance | 1.136 | 11.03% | -9.59% | True | rebalance guard는 필수는 아니나 실행 안정성 장치 |

가장 중요한 결론:

```text
Policy cash-gate와 stop-loss는 MDD 목표 달성에 핵심이다.
Growth floor는 post-2023 회복 참여를 개선하지만 subperiod return 문제를 완전히 해결하지는 못했다.
```

## 11. Temporal selection audit

Temporal selection audit은 “이 모델이 같은 OOS 구간에서 선택되어 과적합된 것 아닌가?”라는 질문을 더 정직하게 보기 위해 수행한 진단이다.

방법은 간단하다.

```text
2016-2023 구간에서 좋아 보이는 후보를 고른다.
그 후보가 2024-2025 구간에서도 triple target을 만족하는지 본다.
```

결과:

| 비용 | Full triples | Pre-2024 triples | 2024-2025 triples | Inflation triples |
| --- | ---: | ---: | ---: | ---: |
| 10 bps | 11 | 11 | 0 | 1 |
| 20 bps | 5 | 5 | 0 | 0 |

해석:

```text
Full-sample에서는 여러 후보가 triple target을 만족한다.
하지만 2024-2025만 따로 떼면 annual return 10% 조건을 만족하지 못한다.
따라서 "모든 시장 국면에서 triple target"이라고 주장하면 안 된다.
```

현재 모델의 올바른 주장은 다음에 가깝다.

```text
Canonical daily data와 causal timing 기준에서, 2016-07-31부터 2025-12-31까지의 full OOS sample에서 triple target을 달성한 selected structural candidate다.
다만 subperiod-invariant performance와 unbiased final estimate는 아직 주장하지 않는다.
```

## 12. 이전 결과에서 발견한 중요한 오류와 수정

Phase 19 감사 중 가장 중요한 재현성 이슈는 daily cache였다.

문제:

```text
Intramonth stop-loss는 월중 일간 수익률 경로에 민감하다.
이전 audit 폴더의 daily_returns.csv와 canonical daily cache가 일부 다르게 생성되어 있었다.
특히 TIP 2020년 3월 부근에서 최대 절대 차이가 0.044537까지 있었다.
```

이 때문에 같은 monthly overlay config라도 월중 stop-loss trigger가 달라질 수 있었다. 따라서 이전의 `phase19_growth_floor_audit_v1` winner는 내부 trace는 일관적이지만 thesis-current best에서는 제외하고, canonical daily cache 기준으로 다시 돌린 결과만 현재 후보로 인정했다.

수정:

| 수정 | 설명 |
| --- | --- |
| `PHASE_DAILY_RETURNS_PATH` | canonical daily cache를 명시적으로 주입 |
| `--daily-returns-path` | Phase18/19 runner에서 같은 daily cache 사용 |
| stale cache overwrite | out_dir 내부 오래된 cache가 canonical을 덮지 못하게 함 |
| temporal selection replay 개선 | non-replayable row를 건너뛰고 `resolved_config_json` 우선 사용 |

이 수정 이후 현재 결과는 canonical daily cache path/hash에 묶어서 재현해야 한다.

## 13. 현재 모델의 장점

현재 모델의 강점은 다음과 같다.

| 장점 | 설명 |
| --- | --- |
| Full-sample triple 달성 | 2016-07-31부터 2025-12-31까지 Sharpe, return, MDD 목표를 동시에 만족 |
| 20 bps 비용 stress 통과 | 거래비용이 높아져도 triple target 유지 |
| 비레버리지 | gross exposure가 1.0을 넘지 않음 |
| PIT timing | regime 정보를 결정 시점 기준으로 shift해서 사용 |
| 월중 실행 반영 | 일간 경로 기반 stop-loss와 re-entry를 반영 |
| 독립 trace 검증 통과 | 저장된 CSV만으로 metric 재계산이 audit metadata와 일치 |
| 구조적 해석 가능성 | cash-gate, stop-loss, growth floor 등 각 레이어의 경제적 의미가 비교적 명확 |

## 14. 현재 모델의 한계

논문 제출용으로 특히 조심해야 할 한계는 다음과 같다.

| 한계 | 설명 |
| --- | --- |
| Same-OOS selection | 후보 선택과 최종 평가가 같은 큰 OOS span 안에서 이루어졌으므로 unbiased final estimate라고 말하면 안 됨 |
| Bootstrap 불확실성 | Bootstrap triple success가 31.2%로 높지 않음 |
| Subperiod 한계 | 2022-2023, 2024-2025 standalone triple target은 달성하지 못함 |
| Overlay는 backprop 모델이 아님 | 상류 모델은 backprop 학습이지만 현재 최종 overlay는 rule/search 기반 |
| 일부 optional feature path 주의 | VIX/yield/macro 등 비활성 optional path에는 추가 bfill hardening이 필요할 수 있음 |
| 데이터 업데이트 민감성 | yfinance daily data와 cache version이 달라지면 intramonth stop 결과가 달라질 수 있음 |

## 15. 논문에서 추천하는 표현

좋은 표현:

```text
We report a causally timed, non-leveraged structural overlay candidate that achieves the full-sample triple target over 2016-07-31 to 2025-12-31 under canonical daily execution data and 10/20 bps transaction-cost assumptions.
```

더 안전한 한국어 표현:

```text
현재 후보는 canonical daily cache와 PIT timing을 고정한 조건에서, 2016년 7월부터 2025년 12월까지의 full OOS 구간에 대해 Sharpe 1 이상, 연율 수익률 10% 이상, MDD -10% 이상이라는 triple target을 만족한다. 다만 이 결과는 같은 OOS 구간 내 구조 탐색으로 선택된 후보이므로, 독립적인 최종 holdout 성과나 모든 하위 구간에서의 보편적 성과로 해석해서는 안 된다.
```

피해야 할 표현:

```text
모든 오류가 완전히 제거되었다.
어떤 시장 구간에서도 triple target을 만족한다.
완전히 unbiased out-of-sample 성과다.
end-to-end backpropagation으로 최종 overlay까지 직접 학습했다.
```

## 16. 재현성 메모

핵심 산출물은 로컬 백업에 저장되어 있다.

| 항목 | 값 |
| --- | --- |
| 로컬 백업 | `backups/phase19_final_canonical_backup.tar.gz` |
| 백업 SHA256 | `B21D84C33C0A4C3E5FE7F1557764F0505A811E6604CDCC0AEB67D0A49C945270` |
| 관련 커밋 | `1dc4975 Add phase19 canonical cache audit` |

최신 후보의 주요 결과 파일은 백업 안의 다음 경로에 있다.

```text
results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/best_overlay_v2_nonlev.json
results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/best_model_trade_cost_sensitivity.csv
results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/best_model_subperiod_analysis.csv
results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/best_model_component_ablation.csv
results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/independent_verification/independent_verification_summary.md
results_runpod/phase19_temporal_selection_aggressive_canonical_v1/temporal_selection_summary.md
```

## 17. 앞으로의 개선 방향

현재 모델은 full-sample triple target을 달성했지만, 논문 품질을 더 높이려면 다음 방향이 중요하다.

| 방향 | 이유 |
| --- | --- |
| 독립 holdout 또는 preregistered selection narrative | same-OOS selection bias를 줄이기 위해 |
| 2024-2025 return 개선 | drawdown은 안정적이나 standalone return 10%에 미달 |
| 2022-2023 inflation regime 개선 | inflation tightening 구간 Sharpe가 1 미만 |
| optional feature bfill hardening | 비활성 feature path까지 논문용으로 안전하게 만들기 위해 |
| QuantStats/vectorbt tear sheet | custom simulator 결과를 외부 리포팅 도구로 보조 검증하기 위해 |
| 더 강한 nested/bootstrap 검증 | 선택 편향과 불확실성을 정량적으로 더 투명하게 보여주기 위해 |

## 18. 최종 상태 요약

현재 모델은 다음처럼 이해하면 된다.

```text
R6/R7이라는 학습된 포트폴리오 후보를 만들고,
그 위에 PIT regime, 최근 손실, 변동성, 모델 간 합의도, 월중 손실 경로를 반영하는
비레버리지 실행 오버레이를 얹은 구조다.

이 구조는 canonical daily cache 기준 full-sample triple target을 달성했다.
하지만 subperiod 전체에서 항상 triple target을 만족하는 모델은 아니며,
논문에서는 selected structural candidate로 정직하게 표현해야 한다.
```

이 정도가 현재 모델을 가장 정확하고 안전하게 설명하는 요약이다.
