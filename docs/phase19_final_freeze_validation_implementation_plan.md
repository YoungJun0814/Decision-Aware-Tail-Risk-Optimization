# Phase 19 Final Freeze and Validation Implementation Plan

작성일: 2026-07-01

목적: 현재 Phase 19 모델을 더 복잡하게 키우는 것이 아니라, 최종 후보를 freeze하고, 재현성/누수/과최적화 리스크를 통제한 뒤, 논문에서 방어 가능한 형태로 고정한다.

## 1. 한 줄 결론

지금 필요한 작업은 추가 성능 탐색이 아니라 `final frozen pipeline` 구축이다. 최신 structural v2 후보는 성과가 좋지만 same-OOS structural search에서 선택되었으므로, thesis claim으로 쓰려면 다음 세 가지가 먼저 필요하다.

1. 최종 후보와 config를 하나로 freeze한다.
2. 한 번에 재현되는 evaluation script와 manifest를 만든다.
3. frozen config를 대상으로 holdout 또는 pseudo-holdout 검증을 수행한다.

## 2. 현재 상황 정리

### 2.1 최신 structural v2 best

경로:

```text
results_runpod/phase19_structural_v2_current_upstream_local_v1/
```

Best label:

```text
PHASE19_STRUCT_15_srb_off_expert_slower_reentry
```

주요 결과:

| Metric | Value |
|---|---:|
| Sharpe | 1.156376 |
| Annual return | 12.0831% |
| Annual vol | 10.4491% |
| MDD | -9.0565% |
| Triple target | True |
| 20bps stress Sharpe | 1.113394 |
| 20bps stress return | 11.6367% |
| 20bps stress MDD | -9.1493% |
| 20bps stress triple | True |
| Inflation 2022-2023 Sharpe | 1.144258 |
| PSR, P(SR > 1) | 67.01% |

중요한 guardrail:

```text
This is a structural same-OOS hypothesis search, not a final unbiased estimate.
Fresh upstream reproduction and selection-bias discussion remain required for thesis claims.
```

즉, 이 후보는 "강한 final candidate"이지만 아직 "unbiased final estimate"는 아니다.

### 2.2 기존 canonical comparison 후보

경로:

```text
results/phase19_methodology_benchmarks/
```

표기:

```text
Phase 19 current
```

주요 결과:

| Metric | Value |
|---|---:|
| Sharpe | 1.131432 |
| Annual return | 10.8409% |
| CAGR | 10.8992% |
| Annual vol | 9.5816% |
| MDD | -9.6120% |
| Triple target | True |

주의:

이 comparison script는 `backups/phase19_final_canonical_backup.tar.gz` 안의 canonical trace를 읽는다. 최신 structural v2 best와 동일 후보가 아니다.

## 3. 최종 의사결정 원칙

### 3.1 추천 방향

최신 structural v2 best를 thesis main candidate로 올리고 싶다면, 반드시 frozen reproduction과 fresh validation을 먼저 수행한다.

추천 명칭:

```text
PHASE19_FINAL_FROZEN_V1
```

단, fresh validation이 실패하면 기존 canonical candidate를 thesis-safe baseline으로 유지하고 structural v2는 "post-hoc structural improvement candidate"로만 제시한다.

### 3.2 중단해야 할 것

다음 작업은 final freeze 전까지 금지한다.

- 새로운 overlay 추가
- 새로운 expert/gate 추가
- Sharpe 또는 return을 보고 parameter를 수동 조정
- full 2016-2025 OOS 결과를 보며 구조 재선택
- 실패한 holdout 결과를 본 뒤 config 수정

## 4. 최종 산출물 구조

아래 디렉터리 구조를 새로 만든다.

```text
configs/final/
  phase19_final_frozen_v1.yaml
  phase19_final_frozen_v1_manifest.json

results_final/
  phase19_final_frozen_v1/
    reproduction_full_2016_2025/
      returns.csv
      weights.csv
      diagnostics.csv
      metrics.json
      manifest.json
      validation_report.json
    pseudo_holdout_2024_2025/
      returns.csv
      weights.csv
      diagnostics.csv
      metrics.json
      validation_report.json
    robustness/
      bootstrap_metrics.csv
      cost_sensitivity.csv
      subperiod_metrics.csv
      factor_regression_summary.csv
      spa_or_reality_check.csv

docs/
  phase19_final_freeze_validation_implementation_plan.md
  phase19_final_frozen_v1_report.md
```

## 5. 구현 단계

## Phase 0. Repo 상태와 provenance 고정

목적: 나중에 "이 결과가 어떤 코드와 데이터에서 나왔는지" 추적 가능하게 만든다.

### 0.1 현재 상태 확인

실행:

```powershell
git status --short
git rev-parse HEAD
python --version
```

기록할 것:

- git commit hash
- dirty working tree 여부
- Python version
- 주요 package version
- 실행 OS
- timezone

주의:

현재 repo는 수정/미추적 파일이 많다. 기존 변경을 되돌리지 않는다. final freeze 작업은 새 파일 추가 중심으로 진행한다.

### 0.2 결과 재현용 manifest helper 작성

추가 파일:

```text
scripts/final_freeze_utils.py
```

필수 함수:

```python
sha256_file(path: Path) -> str
sha256_text(text: str) -> str
collect_git_state(root: Path) -> dict
collect_python_env() -> dict
write_json(path: Path, obj: dict) -> None
```

검증:

- 존재하지 않는 파일은 명확한 `FileNotFoundError` 발생
- hash는 항상 lowercase hex string
- JSON은 `indent=2`, `sort_keys=True`

## Phase 1. Final candidate freeze

목적: structural search 결과에서 best config를 추출해 사람이 다시 건드리지 않는 frozen config로 저장한다.

### 1.1 frozen config 생성

입력 파일:

```text
results_runpod/phase19_structural_v2_current_upstream_local_v1/leaderboard.csv
results_runpod/phase19_structural_v2_current_upstream_local_v1/upstream_snapshot/pit_shift_manifest.json
results_runpod/phase19_structural_v2_current_upstream_local_v1/best_overlay_v2_nonlev.json
```

추가 파일:

```text
scripts/create_phase19_frozen_config.py
```

동작:

1. `leaderboard.csv`에서 label이 `PHASE19_STRUCT_15_srb_off_expert_slower_reentry`인 row를 찾는다.
2. `resolved_config_json`을 parse한다.
3. 다음 metadata를 함께 저장한다.
   - final label
   - source result directory
   - upstream directory
   - trade cost bps: 10
   - stress cost bps: 20
   - asset universe: 13 assets
   - regime source: PIT 4-state
   - weight semantics: realized average executed monthly weights
   - PIT warmup policy: pre-start neutral no backfill
4. `configs/final/phase19_final_frozen_v1.yaml`을 생성한다.

예상 YAML 구조:

```yaml
name: PHASE19_FINAL_FROZEN_V1
source_label: PHASE19_STRUCT_15_srb_off_expert_slower_reentry
source_result_dir: results_runpod/phase19_structural_v2_current_upstream_local_v1
upstream_dir: results_runpod/phase17/step1
trade_cost_bps: 10.0
cost_stress_bps: 20.0
regime:
  source: pit_4state
  decision_lag: t_minus_1_for_month_t
  warmup_policy: neutral_fill_no_backfill
overlay_config:
  mix: ...
  sleeve: ...
  s1: ...
  s3: ...
  srb: null
  stop: ...
  expert: ...
  tilt:
    bull_strength: 0.0
    crisis_def_strength: 0.0
```

성공 기준:

- YAML에 search loop, candidate list, ranking rule이 없어야 한다.
- 단 하나의 config만 포함해야 한다.
- `srb: null`이 명시되어야 한다.
- `tilt`은 strength가 0인 상태로 명시하거나 제거 후보로 표시한다.

## Phase 2. Single-config evaluator 구현

목적: structural search script를 다시 돌리는 대신, frozen config 하나만 평가하는 entrypoint를 만든다.

추가 파일:

```text
scripts/evaluate_phase19_frozen.py
```

CLI:

```powershell
python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --start 2016-07-31 `
  --end 2025-12-31
```

필수 제약:

- candidate generation 금지
- ranking 금지
- best selection 금지
- config mutation 금지
- 입력 config hash를 output manifest에 기록

내부 구현 방향:

1. `scripts/run_phase18_nonleveraged_v2_benchmark.py`의 `load_context`, `simulate_overlay_v2_strategy`, `evaluate_returns` 계열 함수를 재사용한다.
2. config YAML의 overlay config를 그대로 넘긴다.
3. 반환된 returns, weights, diagnostics를 저장한다.
4. metrics를 JSON으로 저장한다.
5. manifest를 저장한다.

저장 파일:

```text
returns.csv
weights.csv
diagnostics.csv
metrics.json
manifest.json
```

`metrics.json` 필수 필드:

```json
{
  "label": "PHASE19_FINAL_FROZEN_V1",
  "start": "2016-07-31",
  "end": "2025-12-31",
  "months": 114,
  "annual_return": 0.120831,
  "annual_vol": 0.104491,
  "sharpe": 1.156376,
  "mdd": -0.090565,
  "positive_month_rate": 0.675439,
  "triple": true,
  "trade_cost_bps": 10.0
}
```

허용 오차:

기존 structural result와 reproduction result 차이는 아래보다 작아야 한다.

| Metric | Max absolute diff |
|---|---:|
| annual_return | 0.0005 |
| annual_vol | 0.0005 |
| sharpe | 0.005 |
| mdd | 0.0005 |

실패 시:

- config를 수정하지 않는다.
- `validation_report.json`에 mismatch를 기록한다.
- 원인을 path, date alignment, cost, PIT lag 순서로 조사한다.

## Phase 3. Output validator 구현

목적: 결과가 계산은 됐지만 잘못된 alignment, NaN, weight violation, leverage violation이 없는지 자동 검증한다.

추가 파일:

```text
scripts/validate_phase19_frozen_outputs.py
```

CLI:

```powershell
python scripts/validate_phase19_frozen_outputs.py `
  --result-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --config configs/final/phase19_final_frozen_v1.yaml
```

검증 항목:

1. Date index
   - monthly end dates인지 확인
   - start/end가 config와 일치하는지 확인
   - 중복 날짜 없음
   - 누락 월 없음
2. Returns
   - NaN 없음
   - infinite 없음
   - monthly return 절댓값이 비정상적으로 큰 값인지 확인
3. Weights
   - NaN 없음
   - 각 월 weight sum이 1.0 근처인지 확인
   - long-only constraint 위반 없음
   - gross exposure가 config cap 이하인지 확인
4. Diagnostics
   - soft/hard stop trigger column 존재
   - turnover cost column 존재
   - realized average executed weight semantics 확인
5. Metrics recomputation
   - `returns.csv`에서 metrics를 재계산해 `metrics.json`과 비교
6. Regime timing
   - PIT manifest 존재
   - t-1 decision lag 설명이 manifest에 기록되어 있는지 확인

성공 기준:

```json
{
  "status": "PASS",
  "errors": [],
  "warnings": [...]
}
```

실패 기준:

- NaN 또는 infinite가 하나라도 있으면 FAIL
- weight sum max deviation > 1e-6이면 FAIL
- long-only weight min < -1e-8이면 FAIL
- metrics mismatch가 허용 오차 초과이면 FAIL

## Phase 4. Full reproduction

목적: 최신 structural best 결과가 frozen evaluator로 정확히 재현되는지 확인한다.

실행:

```powershell
python scripts/create_phase19_frozen_config.py

python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --start 2016-07-31 `
  --end 2025-12-31

python scripts/validate_phase19_frozen_outputs.py `
  --result-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --config configs/final/phase19_final_frozen_v1.yaml
```

Pass 조건:

- Sharpe가 1.151 이상
- annual return이 12.03% 이상
- MDD가 -9.11% 이상
- triple target true
- validator status PASS

주의:

이 단계는 unbiased validation이 아니다. 오직 재현성 검증이다.

## Phase 5. Pseudo-holdout 검증

목적: same-OOS 선택 편향을 줄이기 위해, full 2016-2025를 보고 고른 구조가 아니라, selection window와 evaluation window를 분리한다.

추천 방식:

```text
Selection window: 2016-07-31 to 2023-12-31
Evaluation window: 2024-01-31 to 2025-12-31
```

중요:

현재 structural v2 best는 2016-2025 전체를 보고 선택되었으므로 2024-2025를 "진짜 holdout"이라고 부르면 안 된다. 대신 아래 둘 중 하나를 수행한다.

### Option A. Frozen candidate forward-style audit

이미 고른 `PHASE19_FINAL_FROZEN_V1`을 2024-2025 구간에만 잘라서 평가한다.

의미:

- 성능 지속성 체크
- 진짜 holdout은 아님

실행:

```powershell
python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/pseudo_holdout_2024_2025 `
  --start 2024-01-31 `
  --end 2025-12-31
```

현재 기존 subperiod 기준 기대치:

| Period | Sharpe | Return | MDD |
|---|---:|---:|---:|
| 2024-2025 | 1.5178 | 13.3163% | -6.0149% |
| 2025 | 1.3905 | 10.5879% | -5.8232% |

### Option B. True pseudo-holdout structural reselection

새 script를 만든다.

```text
scripts/run_phase19_structural_v2_pseudo_holdout.py
```

동작:

1. 동일한 candidate family 16개를 사용한다.
2. 2016-07-31 to 2023-12-31 구간에서만 selection score를 계산한다.
3. winner config를 freeze한다.
4. winner config를 2024-01-31 to 2025-12-31에서 단 한 번 평가한다.
5. 2024-2025 결과를 보고 config 수정 금지.

이 방식이 thesis 방어력은 더 높다.

Pass 조건:

2024-2025 평가에서 다음 중 최소 2개 이상 만족하면 thesis-safe로 간주한다.

- Sharpe >= 1.0
- annual return >= 10%
- MDD >= -10%

권장 claim:

- 3개 모두 만족: "pseudo-holdout에서도 triple objective를 유지했다."
- 2개 만족: "majority objective는 유지했으나 short-window uncertainty가 있다."
- 1개 이하: structural v2는 main claim에서 제외한다.

## Phase 6. True forward validation, 가능하면 2026 YTD

목적: 가장 강한 방어 자료를 만든다.

현재 날짜 기준 2026-07-01이므로, 데이터가 준비되면 2026-01-31부터 가능한 최신 월말까지 frozen config로 평가한다.

원칙:

- 2026 결과를 보기 전 config 수정 금지
- 데이터 다운로드/정제 logic만 수정 가능
- trading rule과 overlay parameter 수정 금지

산출물:

```text
results_final/phase19_final_frozen_v1/forward_2026_ytd/
  returns.csv
  weights.csv
  metrics.json
  validation_report.json
```

해석:

짧은 구간이라 Sharpe는 불안정하다. 2026 YTD는 pass/fail보다 "paper trading sanity check"로 제시한다.

## Phase 7. Simplification experiment

목적: 복잡도를 낮추고 교수/심사위원이 이해 가능한 모델로 만든다.

현재 ablation 근거:

| Ablation | Sharpe | Return | MDD | Interpretation |
|---|---:|---:|---:|---|
| full | 1.1564 | 12.0831% | -9.0565% | current best |
| no_srb | 1.1564 | 12.0831% | -9.0565% | SRB inactive |
| no_tilt | 1.1564 | 12.0831% | -9.0565% | Tilt inactive |
| no_s3 | 1.1726 | 12.0188% | -8.9486% | simpler and slightly better Sharpe/MDD |
| no_stop | 1.0902 | 11.7930% | -10.0653% | stop-loss essential |
| no_expert | 1.1073 | 11.4647% | -9.6207% | expert materially useful |

추천:

1. `srb` 제거 확정
2. `tilt` 제거 확정
3. `s3` 제거 후보로 두고 frozen simplification test 수행
4. `stop`과 `expert`는 유지

추가 config:

```text
configs/final/phase19_final_simplified_v1.yaml
```

단순화 rule:

```text
Remove inactive components first.
Only accept simplification if it does not violate full-sample triple and does not worsen 20bps stress triple.
```

선택 기준:

단순화 모델이 아래를 모두 만족하면 thesis main model로 승격 가능하다.

- full 2016-2025 triple true
- 20bps stress triple true
- pseudo-holdout에서 full frozen model 대비 Sharpe 차이 >= -0.05
- MDD가 full frozen model 대비 1.0 percentage point 이상 악화되지 않음
- component count 감소

만족하지 못하면:

- `PHASE19_FINAL_FROZEN_V1` 유지
- simplification은 ablation appendix로만 사용

## Phase 8. Robustness and statistical defense

목적: "운 좋게 맞은 것 아닌가?" 질문에 대응한다.

### 8.1 Cost sensitivity

Grid:

```text
0, 5, 10, 20, 50 bps
```

현재 확인된 값:

| Cost | Sharpe | Return | MDD | Triple |
|---:|---:|---:|---:|---|
| 0 bps | 1.2332 | 12.7565% | -8.9635% | True |
| 5 bps | 1.2150 | 12.5766% | -9.0100% | True |
| 10 bps | 1.1564 | 12.0831% | -9.0565% | True |
| 20 bps | 1.1134 | 11.6367% | -9.1493% | True |

추가:

- 50bps stress를 추가한다.
- 50bps에서 triple fail해도 문제는 아니다. 대신 realistic cost threshold를 논의한다.

### 8.2 Block bootstrap

현재:

| Metric | Sample | Bootstrap mean | 95% CI |
|---|---:|---:|---:|
| Sharpe | 1.1564 | 1.1883 | [0.7507, 1.7862] |
| Annual return | 12.0831% | 12.2194% | [7.6278%, 17.7415%] |
| MDD | -9.0565% | -10.9589% | [-16.8900%, -7.6988%] |
| Triple success rate | 100% sample | 39% mean | [0%, 100%] |

개선:

- bootstrap samples를 300에서 2000 이상으로 증가
- block size 3, 6, 12개월 모두 테스트
- triple success를 main claim이 아니라 uncertainty metric으로 제시

### 8.3 Multiple testing correction

필수 추가:

- Probabilistic Sharpe Ratio
- Deflated Sharpe Ratio
- White Reality Check 또는 SPA test

주의:

DSR/SPA는 "우리 모델이 무조건 유의하다"를 보장하려는 도구가 아니다. multiple testing에 의한 과대평가를 정직하게 공개하는 방어 도구다.

### 8.4 Factor regression

이미 확인된 Fama-French 결과:

| Model | Annual alpha | HAC t-stat | p-value | R2 |
|---|---:|---:|---:|---:|
| CAPM | 4.45% | 1.546 | 0.122 | 0.273 |
| FF3 | 3.47% | 1.225 | 0.221 | 0.324 |
| FF5 | 3.60% | 1.419 | 0.156 | 0.367 |
| FF5+MOM | 3.29% | 1.331 | 0.183 | 0.376 |

논문 문장:

```text
The strategy exhibits positive factor-adjusted alpha, but the alpha is not statistically significant under HAC standard errors. Therefore, the contribution is framed as target-aware tail-risk allocation rather than a standalone factor alpha discovery.
```

## Phase 9. Architecture claim 정리

논문에서 피해야 할 표현:

- "Black-Litterman generates views"
- "The model proves statistically significant alpha"
- "The final estimate is unbiased"
- "End-to-end model alone produces the final performance"
- "The HMM is fully learned jointly with the optimizer" unless e2e mode is explicitly used

권장 표현:

```text
The neural encoder generates Black-Litterman views and uncertainty estimates.
The Black-Litterman layer combines these learned views with prior return and covariance estimates.
The CVaR optimization layer converts posterior expected returns into portfolio weights.
A point-in-time HMM regime signal and execution-aware overlay adjust risk exposure, stop-loss behavior, and re-entry under tail-risk conditions.
```

한국어 요약:

```text
본 연구는 neural view generator, Black-Litterman posterior update, differentiable CVaR allocation, PIT HMM regime signal, execution-aware tail-risk overlay를 결합한 decision-aware allocation system이다.
```

## Phase 10. 테스트 계획

### 10.1 Unit-level checks

추가 또는 확인할 테스트:

```text
tests/test_final_freeze_config.py
tests/test_phase19_frozen_evaluator.py
tests/test_phase19_output_validation.py
tests/test_regime_pit_alignment.py
tests/test_bl_view_shapes.py
```

검증 항목:

- config YAML parse 가능
- overlay config가 dict로 정상 복원
- `srb` null 처리 오류 없음
- `tilt` zero strength 처리 오류 없음
- metrics recomputation 일치
- PIT manifest lag note 존재
- BL `P`, `Q`, `Omega` shape 일치
- `sigma_mode='prior'`가 의도대로 posterior covariance를 optimizer에 넘기지 않음

### 10.2 Smoke test

짧은 구간으로 먼저 실행:

```powershell
python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/smoke_2025 `
  --start 2025-01-31 `
  --end 2025-12-31
```

성공 기준:

- 12개월 결과 생성
- validator PASS
- 2025 expected values 근처:
  - Sharpe around 1.39
  - return around 10.59%
  - MDD around -5.82%

### 10.3 Full test

```powershell
python scripts/evaluate_phase19_frozen.py `
  --config configs/final/phase19_final_frozen_v1.yaml `
  --out-dir results_final/phase19_final_frozen_v1/reproduction_full_2016_2025 `
  --start 2016-07-31 `
  --end 2025-12-31
```

성공 기준:

- 114개월
- Sharpe within 0.005 of 1.156376
- Return within 0.05 percentage point of 12.0831%
- MDD within 0.05 percentage point of -9.0565%

## Phase 11. Error handling rules

이 프로젝트에서 가장 위험한 오류는 코드 에러보다 validation 실패 후 몰래 parameter를 바꾸는 것이다. 따라서 아래 규칙을 따른다.

### 11.1 Reproduction mismatch

원인 조사 순서:

1. 입력 upstream files가 같은지 확인
2. date range가 같은지 확인
3. returns file과 weights file alignment 확인
4. trade cost bps 확인
5. realized average executed weight semantics 확인
6. PIT lag/neutral fill 확인
7. floating tolerance 확인

금지:

- Sharpe를 맞추기 위한 parameter 수정
- stop threshold 수동 조정
- 특정 기간 제외

### 11.2 Holdout fail

해야 할 것:

- 실패를 기록한다.
- 어떤 objective가 실패했는지 분리한다.
- structural v2를 main claim에서 내릴지 결정한다.

하지 말아야 할 것:

- holdout을 본 뒤 config를 수정해 재통과시키기
- 실패 구간을 "비정상 기간"으로 제거하기
- benchmark만 바꿔 상대 승리처럼 보이게 하기

### 11.3 Missing data

처리:

- 데이터 누락은 validation FAIL로 둔다.
- forward fill은 price level에는 허용 가능하지만 return에는 신중히 사용한다.
- regime 확률 pre-start 누락은 manifest의 neutral-fill 정책을 따른다.

## Phase 12. 논문 방어용 최종 report

추가 파일:

```text
docs/phase19_final_frozen_v1_report.md
```

구성:

1. Model overview
2. Data and point-in-time design
3. Neural BL-CVaR architecture
4. HMM regime design
5. Execution-aware overlay
6. Final frozen config
7. Full reproduction result
8. Pseudo-holdout or forward validation
9. Benchmark comparison
10. Factor regression
11. Bootstrap and cost robustness
12. Limitations
13. Thesis-safe claim

반드시 포함할 limitation:

- structural v2 candidate was selected through same-OOS structural hypothesis search
- factor alpha is positive but not statistically significant
- bootstrap triple success indicates uncertainty
- final performance is materially affected by execution overlay, not only the neural encoder
- daily stop-loss simulation requires realistic execution assumptions

## 13. 최종 acceptance checklist

아래 체크리스트가 모두 완료되기 전에는 final thesis claim으로 사용하지 않는다.

| Item | Required | Status |
|---|---|---|
| Single frozen YAML exists | Yes | Pending |
| Manifest contains git hash and data hashes | Yes | Pending |
| Single-config evaluator exists | Yes | Pending |
| Output validator exists | Yes | Pending |
| 2025 smoke test passes | Yes | Pending |
| Full 2016-2025 reproduction matches structural result | Yes | Pending |
| Cost sensitivity includes 50bps | Yes | Pending |
| Bootstrap samples >= 2000 | Recommended | Pending |
| Pseudo-holdout selection/evaluation split done | Yes | Pending |
| Factor regression report updated | Yes | Pending |
| Dead components documented or removed | Yes | Pending |
| Final report written | Yes | Pending |

## 14. 권장 구현 순서

가장 안전한 순서:

1. `scripts/final_freeze_utils.py` 작성
2. `scripts/create_phase19_frozen_config.py` 작성
3. `configs/final/phase19_final_frozen_v1.yaml` 생성
4. `scripts/evaluate_phase19_frozen.py` 작성
5. 2025 smoke test 실행
6. `scripts/validate_phase19_frozen_outputs.py` 작성
7. full 2016-2025 reproduction 실행
8. 기존 structural summary와 metric diff 확인
9. pseudo-holdout script 작성
10. robustness scripts 정리
11. final report 작성

## 15. 교수/심사위원 질문 대비 답변

### Q1. Black-Litterman이 view를 생성하나요?

아니다. Neural encoder가 view `Q`, picking matrix `P`, uncertainty `Omega`를 생성한다. Black-Litterman은 이 learned view를 prior와 결합한다.

### Q2. HMM을 썼나요?

그렇다. 4-state PIT HMM regime probability를 사용한다. 최신 snapshot에서는 t-1 regime rows를 month-t decision에 사용한다. 일부 e2e regime mode에서는 neural regime head가 HMM teacher를 KL로 모방할 수 있지만, final pipeline은 HMM PIT regime과 overlay 사용이 핵심이다.

### Q3. 누수는 없나요?

PIT regime generator와 decision-time shift manifest가 있어 누수 방어 설계는 있다. 그러나 final claim 전에는 evaluator와 validator에서 date alignment를 다시 검증해야 한다.

### Q4. 성과는 neural model 덕분인가요, overlay 덕분인가요?

둘 다다. Neural BL-CVaR는 base allocation을 만들고, final triple target 달성에는 Phase 19 execution overlay, 특히 stop-loss/reentry와 expert router가 중요하게 기여한다. 이를 명확히 인정해야 한다.

### Q5. alpha가 통계적으로 유의한가요?

현재 factor-adjusted alpha는 양수지만 HAC 기준으로 통계적으로 유의하지 않다. 따라서 alpha discovery가 아니라 target-aware tail-risk allocation system으로 주장한다.

## 16. 최종 thesis-safe claim 초안

```text
This thesis proposes a decision-aware tail-risk allocation framework that combines neural Black-Litterman view generation, CVaR-based portfolio optimization, point-in-time HMM regime probabilities, and execution-aware risk overlays. In the frozen Phase 19 candidate, the strategy satisfies the pre-specified triple objective over the 2016-2025 evaluation window, achieving Sharpe above 1, annual return above 10%, and maximum drawdown within 10%, while retaining the objective under a 20 bps transaction-cost stress. The result should be interpreted as evidence for a robust target-aware allocation design rather than as a statistically definitive standalone alpha discovery, because structural selection and bootstrap uncertainty remain material.
```

한국어 버전:

```text
본 연구는 neural Black-Litterman view generation, CVaR 기반 포트폴리오 최적화, point-in-time HMM regime probability, execution-aware risk overlay를 결합한 decision-aware tail-risk allocation framework를 제안한다. Frozen Phase 19 후보는 2016-2025 평가 구간에서 Sharpe 1 이상, 연수익 10% 이상, MDD -10% 이내라는 사전 정의된 triple objective를 만족하며, 20bps 거래비용 stress에서도 해당 조건을 유지한다. 다만 structural selection과 bootstrap uncertainty가 존재하므로, 본 결과는 통계적으로 확정적인 standalone alpha discovery라기보다 target-aware allocation design의 실증적 근거로 해석한다.
```

