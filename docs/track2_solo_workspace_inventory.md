# Track 2 Solo Workspace Inventory

작성일: 2026-07-13
프로토콜: `track2_solo_v1`
실행 브랜치: `codex/track2-solo-performance`
기준 커밋: `2ae3339`

## 1. 체크포인트

Track 2 구현 전 기준점은 다음과 같다.

```text
source branch: codex/phase19-final-freeze-validation
checkpoint commit: 2ae3339
remote: origin
push status: complete
execution branch: codex/track2-solo-performance
```

체크포인트에는 다음만 포함했다.

- `run_walkforward.py`
- `src/models.py`
- `src/optimization.py`
- `src/trainer.py`
- Track 2 계획·감사 문서 3개

대량 실험 산출물, 임시 번들, 로그와 사용자 소스 초안은 체크포인트에 포함하지 않았다.

## 2. Workspace 상태

브랜치 생성 직전 tracked working tree는 clean이었다. `git status --porcelain -uall` 기준 untracked file은 7,074개였다.

| 최상위 경로 | 파일 수 | 분류 | Track 2 공식 입력 |
|---|---:|---|---|
| `results_runpod/` | 6,171 | 과거 실험·remote 산출물 | 금지, 명시적 adapter만 허용 |
| `tmp_runpod_structural_bundle_v2/` | 403 | 임시 bundle unpack | 금지 |
| `results/` | 195 | 과거·진단 결과 | 금지, tracked reference만 허용 |
| `scripts/` untracked | 116 | 과거 실행·분석 초안 | 금지 |
| `logs/` | 96 | 로컬 실행 로그 | 금지 |
| `docs/` untracked | 29 | 사용자 연구 메모 | 참고만 가능 |
| `step2_results/` | 12 | 중간 결과 | 금지 |
| `data/` untracked | 6 | 로컬 cache·PIT 후보 | 검증·snapshot 전 금지 |
| `src/` untracked | 5 | 사용자 소스 후보 | 검토·명시적 승격 전 금지 |
| `backups/` | 2 | 백업 | 금지 |

위 파일은 삭제·이동·수정하지 않는다. Track 2 공식 run은 전체 workspace가 깨끗하다는 가정 대신 manifest allowlist와 explicit path만 사용한다.

## 3. 소스 소유권과 경계

### Current checkpoint source

다음 파일은 Phase 19 및 이전 실험의 retrospective source로 보존한다.

```text
run_walkforward.py
src/models.py
src/optimization.py
src/trainer.py
scripts/evaluate_phase19_frozen.py
scripts/validate_phase19_frozen_outputs.py
```

Track 2에서 직접 확장하지 않고 adapter 또는 truth audit 대상으로 사용한다.

### Track 2 owned source

새 구현은 다음 namespace만 사용한다.

```text
configs/track2/
src/track2/
tests/track2/
scripts/track2_*.py
artifacts/track2/
experiments/track2_solo_registry.jsonl
results_track2/solo_v1/  # generated, not source
```

이 경계는 과거 실험 코드가 implicit import 또는 file discovery로 공식 run에 들어오는 것을 막기 위한 것이다.

## 4. Phase 19 incumbent

공식 retrospective incumbent는 다음 artifact다.

```text
config: configs/final/phase19_final_frozen_v1.yaml
result: results_final/phase19_final_frozen_v1/reproduction_full_2016_2025/
period: 2016-07-31 to 2025-12-31
months: 114
annual return: 0.1208310100
legacy zero-rate Sharpe-like metric: 1.1563761185
annual volatility: 0.1044910977
MDD: -0.0905645170
trade cost assumption: 10 bps
```

이 결과의 지위는 `retrospective incumbent only`다. `2016-2025`와 `2024-2025`를 untouched holdout으로 부르지 않는다. 표준 matched-RF excess Sharpe, drifted turnover, concentration, benchmark feasible-set 공정성은 Track 2 evaluator에서 다시 계산한다.

## 5. 기존 benchmark의 지위

다음 결과는 legacy diagnostic이다.

```text
results/phase19_traditional_benchmarks/
results/phase19_methodology_benchmarks/
```

공식 성공 판정에 사용하지 않는 이유:

- 이전 candidate와 Frozen V1이 다름
- zero-RF Sharpe 사용
- raw sample covariance 기반 GMV/HRP 경로
- method별 cap과 feasible set 불일치
- 일부 결측 return의 zero fill
- 알려진 2016-2025 history에서 반복 선택

## 6. 외부 도메인 접근 상태

`international_cross_asset_13_v1`은 ticker와 역할만 등록했다. 이번 S0 작업에서 가격·수익률을 다운로드하거나 성과를 계산하지 않았다.

```text
VEA EEM EWJ EWG EWU EWA
BWX WIP EMB
RWX IAU GSG
SHV
```

첫 return 접근은 S7 winner, environment, query와 protocol hash가 모두 동결된 뒤 한 번만 허용한다. 자료 품질 실패 시 성과를 보고 다른 universe로 교체하지 않는다.

## 7. 알려진 기술 부채

1. Legacy optimizer는 실패 시 softmax fallback을 사용하며 공통 제약을 보장하지 않는다.
2. 현재 walk-forward turnover cap은 이전 target weight를 사용하며 drifted pre-trade holding 계약과 다르다.
3. Legacy `prob_data.csv`와 regime 경로에는 implicit loading 위험이 있다.
4. Main universe benchmark 스크립트는 결측을 0으로 채우는 경로가 있다.
5. Phase 19 config의 `sharpe`는 academic RF excess Sharpe가 아니다.
6. `requirements.txt`는 핵심 solver와 benchmark library를 완전히 pin하지 않았다.
7. External domain의 role metadata는 return 접근 전 issuer metadata로 검증해야 한다.

위 항목은 실패를 숨기지 않고 S1-S3 Gate에서 제거하거나 명시적으로 격리한다.

## 8. S0 Gate

| 항목 | 상태 | 증거 |
|---|---|---|
| 기준 코드 commit/push | PASS | `2ae3339` |
| Solo branch | PASS | `codex/track2-solo-performance` |
| Primary benchmark | PASS | `A0_common` |
| Utility/cost/constraints | PASS | preregistration YAML |
| Trial budget | PASS | registry + YAML |
| Main data retrospective 표기 | PASS | plan, YAML, inventory |
| External metadata-only universe | PASS | YAML |
| External return access | NOT STARTED | S7 전 금지 |
| Phase 19 complete hash manifest | PASS | `artifacts/track2/phase19_frozen_v1_complete_manifest.json` |
| S0 validator | PASS when CI/local command succeeds | `scripts/track2_validate_s0.py` |

S0 validator가 실패하면 S1 공식 결과를 생성하지 않는다.
