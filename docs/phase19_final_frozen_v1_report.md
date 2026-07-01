# Phase 19 Final Frozen V1 Report

작성일: 2026-07-01

## 1. Status

`PHASE19_FINAL_FROZEN_V1` was implemented as a single-config, no-search evaluation path.

Core outputs:

```text
configs/final/phase19_final_frozen_v1.yaml
configs/final/phase19_final_frozen_v1_manifest.json
results_final/phase19_final_frozen_v1/
```

Key scripts:

```text
scripts/final_freeze_utils.py
scripts/create_phase19_frozen_config.py
scripts/evaluate_phase19_frozen.py
scripts/validate_phase19_frozen_outputs.py
scripts/run_phase19_frozen_robustness.py
```

## 2. Frozen Candidate

Source result:

```text
results_runpod/phase19_structural_v2_current_upstream_local_v1/
```

Source label:

```text
PHASE19_STRUCT_15_srb_off_expert_slower_reentry
```

Frozen name:

```text
PHASE19_FINAL_FROZEN_V1
```

The frozen config disables structural search behavior by construction. It stores one overlay configuration only and preserves the source guardrail that this candidate came from a same-OOS structural hypothesis search.

## 3. Reproduction Result

Path:

```text
results_final/phase19_final_frozen_v1/reproduction_full_2016_2025/
```

Validation:

```text
PASS
```

Metrics:

| Metric | Value |
|---|---:|
| Period | 2016-07-31 to 2025-12-31 |
| Months | 114 |
| Sharpe | 1.156376 |
| Annual return | 12.0831% |
| Annual vol | 10.4491% |
| MDD | -9.0565% |
| Positive month rate | 67.54% |
| Triple target | True |
| Trade cost | 10 bps |

Metric differences versus the source structural result are effectively zero within floating-point tolerance:

| Metric | Absolute diff |
|---|---:|
| Sharpe | 0.0 |
| Annual return | 2.78e-17 |
| Annual vol | 4.16e-17 |
| MDD | 6.94e-17 |

## 4. Stateful Subperiod Evaluation

The evaluator intentionally simulates from the frozen full-period start before slicing subperiod outputs. This is required because the Phase 19 overlay has stateful components:

- trailing R6/R7 sleeve performance
- return history for drawdown and volatility state
- previous end-of-month weights
- stop-loss and reentry behavior

Evaluating 2025 alone without warm-up produces a different result, so the implemented evaluator uses state warm-up by default.

## 5. Pseudo-Holdout / Forward-Style Audit

Path:

```text
results_final/phase19_final_frozen_v1/pseudo_holdout_2024_2025/
```

Validation:

```text
PASS
```

Metrics:

| Metric | Value |
|---|---:|
| Period | 2024-01-31 to 2025-12-31 |
| Months | 24 |
| Sharpe | 1.517818 |
| Annual return | 13.3163% |
| Annual vol | 8.7733% |
| MDD | -6.0149% |
| Positive month rate | 70.83% |
| Triple target | True |

Interpretation:

This is a frozen forward-style audit, not a true untouched holdout, because the structural v2 candidate had already been selected using the full 2016-2025 OOS span.

## 6. Smoke Test

Path:

```text
results_final/phase19_final_frozen_v1/smoke_2025/
```

Validation:

```text
PASS
```

Metrics:

| Metric | Value |
|---|---:|
| Period | 2025-01-31 to 2025-12-31 |
| Months | 12 |
| Sharpe | 1.390494 |
| Annual return | 10.5879% |
| Annual vol | 7.6145% |
| MDD | -5.8232% |
| Triple target | True |

## 7. Cost Robustness

Path:

```text
results_final/phase19_final_frozen_v1/robustness/cost_sensitivity.csv
```

| Cost | Sharpe | Annual return | MDD | Triple |
|---:|---:|---:|---:|---|
| 0 bps | 1.233212 | 12.7565% | -8.9635% | True |
| 5 bps | 1.215045 | 12.5766% | -9.0100% | True |
| 10 bps | 1.156376 | 12.0831% | -9.0565% | True |
| 20 bps | 1.113394 | 11.6367% | -9.1493% | True |
| 50 bps | 0.946396 | 9.9926% | -9.4277% | False |

Interpretation:

The frozen model is robust through 20 bps but not through 50 bps. The 50 bps result should be reported as a conservative stress failure, not tuned away.

## 8. Bootstrap Robustness

Path:

```text
results_final/phase19_final_frozen_v1/robustness/bootstrap_metrics.csv
```

The robustness run used 2000 bootstrap samples and block sizes of 3, 6, and 12 months.

Selected results:

| Block | Sharpe 95% CI | Return 95% CI | MDD 95% CI | Triple success |
|---:|---:|---:|---:|---:|
| 3 months | [0.5698, 1.8424] | [6.1142%, 17.9028%] | [-22.3686%, -7.6777%] | 25.35% |
| 6 months | [0.6678, 1.7169] | [7.1748%, 17.3054%] | [-17.2613%, -7.6988%] | 37.40% |
| 12 months | [0.7522, 1.6466] | [7.8652%, 16.5207%] | [-14.4936%, -7.6988%] | 54.35% |

Interpretation:

The sample path passes the triple objective, but bootstrap resamples show material uncertainty. This supports a careful thesis claim rather than an overconfident alpha claim.

## 9. Remaining Thesis Caveats

1. The final frozen candidate was selected after structural same-OOS search.
2. The result is reproducible, but not an unbiased final estimate without further untouched holdout validation.
3. The final performance depends materially on the execution-aware overlay, especially expert routing and stop/reentry logic.
4. Factor alpha was previously positive but not statistically significant under HAC errors.
5. Daily stop-loss execution assumptions should be described explicitly.

## 10. Thesis-Safe Claim

This implementation supports the following claim:

```text
PHASE19_FINAL_FROZEN_V1 is a reproducible, single-config decision-aware tail-risk allocation system that combines neural Black-Litterman view generation, CVaR allocation, PIT HMM regime information, and execution-aware overlays. It reproduces the selected structural-v2 result exactly over 2016-2025 and remains robust through a 20 bps transaction-cost stress. Because the candidate was selected through same-OOS structural search and bootstrap uncertainty remains material, the result should be framed as evidence for target-aware allocation design rather than as a statistically definitive standalone alpha discovery.
```

