"""Validate frozen Phase 19 evaluation outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

from final_freeze_utils import write_json


METRIC_TOLERANCES = {
    "annual_return": 5e-6,
    "annual_vol": 5e-6,
    "sharpe": 5e-5,
    "mdd": 5e-6,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate frozen Phase 19 outputs.")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-source-metrics", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(path)
    return data


def read_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(path)
    return data


def read_returns(path: Path) -> pd.Series:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if frame.shape[1] != 1:
        raise ValueError(f"Expected one return column in {path}, got {frame.columns.tolist()}")
    return frame.iloc[:, 0].astype(float).sort_index().rename("return")


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def calculate_metrics(returns: pd.Series) -> Dict[str, Any]:
    clean = returns.dropna().sort_index().astype(float)
    ann_ret = float(clean.mean() * 12.0) if len(clean) else 0.0
    ann_vol = float(clean.std(ddof=1) * math.sqrt(12.0)) if len(clean) > 1 else 0.0
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
    wealth = (1.0 + clean).cumprod()
    peak = wealth.cummax()
    mdd = float(((wealth - peak) / peak).min()) if len(wealth) else 0.0
    return {
        "months": int(len(clean)),
        "annual_return": ann_ret,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "positive_month_rate": float((clean > 0.0).mean()) if len(clean) else float("nan"),
        "triple": bool(sharpe >= 1.0 and ann_ret >= 0.10 and mdd >= -0.10),
    }


def add_issue(items: List[Dict[str, str]], code: str, message: str) -> None:
    items.append({"code": code, "message": message})


def validate(result_dir: Path, config_path: Path, compare_expected: bool) -> Dict[str, Any]:
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []

    config = read_config(config_path)
    returns_path = result_dir / "returns.csv"
    weights_path = result_dir / "weights.csv"
    diagnostics_path = result_dir / "diagnostics.csv"
    metrics_path = result_dir / "metrics.json"
    manifest_path = result_dir / "manifest.json"

    for path in [returns_path, weights_path, diagnostics_path, metrics_path, manifest_path]:
        if not path.exists():
            add_issue(errors, "missing_file", f"Missing required file: {path}")

    if errors:
        report = {"status": "FAIL", "errors": errors, "warnings": warnings}
        write_json(result_dir / "validation_report.json", report)
        return report

    returns = read_returns(returns_path)
    weights = read_frame(weights_path)
    diagnostics = read_frame(diagnostics_path)
    metrics = read_json(metrics_path)
    manifest = read_json(manifest_path)

    if returns.index.has_duplicates:
        add_issue(errors, "duplicate_return_dates", "returns.csv contains duplicate dates.")
    if not returns.index.is_monotonic_increasing:
        add_issue(errors, "unsorted_return_dates", "returns.csv dates are not sorted.")
    if returns.isna().any():
        add_issue(errors, "nan_returns", "returns.csv contains NaN values.")
    if not pd.Series(returns.to_numpy()).map(math.isfinite).all():
        add_issue(errors, "nonfinite_returns", "returns.csv contains non-finite values.")
    if (returns.abs() > 0.50).any():
        add_issue(warnings, "large_monthly_return", "At least one monthly return exceeds 50% in absolute value.")

    expected_periods = pd.period_range(returns.index.min(), returns.index.max(), freq="M")
    if len(expected_periods) != len(returns):
        add_issue(warnings, "monthly_gap_check", "Return count differs from contiguous monthly period count.")

    if len(weights) != len(returns):
        add_issue(errors, "weights_length_mismatch", "weights.csv row count does not match returns.csv.")
    if weights.isna().any().any():
        add_issue(errors, "nan_weights", "weights.csv contains NaN values.")
    numeric_weights = weights.apply(pd.to_numeric, errors="coerce")
    if numeric_weights.isna().any().any():
        add_issue(errors, "non_numeric_weights", "weights.csv contains non-numeric values.")
    else:
        min_weight = float(numeric_weights.min().min())
        max_sum_dev = float((numeric_weights.sum(axis=1) - 1.0).abs().max())
        if min_weight < -1e-8:
            add_issue(errors, "long_only_violation", f"Minimum weight is {min_weight:.12f}.")
        if max_sum_dev > 1e-6:
            add_issue(errors, "weight_sum_violation", f"Max weight sum deviation is {max_sum_dev:.12f}.")

    required_diag_cols = [
        "soft_triggered",
        "hard_triggered",
        "entry_turnover_cost",
        "intramonth_turnover_cost",
        "total_turnover_cost",
        "gross_exposure",
    ]
    missing_diag = [col for col in required_diag_cols if col not in diagnostics.columns]
    if missing_diag:
        add_issue(errors, "missing_diagnostics_columns", f"Missing diagnostics columns: {missing_diag}")

    recomputed = calculate_metrics(returns)
    metric_diffs: Dict[str, float] = {}
    metric_key_map = {"annual_return": "annual_return", "annual_vol": "annual_vol", "sharpe": "sharpe", "mdd": "mdd"}
    for out_key, calc_key in metric_key_map.items():
        diff = abs(float(metrics[out_key]) - float(recomputed[calc_key]))
        metric_diffs[out_key] = diff
        if diff > METRIC_TOLERANCES[out_key]:
            add_issue(errors, "metric_mismatch", f"{out_key} diff {diff:.12f} exceeds tolerance.")
    if bool(metrics.get("triple")) != bool(recomputed["triple"]):
        add_issue(errors, "triple_mismatch", "metrics.json triple does not match recomputed triple.")

    if compare_expected:
        expected = config.get("expected_full_sample_metrics") or {}
        expected_map = {
            "annual_return": "annual_return",
            "annual_vol": "annual_vol",
            "sharpe": "sharpe",
            "mdd": "mdd",
        }
        expected_diffs = {}
        for key, expected_key in expected_map.items():
            if expected_key in expected:
                diff = abs(float(metrics[key]) - float(expected[expected_key]))
                expected_diffs[key] = diff
                if diff > {"annual_return": 5e-4, "annual_vol": 5e-4, "sharpe": 5e-3, "mdd": 5e-4}[key]:
                    add_issue(errors, "source_metric_mismatch", f"{key} differs from source by {diff:.12f}.")
    else:
        expected_diffs = {}

    regime = config.get("regime") or {}
    if regime.get("decision_lag") != "t_minus_1_for_month_t":
        add_issue(warnings, "regime_lag_missing", "Config regime decision_lag is not t_minus_1_for_month_t.")
    if not manifest.get("pit_manifest_path"):
        add_issue(warnings, "pit_manifest_missing", "Output manifest does not reference a PIT manifest.")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "warnings": warnings,
        "result_dir": str(result_dir),
        "config": str(config_path),
        "metrics": metrics,
        "recomputed_metrics": recomputed,
        "metric_diffs": metric_diffs,
        "expected_source_metric_diffs": expected_diffs,
    }
    write_json(result_dir / "validation_report.json", report)
    return report


def main() -> None:
    args = parse_args()
    report = validate(args.result_dir.resolve(), args.config.resolve(), args.expected_source_metrics)
    print(f"[{report['status']}] Wrote {args.result_dir / 'validation_report.json'}")
    if report["errors"]:
        for item in report["errors"]:
            print(f"ERROR {item['code']}: {item['message']}")
        raise SystemExit(1)
    for item in report["warnings"]:
        print(f"WARNING {item['code']}: {item['message']}")


if __name__ == "__main__":
    main()

