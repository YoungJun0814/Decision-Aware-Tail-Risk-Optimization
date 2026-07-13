"""Validate the first Track 2 mandatory benchmark diagnostic end to end."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.track2.artifacts import verify_snapshot_manifest
from src.track2.evaluator import PortfolioConstraints
from src.track2.metrics import summarize_metrics
from track2_validate_s1 import (
    DEFAULT_CONFIG,
    DEFAULT_LEGACY_AUDIT,
    DEFAULT_MAIN,
    DEFAULT_RF,
    validate_s1,
)


DEFAULT_RESULTS = (
    ROOT / "results_track2" / "solo_v1" / "benchmarks" / "development_rho1"
)
EXPECTED_METHODS = {"A0_common", "A1", "A2", "A3", "A4", "A5", "A6"}


def _portfolio_constraints(config: dict[str, object]) -> PortfolioConstraints:
    assets = config["mandate"]["main_universe"]["assets"]
    groups: dict[str, list[str]] = {}
    for item in assets:
        groups.setdefault(item["group"], []).append(item["ticker"])
    contract = config["mandate"]["constraints"]
    return PortfolioConstraints(
        default_non_cash_asset_cap=float(contract["non_cash_asset_cap"]),
        cash_asset=next(item["ticker"] for item in assets if item["group"] == "cash"),
        cash_asset_cap=float(contract["normal_cash_asset_cap"]),
        group_assets=groups,
        group_caps={group: float(cap) for group, cap in contract["group_caps"].items()},
        tolerance=1.0e-7,
    )


def validate_s2(results_dir: Path) -> dict[str, object]:
    s1 = validate_s1(
        config_path=DEFAULT_CONFIG,
        main_snapshot_dir=DEFAULT_MAIN,
        rf_snapshot_dir=DEFAULT_RF,
        legacy_audit_path=DEFAULT_LEGACY_AUDIT,
    )
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads((results_dir / "manifest.json").read_text(encoding="utf-8"))
    verify_snapshot_manifest(manifest, root=results_dir)
    if manifest["status"] != "development_diagnostic_not_locked":
        raise ValueError("Unexpected benchmark evidence status.")
    if manifest["official_superiority_claim"] or manifest["rho_selected_by_inner_wfv"]:
        raise ValueError("Development rho=1 diagnostic is mislabeled as official evidence.")
    if set(manifest["methods"]) != EXPECTED_METHODS:
        raise ValueError("Mandatory benchmark panel is incomplete.")

    returns = pd.read_csv(results_dir / "net_returns.csv", index_col="Date", parse_dates=True)
    if set(returns.columns) != EXPECTED_METHODS or returns.shape != (114, 7):
        raise ValueError(f"Unexpected benchmark return shape: {returns.shape}")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Benchmark net returns contain non-finite values.")
    return_periods = returns.index.to_period("M")

    metrics = pd.read_csv(results_dir / "metrics.csv", index_col="method_id")
    if set(metrics.index) != EXPECTED_METHODS:
        raise ValueError("Metric table is missing mandatory methods.")
    rf = pd.read_csv(DEFAULT_RF / "academic_rf_aligned.csv", index_col="Period")
    aligned_rf = pd.Series(
        rf.loc[return_periods.astype(str), "RF"].to_numpy(dtype=float),
        index=returns.index,
        name="RF",
    )
    metric_fields = {
        "annual_return": "annual_return",
        "annual_volatility": "annual_volatility",
        "academic_rf_excess_sharpe": "academic_rf_excess_sharpe",
        "maximum_drawdown": "maximum_drawdown",
        "expected_shortfall_95": "expected_shortfall_95",
        "cdar_95": "cdar_95",
        "annual_crra_ce": "annual_crra_ce",
    }
    maximum_metric_error = 0.0
    for method_id in sorted(EXPECTED_METHODS):
        summary = summarize_metrics(
            returns[method_id],
            aligned_rf,
            gamma=float(config["primary_estimand"]["gamma"]),
        )
        for csv_field, summary_field in metric_fields.items():
            error = abs(float(metrics.loc[method_id, csv_field]) - float(getattr(summary, summary_field)))
            maximum_metric_error = max(maximum_metric_error, error)
    if maximum_metric_error > 1.0e-12:
        raise ValueError(f"Benchmark metric recomputation mismatch: {maximum_metric_error:.12g}")

    weights_long = pd.read_csv(results_dir / "weights.csv")
    constraints = _portfolio_constraints(config)
    validated_weight_rows = 0
    for (period, method_id), group in weights_long.groupby(["Period", "method_id"], sort=False):
        weights = group.set_index("asset")["weight"]
        constraints.validate(weights)
        validated_weight_rows += 1
    if validated_weight_rows != 114 * 7:
        raise ValueError("Weight table does not contain every method-period pair.")

    residuals = pd.read_csv(results_dir / "constraint_residuals.csv")
    residual_columns = [
        "budget_abs",
        "weight_lower_violation",
        "asset_cap_violation",
        "group_cap_violation",
    ]
    maximum_constraint_residual = float(
        np.abs(residuals[residual_columns].to_numpy(dtype=float)).max()
    )
    if maximum_constraint_residual > 1.0e-7:
        raise ValueError(f"Constraint residual too large: {maximum_constraint_residual:.12g}")

    trace = pd.read_csv(results_dir / "evaluation_trace.csv")
    if len(trace) != 114 * 7 or set(trace["method_id"]) != EXPECTED_METHODS:
        raise ValueError("Evaluation trace is incomplete.")
    maximum_self_financing_residual = float(
        np.abs(trace["self_financing_residual"].to_numpy(dtype=float)).max()
    )
    if maximum_self_financing_residual > 1.0e-9:
        raise ValueError(
            f"Self-financing residual too large: {maximum_self_financing_residual:.12g}"
        )
    diagnostics = pd.read_csv(results_dir / "target_diagnostics.csv")
    for method_id, group in diagnostics.groupby("method_id_panel"):
        later = group.loc[~group["initial_deployment"].astype(bool), "one_way_turnover"]
        if (later > 0.30 + 1.0e-7).any():
            raise ValueError(f"Turnover cap violation for {method_id}.")

    ce_ranking = metrics["annual_crra_ce"].sort_values(ascending=False)
    return {
        "status": "PASS",
        "s1_status": s1["status"],
        "evidence_status": manifest["status"],
        "rows": len(returns),
        "methods": sorted(EXPECTED_METHODS),
        "validated_weight_rows": validated_weight_rows,
        "maximum_metric_error": maximum_metric_error,
        "maximum_constraint_residual": maximum_constraint_residual,
        "maximum_self_financing_residual": maximum_self_financing_residual,
        "net_ce_ranking": [
            {"method_id": method_id, "annual_crra_ce": float(value)}
            for method_id, value in ce_ranking.items()
        ],
        "external_returns_accessed": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = validate_s2(args.results_dir.resolve())
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
