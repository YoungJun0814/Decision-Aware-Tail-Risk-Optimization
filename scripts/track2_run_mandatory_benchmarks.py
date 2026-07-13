"""Run the A0-A6 mandatory panel on the immutable main retrospective snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.track2.artifacts import build_snapshot_manifest, sha256_file, verify_snapshot_manifest
from src.track2.benchmarks import CommonConstraintSet, run_mandatory_panel
from src.track2.execution import ResearchLinearCost
from src.track2.metrics import summarize_metrics


DEFAULT_CONFIG = ROOT / "configs" / "track2" / "solo_v1_preregistration.yaml"
DEFAULT_MAIN = ROOT / "data" / "track2" / "main" / "main_13_v1"
DEFAULT_RF = ROOT / "data" / "track2" / "rf" / "ken_french_monthly_v1"
DEFAULT_OUTPUT = (
    ROOT / "results_track2" / "solo_v1" / "benchmarks" / "development_rho1"
)


def _constraints_from_config(config: dict[str, object]) -> CommonConstraintSet:
    assets = config["mandate"]["main_universe"]["assets"]
    asset_order = tuple(item["ticker"] for item in assets)
    groups: dict[str, list[str]] = {}
    for item in assets:
        groups.setdefault(item["group"], []).append(item["ticker"])
    constraint_config = config["mandate"]["constraints"]
    return CommonConstraintSet(
        assets=asset_order,
        cash_asset=next(item["ticker"] for item in assets if item["group"] == "cash"),
        default_non_cash_asset_cap=float(constraint_config["non_cash_asset_cap"]),
        cash_asset_cap=float(constraint_config["normal_cash_asset_cap"]),
        group_assets=groups,
        group_caps={
            group: float(cap) for group, cap in constraint_config["group_caps"].items()
        },
    )


def _long_weights(panel, attribute: str, value_name: str) -> pd.DataFrame:
    frames = []
    for method_id, path in panel.methods.items():
        frame = getattr(path, attribute).copy()
        frame.index.name = "Period"
        long = frame.stack().rename(value_name).reset_index()
        long.columns = ["Period", "asset", value_name]
        long.insert(1, "method_id", method_id)
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def run(
    *,
    config_path: Path,
    main_snapshot_dir: Path,
    rf_snapshot_dir: Path,
    output_dir: Path,
    evaluation_start: str,
    evaluation_end: str,
    rho: float,
    cost_bps: float,
    overwrite: bool,
) -> dict[str, object]:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    constraints = _constraints_from_config(config)

    returns = pd.read_csv(
        main_snapshot_dir / "fill_to_next_fill_total_returns.csv",
        index_col="Period",
    )
    returns.index = pd.PeriodIndex(returns.index, freq="M", name="Period")
    returns = returns.reindex(columns=constraints.assets)
    rf = pd.read_csv(rf_snapshot_dir / "academic_rf_aligned.csv", index_col="Period")
    rf.index = pd.PeriodIndex(rf.index, freq="M", name="Period")

    panel = run_mandatory_panel(
        returns,
        constraints,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        rho_by_method={method_id: rho for method_id in ["A0_common", "A1", "A2", "A3", "A4", "A5", "A6"]},
        minimum_causal_months=int(config["data_contract"]["eligibility"]["minimum_causal_months"]),
        turnover_cap=float(config["mandate"]["constraints"]["monthly_one_way_turnover_cap"]),
        cost_model=ResearchLinearCost(cost_bps),
    )
    aligned_rf = rf.loc[panel.net_returns.index, "RF"]

    metric_rows = []
    diagnostic_frames = []
    residual_frames = []
    trace_frames = []
    for method_id, path in panel.methods.items():
        summary = summarize_metrics(
            path.evaluation.net_returns,
            aligned_rf,
            gamma=float(config["primary_estimand"]["gamma"]),
        )
        metric_rows.append(
            {
                "method_id": method_id,
                **summary.__dict__,
                "average_one_way_turnover": float(path.evaluation.trace["one_way_turnover"].mean()),
                "total_cost_fraction_of_initial_nav": float(path.evaluation.trace["cost_amount"].sum()),
                "maximum_weight": float(path.targets.max(axis=1).max()),
                "minimum_weight": float(path.targets.min(axis=1).min()),
            }
        )
        diagnostics = path.target_diagnostics.copy().reset_index(names="Period")
        diagnostics.insert(1, "method_id_panel", method_id)
        diagnostic_frames.append(diagnostics)
        residuals = path.evaluation.constraint_residuals.copy().reset_index(names="Period")
        residuals.insert(1, "method_id", method_id)
        residual_frames.append(residuals)
        trace = path.evaluation.trace.copy().reset_index(names="Period")
        trace.insert(1, "method_id", method_id)
        trace_frames.append(trace)

    metrics = pd.DataFrame(metric_rows).set_index("method_id").sort_values(
        "annual_crra_ce",
        ascending=False,
    )
    returns_path = output_dir / "net_returns.csv"
    metrics_path = output_dir / "metrics.csv"
    weights_path = output_dir / "weights.csv"
    raw_weights_path = output_dir / "raw_weights.csv"
    pretrade_path = output_dir / "pre_trade_weights.csv"
    diagnostics_path = output_dir / "target_diagnostics.csv"
    residuals_path = output_dir / "constraint_residuals.csv"
    trace_path = output_dir / "evaluation_trace.csv"
    panel.net_returns.to_timestamp("M").to_csv(returns_path, index_label="Date")
    metrics.to_csv(metrics_path, index=True, float_format="%.17g")
    _long_weights(panel, "targets", "weight").to_csv(weights_path, index=False)
    _long_weights(panel, "raw_targets", "raw_weight").to_csv(raw_weights_path, index=False)
    _long_weights(panel, "pre_trade_weights", "pre_trade_weight").to_csv(
        pretrade_path,
        index=False,
    )
    pd.concat(diagnostic_frames, ignore_index=True).to_csv(diagnostics_path, index=False)
    pd.concat(residual_frames, ignore_index=True).to_csv(residuals_path, index=False)
    pd.concat(trace_frames, ignore_index=True).to_csv(trace_path, index=False)

    retrieved_at = pd.Timestamp.now(tz="UTC").isoformat()
    manifest = build_snapshot_manifest(
        [
            returns_path,
            metrics_path,
            weights_path,
            raw_weights_path,
            pretrade_path,
            diagnostics_path,
            residuals_path,
            trace_path,
        ],
        root=output_dir,
        provider="Track 2 mandatory benchmark engine",
        provider_version="solo_v1.0.1",
        query={
            "evaluation_start": evaluation_start,
            "evaluation_end": evaluation_end,
            "rho": rho,
            "cost_bps": cost_bps,
            "turnover_cap": config["mandate"]["constraints"]["monthly_one_way_turnover_cap"],
        },
        retrieved_at=retrieved_at,
    )
    manifest.update(
        {
            "status": "development_diagnostic_not_locked",
            "official_superiority_claim": False,
            "rho_selected_by_inner_wfv": False,
            "methods": list(panel.methods),
            "config_sha256": sha256_file(config_path),
            "main_snapshot_manifest_sha256": sha256_file(main_snapshot_dir / "manifest.json"),
            "rf_snapshot_manifest_sha256": sha256_file(rf_snapshot_dir / "manifest.json"),
            "rows": len(panel.net_returns),
        }
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verify_snapshot_manifest(manifest, root=output_dir)
    return {"manifest": manifest, "metrics": metrics.reset_index().to_dict(orient="records")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--main-snapshot-dir", type=Path, default=DEFAULT_MAIN)
    parser.add_argument("--rf-snapshot-dir", type=Path, default=DEFAULT_RF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evaluation-start", default="2016-07")
    parser.add_argument("--evaluation-end", default="2025-12")
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run(
        config_path=args.config.resolve(),
        main_snapshot_dir=args.main_snapshot_dir.resolve(),
        rf_snapshot_dir=args.rf_snapshot_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        evaluation_start=args.evaluation_start,
        evaluation_end=args.evaluation_end,
        rho=args.rho,
        cost_bps=args.cost_bps,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
