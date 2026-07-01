"""Evaluate one frozen Phase 19 config without structural search or ranking."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

import pandas as pd
import yaml

from final_freeze_utils import (
    ROOT,
    collect_git_state,
    collect_python_env,
    sha256_file,
    write_json,
)


PHASE18_OVERLAY_PATH = ROOT / "scripts" / "run_phase18_nonleveraged_v2_benchmark.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a single frozen Phase 19 config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--trade-cost-bps", type=float, default=None)
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--refresh-regime", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Config did not parse to an object: {path}")
    return data


def load_phase18_overlay_module(config: Dict[str, Any]):
    upstream_dir = config.get("upstream_dir")
    if upstream_dir:
        upstream_path = Path(upstream_dir)
        if not upstream_path.is_absolute():
            upstream_path = ROOT / upstream_path
        os.environ["PHASE17_STEP1_DIR"] = str(upstream_path.resolve())

    spec = importlib.util.spec_from_file_location("phase18_nonleveraged_v2_frozen", PHASE18_OVERLAY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {PHASE18_OVERLAY_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("phase18_nonleveraged_v2_frozen", module)
    spec.loader.exec_module(module)
    return module


def resolve_period(config: Dict[str, Any], start: str | None, end: str | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    period = config.get("period") or {}
    start_value = start or period.get("start")
    end_value = end or period.get("end")
    if not start_value or not end_value:
        raise ValueError("Evaluation start/end must be provided by CLI or config.")
    return pd.Timestamp(start_value), pd.Timestamp(end_value)


def select_months(month_ends: Iterable[pd.Timestamp], start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(list(month_ends))).sort_values()
    selected = idx[(idx >= start) & (idx <= end)]
    if selected.empty:
        raise ValueError(f"No available months in requested period {start.date()} to {end.date()}.")
    return selected


def resolve_warmup_start(config: Dict[str, Any], report_start: pd.Timestamp) -> pd.Timestamp:
    """Use the frozen full-period start to preserve stateful overlay history."""
    period = config.get("period") or {}
    configured_start = pd.Timestamp(period.get("start", report_start))
    return min(configured_start, report_start)


def metrics_from_returns(mod: Any, returns: pd.Series, label: str, trade_cost_bps: float) -> Dict[str, Any]:
    metrics = mod.summarize_returns(returns)
    return {
        "label": label,
        "start": str(returns.index.min().date()),
        "end": str(returns.index.max().date()),
        "months": int(metrics["months"]),
        "annual_return": float(metrics["return"]),
        "return": float(metrics["return"]),
        "annual_vol": float(metrics["vol"]),
        "vol": float(metrics["vol"]),
        "sharpe": float(metrics["sharpe"]),
        "mdd": float(metrics["mdd"]),
        "calmar": float(metrics["calmar"]),
        "positive_month_rate": float(metrics["positive_month_rate"]),
        "triple": bool(metrics["triple"]),
        "trade_cost_bps": float(trade_cost_bps),
    }


def evaluate(config: Dict[str, Any], config_path: Path, out_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    mod = load_phase18_overlay_module(config)
    if args.daily_returns_path is not None:
        mod.psa.DAILY_RETURNS_CACHE_PATH = args.daily_returns_path.resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mod.psa.build_context(out_dir, args.refresh_data, args.refresh_regime)
    start, end = resolve_period(config, args.start, args.end)
    warmup_start = resolve_warmup_start(config, start)
    simulation_months = select_months(ctx.month_ends, warmup_start, end)
    report_months = select_months(ctx.month_ends, start, end)
    overlay = config["overlay_config"]
    label = config.get("name", "PHASE19_FINAL_FROZEN")
    trade_cost_bps = float(args.trade_cost_bps if args.trade_cost_bps is not None else config.get("trade_cost_bps", 10.0))

    returns, weights, diagnostics = mod.simulate_overlay_v2_strategy(
        ctx=ctx,
        label=label,
        regime=ctx.pit_regime,
        mix_cfg=overlay["mix"],
        sleeve_cfg=overlay["sleeve"],
        tilt_cfg=overlay.get("tilt"),
        srb_cfg=overlay.get("srb"),
        s1_cfg=overlay.get("s1"),
        expert_cfg=overlay.get("expert"),
        s3_cfg=overlay.get("s3"),
        s7_cfg=overlay.get("s7"),
        stop_cfg=overlay.get("stop"),
        brake_cfg=overlay.get("brake"),
        meta_cfg=overlay.get("meta"),
        allocator_cfg=overlay.get("allocator"),
        hier_cfg=overlay.get("hier"),
        policy_cfg=overlay.get("policy"),
        growth_floor_cfg=overlay.get("growth_floor"),
        rebalance_cfg=overlay.get("rebalance"),
        trade_cost_bps=trade_cost_bps,
        month_index=simulation_months,
    )

    returns = returns.loc[report_months]
    weights = weights.loc[report_months]
    diagnostics = diagnostics.loc[report_months]

    returns.to_csv(out_dir / "returns.csv", index_label="Date")
    weights.to_csv(out_dir / "weights.csv", index_label="Date")
    diagnostics.to_csv(out_dir / "diagnostics.csv", index_label="Date")
    shutil.copy2(config_path, out_dir / config_path.name)

    metrics = metrics_from_returns(mod, returns, label, trade_cost_bps)
    write_json(out_dir / "metrics.json", metrics)

    source_dir = config.get("source_result_dir")
    source_path = ROOT / source_dir if isinstance(source_dir, str) and not Path(source_dir).is_absolute() else Path(source_dir)
    pit_manifest = source_path / "upstream_snapshot" / "pit_shift_manifest.json"

    manifest = {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "out_dir": str(out_dir),
        "period": {"start": str(start.date()), "end": str(end.date())},
        "state_warmup_start": str(warmup_start.date()),
        "months_simulated": int(len(simulation_months)),
        "months_requested": int(len(report_months)),
        "trade_cost_bps": trade_cost_bps,
        "daily_returns_path": str(args.daily_returns_path.resolve()) if args.daily_returns_path else None,
        "pit_manifest_path": str(pit_manifest) if pit_manifest.exists() else None,
        "pit_manifest_sha256": sha256_file(pit_manifest) if pit_manifest.exists() else None,
        "git": collect_git_state(ROOT),
        "python_env": collect_python_env(),
    }
    write_json(out_dir / "manifest.json", manifest)
    return metrics


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_yaml(config_path)
    metrics = evaluate(config, config_path, args.out_dir.resolve(), args)
    print(
        "[OK] "
        f"{metrics['label']} {metrics['start']}..{metrics['end']} "
        f"months={metrics['months']} sharpe={metrics['sharpe']:.6f} "
        f"return={metrics['annual_return']:.6f} mdd={metrics['mdd']:.6f} "
        f"triple={metrics['triple']}"
    )


if __name__ == "__main__":
    main()
