"""Run robustness checks for the frozen Phase 19 config."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import yaml

from evaluate_phase19_frozen import evaluate
from validate_phase19_frozen_outputs import calculate_metrics, validate


DEFAULT_CONFIG = Path("configs/final/phase19_final_frozen_v1.yaml")
DEFAULT_OUT_DIR = Path("results_final/phase19_final_frozen_v1/robustness")


def parse_float_grid(text: str) -> List[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Grid must contain at least one value.")
    return values


def parse_int_grid(text: str) -> List[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Grid must contain at least one value.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen Phase 19 robustness checks.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--start", type=str, default="2016-07-31")
    parser.add_argument("--end", type=str, default="2025-12-31")
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    parser.add_argument("--cost-grid", type=parse_float_grid, default=parse_float_grid("0,5,10,20,50"))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--block-sizes", type=parse_int_grid, default=parse_int_grid("3,6,12"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cost", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(path)
    return data


def cost_label(cost_bps: float) -> str:
    if float(cost_bps).is_integer():
        return f"cost_{int(cost_bps)}bps"
    return f"cost_{str(cost_bps).replace('.', 'p')}bps"


def run_cost_sensitivity(args: argparse.Namespace, config: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for cost_bps in args.cost_grid:
        result_dir = args.out_dir / cost_label(cost_bps)
        eval_args = SimpleNamespace(
            start=args.start,
            end=args.end,
            trade_cost_bps=float(cost_bps),
            daily_returns_path=args.daily_returns_path,
            refresh_data=False,
            refresh_regime=False,
        )
        metrics = evaluate(config, args.config.resolve(), result_dir.resolve(), eval_args)
        validate(result_dir.resolve(), args.config.resolve(), compare_expected=False)
        rows.append(
            {
                "trade_cost_bps": float(cost_bps),
                "months": int(metrics["months"]),
                "sharpe": float(metrics["sharpe"]),
                "annual_return": float(metrics["annual_return"]),
                "annual_vol": float(metrics["annual_vol"]),
                "mdd": float(metrics["mdd"]),
                "positive_month_rate": float(metrics["positive_month_rate"]),
                "triple": bool(metrics["triple"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "cost_sensitivity.csv", index=False)
    return frame


def circular_block_indices(length: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    if length <= 0:
        return np.array([], dtype=int)
    if block_size <= 1:
        return rng.integers(0, length, size=length)
    starts = rng.integers(0, length, size=int(math.ceil(length / block_size)))
    indices: List[int] = []
    for start in starts:
        indices.extend(((start + np.arange(block_size)) % length).tolist())
    return np.asarray(indices[:length], dtype=int)


def summarize_bootstrap(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    return {
        "bootstrap_mean": float(np.nanmean(arr)),
        "ci_lower_95": float(np.nanpercentile(arr, 2.5)),
        "ci_upper_95": float(np.nanpercentile(arr, 97.5)),
    }


def run_bootstrap(args: argparse.Namespace) -> pd.DataFrame:
    returns_path = args.out_dir / cost_label(10.0) / "returns.csv"
    if not returns_path.exists():
        returns_path = Path("results_final/phase19_final_frozen_v1/reproduction_full_2016_2025/returns.csv")
    frame = pd.read_csv(returns_path, index_col=0, parse_dates=True)
    returns = frame.iloc[:, 0].astype(float).dropna()
    sample = calculate_metrics(returns)
    arr = returns.to_numpy(dtype=float)
    rng = np.random.default_rng(args.seed)
    rows: List[Dict[str, Any]] = []

    for block_size in args.block_sizes:
        metric_samples: Dict[str, List[float]] = {
            "sharpe": [],
            "annual_return": [],
            "annual_vol": [],
            "mdd": [],
            "positive_month_rate": [],
            "triple_success_rate": [],
        }
        for _ in range(args.bootstrap_samples):
            idx = circular_block_indices(len(arr), block_size, rng)
            boot = pd.Series(arr[idx])
            metrics = calculate_metrics(boot)
            metric_samples["sharpe"].append(metrics["sharpe"])
            metric_samples["annual_return"].append(metrics["annual_return"])
            metric_samples["annual_vol"].append(metrics["annual_vol"])
            metric_samples["mdd"].append(metrics["mdd"])
            metric_samples["positive_month_rate"].append(metrics["positive_month_rate"])
            metric_samples["triple_success_rate"].append(float(metrics["triple"]))

        for metric, values in metric_samples.items():
            row = {
                "metric": metric,
                "sample_value": float(sample["triple"]) if metric == "triple_success_rate" else float(sample[metric]),
                "bootstrap_samples": int(args.bootstrap_samples),
                "block_size_months": int(block_size),
            }
            row.update(summarize_bootstrap(values))
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "bootstrap_metrics.csv", index=False)
    return out


def main() -> None:
    args = parse_args()
    args.config = args.config.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.daily_returns_path is not None:
        args.daily_returns_path = args.daily_returns_path.resolve()
    config = load_yaml(args.config)

    if not args.skip_cost:
        cost_df = run_cost_sensitivity(args, config)
        print(f"[OK] Wrote cost sensitivity rows={len(cost_df)}")
    if not args.skip_bootstrap:
        bootstrap_df = run_bootstrap(args)
        print(f"[OK] Wrote bootstrap rows={len(bootstrap_df)}")


if __name__ == "__main__":
    main()

