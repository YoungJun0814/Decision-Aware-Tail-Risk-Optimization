"""Independent CSV-level verification for the Phase 19 candidate.

This script intentionally does not import the overlay/search implementation.
It reads saved trace CSVs and recomputes portfolio metrics from first
principles, then writes a compact Markdown/JSON verification report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_DIR = ROOT / "results_runpod" / "phase19_cashgate_micro_audit_v1"
DEFAULT_TRACE_DIR = DEFAULT_AUDIT_DIR / "traces" / "01_phase19_seed"
DEFAULT_OUT_DIR = DEFAULT_AUDIT_DIR / "independent_verification"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Phase 19 candidate metrics from saved CSV traces.")
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-sharpe", type=float, default=1.0)
    parser.add_argument("--target-return", type=float, default=0.10)
    parser.add_argument("--target-mdd", type=float, default=-0.10)
    parser.add_argument("--tol", type=float, default=1e-10)
    return parser.parse_args()


def read_returns(path: Path) -> pd.Series:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.empty:
        raise ValueError(f"Return file is empty: {path}")
    column = "return" if "return" in df.columns else df.columns[0]
    returns = pd.to_numeric(df[column], errors="raise").sort_index()
    if returns.isna().any():
        raise ValueError(f"Return file contains NaN values: {path}")
    return returns


def read_optional_csv(path: Path, index_col: Optional[int] = None) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=index_col)


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def longest_drawdown_months(returns: pd.Series) -> int:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    longest = 0
    current = 0
    for value in drawdown:
        if value < -1e-12:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def annualized_metrics(returns: pd.Series) -> Dict[str, Any]:
    months = len(returns)
    annual_return = float(returns.mean() * 12.0)
    annual_vol = float(returns.std(ddof=1) * np.sqrt(12.0))
    sharpe = float(annual_return / annual_vol) if annual_vol > 0 else float("nan")
    cagr = float((1.0 + returns).prod() ** (12.0 / months) - 1.0)
    downside = returns[returns < 0.0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(12.0)) if len(downside) > 1 else float("nan")
    sortino = float(annual_return / downside_vol) if downside_vol and downside_vol > 0 else float("nan")
    return {
        "months": int(months),
        "start": returns.index.min().date().isoformat(),
        "end": returns.index.max().date().isoformat(),
        "annual_return_arithmetic": annual_return,
        "cagr_geometric": cagr,
        "annual_vol": annual_vol,
        "sharpe_arithmetic": sharpe,
        "sortino_arithmetic": sortino,
        "mdd": max_drawdown(returns),
        "longest_drawdown_months": longest_drawdown_months(returns),
        "positive_month_rate": float((returns > 0.0).mean()),
        "best_month": float(returns.max()),
        "worst_month": float(returns.min()),
    }


def target_pass(metrics: Dict[str, Any], target_sharpe: float, target_return: float, target_mdd: float) -> bool:
    return (
        metrics["sharpe_arithmetic"] >= target_sharpe
        and metrics["annual_return_arithmetic"] >= target_return
        and metrics["mdd"] >= target_mdd
    )


def compare_meta(metrics: Dict[str, Any], meta_path: Path, tol: float) -> Dict[str, Any]:
    if not meta_path.exists():
        return {"available": False}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    comparisons = {
        "sharpe": ("sharpe_arithmetic", meta.get("sharpe")),
        "return": ("annual_return_arithmetic", meta.get("return")),
        "vol": ("annual_vol", meta.get("vol")),
        "mdd": ("mdd", meta.get("mdd")),
    }
    output: Dict[str, Any] = {"available": True, "fields": {}}
    for name, (metric_key, expected) in comparisons.items():
        observed = metrics.get(metric_key)
        if expected is None or observed is None:
            continue
        diff = float(observed - float(expected))
        output["fields"][name] = {
            "observed": float(observed),
            "expected": float(expected),
            "abs_diff": abs(diff),
            "pass": abs(diff) <= tol,
        }
    output["all_pass"] = all(item["pass"] for item in output["fields"].values())
    return output


def weight_checks(weights: Optional[pd.DataFrame]) -> Dict[str, Any]:
    if weights is None:
        return {"available": False}
    weights = weights.apply(pd.to_numeric, errors="raise")
    sums = weights.sum(axis=1)
    risky_cols = [col for col in weights.columns if col.upper() != "BIL"]
    return {
        "available": True,
        "rows": int(len(weights)),
        "asset_count": int(weights.shape[1]),
        "max_abs_sum_error": float((sums - 1.0).abs().max()),
        "min_weight": float(weights.min().min()),
        "max_weight": float(weights.max().max()),
        "max_gross_exposure": float(weights.abs().sum(axis=1).max()),
        "avg_bil_weight": float(weights["BIL"].mean()) if "BIL" in weights.columns else None,
        "max_bil_weight": float(weights["BIL"].max()) if "BIL" in weights.columns else None,
        "avg_risky_weight": float(weights[risky_cols].sum(axis=1).mean()) if risky_cols else None,
    }


def diagnostics_checks(diagnostics: Optional[pd.DataFrame], returns: pd.Series) -> Dict[str, Any]:
    if diagnostics is None:
        return {"available": False}
    checks: Dict[str, Any] = {"available": True, "rows": int(len(diagnostics))}
    if "monthly_return" in diagnostics.columns:
        monthly = pd.to_numeric(diagnostics["monthly_return"], errors="raise")
        checks["max_abs_monthly_return_diff"] = float(np.max(np.abs(monthly.to_numpy() - returns.to_numpy())))
    for col in [
        "total_turnover_cost",
        "policy_activation",
        "policy_loss_activation",
        "soft_triggered",
        "hard_triggered",
        "rebalance_guard_active",
    ]:
        if col in diagnostics.columns:
            values = pd.to_numeric(diagnostics[col], errors="coerce")
            checks[f"avg_{col}"] = float(values.mean())
    if "policy_state" in diagnostics.columns:
        counts = diagnostics["policy_state"].value_counts(normalize=True).to_dict()
        checks["policy_state_rate"] = {str(k): float(v) for k, v in counts.items()}
    return checks


def read_cost_sensitivity(audit_dir: Path) -> Dict[str, Any]:
    path = audit_dir / "best_model_trade_cost_sensitivity.csv"
    df = read_optional_csv(path)
    if df is None:
        return {"available": False}
    rows = []
    for _, row in df.iterrows():
        rows.append(
            {
                "trade_cost_bps": float(row["trade_cost_bps"]),
                "sharpe": float(row["sharpe"]),
                "return": float(row["return"]),
                "mdd": float(row["mdd"]),
                "triple": bool(row["triple"]),
            }
        )
    return {"available": True, "rows": rows}


def read_ablation(audit_dir: Path) -> Dict[str, Any]:
    path = audit_dir / "best_model_component_ablation.csv"
    df = read_optional_csv(path)
    if df is None:
        return {"available": False}
    keep_cols = [col for col in ["component", "label", "sharpe", "return", "mdd", "triple"] if col in df.columns]
    rows = []
    for _, row in df[keep_cols].iterrows():
        record: Dict[str, Any] = {}
        for col in keep_cols:
            value = row[col]
            if isinstance(value, (np.bool_, bool)):
                record[col] = bool(value)
            elif isinstance(value, (np.integer, int)):
                record[col] = int(value)
            elif isinstance(value, (np.floating, float)):
                record[col] = float(value)
            else:
                record[col] = str(value)
        rows.append(record)
    return {"available": True, "rows": rows}


def fmt_pct(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value * 100.0:.4f}%"


def fmt_float(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.6f}"


def markdown_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    header_list = list(headers)
    lines = [
        "| " + " | ".join(header_list) + " |",
        "| " + " | ".join(["---"] * len(header_list)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def write_report(result: Dict[str, Any], out_dir: Path) -> None:
    metrics = result["metrics"]
    weights = result["weight_checks"]
    diagnostics = result["diagnostics_checks"]
    cost = result["cost_sensitivity"]
    meta = result["meta_comparison"]

    lines = [
        "# Phase 19 Independent Candidate Verification",
        "",
        "This report recomputes metrics directly from saved CSV traces without importing the overlay/search implementation.",
        "",
        "## Recomputed Metrics",
        "",
        markdown_table(
            ["Metric", "Value"],
            [
                ["Sample", f"{metrics['start']} to {metrics['end']} ({metrics['months']} months)"],
                ["Sharpe, arithmetic annual return / annual vol", fmt_float(metrics["sharpe_arithmetic"])],
                ["Annual return, arithmetic", fmt_pct(metrics["annual_return_arithmetic"])],
                ["CAGR, geometric", fmt_pct(metrics["cagr_geometric"])],
                ["Annual vol", fmt_pct(metrics["annual_vol"])],
                ["MDD", fmt_pct(metrics["mdd"])],
                ["Sortino", fmt_float(metrics["sortino_arithmetic"])],
                ["Positive month rate", fmt_pct(metrics["positive_month_rate"])],
                ["Worst month", fmt_pct(metrics["worst_month"])],
                ["Best month", fmt_pct(metrics["best_month"])],
                ["Longest drawdown", f"{metrics['longest_drawdown_months']} months"],
                ["Triple target pass", str(result["triple_pass"])],
            ],
        ),
        "",
        "## Trace Consistency",
        "",
        markdown_table(
            ["Check", "Value"],
            [
                ["Meta comparison available", str(meta.get("available", False))],
                ["Meta comparison all pass", str(meta.get("all_pass", False))],
                ["Weights available", str(weights.get("available", False))],
                ["Weight sum max absolute error", fmt_float(weights.get("max_abs_sum_error"))],
                ["Minimum weight", fmt_float(weights.get("min_weight"))],
                ["Max gross exposure", fmt_float(weights.get("max_gross_exposure"))],
                ["Average BIL weight", fmt_pct(weights.get("avg_bil_weight"))],
                ["Diagnostics available", str(diagnostics.get("available", False))],
                ["Monthly return max absolute diff", fmt_float(diagnostics.get("max_abs_monthly_return_diff"))],
                ["Average monthly turnover cost", fmt_pct(diagnostics.get("avg_total_turnover_cost"))],
            ],
        ),
        "",
    ]

    if cost.get("available"):
        lines.extend(
            [
                "## Audit Cost Sensitivity File",
                "",
                markdown_table(
                    ["Cost bps", "Sharpe", "Return", "MDD", "Triple"],
                    [
                        [
                            row["trade_cost_bps"],
                            fmt_float(row["sharpe"]),
                            fmt_pct(row["return"]),
                            fmt_pct(row["mdd"]),
                            row["triple"],
                        ]
                        for row in cost["rows"]
                    ],
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Notes",
            "",
            "- The recomputed annual return uses the project convention of monthly mean times 12; CAGR is also reported for reference.",
            "- The 20 bps row is read from the saved audit sensitivity file because the 20 bps simulator may change execution/cost-floor behavior, so it should not be approximated by subtracting the 10 bps cost trace twice.",
            "- Passing this verification means the saved trace is internally consistent. It does not remove selection bias or bootstrap uncertainty.",
            "",
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "independent_verification_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "independent_verification_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    returns = read_returns(args.trace_dir / "returns.csv")
    weights = read_optional_csv(args.trace_dir / "weights.csv", index_col=0)
    diagnostics = read_optional_csv(args.trace_dir / "diagnostics.csv")
    metrics = annualized_metrics(returns)
    result: Dict[str, Any] = {
        "trace_dir": str(args.trace_dir),
        "audit_dir": str(args.audit_dir),
        "metrics": metrics,
        "triple_pass": target_pass(metrics, args.target_sharpe, args.target_return, args.target_mdd),
        "meta_comparison": compare_meta(metrics, args.trace_dir / "meta.json", args.tol),
        "weight_checks": weight_checks(weights),
        "diagnostics_checks": diagnostics_checks(diagnostics, returns),
        "cost_sensitivity": read_cost_sensitivity(args.audit_dir),
        "ablation": read_ablation(args.audit_dir),
    }
    write_report(result, args.out_dir)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"triple_pass={result['triple_pass']}")
    print(f"wrote={args.out_dir}")


if __name__ == "__main__":
    main()
