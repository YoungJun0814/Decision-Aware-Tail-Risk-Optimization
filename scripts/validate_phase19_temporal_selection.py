"""Temporal selection audit for Phase 19 micro cash-gate candidates.

The micro search selected candidates on the full OOS sample. This script
replays saved candidate configs and asks a stricter question: if we select
using only an earlier OOS segment, how does the selected candidate behave in
the later 2024-2025 segment?
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_DIR = ROOT / "results_runpod" / "phase17" / "step1_phase19_fresh_overnight_v1"
DEFAULT_CANDIDATE_CSV = ROOT / "results_runpod" / "phase19_cashgate_micro_fresh_overlay_seed_v1" / "leaderboard.csv"
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase19_temporal_selection_audit_v1"

PERIODS: Sequence[Tuple[str, str, str]] = (
    ("full", "2016-07-31", "2025-12-31"),
    ("select_pre2024", "2016-07-31", "2023-12-31"),
    ("holdout_2024_2025", "2024-01-31", "2025-12-31"),
    ("inflation_2022_2023", "2022-01-31", "2023-12-31"),
    ("calendar_2025", "2025-01-31", "2025-12-31"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a temporal selection audit for Phase 19 candidates.")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--candidate-csv", type=Path, default=DEFAULT_CANDIDATE_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--costs", type=float, nargs="+", default=[10.0, 20.0])
    parser.add_argument("--limit", type=int, default=36)
    parser.add_argument("--target-sharpe", type=float, default=1.0)
    parser.add_argument("--target-return", type=float, default=0.10)
    parser.add_argument("--target-mdd", type=float, default=-0.10)
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    return parser.parse_args()


def load_benchmark(upstream_dir: Path):
    os.environ["PHASE17_STEP1_DIR"] = str(upstream_dir.resolve())
    path = ROOT / "scripts" / "run_phase18_nonleveraged_v2_benchmark.py"
    spec = importlib.util.spec_from_file_location("phase19_temporal_benchmark", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load benchmark module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase19_temporal_benchmark"] = module
    spec.loader.exec_module(module)
    return module


def load_candidates(path: Path, limit: int) -> List[Tuple[str, Dict[str, Any]]]:
    df = pd.read_csv(path)
    if "config_json" not in df.columns and "resolved_config_json" not in df.columns:
        raise ValueError(f"Candidate CSV does not contain config JSON columns: {path}")
    if limit > 0:
        df = df.head(limit)
    candidates = []
    seen = set()
    for _, row in df.iterrows():
        label = str(row.get("label") or row.get("name"))
        if label in seen:
            continue
        seen.add(label)
        config_json = row.get("resolved_config_json")
        if pd.isna(config_json) or not str(config_json).strip():
            config_json = row.get("config_json")
        if pd.isna(config_json) or not str(config_json).strip():
            continue
        try:
            config = json.loads(str(config_json))
        except json.JSONDecodeError:
            continue
        if not isinstance(config, dict) or "mix" not in config or "sleeve" not in config:
            continue
        candidates.append((label, config))
    return candidates


def simulate_config(mod, ctx, label: str, config: Dict[str, Any], trade_cost_bps: float):
    return mod.simulate_overlay_v2_strategy(
        ctx=ctx,
        label=label,
        regime=ctx.pit_regime,
        mix_cfg=config["mix"],
        sleeve_cfg=config["sleeve"],
        tilt_cfg=config.get("tilt"),
        srb_cfg=config.get("srb"),
        s1_cfg=config.get("s1"),
        expert_cfg=config.get("expert"),
        s3_cfg=config.get("s3"),
        s7_cfg=config.get("s7"),
        stop_cfg=config.get("stop"),
        brake_cfg=config.get("brake"),
        meta_cfg=config.get("meta"),
        allocator_cfg=config.get("allocator"),
        hier_cfg=config.get("hier"),
        policy_cfg=config.get("policy"),
        growth_floor_cfg=config.get("growth_floor"),
        rebalance_cfg=config.get("rebalance"),
        trade_cost_bps=trade_cost_bps,
    )


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def summarize(returns: pd.Series, target_sharpe: float, target_return: float, target_mdd: float) -> Dict[str, Any]:
    returns = pd.Series(returns, dtype=float).dropna()
    if len(returns) < 12:
        return {
            "months": int(len(returns)),
            "sharpe": np.nan,
            "return": np.nan,
            "vol": np.nan,
            "mdd": np.nan,
            "triple": False,
            "target_margin": -999.0,
        }
    annual_return = float(returns.mean() * 12.0)
    annual_vol = float(returns.std(ddof=1) * np.sqrt(12.0))
    sharpe = float(annual_return / annual_vol) if annual_vol > 0 else np.nan
    mdd = max_drawdown(returns)
    triple = bool(sharpe >= target_sharpe and annual_return >= target_return and mdd >= target_mdd)
    margin = min(
        float(sharpe - target_sharpe),
        float((annual_return - target_return) / target_return),
        float((mdd - target_mdd) / abs(target_mdd)),
    )
    return {
        "months": int(len(returns)),
        "sharpe": sharpe,
        "return": annual_return,
        "vol": annual_vol,
        "mdd": mdd,
        "triple": triple,
        "target_margin": margin,
    }


def period_slice(returns: pd.Series, start: str, end: str) -> pd.Series:
    return returns.loc[(returns.index >= pd.Timestamp(start)) & (returns.index <= pd.Timestamp(end))]


def evaluate_candidate(
    mod,
    ctx,
    label: str,
    config: Dict[str, Any],
    cost_bps: float,
    target_sharpe: float,
    target_return: float,
    target_mdd: float,
) -> List[Dict[str, Any]]:
    returns, weights, diagnostics = simulate_config(mod, ctx, f"{label}_cost{cost_bps:g}", config, cost_bps)
    rows = []
    for period_name, start, end in PERIODS:
        metrics = summarize(period_slice(returns, start, end), target_sharpe, target_return, target_mdd)
        rows.append(
            {
                "label": label,
                "cost_bps": float(cost_bps),
                "period": period_name,
                "start": start,
                "end": end,
                **metrics,
                "avg_bil": float(weights.get(ctx.bil_col, pd.Series(0.0, index=weights.index)).mean()) if ctx.bil_col in weights else np.nan,
                "avg_turnover_cost": float(diagnostics["total_turnover_cost"].mean()) if "total_turnover_cost" in diagnostics else np.nan,
                "policy_defense_rate": float((diagnostics["policy_state"] == "defense").mean()) if "policy_state" in diagnostics else np.nan,
            }
        )
    return rows


def rank_rows(df: pd.DataFrame, period: str, cost_bps: float) -> pd.DataFrame:
    subset = df.loc[(df["period"] == period) & (df["cost_bps"] == float(cost_bps))].copy()
    return subset.sort_values(
        ["triple", "target_margin", "sharpe", "return", "mdd"],
        ascending=[False, False, False, False, False],
    )


def fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value) * 100.0:.2f}%"


def fmt_float(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.3f}"


def md_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    headers = list(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def write_summary(out_dir: Path, df: pd.DataFrame, costs: Sequence[float]) -> None:
    lines = [
        "# Phase 19 Temporal Selection Audit",
        "",
        "This audit replays saved micro cash-gate configs and evaluates whether selection on an earlier OOS segment carries into 2024-2025.",
        "",
        "## Candidate Counts",
        "",
        md_table(
            ["Cost bps", "Full triples", "Pre-2024 triples", "2024-2025 triples", "Inflation triples"],
            [
                [
                    cost,
                    int(((df["cost_bps"] == cost) & (df["period"] == "full") & (df["triple"])).sum()),
                    int(((df["cost_bps"] == cost) & (df["period"] == "select_pre2024") & (df["triple"])).sum()),
                    int(((df["cost_bps"] == cost) & (df["period"] == "holdout_2024_2025") & (df["triple"])).sum()),
                    int(((df["cost_bps"] == cost) & (df["period"] == "inflation_2022_2023") & (df["triple"])).sum()),
                ]
                for cost in costs
            ],
        ),
        "",
        "## Select On Pre-2024, Evaluate 2024-2025",
        "",
    ]

    rows = []
    for cost in costs:
        ranked = rank_rows(df, "select_pre2024", cost)
        if ranked.empty:
            continue
        selected = ranked.iloc[0]
        holdout = df.loc[
            (df["label"] == selected["label"])
            & (df["cost_bps"] == cost)
            & (df["period"] == "holdout_2024_2025")
        ].iloc[0]
        full = df.loc[
            (df["label"] == selected["label"])
            & (df["cost_bps"] == cost)
            & (df["period"] == "full")
        ].iloc[0]
        rows.append(
            [
                cost,
                selected["label"],
                fmt_float(selected["sharpe"]),
                fmt_pct(selected["return"]),
                fmt_pct(selected["mdd"]),
                bool(selected["triple"]),
                fmt_float(holdout["sharpe"]),
                fmt_pct(holdout["return"]),
                fmt_pct(holdout["mdd"]),
                bool(holdout["triple"]),
                bool(full["triple"]),
            ]
        )

    lines.extend(
        [
            md_table(
                [
                    "Cost bps",
                    "Selected label",
                    "Pre Sharpe",
                    "Pre Return",
                    "Pre MDD",
                    "Pre Triple",
                    "Holdout Sharpe",
                    "Holdout Return",
                    "Holdout MDD",
                    "Holdout Triple",
                    "Full Triple",
                ],
                rows,
            ),
            "",
            "## Full-Sample Top Candidates",
            "",
        ]
    )

    top_rows = []
    for cost in costs:
        ranked = rank_rows(df, "full", cost).head(5)
        for _, row in ranked.iterrows():
            top_rows.append(
                [
                    cost,
                    row["label"],
                    fmt_float(row["sharpe"]),
                    fmt_pct(row["return"]),
                    fmt_pct(row["mdd"]),
                    bool(row["triple"]),
                    fmt_float(row["target_margin"]),
                ]
            )

    lines.extend(
        [
            md_table(["Cost bps", "Label", "Sharpe", "Return", "MDD", "Triple", "Margin"], top_rows),
            "",
            "## Interpretation",
            "",
            "- This is a selection-bias diagnostic, not a new model selection rule.",
            "- If the 2024-2025 holdout segment fails the full triple target, the thesis should avoid claiming subperiod-invariant performance.",
            "- The full-sample result can still be valid as a selected structural candidate if the paper clearly reports this temporal-selection limitation.",
            "",
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "temporal_selection_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.daily_returns_path is not None:
        os.environ["PHASE_DAILY_RETURNS_PATH"] = str(args.daily_returns_path.resolve())
    mod = load_benchmark(args.upstream_dir)
    ctx = mod.psa.build_context(args.out_dir, False, False)
    if ctx.pit_regime is None:
        raise RuntimeError("PIT regime is required for Phase 19 temporal validation.")

    candidates = load_candidates(args.candidate_csv, args.limit)
    print(f"[INFO] Replaying {len(candidates)} candidates across costs {args.costs}")
    rows: List[Dict[str, Any]] = []
    for idx, (label, config) in enumerate(candidates, start=1):
        for cost in args.costs:
            print(f"[RUN] {idx:03d}/{len(candidates):03d} cost={cost:g} {label}")
            rows.extend(
                evaluate_candidate(
                    mod,
                    ctx,
                    label,
                    config,
                    cost,
                    args.target_sharpe,
                    args.target_return,
                    args.target_mdd,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "temporal_selection_metrics.csv", index=False)
    write_summary(args.out_dir, df, args.costs)
    print(f"[INFO] Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
