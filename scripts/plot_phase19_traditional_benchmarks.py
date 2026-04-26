"""Plot Phase 19 current candidate against traditional allocation benchmarks.

The current Phase 19 return trace is read from the local canonical backup when
the result directory is not already extracted. Traditional benchmarks are
evaluated over the exact same monthly index and use a simple monthly rebalance
cost model matching the project convention: 0.5 * sum(abs(delta_w)) * bps.
"""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASSET_RETURNS_PATH = ROOT / "data" / "cache" / "asset_monthly_returns_13.csv"
BACKUP_PATH = ROOT / "backups" / "phase19_final_canonical_backup.tar.gz"
PHASE19_RETURNS_IN_BACKUP = (
    "results_runpod/phase19_growth_floor_aggressive_audit_canonical_v1/"
    "traces/01_phase19_seed/returns.csv"
)
LOCAL_PHASE19_RETURNS = ROOT / PHASE19_RETURNS_IN_BACKUP
OUT_DIR = ROOT / "results" / "phase19_traditional_benchmarks"
TRADE_COST_BPS = 10.0


@dataclass(frozen=True)
class BenchmarkSpec:
    label: str
    weight_fn: Callable[[pd.DataFrame, pd.Timestamp], pd.Series]
    description: str


def load_phase19_returns() -> pd.Series:
    if LOCAL_PHASE19_RETURNS.exists():
        df = pd.read_csv(LOCAL_PHASE19_RETURNS, index_col=0, parse_dates=True)
    elif BACKUP_PATH.exists():
        with tarfile.open(BACKUP_PATH, "r:gz") as tar:
            member = tar.extractfile(PHASE19_RETURNS_IN_BACKUP)
            if member is None:
                raise FileNotFoundError(PHASE19_RETURNS_IN_BACKUP)
            df = pd.read_csv(io.BytesIO(member.read()), index_col=0, parse_dates=True)
    else:
        raise FileNotFoundError(
            f"Cannot find Phase 19 returns in {LOCAL_PHASE19_RETURNS} or {BACKUP_PATH}"
        )
    if "return" not in df.columns:
        raise ValueError("Phase 19 returns file must contain a 'return' column")
    out = df["return"].astype(float).sort_index()
    out.name = "Phase 19 current"
    return out


def normalize(weights: Dict[str, float], columns: pd.Index) -> pd.Series:
    series = pd.Series(0.0, index=columns, dtype=float)
    for asset, value in weights.items():
        if asset not in series.index:
            raise KeyError(f"Missing asset {asset!r} in monthly return data")
        series.loc[asset] = float(value)
    total = float(series.sum())
    if total <= 0:
        raise ValueError(f"Non-positive total weight for {weights}")
    return series / total


def static_weight_fn(weights: Dict[str, float]) -> Callable[[pd.DataFrame, pd.Timestamp], pd.Series]:
    def _weights(history: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
        return normalize(weights, history.columns)

    return _weights


def equal_weight(history: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    return pd.Series(1.0 / len(history.columns), index=history.columns, dtype=float)


def inverse_vol_weight(history: pd.DataFrame, date: pd.Timestamp, lookback: int = 36, cap: float = 0.25) -> pd.Series:
    past = history.loc[history.index < date].tail(lookback)
    if len(past) < 12:
        return equal_weight(history, date)
    vol = past.std(axis=0).replace(0.0, np.nan)
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if float(inv.sum()) <= 0:
        return equal_weight(history, date)
    w = inv / float(inv.sum())
    # A modest cap prevents BIL from mechanically dominating the comparison.
    for _ in range(10):
        over = w > cap
        if not bool(over.any()):
            break
        excess = float((w.loc[over] - cap).sum())
        w.loc[over] = cap
        under = ~over
        under_sum = float(w.loc[under].sum())
        if under_sum <= 0:
            break
        w.loc[under] += excess * (w.loc[under] / under_sum)
    return w / float(w.sum())


def top3_momentum(history: pd.DataFrame, date: pd.Timestamp, lookback: int = 12) -> pd.Series:
    past = history.loc[history.index < date].tail(lookback)
    if len(past) < lookback:
        return equal_weight(history, date)
    trailing = (1.0 + past).prod(axis=0) - 1.0
    top_assets = trailing.sort_values(ascending=False).head(3).index
    weights = pd.Series(0.0, index=history.columns, dtype=float)
    weights.loc[top_assets] = 1.0 / len(top_assets)
    return weights


def simulate_monthly_rebalanced(
    returns: pd.DataFrame,
    weight_fn: Callable[[pd.DataFrame, pd.Timestamp], pd.Series],
    trade_cost_bps: float,
) -> pd.Series:
    values = []
    prev_end_weights: pd.Series | None = None

    for date, row in returns.iterrows():
        target = weight_fn(returns, date).reindex(returns.columns).fillna(0.0).astype(float)
        target = target.clip(lower=0.0)
        target_sum = float(target.sum())
        if target_sum <= 0:
            target = pd.Series(1.0 / len(returns.columns), index=returns.columns)
        else:
            target /= target_sum

        if prev_end_weights is None:
            cost = 0.0
        else:
            turnover = 0.5 * float(np.abs(target - prev_end_weights).sum())
            cost = turnover * (trade_cost_bps / 10000.0)

        gross_ret = float((target * row.fillna(0.0)).sum())
        net_ret = gross_ret - cost
        values.append(net_ret)

        drifted = target * (1.0 + row.fillna(0.0))
        drift_sum = float(drifted.sum())
        prev_end_weights = drifted / drift_sum if drift_sum > 0 else target

    return pd.Series(values, index=returns.index, dtype=float)


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def summarize(returns: pd.Series) -> Dict[str, float]:
    ann_return = float(returns.mean() * 12.0)
    ann_vol = float(returns.std(ddof=1) * np.sqrt(12.0))
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    wealth = (1.0 + returns).cumprod()
    cagr = float(wealth.iloc[-1] ** (12.0 / len(returns)) - 1.0)
    return {
        "months": float(len(returns)),
        "annual_return": ann_return,
        "cagr": cagr,
        "annual_vol": ann_vol,
        "sharpe": float(sharpe),
        "mdd": max_drawdown(returns),
        "ending_wealth": float(wealth.iloc[-1]),
        "positive_month_rate": float((returns > 0).mean()),
    }


def build_benchmarks(asset_returns: pd.DataFrame) -> Dict[str, BenchmarkSpec]:
    return {
        "SPY Buy & Hold": BenchmarkSpec(
            "SPY Buy & Hold",
            static_weight_fn({"SPY": 1.0}),
            "100% SPY equity market benchmark.",
        ),
        "60/40 SPY/IEF": BenchmarkSpec(
            "60/40 SPY/IEF",
            static_weight_fn({"SPY": 0.60, "IEF": 0.40}),
            "Classic balanced equity/intermediate Treasury proxy.",
        ),
        "Equal Weight 13": BenchmarkSpec(
            "Equal Weight 13",
            equal_weight,
            "Naive 1/N allocation across the project universe.",
        ),
        "Inverse Vol 13": BenchmarkSpec(
            "Inverse Vol 13",
            inverse_vol_weight,
            "Rolling 36-month inverse-volatility portfolio with 25% single-asset cap.",
        ),
        "Permanent Portfolio": BenchmarkSpec(
            "Permanent Portfolio",
            static_weight_fn({"SPY": 0.25, "TLT": 0.25, "GLD": 0.25, "BIL": 0.25}),
            "Simplified Harry Browne style stock/bond/gold/cash allocation.",
        ),
        "All Weather Simple": BenchmarkSpec(
            "All Weather Simple",
            static_weight_fn({"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075}),
            "Simplified risk-balanced stock/bond/gold/commodity allocation.",
        ),
        "Top-3 Momentum": BenchmarkSpec(
            "Top-3 Momentum",
            top3_momentum,
            "Classic 12-month cross-sectional momentum among the 13 assets.",
        ),
    }


def plot_comparison(returns: pd.DataFrame, metrics: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {
        "Phase 19 current": "#b11226",
        "SPY Buy & Hold": "#4b5563",
        "60/40 SPY/IEF": "#2563eb",
        "Equal Weight 13": "#8b5cf6",
        "Inverse Vol 13": "#059669",
        "Permanent Portfolio": "#d97706",
        "All Weather Simple": "#0891b2",
        "Top-3 Momentum": "#64748b",
    }
    order = [
        "Phase 19 current",
        "SPY Buy & Hold",
        "60/40 SPY/IEF",
        "Equal Weight 13",
        "Inverse Vol 13",
        "Permanent Portfolio",
        "All Weather Simple",
        "Top-3 Momentum",
    ]
    order = [name for name in order if name in returns.columns]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10),
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    ax_cum, ax_dd, ax_scatter, ax_table = axes.flatten()

    wealth = (1.0 + returns[order]).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0

    for name in order:
        lw = 3.2 if name == "Phase 19 current" else 1.8
        alpha = 1.0 if name == "Phase 19 current" else 0.78
        zorder = 5 if name == "Phase 19 current" else 2
        ax_cum.plot(wealth.index, wealth[name], label=name, color=colors.get(name), lw=lw, alpha=alpha, zorder=zorder)
        ax_dd.plot(drawdown.index, drawdown[name], color=colors.get(name), lw=lw, alpha=alpha, zorder=zorder)

    ax_cum.set_title("Cumulative Growth of $1", fontsize=14, fontweight="bold")
    ax_cum.set_ylabel("Wealth")
    ax_cum.legend(ncol=2, fontsize=9, frameon=True)

    ax_dd.set_title("Drawdown", fontsize=14, fontweight="bold")
    ax_dd.set_ylabel("Drawdown")
    ax_dd.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")

    for name in order:
        row = metrics.loc[name]
        size = 120 if name == "Phase 19 current" else 70
        ax_scatter.scatter(
            row["annual_vol"],
            row["annual_return"],
            s=size,
            color=colors.get(name),
            edgecolor="black" if name == "Phase 19 current" else "white",
            linewidth=1.1,
            zorder=5 if name == "Phase 19 current" else 3,
        )
        ax_scatter.annotate(name, (row["annual_vol"], row["annual_return"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax_scatter.axhline(0.10, color="#b11226", linestyle="--", lw=1.0, alpha=0.65)
    ax_scatter.set_title("Risk / Return", fontsize=14, fontweight="bold")
    ax_scatter.set_xlabel("Annual Volatility")
    ax_scatter.set_ylabel("Annual Return")
    ax_scatter.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax_scatter.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")

    table_cols = ["sharpe", "annual_return", "mdd", "ending_wealth"]
    display = metrics.loc[order, table_cols].copy()
    display["sharpe"] = display["sharpe"].map(lambda x: f"{x:.2f}")
    display["annual_return"] = display["annual_return"].map(lambda x: f"{x:.2%}")
    display["mdd"] = display["mdd"].map(lambda x: f"{x:.2%}")
    display["ending_wealth"] = display["ending_wealth"].map(lambda x: f"{x:.2f}x")
    ax_table.axis("off")
    table = ax_table.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=["Sharpe", "Ann. Return", "MDD", "Ending Wealth"],
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)
    ax_table.set_title("Summary Metrics", fontsize=14, fontweight="bold")

    fig.suptitle(
        "Phase 19 Current Model vs Traditional Benchmarks",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.955,
        "Monthly OOS period: 2016-07-31 to 2025-12-31; traditional benchmarks include 10 bps rebalance costs",
        ha="center",
        va="top",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    phase19 = load_phase19_returns()

    asset_returns = pd.read_csv(ASSET_RETURNS_PATH, index_col="Date", parse_dates=True).sort_index()
    asset_returns = asset_returns.reindex(phase19.index)
    asset_returns = asset_returns.dropna(axis=1, how="all").fillna(0.0)

    series = {"Phase 19 current": phase19}
    descriptions = {
        "Phase 19 current": "Latest canonical candidate PHASE19_STRUCT_01_phase19_seed_config.",
    }
    for name, spec in build_benchmarks(asset_returns).items():
        series[name] = simulate_monthly_rebalanced(asset_returns, spec.weight_fn, TRADE_COST_BPS)
        descriptions[name] = spec.description

    returns = pd.DataFrame(series).dropna()
    metrics = pd.DataFrame({name: summarize(returns[name]) for name in returns.columns}).T
    metrics = metrics.sort_values(["sharpe", "annual_return"], ascending=False)

    returns_path = OUT_DIR / "phase19_vs_traditional_returns.csv"
    metrics_path = OUT_DIR / "phase19_vs_traditional_metrics.csv"
    desc_path = OUT_DIR / "phase19_vs_traditional_descriptions.csv"
    png_path = OUT_DIR / "phase19_vs_traditional_benchmarks.png"
    pdf_path = OUT_DIR / "phase19_vs_traditional_benchmarks.pdf"

    returns.to_csv(returns_path, index_label="Date")
    metrics.assign(description=pd.Series(descriptions)).to_csv(metrics_path, index_label="strategy")
    pd.Series(descriptions, name="description").to_csv(desc_path, index_label="strategy")
    plot_comparison(returns, metrics, png_path)
    plot_comparison(returns, metrics, pdf_path)

    print(f"[OK] Saved returns: {returns_path}")
    print(f"[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot: {png_path}")
    print("\nSummary:")
    display = metrics[["sharpe", "annual_return", "mdd", "ending_wealth"]].copy()
    display["annual_return"] = display["annual_return"].map(lambda x: f"{x:.2%}")
    display["mdd"] = display["mdd"].map(lambda x: f"{x:.2%}")
    display["ending_wealth"] = display["ending_wealth"].map(lambda x: f"{x:.2f}x")
    print(display.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
