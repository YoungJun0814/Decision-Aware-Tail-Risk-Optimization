"""Methodology benchmarks and Fama-French factor attribution for Phase 19.

This script intentionally separates two thesis use cases:

1. Long-only traditional methodology benchmarks, where the target-region plots
   emphasize Sharpe/return/MDD constraints rather than raw return ranking.
2. Fama-French/Carhart-style factor attribution, where factor returns are used
   as explanatory variables rather than as portfolio benchmark strategies.
"""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

from plot_phase19_traditional_benchmarks import (  # noqa: E402
    ASSET_RETURNS_PATH,
    TRADE_COST_BPS,
    BenchmarkSpec,
    equal_weight,
    inverse_vol_weight,
    load_phase19_returns,
    normalize,
    simulate_monthly_rebalanced,
    static_weight_fn,
    summarize,
)


OUT_DIR = ROOT / "results" / "phase19_methodology_benchmarks"
FACTOR_CACHE_DIR = ROOT / "data" / "cache" / "fama_french"
METHODOLOGY_FIGURE_STEMS = ["methodology_target_region", "methodology_target_region_ff3_ff5"]
FF5_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"


def rolling_min_variance(history: pd.DataFrame, date: pd.Timestamp, lookback: int = 36) -> pd.Series:
    past = history.loc[history.index < date].tail(lookback)
    if len(past) < max(12, history.shape[1] + 2):
        return equal_weight(history, date)

    cov = np.cov(past.fillna(0.0).values, rowvar=False)
    cov = cov + np.eye(cov.shape[0]) * 1e-6
    n_assets = cov.shape[0]

    def objective(weights: np.ndarray) -> float:
        return float(weights @ cov @ weights)

    constraints = [{"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}]
    bounds = [(0.0, 1.0)] * n_assets
    x0 = np.ones(n_assets) / n_assets
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 300})
    if not result.success or not np.isfinite(result.x).all():
        return equal_weight(history, date)
    weights = np.clip(result.x, 0.0, 1.0)
    weights = weights / max(float(weights.sum()), 1e-12)
    return pd.Series(weights, index=history.columns, dtype=float)


def _hrp_recursive_bisection(cov: np.ndarray, sorted_indices: list[int]) -> np.ndarray:
    weights = pd.Series(1.0, index=sorted_indices, dtype=float)

    def cluster_var(items: list[int]) -> float:
        sub_cov = cov[np.ix_(items, items)]
        inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-12)
        inv_weights = inv_diag / inv_diag.sum()
        return float(inv_weights @ sub_cov @ inv_weights)

    clusters = [sorted_indices]
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        split = len(cluster) // 2
        left = cluster[:split]
        right = cluster[split:]
        left_var = cluster_var(left)
        right_var = cluster_var(right)
        alpha = 1.0 - left_var / max(left_var + right_var, 1e-12)
        weights.loc[left] *= alpha
        weights.loc[right] *= 1.0 - alpha
        clusters.extend([left, right])

    out = np.zeros(len(sorted_indices), dtype=float)
    for asset_index, value in weights.items():
        out[asset_index] = float(value)
    return out / max(float(out.sum()), 1e-12)


def rolling_hrp(history: pd.DataFrame, date: pd.Timestamp, lookback: int = 36) -> pd.Series:
    past = history.loc[history.index < date].tail(lookback)
    if len(past) < max(12, history.shape[1] + 2):
        return equal_weight(history, date)

    values = past.fillna(0.0).values
    cov = np.cov(values, rowvar=False) + np.eye(history.shape[1]) * 1e-6
    corr = np.corrcoef(values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)

    try:
        condensed = squareform(dist, checks=False)
        link = linkage(condensed, method="single")
        order = leaves_list(link).astype(int).tolist()
        weights = _hrp_recursive_bisection(cov, order)
        weights = np.clip(weights, 0.0, 1.0)
        weights = weights / max(float(weights.sum()), 1e-12)
        return pd.Series(weights, index=history.columns, dtype=float)
    except Exception:
        return equal_weight(history, date)


def build_methodology_benchmarks() -> dict[str, BenchmarkSpec]:
    return {
        "60/40 SPY/IEF": BenchmarkSpec(
            "60/40 SPY/IEF",
            static_weight_fn({"SPY": 0.60, "IEF": 0.40}),
            "Classic monthly rebalanced equity/intermediate Treasury allocation.",
        ),
        "Equal Weight 13": BenchmarkSpec(
            "Equal Weight 13",
            equal_weight,
            "Naive 1/N allocation across the same 13-asset universe.",
        ),
        "Inverse Vol 13": BenchmarkSpec(
            "Inverse Vol 13",
            inverse_vol_weight,
            "Rolling inverse-volatility risk-parity proxy with a 25% single-asset cap.",
        ),
        "Minimum Variance 13": BenchmarkSpec(
            "Minimum Variance 13",
            rolling_min_variance,
            "Rolling long-only minimum-variance portfolio using past 36 months.",
        ),
        "HRP 13": BenchmarkSpec(
            "HRP 13",
            rolling_hrp,
            "Rolling Hierarchical Risk Parity portfolio using past 36 months.",
        ),
        "Permanent Portfolio": BenchmarkSpec(
            "Permanent Portfolio",
            static_weight_fn({"SPY": 0.25, "TLT": 0.25, "GLD": 0.25, "BIL": 0.25}),
            "Simplified stock/long-bond/gold/cash defensive allocation.",
        ),
        "All Weather Simple": BenchmarkSpec(
            "All Weather Simple",
            static_weight_fn({"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075}),
            "Simplified stock/bond/gold/commodity all-weather proxy.",
        ),
    }


def fitted_factor_model_returns(phase19_returns: pd.Series, factor_cols: list[str], name: str) -> pd.Series:
    """Ex-post factor-model fitted return for Phase 19.

    This is an explanatory factor-model curve, not an independently investable
    allocation benchmark. It is included in the methodology figure because it
    answers the visual question: how much of Phase 19's path is captured by a
    traditional factor model?
    """
    factors = load_or_download_factors(pd.Timestamp(phase19_returns.index.max()))
    aligned = pd.DataFrame({"phase19": phase19_returns}).join(factors, how="inner").dropna()
    y = aligned["phase19"] - aligned["RF"]
    x = sm.add_constant(aligned[factor_cols])
    fit = sm.OLS(y, x).fit()
    fitted = fit.predict(x) + aligned["RF"]
    fitted = fitted.reindex(phase19_returns.index)
    fitted.name = name
    return fitted


def build_methodology_returns() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    phase19 = load_phase19_returns()
    asset_returns = pd.read_csv(ASSET_RETURNS_PATH, index_col="Date", parse_dates=True).sort_index()
    asset_returns = asset_returns.reindex(phase19.index).dropna(axis=1, how="all").fillna(0.0)

    series = {"Phase 19 current": phase19}
    descriptions = {
        "Phase 19 current": "Latest canonical candidate PHASE19_STRUCT_01_phase19_seed_config.",
        "FF3 fitted": "Ex-post Fama-French 3-factor fitted values for Phase 19 excess returns; explanatory factor model, not an investable allocation benchmark.",
        "FF5 fitted": "Ex-post Fama-French 5-factor fitted values for Phase 19 excess returns; richer explanatory factor model, not an investable allocation benchmark.",
    }
    series["FF3 fitted"] = fitted_factor_model_returns(phase19, ["Mkt-RF", "SMB", "HML"], "FF3 fitted")
    series["FF5 fitted"] = fitted_factor_model_returns(phase19, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"], "FF5 fitted")
    for name, spec in build_methodology_benchmarks().items():
        series[name] = simulate_monthly_rebalanced(asset_returns, spec.weight_fn, TRADE_COST_BPS)
        descriptions[name] = spec.description

    returns = pd.DataFrame(series).dropna()
    metrics = pd.DataFrame({name: summarize(returns[name]) for name in returns.columns}).T
    metrics["triple"] = (
        (metrics["sharpe"] >= 1.0)
        & (metrics["annual_return"] >= 0.10)
        & (metrics["mdd"] >= -0.10)
    )
    metrics["benchmark_type"] = "allocation"
    metrics.loc["Phase 19 current", "benchmark_type"] = "candidate"
    factor_fitted_names = ["FF3 fitted", "FF5 fitted"]
    for name in factor_fitted_names:
        if name in metrics.index:
            metrics.loc[name, "benchmark_type"] = "factor_fitted_explanatory"
    metrics["triple_display"] = metrics["triple"].map(lambda value: "PASS" if bool(value) else "FAIL")
    for name in factor_fitted_names:
        if name in metrics.index:
            metrics.loc[name, "triple_display"] = "FIT"
    metrics["description"] = pd.Series(descriptions)
    return returns, metrics, pd.Series(descriptions, name="description")


def plot_methodology_target_region(returns: pd.DataFrame, metrics: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    order = [
        "Phase 19 current",
        "FF3 fitted",
        "FF5 fitted",
        "60/40 SPY/IEF",
        "Equal Weight 13",
        "Inverse Vol 13",
        "Minimum Variance 13",
        "HRP 13",
        "Permanent Portfolio",
        "All Weather Simple",
    ]
    order = [name for name in order if name in returns.columns]
    colors = {
        "Phase 19 current": "#b11226",
        "FF3 fitted": "#f97316",
        "FF5 fitted": "#7c3aed",
        "60/40 SPY/IEF": "#2563eb",
        "Equal Weight 13": "#8b5cf6",
        "Inverse Vol 13": "#059669",
        "Minimum Variance 13": "#6b7280",
        "HRP 13": "#0f766e",
        "Permanent Portfolio": "#d97706",
        "All Weather Simple": "#0891b2",
    }
    factor_markers = {"FF3 fitted": "X", "FF5 fitted": "D"}

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), gridspec_kw={"height_ratios": [1.18, 1.0]})
    ax_cum, ax_ret_mdd, ax_sharpe_mdd, ax_table = axes.flatten()

    wealth = (1.0 + returns[order]).cumprod()
    factor_fitted_names = {"FF3 fitted", "FF5 fitted"}
    for name in order:
        lw = 3.3 if name == "Phase 19 current" else 2.7 if name in factor_fitted_names else 1.7
        alpha = 1.0 if name == "Phase 19 current" else 0.92 if name in factor_fitted_names else 0.72
        zorder = 6 if name == "Phase 19 current" else 5 if name in factor_fitted_names else 2
        linestyle = "--" if name in factor_fitted_names else "-"
        ax_cum.plot(wealth.index, wealth[name], label=name, color=colors.get(name), lw=lw, alpha=alpha, zorder=zorder, linestyle=linestyle)
    ax_cum.set_title("Cumulative Growth", fontsize=13, fontweight="bold")
    ax_cum.set_ylabel("Wealth")
    ax_cum.legend(ncol=2, fontsize=8.5, frameon=True)

    x_min = min(float(metrics.loc[order, "mdd"].min()) * 1.1, -0.12)
    x_max = 0.01
    y_max_return = max(float(metrics.loc[order, "annual_return"].max()) * 1.15, 0.13)
    y_min_return = min(float(metrics.loc[order, "annual_return"].min()) * 0.8, 0.0)
    y_max_sharpe = max(float(metrics.loc[order, "sharpe"].max()) * 1.15, 1.25)
    y_min_sharpe = min(float(metrics.loc[order, "sharpe"].min()) * 0.8, 0.0)

    ax_ret_mdd.fill_betweenx([0.10, y_max_return], -0.10, x_max, color="#dcfce7", alpha=0.55, label="Target region")
    ax_ret_mdd.axvline(-0.10, color="#b11226", linestyle="--", lw=1.0)
    ax_ret_mdd.axhline(0.10, color="#b11226", linestyle="--", lw=1.0)
    for name in order:
        row = metrics.loc[name]
        size = 145 if name == "Phase 19 current" else 120 if name in factor_fitted_names else 80
        edge = "black" if name == "Phase 19 current" else "#111827" if name in factor_fitted_names else "white"
        marker = factor_markers.get(name, "o")
        zorder = 6 if name in {"Phase 19 current", *factor_fitted_names} else 4
        ax_ret_mdd.scatter(row["mdd"], row["annual_return"], s=size, color=colors.get(name), edgecolor=edge, linewidth=1.2, zorder=zorder, marker=marker)
        offset = (-3, 24) if name == "FF3 fitted" else (10, -31) if name == "FF5 fitted" else (5, -14) if name == "Phase 19 current" else (5, 4)
        ax_ret_mdd.annotate(name, (row["mdd"], row["annual_return"]), xytext=offset, textcoords="offset points", fontsize=8)
    ax_ret_mdd.set_xlim(x_min, x_max)
    ax_ret_mdd.set_ylim(y_min_return, y_max_return)
    ax_ret_mdd.set_title("Return vs MDD Target Region", fontsize=13, fontweight="bold")
    ax_ret_mdd.set_xlabel("MDD")
    ax_ret_mdd.set_ylabel("Annual Return")
    ax_ret_mdd.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax_ret_mdd.yaxis.set_major_formatter(lambda y, pos: f"{y:.0%}")

    ax_sharpe_mdd.fill_betweenx([1.0, y_max_sharpe], -0.10, x_max, color="#dcfce7", alpha=0.55, label="Target region")
    ax_sharpe_mdd.axvline(-0.10, color="#b11226", linestyle="--", lw=1.0)
    ax_sharpe_mdd.axhline(1.0, color="#b11226", linestyle="--", lw=1.0)
    for name in order:
        row = metrics.loc[name]
        size = 145 if name == "Phase 19 current" else 120 if name in factor_fitted_names else 80
        edge = "black" if name == "Phase 19 current" else "#111827" if name in factor_fitted_names else "white"
        marker = factor_markers.get(name, "o")
        zorder = 6 if name in {"Phase 19 current", *factor_fitted_names} else 4
        ax_sharpe_mdd.scatter(row["mdd"], row["sharpe"], s=size, color=colors.get(name), edgecolor=edge, linewidth=1.2, zorder=zorder, marker=marker)
        offset = (7, 9) if name == "FF3 fitted" else (7, -17) if name == "FF5 fitted" else (5, 4)
        ax_sharpe_mdd.annotate(name, (row["mdd"], row["sharpe"]), xytext=offset, textcoords="offset points", fontsize=8)
    ax_sharpe_mdd.set_xlim(x_min, x_max)
    ax_sharpe_mdd.set_ylim(y_min_sharpe, y_max_sharpe)
    ax_sharpe_mdd.set_title("Sharpe vs MDD Target Region", fontsize=13, fontweight="bold")
    ax_sharpe_mdd.set_xlabel("MDD")
    ax_sharpe_mdd.set_ylabel("Sharpe")
    ax_sharpe_mdd.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")

    display = metrics.loc[order, ["sharpe", "annual_return", "mdd", "triple_display"]].copy()
    display["sharpe"] = display["sharpe"].map(lambda x: f"{x:.2f}")
    display["annual_return"] = display["annual_return"].map(lambda x: f"{x:.2%}")
    display["mdd"] = display["mdd"].map(lambda x: f"{x:.2%}")
    ax_table.axis("off")
    table = ax_table.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=["Sharpe", "Ann. Return", "MDD", "Triple"],
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.0)
    table.scale(1.0, 1.25)
    ax_table.set_title("Target Summary", fontsize=13, fontweight="bold")

    fig.suptitle("Phase 19 vs Traditional Methodology Benchmarks", fontsize=15, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.955,
        "Same monthly OOS period; allocation benchmarks include 10 bps rebalance costs; FF3/FF5 are ex-post fitted",
        ha="center",
        va="top",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_french_zip(url: str, factor_name_hint: str | None = None) -> pd.DataFrame:
    with urlopen(url, timeout=60) as response:
        data = response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        csv_name = zf.namelist()[0]
        text = zf.read(csv_name).decode("latin1")

    lines = text.splitlines()
    header_index = None
    for idx, line in enumerate(lines):
        if line.startswith(",") and (factor_name_hint is None or factor_name_hint in line or "Mkt-RF" in line):
            header_index = idx
            break
    if header_index is None:
        raise ValueError(f"Could not find factor header in {url}")

    header = ["Date"] + [part.strip() for part in lines[header_index].split(",")[1:]]
    rows = []
    for line in lines[header_index + 1 :]:
        if not re.match(r"^\d{6},", line):
            break
        parts = [part.strip() for part in line.split(",")]
        rows.append(parts)
    df = pd.DataFrame(rows, columns=header)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m") + pd.offsets.MonthEnd(0)
    for col in df.columns.drop("Date"):
        df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
        df[col] = df[col].mask(df[col] <= -0.99, np.nan)
    return df.set_index("Date").sort_index()


def load_or_download_factors(required_end: pd.Timestamp) -> pd.DataFrame:
    FACTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ff5_cache = FACTOR_CACHE_DIR / "ff5_monthly.csv"
    mom_cache = FACTOR_CACHE_DIR / "momentum_monthly.csv"
    combined_cache = FACTOR_CACHE_DIR / "ff5_plus_momentum_monthly.csv"

    def cache_is_fresh(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            df = pd.read_csv(path, index_col="Date", parse_dates=True)
            return not df.empty and pd.Timestamp(df.index.max()) >= required_end
        except Exception:
            return False

    if not cache_is_fresh(ff5_cache):
        ff5 = parse_french_zip(FF5_URL)
        ff5.to_csv(ff5_cache, index_label="Date")
    else:
        ff5 = pd.read_csv(ff5_cache, index_col="Date", parse_dates=True)

    if not cache_is_fresh(mom_cache):
        mom = parse_french_zip(MOM_URL, factor_name_hint="Mom")
        mom = mom.rename(columns={mom.columns[0]: "MOM"})
        mom.to_csv(mom_cache, index_label="Date")
    else:
        mom = pd.read_csv(mom_cache, index_col="Date", parse_dates=True)
        mom = mom.rename(columns={mom.columns[0]: "MOM"})

    factors = ff5.join(mom[["MOM"]], how="inner")
    factors.to_csv(combined_cache, index_label="Date")
    return factors


def run_factor_regressions(phase19_returns: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    factors = load_or_download_factors(pd.Timestamp(phase19_returns.index.max()))
    aligned = pd.DataFrame({"phase19": phase19_returns}).join(factors, how="inner").dropna()
    aligned["excess"] = aligned["phase19"] - aligned["RF"]

    models = {
        "CAPM": ["Mkt-RF"],
        "FF3": ["Mkt-RF", "SMB", "HML"],
        "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
        "FF5+MOM": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"],
    }

    summary_rows = []
    coef_rows = []
    for model_name, factor_cols in models.items():
        y = aligned["excess"]
        x = sm.add_constant(aligned[factor_cols])
        fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        alpha_monthly = float(fit.params["const"])
        alpha_se_monthly = float(fit.bse["const"])
        summary_rows.append(
            {
                "model": model_name,
                "months": int(fit.nobs),
                "alpha_monthly": alpha_monthly,
                "alpha_annual": alpha_monthly * 12.0,
                "alpha_annual_se": alpha_se_monthly * 12.0,
                "alpha_tstat_hac": float(fit.tvalues["const"]),
                "alpha_pvalue_hac": float(fit.pvalues["const"]),
                "r_squared": float(fit.rsquared),
                "adj_r_squared": float(fit.rsquared_adj),
                "factors": ",".join(factor_cols),
            }
        )
        for term in fit.params.index:
            coef_rows.append(
                {
                    "model": model_name,
                    "term": term,
                    "coef": float(fit.params[term]),
                    "std_err_hac": float(fit.bse[term]),
                    "tstat_hac": float(fit.tvalues[term]),
                    "pvalue_hac": float(fit.pvalues[term]),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(coef_rows), aligned


def plot_factor_alpha(summary: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(summary))
    alpha = summary["alpha_annual"].to_numpy()
    err = 1.96 * summary["alpha_annual_se"].to_numpy()
    colors = ["#6b7280", "#64748b", "#475569", "#b11226"]
    bars = ax.bar(x, alpha, yerr=err, capsize=5, color=colors[: len(summary)], alpha=0.9)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"].tolist())
    ax.yaxis.set_major_formatter(lambda y, pos: f"{y:.0%}")
    ax.set_ylabel("Annualized Alpha")
    fig.suptitle("Phase 19 Factor-Adjusted Alpha", fontsize=14, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.94,
        "OLS on monthly excess returns; HAC/Newey-West standard errors with 3 lags",
        ha="center",
        va="top",
        fontsize=9,
    )
    for bar, row in zip(bars, summary.itertuples(index=False)):
        label = f"{row.alpha_annual:.2%}\nt={row.alpha_tstat_hac:.2f}"
        ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def factor_mimicking_returns(aligned: pd.DataFrame) -> pd.DataFrame:
    """Build collateralized factor-mimicking return series.

    Fama-French factors except RF are excess/long-short factor returns. Adding
    RF gives a collateralized factor-mimicking portfolio return, which is more
    comparable to a total-return wealth curve than plotting raw long-short
    spreads alone. These are still not long-only allocation benchmarks.
    """
    required = ["phase19", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]
    missing = [col for col in required if col not in aligned.columns]
    if missing:
        raise KeyError(f"Missing factor columns: {missing}")
    out = pd.DataFrame(index=aligned.index)
    out["Phase 19 current"] = aligned["phase19"]
    out["US Market (Mkt-RF+RF)"] = aligned["Mkt-RF"] + aligned["RF"]
    out["SMB factor + RF"] = aligned["SMB"] + aligned["RF"]
    out["HML factor + RF"] = aligned["HML"] + aligned["RF"]
    out["RMW factor + RF"] = aligned["RMW"] + aligned["RF"]
    out["CMA factor + RF"] = aligned["CMA"] + aligned["RF"]
    out["MOM factor + RF"] = aligned["MOM"] + aligned["RF"]
    return out.dropna()


def plot_factor_cumulative(factor_returns: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    plt.style.use("seaborn-v0_8-whitegrid")
    order = [
        "Phase 19 current",
        "US Market (Mkt-RF+RF)",
        "SMB factor + RF",
        "HML factor + RF",
        "RMW factor + RF",
        "CMA factor + RF",
        "MOM factor + RF",
    ]
    order = [name for name in order if name in factor_returns.columns]
    colors = {
        "Phase 19 current": "#b11226",
        "US Market (Mkt-RF+RF)": "#374151",
        "SMB factor + RF": "#7c3aed",
        "HML factor + RF": "#0f766e",
        "RMW factor + RF": "#2563eb",
        "CMA factor + RF": "#d97706",
        "MOM factor + RF": "#64748b",
    }

    wealth = (1.0 + factor_returns[order]).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    metrics = pd.DataFrame({name: summarize(factor_returns[name]) for name in order}).T

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.0), gridspec_kw={"height_ratios": [1.35, 0.85]})
    ax_cum, ax_dd = axes
    for name in order:
        lw = 3.0 if name == "Phase 19 current" else 1.7
        alpha = 1.0 if name == "Phase 19 current" else 0.78
        zorder = 5 if name == "Phase 19 current" else 2
        ax_cum.plot(wealth.index, wealth[name], label=name, color=colors.get(name), lw=lw, alpha=alpha, zorder=zorder)
        ax_dd.plot(drawdown.index, drawdown[name], label=name, color=colors.get(name), lw=lw, alpha=alpha, zorder=zorder)

    ax_cum.set_title("Cumulative Growth: Phase 19 vs Collateralized Fama-French Factor-Mimicking Portfolios", fontsize=12.5, fontweight="bold")
    ax_cum.set_ylabel("Wealth")
    ax_cum.legend(ncol=2, fontsize=8.5, frameon=True)

    ax_dd.set_title("Drawdown", fontsize=12.5, fontweight="bold")
    ax_dd.set_ylabel("Drawdown")
    ax_dd.yaxis.set_major_formatter(lambda y, pos: f"{y:.0%}")

    note = (
        "Note: FF factors are factor-mimicking long-short/excess-return series. "
        "Adding RF creates collateralized factor curves; these are not long-only allocation benchmarks."
    )
    fig.suptitle("Fama-French Factor Cumulative Comparison", fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.945, note, ha="center", va="top", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return metrics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    methodology_returns, methodology_metrics, descriptions = build_methodology_returns()
    methodology_returns.to_csv(OUT_DIR / "methodology_benchmark_returns.csv", index_label="Date")
    methodology_metrics.to_csv(OUT_DIR / "methodology_benchmark_metrics.csv", index_label="strategy")
    descriptions.to_csv(OUT_DIR / "methodology_benchmark_descriptions.csv", index_label="strategy")
    for stem in METHODOLOGY_FIGURE_STEMS:
        plot_methodology_target_region(methodology_returns, methodology_metrics, OUT_DIR / f"{stem}.png")
        plot_methodology_target_region(methodology_returns, methodology_metrics, OUT_DIR / f"{stem}.pdf")

    phase19_returns = methodology_returns["Phase 19 current"]
    factor_summary, factor_coefficients, factor_aligned = run_factor_regressions(phase19_returns)
    factor_summary.to_csv(OUT_DIR / "fama_french_factor_regression_summary.csv", index=False)
    factor_coefficients.to_csv(OUT_DIR / "fama_french_factor_regression_coefficients.csv", index=False)
    factor_aligned.to_csv(OUT_DIR / "fama_french_factor_regression_aligned_data.csv", index_label="Date")
    plot_factor_alpha(factor_summary, OUT_DIR / "fama_french_alpha.png")
    plot_factor_alpha(factor_summary, OUT_DIR / "fama_french_alpha.pdf")
    ff_cumulative_returns = factor_mimicking_returns(factor_aligned)
    ff_cumulative_metrics = plot_factor_cumulative(ff_cumulative_returns, OUT_DIR / "fama_french_factor_cumulative.png")
    plot_factor_cumulative(ff_cumulative_returns, OUT_DIR / "fama_french_factor_cumulative.pdf")
    ff_cumulative_returns.to_csv(OUT_DIR / "fama_french_factor_cumulative_returns.csv", index_label="Date")
    ff_cumulative_metrics.to_csv(OUT_DIR / "fama_french_factor_cumulative_metrics.csv", index_label="strategy")

    print(f"[OK] Saved methodology outputs to {OUT_DIR}")
    print("\nMethodology metrics:")
    display = methodology_metrics[["sharpe", "annual_return", "mdd", "triple_display"]].copy()
    display["annual_return"] = display["annual_return"].map(lambda x: f"{x:.2%}")
    display["mdd"] = display["mdd"].map(lambda x: f"{x:.2%}")
    print(display.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nFactor alpha summary:")
    factor_display = factor_summary[["model", "months", "alpha_annual", "alpha_tstat_hac", "alpha_pvalue_hac", "r_squared"]].copy()
    factor_display["alpha_annual"] = factor_display["alpha_annual"].map(lambda x: f"{x:.2%}")
    print(factor_display.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nFactor cumulative metrics:")
    ff_display = ff_cumulative_metrics[["sharpe", "annual_return", "mdd", "ending_wealth"]].copy()
    ff_display["annual_return"] = ff_display["annual_return"].map(lambda x: f"{x:.2%}")
    ff_display["mdd"] = ff_display["mdd"].map(lambda x: f"{x:.2%}")
    ff_display["ending_wealth"] = ff_display["ending_wealth"].map(lambda x: f"{x:.2f}x")
    print(ff_display.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
