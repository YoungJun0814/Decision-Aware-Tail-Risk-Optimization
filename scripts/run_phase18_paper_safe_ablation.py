"""
Phase 18 paper-safe ablation runner.

This script separates:
1. Thesis-invalid reference behaviors that must be removed from the final paper.
2. Alpha-bearing heuristics that can be promoted into paper-safe logic.

It reuses Phase 17 Step 1 teacher outputs, benchmarks invalid references against
paper-safe overlays, and exports enough artifacts for a long unattended RunPod run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase18_paper_safe"


def resolve_env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    if not raw:
        return default
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def resolve_optional_env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(name)
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


PHASE17_STEP1_DIR = resolve_env_path(
    "PHASE17_STEP1_DIR",
    ROOT / "results_runpod" / "phase17" / "step1",
)
DAILY_RETURNS_CACHE_PATH = resolve_optional_env_path("PHASE_DAILY_RETURNS_PATH")

R6_WEIGHT_PATHS = [
    PHASE17_STEP1_DIR / "ExpA_R6_pit_shifted_weights.csv",
    PHASE17_STEP1_DIR / "ExpA_R6_weights.csv",
    ROOT / "results_runpod" / "walkforward" / "R6_13_e2e_port_weights.csv",
]
R6_RETURN_PATHS = [
    PHASE17_STEP1_DIR / "ExpA_R6_pit_shifted_returns.csv",
    PHASE17_STEP1_DIR / "ExpA_R6_returns.csv",
    ROOT / "results_runpod" / "walkforward" / "R6_13_e2e_port_returns.csv",
]
R7_WEIGHT_PATHS = [
    PHASE17_STEP1_DIR / "ExpA_R7_pit_shifted_weights.csv",
    PHASE17_STEP1_DIR / "ExpA_R7_weights.csv",
    ROOT / "results_runpod" / "walkforward" / "R7_13_offline_ea_port_weights.csv",
]
R7_RETURN_PATHS = [
    PHASE17_STEP1_DIR / "ExpA_R7_pit_shifted_returns.csv",
    PHASE17_STEP1_DIR / "ExpA_R7_returns.csv",
    ROOT / "results_runpod" / "walkforward" / "R7_13_offline_ea_port_returns.csv",
]

PIT_REGIME_PATHS = [
    ROOT / "data" / "processed" / "regime_4state_pit.csv",
    ROOT / "data" / "cache" / "regime_4state_pit.csv",
]
NONPIT_REGIME_PATHS = [
    ROOT / "data" / "processed" / "regime_4state.csv",
]

NEUTRAL_REGIME = {
    "Prob_Bull": 0.0,
    "Prob_Sideways": 1.0,
    "Prob_Correction": 0.0,
    "Prob_Crisis": 0.0,
}

ISSUE_REGISTRY = [
    {
        "issue_id": "nonpit_regime",
        "bucket": "must_remove",
        "title": "Non-PIT regime estimation",
        "why": "Uses ex-post regime probabilities and is not acceptable as final thesis evidence.",
    },
    {
        "issue_id": "return_level_scaling",
        "bucket": "must_remove",
        "title": "Return-level scaling",
        "why": "Scales portfolio returns directly instead of changing weights or state decisions.",
    },
    {
        "issue_id": "mismatched_stoploss_weights",
        "bucket": "must_remove",
        "title": "Mismatched stop-loss trigger path",
        "why": "Triggers stop-loss from a different weight path than the strategy being evaluated.",
    },
    {
        "issue_id": "untracked_params",
        "bucket": "must_remove",
        "title": "Untracked best parameters",
        "why": "Best configurations must be fully reproducible for thesis submission.",
    },
    {
        "issue_id": "s7_drawdown_controller",
        "bucket": "promotable",
        "title": "Drawdown-aware exposure control",
        "why": "Can be implemented as a valid risky-budget controller.",
    },
    {
        "issue_id": "s3_conviction_controller",
        "bucket": "promotable",
        "title": "Agreement-driven conviction control",
        "why": "Can be mapped into exposure or risky-budget changes without touching realized returns.",
    },
    {
        "issue_id": "srb_regime_budget",
        "bucket": "promotable",
        "title": "Regime-conditioned risk budget",
        "why": "Can be implemented directly on weights using PIT regime probabilities.",
    },
    {
        "issue_id": "s1_official_vol_target",
        "bucket": "promotable",
        "title": "Official realized-vol targeting layer",
        "why": "Can be implemented as one explicit exposure layer instead of a return multiplier.",
    },
    {
        "issue_id": "s2_stateful_stoploss",
        "bucket": "promotable",
        "title": "Stateful intramonth stop-loss",
        "why": "Can be implemented on the actual daily path of the strategy.",
    },
]


@dataclass
class MarketContext:
    assets: List[str]
    bil_col: str
    month_ends: pd.DatetimeIndex
    w6: pd.DataFrame
    w7: pd.DataFrame
    r6: pd.Series
    r7: pd.Series
    r_base: pd.Series
    daily_returns: pd.DataFrame
    daily_by_month: Dict[pd.Timestamp, pd.DataFrame]
    pit_regime: Optional[pd.DataFrame]
    nonpit_regime: Optional[pd.DataFrame]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def load_first_existing(paths: Sequence[Path]) -> pd.DataFrame:
    for path in paths:
        if path.exists():
            return pd.read_csv(path, index_col=0, parse_dates=True)
    raise FileNotFoundError(f"Missing all candidates: {paths}")


def load_series_first_existing(paths: Sequence[Path]) -> pd.Series:
    df = load_first_existing(paths)
    if "return" in df.columns:
        series = df["return"]
    else:
        series = df.squeeze()
    series.index = pd.to_datetime(series.index)
    return series.sort_index().astype(float)


def ensure_normalized_weights(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy().fillna(0.0).astype(float)
    clean[clean < 0] = 0.0
    row_sum = clean.sum(axis=1).replace(0.0, np.nan)
    clean = clean.div(row_sum, axis=0).fillna(0.0)
    return clean.sort_index()


def load_regime_frame(path_candidates: Sequence[Path]) -> Optional[pd.DataFrame]:
    for path in path_candidates:
        if path.exists():
            regime = pd.read_csv(path, index_col=0, parse_dates=True)
            cols = ["Prob_Bull", "Prob_Sideways", "Prob_Correction", "Prob_Crisis"]
            regime = regime.reindex(columns=cols)
            regime = regime.fillna(0.0).sort_index()
            rows_sum = regime.sum(axis=1).replace(0.0, np.nan)
            regime = regime.div(rows_sum, axis=0).fillna(pd.Series(NEUTRAL_REGIME))
            return regime
    return None


def maybe_generate_pit_regime(force: bool = False) -> Optional[pd.DataFrame]:
    pit = None if force else load_regime_frame(PIT_REGIME_PATHS)
    if pit is not None:
        return pit
    try:
        from src.gen_regime_4state_pit import main as gen_pit_main

        reason = "Refreshing PIT regime file" if force else "PIT regime file not found. Generating it now"
        print(f"[INFO] {reason}...")
        pit_args: List[str] = []
        for env_name, arg_name in [
            ("PIT_REGIME_START_DATE", "--start-date"),
            ("PIT_REGIME_END_DATE", "--end-date"),
            ("PIT_REGIME_START_EVAL_DATE", "--start-eval-date"),
        ]:
            value = os.environ.get(env_name)
            if value:
                pit_args.extend([arg_name, value])
        if pit_args:
            print(f"[INFO] PIT generation args: {' '.join(pit_args)}")
        log_path = DEFAULT_OUT_DIR / "cache" / "pit_generation.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as handle:
            with contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
                gen_pit_main(pit_args)
        print(f"[INFO] PIT generation log saved to {log_path}")
    except Exception as exc:
        print(f"[WARNING] PIT regime generation failed: {exc}")
    return load_regime_frame(PIT_REGIME_PATHS)


def shift_regime_to_decision_time(
    regime: Optional[pd.DataFrame], month_ends: pd.DatetimeIndex
) -> Optional[pd.DataFrame]:
    if regime is None or regime.empty:
        return None
    shifted = regime.reindex(month_ends).shift(1)
    shifted = shifted.fillna(pd.Series(NEUTRAL_REGIME))
    return shifted


def download_daily_returns(
    tickers: Sequence[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    cache_path: Path,
    refresh: bool,
) -> pd.DataFrame:
    def read_cache(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
        required = list(dict.fromkeys(tickers))
        missing = [ticker for ticker in required if ticker not in df.columns]
        if missing:
            raise RuntimeError(f"Daily return cache {path} is missing columns: {missing}")
        if df.empty:
            raise RuntimeError(f"Daily return cache {path} is empty.")
        if pd.Timestamp(df.index.min()) > pd.Timestamp(start_date):
            raise RuntimeError(
                f"Daily return cache {path} starts at {df.index.min()}, after required start {start_date}."
            )
        if pd.Timestamp(df.index.max()) < pd.Timestamp(end_date):
            raise RuntimeError(
                f"Daily return cache {path} ends at {df.index.max()}, before required end {end_date}."
            )
        return df.reindex(columns=required)

    canonical_path = DAILY_RETURNS_CACHE_PATH
    if canonical_path is not None and canonical_path.exists() and not refresh:
        df = read_cache(canonical_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if canonical_path.resolve() != cache_path.resolve():
            df.to_csv(cache_path)
        return df

    if cache_path.exists() and not refresh:
        return read_cache(cache_path)

    raw = yf.download(
        list(dict.fromkeys(tickers)),
        start=start_date.strftime("%Y-%m-%d"),
        end=(end_date + pd.DateOffset(days=5)).strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=True,
    )
    if raw.empty:
        raise RuntimeError("No daily data downloaded from yfinance.")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    if isinstance(close.columns, pd.MultiIndex):
        close.columns = close.columns.get_level_values(-1)
    close = close.reindex(columns=list(dict.fromkeys(tickers)))
    daily = close.pct_change().fillna(0.0)
    daily.index = pd.to_datetime(daily.index)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(cache_path)
    if canonical_path is not None:
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        daily.to_csv(canonical_path)
    return daily.sort_index()


def build_daily_by_month(
    daily_returns: pd.DataFrame, month_ends: pd.DatetimeIndex
) -> Dict[pd.Timestamp, pd.DataFrame]:
    month_map: Dict[pd.Timestamp, pd.DataFrame] = {}
    for month_end in month_ends:
        month_start = month_end.to_period("M").to_timestamp(how="start")
        mask = (daily_returns.index >= month_start) & (daily_returns.index <= month_end)
        month_map[month_end] = daily_returns.loc[mask].copy()
    return month_map


def risky_budget_of(weights: pd.Series, bil_col: str) -> float:
    bil_weight = float(weights.get(bil_col, 0.0))
    return max(float(weights.sum()) - bil_weight, 0.0)


def cosine_similarity(a: pd.Series, b: pd.Series) -> float:
    av = a.to_numpy(dtype=float)
    bv = b.to_numpy(dtype=float)
    an = float(np.linalg.norm(av))
    bn = float(np.linalg.norm(bv))
    if an < 1e-12 or bn < 1e-12:
        return 0.0
    return float(np.dot(av, bv) / (an * bn))


def current_drawdown(returns: Sequence[float]) -> float:
    if not returns:
        return 0.0
    series = pd.Series(returns, dtype=float)
    wealth = (1.0 + series).cumprod()
    peak = wealth.cummax()
    return float(((wealth - peak) / peak).iloc[-1])


def realized_vol(returns: Sequence[float], lookback: int) -> Optional[float]:
    if len(returns) < 2:
        return None
    window = pd.Series(returns[-lookback:], dtype=float)
    if len(window) < 2:
        return None
    vol = float(window.std(ddof=1) * math.sqrt(12.0))
    return vol if math.isfinite(vol) and vol > 1e-8 else None


def evaluate_returns(returns: pd.Series, label: str) -> Dict[str, Any]:
    returns = returns.astype(float).dropna().sort_index()
    ann_ret = float(returns.mean() * 12.0) if len(returns) else 0.0
    ann_vol = float(returns.std(ddof=1) * math.sqrt(12.0)) if len(returns) > 1 else 0.0
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    mdd = float(((wealth - peak) / peak).min()) if len(wealth) else 0.0
    calmar = float(ann_ret / abs(mdd)) if mdd < 0 else float("inf")
    triple = sharpe >= 1.0 and ann_ret >= 0.10 and mdd >= -0.10
    return {
        "label": label,
        "sharpe": sharpe,
        "return": ann_ret,
        "vol": ann_vol,
        "mdd": mdd,
        "calmar": calmar,
        "triple": bool(triple),
    }


def coerce_monthly_series(values: Any) -> pd.Series:
    if isinstance(values, pd.Series):
        return values.sort_index().astype(float)
    if isinstance(values, pd.DataFrame):
        if values.shape[1] == 1:
            return values.iloc[:, 0].sort_index().astype(float)
        return values.squeeze().sort_index().astype(float)
    return pd.Series(values, dtype=float)


def stringify_config(config: Optional[Dict[str, Any]]) -> str:
    if not config:
        return ""
    return json.dumps(config, ensure_ascii=False, default=_json_default, sort_keys=True)


def budget_scale_from_drawdown(
    drawdown: float,
    scales: Dict[str, float],
    thresholds: Tuple[float, float, float] = (-0.03, -0.06, -0.09),
) -> float:
    if drawdown >= thresholds[0]:
        return float(scales["dd0"])
    if drawdown >= thresholds[1]:
        return float(scales["dd3"])
    if drawdown >= thresholds[2]:
        return float(scales["dd6"])
    return float(scales["dd9"])


def rescale_non_bil_weights(
    weights: pd.Series,
    target_risky_budget: float,
    bil_col: str,
    bil_floor: float,
    allow_leverage: bool,
    gross_cap: float,
) -> pd.Series:
    adjusted = weights.copy().astype(float).fillna(0.0)
    adjusted[adjusted < 0] = 0.0
    risky_cols = [col for col in adjusted.index if col != bil_col]
    risky = adjusted[risky_cols]
    risky_sum = float(risky.sum())
    bil_floor = max(0.0, float(bil_floor))
    gross_cap = max(1.0, float(gross_cap))

    if risky_sum <= 1e-12:
        adjusted.loc[:] = 0.0
        adjusted.loc[bil_col] = 1.0
        return adjusted

    risky_unit = risky / risky_sum
    if allow_leverage:
        risky_budget = min(max(target_risky_budget, 0.0), gross_cap)
        bil_weight = 0.0 if risky_budget > 1.0 else max(1.0 - risky_budget, bil_floor)
        if bil_weight > 0.0:
            risky_budget = min(risky_budget, max(gross_cap - bil_weight, 0.0))
    else:
        risky_budget = min(max(target_risky_budget, 0.0), max(1.0 - bil_floor, 0.0))
        bil_weight = max(1.0 - risky_budget, bil_floor)
        risky_budget = min(risky_budget, max(1.0 - bil_weight, 0.0))

    adjusted.loc[risky_cols] = risky_unit * risky_budget
    adjusted.loc[bil_col] = bil_weight
    if not allow_leverage:
        total = float(adjusted.sum())
        if total > 1e-12:
            adjusted /= total
    return adjusted


def compute_portfolio_daily_returns(
    month_returns: pd.DataFrame,
    weights: pd.Series,
    bil_col: str,
    borrow_spread_bps: float,
) -> pd.Series:
    if month_returns.empty:
        return pd.Series(dtype=float)
    aligned = month_returns.reindex(columns=weights.index).fillna(0.0)
    gross = float(weights.sum())
    leverage = max(gross - 1.0, 0.0)
    borrow_daily = leverage * (borrow_spread_bps / 10000.0) / 252.0
    port = aligned.mul(weights, axis=1).sum(axis=1) - borrow_daily
    return port.astype(float)


def regime_multiplier(
    regime_row: pd.Series,
    bull_mult: float,
    crisis_mult: float,
    correction_alpha: float,
) -> float:
    correction_mult = 1.0 + (crisis_mult - 1.0) * float(correction_alpha)
    return float(
        regime_row.get("Prob_Bull", 0.0) * bull_mult
        + regime_row.get("Prob_Sideways", 0.0) * 1.0
        + regime_row.get("Prob_Correction", 0.0) * correction_mult
        + regime_row.get("Prob_Crisis", 0.0) * crisis_mult
    )


def regime_target_vol_scale(
    regime_row: pd.Series,
    bull_scale: float,
    crisis_scale: float,
    correction_alpha: float,
) -> float:
    correction_scale = 1.0 + (crisis_scale - 1.0) * float(correction_alpha)
    return float(
        regime_row.get("Prob_Bull", 0.0) * bull_scale
        + regime_row.get("Prob_Sideways", 0.0) * 1.0
        + regime_row.get("Prob_Correction", 0.0) * correction_scale
        + regime_row.get("Prob_Crisis", 0.0) * crisis_scale
    )


def weighted_regime_value(
    regime_row: pd.Series,
    bull_value: float,
    sideways_value: float,
    correction_value: float,
    crisis_value: float,
) -> float:
    return float(
        regime_row.get("Prob_Bull", 0.0) * bull_value
        + regime_row.get("Prob_Sideways", 0.0) * sideways_value
        + regime_row.get("Prob_Correction", 0.0) * correction_value
        + regime_row.get("Prob_Crisis", 0.0) * crisis_value
    )


def resolve_bil_floor(
    srb_cfg: Optional[Dict[str, Any]],
    regime_row: pd.Series,
) -> float:
    if srb_cfg is None:
        return 0.0
    if "min_bil" in srb_cfg:
        return float(srb_cfg["min_bil"])
    bull = float(srb_cfg.get("min_bil_bull", 0.0))
    sideways = float(srb_cfg.get("min_bil_sideways", bull))
    correction = float(
        srb_cfg.get(
            "min_bil_correction",
            0.5 * (sideways + float(srb_cfg.get("min_bil_crisis", sideways))),
        )
    )
    crisis = float(srb_cfg.get("min_bil_crisis", correction))
    return weighted_regime_value(regime_row, bull, sideways, correction, crisis)


def resolve_stop_loss_threshold(
    s2_cfg: Optional[Dict[str, Any]],
    regime_row: Optional[pd.Series],
) -> Optional[float]:
    if s2_cfg is None or s2_cfg.get("sl_thresh") is None:
        return None
    base_sl = float(s2_cfg["sl_thresh"])
    if regime_row is None:
        return base_sl
    bull_scale = float(s2_cfg.get("bull_sl_scale", 1.0))
    sideways_scale = float(s2_cfg.get("sideways_sl_scale", 1.0))
    correction_scale = float(
        s2_cfg.get(
            "correction_sl_scale",
            0.5 * (sideways_scale + float(s2_cfg.get("crisis_sl_scale", 1.0))),
        )
    )
    crisis_scale = float(s2_cfg.get("crisis_sl_scale", 1.0))
    scale = weighted_regime_value(
        regime_row,
        bull_value=bull_scale,
        sideways_value=sideways_scale,
        correction_value=correction_scale,
        crisis_value=crisis_scale,
    )
    return base_sl * scale


def trailing_total_return(series: pd.Series, date: pd.Timestamp, lookback: int) -> float:
    history = series.loc[series.index < date].tail(lookback)
    if history.empty:
        return 0.0
    return float((1.0 + history).prod() - 1.0)


def blend_sleeves_with_agreement(
    ctx: MarketContext,
    date: pd.Timestamp,
    w6: pd.Series,
    w7: pd.Series,
    similarity: float,
    mix_cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.Series, Dict[str, Any]]:
    if mix_cfg is None:
        base_weights = ((w6 + w7) / 2.0).astype(float)
        return base_weights, {
            "w6_mix": 0.5,
            "mix_active": False,
            "preferred_sleeve": "balanced",
            "r6_trailing": 0.0,
            "r7_trailing": 0.0,
        }

    lookback = int(mix_cfg.get("lookback", 3))
    tie_tol = float(mix_cfg.get("tie_tol", 0.0))
    r6_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_trailing = trailing_total_return(ctx.r7, date, lookback)
    perf_diff = r6_trailing - r7_trailing

    if abs(perf_diff) <= tie_tol:
        preferred = "balanced"
    else:
        preferred = "r6" if perf_diff > 0 else "r7"

    mode = mix_cfg.get("mode", "hard")
    base_mix = float(mix_cfg.get("base_mix", 0.5))
    if mode == "smooth":
        sim_low = float(mix_cfg.get("sim_low", 0.8))
        sim_high = float(mix_cfg.get("sim_high", 0.95))
        high_mix = float(mix_cfg.get("high_mix", 0.6))
        activation = float(np.clip((similarity - sim_low) / max(sim_high - sim_low, 1e-8), 0.0, 1.0))
        tilt = (high_mix - base_mix) * activation
    else:
        high_threshold = float(mix_cfg.get("high_threshold", 0.85))
        high_mix = float(mix_cfg.get("high_mix", 0.6))
        tilt = (high_mix - base_mix) if similarity >= high_threshold else 0.0

    if preferred == "r6":
        w6_mix = base_mix + tilt
    elif preferred == "r7":
        w6_mix = base_mix - tilt
    else:
        w6_mix = base_mix

    w6_mix = float(np.clip(w6_mix, 0.0, 1.0))
    base_weights = (w6 * w6_mix + w7 * (1.0 - w6_mix)).astype(float)
    return base_weights, {
        "w6_mix": w6_mix,
        "mix_active": abs(w6_mix - 0.5) > 1e-8,
        "preferred_sleeve": preferred,
        "r6_trailing": r6_trailing,
        "r7_trailing": r7_trailing,
    }


def simulate_month_with_stop(
    month_returns: pd.DataFrame,
    weights: pd.Series,
    bil_col: str,
    borrow_spread_bps: float,
    s2_cfg: Optional[Dict[str, Any]],
    regime_row: Optional[pd.Series] = None,
) -> Tuple[float, Dict[str, Any]]:
    base_daily = compute_portfolio_daily_returns(month_returns, weights, bil_col, borrow_spread_bps)
    if s2_cfg is None or s2_cfg.get("sl_thresh") is None or base_daily.empty:
        monthly = float((1.0 + base_daily).prod() - 1.0) if len(base_daily) else 0.0
        return monthly, {
            "triggered": False,
            "trigger_date": None,
            "reentry_date": None,
            "stop_days": 0,
            "effective_sl_thresh": None,
        }

    sl_thresh = resolve_stop_loss_threshold(s2_cfg, regime_row)
    if sl_thresh is None:
        monthly = float((1.0 + base_daily).prod() - 1.0) if len(base_daily) else 0.0
        return monthly, {
            "triggered": False,
            "trigger_date": None,
            "reentry_date": None,
            "stop_days": 0,
            "effective_sl_thresh": None,
        }
    reentry_mode = s2_cfg.get("reentry_mode", "none")
    reentry_thresh = s2_cfg.get("reentry_thresh")
    reentry_fraction = float(s2_cfg.get("reentry_fraction", 0.0))
    post_stop_fraction = float(s2_cfg.get("post_stop_fraction", 0.0))

    post_stop_weights = rescale_non_bil_weights(
        weights=weights,
        target_risky_budget=risky_budget_of(weights, bil_col) * post_stop_fraction,
        bil_col=bil_col,
        bil_floor=max(1.0 - risky_budget_of(weights, bil_col) * post_stop_fraction, 0.0),
        allow_leverage=False,
        gross_cap=1.0,
    )
    reentry_weights = weights * reentry_fraction
    reentry_weights.loc[bil_col] = reentry_weights.get(bil_col, 0.0) + (1.0 - reentry_fraction)

    post_daily = compute_portfolio_daily_returns(month_returns, post_stop_weights, bil_col, 0.0)
    reentry_daily = compute_portfolio_daily_returns(month_returns, reentry_weights, bil_col, borrow_spread_bps)

    wealth = 1.0
    base_wealth = 1.0
    spy_since_stop = 1.0
    base_since_stop = 1.0
    stopped = False
    reentered = False
    stop_days = 0
    trigger_date: Optional[pd.Timestamp] = None
    reentry_date: Optional[pd.Timestamp] = None

    for idx, date in enumerate(base_daily.index):
        r_base = float(base_daily.iloc[idx])
        base_wealth *= 1.0 + r_base
        if not stopped:
            wealth *= 1.0 + r_base
            if wealth - 1.0 <= sl_thresh:
                stopped = True
                trigger_date = date
                base_since_stop = 1.0
                spy_since_stop = 1.0
            continue

        stop_days += 1
        if reentered:
            wealth *= 1.0 + float(reentry_daily.iloc[idx])
        else:
            wealth *= 1.0 + float(post_daily.iloc[idx])

        base_since_stop *= 1.0 + r_base
        if "SPY" in month_returns.columns:
            spy_since_stop *= 1.0 + float(month_returns.iloc[idx]["SPY"])

        if not reentered and reentry_mode != "none" and reentry_thresh is not None:
            next_date = (
                base_daily.index[idx + 1]
                if idx + 1 < len(base_daily.index)
                else None
            )
            if reentry_mode == "portfolio" and base_since_stop - 1.0 >= float(reentry_thresh):
                if next_date is not None:
                    reentered = True
                    reentry_date = next_date
            elif reentry_mode == "spy" and spy_since_stop - 1.0 >= float(reentry_thresh):
                if next_date is not None:
                    reentered = True
                    reentry_date = next_date

    return float(wealth - 1.0), {
        "triggered": bool(stopped),
        "trigger_date": trigger_date,
        "reentry_date": reentry_date,
        "stop_days": int(stop_days),
        "effective_sl_thresh": float(sl_thresh),
    }


def reference_s7_returns(base_returns: pd.Series, scales: Dict[str, float]) -> pd.Series:
    result = base_returns.copy().astype(float)
    running = (1.0 + base_returns).cumprod()
    peak = running.cummax()
    drawdown = (running - peak) / peak
    for i, date in enumerate(base_returns.index):
        prev_dd = float(drawdown.iloc[i - 1]) if i > 0 else 0.0
        scale = budget_scale_from_drawdown(prev_dd, scales)
        result.loc[date] = base_returns.loc[date] * scale
    return result


def reference_s3_returns(
    w6: pd.DataFrame,
    w7: pd.DataFrame,
    r6: Any,
    r7: Any,
    cfg: Dict[str, Any],
) -> pd.Series:
    base = ((coerce_monthly_series(r6) + coerce_monthly_series(r7)) / 2.0).sort_index()
    result = base.copy().astype(float)
    for date in base.index:
        sim = cosine_similarity(w6.loc[date], w7.loc[date])
        scale = cfg["high"] if sim >= cfg["threshold"] else cfg["low"]
        result.loc[date] = base.loc[date] * float(scale)
    return result


def reference_s1_returns(
    base_returns: pd.Series,
    regime: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
) -> pd.Series:
    if regime is None:
        return base_returns.copy()
    scaled = base_returns.copy().astype(float)
    for date in scaled.index:
        regime_row = regime.loc[date]
        target_scale = regime_target_vol_scale(
            regime_row,
            bull_scale=float(cfg["bull_scale"]),
            crisis_scale=float(cfg["crisis_scale"]),
            correction_alpha=float(cfg.get("correction_alpha", 0.5)),
        )
        ratio = float(np.clip(target_scale, 1.0 / float(cfg["max_leverage"]), float(cfg["max_leverage"])))
        scaled.loc[date] = base_returns.loc[date] * ratio
    return scaled


def reference_srb_returns(
    ctx: MarketContext,
    regime: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
) -> pd.Series:
    if regime is None:
        return ctx.r_base.copy()
    base_weights = ((ctx.w6 + ctx.w7) / 2.0).sort_index()
    month_returns: List[float] = []
    for date in ctx.month_ends:
        raw = base_weights.loc[date]
        mult = regime_multiplier(regime.loc[date], cfg["bull_mult"], cfg["crisis_mult"], cfg["correction_alpha"])
        target_risky = risky_budget_of(raw, ctx.bil_col) * mult
        adjusted = rescale_non_bil_weights(
            raw,
            target_risky_budget=target_risky,
            bil_col=ctx.bil_col,
            bil_floor=float(cfg["min_bil"]),
            allow_leverage=False,
            gross_cap=1.0,
        )
        daily = compute_portfolio_daily_returns(
            ctx.daily_by_month.get(date, pd.DataFrame()),
            adjusted,
            ctx.bil_col,
            borrow_spread_bps=0.0,
        )
        month_returns.append(float((1.0 + daily).prod() - 1.0) if len(daily) else 0.0)
    return pd.Series(month_returns, index=ctx.month_ends, name="return")


def reference_s2_returns(
    ctx: MarketContext,
    returns_s: pd.Series,
    cfg: Dict[str, Any],
) -> pd.Series:
    adjusted = returns_s.copy().astype(float)
    for date in ctx.month_ends:
        month_returns = ctx.daily_by_month.get(date, pd.DataFrame())
        if month_returns.empty:
            continue
        mismatched_weights = ctx.w6.loc[date]
        month_ret, _ = simulate_month_with_stop(
            month_returns,
            mismatched_weights,
            bil_col=ctx.bil_col,
            borrow_spread_bps=0.0,
            s2_cfg=cfg,
        )
        adjusted.loc[date] = month_ret
    return adjusted


def select_top_records(records: Sequence[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    if not records:
        return []
    def sort_key(item: Dict[str, Any]) -> Tuple[int, float, float, float]:
        return (
            1 if item.get("triple") else 0,
            float(item.get("return", -999.0)),
            float(item.get("sharpe", -999.0)),
            float(item.get("mdd", -999.0)),
        )
    return sorted(records, key=sort_key, reverse=True)[:top_k]


def add_record(
    store: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    family: str,
    variant_bucket: str,
    config: Optional[Dict[str, Any]],
    issue_ids: Sequence[str],
    regime_source: str,
    returns: Optional[pd.Series] = None,
    weights: Optional[pd.DataFrame] = None,
    diagnostics: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    record = dict(metrics)
    record.update(
        {
            "family": family,
            "variant_bucket": variant_bucket,
            "config_json": stringify_config(config),
            "issue_ids": ",".join(issue_ids),
            "regime_source": regime_source,
            "returns_obj": returns,
            "weights_obj": weights,
            "diagnostics_obj": diagnostics,
        }
    )
    store.append(record)
    return record


def simulate_paper_safe_strategy(
    ctx: MarketContext,
    label: str,
    regime: Optional[pd.DataFrame],
    borrow_spread_bps: float,
    mix_cfg: Optional[Dict[str, Any]] = None,
    s7_cfg: Optional[Dict[str, Any]] = None,
    s3_cfg: Optional[Dict[str, Any]] = None,
    srb_cfg: Optional[Dict[str, Any]] = None,
    s1_cfg: Optional[Dict[str, Any]] = None,
    s2_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    ret_history: List[float] = []
    weights_rows: List[pd.Series] = []
    diagnostics_rows: List[Dict[str, Any]] = []
    month_returns: List[float] = []

    for date in ctx.month_ends:
        w6 = ctx.w6.loc[date]
        w7 = ctx.w7.loc[date]
        similarity = cosine_similarity(w6, w7)
        base_weights, mix_info = blend_sleeves_with_agreement(
            ctx=ctx,
            date=date,
            w6=w6,
            w7=w7,
            similarity=similarity,
            mix_cfg=mix_cfg,
        )

        if s3_cfg is not None:
            mode = s3_cfg.get("mode", "hard")
            if mode == "smooth":
                sim_low = float(s3_cfg["sim_low"])
                sim_high = float(s3_cfg["sim_high"])
                clipped = np.clip((similarity - sim_low) / max(sim_high - sim_low, 1e-8), 0.0, 1.0)
                s3_factor = float(s3_cfg["low"]) + (float(s3_cfg["high"]) - float(s3_cfg["low"])) * float(clipped)
            else:
                s3_factor = float(s3_cfg["high"]) if similarity >= float(s3_cfg["threshold"]) else float(s3_cfg["low"])
        else:
            s3_factor = 1.0

        drawdown_prev = current_drawdown(ret_history)
        s7_factor = budget_scale_from_drawdown(drawdown_prev, s7_cfg) if s7_cfg is not None else 1.0

        regime_row = (
            regime.loc[date]
            if regime is not None and date in regime.index
            else pd.Series(NEUTRAL_REGIME)
        )
        srb_factor = regime_multiplier(
            regime_row,
            bull_mult=float(srb_cfg["bull_mult"]),
            crisis_mult=float(srb_cfg["crisis_mult"]),
            correction_alpha=float(srb_cfg["correction_alpha"]),
        ) if srb_cfg is not None else 1.0

        target_risky = risky_budget_of(base_weights, ctx.bil_col) * s3_factor * s7_factor * srb_factor

        realized_prev = (
            realized_vol(ret_history, int(s1_cfg["lookback"]))
            if s1_cfg is not None
            else None
        )
        if s1_cfg is not None and realized_prev is not None:
            vol_scale = regime_target_vol_scale(
                regime_row,
                bull_scale=float(s1_cfg["bull_scale"]),
                crisis_scale=float(s1_cfg["crisis_scale"]),
                correction_alpha=float(s1_cfg["correction_alpha"]),
            )
            target_vol = float(s1_cfg["base_target_vol"]) * vol_scale
            vt_scalar = float(np.clip(target_vol / realized_prev, 1.0 / float(s1_cfg["max_leverage"]), float(s1_cfg["max_leverage"])))
        else:
            target_vol = float(s1_cfg["base_target_vol"]) if s1_cfg is not None else np.nan
            vt_scalar = 1.0

        allow_leverage = bool(s7_cfg.get("allow_leverage", False)) if s7_cfg is not None else False
        gross_cap = float(s7_cfg.get("gross_cap", 1.0)) if s7_cfg is not None else 1.0
        if s1_cfg is not None:
            allow_leverage = allow_leverage or bool(s1_cfg.get("allow_leverage", False))
            gross_cap = max(gross_cap, float(s1_cfg.get("gross_cap", 1.0)))

        bil_floor = resolve_bil_floor(srb_cfg, regime_row)
        adjusted_weights = rescale_non_bil_weights(
            base_weights,
            target_risky_budget=target_risky * vt_scalar,
            bil_col=ctx.bil_col,
            bil_floor=bil_floor,
            allow_leverage=allow_leverage,
            gross_cap=gross_cap,
        )
        month_ret, stop_info = simulate_month_with_stop(
            ctx.daily_by_month.get(date, pd.DataFrame()),
            adjusted_weights,
            bil_col=ctx.bil_col,
            borrow_spread_bps=borrow_spread_bps,
            s2_cfg=s2_cfg,
            regime_row=regime_row,
        )
        ret_history.append(month_ret)
        month_returns.append(month_ret)
        weights_rows.append(adjusted_weights.rename(date))
        diagnostics_rows.append(
            {
                "date": date,
                "label": label,
                "sim": similarity,
                "dd_prev": drawdown_prev,
                "s3_factor": s3_factor,
                "s7_factor": s7_factor,
                "srb_factor": srb_factor,
                "realized_vol_prev": realized_prev,
                "target_vol": target_vol,
                "vt_scalar": vt_scalar,
                "effective_bil_floor": bil_floor,
                "target_risky_budget": target_risky,
                "final_risky_budget": risky_budget_of(adjusted_weights, ctx.bil_col),
                "gross_exposure": float(adjusted_weights.sum()),
                "bil_weight": float(adjusted_weights.get(ctx.bil_col, 0.0)),
                "w6_mix": mix_info["w6_mix"],
                "mix_active": mix_info["mix_active"],
                "preferred_sleeve": mix_info["preferred_sleeve"],
                "r6_trailing": mix_info["r6_trailing"],
                "r7_trailing": mix_info["r7_trailing"],
                "triggered": stop_info["triggered"],
                "stop_days": stop_info["stop_days"],
                "trigger_date": stop_info["trigger_date"],
                "reentry_date": stop_info["reentry_date"],
                "effective_sl_thresh": stop_info["effective_sl_thresh"],
                "monthly_return": month_ret,
            }
        )

    returns = pd.Series(month_returns, index=ctx.month_ends, name="return")
    weights_df = pd.DataFrame(weights_rows)
    diagnostics_df = pd.DataFrame(diagnostics_rows).set_index("date")
    return returns, weights_df, diagnostics_df


def full_grids() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "s7_safe": [
            {"dd0": 1.20, "dd3": 1.00, "dd6": 0.75, "dd9": 0.50, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.25, "dd3": 1.00, "dd6": 0.70, "dd9": 0.40, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.30, "dd3": 1.00, "dd6": 0.70, "dd9": 0.45, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.15, "dd3": 1.00, "dd6": 0.80, "dd9": 0.60, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.35, "dd3": 0.95, "dd6": 0.65, "dd9": 0.35, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.25, "dd3": 1.00, "dd6": 0.70, "dd9": 0.40, "allow_leverage": True, "gross_cap": 1.30},
            {"dd0": 1.30, "dd3": 1.00, "dd6": 0.70, "dd9": 0.45, "allow_leverage": True, "gross_cap": 1.35},
            {"dd0": 1.40, "dd3": 1.00, "dd6": 0.70, "dd9": 0.40, "allow_leverage": True, "gross_cap": 1.40},
        ],
        "s3_safe": [
            {"mode": "hard", "threshold": 0.80, "high": 1.15, "low": 0.90},
            {"mode": "hard", "threshold": 0.80, "high": 1.20, "low": 0.85},
            {"mode": "hard", "threshold": 0.85, "high": 1.20, "low": 0.85},
            {"mode": "hard", "threshold": 0.90, "high": 1.15, "low": 0.80},
            {"mode": "hard", "threshold": 0.80, "high": 1.25, "low": 0.80},
            {"mode": "smooth", "sim_low": 0.75, "sim_high": 0.95, "high": 1.20, "low": 0.85},
            {"mode": "smooth", "sim_low": 0.80, "sim_high": 0.96, "high": 1.15, "low": 0.90},
            {"mode": "smooth", "sim_low": 0.78, "sim_high": 0.97, "high": 1.25, "low": 0.80},
        ],
        "srb_safe": [
            {"bull_mult": 1.10, "crisis_mult": 0.50, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.15, "crisis_mult": 0.40, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.20, "crisis_mult": 0.35, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.20, "crisis_mult": 0.30, "correction_alpha": 0.65, "min_bil": 0.10},
            {"bull_mult": 1.25, "crisis_mult": 0.30, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.30, "crisis_mult": 0.25, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.20, "crisis_mult": 0.25, "correction_alpha": 0.75, "min_bil": 0.10},
        ],
        "s1_safe": [
            {"base_target_vol": 0.10, "bull_scale": 1.10, "crisis_scale": 0.75, "correction_alpha": 0.50, "lookback": 3, "max_leverage": 1.50, "allow_leverage": False, "gross_cap": 1.0},
            {"base_target_vol": 0.10, "bull_scale": 1.20, "crisis_scale": 0.70, "correction_alpha": 0.50, "lookback": 3, "max_leverage": 1.60, "allow_leverage": False, "gross_cap": 1.0},
            {"base_target_vol": 0.10, "bull_scale": 1.20, "crisis_scale": 0.65, "correction_alpha": 0.60, "lookback": 6, "max_leverage": 1.60, "allow_leverage": False, "gross_cap": 1.0},
            {"base_target_vol": 0.10, "bull_scale": 1.30, "crisis_scale": 0.65, "correction_alpha": 0.50, "lookback": 6, "max_leverage": 1.80, "allow_leverage": True, "gross_cap": 1.30},
            {"base_target_vol": 0.10, "bull_scale": 1.35, "crisis_scale": 0.60, "correction_alpha": 0.55, "lookback": 6, "max_leverage": 1.80, "allow_leverage": True, "gross_cap": 1.35},
            {"base_target_vol": 0.10, "bull_scale": 1.40, "crisis_scale": 0.55, "correction_alpha": 0.50, "lookback": 3, "max_leverage": 1.90, "allow_leverage": True, "gross_cap": 1.40},
        ],
        "s2_safe": [
            {"sl_thresh": None, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.030, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.020, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "portfolio", "reentry_thresh": 0.010, "reentry_fraction": 0.50, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "portfolio", "reentry_thresh": 0.015, "reentry_fraction": 0.50, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.020, "reentry_mode": "portfolio", "reentry_thresh": 0.015, "reentry_fraction": 0.50, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "portfolio", "reentry_thresh": 0.015, "reentry_fraction": 0.70, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "spy", "reentry_thresh": 0.015, "reentry_fraction": 0.70, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.020, "reentry_mode": "spy", "reentry_thresh": 0.010, "reentry_fraction": 0.50, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "portfolio", "reentry_thresh": 0.010, "reentry_fraction": 0.50, "post_stop_fraction": 0.25},
            {"sl_thresh": -0.025, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.25},
        ],
        "s7_ref": [
            {"dd0": 1.0, "dd3": 1.0, "dd6": 1.0, "dd9": 1.0},
            {"dd0": 1.20, "dd3": 1.00, "dd6": 0.75, "dd9": 0.50},
            {"dd0": 1.30, "dd3": 1.00, "dd6": 0.70, "dd9": 0.45},
            {"dd0": 1.25, "dd3": 1.00, "dd6": 0.70, "dd9": 0.40},
            {"dd0": 1.35, "dd3": 1.00, "dd6": 0.70, "dd9": 0.35},
        ],
        "s3_ref": [
            {"threshold": 0.99, "high": 1.0, "low": 1.0},
            {"threshold": 0.80, "high": 1.10, "low": 0.90},
            {"threshold": 0.80, "high": 1.20, "low": 0.85},
            {"threshold": 0.85, "high": 1.20, "low": 0.85},
        ],
        "s1_ref": [
            {"bull_scale": 1.0, "crisis_scale": 1.0, "correction_alpha": 0.50, "max_leverage": 1.8},
            {"bull_scale": 1.2, "crisis_scale": 0.70, "correction_alpha": 0.50, "max_leverage": 1.8},
            {"bull_scale": 1.3, "crisis_scale": 0.65, "correction_alpha": 0.50, "max_leverage": 1.8},
            {"bull_scale": 1.4, "crisis_scale": 0.60, "correction_alpha": 0.50, "max_leverage": 1.8},
        ],
        "srb_ref": [
            {"bull_mult": 1.0, "crisis_mult": 1.0, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.15, "crisis_mult": 0.40, "correction_alpha": 0.50, "min_bil": 0.05},
            {"bull_mult": 1.20, "crisis_mult": 0.35, "correction_alpha": 0.50, "min_bil": 0.05},
        ],
        "s2_ref": [
            {"sl_thresh": None, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.030, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.020, "reentry_mode": "none", "reentry_thresh": None, "reentry_fraction": 0.0, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.025, "reentry_mode": "portfolio", "reentry_thresh": 0.015, "reentry_fraction": 0.50, "post_stop_fraction": 0.0},
            {"sl_thresh": -0.020, "reentry_mode": "portfolio", "reentry_thresh": 0.015, "reentry_fraction": 0.50, "post_stop_fraction": 0.0},
        ],
    }


def quick_grids() -> Dict[str, List[Dict[str, Any]]]:
    grids = full_grids()
    return {
        key: values[: max(2, min(len(values), 3))]
        for key, values in grids.items()
    }


def run_invalid_reference_suite(
    ctx: MarketContext,
    grids: Dict[str, List[Dict[str, Any]]],
    top_k: int,
    records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    family_records: Dict[str, List[Dict[str, Any]]] = {}
    family_records["baseline_ref"] = [
        add_record(
            records,
            evaluate_returns(ctx.r_base, "BASE_REF 50:50 ensemble"),
            family="baseline_ref",
            variant_bucket="invalid_reference",
            config=None,
            issue_ids=["untracked_params"],
            regime_source="none",
            returns=ctx.r_base,
        )
    ]

    s7_items: List[Dict[str, Any]] = []
    for cfg in grids["s7_ref"]:
        returns = reference_s7_returns(ctx.r_base, cfg)
        label = f"S7_REF dd0={cfg['dd0']:.2f} dd3={cfg['dd3']:.2f} dd6={cfg['dd6']:.2f} dd9={cfg['dd9']:.2f}"
        s7_items.append(
            add_record(
                records,
                evaluate_returns(returns, label),
                family="s7_ref",
                variant_bucket="invalid_reference",
                config=cfg,
                issue_ids=["return_level_scaling", "s7_drawdown_controller"],
                regime_source="none",
                returns=returns,
            )
        )
    family_records["s7_ref"] = s7_items

    s2_items: List[Dict[str, Any]] = []
    for cfg in grids["s2_ref"]:
        returns = reference_s2_returns(ctx, ctx.r_base, cfg)
        label = f"S2_REF sl={cfg['sl_thresh']} re={cfg['reentry_mode']}"
        s2_items.append(
            add_record(
                records,
                evaluate_returns(returns, label),
                family="s2_ref",
                variant_bucket="invalid_reference",
                config=cfg,
                issue_ids=["mismatched_stoploss_weights", "s2_stateful_stoploss"],
                regime_source="none",
                returns=returns,
            )
        )
    family_records["s2_ref"] = s2_items

    s3_items: List[Dict[str, Any]] = []
    for cfg in grids["s3_ref"]:
        returns = reference_s3_returns(ctx.w6, ctx.w7, ctx.r6, ctx.r7, cfg)
        label = f"S3_REF thr={cfg['threshold']:.2f} hi={cfg['high']:.2f} lo={cfg['low']:.2f}"
        s3_items.append(
            add_record(
                records,
                evaluate_returns(returns, label),
                family="s3_ref",
                variant_bucket="invalid_reference",
                config=cfg,
                issue_ids=["return_level_scaling", "s3_conviction_controller"],
                regime_source="none",
                returns=returns,
            )
        )
    family_records["s3_ref"] = s3_items

    for regime_name, regime_df in [("nonpit", ctx.nonpit_regime), ("pit", ctx.pit_regime)]:
        if regime_df is None:
            continue
        s1_key = f"s1_ref_{regime_name}"
        s1_items: List[Dict[str, Any]] = []
        for cfg in grids["s1_ref"]:
            returns = reference_s1_returns(ctx.r_base, regime_df, cfg)
            label = f"S1_REF[{regime_name}] bull={cfg['bull_scale']:.2f} crisis={cfg['crisis_scale']:.2f}"
            issues = ["return_level_scaling", "s1_official_vol_target"]
            if regime_name == "nonpit":
                issues.append("nonpit_regime")
            s1_items.append(
                add_record(
                    records,
                    evaluate_returns(returns, label),
                    family=s1_key,
                    variant_bucket="invalid_reference",
                    config=cfg,
                    issue_ids=issues,
                    regime_source=regime_name,
                    returns=returns,
                )
            )
        family_records[s1_key] = s1_items

        srb_key = f"srb_ref_{regime_name}"
        srb_items: List[Dict[str, Any]] = []
        for cfg in grids["srb_ref"]:
            returns = reference_srb_returns(ctx, regime_df, cfg)
            label = f"SRB_REF[{regime_name}] bull={cfg['bull_mult']:.2f} crisis={cfg['crisis_mult']:.2f}"
            issues = ["srb_regime_budget"]
            if regime_name == "nonpit":
                issues.append("nonpit_regime")
            srb_items.append(
                add_record(
                    records,
                    evaluate_returns(returns, label),
                    family=srb_key,
                    variant_bucket="invalid_reference",
                    config=cfg,
                    issue_ids=issues,
                    regime_source=regime_name,
                    returns=returns,
                )
            )
        family_records[srb_key] = srb_items

    top_s7 = select_top_records(family_records["s7_ref"], top_k)
    top_s2 = select_top_records(family_records["s2_ref"], top_k)
    combo_items: List[Dict[str, Any]] = []
    for s7_rec in top_s7:
        for s2_rec in top_s2:
            returns = reference_s2_returns(ctx, s7_rec["returns_obj"], json.loads(s2_rec["config_json"]))
            label = f"COMBO_REF S7+S2 | {s7_rec['label']} | {s2_rec['label']}"
            combo_items.append(
                add_record(
                    records,
                    evaluate_returns(returns, label),
                    family="combo_ref_s7_s2",
                    variant_bucket="invalid_reference",
                    config={"s7": json.loads(s7_rec["config_json"]), "s2": json.loads(s2_rec["config_json"])},
                    issue_ids=["return_level_scaling", "mismatched_stoploss_weights", "s7_drawdown_controller", "s2_stateful_stoploss"],
                    regime_source="none",
                    returns=returns,
                )
            )
    family_records["combo_ref_s7_s2"] = combo_items

    fullstack_items: List[Dict[str, Any]] = []
    s1_nonpit = select_top_records(family_records.get("s1_ref_nonpit", []), top_k)
    s3_top = select_top_records(family_records["s3_ref"], top_k)
    srb_nonpit = select_top_records(family_records.get("srb_ref_nonpit", []), top_k)
    for s1_rec in s1_nonpit:
        for s3_rec in s3_top:
            for srb_rec in srb_nonpit:
                for s2_rec in top_s2:
                    srb_cfg = json.loads(srb_rec["config_json"])
                    s3_cfg = json.loads(s3_rec["config_json"])
                    s1_cfg = json.loads(s1_rec["config_json"])
                    s2_cfg = json.loads(s2_rec["config_json"])
                    r_srb = reference_srb_returns(ctx, ctx.nonpit_regime, srb_cfg)
                    r_s3 = reference_s3_returns(ctx.w6, ctx.w7, r_srb.to_frame("return"), r_srb.to_frame("return"), s3_cfg)
                    r_s1 = reference_s1_returns(r_s3, ctx.nonpit_regime, s1_cfg)
                    r_full = reference_s2_returns(ctx, r_s1, s2_cfg)
                    label = "FULLSTACK_REF nonpit"
                    fullstack_items.append(
                        add_record(
                            records,
                            evaluate_returns(r_full, label),
                            family="fullstack_ref_nonpit",
                            variant_bucket="invalid_reference",
                            config={"s1": s1_cfg, "s3": s3_cfg, "srb": srb_cfg, "s2": s2_cfg},
                            issue_ids=["nonpit_regime", "return_level_scaling", "mismatched_stoploss_weights", "s1_official_vol_target", "s3_conviction_controller", "srb_regime_budget", "s2_stateful_stoploss"],
                            regime_source="nonpit",
                            returns=r_full,
                        )
                    )
    family_records["fullstack_ref_nonpit"] = fullstack_items
    return family_records


def run_paper_safe_suite(
    ctx: MarketContext,
    grids: Dict[str, List[Dict[str, Any]]],
    top_k: int,
    borrow_spread_bps: float,
    records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    family_records: Dict[str, List[Dict[str, Any]]] = {}

    if ctx.pit_regime is None:
        print("[WARNING] PIT regime unavailable. Paper-safe regime-based families will be skipped.")

    s7_items: List[Dict[str, Any]] = []
    for cfg in grids["s7_safe"]:
        returns, weights, diagnostics = simulate_paper_safe_strategy(
            ctx,
            label="S7_SAFE",
            regime=None,
            borrow_spread_bps=borrow_spread_bps,
            s7_cfg=cfg,
        )
        label = (
            f"S7_SAFE dd0={cfg['dd0']:.2f} dd3={cfg['dd3']:.2f} "
            f"dd6={cfg['dd6']:.2f} dd9={cfg['dd9']:.2f} "
            f"{'levered' if cfg['allow_leverage'] else 'longonly'}"
        )
        s7_items.append(
            add_record(
                records,
                evaluate_returns(returns, label),
                family="s7_safe",
                variant_bucket="paper_safe",
                config=cfg,
                issue_ids=["s7_drawdown_controller"],
                regime_source="none",
                returns=returns,
                weights=weights,
                diagnostics=diagnostics,
            )
        )
    family_records["s7_safe"] = s7_items

    s2_items: List[Dict[str, Any]] = []
    for cfg in grids["s2_safe"]:
        returns, weights, diagnostics = simulate_paper_safe_strategy(
            ctx,
            label="S2_SAFE",
            regime=None,
            borrow_spread_bps=borrow_spread_bps,
            s2_cfg=cfg,
        )
        label = f"S2_SAFE sl={cfg['sl_thresh']} re={cfg['reentry_mode']} post={cfg['post_stop_fraction']:.2f}"
        s2_items.append(
            add_record(
                records,
                evaluate_returns(returns, label),
                family="s2_safe",
                variant_bucket="paper_safe",
                config=cfg,
                issue_ids=["s2_stateful_stoploss"],
                regime_source="none",
                returns=returns,
                weights=weights,
                diagnostics=diagnostics,
            )
        )
    family_records["s2_safe"] = s2_items

    if ctx.pit_regime is not None:
        srb_items: List[Dict[str, Any]] = []
        for cfg in grids["srb_safe"]:
            returns, weights, diagnostics = simulate_paper_safe_strategy(
                ctx,
                label="SRB_SAFE",
                regime=ctx.pit_regime,
                borrow_spread_bps=borrow_spread_bps,
                srb_cfg=cfg,
            )
            label = f"SRB_SAFE bull={cfg['bull_mult']:.2f} crisis={cfg['crisis_mult']:.2f} minBIL={cfg['min_bil']:.0%}"
            srb_items.append(
                add_record(
                    records,
                    evaluate_returns(returns, label),
                    family="srb_safe",
                    variant_bucket="paper_safe",
                    config=cfg,
                    issue_ids=["srb_regime_budget"],
                    regime_source="pit",
                    returns=returns,
                    weights=weights,
                    diagnostics=diagnostics,
                )
            )
        family_records["srb_safe"] = srb_items

        s3_items: List[Dict[str, Any]] = []
        for cfg in grids["s3_safe"]:
            returns, weights, diagnostics = simulate_paper_safe_strategy(
                ctx,
                label="S3_SAFE",
                regime=None,
                borrow_spread_bps=borrow_spread_bps,
                s3_cfg=cfg,
            )
            label = f"S3_SAFE mode={cfg['mode']} hi={cfg['high']:.2f} lo={cfg['low']:.2f}"
            s3_items.append(
                add_record(
                    records,
                    evaluate_returns(returns, label),
                    family="s3_safe",
                    variant_bucket="paper_safe",
                    config=cfg,
                    issue_ids=["s3_conviction_controller"],
                    regime_source="none",
                    returns=returns,
                    weights=weights,
                    diagnostics=diagnostics,
                )
            )
        family_records["s3_safe"] = s3_items

        s1_items: List[Dict[str, Any]] = []
        for cfg in grids["s1_safe"]:
            returns, weights, diagnostics = simulate_paper_safe_strategy(
                ctx,
                label="S1_SAFE",
                regime=ctx.pit_regime,
                borrow_spread_bps=borrow_spread_bps,
                s1_cfg=cfg,
            )
            label = f"S1_SAFE bull={cfg['bull_scale']:.2f} crisis={cfg['crisis_scale']:.2f} lb={cfg['lookback']}"
            s1_items.append(
                add_record(
                    records,
                    evaluate_returns(returns, label),
                    family="s1_safe",
                    variant_bucket="paper_safe",
                    config=cfg,
                    issue_ids=["s1_official_vol_target"],
                    regime_source="pit",
                    returns=returns,
                    weights=weights,
                    diagnostics=diagnostics,
                )
            )
        family_records["s1_safe"] = s1_items

        top_s7 = select_top_records(family_records["s7_safe"], top_k)
        top_s2 = select_top_records(family_records["s2_safe"], top_k)
        combo_s7_s2: List[Dict[str, Any]] = []
        for s7_rec in top_s7:
            for s2_rec in top_s2:
                returns, weights, diagnostics = simulate_paper_safe_strategy(
                    ctx,
                    label="COMBO_SAFE_S7_S2",
                    regime=None,
                    borrow_spread_bps=borrow_spread_bps,
                    s7_cfg=json.loads(s7_rec["config_json"]),
                    s2_cfg=json.loads(s2_rec["config_json"]),
                )
                combo_s7_s2.append(
                    add_record(
                        records,
                        evaluate_returns(returns, f"COMBO_SAFE S7+S2 | {s7_rec['label']} | {s2_rec['label']}"),
                        family="combo_safe_s7_s2",
                        variant_bucket="paper_safe",
                        config={"s7": json.loads(s7_rec["config_json"]), "s2": json.loads(s2_rec["config_json"])},
                        issue_ids=["s7_drawdown_controller", "s2_stateful_stoploss"],
                        regime_source="none",
                        returns=returns,
                        weights=weights,
                        diagnostics=diagnostics,
                    )
                )
        family_records["combo_safe_s7_s2"] = combo_s7_s2

        top_s3 = select_top_records(family_records["s3_safe"], top_k)
        top_srb = select_top_records(family_records["srb_safe"], top_k)
        combo_full: List[Dict[str, Any]] = []
        for s3_rec in top_s3:
            for srb_rec in top_srb:
                for s1_rec in select_top_records(family_records["s1_safe"], top_k):
                    for s2_rec in top_s2:
                        returns, weights, diagnostics = simulate_paper_safe_strategy(
                            ctx,
                            label="FULLSTACK_SAFE",
                            regime=ctx.pit_regime,
                            borrow_spread_bps=borrow_spread_bps,
                            s3_cfg=json.loads(s3_rec["config_json"]),
                            srb_cfg=json.loads(srb_rec["config_json"]),
                            s1_cfg=json.loads(s1_rec["config_json"]),
                            s2_cfg=json.loads(s2_rec["config_json"]),
                        )
                        combo_full.append(
                            add_record(
                                records,
                                evaluate_returns(returns, "FULLSTACK_SAFE PIT"),
                                family="fullstack_safe",
                                variant_bucket="paper_safe",
                                config={
                                    "s3": json.loads(s3_rec["config_json"]),
                                    "srb": json.loads(srb_rec["config_json"]),
                                    "s1": json.loads(s1_rec["config_json"]),
                                    "s2": json.loads(s2_rec["config_json"]),
                                },
                                issue_ids=["s3_conviction_controller", "srb_regime_budget", "s1_official_vol_target", "s2_stateful_stoploss"],
                                regime_source="pit",
                                returns=returns,
                                weights=weights,
                                diagnostics=diagnostics,
                            )
                        )
        family_records["fullstack_safe"] = combo_full

        combo_unified: List[Dict[str, Any]] = []
        for s7_rec in top_s7:
            for s3_rec in top_s3:
                for srb_rec in top_srb:
                    for s1_rec in select_top_records(family_records["s1_safe"], top_k):
                        for s2_rec in top_s2:
                            returns, weights, diagnostics = simulate_paper_safe_strategy(
                                ctx,
                                label="UNIFIED_SAFE",
                                regime=ctx.pit_regime,
                                borrow_spread_bps=borrow_spread_bps,
                                s7_cfg=json.loads(s7_rec["config_json"]),
                                s3_cfg=json.loads(s3_rec["config_json"]),
                                srb_cfg=json.loads(srb_rec["config_json"]),
                                s1_cfg=json.loads(s1_rec["config_json"]),
                                s2_cfg=json.loads(s2_rec["config_json"]),
                            )
                            combo_unified.append(
                                add_record(
                                    records,
                                    evaluate_returns(returns, "UNIFIED_SAFE PIT"),
                                    family="unified_safe",
                                    variant_bucket="paper_safe",
                                    config={
                                        "s7": json.loads(s7_rec["config_json"]),
                                        "s3": json.loads(s3_rec["config_json"]),
                                        "srb": json.loads(srb_rec["config_json"]),
                                        "s1": json.loads(s1_rec["config_json"]),
                                        "s2": json.loads(s2_rec["config_json"]),
                                    },
                                    issue_ids=["s7_drawdown_controller", "s3_conviction_controller", "srb_regime_budget", "s1_official_vol_target", "s2_stateful_stoploss"],
                                    regime_source="pit",
                                    returns=returns,
                                    weights=weights,
                                    diagnostics=diagnostics,
                                )
                            )
        family_records["unified_safe"] = combo_unified

    return family_records


def safe_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for record in records:
        row = {
            key: value
            for key, value in record.items()
            if key not in {"returns_obj", "weights_obj", "diagnostics_obj"}
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(
        by=["triple", "return", "sharpe", "mdd"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    return frame


def family_best_summary(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    rows = []
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_family.setdefault(record["family"], []).append(record)
    for family, items in by_family.items():
        best = select_top_records(items, 1)[0]
        rows.append(
            {
                "family": family,
                "variant_bucket": best["variant_bucket"],
                "label": best["label"],
                "sharpe": best["sharpe"],
                "return": best["return"],
                "mdd": best["mdd"],
                "triple": best["triple"],
                "issue_ids": best["issue_ids"],
                "regime_source": best["regime_source"],
                "config_json": best["config_json"],
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["triple", "return", "sharpe"],
        ascending=[False, False, False],
    )


def build_issue_comparison(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    promotable_map = {
        "s7_drawdown_controller": ("s7_ref", "s7_safe"),
        "s3_conviction_controller": ("s3_ref", "s3_safe"),
        "srb_regime_budget": ("srb_ref_nonpit", "srb_safe"),
        "s1_official_vol_target": ("s1_ref_nonpit", "s1_safe"),
        "s2_stateful_stoploss": ("s2_ref", "s2_safe"),
    }
    for issue in ISSUE_REGISTRY:
        invalid_best = None
        safe_best = None
        if issue["bucket"] == "promotable" and issue["issue_id"] in promotable_map:
            invalid_family, safe_family = promotable_map[issue["issue_id"]]
            invalid_best = select_top_records(
                [r for r in records if r["family"] == invalid_family],
                1,
            )
            safe_best = select_top_records(
                [r for r in records if r["family"] == safe_family],
                1,
            )
            invalid_best = invalid_best[0] if invalid_best else None
            safe_best = safe_best[0] if safe_best else None
        else:
            invalid_candidates = [r for r in records if issue["issue_id"] in r["issue_ids"].split(",")]
            invalid_best = select_top_records(invalid_candidates, 1)
            invalid_best = invalid_best[0] if invalid_best else None

        rows.append(
            {
                "issue_id": issue["issue_id"],
                "bucket": issue["bucket"],
                "title": issue["title"],
                "invalid_family": invalid_best["family"] if invalid_best else "",
                "invalid_label": invalid_best["label"] if invalid_best else "",
                "invalid_sharpe": invalid_best["sharpe"] if invalid_best else np.nan,
                "invalid_return": invalid_best["return"] if invalid_best else np.nan,
                "invalid_mdd": invalid_best["mdd"] if invalid_best else np.nan,
                "safe_family": safe_best["family"] if safe_best else "",
                "safe_label": safe_best["label"] if safe_best else "",
                "safe_sharpe": safe_best["sharpe"] if safe_best else np.nan,
                "safe_return": safe_best["return"] if safe_best else np.nan,
                "safe_mdd": safe_best["mdd"] if safe_best else np.nan,
            }
        )
    return pd.DataFrame(rows)


def save_top_traces(out_dir: Path, ranked_records: Sequence[Dict[str, Any]], limit: int) -> None:
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    for rank, record in enumerate(ranked_records[:limit], start=1):
        trace_dir = traces_dir / f"{rank:02d}_{record['family']}"
        trace_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(record.get("returns_obj"), pd.Series):
            record["returns_obj"].to_csv(trace_dir / "returns.csv", header=True)
        if isinstance(record.get("weights_obj"), pd.DataFrame):
            record["weights_obj"].to_csv(trace_dir / "weights.csv")
        if isinstance(record.get("diagnostics_obj"), pd.DataFrame):
            record["diagnostics_obj"].to_csv(trace_dir / "diagnostics.csv")
        meta = {
            key: value
            for key, value in record.items()
            if key not in {"returns_obj", "weights_obj", "diagnostics_obj"}
        }
        with open(trace_dir / "meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2, default=_json_default)


def build_context(out_dir: Path, refresh_data: bool, refresh_regime: bool = False) -> MarketContext:
    w6 = ensure_normalized_weights(load_first_existing(R6_WEIGHT_PATHS))
    w7 = ensure_normalized_weights(load_first_existing(R7_WEIGHT_PATHS))
    r6 = load_series_first_existing(R6_RETURN_PATHS)
    r7 = load_series_first_existing(R7_RETURN_PATHS)

    common_idx = w6.index.intersection(w7.index).intersection(r6.index).intersection(r7.index)
    common_idx = pd.DatetimeIndex(sorted(common_idx))
    w6 = w6.loc[common_idx]
    w7 = w7.loc[common_idx]
    r6 = r6.loc[common_idx]
    r7 = r7.loc[common_idx]
    r_base = ((r6 + r7) / 2.0).rename("return")
    assets = list(w6.columns)
    bil_col = "BIL" if "BIL" in assets else assets[-1]

    daily = download_daily_returns(
        tickers=assets,
        start_date=common_idx[0].to_period("M").to_timestamp(how="start"),
        end_date=common_idx[-1],
        cache_path=out_dir / "cache" / "daily_returns.csv",
        refresh=refresh_data,
    ).reindex(columns=assets).fillna(0.0)
    daily_by_month = build_daily_by_month(daily, common_idx)

    pit_regime = shift_regime_to_decision_time(maybe_generate_pit_regime(force=refresh_regime), common_idx)
    nonpit_regime = shift_regime_to_decision_time(load_regime_frame(NONPIT_REGIME_PATHS), common_idx)

    return MarketContext(
        assets=assets,
        bil_col=bil_col,
        month_ends=common_idx,
        w6=w6,
        w7=w7,
        r6=r6,
        r7=r7,
        r_base=r_base,
        daily_returns=daily,
        daily_by_month=daily_by_month,
        pit_regime=pit_regime,
        nonpit_regime=nonpit_regime,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 18 paper-safe ablation runner")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--refresh-regime", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run a smaller smoke-test grid.")
    parser.add_argument("--top-k", type=int, default=3, help="Top K single-family configs used for combo expansion.")
    parser.add_argument("--borrow-spread-bps", type=float, default=75.0, help="Annual borrowing spread in bps for levered paper-safe variants.")
    parser.add_argument("--save-top", type=int, default=12, help="Number of top traces to export.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Phase 18 paper-safe ablation")
    print("=" * 88)
    print(f"[INFO] Output directory: {args.out_dir}")
    print(f"[INFO] Mode: {'quick' if args.quick else 'full'}")

    ctx = build_context(args.out_dir, args.refresh_data, args.refresh_regime)
    print(f"[INFO] Months: {len(ctx.month_ends)} | Assets: {ctx.assets}")
    print(f"[INFO] PIT regime available: {ctx.pit_regime is not None}")
    print(f"[INFO] non-PIT regime available: {ctx.nonpit_regime is not None}")

    grids = quick_grids() if args.quick else full_grids()
    records: List[Dict[str, Any]] = []

    invalid_family_records = run_invalid_reference_suite(ctx, grids, args.top_k, records)
    paper_safe_family_records = run_paper_safe_suite(ctx, grids, args.top_k, args.borrow_spread_bps, records)

    all_df = safe_frame(records)
    invalid_df = all_df[all_df["variant_bucket"] == "invalid_reference"].copy()
    safe_df = all_df[all_df["variant_bucket"] == "paper_safe"].copy()
    family_df = family_best_summary(records)
    issue_df = pd.DataFrame(ISSUE_REGISTRY)
    must_remove_df = issue_df[issue_df["bucket"] == "must_remove"].copy()
    promotable_df = issue_df[issue_df["bucket"] == "promotable"].copy()
    comparison_df = build_issue_comparison(records)

    all_df.to_csv(args.out_dir / "all_experiments.csv", index=False)
    invalid_df.to_csv(args.out_dir / "invalid_reference_leaderboard.csv", index=False)
    safe_df.to_csv(args.out_dir / "paper_safe_leaderboard.csv", index=False)
    family_df.to_csv(args.out_dir / "family_summary.csv", index=False)
    issue_df.to_csv(args.out_dir / "issue_registry.csv", index=False)
    must_remove_df.to_csv(args.out_dir / "must_remove_issues.csv", index=False)
    promotable_df.to_csv(args.out_dir / "logicizable_issues.csv", index=False)
    comparison_df.to_csv(args.out_dir / "issue_comparison.csv", index=False)

    selected = {
        "invalid_reference": {
            family: [
                {
                    key: value
                    for key, value in record.items()
                    if key not in {"returns_obj", "weights_obj", "diagnostics_obj"}
                }
                for record in select_top_records(items, args.top_k)
            ]
            for family, items in invalid_family_records.items()
        },
        "paper_safe": {
            family: [
                {
                    key: value
                    for key, value in record.items()
                    if key not in {"returns_obj", "weights_obj", "diagnostics_obj"}
                }
                for record in select_top_records(items, args.top_k)
            ]
            for family, items in paper_safe_family_records.items()
        },
    }
    with open(args.out_dir / "selected_top_configs.json", "w", encoding="utf-8") as handle:
        json.dump(selected, handle, ensure_ascii=False, indent=2, default=_json_default)

    top_invalid = select_top_records([r for r in records if r["variant_bucket"] == "invalid_reference"], 1)
    top_safe = select_top_records([r for r in records if r["variant_bucket"] == "paper_safe"], 1)
    if top_invalid:
        with open(args.out_dir / "best_invalid_reference.json", "w", encoding="utf-8") as handle:
            json.dump(
                {k: v for k, v in top_invalid[0].items() if k not in {"returns_obj", "weights_obj", "diagnostics_obj"}},
                handle,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )
    if top_safe:
        with open(args.out_dir / "best_paper_safe.json", "w", encoding="utf-8") as handle:
            json.dump(
                {k: v for k, v in top_safe[0].items() if k not in {"returns_obj", "weights_obj", "diagnostics_obj"}},
                handle,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )

    save_top_traces(args.out_dir, select_top_records(records, args.save_top), args.save_top)

    print("\nTop invalid-reference result")
    if top_invalid:
        best = top_invalid[0]
        print(f"  {best['label']} | Sh={best['sharpe']:.3f} Ret={best['return']:.2%} MDD={best['mdd']:.2%}")

    print("\nTop paper-safe result")
    if top_safe:
        best = top_safe[0]
        print(f"  {best['label']} | Sh={best['sharpe']:.3f} Ret={best['return']:.2%} MDD={best['mdd']:.2%}")

    print(f"\n[INFO] Saved full outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
