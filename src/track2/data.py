"""Data validation, causal slicing, and shared eligibility rules."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _monthly_index(index: pd.Index) -> pd.PeriodIndex:
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Expected a DatetimeIndex or monthly PeriodIndex.")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_period("M")


def validate_total_return_frame(returns: pd.DataFrame) -> None:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame.")
    if returns.empty:
        raise ValueError("returns cannot be empty.")
    if returns.columns.duplicated().any():
        raise ValueError("Asset columns must be unique.")
    periods = _monthly_index(returns.index)
    if periods.duplicated().any():
        raise ValueError("Return frame contains duplicate monthly periods.")
    if not periods.is_monotonic_increasing:
        raise ValueError("Return frame must be sorted chronologically.")
    values = returns.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Return frame contains infinite values.")
    finite_values = values[np.isfinite(values)]
    if finite_values.size and (finite_values <= -1.0).any():
        raise ValueError("Simple total returns cannot be less than or equal to -100%.")


def causal_history(frame: pd.DataFrame, decision_period: object) -> pd.DataFrame:
    """Return only observations with monthly period strictly before a decision."""

    periods = _monthly_index(frame.index)
    target = pd.Period(decision_period, freq="M")
    return frame.loc[periods < target].copy()


def eligibility_mask(
    returns: pd.DataFrame,
    decision_period: object,
    *,
    minimum_causal_months: int = 36,
    tradable_at_decision: pd.Series | None = None,
    tradable_at_execution: pd.Series | None = None,
    stale_price: pd.Series | None = None,
) -> pd.Series:
    """Build one shared asset mask from strictly causal return history."""

    if minimum_causal_months <= 0:
        raise ValueError("minimum_causal_months must be positive.")
    validate_total_return_frame(returns)
    history = causal_history(returns, decision_period)
    counts = history.notna().sum(axis=0)
    eligible = counts >= minimum_causal_months
    if not history.empty:
        eligible &= history.iloc[-1].notna()
    else:
        eligible &= False

    def align_flag(flag: pd.Series | None, *, default: bool, name: str) -> pd.Series:
        if flag is None:
            return pd.Series(default, index=returns.columns, dtype=bool)
        if not isinstance(flag, pd.Series):
            raise TypeError(f"{name} must be a pandas Series.")
        if set(flag.index) != set(returns.columns):
            raise ValueError(f"{name} must contain exactly the return-frame assets.")
        if flag.isna().any():
            raise ValueError(f"{name} cannot contain missing values.")
        return flag.reindex(returns.columns).astype(bool)

    eligible &= align_flag(
        tradable_at_decision,
        default=True,
        name="tradable_at_decision",
    )
    eligible &= align_flag(
        tradable_at_execution,
        default=True,
        name="tradable_at_execution",
    )
    eligible &= ~align_flag(stale_price, default=False, name="stale_price")
    return eligible.astype(bool)


def common_finite_months(
    strategy_returns: Mapping[str, pd.Series],
) -> pd.Series:
    """Return a common finite-month mask; never zero-fill a strategy."""

    if not strategy_returns:
        raise ValueError("At least one strategy return series is required.")
    frame = pd.concat(strategy_returns, axis=1, join="outer").sort_index()
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(
        np.isfinite(numeric.to_numpy(dtype=float)),
        index=numeric.index,
        columns=numeric.columns,
    )
    return finite.all(axis=1).rename("common_finite_month")
