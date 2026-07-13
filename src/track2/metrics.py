"""Metric definitions for net portfolio returns and explicit academic RF series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _finite_returns(values: object, name: str = "returns") -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values.")
    if (array <= -1.0).any():
        raise ValueError(f"{name} contains a return less than or equal to -100%.")
    return array


def annualized_return(returns: object, periods_per_year: int = 12) -> float:
    values = _finite_returns(returns)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    total_gross = float(np.prod(1.0 + values))
    return total_gross ** (periods_per_year / values.size) - 1.0


def annualized_volatility(returns: object, periods_per_year: int = 12) -> float:
    values = _finite_returns(returns)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1) * np.sqrt(periods_per_year))


def excess_sharpe(
    returns: pd.Series,
    academic_risk_free_returns: pd.Series,
    *,
    periods_per_year: int = 12,
) -> float:
    """Compute standard arithmetic excess-return Sharpe on matched periods."""

    if not isinstance(returns, pd.Series) or not isinstance(academic_risk_free_returns, pd.Series):
        raise TypeError("returns and academic_risk_free_returns must be pandas Series.")
    if not returns.index.equals(academic_risk_free_returns.index):
        raise ValueError("Portfolio and academic RF returns must have the exact same index.")
    portfolio = _finite_returns(returns.to_numpy(), "returns")
    risk_free = _finite_returns(
        academic_risk_free_returns.to_numpy(),
        "academic_risk_free_returns",
    )
    excess = portfolio - risk_free
    if excess.size < 2:
        raise ValueError("At least two excess-return observations are required.")
    volatility = float(np.std(excess, ddof=1))
    if volatility <= 0.0:
        raise ValueError("Excess-return volatility must be positive.")
    return float(np.mean(excess) / volatility * np.sqrt(periods_per_year))


def wealth_index(returns: object) -> np.ndarray:
    values = _finite_returns(returns)
    return np.cumprod(1.0 + values)


def drawdown_series(returns: object) -> np.ndarray:
    wealth = wealth_index(returns)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))
    return wealth / running_peak[1:] - 1.0


def maximum_drawdown(returns: object) -> float:
    return float(np.min(drawdown_series(returns)))


def expected_shortfall(returns: object, alpha: float = 0.95) -> float:
    """Return positive expected loss in the worst ``1-alpha`` observations."""

    values = _finite_returns(returns)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    losses = -values
    value_at_risk = float(np.quantile(losses, alpha, method="linear"))
    tail = losses[losses >= value_at_risk]
    if tail.size == 0:
        raise RuntimeError("Expected-shortfall tail is empty.")
    return float(np.mean(tail))


def conditional_drawdown_at_risk(returns: object, alpha: float = 0.95) -> float:
    """Return positive average drawdown loss beyond its alpha quantile."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    drawdown_losses = -drawdown_series(returns)
    threshold = float(np.quantile(drawdown_losses, alpha, method="linear"))
    tail = drawdown_losses[drawdown_losses >= threshold]
    if tail.size == 0:
        raise RuntimeError("CDaR tail is empty.")
    return float(np.mean(tail))


def crra_utility(gross_wealth: object, gamma: float = 5.0) -> np.ndarray:
    gross = np.asarray(gross_wealth, dtype=np.float64)
    if gross.ndim != 1 or gross.size == 0:
        raise ValueError("gross_wealth must be a non-empty one-dimensional array.")
    if not np.isfinite(gross).all() or (gross <= 0.0).any():
        raise ValueError("CRRA gross wealth must be finite and strictly positive.")
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive.")
    if np.isclose(gamma, 1.0):
        return np.log(gross)
    return (np.power(gross, 1.0 - gamma) - 1.0) / (1.0 - gamma)


def monthly_certainty_equivalent(returns: object, gamma: float = 5.0) -> float:
    values = _finite_returns(returns)
    gross = 1.0 + values
    if np.isclose(gamma, 1.0):
        equivalent_gross = float(np.exp(np.mean(np.log(gross))))
    else:
        moment = float(np.mean(np.power(gross, 1.0 - gamma)))
        if moment <= 0.0:
            raise ValueError("CRRA certainty-equivalent moment must be positive.")
        equivalent_gross = moment ** (1.0 / (1.0 - gamma))
    return equivalent_gross - 1.0


def annualized_certainty_equivalent(
    returns: object,
    gamma: float = 5.0,
    periods_per_year: int = 12,
) -> float:
    monthly = monthly_certainty_equivalent(returns, gamma=gamma)
    return (1.0 + monthly) ** periods_per_year - 1.0


@dataclass(frozen=True)
class MetricSummary:
    observations: int
    annual_return: float
    annual_volatility: float
    academic_rf_excess_sharpe: float
    maximum_drawdown: float
    expected_shortfall_95: float
    cdar_95: float
    annual_crra_ce: float


def summarize_metrics(
    returns: pd.Series,
    academic_risk_free_returns: pd.Series,
    *,
    gamma: float = 5.0,
    periods_per_year: int = 12,
) -> MetricSummary:
    values = _finite_returns(returns.to_numpy())
    return MetricSummary(
        observations=values.size,
        annual_return=annualized_return(values, periods_per_year),
        annual_volatility=annualized_volatility(values, periods_per_year),
        academic_rf_excess_sharpe=excess_sharpe(
            returns,
            academic_risk_free_returns,
            periods_per_year=periods_per_year,
        ),
        maximum_drawdown=maximum_drawdown(values),
        expected_shortfall_95=expected_shortfall(values, alpha=0.95),
        cdar_95=conditional_drawdown_at_risk(values, alpha=0.95),
        annual_crra_ce=annualized_certainty_equivalent(
            values,
            gamma=gamma,
            periods_per_year=periods_per_year,
        ),
    )
