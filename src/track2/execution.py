"""Exact drift, turnover, linear cost, and self-financing wealth accounting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


WEIGHT_TOLERANCE = 1.0e-10


def _validated_weights(weights: object, name: str) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values.")
    if (array < -WEIGHT_TOLERANCE).any():
        raise ValueError(f"{name} violates the long-only constraint.")
    if not np.isclose(array.sum(), 1.0, atol=WEIGHT_TOLERANCE, rtol=0.0):
        raise ValueError(f"{name} must sum to one, got {array.sum():.12f}.")
    clipped = np.clip(array, 0.0, None)
    return clipped / clipped.sum()


def drift_weights(post_trade_weights: object, asset_returns: object) -> np.ndarray:
    """Drift post-trade weights through one holding-period total return vector."""

    weights = _validated_weights(post_trade_weights, "post_trade_weights")
    returns = np.asarray(asset_returns, dtype=np.float64)
    if returns.shape != weights.shape:
        raise ValueError("asset_returns must have the same shape as post_trade_weights.")
    if not np.isfinite(returns).all():
        raise ValueError("asset_returns contains non-finite values.")
    if (returns <= -1.0).any():
        raise ValueError("Simple asset returns cannot be less than or equal to -100%.")

    grown = weights * (1.0 + returns)
    portfolio_gross = float(grown.sum())
    if portfolio_gross <= 0.0:
        raise ValueError("Holding-period gross wealth must be positive.")
    return grown / portfolio_gross


def one_way_turnover(pre_trade_weights: object, post_trade_weights: object) -> float:
    pre = _validated_weights(pre_trade_weights, "pre_trade_weights")
    post = _validated_weights(post_trade_weights, "post_trade_weights")
    if pre.shape != post.shape:
        raise ValueError("Pre- and post-trade weights must have the same shape.")
    return float(0.5 * np.abs(post - pre).sum())


@dataclass(frozen=True)
class ResearchLinearCost:
    """All-in cost per 100% of one-way portfolio turnover."""

    bps: float = 10.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.bps) or not 0.0 <= self.bps < 10_000.0:
            raise ValueError("bps must be finite and in [0, 10000).")

    @property
    def rate(self) -> float:
        return float(self.bps / 10_000.0)


@dataclass(frozen=True)
class RebalanceResult:
    nav_pre: float
    nav_post: float
    pre_trade_weights: np.ndarray
    post_trade_weights: np.ndarray
    trade_notional: np.ndarray
    gross_notional_traded: float
    one_way_turnover: float
    cost_amount: float
    cost_fraction: float
    self_financing_residual: float


@dataclass(frozen=True)
class HoldingPeriodResult:
    nav_start: float
    nav_end: float
    post_trade_weights: np.ndarray
    pre_trade_weights_next: np.ndarray
    asset_returns: np.ndarray
    portfolio_gross_return: float


def execute_rebalance(
    nav_pre: float,
    pre_trade_weights: object,
    target_post_trade_weights: object,
    cost_model: ResearchLinearCost | None = None,
    *,
    tolerance: float = 1.0e-12,
    maximum_iterations: int = 200,
) -> RebalanceResult:
    """Solve exact dollar trades when targets are defined on post-cost NAV.

    The scalar fixed point is

    ``cost = rate * 0.5 * sum(abs((nav_pre - cost) * target - nav_pre * pre))``.
    """

    if not np.isfinite(nav_pre) or nav_pre <= 0.0:
        raise ValueError("nav_pre must be finite and positive.")
    if tolerance <= 0.0 or maximum_iterations <= 0:
        raise ValueError("Solver tolerance and iteration count must be positive.")

    pre = _validated_weights(pre_trade_weights, "pre_trade_weights")
    target = _validated_weights(target_post_trade_weights, "target_post_trade_weights")
    if pre.shape != target.shape:
        raise ValueError("Pre-trade and target weights must have the same shape.")
    model = cost_model or ResearchLinearCost(0.0)

    def residual(cost: float) -> float:
        nav_post = nav_pre - cost
        trades = nav_post * target - nav_pre * pre
        implied_cost = model.rate * 0.5 * float(np.abs(trades).sum())
        return cost - implied_cost

    lower = 0.0
    lower_residual = residual(lower)
    if abs(lower_residual) <= tolerance * nav_pre:
        cost = 0.0
    else:
        upper = nav_pre * (1.0 - 1.0e-12)
        upper_residual = residual(upper)
        if lower_residual > 0.0 or upper_residual < 0.0:
            raise RuntimeError("Could not bracket the self-financing cost fixed point.")
        for _ in range(maximum_iterations):
            midpoint = 0.5 * (lower + upper)
            midpoint_residual = residual(midpoint)
            if abs(midpoint_residual) <= tolerance * nav_pre:
                lower = upper = midpoint
                break
            if midpoint_residual > 0.0:
                upper = midpoint
            else:
                lower = midpoint
        cost = 0.5 * (lower + upper)

    nav_post = nav_pre - cost
    if nav_post <= 0.0:
        raise RuntimeError("Trading cost exhausted NAV.")
    trades = nav_post * target - nav_pre * pre
    gross_notional = float(np.abs(trades).sum())
    turnover = gross_notional / (2.0 * nav_pre)
    identity_residual = float(trades.sum() + cost)
    if abs(identity_residual) > max(tolerance * nav_pre * 10.0, 1.0e-10):
        raise RuntimeError(
            f"Self-financing identity failed with residual {identity_residual:.12g}."
        )
    implied_cost = model.rate * turnover * nav_pre
    if not np.isclose(implied_cost, cost, atol=tolerance * nav_pre * 10.0, rtol=1.0e-9):
        raise RuntimeError("Cost fixed point did not converge to the requested tolerance.")

    return RebalanceResult(
        nav_pre=float(nav_pre),
        nav_post=float(nav_post),
        pre_trade_weights=pre,
        post_trade_weights=target,
        trade_notional=trades,
        gross_notional_traded=gross_notional,
        one_way_turnover=turnover,
        cost_amount=float(cost),
        cost_fraction=float(cost / nav_pre),
        self_financing_residual=identity_residual,
    )


def advance_holding_period(
    nav_post: float,
    post_trade_weights: object,
    asset_returns: object,
) -> HoldingPeriodResult:
    if not np.isfinite(nav_post) or nav_post <= 0.0:
        raise ValueError("nav_post must be finite and positive.")
    weights = _validated_weights(post_trade_weights, "post_trade_weights")
    returns = np.asarray(asset_returns, dtype=np.float64)
    next_pre = drift_weights(weights, returns)
    portfolio_return = float(weights @ returns)
    gross = 1.0 + portfolio_return
    if gross <= 0.0:
        raise ValueError("Portfolio gross wealth must remain positive.")
    return HoldingPeriodResult(
        nav_start=float(nav_post),
        nav_end=float(nav_post * gross),
        post_trade_weights=weights,
        pre_trade_weights_next=next_pre,
        asset_returns=returns,
        portfolio_gross_return=portfolio_return,
    )
