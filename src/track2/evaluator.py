"""Shared self-financing evaluator for candidate and benchmark target weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .execution import ResearchLinearCost, advance_holding_period, execute_rebalance


@dataclass(frozen=True)
class PortfolioConstraints:
    default_non_cash_asset_cap: float = 0.35
    cash_asset: str = "BIL"
    cash_asset_cap: float = 0.35
    group_assets: Mapping[str, Sequence[str]] = field(default_factory=dict)
    group_caps: Mapping[str, float] = field(default_factory=dict)
    tolerance: float = 1.0e-8

    def validate(self, weights: pd.Series) -> dict[str, float]:
        if weights.index.duplicated().any():
            raise ValueError("Weight labels must be unique.")
        values = weights.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Target weights contain non-finite values.")

        budget_error = abs(float(values.sum()) - 1.0)
        minimum_weight = float(values.min())
        maximum_excess = 0.0
        for asset, weight in weights.items():
            cap = self.cash_asset_cap if asset == self.cash_asset else self.default_non_cash_asset_cap
            maximum_excess = max(maximum_excess, float(weight) - cap)

        group_excess = 0.0
        for group, assets in self.group_assets.items():
            if group not in self.group_caps:
                raise ValueError(f"Missing cap for group {group!r}.")
            missing = [asset for asset in assets if asset not in weights.index]
            if missing:
                raise ValueError(f"Group {group!r} contains unknown assets: {missing}")
            group_weight = float(weights.loc[list(assets)].sum())
            group_excess = max(group_excess, group_weight - float(self.group_caps[group]))

        residuals = {
            "budget_abs": budget_error,
            "weight_lower_violation": max(0.0, -minimum_weight),
            "asset_cap_violation": max(0.0, maximum_excess),
            "group_cap_violation": max(0.0, group_excess),
        }
        failed = {name: value for name, value in residuals.items() if value > self.tolerance}
        if failed:
            raise ValueError(f"Target weights violate constraints: {failed}")
        return residuals


@dataclass(frozen=True)
class EvaluationResult:
    net_returns: pd.Series
    trace: pd.DataFrame
    pre_trade_weights: pd.DataFrame
    post_trade_weights: pd.DataFrame
    trade_notional: pd.DataFrame
    constraint_residuals: pd.DataFrame


def evaluate_targets(
    target_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    *,
    initial_cash_asset: str,
    cost_model: ResearchLinearCost | None = None,
    constraints: PortfolioConstraints | None = None,
    initial_nav: float = 1.0,
) -> EvaluationResult:
    """Evaluate fill-to-next-fill returns with costs charged before each holding period."""

    if not isinstance(target_weights, pd.DataFrame) or not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("target_weights and asset_returns must be pandas DataFrames.")
    if target_weights.empty:
        raise ValueError("At least one target row is required.")
    if not target_weights.index.equals(asset_returns.index):
        raise ValueError("Target weights and asset returns must share the exact index.")
    if set(target_weights.columns) != set(asset_returns.columns):
        raise ValueError("Target weights and asset returns must contain the same assets.")
    if target_weights.index.duplicated().any() or not target_weights.index.is_monotonic_increasing:
        raise ValueError("Evaluation index must be unique and sorted.")
    if initial_cash_asset not in target_weights.columns:
        raise ValueError("initial_cash_asset is absent from the evaluation universe.")
    if not np.isfinite(initial_nav) or initial_nav <= 0.0:
        raise ValueError("initial_nav must be finite and positive.")

    asset_returns = asset_returns.reindex(columns=target_weights.columns)
    if not np.isfinite(target_weights.to_numpy(dtype=np.float64)).all():
        raise ValueError("Target weights contain missing or infinite values.")
    if not np.isfinite(asset_returns.to_numpy(dtype=np.float64)).all():
        raise ValueError("Asset returns contain missing or infinite values; zero-fill is forbidden.")

    columns = list(target_weights.columns)
    pre_weights = np.zeros(len(columns), dtype=np.float64)
    pre_weights[columns.index(initial_cash_asset)] = 1.0
    nav_pre = float(initial_nav)
    model = cost_model or ResearchLinearCost(0.0)

    trace_rows: list[dict[str, float]] = []
    pre_rows: list[np.ndarray] = []
    post_rows: list[np.ndarray] = []
    trade_rows: list[np.ndarray] = []
    constraint_rows: list[dict[str, float]] = []

    for timestamp in target_weights.index:
        target = target_weights.loc[timestamp].astype(float)
        if constraints is None:
            residuals = {
                "budget_abs": abs(float(target.sum()) - 1.0),
                "weight_lower_violation": max(0.0, -float(target.min())),
                "asset_cap_violation": 0.0,
                "group_cap_violation": 0.0,
            }
            if residuals["budget_abs"] > 1.0e-10 or residuals["weight_lower_violation"] > 1.0e-10:
                raise ValueError(f"Invalid long-only budget at {timestamp}: {residuals}")
        else:
            residuals = constraints.validate(target)

        rebalance = execute_rebalance(
            nav_pre=nav_pre,
            pre_trade_weights=pre_weights,
            target_post_trade_weights=target.to_numpy(dtype=np.float64),
            cost_model=model,
        )
        period = advance_holding_period(
            nav_post=rebalance.nav_post,
            post_trade_weights=rebalance.post_trade_weights,
            asset_returns=asset_returns.loc[timestamp].to_numpy(dtype=np.float64),
        )
        net_return = period.nav_end / nav_pre - 1.0
        trace_rows.append(
            {
                "nav_pre": nav_pre,
                "nav_post": rebalance.nav_post,
                "nav_end": period.nav_end,
                "gross_portfolio_return": period.portfolio_gross_return,
                "net_portfolio_return": net_return,
                "cost_amount": rebalance.cost_amount,
                "cost_fraction": rebalance.cost_fraction,
                "one_way_turnover": rebalance.one_way_turnover,
                "gross_notional_traded": rebalance.gross_notional_traded,
                "self_financing_residual": rebalance.self_financing_residual,
            }
        )
        pre_rows.append(rebalance.pre_trade_weights)
        post_rows.append(rebalance.post_trade_weights)
        trade_rows.append(rebalance.trade_notional)
        constraint_rows.append(residuals)

        nav_pre = period.nav_end
        pre_weights = period.pre_trade_weights_next

    trace = pd.DataFrame(trace_rows, index=target_weights.index)
    trace.index.name = target_weights.index.name
    return EvaluationResult(
        net_returns=trace["net_portfolio_return"].rename("net_return"),
        trace=trace,
        pre_trade_weights=pd.DataFrame(pre_rows, index=target_weights.index, columns=columns),
        post_trade_weights=pd.DataFrame(post_rows, index=target_weights.index, columns=columns),
        trade_notional=pd.DataFrame(trade_rows, index=target_weights.index, columns=columns),
        constraint_residuals=pd.DataFrame(constraint_rows, index=target_weights.index),
    )
