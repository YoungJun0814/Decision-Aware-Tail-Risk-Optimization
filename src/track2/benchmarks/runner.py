"""Walk-forward target generation and shared evaluation for mandatory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..data import causal_history, eligibility_mask, validate_total_return_frame
from ..evaluator import EvaluationResult, evaluate_targets
from ..execution import ResearchLinearCost, drift_weights
from .core import (
    BenchmarkContext,
    BenchmarkMethod,
    CommonConstraintSet,
    EqualRiskContribution,
    EqualWeight,
    HierarchicalRiskParity,
    HistoricalMeanCVaR,
    InverseVolatility,
    LedoitWolfGMV,
    ShrinkageMeanVariance,
    build_constrained_target,
)


@dataclass(frozen=True)
class BenchmarkPathResult:
    method_id: str
    targets: pd.DataFrame
    raw_targets: pd.DataFrame
    pre_trade_weights: pd.DataFrame
    eligibility: pd.DataFrame
    target_diagnostics: pd.DataFrame
    evaluation: EvaluationResult


@dataclass(frozen=True)
class MandatoryPanelResult:
    methods: Mapping[str, BenchmarkPathResult]
    net_returns: pd.DataFrame


def mandatory_methods() -> list[BenchmarkMethod]:
    return [
        EqualWeight(),
        InverseVolatility(),
        LedoitWolfGMV(),
        EqualRiskContribution(),
        HierarchicalRiskParity(),
        ShrinkageMeanVariance(),
        HistoricalMeanCVaR(),
    ]


def generate_benchmark_path(
    returns: pd.DataFrame,
    method: BenchmarkMethod,
    constraints: CommonConstraintSet,
    *,
    evaluation_start: object,
    evaluation_end: object | None = None,
    minimum_causal_months: int = 36,
    rho: float = 1.0,
    turnover_cap: float = 0.30,
    cost_model: ResearchLinearCost | None = None,
) -> BenchmarkPathResult:
    """Generate and evaluate one strictly causal benchmark path.

    Initial deployment starts from 100% cash, pays trading cost, and is the only
    rebalance exempt from the monthly turnover cap.
    """

    validate_total_return_frame(returns)
    if tuple(returns.columns) != constraints.assets:
        raise ValueError("Return columns must exactly match the constraint asset ordering.")
    start = pd.Period(evaluation_start, freq="M")
    end = pd.Period(evaluation_end, freq="M") if evaluation_end is not None else None
    periods = returns.index.asfreq("M") if isinstance(returns.index, pd.PeriodIndex) else returns.index.to_period("M")
    evaluation_mask = periods >= start
    if end is not None:
        evaluation_mask &= periods <= end
    evaluation_index = returns.index[evaluation_mask]
    if len(evaluation_index) == 0:
        raise ValueError("No evaluation months fall inside the requested period.")

    pre_trade = pd.Series(0.0, index=constraints.assets, dtype=float)
    pre_trade.loc[constraints.cash_asset] = 1.0
    target_rows: list[np.ndarray] = []
    raw_rows: list[np.ndarray] = []
    pre_rows: list[np.ndarray] = []
    eligibility_rows: list[np.ndarray] = []
    diagnostic_rows: list[dict[str, object]] = []

    for step, timestamp in enumerate(evaluation_index):
        period = periods[returns.index.get_loc(timestamp)]
        history = causal_history(returns, period)
        eligible = eligibility_mask(
            returns,
            period,
            minimum_causal_months=minimum_causal_months,
        ).reindex(constraints.assets)
        context = BenchmarkContext.create(
            decision_period=period,
            return_history=history,
            eligible=eligible,
            pre_trade_weights=pre_trade,
        )
        applicable_turnover_cap = None if step == 0 else turnover_cap
        target = build_constrained_target(
            method,
            context,
            constraints,
            rho=rho,
            turnover_cap=applicable_turnover_cap,
        )

        period_returns = returns.loc[timestamp].reindex(constraints.assets).to_numpy(dtype=float)
        if not np.isfinite(period_returns).all():
            raise ValueError(
                f"Evaluation returns contain missing values at {timestamp}; zero-fill is forbidden."
            )
        target_rows.append(target.weights.reindex(constraints.assets).to_numpy(dtype=float))
        raw_rows.append(target.raw_weights.reindex(constraints.assets).to_numpy(dtype=float))
        pre_rows.append(pre_trade.reindex(constraints.assets).to_numpy(dtype=float))
        eligibility_rows.append(eligible.to_numpy(dtype=bool))
        diagnostic_rows.append(
            {
                "method_id": target.method_id,
                "decision_period": str(period),
                "initial_deployment": step == 0,
                **dict(target.diagnostics),
            }
        )
        pre_trade = pd.Series(
            drift_weights(target.weights.to_numpy(dtype=float), period_returns),
            index=constraints.assets,
        )

    targets = pd.DataFrame(target_rows, index=evaluation_index, columns=constraints.assets)
    raw_targets = pd.DataFrame(raw_rows, index=evaluation_index, columns=constraints.assets)
    pre_trade_weights = pd.DataFrame(pre_rows, index=evaluation_index, columns=constraints.assets)
    eligibility_frame = pd.DataFrame(
        eligibility_rows,
        index=evaluation_index,
        columns=constraints.assets,
        dtype=bool,
    )
    diagnostics = pd.DataFrame(diagnostic_rows, index=evaluation_index)
    evaluation = evaluate_targets(
        targets,
        returns.loc[evaluation_index, list(constraints.assets)],
        initial_cash_asset=constraints.cash_asset,
        cost_model=cost_model or ResearchLinearCost(10.0),
        constraints=constraints.evaluator_constraints(),
    )
    return BenchmarkPathResult(
        method_id=method.method_id,
        targets=targets,
        raw_targets=raw_targets,
        pre_trade_weights=pre_trade_weights,
        eligibility=eligibility_frame,
        target_diagnostics=diagnostics,
        evaluation=evaluation,
    )


def run_mandatory_panel(
    returns: pd.DataFrame,
    constraints: CommonConstraintSet,
    *,
    evaluation_start: object,
    evaluation_end: object | None = None,
    methods: Sequence[BenchmarkMethod] | None = None,
    rho_by_method: Mapping[str, float] | None = None,
    minimum_causal_months: int = 36,
    turnover_cap: float = 0.30,
    cost_model: ResearchLinearCost | None = None,
) -> MandatoryPanelResult:
    selected_methods = list(methods) if methods is not None else mandatory_methods()
    if len({method.method_id for method in selected_methods}) != len(selected_methods):
        raise ValueError("Mandatory panel method ids must be unique.")
    rho_by_method = dict(rho_by_method or {})
    results: dict[str, BenchmarkPathResult] = {}
    reference_eligibility: pd.DataFrame | None = None
    for method in selected_methods:
        path = generate_benchmark_path(
            returns,
            method,
            constraints,
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
            minimum_causal_months=minimum_causal_months,
            rho=float(rho_by_method.get(method.method_id, 1.0)),
            turnover_cap=turnover_cap,
            cost_model=cost_model,
        )
        if reference_eligibility is None:
            reference_eligibility = path.eligibility
        elif not path.eligibility.equals(reference_eligibility):
            raise AssertionError("Mandatory methods used different eligibility masks.")
        results[method.method_id] = path

    net_returns = pd.concat(
        {method_id: path.evaluation.net_returns for method_id, path in results.items()},
        axis=1,
    )
    if net_returns.isna().any().any():
        raise AssertionError("Mandatory panel produced non-common evaluation months.")
    return MandatoryPanelResult(methods=results, net_returns=net_returns)
