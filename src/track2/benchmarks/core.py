"""A0-A2 benchmark implementations and common feasible-set projection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

import cvxpy as cp
import numpy as np
import pandas as pd
from pypfopt import HRPOpt
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from ..data import causal_history, validate_total_return_frame
from ..evaluator import PortfolioConstraints
from ..execution import one_way_turnover


@dataclass(frozen=True)
class BenchmarkContext:
    decision_period: pd.Period
    return_history: pd.DataFrame
    eligible: pd.Series
    pre_trade_weights: pd.Series

    @classmethod
    def create(
        cls,
        *,
        decision_period: object,
        return_history: pd.DataFrame,
        eligible: pd.Series,
        pre_trade_weights: pd.Series,
    ) -> "BenchmarkContext":
        validate_total_return_frame(return_history)
        target_period = pd.Period(decision_period, freq="M")
        history = causal_history(return_history, target_period)
        if not history.index.equals(return_history.index):
            raise ValueError("BenchmarkContext return_history must already be strictly causal.")
        if set(eligible.index) != set(history.columns):
            raise ValueError("Eligibility mask must contain exactly the history assets.")
        if set(pre_trade_weights.index) != set(history.columns):
            raise ValueError("Pre-trade weights must contain exactly the history assets.")
        eligible = eligible.reindex(history.columns)
        if eligible.isna().any():
            raise ValueError("Eligibility mask cannot contain missing values.")
        pre_trade_weights = pre_trade_weights.reindex(history.columns).astype(float)
        if not np.isfinite(pre_trade_weights.to_numpy()).all():
            raise ValueError("Pre-trade weights contain non-finite values.")
        if (pre_trade_weights < -1.0e-10).any() or not np.isclose(
            pre_trade_weights.sum(),
            1.0,
            atol=1.0e-10,
            rtol=0.0,
        ):
            raise ValueError("Pre-trade weights must be long-only and sum to one.")
        if int(eligible.sum()) == 0:
            raise ValueError("At least one asset must be eligible.")
        return cls(
            decision_period=target_period,
            return_history=history.copy(),
            eligible=eligible.astype(bool),
            pre_trade_weights=pre_trade_weights,
        )


@dataclass(frozen=True)
class CommonConstraintSet:
    assets: tuple[str, ...]
    cash_asset: str
    default_non_cash_asset_cap: float = 0.35
    cash_asset_cap: float = 0.35
    group_assets: Mapping[str, Sequence[str]] = field(default_factory=dict)
    group_caps: Mapping[str, float] = field(default_factory=dict)
    tolerance: float = 1.0e-7

    def __post_init__(self) -> None:
        if len(self.assets) == 0 or len(self.assets) != len(set(self.assets)):
            raise ValueError("assets must be non-empty and unique.")
        if self.cash_asset not in self.assets:
            raise ValueError("cash_asset must be in assets.")
        for cap in [self.default_non_cash_asset_cap, self.cash_asset_cap]:
            if not 0.0 <= cap <= 1.0:
                raise ValueError("Asset caps must be in [0, 1].")
        seen: set[str] = set()
        for group, members in self.group_assets.items():
            if group not in self.group_caps:
                raise ValueError(f"Missing cap for group {group!r}.")
            if not 0.0 <= float(self.group_caps[group]) <= 1.0:
                raise ValueError(f"Invalid cap for group {group!r}.")
            unknown = set(members) - set(self.assets)
            if unknown:
                raise ValueError(f"Unknown assets in group {group!r}: {sorted(unknown)}")
            overlap = seen.intersection(members)
            if overlap:
                raise ValueError(f"Group taxonomy overlaps on assets: {sorted(overlap)}")
            seen.update(members)

    def evaluator_constraints(self) -> PortfolioConstraints:
        return PortfolioConstraints(
            default_non_cash_asset_cap=self.default_non_cash_asset_cap,
            cash_asset=self.cash_asset,
            cash_asset_cap=self.cash_asset_cap,
            group_assets=self.group_assets,
            group_caps=self.group_caps,
            tolerance=self.tolerance,
        )


@dataclass(frozen=True)
class RawBenchmarkTarget:
    method_id: str
    weights: pd.Series
    diagnostics: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkTarget:
    method_id: str
    raw_weights: pd.Series
    partial_weights: pd.Series
    weights: pd.Series
    diagnostics: Mapping[str, object]


class BenchmarkMethod(Protocol):
    method_id: str

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        ...


def _normalized_raw_weights(weights: pd.Series, context: BenchmarkContext) -> pd.Series:
    if set(weights.index) != set(context.return_history.columns):
        raise ValueError("Raw benchmark weights must contain exactly the context assets.")
    aligned = weights.reindex(context.return_history.columns).astype(float)
    if not np.isfinite(aligned.to_numpy()).all():
        raise ValueError("Raw benchmark weights contain non-finite values.")
    if (aligned < -1.0e-9).any():
        raise ValueError("Raw benchmark weights violate long-only constraints.")
    if (aligned.loc[~context.eligible] > 1.0e-9).any():
        raise ValueError("Raw benchmark assigned weight to an ineligible asset.")
    total = float(aligned.sum())
    if total <= 0.0:
        raise ValueError("Raw benchmark weights have zero total mass.")
    return aligned / total


def project_to_common_constraints(
    desired_weights: pd.Series,
    context: BenchmarkContext,
    constraints: CommonConstraintSet,
    *,
    turnover_cap: float | None,
    solver: str = "CLARABEL",
) -> tuple[pd.Series, dict[str, object]]:
    """Project desired weights to the common long-only feasible set without fallback."""

    if tuple(context.return_history.columns) != constraints.assets:
        raise ValueError("Constraint asset ordering must exactly match the benchmark context.")
    desired = _normalized_raw_weights(desired_weights, context)
    pre = context.pre_trade_weights.reindex(constraints.assets).to_numpy(dtype=float)
    eligible = context.eligible.reindex(constraints.assets).to_numpy(dtype=bool)
    if turnover_cap is not None and not 0.0 <= turnover_cap <= 1.0:
        raise ValueError("turnover_cap must be in [0, 1] or None.")

    n_assets = len(constraints.assets)
    variable = cp.Variable(n_assets)
    desired_array = desired.reindex(constraints.assets).to_numpy(dtype=float)
    problem_constraints: list[cp.Constraint] = [cp.sum(variable) == 1.0, variable >= 0.0]
    cap_vector = np.array(
        [
            constraints.cash_asset_cap
            if asset == constraints.cash_asset
            else constraints.default_non_cash_asset_cap
            for asset in constraints.assets
        ],
        dtype=float,
    )
    problem_constraints.append(variable <= cap_vector)
    if (~eligible).any():
        problem_constraints.append(variable[~eligible] == 0.0)
    for group, members in constraints.group_assets.items():
        indices = [constraints.assets.index(asset) for asset in members]
        problem_constraints.append(
            cp.sum(variable[indices]) <= float(constraints.group_caps[group])
        )
    if turnover_cap is not None:
        problem_constraints.append(0.5 * cp.norm1(variable - pre) <= turnover_cap)

    objective = cp.Minimize(0.5 * cp.sum_squares(variable - desired_array))
    problem = cp.Problem(objective, problem_constraints)
    try:
        problem.solve(solver=solver, verbose=False)
    except cp.error.SolverError as exc:
        raise RuntimeError(f"Common projection solver failed: {exc}") from exc
    if problem.status != cp.OPTIMAL or variable.value is None:
        raise RuntimeError(f"Common projection did not solve optimally: {problem.status}")

    projected = pd.Series(
        np.asarray(variable.value, dtype=float).reshape(-1),
        index=constraints.assets,
        name=desired.name,
    )
    residuals = constraints.evaluator_constraints().validate(projected)
    projected_turnover = one_way_turnover(pre, projected.to_numpy())
    if turnover_cap is not None and projected_turnover > turnover_cap + constraints.tolerance:
        raise RuntimeError("Projection output violates the turnover cap.")
    diagnostics: dict[str, object] = {
        "solver": solver,
        "solver_status": problem.status,
        "objective_value": float(problem.value),
        "projection_l2": float(np.linalg.norm(projected.to_numpy() - desired_array)),
        "one_way_turnover": projected_turnover,
        **residuals,
    }
    return projected, diagnostics


def build_constrained_target(
    method: BenchmarkMethod,
    context: BenchmarkContext,
    constraints: CommonConstraintSet,
    *,
    rho: float = 1.0,
    turnover_cap: float | None = 0.30,
) -> BenchmarkTarget:
    if rho not in {0.25, 0.50, 1.0}:
        raise ValueError("rho must be one of the preregistered values: 0.25, 0.50, 1.0.")
    raw = method.raw_target(context)
    raw_weights = _normalized_raw_weights(raw.weights, context)
    pre = context.pre_trade_weights.reindex(raw_weights.index)
    partial = pre + rho * (raw_weights - pre)
    partial.name = raw.method_id
    projected, projection_diagnostics = project_to_common_constraints(
        partial,
        context,
        constraints,
        turnover_cap=turnover_cap,
    )
    diagnostics = {
        **dict(raw.diagnostics),
        **projection_diagnostics,
        "rho": rho,
        "turnover_cap": turnover_cap,
    }
    return BenchmarkTarget(
        method_id=raw.method_id,
        raw_weights=raw_weights,
        partial_weights=partial,
        weights=projected,
        diagnostics=diagnostics,
    )


class EqualWeight:
    method_id = "A0_common"

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        eligible = context.eligible.astype(bool)
        count = int(eligible.sum())
        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[eligible] = 1.0 / count
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={"eligible_assets": count},
        )


class InverseVolatility:
    method_id = "A1"

    def __init__(self, lookback_months: int = 36, minimum_history_months: int = 36):
        self.lookback_months = int(lookback_months)
        self.minimum_history_months = int(minimum_history_months)
        if self.lookback_months < self.minimum_history_months or self.minimum_history_months < 2:
            raise ValueError("Invalid inverse-volatility lookback contract.")

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        assets = list(context.return_history.columns[context.eligible])
        sample = context.return_history.loc[:, assets].tail(self.lookback_months).dropna(how="any")
        if len(sample) < self.minimum_history_months:
            raise ValueError("Insufficient common history for inverse volatility.")
        volatility = sample.std(axis=0, ddof=1)
        if (volatility <= 0.0).any() or not np.isfinite(volatility.to_numpy()).all():
            raise ValueError("Inverse-volatility estimator produced invalid volatility.")
        inverse = 1.0 / volatility
        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[assets] = inverse / inverse.sum()
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={
                "lookback_rows": len(sample),
                "minimum_volatility": float(volatility.min()),
                "maximum_volatility": float(volatility.max()),
            },
        )


class LedoitWolfGMV:
    method_id = "A2"

    def __init__(self, lookback_months: int = 60, minimum_history_months: int = 36):
        self.lookback_months = int(lookback_months)
        self.minimum_history_months = int(minimum_history_months)
        if self.lookback_months < self.minimum_history_months or self.minimum_history_months < 2:
            raise ValueError("Invalid Ledoit-Wolf GMV lookback contract.")

    def covariance(self, context: BenchmarkContext) -> tuple[list[str], np.ndarray, int]:
        assets = list(context.return_history.columns[context.eligible])
        sample = context.return_history.loc[:, assets].tail(self.lookback_months).dropna(how="any")
        if len(sample) < self.minimum_history_months:
            raise ValueError("Insufficient common history for Ledoit-Wolf covariance.")
        covariance = LedoitWolf().fit(sample.to_numpy(dtype=float)).covariance_
        covariance = 0.5 * (covariance + covariance.T)
        return assets, covariance, len(sample)

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        assets, covariance, sample_rows = self.covariance(context)
        variable = cp.Variable(len(assets))
        problem = cp.Problem(
            cp.Minimize(cp.quad_form(variable, cp.psd_wrap(covariance))),
            [cp.sum(variable) == 1.0, variable >= 0.0],
        )
        try:
            problem.solve(solver="CLARABEL", verbose=False)
        except cp.error.SolverError as exc:
            raise RuntimeError(f"Ledoit-Wolf GMV solver failed: {exc}") from exc
        if problem.status != cp.OPTIMAL or variable.value is None:
            raise RuntimeError(f"Ledoit-Wolf GMV did not solve optimally: {problem.status}")

        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[assets] = np.asarray(variable.value, dtype=float).reshape(-1)
        eigenvalues = np.linalg.eigvalsh(covariance)
        condition_number = float(eigenvalues.max() / max(eigenvalues.min(), 1.0e-18))
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={
                "lookback_rows": sample_rows,
                "covariance_estimator": "sklearn.LedoitWolf",
                "covariance_min_eigenvalue": float(eigenvalues.min()),
                "covariance_condition_number": condition_number,
                "native_solver": "CLARABEL",
                "native_solver_status": problem.status,
            },
        )


def solve_equal_risk_contribution(covariance: object) -> tuple[np.ndarray, dict[str, float]]:
    """Solve equal risk contribution via the convex log-barrier risk budget."""

    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("covariance must be a non-empty square matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("covariance contains non-finite values.")
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    minimum_eigenvalue = float(eigenvalues.min())
    if minimum_eigenvalue <= 0.0:
        raise ValueError("covariance must be positive definite for ERC.")

    n_assets = matrix.shape[0]
    target_share = 1.0 / n_assets
    diagonal_scale = float(np.mean(np.diag(matrix)))
    if not np.isfinite(diagonal_scale) or diagonal_scale <= 0.0:
        raise ValueError("covariance has an invalid diagonal scale.")
    scaled = matrix / diagonal_scale
    risk_budget = np.full(n_assets, target_share)

    inverse_volatility = 1.0 / np.sqrt(np.diag(scaled))
    initial_y = inverse_volatility / inverse_volatility.sum()
    initial_variance = float(initial_y @ scaled @ initial_y)
    initial_y *= np.sqrt(risk_budget.sum() / initial_variance)
    initial_log_y = np.log(initial_y)

    def objective(log_y: np.ndarray) -> tuple[float, np.ndarray]:
        y = np.exp(log_y)
        marginal = scaled @ y
        value = 0.5 * float(y @ marginal) - float(risk_budget @ log_y)
        gradient = y * marginal - risk_budget
        return value, gradient

    result = minimize(
        objective,
        x0=initial_log_y,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-40.0, 40.0) for _ in range(n_assets)],
        options={"ftol": 1.0e-15, "gtol": 1.0e-10, "maxiter": 5000},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"ERC solver failed: {result.message}")
    y = np.exp(np.asarray(result.x, dtype=float))
    weights = y / y.sum()
    marginal = matrix @ weights
    contributions = weights * marginal
    variance = float(weights @ marginal)
    shares = contributions / variance
    maximum_share_error = float(np.max(np.abs(shares - target_share)))
    if maximum_share_error > 1.0e-5:
        raise RuntimeError(
            f"ERC residual is too large: maximum risk-share error {maximum_share_error:.6g}"
        )
    return weights, {
        "objective_value": float(result.fun),
        "iterations": float(result.nit),
        "maximum_risk_share_error": maximum_share_error,
    }


class EqualRiskContribution:
    method_id = "A3"

    def __init__(self, lookback_months: int = 60, minimum_history_months: int = 36):
        self.covariance_estimator = LedoitWolfGMV(
            lookback_months=lookback_months,
            minimum_history_months=minimum_history_months,
        )

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        assets, covariance, sample_rows = self.covariance_estimator.covariance(context)
        solution, diagnostics = solve_equal_risk_contribution(covariance)
        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[assets] = solution
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={
                "lookback_rows": sample_rows,
                "covariance_estimator": "sklearn.LedoitWolf",
                "native_solver": "scipy.L-BFGS-B_log_barrier",
                **diagnostics,
            },
        )


class HierarchicalRiskParity:
    method_id = "A4"

    def __init__(
        self,
        lookback_months: int = 60,
        minimum_history_months: int = 36,
        linkage_method: str = "single",
    ):
        self.lookback_months = int(lookback_months)
        self.minimum_history_months = int(minimum_history_months)
        self.linkage_method = str(linkage_method)
        if self.lookback_months < self.minimum_history_months or self.minimum_history_months < 2:
            raise ValueError("Invalid HRP lookback contract.")
        if self.linkage_method != "single":
            raise ValueError("Solo v1 preregisters single-linkage HRP only.")

    def sample(self, context: BenchmarkContext) -> tuple[list[str], pd.DataFrame]:
        assets = list(context.return_history.columns[context.eligible])
        sample = context.return_history.loc[:, assets].tail(self.lookback_months).dropna(how="any")
        if len(sample) < self.minimum_history_months:
            raise ValueError("Insufficient common history for HRP.")
        return assets, sample

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        assets, sample = self.sample(context)
        optimizer = HRPOpt(returns=sample)
        result = optimizer.optimize(linkage_method=self.linkage_method)
        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[assets] = [float(result[asset]) for asset in assets]
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={
                "lookback_rows": len(sample),
                "implementation": "PyPortfolioOpt.HRPOpt",
                "linkage_method": self.linkage_method,
                "native_variant": True,
            },
        )


class ShrinkageMeanVariance:
    method_id = "A5"

    def __init__(
        self,
        lookback_months: int = 60,
        minimum_history_months: int = 36,
        gamma: float = 5.0,
        mean_target: str = "grand_mean",
        mean_shrinkage: float = 0.50,
    ):
        self.covariance_estimator = LedoitWolfGMV(
            lookback_months=lookback_months,
            minimum_history_months=minimum_history_months,
        )
        self.gamma = float(gamma)
        self.mean_target = str(mean_target)
        self.mean_shrinkage = float(mean_shrinkage)
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive.")
        if self.mean_target not in {"zero", "grand_mean"}:
            raise ValueError("mean_target must be 'zero' or 'grand_mean'.")
        if not 0.0 <= self.mean_shrinkage <= 1.0:
            raise ValueError("mean_shrinkage must be in [0, 1].")

    def moments(
        self,
        context: BenchmarkContext,
    ) -> tuple[list[str], np.ndarray, np.ndarray, int]:
        assets, covariance, sample_rows = self.covariance_estimator.covariance(context)
        sample = context.return_history.loc[:, assets].tail(sample_rows).dropna(how="any")
        sample_mean = sample.mean(axis=0).to_numpy(dtype=float)
        if self.mean_target == "zero":
            target = np.zeros_like(sample_mean)
        else:
            target = np.full_like(sample_mean, sample_mean.mean())
        mean = (1.0 - self.mean_shrinkage) * sample_mean + self.mean_shrinkage * target
        return assets, mean, covariance, sample_rows

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        assets, mean, covariance, sample_rows = self.moments(context)
        variable = cp.Variable(len(assets))
        objective = cp.Maximize(
            mean @ variable
            - 0.5 * self.gamma * cp.quad_form(variable, cp.psd_wrap(covariance))
        )
        problem = cp.Problem(objective, [cp.sum(variable) == 1.0, variable >= 0.0])
        try:
            problem.solve(solver="CLARABEL", verbose=False)
        except cp.error.SolverError as exc:
            raise RuntimeError(f"Shrinkage MVO solver failed: {exc}") from exc
        if problem.status != cp.OPTIMAL or variable.value is None:
            raise RuntimeError(f"Shrinkage MVO did not solve optimally: {problem.status}")
        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[assets] = np.asarray(variable.value, dtype=float).reshape(-1)
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={
                "lookback_rows": sample_rows,
                "mean_target": self.mean_target,
                "mean_shrinkage": self.mean_shrinkage,
                "gamma": self.gamma,
                "native_solver": "CLARABEL",
                "native_solver_status": problem.status,
                "objective_value": float(problem.value),
            },
        )


class HistoricalMeanCVaR:
    method_id = "A6"

    def __init__(
        self,
        lookback_months: int = 60,
        minimum_history_months: int = 36,
        alpha: float = 0.95,
        risk_aversion: float = 5.0,
        mean_scale: float = 1.0,
        mean_shrinkage: float = 0.50,
    ):
        self.lookback_months = int(lookback_months)
        self.minimum_history_months = int(minimum_history_months)
        self.alpha = float(alpha)
        self.risk_aversion = float(risk_aversion)
        self.mean_scale = float(mean_scale)
        self.mean_shrinkage = float(mean_shrinkage)
        if self.lookback_months < self.minimum_history_months or self.minimum_history_months < 2:
            raise ValueError("Invalid historical Mean-CVaR lookback contract.")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1).")
        if self.risk_aversion <= 0.0 or self.mean_scale < 0.0:
            raise ValueError("risk_aversion must be positive and mean_scale non-negative.")
        if not 0.0 <= self.mean_shrinkage <= 1.0:
            raise ValueError("mean_shrinkage must be in [0, 1].")

    def sample(self, context: BenchmarkContext) -> tuple[list[str], pd.DataFrame, np.ndarray]:
        assets = list(context.return_history.columns[context.eligible])
        sample = context.return_history.loc[:, assets].tail(self.lookback_months).dropna(how="any")
        if len(sample) < self.minimum_history_months:
            raise ValueError("Insufficient common history for historical Mean-CVaR.")
        sample_mean = sample.mean(axis=0).to_numpy(dtype=float)
        target = np.full_like(sample_mean, sample_mean.mean())
        mean = (1.0 - self.mean_shrinkage) * sample_mean + self.mean_shrinkage * target
        return assets, sample, mean

    def raw_target(self, context: BenchmarkContext) -> RawBenchmarkTarget:
        assets, sample, mean = self.sample(context)
        scenarios = sample.to_numpy(dtype=float)
        n_scenarios, n_assets = scenarios.shape
        weights_variable = cp.Variable(n_assets)
        value_at_risk = cp.Variable()
        excess_loss = cp.Variable(n_scenarios, nonneg=True)
        losses = -scenarios @ weights_variable
        cvar = value_at_risk + cp.sum(excess_loss) / (
            n_scenarios * (1.0 - self.alpha)
        )
        objective = cp.Maximize(
            self.mean_scale * mean @ weights_variable - self.risk_aversion * cvar
        )
        constraints = [
            cp.sum(weights_variable) == 1.0,
            weights_variable >= 0.0,
            excess_loss >= losses - value_at_risk,
        ]
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver="CLARABEL", verbose=False)
        except cp.error.SolverError as exc:
            raise RuntimeError(f"Historical Mean-CVaR solver failed: {exc}") from exc
        if problem.status != cp.OPTIMAL or weights_variable.value is None:
            raise RuntimeError(f"Historical Mean-CVaR did not solve optimally: {problem.status}")

        weights = pd.Series(0.0, index=context.return_history.columns, name=self.method_id)
        weights.loc[assets] = np.asarray(weights_variable.value, dtype=float).reshape(-1)
        return RawBenchmarkTarget(
            method_id=self.method_id,
            weights=weights,
            diagnostics={
                "lookback_rows": n_scenarios,
                "alpha": self.alpha,
                "effective_tail_scenarios": n_scenarios * (1.0 - self.alpha),
                "risk_aversion": self.risk_aversion,
                "mean_scale": self.mean_scale,
                "mean_shrinkage": self.mean_shrinkage,
                "native_solver": "CLARABEL",
                "native_solver_status": problem.status,
                "objective_value": float(problem.value),
                "cvar_value": float(cvar.value),
            },
        )
