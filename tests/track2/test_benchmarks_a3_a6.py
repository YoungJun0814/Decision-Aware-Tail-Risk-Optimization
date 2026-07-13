from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pypfopt import EfficientCVaR, EfficientFrontier, HRPOpt

from src.track2.benchmarks import (
    BenchmarkContext,
    CommonConstraintSet,
    EqualRiskContribution,
    HierarchicalRiskParity,
    HistoricalMeanCVaR,
    ShrinkageMeanVariance,
    build_constrained_target,
    solve_equal_risk_contribution,
)


class ExtendedBenchmarkFixture(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(29)
        self.assets = ("A", "B", "C", "CASH")
        index = pd.period_range("2019-01", periods=72, freq="M")
        common_factor = rng.normal(0.004, 0.008, len(index))
        self.returns = pd.DataFrame(
            {
                "A": common_factor + rng.normal(0.003, 0.012, len(index)),
                "B": 0.5 * common_factor + rng.normal(0.002, 0.018, len(index)),
                "C": -0.2 * common_factor + rng.normal(0.004, 0.025, len(index)),
                "CASH": rng.normal(0.001, 0.0015, len(index)),
            },
            index=index,
        )
        self.context = BenchmarkContext.create(
            decision_period="2025-01",
            return_history=self.returns,
            eligible=pd.Series(True, index=self.assets),
            pre_trade_weights=pd.Series(0.25, index=self.assets),
        )
        self.constraints = CommonConstraintSet(
            assets=self.assets,
            cash_asset="CASH",
            default_non_cash_asset_cap=0.60,
            cash_asset_cap=0.60,
            group_assets={"risk": ["A", "B", "C"], "cash": ["CASH"]},
            group_caps={"risk": 0.90, "cash": 0.60},
        )


class EqualRiskContributionTests(ExtendedBenchmarkFixture):
    def test_diagonal_covariance_has_inverse_vol_weights(self) -> None:
        volatility = np.array([0.01, 0.02, 0.04])
        covariance = np.diag(volatility**2)
        weights, diagnostics = solve_equal_risk_contribution(covariance)
        expected = (1.0 / volatility) / np.sum(1.0 / volatility)
        np.testing.assert_allclose(weights, expected, atol=2.0e-6)
        self.assertLess(diagnostics["maximum_risk_share_error"], 1.0e-5)

    def test_A3_risk_contributions_are_equal(self) -> None:
        method = EqualRiskContribution()
        raw = method.raw_target(self.context)
        assets, covariance, _ = method.covariance_estimator.covariance(self.context)
        weights = raw.weights.loc[assets].to_numpy()
        contribution = weights * (covariance @ weights)
        shares = contribution / float(weights @ covariance @ weights)
        np.testing.assert_allclose(shares, np.full(len(assets), 1.0 / len(assets)), atol=1.0e-5)


class HierarchicalRiskParityTests(ExtendedBenchmarkFixture):
    def test_A4_matches_pinned_pypfopt_reference(self) -> None:
        method = HierarchicalRiskParity()
        raw = method.raw_target(self.context)
        assets, sample = method.sample(self.context)
        reference = HRPOpt(returns=sample).optimize(linkage_method="single")
        expected = np.array([reference[asset] for asset in assets])
        np.testing.assert_allclose(raw.weights.loc[assets].to_numpy(), expected, atol=1.0e-12)
        self.assertAlmostEqual(float(raw.weights.sum()), 1.0)


class ShrinkageMeanVarianceTests(ExtendedBenchmarkFixture):
    def test_A5_matches_pinned_pypfopt_objective(self) -> None:
        method = ShrinkageMeanVariance(gamma=5.0, mean_target="grand_mean", mean_shrinkage=0.5)
        raw = method.raw_target(self.context)
        assets, mean, covariance, _ = method.moments(self.context)
        reference = EfficientFrontier(
            expected_returns=pd.Series(mean, index=assets),
            cov_matrix=pd.DataFrame(covariance, index=assets, columns=assets),
            weight_bounds=(0.0, 1.0),
        )
        reference.max_quadratic_utility(risk_aversion=5.0)
        clean = reference.clean_weights(cutoff=0.0, rounding=12)
        expected = np.array([clean[asset] for asset in assets])
        np.testing.assert_allclose(raw.weights.loc[assets].to_numpy(), expected, atol=2.0e-5)


class HistoricalMeanCVaRTests(ExtendedBenchmarkFixture):
    def test_A6_pure_cvar_matches_pinned_pypfopt_reference(self) -> None:
        method = HistoricalMeanCVaR(
            alpha=0.95,
            risk_aversion=1.0,
            mean_scale=0.0,
        )
        raw = method.raw_target(self.context)
        assets, sample, _ = method.sample(self.context)
        reference = EfficientCVaR(
            expected_returns=pd.Series(0.0, index=assets),
            returns=sample,
            beta=0.95,
            weight_bounds=(0.0, 1.0),
        )
        reference.min_cvar()
        clean = reference.clean_weights(cutoff=0.0, rounding=12)
        expected = np.array([clean[asset] for asset in assets])
        np.testing.assert_allclose(raw.weights.loc[assets].to_numpy(), expected, atol=2.0e-5)
        self.assertAlmostEqual(raw.diagnostics["effective_tail_scenarios"], 3.0)

    def test_A6_reports_tail_scenario_count(self) -> None:
        raw = HistoricalMeanCVaR().raw_target(self.context)
        self.assertEqual(raw.diagnostics["native_solver_status"], "optimal")
        self.assertGreater(raw.diagnostics["effective_tail_scenarios"], 0.0)


class FullMandatoryPanelConstraintTests(ExtendedBenchmarkFixture):
    def test_A3_through_A6_use_same_projection_contract(self) -> None:
        methods = [
            EqualRiskContribution(),
            HierarchicalRiskParity(),
            ShrinkageMeanVariance(),
            HistoricalMeanCVaR(),
        ]
        for method in methods:
            with self.subTest(method=method.method_id):
                target = build_constrained_target(
                    method,
                    self.context,
                    self.constraints,
                    rho=0.50,
                    turnover_cap=0.30,
                )
                self.assertAlmostEqual(float(target.weights.sum()), 1.0, places=7)
                self.assertTrue((target.weights >= -1.0e-7).all())
                self.assertLessEqual(target.weights.max(), 0.60 + 1.0e-7)
                self.assertLessEqual(target.diagnostics["one_way_turnover"], 0.30 + 1.0e-7)


if __name__ == "__main__":
    unittest.main()
