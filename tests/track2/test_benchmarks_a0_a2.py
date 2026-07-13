from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier

from src.track2.benchmarks import (
    BenchmarkContext,
    CommonConstraintSet,
    EqualWeight,
    InverseVolatility,
    LedoitWolfGMV,
    build_constrained_target,
    project_to_common_constraints,
)


class BenchmarkFixture(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        self.assets = ("A", "B", "C", "CASH")
        index = pd.period_range("2019-01", periods=72, freq="M")
        self.returns = pd.DataFrame(
            {
                "A": rng.normal(0.006, 0.010, len(index)),
                "B": rng.normal(0.006, 0.020, len(index)),
                "C": rng.normal(0.006, 0.030, len(index)),
                "CASH": rng.normal(0.001, 0.002, len(index)),
            },
            index=index,
        )
        self.eligible = pd.Series(True, index=self.assets)
        self.pre = pd.Series(0.25, index=self.assets)
        self.context = BenchmarkContext.create(
            decision_period="2025-01",
            return_history=self.returns,
            eligible=self.eligible,
            pre_trade_weights=self.pre,
        )
        self.constraints = CommonConstraintSet(
            assets=self.assets,
            cash_asset="CASH",
            default_non_cash_asset_cap=0.60,
            cash_asset_cap=0.60,
            group_assets={"risk": ["A", "B", "C"], "cash": ["CASH"]},
            group_caps={"risk": 0.90, "cash": 0.60},
        )


class CommonProjectionTests(BenchmarkFixture):
    def test_projection_enforces_asset_and_group_caps(self) -> None:
        desired = pd.Series([1.0, 0.0, 0.0, 0.0], index=self.assets)
        projected, diagnostics = project_to_common_constraints(
            desired,
            self.context,
            self.constraints,
            turnover_cap=1.0,
        )
        self.assertAlmostEqual(float(projected.sum()), 1.0, places=7)
        self.assertLessEqual(projected["A"], 0.60 + 1.0e-7)
        self.assertLessEqual(projected[["A", "B", "C"]].sum(), 0.90 + 1.0e-7)
        self.assertEqual(diagnostics["solver_status"], "optimal")

    def test_projection_enforces_turnover_cap(self) -> None:
        desired = pd.Series([1.0, 0.0, 0.0, 0.0], index=self.assets)
        projected, diagnostics = project_to_common_constraints(
            desired,
            self.context,
            self.constraints,
            turnover_cap=0.05,
        )
        self.assertLessEqual(diagnostics["one_way_turnover"], 0.05 + 1.0e-7)
        self.assertGreater(projected["A"], self.pre["A"])

    def test_infeasible_caps_raise_without_fallback(self) -> None:
        impossible = CommonConstraintSet(
            assets=self.assets,
            cash_asset="CASH",
            default_non_cash_asset_cap=0.20,
            cash_asset_cap=0.20,
        )
        desired = pd.Series(0.25, index=self.assets)
        with self.assertRaisesRegex(RuntimeError, "did not solve optimally"):
            project_to_common_constraints(
                desired,
                self.context,
                impossible,
                turnover_cap=None,
            )


class TraditionalTargetTests(BenchmarkFixture):
    def test_equal_weight_fixture(self) -> None:
        target = build_constrained_target(
            EqualWeight(),
            self.context,
            self.constraints,
            rho=1.0,
            turnover_cap=0.30,
        )
        np.testing.assert_allclose(target.raw_weights.to_numpy(), 0.25, atol=1.0e-12)
        np.testing.assert_allclose(target.weights.to_numpy(), 0.25, atol=1.0e-7)

    def test_inverse_volatility_orders_by_risk(self) -> None:
        raw = InverseVolatility().raw_target(self.context).weights
        self.assertGreater(raw["CASH"], raw["A"])
        self.assertGreater(raw["A"], raw["B"])
        self.assertGreater(raw["B"], raw["C"])

    def test_ledoit_wolf_gmv_matches_pypfopt_reference(self) -> None:
        method = LedoitWolfGMV()
        raw = method.raw_target(self.context)
        assets, covariance, _ = method.covariance(self.context)
        covariance_frame = pd.DataFrame(covariance, index=assets, columns=assets)
        reference = EfficientFrontier(
            expected_returns=None,
            cov_matrix=covariance_frame,
            weight_bounds=(0.0, 1.0),
        )
        reference.min_volatility()
        clean = reference.clean_weights(cutoff=0.0, rounding=12)
        expected = np.array([clean[asset] for asset in assets])
        actual = raw.weights.loc[assets].to_numpy()
        np.testing.assert_allclose(actual, expected, atol=2.0e-5)

    def test_context_rejects_target_month_history(self) -> None:
        extended = self.returns.copy()
        extended.loc[pd.Period("2025-01", freq="M")] = 0.0
        with self.assertRaisesRegex(ValueError, "strictly causal"):
            BenchmarkContext.create(
                decision_period="2025-01",
                return_history=extended,
                eligible=self.eligible,
                pre_trade_weights=self.pre,
            )


if __name__ == "__main__":
    unittest.main()
