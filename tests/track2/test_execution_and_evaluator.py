from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.track2.evaluator import PortfolioConstraints, evaluate_targets
from src.track2.execution import (
    ResearchLinearCost,
    drift_weights,
    execute_rebalance,
    one_way_turnover,
)


class ExecutionContractTests(unittest.TestCase):
    def test_drifted_weight_oracle(self) -> None:
        drifted = drift_weights([0.5, 0.5], [0.5, 0.0])
        np.testing.assert_allclose(drifted, [0.6, 0.4], atol=1.0e-12)
        self.assertAlmostEqual(one_way_turnover(drifted, [0.5, 0.5]), 0.1)

    def test_no_trade_has_zero_cost(self) -> None:
        result = execute_rebalance(
            1.0,
            [0.25, 0.75],
            [0.25, 0.75],
            ResearchLinearCost(50.0),
        )
        self.assertEqual(result.cost_amount, 0.0)
        self.assertEqual(result.one_way_turnover, 0.0)
        self.assertAlmostEqual(result.self_financing_residual, 0.0)

    def test_full_rotation_is_exactly_self_financing(self) -> None:
        result = execute_rebalance(
            1.0,
            [1.0, 0.0],
            [0.0, 1.0],
            ResearchLinearCost(10.0),
        )
        self.assertAlmostEqual(result.one_way_turnover, 0.999500249875, places=9)
        self.assertTrue(np.isclose(result.cost_amount, 0.000999500249875, atol=1.0e-12))
        self.assertAlmostEqual(result.trade_notional.sum() + result.cost_amount, 0.0, places=12)

    def test_cost_is_monotone_in_bps(self) -> None:
        costs = []
        for bps in [0.0, 5.0, 10.0, 20.0, 50.0]:
            result = execute_rebalance(
                1.0,
                [1.0, 0.0],
                [0.0, 1.0],
                ResearchLinearCost(bps),
            )
            costs.append(result.cost_amount)
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(costs[0], 0.0)


class SharedEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = pd.period_range("2025-01", periods=2, freq="M")
        self.targets = pd.DataFrame(
            [[0.5, 0.5], [0.5, 0.5]],
            index=self.index,
            columns=["RISK", "CASH"],
        )
        self.returns = pd.DataFrame(
            [[0.10, 0.0], [0.0, 0.0]],
            index=self.index,
            columns=["RISK", "CASH"],
        )
        self.constraints = PortfolioConstraints(
            default_non_cash_asset_cap=0.60,
            cash_asset="CASH",
            cash_asset_cap=0.60,
            group_assets={"risk": ["RISK"], "cash": ["CASH"]},
            group_caps={"risk": 0.60, "cash": 0.60},
        )

    def test_evaluator_uses_drifted_pretrade_weights(self) -> None:
        result = evaluate_targets(
            self.targets,
            self.returns,
            initial_cash_asset="CASH",
            cost_model=ResearchLinearCost(0.0),
            constraints=self.constraints,
        )
        np.testing.assert_allclose(
            result.pre_trade_weights.loc[self.index[1]].to_numpy(),
            [0.55 / 1.05, 0.50 / 1.05],
            atol=1.0e-12,
        )
        self.assertAlmostEqual(result.trace.loc[self.index[1], "one_way_turnover"], 0.025 / 1.05)

    def test_initial_cost_is_included_and_identity_holds(self) -> None:
        result = evaluate_targets(
            self.targets,
            self.returns,
            initial_cash_asset="CASH",
            cost_model=ResearchLinearCost(10.0),
            constraints=self.constraints,
        )
        self.assertGreater(result.trace.iloc[0]["cost_amount"], 0.0)
        self.assertTrue(
            np.all(np.abs(result.trace["self_financing_residual"].to_numpy()) < 1.0e-10)
        )
        self.assertLess(result.net_returns.iloc[0], 0.05)

    def test_missing_return_is_rejected(self) -> None:
        invalid = self.returns.copy()
        invalid.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "zero-fill is forbidden"):
            evaluate_targets(
                self.targets,
                invalid,
                initial_cash_asset="CASH",
            )

    def test_constraint_violation_is_rejected(self) -> None:
        invalid = self.targets.copy()
        invalid.iloc[0] = [0.9, 0.1]
        with self.assertRaisesRegex(ValueError, "violate constraints"):
            evaluate_targets(
                invalid,
                self.returns,
                initial_cash_asset="CASH",
                constraints=self.constraints,
            )


if __name__ == "__main__":
    unittest.main()
