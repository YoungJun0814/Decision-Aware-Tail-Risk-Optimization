from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.track2.benchmarks import (
    CommonConstraintSet,
    EqualWeight,
    generate_benchmark_path,
    run_mandatory_panel,
)
from src.track2.execution import ResearchLinearCost


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(47)
        self.assets = ("A", "B", "C", "CASH")
        self.index = pd.period_range("2017-01", periods=96, freq="M")
        factor = rng.normal(0.004, 0.008, len(self.index))
        self.returns = pd.DataFrame(
            {
                "A": factor + rng.normal(0.002, 0.012, len(self.index)),
                "B": 0.5 * factor + rng.normal(0.002, 0.018, len(self.index)),
                "C": -0.2 * factor + rng.normal(0.003, 0.025, len(self.index)),
                "CASH": rng.normal(0.001, 0.001, len(self.index)),
            },
            index=self.index,
        )
        self.constraints = CommonConstraintSet(
            assets=self.assets,
            cash_asset="CASH",
            default_non_cash_asset_cap=0.60,
            cash_asset_cap=0.60,
            group_assets={"risk": ["A", "B", "C"], "cash": ["CASH"]},
            group_caps={"risk": 0.90, "cash": 0.60},
        )

    def test_first_deployment_is_turnover_exempt_but_costed(self) -> None:
        result = generate_benchmark_path(
            self.returns,
            EqualWeight(),
            self.constraints,
            evaluation_start="2024-01",
            turnover_cap=0.30,
            cost_model=ResearchLinearCost(10.0),
        )
        first_diagnostics = result.target_diagnostics.iloc[0]
        self.assertTrue(first_diagnostics["initial_deployment"])
        self.assertTrue(pd.isna(first_diagnostics["turnover_cap"]))
        self.assertGreater(first_diagnostics["one_way_turnover"], 0.30)
        self.assertGreater(result.evaluation.trace.iloc[0]["cost_amount"], 0.0)
        self.assertTrue(
            (result.target_diagnostics.iloc[1:]["one_way_turnover"] <= 0.30 + 1.0e-7).all()
        )

    def test_future_return_mutation_does_not_change_past_targets(self) -> None:
        original = generate_benchmark_path(
            self.returns,
            EqualWeight(),
            self.constraints,
            evaluation_start="2024-01",
            cost_model=ResearchLinearCost(0.0),
        )
        mutated_returns = self.returns.copy()
        mutated_returns.loc[self.index[-1], "A"] = 0.99
        mutated = generate_benchmark_path(
            mutated_returns,
            EqualWeight(),
            self.constraints,
            evaluation_start="2024-01",
            cost_model=ResearchLinearCost(0.0),
        )
        pd.testing.assert_frame_equal(original.targets, mutated.targets)

    def test_full_panel_has_common_dates_and_no_missing_returns(self) -> None:
        panel = run_mandatory_panel(
            self.returns,
            self.constraints,
            evaluation_start="2024-01",
            cost_model=ResearchLinearCost(10.0),
        )
        self.assertEqual(set(panel.methods), {"A0_common", "A1", "A2", "A3", "A4", "A5", "A6"})
        self.assertEqual(panel.net_returns.shape, (12, 7))
        self.assertFalse(panel.net_returns.isna().any().any())
        eligibility = list(panel.methods.values())[0].eligibility
        for path in panel.methods.values():
            pd.testing.assert_frame_equal(path.eligibility, eligibility)

    def test_higher_cost_reduces_equal_weight_ending_wealth(self) -> None:
        zero = generate_benchmark_path(
            self.returns,
            EqualWeight(),
            self.constraints,
            evaluation_start="2024-01",
            cost_model=ResearchLinearCost(0.0),
        )
        stressed = generate_benchmark_path(
            self.returns,
            EqualWeight(),
            self.constraints,
            evaluation_start="2024-01",
            cost_model=ResearchLinearCost(50.0),
        )
        zero_wealth = float((1.0 + zero.evaluation.net_returns).prod())
        stressed_wealth = float((1.0 + stressed.evaluation.net_returns).prod())
        self.assertLess(stressed_wealth, zero_wealth)


if __name__ == "__main__":
    unittest.main()
