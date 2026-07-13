from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.track2.clock import DecisionClock, FeatureAvailability, causal_asof_join
from src.track2.data import causal_history, common_finite_months, eligibility_mask


class DecisionClockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = DecisionClock()
        self.event = self.clock.event(
            target_period="2025-02",
            signal_cutoff="2025-01-31 16:00:00-05:00",
            decision_time="2025-01-31 17:00:00-05:00",
            execution_time="2025-02-03 09:30:00-05:00",
        )

    def test_event_rejects_timezone_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self.clock.event(
                target_period="2025-02",
                signal_cutoff="2025-01-31 16:00:00",
                decision_time="2025-01-31 17:00:00-05:00",
                execution_time="2025-02-03 09:30:00-05:00",
            )

    def test_feature_must_be_strictly_available_and_lagged(self) -> None:
        valid = FeatureAvailability.create(
            name="macro",
            observation_period="2025-01",
            available_at="2025-01-31 16:30:00-05:00",
            source="fixture",
        )
        self.clock.assert_available(valid, self.event)

        exact_time = FeatureAvailability.create(
            name="late",
            observation_period="2025-01",
            available_at="2025-01-31 17:00:00-05:00",
            source="fixture",
        )
        with self.assertRaisesRegex(ValueError, "strictly before"):
            self.clock.assert_available(exact_time, self.event)

        same_month = FeatureAvailability.create(
            name="same_target_month",
            observation_period="2025-02",
            available_at="2025-01-31 16:30:00-05:00",
            source="fixture",
        )
        with self.assertRaisesRegex(ValueError, "month lag"):
            self.clock.assert_available(same_month, self.event)

    def test_asof_join_is_unchanged_by_future_mutation(self) -> None:
        decisions = pd.DataFrame(
            {
                "decision_time": pd.to_datetime(
                    ["2025-01-31 22:00:00Z", "2025-02-28 22:00:00Z"],
                    utc=True,
                )
            }
        )
        features = pd.DataFrame(
            {
                "available_at": pd.to_datetime(
                    ["2025-01-30 13:00:00Z", "2025-02-27 13:00:00Z"],
                    utc=True,
                ),
                "value": [1.0, 2.0],
            }
        )
        original = causal_asof_join(decisions, features)
        mutated = features.copy()
        mutated.loc[1, "value"] = 999.0
        after_mutation = causal_asof_join(decisions, mutated)
        self.assertEqual(original.loc[0, "value"], after_mutation.loc[0, "value"])
        self.assertEqual(after_mutation.loc[1, "value"], 999.0)

    def test_asof_join_excludes_exact_timestamp_match(self) -> None:
        decisions = pd.DataFrame(
            {"decision_time": pd.to_datetime(["2025-01-31 22:00:00Z"], utc=True)}
        )
        features = pd.DataFrame(
            {
                "available_at": pd.to_datetime(
                    ["2025-01-30 22:00:00Z", "2025-01-31 22:00:00Z"],
                    utc=True,
                ),
                "value": [1.0, 2.0],
            }
        )
        joined = causal_asof_join(decisions, features)
        self.assertEqual(joined.loc[0, "value"], 1.0)


class DataContractTests(unittest.TestCase):
    def test_causal_history_excludes_target_month(self) -> None:
        index = pd.period_range("2024-11", periods=4, freq="M")
        frame = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]}, index=index)
        history = causal_history(frame, "2025-02")
        self.assertEqual(list(history.index), list(index[:3]))

    def test_eligibility_is_unchanged_by_future_mutation(self) -> None:
        index = pd.period_range("2021-01", periods=40, freq="M")
        returns = pd.DataFrame(
            {
                "A": np.linspace(0.0, 0.02, 40),
                "B": np.linspace(0.01, 0.03, 40),
            },
            index=index,
        )
        before = eligibility_mask(returns, "2024-02", minimum_causal_months=36)
        mutated = returns.copy()
        mutated.loc[pd.Period("2024-04", freq="M"), "A"] = np.nan
        after = eligibility_mask(mutated, "2024-02", minimum_causal_months=36)
        pd.testing.assert_series_equal(before, after)

    def test_latest_missing_and_stale_assets_are_ineligible(self) -> None:
        index = pd.period_range("2020-01", periods=37, freq="M")
        returns = pd.DataFrame(0.01, index=index, columns=["A", "B", "C"])
        returns.loc[index[-1], "B"] = np.nan
        stale = pd.Series({"A": False, "B": False, "C": True})
        mask = eligibility_mask(
            returns,
            "2023-02",
            minimum_causal_months=36,
            stale_price=stale,
        )
        self.assertTrue(mask["A"])
        self.assertFalse(mask["B"])
        self.assertFalse(mask["C"])

    def test_common_months_drop_missing_without_zero_fill(self) -> None:
        index = pd.period_range("2025-01", periods=3, freq="M")
        mask = common_finite_months(
            {
                "candidate": pd.Series([0.1, np.nan, 0.2], index=index),
                "A0": pd.Series([0.0, 0.0, 0.0], index=index),
            }
        )
        self.assertEqual(mask.tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
