from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.track2.artifacts import build_snapshot_manifest, verify_snapshot_manifest
from src.track2.metrics import (
    annualized_certainty_equivalent,
    annualized_return,
    conditional_drawdown_at_risk,
    crra_utility,
    excess_sharpe,
    expected_shortfall,
    maximum_drawdown,
)


class MetricContractTests(unittest.TestCase):
    def test_constant_return_ce_and_annual_return(self) -> None:
        returns = np.full(12, 0.01)
        expected_annual = 1.01**12 - 1.0
        self.assertAlmostEqual(annualized_return(returns), expected_annual)
        self.assertAlmostEqual(
            annualized_certainty_equivalent(returns, gamma=5.0),
            expected_annual,
        )

    def test_excess_sharpe_requires_explicit_aligned_rf(self) -> None:
        index = pd.period_range("2024-01", periods=4, freq="M")
        returns = pd.Series([0.01, 0.02, -0.01, 0.03], index=index)
        risk_free = pd.Series([0.001, 0.001, 0.001, 0.001], index=index)
        value = excess_sharpe(returns, risk_free)
        expected = np.mean(returns - risk_free) / np.std(returns - risk_free, ddof=1) * np.sqrt(12)
        self.assertAlmostEqual(value, expected)

        shifted = risk_free.copy()
        shifted.index = pd.period_range("2024-02", periods=4, freq="M")
        with self.assertRaisesRegex(ValueError, "exact same index"):
            excess_sharpe(returns, shifted)

    def test_drawdown_and_tail_loss_signs(self) -> None:
        returns = np.array([0.10, -0.20, 0.05, -0.10])
        self.assertLess(maximum_drawdown(returns), 0.0)
        self.assertGreater(expected_shortfall(returns, alpha=0.75), 0.0)
        self.assertGreater(conditional_drawdown_at_risk(returns, alpha=0.75), 0.0)

    def test_crra_rejects_nonpositive_gross_wealth(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            crra_utility([1.0, 0.0], gamma=5.0)


class SnapshotManifestTests(unittest.TestCase):
    def test_snapshot_hash_detects_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "returns.csv"
            source.write_text("date,A\n2025-01,0.01\n", encoding="utf-8")
            manifest = build_snapshot_manifest(
                [source],
                root=root,
                provider="fixture",
                provider_version="1.0",
                query={"field": "total_return"},
                retrieved_at="2026-07-13T00:00:00+09:00",
            )
            verify_snapshot_manifest(manifest, root=root)
            source.write_text("date,A\n2025-01,0.99\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_snapshot_manifest(manifest, root=root)


if __name__ == "__main__":
    unittest.main()
