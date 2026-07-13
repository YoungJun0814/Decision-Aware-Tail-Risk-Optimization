"""Validate Track 2 S1 data, clock, RF, and self-financing foundations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.track2.artifacts import verify_snapshot_manifest
from src.track2.data import validate_total_return_frame
from track2_validate_s0 import (
    DEFAULT_CONFIG,
    DEFAULT_LOCK,
    DEFAULT_MANIFEST,
    DEFAULT_REGISTRY,
    validate as validate_s0,
)


DEFAULT_MAIN = ROOT / "data" / "track2" / "main" / "main_13_v1"
DEFAULT_RF = ROOT / "data" / "track2" / "rf" / "ken_french_monthly_v1"
DEFAULT_LEGACY_AUDIT = ROOT / "artifacts" / "track2" / "main_data_cache_audit.json"


def _load_json(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_main_snapshot(config: dict[str, object], snapshot_dir: Path) -> dict[str, object]:
    manifest_path = snapshot_dir / "manifest.json"
    manifest = _load_json(manifest_path)
    verify_snapshot_manifest(manifest, root=snapshot_dir)
    expected_assets = [
        item["ticker"] for item in config["mandate"]["main_universe"]["assets"]
    ]
    if manifest["assets"] != expected_assets:
        raise ValueError("Main snapshot manifest asset order differs from preregistration.")
    if manifest["domain"] != "main_retrospective" or manifest["official_external_evidence"]:
        raise ValueError("Main snapshot has an invalid evidence classification.")
    if manifest["provider_version"] != yf.__version__:
        raise ValueError("Installed yfinance version differs from the snapshot provider version.")

    returns = pd.read_csv(
        snapshot_dir / "fill_to_next_fill_total_returns.csv",
        index_col="Period",
    )
    returns.index = pd.PeriodIndex(returns.index, freq="M", name="Period")
    returns = returns.reindex(columns=expected_assets)
    validate_total_return_frame(returns)
    if returns.isna().any().any():
        raise ValueError("Main snapshot contains missing holding-period returns.")

    adjusted_open = pd.read_csv(
        snapshot_dir / "monthly_first_common_adjusted_open.csv",
        index_col="Period",
    )
    adjusted_open.index = pd.PeriodIndex(adjusted_open.index, freq="M", name="Period")
    adjusted_open = adjusted_open.reindex(columns=expected_assets)
    recomputed = (adjusted_open.shift(-1) / adjusted_open - 1.0).iloc[:-1]
    recomputed = recomputed.reindex(returns.index)
    difference = np.abs(recomputed.to_numpy() - returns.to_numpy())
    maximum_return_error = float(np.max(difference))
    if maximum_return_error > 5.0e-15:
        raise ValueError(f"Derived main return mismatch: {maximum_return_error:.12g}")

    calendar = pd.read_csv(snapshot_dir / "execution_calendar.csv", index_col="Period")
    calendar.index = pd.PeriodIndex(calendar.index, freq="M", name="Period")
    if not calendar.index.equals(returns.index):
        raise ValueError("Execution calendar and main returns use different periods.")
    starts = pd.to_datetime(calendar["execution_date"], errors="raise")
    ends = pd.to_datetime(calendar["next_execution_date"], errors="raise")
    if not (starts < ends).all():
        raise ValueError("Execution calendar contains a non-positive holding interval.")
    if not (starts.dt.to_period("M") == calendar.index).all():
        raise ValueError("Execution dates do not belong to their holding-start periods.")

    return {
        "manifest_sha256": _sha256(manifest_path),
        "rows": len(returns),
        "assets": len(expected_assets),
        "start_period": str(returns.index.min()),
        "end_period": str(returns.index.max()),
        "maximum_return_recompute_error": maximum_return_error,
        "missing_returns": int(returns.isna().sum().sum()),
    }


def validate_rf_snapshot(main_snapshot_dir: Path, rf_snapshot_dir: Path) -> dict[str, object]:
    manifest_path = rf_snapshot_dir / "manifest.json"
    manifest = _load_json(manifest_path)
    verify_snapshot_manifest(manifest, root=rf_snapshot_dir)
    if manifest["domain"] != "academic_risk_free" or manifest["investable_cash_proxy"]:
        raise ValueError("RF snapshot is not classified as academic non-investable RF.")
    if manifest["main_snapshot_manifest_sha256"] != _sha256(
        main_snapshot_dir / "manifest.json"
    ):
        raise ValueError("RF snapshot is aligned to a different main snapshot.")

    main_returns = pd.read_csv(
        main_snapshot_dir / "fill_to_next_fill_total_returns.csv",
        index_col="Period",
    )
    rf = pd.read_csv(rf_snapshot_dir / "academic_rf_aligned.csv", index_col="Period")
    if list(rf.columns) != ["RF"]:
        raise ValueError("Academic RF file must contain exactly one RF column.")
    if not main_returns.index.equals(rf.index):
        raise ValueError("Academic RF and main returns are not exactly aligned.")
    values = rf["RF"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Academic RF contains non-finite values.")
    return {
        "manifest_sha256": _sha256(manifest_path),
        "rows": len(rf),
        "start_period": str(rf.index[0]),
        "end_period": str(rf.index[-1]),
        "mean_monthly_rf": float(values.mean()),
        "investable_cash_proxy": False,
    }


def validate_s1(
    *,
    config_path: Path,
    main_snapshot_dir: Path,
    rf_snapshot_dir: Path,
    legacy_audit_path: Path,
) -> dict[str, object]:
    s0 = validate_s0(DEFAULT_CONFIG, DEFAULT_REGISTRY, DEFAULT_MANIFEST, DEFAULT_LOCK)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    main = validate_main_snapshot(config, main_snapshot_dir)
    rf = validate_rf_snapshot(main_snapshot_dir, rf_snapshot_dir)

    legacy_audit = _load_json(legacy_audit_path)
    expected_failures = {"universe_mismatch", "missing_provenance_manifest"}
    if legacy_audit["status"] != "FAIL" or not expected_failures.issubset(
        legacy_audit["failure_reasons"]
    ):
        raise ValueError("Legacy main cache audit no longer records the known invalid state.")
    external_dir = ROOT / "data" / "track2" / "external" / "international_cross_asset_13_v1"
    if external_dir.exists():
        raise ValueError("External return directory exists before S7 winner freeze.")
    return {
        "status": "PASS",
        "protocol_id": config["protocol"]["id"],
        "protocol_version": config["protocol"]["version"],
        "s0_status": s0["status"],
        "main_snapshot": main,
        "academic_rf_snapshot": rf,
        "legacy_cache_status": "REJECTED",
        "external_returns_accessed": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--main-snapshot-dir", type=Path, default=DEFAULT_MAIN)
    parser.add_argument("--rf-snapshot-dir", type=Path, default=DEFAULT_RF)
    parser.add_argument("--legacy-audit", type=Path, default=DEFAULT_LEGACY_AUDIT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = validate_s1(
            config_path=args.config.resolve(),
            main_snapshot_dir=args.main_snapshot_dir.resolve(),
            rf_snapshot_dir=args.rf_snapshot_dir.resolve(),
            legacy_audit_path=args.legacy_audit.resolve(),
        )
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
