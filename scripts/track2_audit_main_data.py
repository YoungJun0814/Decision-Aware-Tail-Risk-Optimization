"""Audit a candidate main-universe return cache before Track 2 snapshot promotion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "track2" / "solo_v1_preregistration.yaml"
DEFAULT_INPUT = ROOT / "data" / "cache" / "asset_monthly_returns_13.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(config_path: Path, input_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected = [
        item["ticker"] for item in config["mandate"]["main_universe"]["assets"]
    ]
    frame = pd.read_csv(input_path)
    reasons: list[str] = []
    if "Date" not in frame:
        raise ValueError("Candidate cache has no Date column.")
    dates = pd.to_datetime(frame.pop("Date"), errors="coerce")
    if dates.isna().any():
        reasons.append("invalid_dates")
    observed = list(frame.columns)
    missing_assets = sorted(set(expected) - set(observed))
    unexpected_assets = sorted(set(observed) - set(expected))
    if missing_assets or unexpected_assets:
        reasons.append("universe_mismatch")
    if len(observed) != len(set(observed)):
        reasons.append("duplicate_asset_columns")
    if dates.duplicated().any():
        reasons.append("duplicate_dates")
    if not dates.is_monotonic_increasing:
        reasons.append("unsorted_dates")

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        reasons.append("infinite_returns")
    finite = values[np.isfinite(values)]
    if finite.size and (finite <= -1.0).any():
        reasons.append("return_leq_minus_one")

    sidecar = input_path.with_suffix(".manifest.json")
    if not sidecar.is_file():
        reasons.append("missing_provenance_manifest")
    else:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        required = {"provider", "provider_version", "query", "retrieved_at", "sha256"}
        if not required.issubset(metadata):
            reasons.append("incomplete_provenance_manifest")
        elif metadata["sha256"] != sha256_file(input_path):
            reasons.append("provenance_hash_mismatch")

    status = "PASS" if not reasons else "FAIL"
    return {
        "schema_version": "1.0.0",
        "status": status,
        "official_track2_input": status == "PASS",
        "input_path": input_path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(input_path),
        "bytes": input_path.stat().st_size,
        "rows": len(frame),
        "start": None if dates.isna().all() else str(dates.min().date()),
        "end": None if dates.isna().all() else str(dates.max().date()),
        "expected_assets": expected,
        "observed_assets": observed,
        "missing_assets": missing_assets,
        "unexpected_assets": unexpected_assets,
        "missing_values_by_asset": {
            asset: int(count) for asset, count in numeric.isna().sum().items()
        },
        "provenance_manifest": sidecar.relative_to(ROOT).as_posix(),
        "failure_reasons": reasons,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Return zero after writing a FAIL report; official validation omits this flag.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = audit(args.config.resolve(), args.input.resolve())
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "PASS" or args.report_only else 1


if __name__ == "__main__":
    raise SystemExit(main())
