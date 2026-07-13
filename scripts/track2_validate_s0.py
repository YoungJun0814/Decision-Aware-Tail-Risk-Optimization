"""Validate the Track 2 Solo v1 preregistration and frozen incumbent manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "track2" / "solo_v1_preregistration.yaml"
DEFAULT_REGISTRY = ROOT / "experiments" / "track2_solo_registry.jsonl"
DEFAULT_MANIFEST = (
    ROOT / "artifacts" / "track2" / "phase19_frozen_v1_complete_manifest.json"
)
DEFAULT_LOCK = ROOT / "artifacts" / "track2" / "solo_v1_s0_lock.json"
EXPECTED_MAIN_ASSETS = {
    "SPY",
    "QQQ",
    "XLV",
    "XLP",
    "XLE",
    "TLT",
    "IEF",
    "GLD",
    "VNQ",
    "TIP",
    "DBC",
    "ACWX",
    "BIL",
}
EXPECTED_BENCHMARKS = {f"A{i}" for i in range(1, 7)} | {"A0_common"}
EXPECTED_HYPOTHESES = {f"H{i:02d}" for i in range(1, 13)}


class ValidationError(RuntimeError):
    """Raised when an S0 contract is incomplete or internally inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _load_yaml(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Missing preregistration: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), "Preregistration root must be a mapping.")
    return data


def _load_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Missing JSON artifact: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), f"JSON root must be an object: {path}")
    return data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_assets(config: dict[str, Any]) -> dict[str, Any]:
    mandate = config["mandate"]
    main_assets = mandate["main_universe"]["assets"]
    main_tickers = [item["ticker"] for item in main_assets]
    _require(len(main_tickers) == 13, "Main universe must contain 13 assets.")
    _require(len(main_tickers) == len(set(main_tickers)), "Main tickers must be unique.")
    _require(set(main_tickers) == EXPECTED_MAIN_ASSETS, "Main universe differs from contract.")

    constraints = mandate["constraints"]
    _require(constraints["budget"] == 1.0, "Budget must equal one.")
    _require(0.0 < constraints["non_cash_asset_cap"] <= 1.0, "Invalid asset cap.")
    _require(
        0.0 <= constraints["monthly_one_way_turnover_cap"] <= 1.0,
        "Invalid turnover cap.",
    )

    external = config["confirmatory_protocol"]["external_domain"]
    external_assets = external["assets"]
    external_tickers = [item["ticker"] for item in external_assets]
    _require(len(external_tickers) == 13, "External universe must contain 13 assets.")
    _require(
        len(external_tickers) == len(set(external_tickers)),
        "External tickers must be unique.",
    )
    _require(
        set(main_tickers).isdisjoint(external_tickers),
        "Main and external tickers must be disjoint.",
    )
    _require(
        external["status"] == "metadata_selected_returns_unaccessed",
        "External domain must remain return-unaccessed at S0.",
    )
    _require(external["first_access_log"] is None, "External first access must be null.")
    _require(
        not external["returns_download_allowed_before_winner_freeze"],
        "External returns must remain locked until winner freeze.",
    )
    _require(
        external["hard_minimum_evaluation_months_after_warmup"]
        <= external["preferred_evaluation_months_after_warmup"],
        "External minimum period cannot exceed the preferred period.",
    )
    _require(
        external["performance_based_replacement_allowed"] is False,
        "Performance-based external replacement must be disabled.",
    )
    _require(
        external["evaluations_per_protocol_version"] == 1,
        "Exactly one external evaluation is allowed per protocol version.",
    )
    return {"main_tickers": main_tickers, "external_tickers": external_tickers}


def _validate_contracts(config: dict[str, Any]) -> None:
    _require(config["protocol"]["id"] == "track2_solo_v1", "Unexpected protocol id.")
    _require(config["protocol"]["version"] == "1.0.1", "Unexpected protocol version.")
    _require(
        config["scope"]["main_domain_status"] == "retrospective_only",
        "Main domain must be retrospective only.",
    )
    _require(
        config["data_contract"]["missing_return_fill_value"] is None,
        "Missing returns must never be filled with a numeric value.",
    )
    _require(
        config["cost_contract"]["accounting"]["pretrade_weights_are_drifted"],
        "Cost contract must use drifted pre-trade weights.",
    )
    _require(
        config["cost_contract"]["research_model"]
        ["base_bps_per_100pct_one_way_turnover"]
        == 10.0,
        "Research base cost must be 10 bps.",
    )
    _require(
        config["mandate"]["constraints"]["initial_deployment_turnover_cap_exempt"]
        is True,
        "Initial deployment must be exempt from the turnover cap.",
    )
    _require(
        config["cost_contract"]["research_model"]
        ["initial_deployment_turnover_cap_exempt"]
        is True,
        "Cost and mandate contracts disagree on initial deployment.",
    )
    _require(
        set(config["benchmark_contract"]["mandatory_methods"]) == EXPECTED_BENCHMARKS,
        "Mandatory benchmark panel must be exactly A0-A6.",
    )
    _require(
        config["benchmark_contract"]["common_rules"]["governor_enabled"] is False,
        "Allocator-only primary table must disable the governor.",
    )
    budget = config["development_protocol"]
    _require(budget["structural_hypotheses_max"] == 12, "Hypothesis budget changed.")
    _require(budget["variants_per_hypothesis_max"] == 3, "Variant budget changed.")
    _require(
        set(config["structural_hypotheses"]) == EXPECTED_HYPOTHESES,
        "Structural hypothesis ids must be H01-H12.",
    )
    _require(
        config["confirmatory_protocol"]["main_domain"]["untouched_oos_claim_allowed"]
        is False,
        "Main-domain untouched-OOS claims must be disabled.",
    )
    _require(
        config["inference"]["main_and_external_pooling_allowed"] is False,
        "Retrospective and external samples must not be pooled.",
    )
    _require(
        config["governance"]["confirmatory_failure_reuse_allowed"] is False,
        "Failed confirmatory returns must not be reused for v1 tuning.",
    )


def _validate_registry(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Missing experiment registry: {path}")
    records = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"Invalid registry JSON at line {line_number}: {exc}") from exc
        _require(isinstance(record, dict), f"Registry line {line_number} must be an object.")
        records.append(record)

    headers = [record for record in records if record.get("record_type") == "registry"]
    hypotheses = [record for record in records if record.get("record_type") == "hypothesis"]
    amendments = [record for record in records if record.get("record_type") == "protocol_amendment"]
    _require(len(headers) == 1, "Registry must have exactly one header.")
    _require(headers[0]["version"] == "1.0.1", "Registry protocol version mismatch.")
    _require(len(amendments) == 1, "Registry must record the v1.0.1 feasibility amendment.")
    _require(
        amendments[0]["confirmatory_returns_accessed"] is False,
        "Protocol amendment occurred after confirmatory access.",
    )
    ids = [record.get("id") for record in hypotheses]
    _require(set(ids) == EXPECTED_HYPOTHESES, "Registry hypothesis ids must be H01-H12.")
    _require(len(ids) == len(set(ids)), "Registry hypothesis ids must be unique.")
    for record in hypotheses:
        _require(
            0 <= record["variants_used"] <= record["maximum_variants"] <= 3,
            f"Invalid variant budget for {record['id']}.",
        )
    return {"records": len(records), "hypotheses": len(hypotheses)}


def _validate_manifest(path: Path) -> dict[str, Any]:
    manifest = _load_json(path)
    _require(manifest["status"] == "retrospective_only", "Incumbent status changed.")
    _require(manifest["claim_limits"]["untouched_oos"] is False, "Invalid OOS claim.")
    _require(manifest["claim_limits"]["confirmatory"] is False, "Invalid claim status.")

    checked = 0
    for entry in manifest["files"]:
        artifact = ROOT / entry["path"]
        _require(artifact.is_file(), f"Missing frozen artifact: {entry['path']}")
        _require(artifact.stat().st_size == entry["bytes"], f"Size mismatch: {entry['path']}")
        _require(_sha256(artifact) == entry["sha256"], f"SHA256 mismatch: {entry['path']}")
        checked += 1

    metrics_path = (
        ROOT
        / "results_final"
        / "phase19_final_frozen_v1"
        / "reproduction_full_2016_2025"
        / "metrics.json"
    )
    stored_metrics = _load_json(metrics_path)
    frozen_metrics = manifest["frozen_metrics"]
    metric_pairs = {
        "months": "months",
        "annual_return": "annual_return",
        "annual_volatility": "annual_vol",
        "legacy_zero_rate_sharpe_like": "sharpe",
        "maximum_drawdown": "mdd",
        "trade_cost_bps": "trade_cost_bps",
    }
    for frozen_key, stored_key in metric_pairs.items():
        _require(
            frozen_metrics[frozen_key] == stored_metrics[stored_key],
            f"Frozen metric mismatch: {frozen_key}",
        )
    return {"files_checked": checked, "status": manifest["status"]}


def _validate_lock(path: Path) -> dict[str, Any]:
    lock = _load_json(path)
    _require(lock["protocol_id"] == "track2_solo_v1", "Unexpected S0 lock protocol.")
    _require(lock["stage"] == "S0", "Unexpected lock stage.")
    _require(lock["external_returns_accessed"] is False, "S0 lock reports external access.")
    checked = 0
    for entry in lock["files"]:
        locked_file = ROOT / entry["path"]
        _require(locked_file.is_file(), f"Missing S0 locked file: {entry['path']}")
        _require(locked_file.stat().st_size == entry["bytes"], f"S0 size mismatch: {entry['path']}")
        _require(_sha256(locked_file) == entry["sha256"], f"S0 SHA256 mismatch: {entry['path']}")
        checked += 1
    return {"files_checked": checked, "status": lock["validation_status"]}


def validate(
    config_path: Path,
    registry_path: Path,
    manifest_path: Path,
    lock_path: Path,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    _validate_contracts(config)
    assets = _validate_assets(config)
    registry = _validate_registry(registry_path)
    manifest = _validate_manifest(manifest_path)
    lock = _validate_lock(lock_path)

    external_data_dir = ROOT / "data" / "track2" / "external" / "international_cross_asset_13_v1"
    _require(
        not external_data_dir.exists(),
        "External return directory exists before S7 winner freeze.",
    )

    return {
        "status": "PASS",
        "protocol_id": config["protocol"]["id"],
        "config_sha256": _sha256(config_path),
        "main_asset_count": len(assets["main_tickers"]),
        "external_asset_count": len(assets["external_tickers"]),
        "external_returns_accessed": False,
        "registry": registry,
        "incumbent_manifest": manifest,
        "s0_lock": lock,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = validate(args.config, args.registry, args.manifest, args.lock)
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
