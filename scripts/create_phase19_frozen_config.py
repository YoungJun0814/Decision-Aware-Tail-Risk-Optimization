"""Create the Phase 19 final frozen config from the structural-v2 leaderboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml

from final_freeze_utils import (
    ROOT,
    collect_git_state,
    collect_python_env,
    sha256_file,
    sha256_text,
    write_json,
)


DEFAULT_SOURCE_DIR = ROOT / "results_runpod" / "phase19_structural_v2_current_upstream_local_v1"
DEFAULT_LABEL = "PHASE19_STRUCT_15_srb_off_expert_slower_reentry"
DEFAULT_CONFIG_PATH = ROOT / "configs" / "final" / "phase19_final_frozen_v1.yaml"
DEFAULT_MANIFEST_PATH = ROOT / "configs" / "final" / "phase19_final_frozen_v1_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a single frozen Phase 19 config.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--label", type=str, default=DEFAULT_LABEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_PATH)
    return parser.parse_args()


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_json_file(path: Path) -> Dict[str, Any]:
    with require_file(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_config_json(row: pd.Series) -> Dict[str, Any]:
    raw = row.get("resolved_config_json")
    if not isinstance(raw, str) or not raw.strip():
        raw = row.get("config_json")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Selected leaderboard row has no config JSON.")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError("Selected config JSON did not parse to an object.")
    return parsed


def clean_overlay_config(config: Dict[str, Any]) -> Dict[str, Any]:
    allowed = [
        "mix",
        "sleeve",
        "s1",
        "s3",
        "s7",
        "srb",
        "stop",
        "expert",
        "tilt",
        "brake",
        "meta",
        "allocator",
        "hier",
        "policy",
        "growth_floor",
        "rebalance",
    ]
    return {key: config.get(key) for key in allowed if key in config}


def source_hashes(source_dir: Path) -> Dict[str, str]:
    files = [
        "leaderboard.csv",
        "best_overlay_v2_nonlev.json",
        "search_methodology.json",
        "upstream_snapshot/pit_shift_manifest.json",
        "upstream_snapshot_manifest.json",
    ]
    hashes: Dict[str, str] = {}
    for rel in files:
        path = source_dir / rel
        if path.exists():
            hashes[rel] = sha256_file(path)
    return hashes


def build_config(source_dir: Path, label: str) -> Dict[str, Any]:
    leaderboard_path = require_file(source_dir / "leaderboard.csv")
    leaderboard = pd.read_csv(leaderboard_path)
    matches = leaderboard.loc[leaderboard["label"] == label]
    if matches.empty:
        raise ValueError(f"Label not found in leaderboard: {label}")
    row = matches.iloc[0]
    overlay = clean_overlay_config(parse_config_json(row))

    search_methodology_path = source_dir / "search_methodology.json"
    search_methodology = load_json_file(search_methodology_path) if search_methodology_path.exists() else {}
    pit_manifest_path = source_dir / "upstream_snapshot" / "pit_shift_manifest.json"
    pit_manifest = load_json_file(pit_manifest_path) if pit_manifest_path.exists() else {}

    expected = {
        "months": int(row.get("psr_sample_months", 114)),
        "sharpe": float(row["sharpe"]),
        "annual_return": float(row["return"]),
        "annual_vol": float(row["vol"]),
        "mdd": float(row["mdd"]),
        "triple": bool(row["triple"]),
        "trade_cost_bps": float(row.get("trade_cost_bps", 10.0)),
        "cost_stress_bps": float(row.get("cost_stress_bps", 20.0)),
        "cost_stress_sharpe": float(row.get("cost_stress_sharpe", float("nan"))),
        "cost_stress_return": float(row.get("cost_stress_return", float("nan"))),
        "cost_stress_mdd": float(row.get("cost_stress_mdd", float("nan"))),
        "cost_stress_triple": bool(row.get("cost_stress_triple", False)),
    }

    config = {
        "name": "PHASE19_FINAL_FROZEN_V1",
        "source_label": label,
        "source_result_dir": str(source_dir.relative_to(ROOT) if source_dir.is_relative_to(ROOT) else source_dir),
        "upstream_dir": search_methodology.get("upstream_dir", "results_runpod/phase17/step1"),
        "asset_universe": "13_assets",
        "trade_cost_bps": expected["trade_cost_bps"],
        "cost_stress_bps": expected["cost_stress_bps"],
        "period": {
            "start": "2016-07-31",
            "end": "2025-12-31",
        },
        "regime": {
            "source": "pit_4state",
            "decision_lag": "t_minus_1_for_month_t",
            "warmup_policy": "neutral_fill_no_backfill",
            "manifest": pit_manifest,
        },
        "weight_semantics": row.get("weights_semantics", "realized_average_executed_weights"),
        "overlay_config": overlay,
        "expected_full_sample_metrics": expected,
        "guardrails": {
            "candidate_generation_allowed": False,
            "ranking_allowed": False,
            "config_mutation_allowed": False,
            "selection_note": search_methodology.get("interpretation_guardrail", ""),
        },
    }
    config["config_sha256"] = sha256_text(yaml.safe_dump(config, sort_keys=True))
    return config


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    config = build_config(source_dir, args.label)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=False)

    manifest = {
        "config_path": str(args.out),
        "config_sha256": sha256_file(args.out),
        "source_dir": str(source_dir),
        "source_hashes": source_hashes(source_dir),
        "git": collect_git_state(ROOT),
        "python_env": collect_python_env(),
    }
    write_json(args.manifest_out, manifest)
    print(f"[OK] Wrote frozen config: {args.out}")
    print(f"[OK] Wrote manifest: {args.manifest_out}")


if __name__ == "__main__":
    main()

