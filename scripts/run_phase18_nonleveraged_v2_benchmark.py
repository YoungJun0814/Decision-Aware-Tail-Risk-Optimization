"""
Overlay V2 benchmark for the non-leveraged Phase 18 path.

This runner benchmarks:
1. The current paper-safe non-leveraged reference stacks.
2. A fully-invested growth/defensive/cash allocator that replaces large idle BIL balances.
3. Stronger agreement-conditioned sleeve mixing.
4. A next-day soft/hard stop-loss state machine that de-risks into the defensive sleeve first.
5. Combined V2 full-stack and unified stacks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "scripts" / "run_phase18_paper_safe_ablation.py"
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase18_nonleveraged_v2"

GROWTH_PREFERRED = ["QQQ", "SPY", "XLE", "VNQ", "DBC", "VEU"]
DEFENSIVE_PREFERRED = ["TLT", "IEF", "GLD", "TIP", "XLV", "XLP"]
HIGH_BETA_ASSETS = ["QQQ", "SPY", "XLE", "VNQ", "DBC", "VEU"]
HARD_DEFENSIVE_ASSETS = ["TLT", "IEF", "GLD", "TIP", "XLV", "XLP"]
INFLATION_DEFENSE_ASSETS = ["XLE", "DBC", "GLD", "TIP", "XLP", "XLV"]
CRISIS_CONVEXITY_ASSETS = ["TLT", "IEF", "GLD", "TIP", "XLV", "XLP"]
INFLATION_CRISIS_DAMP_ASSETS = ["QQQ", "SPY", "VNQ", "VEU", "TLT", "IEF"]
RECOVERY_PREFERRED_ASSETS = ["SPY", "QQQ", "XLE", "VNQ", "VEU", "DBC"]
DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_BOOTSTRAP_BLOCK_SIZE = 6


def load_engine():
    spec = importlib.util.spec_from_file_location("phase18_paper_safe_engine", ENGINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load engine from {ENGINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("phase18_paper_safe_engine", module)
    spec.loader.exec_module(module)
    return module


psa = load_engine()

UPSTREAM_PIT_MANIFEST = getattr(
    psa,
    "PHASE17_STEP1_DIR",
    ROOT / "results_runpod" / "phase17" / "step1",
) / "pit_shift_manifest.json"


REFERENCE_FULLSTACK = {
    "mix": {"mode": "hard", "high_threshold": 0.80, "high_mix": 0.65, "base_mix": 0.50, "lookback": 3, "tie_tol": 0.002},
    "s3": {"mode": "hard", "threshold": 0.82, "high": 1.30, "low": 0.85},
    "srb": {"bull_mult": 1.15, "crisis_mult": 0.40, "correction_alpha": 0.50, "min_bil_bull": 0.0, "min_bil_sideways": 0.02, "min_bil_correction": 0.05, "min_bil_crisis": 0.10},
    "s1": {"base_target_vol": 0.10, "bull_scale": 1.20, "crisis_scale": 0.70, "correction_alpha": 0.50, "lookback": 3, "max_leverage": 1.60, "allow_leverage": False, "gross_cap": 1.0},
    "s2": {"sl_thresh": -0.020, "reentry_mode": "spy", "reentry_thresh": 0.010, "reentry_fraction": 0.50, "post_stop_fraction": 0.0, "bull_sl_scale": 1.0, "sideways_sl_scale": 1.0, "crisis_sl_scale": 1.0},
}

REFERENCE_UNIFIED = {
    **REFERENCE_FULLSTACK,
    "s7": {"dd0": 1.10, "dd3": 1.00, "dd6": 0.80, "dd9": 0.60, "allow_leverage": False, "gross_cap": 1.0},
}


def full_grids() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "mix_v2": [
            {"mode": "hard", "high_threshold": 0.80, "high_mix": 0.70, "base_mix": 0.50, "lookback": 3, "tie_tol": 0.002},
            {"mode": "hard", "high_threshold": 0.82, "high_mix": 0.75, "base_mix": 0.50, "lookback": 3, "tie_tol": 0.002},
            {"mode": "smooth", "sim_low": 0.74, "sim_high": 0.95, "high_mix": 0.72, "base_mix": 0.50, "lookback": 3, "tie_tol": 0.002},
            {"mode": "smooth", "sim_low": 0.78, "sim_high": 0.97, "high_mix": 0.78, "base_mix": 0.50, "lookback": 6, "tie_tol": 0.003},
            {"mode": "hard", "high_threshold": 0.82, "high_mix": 0.75, "base_mix": 0.50, "lookback": 3, "tie_tol": 0.002, "switch_band": 0.004, "cost_gate_scale": 4.0, "cost_gate_buffer": 0.0010, "cost_gate_similarity_floor": 0.90},
            {"mode": "smooth", "sim_low": 0.78, "sim_high": 0.97, "high_mix": 0.76, "base_mix": 0.50, "lookback": 6, "tie_tol": 0.003, "switch_band": 0.005, "cost_gate_mode": "score", "cost_gate_scale": 5.0, "switch_buffer": 0.0015, "cost_similarity_scale": 0.0010, "min_edge_cost_ratio": 2.0},
        ],
        "sleeve_v2": [
            {"cash_bull": 0.00, "cash_sideways": 0.00, "cash_correction": 0.02, "cash_crisis": 0.05, "confidence_cash_relief": 0.00, "sim_high": 0.92},
            {"cash_bull": 0.00, "cash_sideways": 0.00, "cash_correction": 0.01, "cash_crisis": 0.03, "confidence_cash_relief": 0.01, "sim_high": 0.90},
            {"cash_bull": 0.00, "cash_sideways": 0.00, "cash_correction": 0.00, "cash_crisis": 0.02, "confidence_cash_relief": 0.02, "sim_high": 0.90},
            {"cash_bull": 0.00, "cash_sideways": 0.00, "cash_correction": 0.00, "cash_crisis": 0.00, "confidence_cash_relief": 0.00, "sim_high": 0.90},
        ],
        "tilt_v2": [
            {"bull_strength": 0.00, "bull_sim_threshold": 0.80, "crisis_def_strength": 0.00},
            {"bull_strength": 0.20, "bull_sim_threshold": 0.80, "crisis_def_strength": 0.20},
            {"bull_strength": 0.35, "bull_sim_threshold": 0.82, "crisis_def_strength": 0.30},
            {"bull_strength": 0.50, "bull_sim_threshold": 0.84, "crisis_def_strength": 0.35},
        ],
        "srb_v2": [
            {"bull_mult": 1.15, "crisis_mult": 0.50, "correction_alpha": 0.50},
            {"bull_mult": 1.20, "crisis_mult": 0.45, "correction_alpha": 0.50},
            {"bull_mult": 1.25, "crisis_mult": 0.40, "correction_alpha": 0.55},
            {"bull_mult": 1.30, "crisis_mult": 0.35, "correction_alpha": 0.60},
        ],
        "s1_v2": [
            {"base_target_vol": 0.10, "bull_scale": 1.20, "crisis_scale": 0.70, "correction_alpha": 0.50, "lookback": 3, "max_leverage": 1.60},
            {"base_target_vol": 0.10, "bull_scale": 1.30, "crisis_scale": 0.65, "correction_alpha": 0.50, "lookback": 3, "max_leverage": 1.60},
            {"base_target_vol": 0.10, "bull_scale": 1.40, "crisis_scale": 0.60, "correction_alpha": 0.55, "lookback": 3, "max_leverage": 1.60},
            {"base_target_vol": 0.10, "bull_scale": 1.50, "crisis_scale": 0.55, "correction_alpha": 0.55, "lookback": 6, "max_leverage": 1.60},
        ],
        "s3_v2": [
            {"mode": "hard", "threshold": 0.80, "high": 1.30, "low": 0.85},
            {"mode": "hard", "threshold": 0.82, "high": 1.40, "low": 0.90},
            {"mode": "smooth", "sim_low": 0.74, "sim_high": 0.95, "high": 1.35, "low": 0.90},
            {"mode": "smooth", "sim_low": 0.78, "sim_high": 0.97, "high": 1.45, "low": 0.92},
        ],
        "s7_v2": [
            {"dd0": 1.00, "dd3": 1.00, "dd6": 0.90, "dd9": 0.75, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.05, "dd3": 1.00, "dd6": 0.85, "dd9": 0.70, "allow_leverage": False, "gross_cap": 1.0},
            {"dd0": 1.10, "dd3": 1.00, "dd6": 0.80, "dd9": 0.65, "allow_leverage": False, "gross_cap": 1.0},
        ],
        "brake_v2": [
            {"lookback": 3, "loss_floor": 0.030, "sim_low": 0.78, "sim_high": 0.97, "regime_floor": 0.35, "regime_cap": 0.80, "crisis_weight": 1.25, "vol_trigger": 1.05, "vol_cap": 1.40, "min_factor": 0.75, "crowding_weight": 0.00},
            {"lookback": 3, "loss_floor": 0.030, "sim_low": 0.78, "sim_high": 0.97, "regime_floor": 0.30, "regime_cap": 0.75, "crisis_weight": 1.35, "vol_trigger": 1.00, "vol_cap": 1.35, "min_factor": 0.68, "crowding_weight": 0.35, "crowding_floor": 0.42, "crowding_cap": 0.60, "crowding_lookback_days": 63},
            {"lookback": 6, "loss_floor": 0.040, "sim_low": 0.74, "sim_high": 0.95, "regime_floor": 0.32, "regime_cap": 0.78, "crisis_weight": 1.30, "vol_trigger": 1.00, "vol_cap": 1.30, "min_factor": 0.72, "crowding_weight": 0.45, "crowding_floor": 0.40, "crowding_cap": 0.58, "crowding_lookback_days": 126},
        ],
        "stop_v2": [
            {"soft_sl_thresh": -0.020, "hard_sl_thresh": -0.035, "soft_growth_frac": 0.55, "soft_cash": 0.00, "hard_growth_frac": 0.20, "hard_cash": 0.05, "reentry_mode": "portfolio", "reentry_thresh": 0.008, "reentry_fraction": 0.70, "bull_soft_scale": 1.20, "sideways_soft_scale": 1.00, "crisis_soft_scale": 0.85, "bull_hard_scale": 1.10, "sideways_hard_scale": 1.00, "crisis_hard_scale": 0.80},
            {"soft_sl_thresh": -0.022, "hard_sl_thresh": -0.040, "soft_growth_frac": 0.60, "soft_cash": 0.00, "hard_growth_frac": 0.25, "hard_cash": 0.00, "reentry_mode": "portfolio", "reentry_thresh": 0.006, "reentry_fraction": 0.85, "bull_soft_scale": 1.25, "sideways_soft_scale": 1.00, "crisis_soft_scale": 0.80, "bull_hard_scale": 1.15, "sideways_hard_scale": 1.00, "crisis_hard_scale": 0.75},
            {"soft_sl_thresh": -0.025, "hard_sl_thresh": -0.045, "soft_growth_frac": 0.65, "soft_cash": 0.00, "hard_growth_frac": 0.30, "hard_cash": 0.00, "reentry_mode": "spy", "reentry_thresh": 0.008, "reentry_fraction": 1.00, "bull_soft_scale": 1.30, "sideways_soft_scale": 1.00, "crisis_soft_scale": 0.80, "bull_hard_scale": 1.20, "sideways_hard_scale": 1.00, "crisis_hard_scale": 0.75},
            {"soft_sl_thresh": -0.018, "hard_sl_thresh": -0.030, "soft_growth_frac": 0.50, "soft_cash": 0.02, "hard_growth_frac": 0.10, "hard_cash": 0.08, "reentry_mode": "portfolio", "reentry_thresh": 0.005, "reentry_fraction": 1.00, "bull_soft_scale": 1.15, "sideways_soft_scale": 1.00, "crisis_soft_scale": 0.85, "bull_hard_scale": 1.05, "sideways_hard_scale": 1.00, "crisis_hard_scale": 0.80},
            {"soft_sl_thresh": -0.020, "hard_sl_thresh": -0.035, "soft_growth_frac": 0.55, "soft_cash": 0.00, "hard_growth_frac": 0.20, "hard_cash": 0.05, "reentry_mode": "portfolio", "reentry_thresh": 0.008, "reentry_fraction": 0.70, "bull_soft_scale": 1.20, "sideways_soft_scale": 1.00, "crisis_soft_scale": 0.85, "bull_hard_scale": 1.10, "sideways_hard_scale": 1.00, "crisis_hard_scale": 0.80, "max_switches_per_month": 2, "min_stop_days": 2, "reentry_confirm_days": 2, "switch_cooldown_days": 3, "cost_floor_scale": 2.0, "monthly_turnover_budget": 0.0015, "soft_transition_fraction": 0.70, "hard_transition_fraction": 0.85, "reentry_transition_fraction": 0.70, "reentry_cost_buffer_scale": 2.0},
            {"soft_sl_thresh": -0.022, "hard_sl_thresh": -0.040, "soft_growth_frac": 0.60, "soft_cash": 0.00, "hard_growth_frac": 0.25, "hard_cash": 0.00, "reentry_mode": "portfolio", "reentry_thresh": 0.006, "reentry_fraction": 0.85, "bull_soft_scale": 1.25, "sideways_soft_scale": 1.00, "crisis_soft_scale": 0.80, "bull_hard_scale": 1.15, "sideways_hard_scale": 1.00, "crisis_hard_scale": 0.75, "max_switches_per_month": 2, "min_stop_days": 2, "reentry_confirm_days": 2, "switch_cooldown_days": 3, "cost_floor_scale": 2.0, "monthly_turnover_budget": 0.0015, "rmt_lookback_days": 63, "rmt_reentry_scale_floor": 0.42, "rmt_reentry_scale_cap": 0.60, "rmt_min_reentry_scale": 0.55, "soft_transition_fraction": 0.70, "hard_transition_fraction": 0.85, "reentry_transition_fraction": 0.65, "reentry_cost_buffer_scale": 2.0},
        ],
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_date_summary(path: Path) -> Dict[str, Any]:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Upstream snapshot file is empty: {path}")
    date_col = str(df.columns[0])
    dates = pd.to_datetime(df.iloc[:, 0], errors="raise")
    return {
        "rows": int(len(df)),
        "date_col": date_col,
        "date_start": dates.iloc[0].date().isoformat(),
        "date_end": dates.iloc[-1].date().isoformat(),
        "columns": [str(col) for col in df.columns],
    }


def archive_upstream_snapshot(out_dir: Path) -> None:
    upstream_dir = Path(psa.PHASE17_STEP1_DIR)
    snapshot_dir = out_dir / "upstream_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        "ExpA_R6_pit_shifted_returns.csv",
        "ExpA_R6_pit_shifted_weights.csv",
        "ExpA_R7_pit_shifted_returns.csv",
        "ExpA_R7_pit_shifted_weights.csv",
    ]

    file_manifest: Dict[str, Any] = {}
    for filename in required_files:
        src = upstream_dir / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing required upstream snapshot file: {src}")
        dst = snapshot_dir / filename
        shutil.copy2(src, dst)
        file_manifest[filename] = {
            "source_path": _display_path(src),
            "sha256": _sha256_file(dst),
            **_csv_date_summary(dst),
        }

    pit_manifest_src = upstream_dir / "pit_shift_manifest.json"
    pit_manifest_entry = None
    if pit_manifest_src.exists():
        pit_manifest_dst = snapshot_dir / pit_manifest_src.name
        shutil.copy2(pit_manifest_src, pit_manifest_dst)
        pit_manifest_entry = {
            "source_path": _display_path(pit_manifest_src),
            "filename": pit_manifest_src.name,
            "sha256": _sha256_file(pit_manifest_dst),
        }

    snapshot_manifest = {
        "source_dir": _display_path(upstream_dir),
        "copied_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": file_manifest,
        "pit_shift_manifest": pit_manifest_entry,
    }
    with open(out_dir / "upstream_snapshot_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(snapshot_manifest, handle, ensure_ascii=False, indent=2)


def quick_grids() -> Dict[str, List[Dict[str, Any]]]:
    grids = full_grids()
    return {
        "mix_v2": [grids["mix_v2"][1], grids["mix_v2"][-1]],
        "sleeve_v2": grids["sleeve_v2"][:2],
        "tilt_v2": grids["tilt_v2"][:2],
        "srb_v2": grids["srb_v2"][:2],
        "s1_v2": grids["s1_v2"][:2],
        "s3_v2": grids["s3_v2"][:2],
        "s7_v2": grids["s7_v2"][:2],
        "brake_v2": grids["brake_v2"][:2],
        "stop_v2": [grids["stop_v2"][0], grids["stop_v2"][-1]],
    }


SINGLE_FAMILY_CONFIG_KEY = {
    "mix_v2": "mix",
    "sleeve_v2": "sleeve",
    "tilt_v2": "tilt",
    "srb_v2": "srb",
    "s1_v2": "s1",
    "s3_v2": "s3",
    "s7_v2": "s7",
    "brake_v2": "brake",
    "stop_v2": "stop",
}


def clone_config(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if config is None:
        return None
    return json.loads(json.dumps(config, ensure_ascii=False, default=psa._json_default))


def base_overlay_config() -> Dict[str, Any]:
    grids = full_grids()
    return {
        "mix": clone_config(REFERENCE_FULLSTACK["mix"]),
        "sleeve": clone_config(grids["sleeve_v2"][0]),
        "tilt": clone_config(grids["tilt_v2"][0]),
        "srb": clone_config(REFERENCE_FULLSTACK["srb"]),
        "s1": clone_config(REFERENCE_FULLSTACK["s1"]),
        "s3": clone_config(REFERENCE_FULLSTACK["s3"]),
        "stop": clone_config(grids["stop_v2"][0]),
    }


def parse_config_json(record: Dict[str, Any]) -> Dict[str, Any]:
    config_json = record.get("config_json")
    if not config_json:
        return {}
    return json.loads(config_json)


def resolve_overlay_config(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return the full config actually used by an overlay-v2 record."""
    config = parse_config_json(record)
    family = str(record.get("family", ""))
    if not config:
        return {}

    required_full_keys = {"mix", "sleeve", "srb", "s1", "s3", "stop"}
    if family in {"fullstack_v2_nonlev", "unified_v2_nonlev"} or required_full_keys <= set(config):
        return clone_config(config) or {}

    component_key = SINGLE_FAMILY_CONFIG_KEY.get(family)
    if component_key is None:
        return {}

    resolved = base_overlay_config()
    resolved[component_key] = clone_config(config)
    return resolved


def coerce_returns(record: Dict[str, Any]) -> pd.Series:
    return psa.coerce_monthly_series(record.get("returns_obj")).dropna().sort_index().astype(float)


def summarize_returns(returns: pd.Series) -> Dict[str, Any]:
    clean = psa.coerce_monthly_series(returns).dropna().sort_index().astype(float)
    metrics = psa.evaluate_returns(clean, "")
    metrics["positive_month_rate"] = float((clean > 0.0).mean()) if len(clean) else np.nan
    metrics["months"] = int(len(clean))
    return metrics


def circular_block_bootstrap_indices(length: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    if length <= 0:
        return np.array([], dtype=int)
    if block_size <= 1:
        return rng.integers(0, length, size=length, endpoint=False)
    n_blocks = int(np.ceil(length / float(block_size)))
    starts = rng.integers(0, length, size=n_blocks, endpoint=False)
    indices: List[int] = []
    for start in starts:
        indices.extend(((start + np.arange(block_size)) % length).tolist())
    return np.asarray(indices[:length], dtype=int)


def annotate_selection_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize triple-target headroom so staged search does not chase return only."""
    sharpe = float(record.get("sharpe", np.nan))
    ann_return = float(record.get("return", np.nan))
    mdd = float(record.get("mdd", np.nan))
    if not np.isfinite(sharpe):
        sharpe = -999.0
    if not np.isfinite(ann_return):
        ann_return = -999.0
    if not np.isfinite(mdd):
        mdd = -999.0

    sharpe_margin = sharpe - 1.0
    return_margin = (ann_return - 0.10) / 0.10
    mdd_margin = (mdd + 0.10) / 0.10
    min_margin = min(sharpe_margin, return_margin, mdd_margin)
    calmar = float(record.get("calmar", 0.0) or 0.0)
    score = min_margin + 0.05 * sharpe + 0.02 * calmar

    record["target_margin_sharpe"] = float(sharpe_margin)
    record["target_margin_return_norm"] = float(return_margin)
    record["target_margin_mdd_norm"] = float(mdd_margin)
    record["target_min_margin"] = float(min_margin)
    record["robust_selection_score"] = float(score)
    return record


def select_top_records_v2(records: Sequence[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    if not records:
        return []
    annotated = [annotate_selection_metrics(record) for record in records]

    def sort_key(item: Dict[str, Any]) -> Tuple[int, float, float, float, float, float]:
        return (
            1 if item.get("triple") else 0,
            float(item.get("target_min_margin", -999.0)),
            float(item.get("robust_selection_score", -999.0)),
            float(item.get("sharpe", -999.0)),
            float(item.get("return", -999.0)),
            float(item.get("mdd", -999.0)),
        )

    return sorted(annotated, key=sort_key, reverse=True)[:top_k]


def safe_frame_v2(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    for record in records:
        annotate_selection_metrics(record)
    frame = psa.safe_frame(records)
    if frame.empty:
        return frame
    return frame.sort_values(
        by=["triple", "target_min_margin", "robust_selection_score", "sharpe", "return", "mdd"],
        ascending=[False, False, False, False, False, False],
    ).reset_index(drop=True)


def family_best_summary_v2(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_family.setdefault(str(record["family"]), []).append(record)
    for family, items in by_family.items():
        best = select_top_records_v2(items, 1)[0]
        rows.append(
            {
                "family": family,
                "variant_bucket": best["variant_bucket"],
                "label": best["label"],
                "sharpe": best["sharpe"],
                "return": best["return"],
                "mdd": best["mdd"],
                "calmar": best.get("calmar", np.nan),
                "triple": best["triple"],
                "target_min_margin": best["target_min_margin"],
                "robust_selection_score": best["robust_selection_score"],
                "issue_ids": best["issue_ids"],
                "regime_source": best["regime_source"],
                "config_json": best["config_json"],
                "resolved_config_json": best.get("resolved_config_json", ""),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        by=["triple", "target_min_margin", "robust_selection_score", "sharpe"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)


def build_search_methodology(records: Sequence[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    family_counts: Dict[str, int] = {}
    for record in records:
        family = str(record.get("family", "unknown"))
        family_counts[family] = family_counts.get(family, 0) + 1
    single_stage_families = ["mix_v2", "sleeve_v2", "tilt_v2", "srb_v2", "s1_v2", "s3_v2", "s7_v2", "brake_v2", "stop_v2"]
    reference_families = ["ref_fullstack_nonlev", "ref_unified_nonlev"]
    return {
        "search_style": "staged_top_k_recombination_on_same_oos",
        "selection_rule": "triple first, then normalized minimum target headroom, then robust_selection_score",
        "top_k": int(top_k),
        "reference_evaluations": int(sum(family_counts.get(family, 0) for family in reference_families)),
        "single_stage_evaluations": int(sum(family_counts.get(family, 0) for family in single_stage_families)),
        "fullstack_combo_evaluations": int(family_counts.get("fullstack_v2_nonlev", 0)),
        "unified_combo_evaluations": int(family_counts.get("unified_v2_nonlev", 0)),
        "total_evaluations": int(len(records)),
        "family_counts": family_counts,
        "interpretation_guardrail": (
            "This audit is a staged top-k search on the same final OOS sample. "
            "It is not an exhaustive global grid optimum, and bootstrap/subperiod checks do not remove selection bias."
        ),
    }


def build_bootstrap_metric_summary(
    best_record: Dict[str, Any],
    bootstrap_samples: int,
    block_size: int,
    seed: int = 42,
) -> pd.DataFrame:
    returns = coerce_returns(best_record)
    if returns.empty or bootstrap_samples <= 0:
        return pd.DataFrame()

    sample_metrics = summarize_returns(returns)
    rng = np.random.default_rng(seed)
    bootstrap_metrics = {
        "sharpe": [],
        "annual_return": [],
        "annual_vol": [],
        "mdd": [],
        "positive_month_rate": [],
        "triple_success_rate": [],
    }
    values = returns.to_numpy(dtype=float)
    for _ in range(int(bootstrap_samples)):
        idx = circular_block_bootstrap_indices(len(values), block_size, rng)
        sampled = pd.Series(values[idx], index=returns.index, dtype=float)
        metrics = summarize_returns(sampled)
        bootstrap_metrics["sharpe"].append(float(metrics["sharpe"]))
        bootstrap_metrics["annual_return"].append(float(metrics["return"]))
        bootstrap_metrics["annual_vol"].append(float(metrics["vol"]))
        bootstrap_metrics["mdd"].append(float(metrics["mdd"]))
        bootstrap_metrics["positive_month_rate"].append(float(metrics["positive_month_rate"]))
        bootstrap_metrics["triple_success_rate"].append(float(metrics["triple"]))

    metric_map = {
        "sharpe": float(sample_metrics["sharpe"]),
        "annual_return": float(sample_metrics["return"]),
        "annual_vol": float(sample_metrics["vol"]),
        "mdd": float(sample_metrics["mdd"]),
        "positive_month_rate": float(sample_metrics["positive_month_rate"]),
        "triple_success_rate": float(sample_metrics["triple"]),
    }
    rows = []
    for metric, sample_value in metric_map.items():
        dist = np.asarray(bootstrap_metrics[metric], dtype=float)
        rows.append(
            {
                "metric": metric,
                "sample_value": sample_value,
                "bootstrap_mean": float(dist.mean()) if len(dist) else np.nan,
                "ci_lower_95": float(np.quantile(dist, 0.025)) if len(dist) else np.nan,
                "ci_upper_95": float(np.quantile(dist, 0.975)) if len(dist) else np.nan,
                "bootstrap_samples": int(bootstrap_samples),
                "block_size_months": int(block_size),
            }
        )
    return pd.DataFrame(rows)


def build_pairwise_significance_summary(
    best_record: Dict[str, Any],
    records: Sequence[Dict[str, Any]],
    bootstrap_samples: int,
    block_size: int,
    seed: int = 123,
) -> pd.DataFrame:
    best_returns = coerce_returns(best_record)
    if best_returns.empty or bootstrap_samples <= 0:
        return pd.DataFrame()

    benchmark_records = {
        family: select_top_records_v2([record for record in records if record["family"] == family], 1)[0]
        for family in ("ref_fullstack_nonlev", "ref_unified_nonlev")
        if any(record["family"] == family for record in records)
    }
    if not benchmark_records:
        return pd.DataFrame()

    ordered_families = []
    if best_record.get("family") == "unified_v2_nonlev" and "ref_unified_nonlev" in benchmark_records:
        ordered_families.append("ref_unified_nonlev")
    if best_record.get("family") == "fullstack_v2_nonlev" and "ref_fullstack_nonlev" in benchmark_records:
        ordered_families.append("ref_fullstack_nonlev")
    for family in ("ref_unified_nonlev", "ref_fullstack_nonlev"):
        if family in benchmark_records and family not in ordered_families:
            ordered_families.append(family)

    rows: List[Dict[str, Any]] = []
    for family in ordered_families:
        benchmark_record = benchmark_records[family]
        benchmark_returns = coerce_returns(benchmark_record)
        aligned = pd.concat(
            [
                best_returns.rename("best"),
                benchmark_returns.rename("benchmark"),
            ],
            axis=1,
            join="inner",
        ).dropna()
        if aligned.empty:
            continue

        best_sample = summarize_returns(aligned["best"])
        benchmark_sample = summarize_returns(aligned["benchmark"])
        delta_return_dist: List[float] = []
        delta_sharpe_dist: List[float] = []
        delta_mdd_dist: List[float] = []
        rng = np.random.default_rng(seed + len(rows))
        values_best = aligned["best"].to_numpy(dtype=float)
        values_benchmark = aligned["benchmark"].to_numpy(dtype=float)
        for _ in range(int(bootstrap_samples)):
            idx = circular_block_bootstrap_indices(len(aligned), block_size, rng)
            sampled_best = pd.Series(values_best[idx], index=aligned.index, dtype=float)
            sampled_benchmark = pd.Series(values_benchmark[idx], index=aligned.index, dtype=float)
            sampled_best_metrics = summarize_returns(sampled_best)
            sampled_benchmark_metrics = summarize_returns(sampled_benchmark)
            delta_return_dist.append(float(sampled_best_metrics["return"] - sampled_benchmark_metrics["return"]))
            delta_sharpe_dist.append(float(sampled_best_metrics["sharpe"] - sampled_benchmark_metrics["sharpe"]))
            delta_mdd_dist.append(float(sampled_best_metrics["mdd"] - sampled_benchmark_metrics["mdd"]))

        delta_return_np = np.asarray(delta_return_dist, dtype=float)
        delta_sharpe_np = np.asarray(delta_sharpe_dist, dtype=float)
        delta_mdd_np = np.asarray(delta_mdd_dist, dtype=float)
        rows.append(
            {
                "benchmark_family": family,
                "benchmark_label": benchmark_record["label"],
                "months": int(len(aligned)),
                "sample_best_return": float(best_sample["return"]),
                "sample_benchmark_return": float(benchmark_sample["return"]),
                "sample_delta_return": float(best_sample["return"] - benchmark_sample["return"]),
                "delta_return_ci_lower_95": float(np.quantile(delta_return_np, 0.025)),
                "delta_return_ci_upper_95": float(np.quantile(delta_return_np, 0.975)),
                "p_delta_return_le_zero": float((delta_return_np <= 0.0).mean()),
                "sample_best_sharpe": float(best_sample["sharpe"]),
                "sample_benchmark_sharpe": float(benchmark_sample["sharpe"]),
                "sample_delta_sharpe": float(best_sample["sharpe"] - benchmark_sample["sharpe"]),
                "delta_sharpe_ci_lower_95": float(np.quantile(delta_sharpe_np, 0.025)),
                "delta_sharpe_ci_upper_95": float(np.quantile(delta_sharpe_np, 0.975)),
                "p_delta_sharpe_le_zero": float((delta_sharpe_np <= 0.0).mean()),
                "sample_best_mdd": float(best_sample["mdd"]),
                "sample_benchmark_mdd": float(benchmark_sample["mdd"]),
                "sample_delta_mdd": float(best_sample["mdd"] - benchmark_sample["mdd"]),
                "delta_mdd_ci_lower_95": float(np.quantile(delta_mdd_np, 0.025)),
                "delta_mdd_ci_upper_95": float(np.quantile(delta_mdd_np, 0.975)),
                "p_delta_mdd_le_zero": float((delta_mdd_np <= 0.0).mean()),
                "bootstrap_samples": int(bootstrap_samples),
                "block_size_months": int(block_size),
            }
        )
    return pd.DataFrame(rows)


def build_subperiod_summary(best_record: Dict[str, Any], records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    best_returns = coerce_returns(best_record)
    if best_returns.empty:
        return pd.DataFrame()

    period_specs = [
        ("full_sample", None, None),
        ("pre_covid_expansion", pd.Timestamp("2016-07-31"), pd.Timestamp("2019-12-31")),
        ("covid_recovery", pd.Timestamp("2020-01-31"), pd.Timestamp("2021-12-31")),
        ("inflation_tightening", pd.Timestamp("2022-01-31"), pd.Timestamp("2023-12-31")),
    ]
    latest_end = pd.Timestamp(best_returns.index.max())
    if latest_end >= pd.Timestamp("2024-01-31"):
        period_specs.append(("post_2023_extension", pd.Timestamp("2024-01-31"), latest_end))
    if latest_end >= pd.Timestamp("2025-01-31"):
        period_specs.append(("calendar_2025", pd.Timestamp("2025-01-31"), min(latest_end, pd.Timestamp("2025-12-31"))))
    candidate_records: List[Tuple[str, str, Dict[str, Any]]] = [("best_model", best_record["label"], best_record)]
    for family in ("ref_unified_nonlev", "ref_fullstack_nonlev"):
        family_records = [record for record in records if record["family"] == family]
        if family_records:
            top_record = select_top_records_v2(family_records, 1)[0]
            candidate_records.append((family, top_record["label"], top_record))

    rows: List[Dict[str, Any]] = []
    for model_role, model_label, record in candidate_records:
        returns = coerce_returns(record)
        for period_name, start, end in period_specs:
            period = returns.copy()
            if start is not None:
                period = period.loc[period.index >= start]
            if end is not None:
                period = period.loc[period.index <= end]
            if len(period) < 12:
                continue
            metrics = summarize_returns(period)
            rows.append(
                {
                    "model_role": model_role,
                    "model_label": model_label,
                    "period": period_name,
                    "start": str(period.index.min().date()),
                    "end": str(period.index.max().date()),
                    "months": int(len(period)),
                    "sharpe": float(metrics["sharpe"]),
                    "return": float(metrics["return"]),
                    "vol": float(metrics["vol"]),
                    "mdd": float(metrics["mdd"]),
                    "positive_month_rate": float(metrics["positive_month_rate"]),
                    "triple": bool(metrics["triple"]),
                }
            )
    return pd.DataFrame(rows)


def strip_runtime_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        key: value
        for key, value in record.items()
        if not key.endswith("_obj")
    }
    resolved_config = resolve_overlay_config(record)
    if resolved_config:
        payload["resolved_config_json"] = psa.stringify_config(resolved_config)
    return payload


def classify_assets(ctx) -> Tuple[List[str], List[str]]:
    non_bil = [asset for asset in ctx.assets if asset != ctx.bil_col]
    growth = [asset for asset in GROWTH_PREFERRED if asset in non_bil]
    defensive = [asset for asset in DEFENSIVE_PREFERRED if asset in non_bil and asset not in growth]
    assigned = set(growth) | set(defensive)
    remainder = [asset for asset in non_bil if asset not in assigned]
    growth.extend(remainder)
    return growth, defensive


def normalized_profile(weights: pd.Series, assets: Sequence[str]) -> pd.Series:
    if not assets:
        return pd.Series(dtype=float)
    profile = weights.reindex(list(assets)).fillna(0.0).astype(float).clip(lower=0.0)
    total = float(profile.sum())
    if total <= 1e-12:
        return pd.Series(1.0 / len(assets), index=list(assets), dtype=float)
    return profile / total


def tilted_profile(
    weights: pd.Series,
    primary_assets: Sequence[str],
    primary_boost: float,
    damp_assets: Optional[Sequence[str]] = None,
    damp_scale: float = 0.0,
) -> pd.Series:
    profile = weights.astype(float).copy().clip(lower=0.0)
    for asset in primary_assets:
        if asset in profile.index:
            profile.loc[asset] *= 1.0 + max(float(primary_boost), 0.0)
    if damp_assets:
        damp_multiplier = max(1.0 - max(float(damp_scale), 0.0), 0.0)
        for asset in damp_assets:
            if asset in profile.index:
                profile.loc[asset] *= damp_multiplier
    total = float(profile.sum())
    if total <= 1e-12:
        return normalized_profile(weights, weights.index.tolist())
    return profile / total


def trailing_total_return(series: pd.Series, date: pd.Timestamp, lookback: int) -> float:
    history = series.loc[series.index < date].tail(lookback)
    if history.empty:
        return 0.0
    return float((1.0 + history).prod() - 1.0)


def trailing_switch_consistency(
    series_a: pd.Series,
    series_b: pd.Series,
    date: pd.Timestamp,
    lookback: int,
    preferred: str,
) -> float:
    if preferred not in {"r6", "r7"}:
        return 0.5
    diff_hist = (series_a - series_b).loc[(series_a.index < date) & (series_b.index < date)].tail(lookback)
    if diff_hist.empty:
        return 0.5
    active = diff_hist.loc[diff_hist.abs() > 1e-8]
    if active.empty:
        return 0.5
    sign_target = 1.0 if preferred == "r6" else -1.0
    same_sign = (np.sign(active.astype(float)) == sign_target).astype(float)
    return float(np.clip(same_sign.mean(), 0.0, 1.0))


def specialist_router_from_cfg(
    ctx,
    date: pd.Timestamp,
    base_weights: pd.Series,
    regime_row: pd.Series,
    similarity: float,
    drawdown_prev: float,
    realized_prev: Optional[float],
    target_vol: float,
    expert_cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.Series, Dict[str, Any]]:
    default = {
        "dominant_expert": "base",
        "trend_weight": 1.0,
        "inflation_weight": 0.0,
        "crisis_weight": 0.0,
        "recovery_weight": 0.0,
        "activation": 0.0,
        "loss_activation": 0.0,
        "stress_activation": 0.0,
        "inflation_activation": 0.0,
        "crisis_activation": 0.0,
        "recovery_activation": 0.0,
        "inflation_crisis_activation": 0.0,
        "vol_activation": 0.0,
        "r6_abs_trailing": 0.0,
        "r7_abs_trailing": 0.0,
    }
    if expert_cfg is None:
        return base_weights, default

    lookback = max(int(expert_cfg.get("lookback", 3)), 1)
    loss_floor = max(float(expert_cfg.get("loss_floor", 0.025)), 1e-6)
    stress_floor = float(expert_cfg.get("stress_floor", 0.25))
    stress_cap = max(float(expert_cfg.get("stress_cap", 0.75)), stress_floor + 1e-6)
    inflation_floor = float(expert_cfg.get("inflation_floor", 0.35))
    inflation_cap = max(float(expert_cfg.get("inflation_cap", 0.90)), inflation_floor + 1e-6)
    crisis_floor = float(expert_cfg.get("crisis_floor", 0.20))
    crisis_cap = max(float(expert_cfg.get("crisis_cap", 0.75)), crisis_floor + 1e-6)
    recovery_floor = float(expert_cfg.get("recovery_floor", 0.15))
    recovery_cap = max(float(expert_cfg.get("recovery_cap", 0.55)), recovery_floor + 1e-6)
    vol_trigger = float(expert_cfg.get("vol_trigger", 1.0))
    vol_cap = max(float(expert_cfg.get("vol_cap", 1.30)), vol_trigger + 1e-6)
    trend_boost = float(expert_cfg.get("trend_boost", 0.18))
    inflation_boost = float(expert_cfg.get("inflation_boost", 0.35))
    crisis_boost = float(expert_cfg.get("crisis_boost", 0.45))
    recovery_boost = float(expert_cfg.get("recovery_boost", 0.25))
    damp_scale = float(expert_cfg.get("damp_scale", 0.18))
    inflation_crisis_switch = expert_cfg.get("inflation_crisis_switch")
    inflation_crisis_boost = float(expert_cfg.get("inflation_crisis_boost", max(inflation_boost, crisis_boost)))
    inflation_crisis_damp_scale = float(expert_cfg.get("inflation_crisis_damp_scale", damp_scale))

    r6_abs_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_abs_trailing = trailing_total_return(ctx.r7, date, lookback)
    positive_mean = max((max(r6_abs_trailing, 0.0) + max(r7_abs_trailing, 0.0)) / 2.0, 0.0)
    loss_activation = min(
        float(np.clip(-r6_abs_trailing / loss_floor, 0.0, 1.0)),
        float(np.clip(-r7_abs_trailing / loss_floor, 0.0, 1.0)),
    )
    stress_level = regime_stress_level(regime_row)
    stress_activation = float(np.clip((stress_level - stress_floor) / max(stress_cap - stress_floor, 1e-8), 0.0, 1.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_activation = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_activation = 0.0

    inflation_signal = float(regime_row.get("Prob_Correction", 0.0)) + 0.35 * float(regime_row.get("Prob_Sideways", 0.0)) + 0.45 * loss_activation + 0.20 * float(np.clip(similarity, 0.0, 1.0))
    inflation_activation = float(np.clip((inflation_signal - inflation_floor) / max(inflation_cap - inflation_floor, 1e-8), 0.0, 1.0))
    crisis_signal = float(regime_row.get("Prob_Crisis", 0.0)) + 0.40 * stress_activation + 0.25 * vol_activation
    crisis_activation = float(np.clip((crisis_signal - crisis_floor) / max(crisis_cap - crisis_floor, 1e-8), 0.0, 1.0))
    recovery_signal = positive_mean + 0.25 * max(-drawdown_prev, 0.0)
    recovery_activation = float(np.clip((recovery_signal - recovery_floor) / max(recovery_cap - recovery_floor, 1e-8), 0.0, 1.0))

    crisis_weight = crisis_activation
    inflation_weight = inflation_activation * (1.0 - 0.55 * crisis_weight)
    recovery_weight = recovery_activation * max(1.0 - stress_activation, 0.0) * max(1.0 - 0.5 * crisis_weight, 0.0)
    trend_weight = max(1.0 - crisis_weight - inflation_weight - recovery_weight, 0.05)
    raw_weights = np.array([trend_weight, inflation_weight, crisis_weight, recovery_weight], dtype=float)
    raw_weights = np.clip(raw_weights, 0.0, None)
    total_raw = float(raw_weights.sum())
    if total_raw <= 1e-12:
        raw_weights = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        total_raw = 1.0
    raw_weights /= total_raw

    risky_index = base_weights.index.difference([ctx.bil_col])
    base_risky = base_weights.reindex(risky_index).fillna(0.0).astype(float).clip(lower=0.0)
    risky_budget = float(base_risky.sum())
    if risky_budget <= 1e-12:
        return base_weights, default

    trend_profile = tilted_profile(base_risky, HIGH_BETA_ASSETS, trend_boost, HARD_DEFENSIVE_ASSETS, damp_scale)
    inflation_profile = tilted_profile(base_risky, INFLATION_DEFENSE_ASSETS, inflation_boost, ["TLT", "IEF"], damp_scale)
    use_inflation_crisis_profile = (
        inflation_crisis_switch is not None
        and inflation_activation >= float(inflation_crisis_switch)
    )
    if use_inflation_crisis_profile:
        crisis_profile = tilted_profile(
            base_risky,
            INFLATION_DEFENSE_ASSETS,
            inflation_crisis_boost,
            INFLATION_CRISIS_DAMP_ASSETS,
            inflation_crisis_damp_scale,
        )
    else:
        crisis_profile = tilted_profile(base_risky, CRISIS_CONVEXITY_ASSETS, crisis_boost, HIGH_BETA_ASSETS, damp_scale)
    recovery_profile = tilted_profile(base_risky, RECOVERY_PREFERRED_ASSETS, recovery_boost, ["TLT", "IEF"], 0.5 * damp_scale)
    routed_profile = (
        trend_profile * raw_weights[0]
        + inflation_profile * raw_weights[1]
        + crisis_profile * raw_weights[2]
        + recovery_profile * raw_weights[3]
    )
    routed_profile = routed_profile.clip(lower=0.0)
    routed_sum = float(routed_profile.sum())
    if routed_sum > 1e-12:
        routed_profile /= routed_sum
    adjusted = base_weights.astype(float).copy()
    adjusted.loc[risky_index] = routed_profile.reindex(risky_index).fillna(0.0) * risky_budget
    adjusted.loc[ctx.bil_col] = float(base_weights.get(ctx.bil_col, 0.0))
    total = float(adjusted.sum())
    if total > 1e-12:
        adjusted /= total

    expert_names = ["trend", "inflation", "crisis", "recovery"]
    dominant_expert = expert_names[int(np.argmax(raw_weights))]
    activation = float(max(raw_weights[1], raw_weights[2], raw_weights[3]))
    return adjusted, {
        "dominant_expert": dominant_expert,
        "trend_weight": float(raw_weights[0]),
        "inflation_weight": float(raw_weights[1]),
        "crisis_weight": float(raw_weights[2]),
        "recovery_weight": float(raw_weights[3]),
        "activation": float(activation),
        "loss_activation": float(loss_activation),
        "stress_activation": float(stress_activation),
        "inflation_activation": float(inflation_activation),
        "crisis_activation": float(crisis_activation),
        "recovery_activation": float(recovery_activation),
        "inflation_crisis_activation": float(use_inflation_crisis_profile),
        "vol_activation": float(vol_activation),
        "r6_abs_trailing": float(r6_abs_trailing),
        "r7_abs_trailing": float(r7_abs_trailing),
    }


def resolve_v2_mix_weight(
    preferred: str,
    similarity: float,
    mix_cfg: Dict[str, Any],
) -> float:
    mode = mix_cfg.get("mode", "hard")
    base_mix = float(mix_cfg.get("base_mix", 0.5))
    if preferred == "balanced":
        return 0.5

    if mode == "smooth":
        sim_low = float(mix_cfg.get("sim_low", 0.8))
        sim_high = float(mix_cfg.get("sim_high", 0.95))
        preferred_mix = float(mix_cfg.get("high_mix", 0.7))
        activation = float(np.clip((similarity - sim_low) / max(sim_high - sim_low, 1e-8), 0.0, 1.0))
        selected_mix = base_mix + (preferred_mix - base_mix) * activation
    else:
        high_threshold = float(mix_cfg.get("high_threshold", 0.8))
        selected_mix = float(mix_cfg.get("high_mix", 0.7)) if similarity >= high_threshold else base_mix
    return float(selected_mix if preferred == "r6" else (1.0 - selected_mix))


def blend_sleeves_v2(
    ctx,
    date: pd.Timestamp,
    w6: pd.Series,
    w7: pd.Series,
    similarity: float,
    mix_cfg: Dict[str, Any],
    prev_preferred: Optional[str] = None,
    prev_end_weights: Optional[pd.Series] = None,
    trade_cost_bps: float = 0.0,
) -> Tuple[pd.Series, Dict[str, Any]]:
    lookback = int(mix_cfg.get("lookback", 3))
    tie_tol = float(mix_cfg.get("tie_tol", 0.0))
    r6_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_trailing = trailing_total_return(ctx.r7, date, lookback)
    perf_diff = r6_trailing - r7_trailing
    if abs(perf_diff) <= tie_tol:
        preferred = "balanced"
    else:
        preferred = "r6" if perf_diff > 0 else "r7"
    hysteresis_kept = False
    switch_band = mix_cfg.get("switch_band")
    if switch_band is not None and prev_preferred in {"r6", "r7"} and preferred != prev_preferred and abs(perf_diff) <= float(switch_band):
        preferred = prev_preferred
        hysteresis_kept = True

    cost_gate_blocked = False
    estimated_switch_cost = 0.0
    gate_value = 0.0
    sign_consistency = trailing_switch_consistency(ctx.r6, ctx.r7, date, lookback, preferred)
    similarity_penalty = 0.0
    effective_edge = abs(float(perf_diff))
    edge_cost_ratio = np.inf
    w6_mix = resolve_v2_mix_weight(preferred, similarity, mix_cfg)
    candidate_weights = (w6 * w6_mix + w7 * (1.0 - w6_mix)).astype(float)
    if prev_end_weights is not None and float(mix_cfg.get("cost_gate_scale", 0.0)) > 0.0:
        estimated_switch_cost = turnover_cost(prev_end_weights, candidate_weights, trade_cost_bps)
        gate_mode = str(mix_cfg.get("cost_gate_mode", "simple")).lower()
        similarity_floor = mix_cfg.get("cost_gate_similarity_floor")
        similarity_ok = similarity_floor is None or similarity >= float(similarity_floor)
        if gate_mode == "score":
            similarity_floor_val = float(mix_cfg.get("cost_gate_similarity_floor", 0.85))
            similarity_activation = float(
                np.clip((similarity - similarity_floor_val) / max(1.0 - similarity_floor_val, 1e-8), 0.0, 1.0)
            )
            similarity_penalty = float(mix_cfg.get("cost_similarity_scale", 0.0)) * similarity_activation
            effective_edge = abs(float(perf_diff)) * (0.5 + 0.5 * sign_consistency)
            gate_value = (
                float(mix_cfg.get("switch_buffer", mix_cfg.get("cost_gate_buffer", 0.0)))
                + float(mix_cfg.get("cost_gate_scale", 0.0)) * estimated_switch_cost
                + similarity_penalty
            )
            edge_cost_ratio = effective_edge / max(estimated_switch_cost, 1e-12) if estimated_switch_cost > 0.0 else np.inf
            min_edge_cost_ratio = float(mix_cfg.get("min_edge_cost_ratio", 0.0))
            score_block = effective_edge <= gate_value
            ratio_block = edge_cost_ratio < min_edge_cost_ratio
            if (
                prev_preferred in {"r6", "r7"}
                and preferred in {"r6", "r7"}
                and preferred != prev_preferred
                and (score_block or ratio_block)
            ):
                preferred = prev_preferred
                w6_mix = resolve_v2_mix_weight(preferred, similarity, mix_cfg)
                candidate_weights = (w6 * w6_mix + w7 * (1.0 - w6_mix)).astype(float)
                cost_gate_blocked = True
        else:
            gate_value = float(mix_cfg.get("cost_gate_buffer", 0.0)) + float(mix_cfg.get("cost_gate_scale", 0.0)) * estimated_switch_cost
            if (
                similarity_ok
                and prev_preferred in {"r6", "r7"}
                and preferred in {"r6", "r7"}
                and preferred != prev_preferred
                and abs(perf_diff) <= gate_value
            ):
                preferred = prev_preferred
                w6_mix = resolve_v2_mix_weight(preferred, similarity, mix_cfg)
                candidate_weights = (w6 * w6_mix + w7 * (1.0 - w6_mix)).astype(float)
                cost_gate_blocked = True

    mixed = candidate_weights
    mixed_sum = float(mixed.sum())
    if mixed_sum > 1e-12:
        mixed /= mixed_sum
        return mixed, {
            "w6_mix": float(w6_mix),
            "mix_active": bool(abs(w6_mix - 0.5) > 1e-9),
            "preferred_sleeve": preferred,
            "r6_trailing": float(r6_trailing),
            "r7_trailing": float(r7_trailing),
            "perf_diff": float(perf_diff),
            "mix_hysteresis_kept": bool(hysteresis_kept),
            "mix_cost_gate_blocked": bool(cost_gate_blocked),
            "mix_estimated_switch_cost": float(estimated_switch_cost),
            "mix_cost_gate_value": float(gate_value),
            "mix_sign_consistency": float(sign_consistency),
            "mix_effective_edge": float(effective_edge),
            "mix_edge_cost_ratio": float(edge_cost_ratio) if np.isfinite(edge_cost_ratio) else np.nan,
            "mix_similarity_penalty": float(similarity_penalty),
        }
    fallback = (0.5 * (w6 + w7)).astype(float)
    fallback_sum = float(fallback.sum())
    if fallback_sum > 1e-12:
        fallback /= fallback_sum
    return fallback, {
        "w6_mix": 0.5,
        "mix_active": False,
        "preferred_sleeve": "balanced",
        "r6_trailing": float(r6_trailing),
        "r7_trailing": float(r7_trailing),
        "perf_diff": float(perf_diff),
        "mix_hysteresis_kept": bool(hysteresis_kept),
        "mix_cost_gate_blocked": bool(cost_gate_blocked),
        "mix_estimated_switch_cost": float(estimated_switch_cost),
        "mix_cost_gate_value": float(gate_value),
        "mix_sign_consistency": float(sign_consistency),
        "mix_effective_edge": float(effective_edge),
        "mix_edge_cost_ratio": float(edge_cost_ratio) if np.isfinite(edge_cost_ratio) else np.nan,
        "mix_similarity_penalty": float(similarity_penalty),
    }


def apply_rebalance_guard(
    prev_end_weights: Optional[pd.Series],
    target_weights: pd.Series,
    bil_col: str,
    rebalance_cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.Series, Dict[str, float]]:
    default = {
        "guard_active": 0.0,
        "deadband_hold_share": 0.0,
        "blend_ratio": 1.0,
        "turnover_before": 0.0,
        "turnover_after": 0.0,
        "cap_active": 0.0,
    }
    if prev_end_weights is None or rebalance_cfg is None:
        return target_weights, default

    common = prev_end_weights.index.union(target_weights.index)
    prev_aligned = prev_end_weights.reindex(common).fillna(0.0).astype(float)
    target_aligned = target_weights.reindex(common).fillna(0.0).astype(float)
    delta = target_aligned - prev_aligned
    abs_delta = delta.abs()
    deadband = max(float(rebalance_cfg.get("deadband", 0.0)), 0.0)
    rebalance_fraction = float(np.clip(rebalance_cfg.get("rebalance_fraction", 1.0), 0.0, 1.0))
    max_turnover = rebalance_cfg.get("max_turnover")

    held_mask = abs_delta <= deadband
    guarded_target = target_aligned.copy()
    guarded_target.loc[held_mask] = prev_aligned.loc[held_mask]
    blended = prev_aligned + rebalance_fraction * (guarded_target - prev_aligned)
    turnover_before = 0.5 * float(abs_delta.sum())
    turnover_after = 0.5 * float((blended - prev_aligned).abs().sum())
    cap_active = 0.0
    blend_ratio = rebalance_fraction
    if max_turnover is not None:
        max_turnover = max(float(max_turnover), 0.0)
        if turnover_after > max_turnover + 1e-12:
            scale = max_turnover / max(turnover_after, 1e-12)
            blended = prev_aligned + scale * (blended - prev_aligned)
            turnover_after = 0.5 * float((blended - prev_aligned).abs().sum())
            blend_ratio *= scale
            cap_active = 1.0

    blended = blended.clip(lower=0.0)
    total = float(blended.sum())
    if total > 1e-12:
        blended /= total
    else:
        blended = target_aligned.copy()
    if bil_col in blended.index:
        blended.loc[bil_col] = max(float(blended.loc[bil_col]), 0.0)
        total = float(blended.sum())
        if total > 1e-12:
            blended /= total

    return blended.reindex(target_weights.index).fillna(0.0), {
        "guard_active": float(bool(held_mask.any() or cap_active > 0.0 or rebalance_fraction < 0.999)),
        "deadband_hold_share": float(held_mask.mean()) if len(held_mask) else 0.0,
        "blend_ratio": float(blend_ratio),
        "turnover_before": float(turnover_before),
        "turnover_after": float(turnover_after),
        "cap_active": float(cap_active),
    }


def resolve_cash_budget(sleeve_cfg: Dict[str, Any], regime_row: pd.Series, similarity: float) -> float:
    cash_budget = psa.weighted_regime_value(
        regime_row,
        float(sleeve_cfg.get("cash_bull", 0.0)),
        float(sleeve_cfg.get("cash_sideways", 0.0)),
        float(sleeve_cfg.get("cash_correction", sleeve_cfg.get("cash_sideways", 0.0))),
        float(sleeve_cfg.get("cash_crisis", sleeve_cfg.get("cash_correction", 0.0))),
    )
    sim_high = float(sleeve_cfg.get("sim_high", 0.95))
    relief = float(sleeve_cfg.get("confidence_cash_relief", 0.0))
    if similarity >= sim_high:
        cash_budget = max(cash_budget - relief, 0.0)
    return float(np.clip(cash_budget, 0.0, 1.0))


def apply_profile_tilts(
    growth_profile: pd.Series,
    defensive_profile: pd.Series,
    tilt_cfg: Optional[Dict[str, Any]],
    regime_row: pd.Series,
    similarity: float,
) -> Tuple[pd.Series, pd.Series, Dict[str, float]]:
    if tilt_cfg is None:
        return growth_profile, defensive_profile, {"bull_tilt_activation": 0.0, "crisis_def_activation": 0.0}

    bull_threshold = float(tilt_cfg.get("bull_sim_threshold", 0.8))
    bull_strength = float(tilt_cfg.get("bull_strength", 0.0))
    crisis_strength = float(tilt_cfg.get("crisis_def_strength", 0.0))
    bull_activation = float(np.clip((similarity - bull_threshold) / max(1.0 - bull_threshold, 1e-8), 0.0, 1.0))
    bull_activation *= float(regime_row.get("Prob_Bull", 0.0))
    crisis_activation = float(regime_row.get("Prob_Crisis", 0.0))

    g = growth_profile.copy()
    d = defensive_profile.copy()

    if bull_strength > 0.0 and not g.empty:
        for asset in HIGH_BETA_ASSETS:
            if asset in g.index:
                g.loc[asset] *= 1.0 + bull_strength * bull_activation
        g /= float(g.sum())

    if crisis_strength > 0.0 and not d.empty:
        for asset in HARD_DEFENSIVE_ASSETS:
            if asset in d.index:
                d.loc[asset] *= 1.0 + crisis_strength * crisis_activation
        d /= float(d.sum())

    return g, d, {
        "bull_tilt_activation": float(bull_activation),
        "crisis_def_activation": float(crisis_activation),
    }


def allocate_overlay_v2_weights(
    ctx,
    base_weights: pd.Series,
    regime_row: pd.Series,
    similarity: float,
    growth_budget_target: float,
    sleeve_cfg: Dict[str, Any],
    tilt_cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.Series, Dict[str, Any]]:
    growth_assets, defensive_assets = classify_assets(ctx)
    cash_budget = resolve_cash_budget(sleeve_cfg, regime_row, similarity)
    growth_budget = float(np.clip(growth_budget_target, 0.0, max(1.0 - cash_budget, 0.0)))
    defensive_budget = max(1.0 - cash_budget - growth_budget, 0.0)

    base_no_bil = base_weights.drop(labels=[ctx.bil_col], errors="ignore")
    growth_profile = normalized_profile(base_no_bil, growth_assets)
    defensive_profile = normalized_profile(base_no_bil, defensive_assets)
    growth_profile, defensive_profile, tilt_info = apply_profile_tilts(
        growth_profile=growth_profile,
        defensive_profile=defensive_profile,
        tilt_cfg=tilt_cfg,
        regime_row=regime_row,
        similarity=similarity,
    )

    adjusted = pd.Series(0.0, index=base_weights.index, dtype=float)
    if not growth_profile.empty:
        adjusted.loc[growth_profile.index] = growth_profile * growth_budget
    if not defensive_profile.empty:
        adjusted.loc[defensive_profile.index] = adjusted.loc[defensive_profile.index] + defensive_profile * defensive_budget
    adjusted.loc[ctx.bil_col] = cash_budget
    total = float(adjusted.sum())
    if total > 1e-12:
        adjusted /= total
    return adjusted, {
        "cash_budget": float(cash_budget),
        "growth_budget": float(growth_budget),
        "defensive_budget": float(defensive_budget),
        **tilt_info,
    }


def build_state_weights(
    base_weights: pd.Series,
    growth_assets: Sequence[str],
    defensive_assets: Sequence[str],
    bil_col: str,
    growth_fraction: float,
    cash_budget: float,
) -> pd.Series:
    growth_fraction = float(np.clip(growth_fraction, 0.0, 1.0))
    cash_budget = float(np.clip(cash_budget, 0.0, 1.0))
    growth_profile = normalized_profile(base_weights, growth_assets)
    defensive_profile = normalized_profile(base_weights, defensive_assets)
    base_growth_budget = float(base_weights.reindex(list(growth_assets)).fillna(0.0).sum())
    target_growth = base_growth_budget * growth_fraction
    target_growth = float(np.clip(target_growth, 0.0, max(1.0 - cash_budget, 0.0)))
    target_defensive = max(1.0 - cash_budget - target_growth, 0.0)

    adjusted = pd.Series(0.0, index=base_weights.index, dtype=float)
    if not growth_profile.empty:
        adjusted.loc[growth_profile.index] = growth_profile * target_growth
    if not defensive_profile.empty:
        adjusted.loc[defensive_profile.index] = adjusted.loc[defensive_profile.index] + defensive_profile * target_defensive
    adjusted.loc[bil_col] = cash_budget
    total = float(adjusted.sum())
    if total > 1e-12:
        adjusted /= total
    return adjusted


def turnover_cost(old_weights: pd.Series, new_weights: pd.Series, cost_bps: float) -> float:
    if cost_bps <= 0.0:
        return 0.0
    common = old_weights.index.union(new_weights.index)
    old_aligned = old_weights.reindex(common).fillna(0.0)
    new_aligned = new_weights.reindex(common).fillna(0.0)
    turnover = 0.5 * float(np.abs(new_aligned - old_aligned).sum())
    return turnover * (cost_bps / 10000.0)


def drift_weights_one_day(weights: pd.Series, asset_returns: pd.Series) -> pd.Series:
    aligned_returns = asset_returns.reindex(weights.index).fillna(0.0).astype(float)
    gross_values = weights.astype(float).clip(lower=0.0) * (1.0 + aligned_returns)
    gross_values = gross_values.clip(lower=0.0)
    total = float(gross_values.sum())
    if total <= 1e-12:
        return weights.astype(float).clip(lower=0.0)
    return gross_values / total


def budget_breakdown(
    weights: pd.Series,
    growth_assets: Sequence[str],
    defensive_assets: Sequence[str],
    bil_col: str,
) -> Dict[str, float]:
    growth_budget = float(weights.reindex(list(growth_assets)).fillna(0.0).sum())
    defensive_budget = float(weights.reindex(list(defensive_assets)).fillna(0.0).sum())
    cash_budget = float(weights.get(bil_col, 0.0))
    return {
        "growth_budget": growth_budget,
        "defensive_budget": defensive_budget,
        "cash_budget": cash_budget,
    }


def resolve_regime_scaled_threshold(
    stop_cfg: Dict[str, Any],
    regime_row: pd.Series,
    prefix: str,
) -> float:
    base = float(stop_cfg[f"{prefix}_sl_thresh"])
    bull_scale = float(stop_cfg.get(f"bull_{prefix}_scale", 1.0))
    sideways_scale = float(stop_cfg.get(f"sideways_{prefix}_scale", 1.0))
    crisis_scale = float(stop_cfg.get(f"crisis_{prefix}_scale", 1.0))
    correction_scale = float(stop_cfg.get(f"correction_{prefix}_scale", 0.5 * (sideways_scale + crisis_scale)))
    scale = psa.weighted_regime_value(
        regime_row,
        bull_scale,
        sideways_scale,
        correction_scale,
        crisis_scale,
    )
    return base * scale


def stop_trigger_floor(
    threshold: float,
    current_weights: pd.Series,
    next_weights: pd.Series,
    trade_cost_bps: float,
    cost_floor_scale: float,
) -> Tuple[float, float]:
    transition_cost = turnover_cost(current_weights, next_weights, trade_cost_bps)
    if cost_floor_scale <= 0.0:
        return threshold, transition_cost
    return threshold - cost_floor_scale * transition_cost, transition_cost


def regime_stress_level(regime_row: pd.Series) -> float:
    return float(regime_row.get("Prob_Crisis", 0.0)) + 0.5 * float(regime_row.get("Prob_Correction", 0.0))


def rmt_crowding_table(ctx, lookback_days: int) -> pd.DataFrame:
    cache_attr = f"_rmt_crowding_{int(lookback_days)}"
    cached = getattr(ctx, cache_attr, None)
    if isinstance(cached, pd.DataFrame):
        return cached

    daily = ctx.daily_returns.sort_index()
    asset_count = int(daily.shape[1])
    min_obs = max(int(lookback_days * 0.67), max(asset_count * 2, 20))
    rows: List[Dict[str, float]] = []
    for date in ctx.month_ends:
        hist = daily.loc[daily.index <= date].tail(lookback_days).copy()
        hist = hist.dropna(axis=1, how="all").dropna(how="all")
        if hist.shape[0] < min_obs or hist.shape[1] < 2:
            rows.append(
                {
                    "date": date,
                    "crowding_score": 0.0,
                    "signal_mass": 0.0,
                    "first_share": 0.0,
                    "effective_rank_ratio": 1.0,
                }
            )
            continue

        corr = hist.fillna(0.0).corr().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        eigvals = np.linalg.eigvalsh(corr.to_numpy(dtype=float))
        eigvals = np.clip(np.real(eigvals), 0.0, None)
        total = float(eigvals.sum())
        if total <= 1e-12:
            rows.append(
                {
                    "date": date,
                    "crowding_score": 0.0,
                    "signal_mass": 0.0,
                    "first_share": 0.0,
                    "effective_rank_ratio": 1.0,
                }
            )
            continue

        sample_count = float(hist.shape[0])
        dim = float(hist.shape[1])
        q_ratio = max(sample_count / max(dim, 1.0), 1.0 + 1e-6)
        mp_upper = float((1.0 + np.sqrt(1.0 / q_ratio)) ** 2)
        signal_mass = float(eigvals[eigvals > mp_upper].sum() / total)
        first_share = float(eigvals[-1] / total)
        weights = eigvals / total
        nz = weights[weights > 1e-12]
        entropy = float(-(nz * np.log(nz)).sum()) if len(nz) > 0 else 0.0
        effective_rank_ratio = float(np.exp(entropy) / max(dim, 1.0))
        crowding_score = float(np.clip(0.50 * signal_mass + 0.35 * first_share + 0.15 * (1.0 - effective_rank_ratio), 0.0, 1.0))
        rows.append(
            {
                "date": date,
                "crowding_score": crowding_score,
                "signal_mass": signal_mass,
                "first_share": first_share,
                "effective_rank_ratio": effective_rank_ratio,
            }
        )

    frame = pd.DataFrame(rows).set_index("date")
    setattr(ctx, cache_attr, frame)
    return frame


def rmt_crowding_metrics(ctx, date: pd.Timestamp, lookback_days: int) -> Dict[str, float]:
    table = rmt_crowding_table(ctx, lookback_days)
    if date not in table.index:
        return {
            "crowding_score": 0.0,
            "signal_mass": 0.0,
            "first_share": 0.0,
            "effective_rank_ratio": 1.0,
        }
    row = table.loc[date]
    return {
        "crowding_score": float(row["crowding_score"]),
        "signal_mass": float(row["signal_mass"]),
        "first_share": float(row["first_share"]),
        "effective_rank_ratio": float(row["effective_rank_ratio"]),
    }


HIER_DYNAMIC_RESERVED_KEYS = {
    "bridge_target",
    "bridge_weight",
    "state_profiles",
    "state_switch",
}


def _hier_numeric_value(value: Any) -> Optional[float]:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return None


def _base_hier_cfg(hier_cfg: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if hier_cfg is None:
        return None
    return {
        key: value
        for key, value in json.loads(json.dumps(hier_cfg)).items()
        if key not in HIER_DYNAMIC_RESERVED_KEYS
    }


def interpolate_hier_cfg(
    base_cfg: Optional[Dict[str, Any]],
    target_cfg: Optional[Dict[str, Any]],
    weight: float,
) -> Optional[Dict[str, Any]]:
    if base_cfg is None and target_cfg is None:
        return None
    if base_cfg is None:
        return _base_hier_cfg(target_cfg)
    if target_cfg is None:
        return _base_hier_cfg(base_cfg)

    base_clean = _base_hier_cfg(base_cfg) or {}
    target_clean = _base_hier_cfg(target_cfg) or {}
    alpha = float(np.clip(weight, 0.0, 1.0))
    merged: Dict[str, Any] = {}
    for key in sorted(set(base_clean) | set(target_clean)):
        base_value = base_clean.get(key)
        target_value = target_clean.get(key)
        base_num = _hier_numeric_value(base_value)
        target_num = _hier_numeric_value(target_value)
        if base_num is not None and target_num is not None:
            merged[key] = base_num + alpha * (target_num - base_num)
        elif alpha >= 0.5 and key in target_clean:
            merged[key] = target_value
        else:
            merged[key] = base_value
    return merged


def resolve_hier_cfg_for_date(
    regime_row: pd.Series,
    similarity: float,
    drawdown_prev: float,
    realized_prev: Optional[float],
    target_vol: float,
    expert_info: Dict[str, Any],
    hier_cfg: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    default_info = {
        "profile_name": "base",
        "bridge_weight": 0.0,
        "switch_active": False,
        "switch_reason": "none",
        "inflation_signal": float(expert_info.get("inflation_activation", 0.0)),
        "stress_signal": float(regime_stress_level(regime_row)),
        "vol_signal": np.nan,
        "drawdown_signal": float(max(-drawdown_prev, 0.0)),
    }
    if hier_cfg is None:
        return None, default_info

    active_cfg = _base_hier_cfg(hier_cfg) or {}
    bridge_weight = float(np.clip(hier_cfg.get("bridge_weight", 0.0), 0.0, 1.0))
    bridge_target = hier_cfg.get("bridge_target")
    if bridge_target is not None and bridge_weight > 0.0:
        active_cfg = interpolate_hier_cfg(active_cfg, bridge_target, bridge_weight) or {}

    state_profiles = hier_cfg.get("state_profiles")
    state_switch = hier_cfg.get("state_switch")
    switch_active = False
    switch_reason = "none"
    profile_name = "base"
    stress_signal = float(regime_stress_level(regime_row))
    inflation_signal = float(expert_info.get("inflation_activation", 0.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_signal = float(realized_prev) / float(target_vol)
    else:
        vol_signal = np.nan
    drawdown_signal = float(max(-drawdown_prev, 0.0))
    if isinstance(state_profiles, dict) and isinstance(state_switch, dict):
        inflation_threshold = state_switch.get("inflation_threshold")
        stress_threshold = state_switch.get("stress_threshold")
        vol_threshold = state_switch.get("vol_threshold")
        drawdown_threshold = state_switch.get("drawdown_threshold")
        similarity_cap = state_switch.get("similarity_cap")
        mode = str(state_switch.get("mode", "or")).lower()
        triggers: List[Tuple[str, bool]] = []
        if inflation_threshold is not None:
            triggers.append(("inflation", inflation_signal >= float(inflation_threshold)))
        if stress_threshold is not None:
            triggers.append(("stress", stress_signal >= float(stress_threshold)))
        if vol_threshold is not None and np.isfinite(vol_signal):
            triggers.append(("vol", float(vol_signal) >= float(vol_threshold)))
        if drawdown_threshold is not None:
            triggers.append(("drawdown", drawdown_signal >= float(drawdown_threshold)))
        if similarity_cap is not None:
            triggers.append(("similarity", similarity <= float(similarity_cap)))

        if triggers:
            trigger_values = [flag for _, flag in triggers]
            if mode == "and":
                switch_active = all(trigger_values)
            else:
                switch_active = any(trigger_values)
            if switch_active:
                reasons = [name for name, flag in triggers if flag]
                switch_reason = "+".join(reasons) if reasons else "state_switch"
                target_profile = state_profiles.get("stress") or state_profiles.get("switch")
                if isinstance(target_profile, dict):
                    active_cfg = interpolate_hier_cfg(active_cfg, target_profile, 1.0) or active_cfg
                    profile_name = "stress"

    return active_cfg, {
        "profile_name": profile_name,
        "bridge_weight": float(bridge_weight),
        "switch_active": bool(switch_active),
        "switch_reason": switch_reason,
        "inflation_signal": float(inflation_signal),
        "stress_signal": float(stress_signal),
        "vol_signal": float(vol_signal) if np.isfinite(vol_signal) else np.nan,
        "drawdown_signal": float(drawdown_signal),
    }


def resolve_reentry_fraction(
    stop_cfg: Dict[str, Any],
    base_since_stop: float,
) -> float:
    min_fraction = stop_cfg.get("adaptive_reentry_min_fraction")
    max_fraction = stop_cfg.get("adaptive_reentry_max_fraction")
    base_fraction = float(np.clip(stop_cfg.get("reentry_fraction", 1.0), 0.0, 1.0))
    if min_fraction is None or max_fraction is None:
        return base_fraction

    min_fraction = float(np.clip(min_fraction, 0.0, 1.0))
    max_fraction = float(np.clip(max_fraction, 0.0, 1.0))
    if min_fraction >= max_fraction:
        return base_fraction

    reentry_thresh = max(float(stop_cfg.get("reentry_thresh", 0.0)), 1e-8)
    recovery_strength = float(np.clip((base_since_stop - 1.0) / reentry_thresh, 0.0, 1.0))
    adaptive_fraction = min_fraction + (max_fraction - min_fraction) * recovery_strength
    return float(np.clip(adaptive_fraction, min_fraction, max_fraction))


def execute_budgeted_transition(
    current_weights: pd.Series,
    target_weights: pd.Series,
    trade_cost_bps: float,
    transition_fraction: float,
    remaining_budget: Optional[float],
) -> Tuple[pd.Series, float, float, bool]:
    transition_fraction = float(np.clip(transition_fraction, 0.0, 1.0))
    if transition_fraction <= 1e-12:
        return current_weights.copy(), 0.0, 0.0, True

    def blended_for_fraction(fraction: float) -> pd.Series:
        blended = current_weights * (1.0 - fraction) + target_weights * fraction
        blended = blended.astype(float).clip(lower=0.0)
        total = float(blended.sum())
        if total > 1e-12:
            blended /= total
        return blended

    effective_fraction = transition_fraction
    executed = blended_for_fraction(effective_fraction)
    desired_cost = turnover_cost(current_weights, executed, trade_cost_bps)
    budget_blocked = False
    if remaining_budget is not None:
        remaining_budget = max(float(remaining_budget), 0.0)
        if desired_cost > remaining_budget + 1e-12:
            budget_blocked = True
            if remaining_budget <= 1e-12:
                return current_weights.copy(), 0.0, 0.0, True
            scale = remaining_budget / max(desired_cost, 1e-12)
            effective_fraction *= scale
            executed = blended_for_fraction(effective_fraction)

    cost = turnover_cost(current_weights, executed, trade_cost_bps)
    return executed, float(cost), float(effective_fraction), bool(budget_blocked)


def simulate_month_with_stateful_stop_v2(
    ctx,
    month_returns: pd.DataFrame,
    base_weights: pd.Series,
    regime_row: pd.Series,
    stop_cfg: Optional[Dict[str, Any]],
    trade_cost_bps: float,
    initial_turnover_cost: float = 0.0,
) -> Tuple[float, Dict[str, Any], pd.Series, pd.Series]:
    if month_returns.empty:
        empty_weights = base_weights.astype(float).copy()
        return -float(initial_turnover_cost), {
            "soft_triggered": False,
            "hard_triggered": False,
            "reentered": False,
            "switch_count": 0,
            "stop_days": 0,
            "trigger_soft_date": None,
            "trigger_hard_date": None,
            "reentry_date": None,
            "soft_threshold": None,
            "hard_threshold": None,
            "entry_turnover_cost": float(initial_turnover_cost),
            "intramonth_turnover_cost": 0.0,
            "total_turnover_cost": float(initial_turnover_cost),
            "cost_floor_soft_blocked": 0,
            "cost_floor_hard_blocked": 0,
            "max_switch_blocked": 0,
            "reentry_regime_blocked": 0,
            "post_reentry_immune_active_days": 0,
            "reentry_fraction_applied": np.nan,
            "execution_budget_blocked": 0,
            "execution_cooldown_blocked": 0,
            "execution_no_trade_blocked": 0,
            "execution_reentry_cost_blocked": 0,
            "execution_cooldown_active_days": 0,
            "execution_mean_scale": np.nan,
        }, empty_weights, empty_weights

    aligned_month = month_returns.reindex(columns=base_weights.index).fillna(0.0).astype(float)

    if stop_cfg is None:
        current_weights = base_weights.astype(float).copy()
        wealth = max(1.0 - float(initial_turnover_cost), 0.0)
        daily_weight_sum = pd.Series(0.0, index=base_weights.index, dtype=float)
        for _, day_asset_returns in aligned_month.iterrows():
            daily_weight_sum = daily_weight_sum + current_weights
            day_ret = float((current_weights * day_asset_returns).sum())
            wealth *= 1.0 + day_ret
            current_weights = drift_weights_one_day(current_weights, day_asset_returns)
        avg_weights = daily_weight_sum / max(len(aligned_month), 1)
        avg_sum = float(avg_weights.sum())
        if avg_sum > 1e-12:
            avg_weights /= avg_sum
        end_weights = current_weights.copy()
        return float(wealth - 1.0), {
            "soft_triggered": False,
            "hard_triggered": False,
            "reentered": False,
            "switch_count": 0,
            "stop_days": 0,
            "trigger_soft_date": None,
            "trigger_hard_date": None,
            "reentry_date": None,
            "soft_threshold": None,
            "hard_threshold": None,
            "entry_turnover_cost": float(initial_turnover_cost),
            "intramonth_turnover_cost": 0.0,
            "total_turnover_cost": float(initial_turnover_cost),
            "cost_floor_soft_blocked": 0,
            "cost_floor_hard_blocked": 0,
            "max_switch_blocked": 0,
            "reentry_regime_blocked": 0,
            "post_reentry_immune_active_days": 0,
            "reentry_fraction_applied": np.nan,
            "execution_budget_blocked": 0,
            "execution_cooldown_blocked": 0,
            "execution_no_trade_blocked": 0,
            "execution_reentry_cost_blocked": 0,
            "execution_cooldown_active_days": 0,
            "execution_mean_scale": np.nan,
        }, avg_weights, end_weights

    # Allow legacy single-threshold stop configs so reference-style ablations
    # can be benchmarked against the new V2 stacks in one runner.
    if "soft_sl_thresh" not in stop_cfg and "sl_thresh" in stop_cfg:
        month_ret, legacy_info = psa.simulate_month_with_stop(
            month_returns=aligned_month,
            weights=base_weights,
            bil_col=ctx.bil_col,
            borrow_spread_bps=0.0,
            s2_cfg=stop_cfg,
            regime_row=regime_row,
        )
        net_month_ret = (1.0 - float(initial_turnover_cost)) * (1.0 + float(month_ret)) - 1.0
        return net_month_ret, {
            "soft_triggered": bool(legacy_info["triggered"]),
            "hard_triggered": False,
            "reentered": legacy_info["reentry_date"] is not None,
            "switch_count": int(1 if legacy_info["triggered"] else 0) + int(1 if legacy_info["reentry_date"] is not None else 0),
            "stop_days": int(legacy_info["stop_days"]),
            "trigger_soft_date": legacy_info["trigger_date"],
            "trigger_hard_date": None,
            "reentry_date": legacy_info["reentry_date"],
            "soft_threshold": legacy_info["effective_sl_thresh"],
            "hard_threshold": None,
            "entry_turnover_cost": float(initial_turnover_cost),
            "intramonth_turnover_cost": 0.0,
            "total_turnover_cost": float(initial_turnover_cost),
            "cost_floor_soft_blocked": 0,
            "cost_floor_hard_blocked": 0,
            "max_switch_blocked": 0,
            "reentry_regime_blocked": 0,
            "post_reentry_immune_active_days": 0,
            "reentry_fraction_applied": np.nan,
            "execution_budget_blocked": 0,
            "execution_cooldown_blocked": 0,
            "execution_no_trade_blocked": 0,
            "execution_reentry_cost_blocked": 0,
            "execution_cooldown_active_days": 0,
            "execution_mean_scale": np.nan,
        }, base_weights.astype(float).copy(), base_weights.astype(float).copy()

    growth_assets, defensive_assets = classify_assets(ctx)
    soft_threshold = resolve_regime_scaled_threshold(stop_cfg, regime_row, "soft")
    hard_threshold = resolve_regime_scaled_threshold(stop_cfg, regime_row, "hard")
    if hard_threshold > soft_threshold:
        soft_threshold, hard_threshold = hard_threshold, soft_threshold

    soft_weights = build_state_weights(
        base_weights=base_weights,
        growth_assets=growth_assets,
        defensive_assets=defensive_assets,
        bil_col=ctx.bil_col,
        growth_fraction=float(stop_cfg.get("soft_growth_frac", 0.5)),
        cash_budget=float(stop_cfg.get("soft_cash", 0.0)),
    )
    hard_weights = build_state_weights(
        base_weights=base_weights,
        growth_assets=growth_assets,
        defensive_assets=defensive_assets,
        bil_col=ctx.bil_col,
        growth_fraction=float(stop_cfg.get("hard_growth_frac", 0.2)),
        cash_budget=float(stop_cfg.get("hard_cash", 0.0)),
    )
    current_weights = base_weights.astype(float).copy()
    state = "base"
    pending_transition: Optional[Tuple[str, pd.Series, str]] = None
    wealth = max(1.0 - float(initial_turnover_cost), 0.0)
    base_signal_weights: Optional[pd.Series] = None
    base_since_stop = 1.0
    spy_since_stop = 1.0
    stop_days = 0
    switch_count = 0
    soft_triggered = False
    hard_triggered = False
    reentered = False
    intramonth_turnover_cost = 0.0
    trigger_soft_date: Optional[pd.Timestamp] = None
    trigger_hard_date: Optional[pd.Timestamp] = None
    reentry_date: Optional[pd.Timestamp] = None
    reentry_signal_streak = 0
    post_reentry_immune = 0
    reentry_fraction_applied = np.nan
    cost_floor_scale = max(float(stop_cfg.get("cost_floor_scale", 0.0)), 0.0)
    max_switches_per_month = max(int(stop_cfg.get("max_switches_per_month", 99)), 0)
    reentry_regime_block = stop_cfg.get("reentry_regime_block")
    rmt_lookback_days = max(int(stop_cfg.get("rmt_lookback_days", 63)), 20)
    rmt_reentry_block = stop_cfg.get("rmt_reentry_block")
    rmt_reentry_scale_floor = stop_cfg.get("rmt_reentry_scale_floor")
    rmt_reentry_scale_cap = stop_cfg.get("rmt_reentry_scale_cap")
    rmt_min_reentry_scale = float(np.clip(stop_cfg.get("rmt_min_reentry_scale", 1.0), 0.0, 1.0))
    post_reentry_immune_days_cfg = max(int(stop_cfg.get("post_reentry_immune_days", 0)), 0)
    switch_cooldown_days_cfg = max(int(stop_cfg.get("switch_cooldown_days", 0)), 0)
    min_transition_turnover = max(float(stop_cfg.get("min_transition_turnover", 0.0)), 0.0)
    reentry_cost_buffer_scale = max(float(stop_cfg.get("reentry_cost_buffer_scale", 0.0)), 0.0)
    cost_floor_soft_blocked = 0
    cost_floor_hard_blocked = 0
    max_switch_blocked = 0
    reentry_regime_blocked = 0
    rmt_reentry_blocked = 0
    post_reentry_immune_active_days = 0
    execution_budget_blocked = 0
    execution_cooldown_blocked = 0
    execution_no_trade_blocked = 0
    execution_reentry_cost_blocked = 0
    execution_cooldown_active_days = 0
    execution_scales: List[float] = []
    rmt_crowding_signal = 0.0
    monthly_turnover_budget_cfg = stop_cfg.get("monthly_turnover_budget")
    transition_fraction_default = float(np.clip(stop_cfg.get("transition_fraction", 1.0), 0.0, 1.0))
    soft_transition_fraction = float(np.clip(stop_cfg.get("soft_transition_fraction", transition_fraction_default), 0.0, 1.0))
    hard_transition_fraction = float(np.clip(stop_cfg.get("hard_transition_fraction", transition_fraction_default), 0.0, 1.0))
    reentry_transition_fraction = float(np.clip(stop_cfg.get("reentry_transition_fraction", 1.0), 0.0, 1.0))
    daily_weight_sum = pd.Series(0.0, index=base_weights.index, dtype=float)
    switch_cooldown_remaining = 0

    for idx, date in enumerate(aligned_month.index):
        if pending_transition is not None:
            next_state, next_weights, transition_kind = pending_transition
            transition_fraction = {
                "soft": soft_transition_fraction,
                "hard": hard_transition_fraction,
                "reentry": reentry_transition_fraction,
            }.get(transition_kind, 1.0)
            tentative_weights = current_weights * (1.0 - transition_fraction) + next_weights * transition_fraction
            tentative_weights = tentative_weights.astype(float).clip(lower=0.0)
            tentative_total = float(tentative_weights.sum())
            if tentative_total > 1e-12:
                tentative_weights /= tentative_total
            tentative_turnover = 0.5 * float((tentative_weights - current_weights).abs().sum())
            if tentative_turnover <= min_transition_turnover + 1e-12:
                execution_no_trade_blocked += 1
                pending_transition = None
                tentative_weights = current_weights.copy()
                daily_weight_sum = daily_weight_sum + current_weights
                day_asset_returns = aligned_month.iloc[idx]
                day_ret = float((current_weights * day_asset_returns).sum())
                wealth *= 1.0 + day_ret
                current_weights = drift_weights_one_day(current_weights, day_asset_returns)
                if state != "base":
                    stop_days += 1
                    if base_signal_weights is not None:
                        base_since_stop *= 1.0 + float((base_signal_weights * day_asset_returns).sum())
                        base_signal_weights = drift_weights_one_day(base_signal_weights, day_asset_returns)
                    if "SPY" in aligned_month.columns:
                        spy_since_stop *= 1.0 + float(day_asset_returns["SPY"])
                immune_active = post_reentry_immune > 0
                if immune_active:
                    post_reentry_immune_active_days += 1
                    post_reentry_immune -= 1
                if switch_cooldown_remaining > 0:
                    execution_cooldown_active_days += 1
                    switch_cooldown_remaining -= 1
                continue
            remaining_budget = None
            if monthly_turnover_budget_cfg is not None:
                remaining_budget = float(monthly_turnover_budget_cfg) - intramonth_turnover_cost
            executed_weights, cost, execution_scale, budget_hit = execute_budgeted_transition(
                current_weights=current_weights,
                target_weights=next_weights,
                trade_cost_bps=trade_cost_bps,
                transition_fraction=transition_fraction,
                remaining_budget=remaining_budget,
            )
            if budget_hit:
                execution_budget_blocked += 1
            if execution_scale > 0.0:
                execution_scales.append(float(execution_scale))
            if cost <= 1e-12 and budget_hit:
                pending_transition = None
                daily_weight_sum = daily_weight_sum + current_weights
                day_asset_returns = aligned_month.iloc[idx]
                day_ret = float((current_weights * day_asset_returns).sum())
                wealth *= 1.0 + day_ret
                current_weights = drift_weights_one_day(current_weights, day_asset_returns)
                if state != "base":
                    stop_days += 1
                    if base_signal_weights is not None:
                        base_since_stop *= 1.0 + float((base_signal_weights * day_asset_returns).sum())
                        base_signal_weights = drift_weights_one_day(base_signal_weights, day_asset_returns)
                    if "SPY" in aligned_month.columns:
                        spy_since_stop *= 1.0 + float(day_asset_returns["SPY"])
                immune_active = post_reentry_immune > 0
                if immune_active:
                    post_reentry_immune_active_days += 1
                    post_reentry_immune -= 1
                continue
            wealth *= max(1.0 - cost, 0.0)
            intramonth_turnover_cost += cost
            current_weights = executed_weights.copy()
            state = next_state
            switch_count += 1
            switch_cooldown_remaining = switch_cooldown_days_cfg
            pending_transition = None
        daily_weight_sum = daily_weight_sum + current_weights
        day_asset_returns = aligned_month.iloc[idx]
        day_ret = float((current_weights * day_asset_returns).sum())
        wealth *= 1.0 + day_ret
        current_weights = drift_weights_one_day(current_weights, day_asset_returns)

        if state != "base":
            stop_days += 1
            if base_signal_weights is not None:
                base_since_stop *= 1.0 + float((base_signal_weights * day_asset_returns).sum())
                base_signal_weights = drift_weights_one_day(base_signal_weights, day_asset_returns)
            if "SPY" in aligned_month.columns:
                spy_since_stop *= 1.0 + float(day_asset_returns["SPY"])

        immune_active = post_reentry_immune > 0
        if immune_active:
            post_reentry_immune_active_days += 1
            post_reentry_immune -= 1
        cooldown_active = switch_cooldown_remaining > 0
        if cooldown_active:
            execution_cooldown_active_days += 1
            switch_cooldown_remaining -= 1

        if state == "base":
            if immune_active:
                continue
            if cooldown_active:
                execution_cooldown_blocked += 1
                continue
            if idx + 1 < len(aligned_month.index):
                if wealth - 1.0 <= hard_threshold:
                    if switch_count >= max_switches_per_month:
                        max_switch_blocked += 1
                    else:
                        hard_gate, _ = stop_trigger_floor(
                            threshold=hard_threshold,
                            current_weights=current_weights,
                            next_weights=hard_weights,
                            trade_cost_bps=trade_cost_bps,
                            cost_floor_scale=cost_floor_scale,
                        )
                        if wealth - 1.0 <= hard_gate:
                            pending_transition = ("hard", hard_weights, "hard")
                            hard_triggered = True
                            if trigger_hard_date is None:
                                trigger_hard_date = date
                            if trigger_soft_date is None:
                                trigger_soft_date = date
                            base_since_stop = 1.0
                            spy_since_stop = 1.0
                            base_signal_weights = base_weights.astype(float).copy()
                        else:
                            cost_floor_hard_blocked += 1
                elif wealth - 1.0 <= soft_threshold:
                    if switch_count >= max_switches_per_month:
                        max_switch_blocked += 1
                    else:
                        soft_gate, _ = stop_trigger_floor(
                            threshold=soft_threshold,
                            current_weights=current_weights,
                            next_weights=soft_weights,
                            trade_cost_bps=trade_cost_bps,
                            cost_floor_scale=cost_floor_scale,
                        )
                        if wealth - 1.0 <= soft_gate:
                            pending_transition = ("soft", soft_weights, "soft")
                            soft_triggered = True
                            if trigger_soft_date is None:
                                trigger_soft_date = date
                            base_since_stop = 1.0
                            spy_since_stop = 1.0
                            base_signal_weights = base_weights.astype(float).copy()
                        else:
                            cost_floor_soft_blocked += 1
            continue

        if state == "soft" and not immune_active and not cooldown_active and wealth - 1.0 <= hard_threshold and idx + 1 < len(aligned_month.index):
            if switch_count >= max_switches_per_month:
                max_switch_blocked += 1
            else:
                hard_gate, _ = stop_trigger_floor(
                    threshold=hard_threshold,
                    current_weights=current_weights,
                    next_weights=hard_weights,
                    trade_cost_bps=trade_cost_bps,
                    cost_floor_scale=cost_floor_scale,
                )
                if wealth - 1.0 <= hard_gate:
                    pending_transition = ("hard", hard_weights, "hard")
                    hard_triggered = True
                    if trigger_hard_date is None:
                        trigger_hard_date = date
                    base_since_stop = 1.0
                    spy_since_stop = 1.0
                    base_signal_weights = base_weights.astype(float).copy()
                    continue
                cost_floor_hard_blocked += 1

        reentry_mode = stop_cfg.get("reentry_mode", "none")
        reentry_thresh = stop_cfg.get("reentry_thresh")
        min_stop_days = max(int(stop_cfg.get("min_stop_days", 0)), 0)
        reentry_confirm_days = max(int(stop_cfg.get("reentry_confirm_days", 1)), 1)
        if cooldown_active and state != "base":
            execution_cooldown_blocked += 1
            continue

        if not reentered and reentry_mode != "none" and reentry_thresh is not None:
            signal = False
            if reentry_mode == "portfolio":
                signal = base_since_stop - 1.0 >= float(reentry_thresh)
            elif reentry_mode == "spy":
                signal = spy_since_stop - 1.0 >= float(reentry_thresh)
            rmt_crowding_signal = 0.0
            if signal and (
                rmt_reentry_block is not None
                or (rmt_reentry_scale_floor is not None and rmt_min_reentry_scale < 1.0)
            ):
                rmt_crowding_signal = float(rmt_crowding_metrics(ctx, date, rmt_lookback_days)["crowding_score"])
            regime_blocked = False
            if signal and reentry_regime_block is not None:
                regime_blocked = regime_stress_level(regime_row) > float(reentry_regime_block)
                if regime_blocked:
                    reentry_regime_blocked += 1
                    signal = False
            if signal and rmt_reentry_block is not None and rmt_crowding_signal > float(rmt_reentry_block):
                rmt_reentry_blocked += 1
                signal = False
            reentry_signal_streak = reentry_signal_streak + 1 if signal else 0
            if signal and stop_days >= min_stop_days and reentry_signal_streak >= reentry_confirm_days and idx + 1 < len(aligned_month.index):
                if switch_count >= max_switches_per_month:
                    max_switch_blocked += 1
                else:
                    reentry_fraction = resolve_reentry_fraction(stop_cfg, base_since_stop=base_since_stop)
                    if rmt_reentry_scale_floor is not None and rmt_min_reentry_scale < 1.0:
                        scale_floor = float(rmt_reentry_scale_floor)
                        scale_cap = max(float(rmt_reentry_scale_cap if rmt_reentry_scale_cap is not None else scale_floor + 0.10), scale_floor + 1e-6)
                        scale_activation = float(np.clip((rmt_crowding_signal - scale_floor) / max(scale_cap - scale_floor, 1e-8), 0.0, 1.0))
                        reentry_scale = 1.0 - (1.0 - rmt_min_reentry_scale) * scale_activation
                        reentry_fraction *= float(np.clip(reentry_scale, rmt_min_reentry_scale, 1.0))
                    state_template = soft_weights if state == "soft" else hard_weights
                    blended_weights = state_template * (1.0 - reentry_fraction) + base_weights * reentry_fraction
                    blended_sum = float(blended_weights.sum())
                    if blended_sum > 1e-12:
                        blended_weights /= blended_sum
                    estimated_reentry_cost = turnover_cost(current_weights, blended_weights, trade_cost_bps)
                    if base_since_stop - 1.0 < float(reentry_thresh) + reentry_cost_buffer_scale * estimated_reentry_cost:
                        execution_reentry_cost_blocked += 1
                        continue
                    next_state = "base" if reentry_fraction >= 0.999 else "soft"
                    pending_transition = (next_state, blended_weights, "reentry")
                    reentered = True
                    reentry_date = aligned_month.index[idx + 1]
                    reentry_fraction_applied = float(reentry_fraction)
                    post_reentry_immune = post_reentry_immune_days_cfg
        else:
            reentry_signal_streak = 0

    avg_weights = daily_weight_sum / max(len(aligned_month), 1)
    avg_sum = float(avg_weights.sum())
    if avg_sum > 1e-12:
        avg_weights /= avg_sum

    return float(wealth - 1.0), {
        "soft_triggered": bool(soft_triggered),
        "hard_triggered": bool(hard_triggered),
        "reentered": bool(reentered),
        "switch_count": int(switch_count),
        "stop_days": int(stop_days),
        "trigger_soft_date": trigger_soft_date,
        "trigger_hard_date": trigger_hard_date,
        "reentry_date": reentry_date,
        "soft_threshold": float(soft_threshold),
        "hard_threshold": float(hard_threshold),
        "entry_turnover_cost": float(initial_turnover_cost),
        "intramonth_turnover_cost": float(intramonth_turnover_cost),
        "total_turnover_cost": float(initial_turnover_cost + intramonth_turnover_cost),
        "cost_floor_soft_blocked": int(cost_floor_soft_blocked),
        "cost_floor_hard_blocked": int(cost_floor_hard_blocked),
        "max_switch_blocked": int(max_switch_blocked),
        "reentry_regime_blocked": int(reentry_regime_blocked),
        "rmt_reentry_blocked": int(rmt_reentry_blocked),
        "rmt_crowding_signal": float(rmt_crowding_signal),
        "post_reentry_immune_active_days": int(post_reentry_immune_active_days),
        "reentry_fraction_applied": float(reentry_fraction_applied) if pd.notna(reentry_fraction_applied) else np.nan,
        "execution_budget_blocked": int(execution_budget_blocked),
        "execution_cooldown_blocked": int(execution_cooldown_blocked),
        "execution_no_trade_blocked": int(execution_no_trade_blocked),
        "execution_reentry_cost_blocked": int(execution_reentry_cost_blocked),
        "execution_cooldown_active_days": int(execution_cooldown_active_days),
        "execution_mean_scale": float(np.mean(execution_scales)) if execution_scales else np.nan,
    }, avg_weights, current_weights.copy()


def s3_factor_from_cfg(similarity: float, s3_cfg: Optional[Dict[str, Any]]) -> float:
    if s3_cfg is None:
        return 1.0
    mode = s3_cfg.get("mode", "hard")
    if mode == "smooth":
        sim_low = float(s3_cfg["sim_low"])
        sim_high = float(s3_cfg["sim_high"])
        clipped = float(np.clip((similarity - sim_low) / max(sim_high - sim_low, 1e-8), 0.0, 1.0))
        return float(s3_cfg["low"]) + (float(s3_cfg["high"]) - float(s3_cfg["low"])) * clipped
    return float(s3_cfg["high"]) if similarity >= float(s3_cfg["threshold"]) else float(s3_cfg["low"])


def absolute_risk_brake_from_cfg(
    ctx,
    date: pd.Timestamp,
    regime_row: pd.Series,
    similarity: float,
    realized_prev: Optional[float],
    target_vol: float,
    brake_cfg: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    default = {
        "factor": 1.0,
        "activation": 0.0,
        "loss_activation": 0.0,
        "regime_activation": 0.0,
        "vol_activation": 0.0,
        "agreement_activation": 0.0,
        "crowding_signal": 0.0,
        "crowding_activation": 0.0,
        "rmt_signal_mass": 0.0,
        "rmt_first_share": 0.0,
        "rmt_effective_rank_ratio": 1.0,
        "r6_abs_trailing": 0.0,
        "r7_abs_trailing": 0.0,
    }
    if brake_cfg is None:
        return default

    lookback = max(int(brake_cfg.get("lookback", 3)), 1)
    loss_floor = max(float(brake_cfg.get("loss_floor", 0.03)), 1e-6)
    sim_low = float(brake_cfg.get("sim_low", 0.78))
    sim_high = float(brake_cfg.get("sim_high", 0.95))
    regime_floor = float(brake_cfg.get("regime_floor", 0.35))
    regime_cap = max(float(brake_cfg.get("regime_cap", 0.80)), regime_floor + 1e-6)
    crisis_weight = float(brake_cfg.get("crisis_weight", 1.25))
    vol_trigger = float(brake_cfg.get("vol_trigger", 1.0))
    vol_cap = max(float(brake_cfg.get("vol_cap", 1.35)), vol_trigger + 1e-6)
    min_factor = float(np.clip(brake_cfg.get("min_factor", 0.55), 0.0, 1.0))
    crowding_weight = max(float(brake_cfg.get("crowding_weight", 0.0)), 0.0)
    crowding_floor = float(brake_cfg.get("crowding_floor", 0.45))
    crowding_cap = max(float(brake_cfg.get("crowding_cap", 0.60)), crowding_floor + 1e-6)
    crowding_lookback_days = max(int(brake_cfg.get("crowding_lookback_days", 63)), 20)

    r6_abs_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_abs_trailing = trailing_total_return(ctx.r7, date, lookback)
    r6_loss = float(np.clip(-r6_abs_trailing / loss_floor, 0.0, 1.0))
    r7_loss = float(np.clip(-r7_abs_trailing / loss_floor, 0.0, 1.0))
    loss_activation = min(r6_loss, r7_loss)

    regime_signal = float(regime_row.get("Prob_Correction", 0.0)) + crisis_weight * float(regime_row.get("Prob_Crisis", 0.0))
    regime_activation = float(np.clip((regime_signal - regime_floor) / max(regime_cap - regime_floor, 1e-8), 0.0, 1.0))

    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_activation = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_activation = 0.0

    if crowding_weight > 0.0:
        crowding_metrics = rmt_crowding_metrics(ctx, date, crowding_lookback_days)
        crowding_signal = float(crowding_metrics["crowding_score"])
        crowding_activation = float(np.clip((crowding_signal - crowding_floor) / max(crowding_cap - crowding_floor, 1e-8), 0.0, 1.0))
    else:
        crowding_metrics = {
            "crowding_score": 0.0,
            "signal_mass": 0.0,
            "first_share": 0.0,
            "effective_rank_ratio": 1.0,
        }
        crowding_signal = 0.0
        crowding_activation = 0.0

    agreement_activation = float(np.clip((similarity - sim_low) / max(sim_high - sim_low, 1e-8), 0.0, 1.0))
    crowding_component = float(np.clip(crowding_weight * crowding_activation, 0.0, 1.0))
    stress_activation = max(regime_activation, vol_activation, crowding_component)
    activation = loss_activation * stress_activation * (0.5 + 0.5 * agreement_activation)
    factor = 1.0 - (1.0 - min_factor) * activation
    factor = float(np.clip(factor, min_factor, 1.0))
    return {
        "factor": factor,
        "activation": float(activation),
        "loss_activation": float(loss_activation),
        "regime_activation": float(regime_activation),
        "vol_activation": float(vol_activation),
        "agreement_activation": float(agreement_activation),
        "crowding_signal": float(crowding_signal),
        "crowding_activation": float(crowding_activation),
        "rmt_signal_mass": float(crowding_metrics["signal_mass"]),
        "rmt_first_share": float(crowding_metrics["first_share"]),
        "rmt_effective_rank_ratio": float(crowding_metrics["effective_rank_ratio"]),
        "r6_abs_trailing": float(r6_abs_trailing),
        "r7_abs_trailing": float(r7_abs_trailing),
    }


def exposure_meta_from_cfg(
    ctx,
    date: pd.Timestamp,
    regime_row: pd.Series,
    similarity: float,
    realized_prev: Optional[float],
    target_vol: float,
    meta_cfg: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    default = {
        "factor": 1.0,
        "activation": 0.0,
        "loss_activation": 0.0,
        "stress_activation": 0.0,
        "agreement_activation": 0.0,
        "vol_activation": 0.0,
        "r6_abs_trailing": 0.0,
        "r7_abs_trailing": 0.0,
    }
    if meta_cfg is None:
        return default

    lookback = max(int(meta_cfg.get("lookback", 3)), 1)
    loss_floor = max(float(meta_cfg.get("loss_floor", 0.025)), 1e-6)
    stress_floor = float(meta_cfg.get("stress_floor", 0.30))
    stress_cap = max(float(meta_cfg.get("stress_cap", 0.75)), stress_floor + 1e-6)
    similarity_floor = float(meta_cfg.get("similarity_floor", 0.80))
    similarity_cap = max(float(meta_cfg.get("similarity_cap", 0.97)), similarity_floor + 1e-6)
    vol_trigger = float(meta_cfg.get("vol_trigger", 1.0))
    vol_cap = max(float(meta_cfg.get("vol_cap", 1.35)), vol_trigger + 1e-6)
    min_factor = float(np.clip(meta_cfg.get("min_factor", 0.75), 0.0, 1.0))

    r6_abs_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_abs_trailing = trailing_total_return(ctx.r7, date, lookback)
    r6_loss = float(np.clip(-r6_abs_trailing / loss_floor, 0.0, 1.0))
    r7_loss = float(np.clip(-r7_abs_trailing / loss_floor, 0.0, 1.0))
    loss_activation = min(r6_loss, r7_loss)

    stress_level = regime_stress_level(regime_row)
    stress_activation = float(np.clip((stress_level - stress_floor) / max(stress_cap - stress_floor, 1e-8), 0.0, 1.0))
    agreement_activation = float(np.clip((similarity - similarity_floor) / max(similarity_cap - similarity_floor, 1e-8), 0.0, 1.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_activation = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_activation = 0.0

    activation = loss_activation * max(stress_activation, vol_activation) * (0.35 + 0.65 * agreement_activation)
    factor = 1.0 - (1.0 - min_factor) * activation
    factor = float(np.clip(factor, min_factor, 1.0))
    return {
        "factor": factor,
        "activation": float(activation),
        "loss_activation": float(loss_activation),
        "stress_activation": float(stress_activation),
        "agreement_activation": float(agreement_activation),
        "vol_activation": float(vol_activation),
        "r6_abs_trailing": float(r6_abs_trailing),
        "r7_abs_trailing": float(r7_abs_trailing),
    }


def allocator_budget_from_cfg(
    ctx,
    date: pd.Timestamp,
    regime_row: pd.Series,
    similarity: float,
    realized_prev: Optional[float],
    target_vol: float,
    allocator_cfg: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    default = {
        "budget_cap": np.inf,
        "activation": 0.0,
        "loss_activation": 0.0,
        "stress_activation": 0.0,
        "consensus_activation": 0.0,
        "vol_activation": 0.0,
        "r6_abs_trailing": 0.0,
        "r7_abs_trailing": 0.0,
    }
    if allocator_cfg is None:
        return default

    lookback = max(int(allocator_cfg.get("lookback", 3)), 1)
    loss_floor = max(float(allocator_cfg.get("loss_floor", 0.025)), 1e-6)
    stress_floor = float(allocator_cfg.get("stress_floor", 0.30))
    stress_cap = max(float(allocator_cfg.get("stress_cap", 0.80)), stress_floor + 1e-6)
    similarity_floor = float(allocator_cfg.get("similarity_floor", 0.80))
    similarity_cap = max(float(allocator_cfg.get("similarity_cap", 0.97)), similarity_floor + 1e-6)
    vol_trigger = float(allocator_cfg.get("vol_trigger", 1.0))
    vol_cap = max(float(allocator_cfg.get("vol_cap", 1.35)), vol_trigger + 1e-6)
    min_budget = float(np.clip(allocator_cfg.get("min_budget", 0.45), 0.0, 1.0))
    max_budget = float(np.clip(allocator_cfg.get("max_budget", 1.0), min_budget, 1.0))

    r6_abs_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_abs_trailing = trailing_total_return(ctx.r7, date, lookback)
    r6_loss = float(np.clip(-r6_abs_trailing / loss_floor, 0.0, 1.0))
    r7_loss = float(np.clip(-r7_abs_trailing / loss_floor, 0.0, 1.0))
    loss_activation = min(r6_loss, r7_loss)

    stress_level = regime_stress_level(regime_row)
    stress_activation = float(np.clip((stress_level - stress_floor) / max(stress_cap - stress_floor, 1e-8), 0.0, 1.0))
    consensus_activation = float(np.clip((similarity - similarity_floor) / max(similarity_cap - similarity_floor, 1e-8), 0.0, 1.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_activation = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_activation = 0.0

    activation = loss_activation * max(stress_activation, vol_activation) * (0.35 + 0.65 * consensus_activation)
    budget_cap = max_budget - (max_budget - min_budget) * activation
    budget_cap = float(np.clip(budget_cap, min_budget, max_budget))
    return {
        "budget_cap": float(budget_cap),
        "activation": float(activation),
        "loss_activation": float(loss_activation),
        "stress_activation": float(stress_activation),
        "consensus_activation": float(consensus_activation),
        "vol_activation": float(vol_activation),
        "r6_abs_trailing": float(r6_abs_trailing),
        "r7_abs_trailing": float(r7_abs_trailing),
    }


def policy_state_from_cfg(
    ctx,
    date: pd.Timestamp,
    regime_row: pd.Series,
    similarity: float,
    realized_prev: Optional[float],
    target_vol: float,
    policy_cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    default = {
        "state": "benign",
        "activation": 0.0,
        "loss_activation": 0.0,
        "stress_activation": 0.0,
        "consensus_activation": 0.0,
        "vol_activation": 0.0,
        "risk_cap": np.inf,
        "cash_floor": 0.0,
        "rebalance_deadband": None,
        "rebalance_fraction": None,
        "rebalance_max_turnover": None,
        "soft_threshold_scale": 1.0,
        "hard_threshold_scale": 1.0,
        "soft_transition_fraction": None,
        "hard_transition_fraction": None,
        "reentry_transition_fraction": None,
        "reentry_fraction_scale": 1.0,
        "r6_abs_trailing": 0.0,
        "r7_abs_trailing": 0.0,
    }
    if policy_cfg is None:
        return default

    lookback = max(int(policy_cfg.get("lookback", 3)), 1)
    loss_floor = max(float(policy_cfg.get("loss_floor", 0.025)), 1e-6)
    stress_floor = float(policy_cfg.get("stress_floor", 0.30))
    stress_cap = max(float(policy_cfg.get("stress_cap", 0.80)), stress_floor + 1e-6)
    similarity_floor = float(policy_cfg.get("similarity_floor", 0.80))
    similarity_cap = max(float(policy_cfg.get("similarity_cap", 0.97)), similarity_floor + 1e-6)
    vol_trigger = float(policy_cfg.get("vol_trigger", 1.0))
    vol_cap = max(float(policy_cfg.get("vol_cap", 1.35)), vol_trigger + 1e-6)
    caution_threshold = float(policy_cfg.get("caution_threshold", 0.18))
    defense_threshold = max(float(policy_cfg.get("defense_threshold", 0.40)), caution_threshold + 1e-6)

    r6_abs_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_abs_trailing = trailing_total_return(ctx.r7, date, lookback)
    r6_loss = float(np.clip(-r6_abs_trailing / loss_floor, 0.0, 1.0))
    r7_loss = float(np.clip(-r7_abs_trailing / loss_floor, 0.0, 1.0))
    loss_activation = min(r6_loss, r7_loss)

    stress_level = regime_stress_level(regime_row)
    stress_activation = float(np.clip((stress_level - stress_floor) / max(stress_cap - stress_floor, 1e-8), 0.0, 1.0))
    consensus_activation = float(np.clip((similarity - similarity_floor) / max(similarity_cap - similarity_floor, 1e-8), 0.0, 1.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_activation = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_activation = 0.0

    activation = loss_activation * max(stress_activation, vol_activation) * (0.25 + 0.75 * consensus_activation)
    if activation >= defense_threshold:
        state = "defense"
    elif activation >= caution_threshold:
        state = "caution"
    else:
        state = "benign"

    if state == "benign":
        return {
            **default,
            "state": state,
            "activation": float(activation),
            "loss_activation": float(loss_activation),
            "stress_activation": float(stress_activation),
            "consensus_activation": float(consensus_activation),
            "vol_activation": float(vol_activation),
            "r6_abs_trailing": float(r6_abs_trailing),
            "r7_abs_trailing": float(r7_abs_trailing),
        }

    prefix = "defense" if state == "defense" else "caution"
    risk_cap = float(np.clip(policy_cfg.get(f"{prefix}_risk_cap", 1.0), 0.0, 1.0))
    cash_floor = float(np.clip(policy_cfg.get(f"{prefix}_cash_floor", 0.0), 0.0, 1.0))
    rebalance_deadband = float(np.clip(policy_cfg.get(f"{prefix}_deadband", 0.0), 0.0, 1.0))
    rebalance_fraction = float(np.clip(policy_cfg.get(f"{prefix}_rebalance_fraction", 1.0), 0.0, 1.0))
    rebalance_max_turnover = policy_cfg.get(f"{prefix}_max_turnover")
    if rebalance_max_turnover is not None:
        rebalance_max_turnover = max(float(rebalance_max_turnover), 0.0)
    soft_threshold_scale = max(float(policy_cfg.get(f"{prefix}_soft_threshold_scale", 1.0)), 1e-6)
    hard_threshold_scale = max(float(policy_cfg.get(f"{prefix}_hard_threshold_scale", 1.0)), 1e-6)
    soft_transition_fraction = float(np.clip(policy_cfg.get(f"{prefix}_soft_transition_fraction", 1.0), 0.0, 1.0))
    hard_transition_fraction = float(np.clip(policy_cfg.get(f"{prefix}_hard_transition_fraction", 1.0), 0.0, 1.0))
    reentry_transition_fraction = float(np.clip(policy_cfg.get(f"{prefix}_reentry_transition_fraction", 1.0), 0.0, 1.0))
    reentry_fraction_scale = max(float(policy_cfg.get(f"{prefix}_reentry_fraction_scale", 1.0)), 0.0)

    return {
        "state": state,
        "activation": float(activation),
        "loss_activation": float(loss_activation),
        "stress_activation": float(stress_activation),
        "consensus_activation": float(consensus_activation),
        "vol_activation": float(vol_activation),
        "risk_cap": float(risk_cap),
        "cash_floor": float(cash_floor),
        "rebalance_deadband": float(rebalance_deadband),
        "rebalance_fraction": float(rebalance_fraction),
        "rebalance_max_turnover": rebalance_max_turnover,
        "soft_threshold_scale": float(soft_threshold_scale),
        "hard_threshold_scale": float(hard_threshold_scale),
        "soft_transition_fraction": float(soft_transition_fraction),
        "hard_transition_fraction": float(hard_transition_fraction),
        "reentry_transition_fraction": float(reentry_transition_fraction),
        "reentry_fraction_scale": float(reentry_fraction_scale),
        "r6_abs_trailing": float(r6_abs_trailing),
        "r7_abs_trailing": float(r7_abs_trailing),
    }


def recovery_growth_floor_from_cfg(
    ctx,
    date: pd.Timestamp,
    regime_row: pd.Series,
    similarity: float,
    drawdown_prev: float,
    realized_prev: Optional[float],
    target_vol: float,
    policy_info: Dict[str, Any],
    growth_floor_cfg: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    default = {
        "activation": 0.0,
        "floor": 0.0,
        "binding": 0.0,
        "signal": 0.0,
        "stress_penalty": 0.0,
        "drawdown_penalty": 0.0,
        "vol_penalty": 0.0,
        "r6_abs_trailing": 0.0,
        "r7_abs_trailing": 0.0,
    }
    if growth_floor_cfg is None:
        return default
    if bool(growth_floor_cfg.get("require_policy_benign", True)) and policy_info.get("state") != "benign":
        return default

    lookback = max(int(growth_floor_cfg.get("lookback", 3)), 1)
    signal_floor = float(growth_floor_cfg.get("signal_floor", 0.015))
    signal_cap = max(float(growth_floor_cfg.get("signal_cap", 0.070)), signal_floor + 1e-6)
    stress_floor = float(growth_floor_cfg.get("stress_floor", 0.05))
    stress_cap = max(float(growth_floor_cfg.get("stress_cap", 0.40)), stress_floor + 1e-6)
    drawdown_floor = float(growth_floor_cfg.get("drawdown_floor", 0.015))
    drawdown_cap = max(float(growth_floor_cfg.get("drawdown_cap", 0.080)), drawdown_floor + 1e-6)
    vol_trigger = float(growth_floor_cfg.get("vol_trigger", 0.85))
    vol_cap = max(float(growth_floor_cfg.get("vol_cap", 1.30)), vol_trigger + 1e-6)
    min_floor = float(np.clip(growth_floor_cfg.get("min_floor", 0.0), 0.0, 1.0))
    max_floor = float(np.clip(growth_floor_cfg.get("max_floor", 0.20), min_floor, 1.0))
    min_activation = float(np.clip(growth_floor_cfg.get("min_activation", 0.05), 0.0, 1.0))

    r6_abs_trailing = trailing_total_return(ctx.r6, date, lookback)
    r7_abs_trailing = trailing_total_return(ctx.r7, date, lookback)
    if bool(growth_floor_cfg.get("require_both_positive", True)) and min(r6_abs_trailing, r7_abs_trailing) <= 0.0:
        return {**default, "r6_abs_trailing": float(r6_abs_trailing), "r7_abs_trailing": float(r7_abs_trailing)}

    positive_mean = 0.5 * (max(r6_abs_trailing, 0.0) + max(r7_abs_trailing, 0.0))
    signal = positive_mean + 0.02 * float(regime_row.get("Prob_Bull", 0.0)) + 0.01 * float(np.clip(similarity, 0.0, 1.0))
    opportunity = float(np.clip((signal - signal_floor) / max(signal_cap - signal_floor, 1e-8), 0.0, 1.0))

    stress_level = regime_stress_level(regime_row)
    stress_penalty = float(np.clip((stress_level - stress_floor) / max(stress_cap - stress_floor, 1e-8), 0.0, 1.0))
    drawdown_penalty = float(np.clip((max(-drawdown_prev, 0.0) - drawdown_floor) / max(drawdown_cap - drawdown_floor, 1e-8), 0.0, 1.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_penalty = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_penalty = 0.0

    activation = opportunity * (1.0 - stress_penalty) * (1.0 - drawdown_penalty) * (1.0 - vol_penalty)
    activation = float(np.clip(activation, 0.0, 1.0))
    if activation < min_activation:
        floor = 0.0
    else:
        floor = max(min_floor, max_floor * activation)
    return {
        "activation": float(activation),
        "floor": float(np.clip(floor, 0.0, 1.0)),
        "binding": 0.0,
        "signal": float(signal),
        "stress_penalty": float(stress_penalty),
        "drawdown_penalty": float(drawdown_penalty),
        "vol_penalty": float(vol_penalty),
        "r6_abs_trailing": float(r6_abs_trailing),
        "r7_abs_trailing": float(r7_abs_trailing),
    }


def enforce_cash_floor(weights: pd.Series, bil_col: str, cash_floor: float) -> pd.Series:
    cash_floor = float(np.clip(cash_floor, 0.0, 1.0))
    if cash_floor <= 0.0:
        return weights
    adjusted = weights.astype(float).copy()
    current_cash = float(adjusted.get(bil_col, 0.0))
    if current_cash >= cash_floor - 1e-12:
        return adjusted
    reduction = cash_floor - current_cash
    risky_index = adjusted.index.difference([bil_col])
    risky_total = float(adjusted.reindex(risky_index).fillna(0.0).sum())
    if risky_total <= 1e-12:
        adjusted.loc[bil_col] = max(current_cash, cash_floor)
        total = float(adjusted.sum())
        if total > 1e-12:
            adjusted /= total
        return adjusted
    scale = max((risky_total - reduction) / risky_total, 0.0)
    adjusted.loc[risky_index] = adjusted.reindex(risky_index).fillna(0.0) * scale
    adjusted.loc[bil_col] = max(current_cash, cash_floor)
    total = float(adjusted.sum())
    if total > 1e-12:
        adjusted /= total
    return adjusted


def merge_policy_rebalance_cfg(
    rebalance_cfg: Optional[Dict[str, Any]],
    policy_info: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if rebalance_cfg is None and policy_info["state"] == "benign":
        return None
    merged = dict(rebalance_cfg or {})
    if policy_info["state"] != "benign":
        merged["deadband"] = max(float(merged.get("deadband", 0.0)), float(policy_info["rebalance_deadband"]))
        merged["rebalance_fraction"] = min(float(merged.get("rebalance_fraction", 1.0)), float(policy_info["rebalance_fraction"]))
        policy_turnover = policy_info.get("rebalance_max_turnover")
        if policy_turnover is not None:
            existing = merged.get("max_turnover")
            merged["max_turnover"] = min(float(existing), float(policy_turnover)) if existing is not None else float(policy_turnover)
    return merged


def merge_policy_stop_cfg(
    stop_cfg: Optional[Dict[str, Any]],
    policy_info: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if stop_cfg is None:
        return None
    if policy_info["state"] == "benign":
        return stop_cfg
    merged = dict(stop_cfg)
    if "soft_sl_thresh" in merged:
        merged["soft_sl_thresh"] = float(merged["soft_sl_thresh"]) * float(policy_info["soft_threshold_scale"])
    if "hard_sl_thresh" in merged:
        merged["hard_sl_thresh"] = float(merged["hard_sl_thresh"]) * float(policy_info["hard_threshold_scale"])
    if "soft_transition_fraction" in merged:
        merged["soft_transition_fraction"] = min(float(merged["soft_transition_fraction"]), float(policy_info["soft_transition_fraction"]))
    if "hard_transition_fraction" in merged:
        merged["hard_transition_fraction"] = min(float(merged["hard_transition_fraction"]), float(policy_info["hard_transition_fraction"]))
    if "reentry_transition_fraction" in merged:
        merged["reentry_transition_fraction"] = min(float(merged["reentry_transition_fraction"]), float(policy_info["reentry_transition_fraction"]))
    if "reentry_fraction" in merged:
        merged["reentry_fraction"] = float(np.clip(float(merged["reentry_fraction"]) * float(policy_info["reentry_fraction_scale"]), 0.0, 1.0))
    return merged


def hierarchical_allocator_from_cfg(
    regime_row: pd.Series,
    similarity: float,
    drawdown_prev: float,
    realized_prev: Optional[float],
    target_vol: float,
    expert_info: Dict[str, Any],
    hier_cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    default = {
        "state": "open",
        "activation": 0.0,
        "stress_activation": 0.0,
        "drawdown_activation": 0.0,
        "vol_activation": 0.0,
        "risk_cap": np.inf,
        "growth_cap": np.inf,
        "defensive_floor": 0.0,
        "cash_floor": 0.0,
    }
    if hier_cfg is None:
        return default

    stress_floor = float(hier_cfg.get("stress_floor", 0.25))
    stress_cap = max(float(hier_cfg.get("stress_cap", 0.75)), stress_floor + 1e-6)
    drawdown_floor = float(hier_cfg.get("drawdown_floor", 0.04))
    drawdown_cap = max(float(hier_cfg.get("drawdown_cap", 0.12)), drawdown_floor + 1e-6)
    vol_trigger = float(hier_cfg.get("vol_trigger", 1.0))
    vol_cap = max(float(hier_cfg.get("vol_cap", 1.30)), vol_trigger + 1e-6)
    caution_threshold = float(hier_cfg.get("caution_threshold", 0.20))
    defense_threshold = max(float(hier_cfg.get("defense_threshold", 0.40)), caution_threshold + 1e-6)

    stress_level = regime_stress_level(regime_row)
    stress_activation = float(np.clip((stress_level - stress_floor) / max(stress_cap - stress_floor, 1e-8), 0.0, 1.0))
    drawdown_activation = float(np.clip((max(-drawdown_prev, 0.0) - drawdown_floor) / max(drawdown_cap - drawdown_floor, 1e-8), 0.0, 1.0))
    if realized_prev is not None and np.isfinite(target_vol) and target_vol > 1e-8:
        vol_ratio = float(realized_prev) / float(target_vol)
        vol_activation = float(np.clip((vol_ratio - vol_trigger) / max(vol_cap - vol_trigger, 1e-8), 0.0, 1.0))
    else:
        vol_activation = 0.0
    expert_stress = max(float(expert_info.get("inflation_weight", 0.0)), float(expert_info.get("crisis_weight", 0.0)))
    consensus_relief = 0.25 + 0.75 * float(np.clip(similarity, 0.0, 1.0))
    activation = max(stress_activation, drawdown_activation, vol_activation) * (0.55 + 0.45 * expert_stress) * consensus_relief

    if activation >= defense_threshold:
        state = "defense"
    elif activation >= caution_threshold:
        state = "caution"
    else:
        state = "open"

    if state == "open":
        return {
            **default,
            "state": state,
            "activation": float(activation),
            "stress_activation": float(stress_activation),
            "drawdown_activation": float(drawdown_activation),
            "vol_activation": float(vol_activation),
        }

    prefix = "defense" if state == "defense" else "caution"
    risk_cap = float(np.clip(hier_cfg.get(f"{prefix}_risk_cap", 1.0), 0.0, 1.0))
    growth_cap = float(np.clip(hier_cfg.get(f"{prefix}_growth_cap", 1.0), 0.0, 1.0))
    defensive_floor = float(np.clip(hier_cfg.get(f"{prefix}_defensive_floor", 0.0), 0.0, 1.0))
    cash_floor = float(np.clip(hier_cfg.get(f"{prefix}_cash_floor", 0.0), 0.0, 1.0))
    return {
        "state": state,
        "activation": float(activation),
        "stress_activation": float(stress_activation),
        "drawdown_activation": float(drawdown_activation),
        "vol_activation": float(vol_activation),
        "risk_cap": float(risk_cap),
        "growth_cap": float(growth_cap),
        "defensive_floor": float(defensive_floor),
        "cash_floor": float(cash_floor),
    }


def enforce_hierarchical_budget(
    weights: pd.Series,
    growth_assets: Sequence[str],
    defensive_assets: Sequence[str],
    bil_col: str,
    hier_info: Dict[str, Any],
) -> Tuple[pd.Series, Dict[str, float]]:
    row = {
        "binding": 0.0,
        "risk_cap_binding": 0.0,
        "growth_cap_binding": 0.0,
        "defensive_floor_binding": 0.0,
        "cash_floor_binding": 0.0,
    }
    if hier_info.get("state", "open") == "open":
        return weights, row

    adjusted = weights.astype(float).copy().clip(lower=0.0)
    growth_assets = list(growth_assets)
    defensive_assets = list(defensive_assets)
    budgets = budget_breakdown(adjusted, growth_assets, defensive_assets, bil_col)
    growth_budget = budgets["growth_budget"]
    defensive_budget = budgets["defensive_budget"]
    cash_budget = budgets["cash_budget"]
    risky_budget = growth_budget + defensive_budget

    risk_cap = float(hier_info.get("risk_cap", np.inf))
    growth_cap = float(hier_info.get("growth_cap", np.inf))
    defensive_floor = float(hier_info.get("defensive_floor", 0.0))
    cash_floor = float(hier_info.get("cash_floor", 0.0))

    if np.isfinite(risk_cap) and risky_budget > risk_cap + 1e-12:
        scale = risk_cap / max(risky_budget, 1e-12)
        adjusted.loc[growth_assets] = adjusted.reindex(growth_assets).fillna(0.0) * scale
        adjusted.loc[defensive_assets] = adjusted.reindex(defensive_assets).fillna(0.0) * scale
        adjusted.loc[bil_col] = adjusted.get(bil_col, 0.0) + (risky_budget - risk_cap)
        row["risk_cap_binding"] = 1.0

    budgets = budget_breakdown(adjusted, growth_assets, defensive_assets, bil_col)
    growth_budget = budgets["growth_budget"]
    defensive_budget = budgets["defensive_budget"]
    cash_budget = budgets["cash_budget"]

    if np.isfinite(growth_cap) and growth_budget > growth_cap + 1e-12:
        excess = growth_budget - growth_cap
        growth_profile = normalized_profile(adjusted, growth_assets)
        defensive_profile = normalized_profile(adjusted, defensive_assets)
        if not growth_profile.empty:
            adjusted.loc[growth_assets] = adjusted.reindex(growth_assets).fillna(0.0) - growth_profile * excess
        if not defensive_profile.empty:
            adjusted.loc[defensive_assets] = adjusted.reindex(defensive_assets).fillna(0.0) + defensive_profile * excess
        else:
            adjusted.loc[bil_col] = adjusted.get(bil_col, 0.0) + excess
        row["growth_cap_binding"] = 1.0

    budgets = budget_breakdown(adjusted, growth_assets, defensive_assets, bil_col)
    growth_budget = budgets["growth_budget"]
    defensive_budget = budgets["defensive_budget"]
    cash_budget = budgets["cash_budget"]

    if defensive_budget < defensive_floor - 1e-12:
        need = defensive_floor - defensive_budget
        growth_profile = normalized_profile(adjusted, growth_assets)
        defensive_profile = normalized_profile(adjusted, defensive_assets)
        removable = min(need, growth_budget)
        if removable > 1e-12 and not growth_profile.empty and not defensive_profile.empty:
            adjusted.loc[growth_assets] = adjusted.reindex(growth_assets).fillna(0.0) - growth_profile * removable
            adjusted.loc[defensive_assets] = adjusted.reindex(defensive_assets).fillna(0.0) + defensive_profile * removable
            row["defensive_floor_binding"] = 1.0

    adjusted = enforce_cash_floor(adjusted, bil_col, cash_floor)
    post_cash_budget = float(adjusted.get(bil_col, 0.0))
    if post_cash_budget > cash_budget + 1e-12 and cash_floor > 0.0:
        row["cash_floor_binding"] = 1.0

    adjusted = adjusted.clip(lower=0.0)
    total = float(adjusted.sum())
    if total > 1e-12:
        adjusted /= total
    row["binding"] = float(any(value > 0.0 for key, value in row.items() if key != "binding"))
    return adjusted, row


def simulate_overlay_v2_strategy(
    ctx,
    label: str,
    regime: pd.DataFrame,
    mix_cfg: Dict[str, Any],
    sleeve_cfg: Dict[str, Any],
    srb_cfg: Optional[Dict[str, Any]],
    s1_cfg: Optional[Dict[str, Any]],
    expert_cfg: Optional[Dict[str, Any]] = None,
    s3_cfg: Optional[Dict[str, Any]] = None,
    s7_cfg: Optional[Dict[str, Any]] = None,
    stop_cfg: Optional[Dict[str, Any]] = None,
    tilt_cfg: Optional[Dict[str, Any]] = None,
    brake_cfg: Optional[Dict[str, Any]] = None,
    meta_cfg: Optional[Dict[str, Any]] = None,
    allocator_cfg: Optional[Dict[str, Any]] = None,
    hier_cfg: Optional[Dict[str, Any]] = None,
    policy_cfg: Optional[Dict[str, Any]] = None,
    growth_floor_cfg: Optional[Dict[str, Any]] = None,
    rebalance_cfg: Optional[Dict[str, Any]] = None,
    trade_cost_bps: float = 0.0,
    month_index: Optional[Sequence[pd.Timestamp]] = None,
    seed_returns: Optional[Sequence[float] | pd.Series] = None,
    seed_prev_end_weights: Optional[pd.Series] = None,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    month_returns: List[float] = []
    weights_rows: List[pd.Series] = []
    diagnostics_rows: List[Dict[str, Any]] = []
    if seed_returns is None:
        ret_history: List[float] = []
    elif isinstance(seed_returns, pd.Series):
        ret_history = [float(value) for value in seed_returns.dropna().astype(float).tolist()]
    else:
        ret_history = [float(value) for value in seed_returns if pd.notna(value)]
    prev_end_weights: Optional[pd.Series] = None
    if seed_prev_end_weights is not None:
        prev_end_weights = pd.Series(seed_prev_end_weights, dtype=float).reindex(ctx.assets).fillna(0.0)
        prev_end_weights = prev_end_weights.clip(lower=0.0)
        prev_sum = float(prev_end_weights.sum())
        if prev_sum > 1e-12:
            prev_end_weights /= prev_sum
    growth_assets, defensive_assets = classify_assets(ctx)
    prev_preferred_sleeve: Optional[str] = None
    if month_index is None:
        eval_months = ctx.month_ends
    else:
        eval_months = pd.DatetimeIndex(pd.to_datetime(list(month_index))).sort_values().unique()
        missing = pd.DatetimeIndex(eval_months).difference(ctx.month_ends)
        if len(missing) > 0:
            raise KeyError(f"Requested months are not available in context: {list(missing)}")

    for date in eval_months:
        w6 = ctx.w6.loc[date]
        w7 = ctx.w7.loc[date]
        similarity = psa.cosine_similarity(w6, w7)
        base_weights, mix_info = blend_sleeves_v2(
            ctx,
            date,
            w6,
            w7,
            similarity,
            mix_cfg,
            prev_preferred=prev_preferred_sleeve,
            prev_end_weights=prev_end_weights,
            trade_cost_bps=trade_cost_bps,
        )
        if mix_info["preferred_sleeve"] in {"r6", "r7"}:
            prev_preferred_sleeve = str(mix_info["preferred_sleeve"])
        regime_row = regime.loc[date] if date in regime.index else pd.Series(psa.NEUTRAL_REGIME)
        drawdown_prev = psa.current_drawdown(ret_history)

        s3_factor = s3_factor_from_cfg(similarity, s3_cfg)
        s7_factor = psa.budget_scale_from_drawdown(drawdown_prev, s7_cfg) if s7_cfg is not None else 1.0
        srb_factor = (
            psa.regime_multiplier(
                regime_row,
                bull_mult=float(srb_cfg["bull_mult"]),
                crisis_mult=float(srb_cfg["crisis_mult"]),
                correction_alpha=float(srb_cfg["correction_alpha"]),
            )
            if srb_cfg is not None
            else 1.0
        )

        realized_prev = psa.realized_vol(ret_history, int(s1_cfg["lookback"])) if s1_cfg is not None else None
        if s1_cfg is not None and realized_prev is not None:
            vol_scale = psa.regime_target_vol_scale(
                regime_row,
                bull_scale=float(s1_cfg["bull_scale"]),
                crisis_scale=float(s1_cfg["crisis_scale"]),
                correction_alpha=float(s1_cfg["correction_alpha"]),
            )
            target_vol = float(s1_cfg["base_target_vol"]) * vol_scale
            vt_scalar = float(np.clip(target_vol / realized_prev, 1.0 / float(s1_cfg["max_leverage"]), float(s1_cfg["max_leverage"])))
        else:
            target_vol = float(s1_cfg["base_target_vol"]) if s1_cfg is not None else np.nan
            vt_scalar = 1.0

        expert_base_weights, expert_info = specialist_router_from_cfg(
            ctx=ctx,
            date=date,
            base_weights=base_weights,
            regime_row=regime_row,
            similarity=similarity,
            drawdown_prev=drawdown_prev,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            expert_cfg=expert_cfg,
        )

        brake_info = absolute_risk_brake_from_cfg(
            ctx=ctx,
            date=date,
            regime_row=regime_row,
            similarity=similarity,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            brake_cfg=brake_cfg,
        )
        meta_info = exposure_meta_from_cfg(
            ctx=ctx,
            date=date,
            regime_row=regime_row,
            similarity=similarity,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            meta_cfg=meta_cfg,
        )
        allocator_info = allocator_budget_from_cfg(
            ctx=ctx,
            date=date,
            regime_row=regime_row,
            similarity=similarity,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            allocator_cfg=allocator_cfg,
        )
        active_hier_cfg, hier_dynamic_info = resolve_hier_cfg_for_date(
            regime_row=regime_row,
            similarity=similarity,
            drawdown_prev=drawdown_prev,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            expert_info=expert_info,
            hier_cfg=hier_cfg,
        )
        hier_info = hierarchical_allocator_from_cfg(
            regime_row=regime_row,
            similarity=similarity,
            drawdown_prev=drawdown_prev,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            expert_info=expert_info,
            hier_cfg=active_hier_cfg,
        )
        policy_info = policy_state_from_cfg(
            ctx=ctx,
            date=date,
            regime_row=regime_row,
            similarity=similarity,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            policy_cfg=policy_cfg,
        )
        pre_brake_growth_target = psa.risky_budget_of(expert_base_weights, ctx.bil_col) * s3_factor * s7_factor * srb_factor * vt_scalar
        post_brake_growth_target = pre_brake_growth_target * brake_info["factor"]
        pre_allocator_growth_target = post_brake_growth_target * meta_info["factor"]
        pre_hier_growth_target = min(pre_allocator_growth_target, float(allocator_info["budget_cap"]))
        pre_policy_growth_target = min(pre_hier_growth_target, float(hier_info["risk_cap"]))
        raw_growth_target = min(pre_policy_growth_target, float(policy_info["risk_cap"]))
        pre_growth_floor_target = raw_growth_target
        growth_floor_info = recovery_growth_floor_from_cfg(
            ctx=ctx,
            date=date,
            regime_row=regime_row,
            similarity=similarity,
            drawdown_prev=drawdown_prev,
            realized_prev=realized_prev,
            target_vol=float(target_vol),
            policy_info=policy_info,
            growth_floor_cfg=growth_floor_cfg,
        )
        if growth_floor_info["floor"] > raw_growth_target + 1e-12:
            raw_growth_target = min(float(growth_floor_info["floor"]), 1.0, float(policy_info["risk_cap"]))
            growth_floor_info["binding"] = 1.0
        adjusted_weights, sleeve_info = allocate_overlay_v2_weights(
            ctx=ctx,
            base_weights=expert_base_weights,
            regime_row=regime_row,
            similarity=similarity,
            growth_budget_target=raw_growth_target,
            sleeve_cfg=sleeve_cfg,
            tilt_cfg=tilt_cfg,
        )
        adjusted_weights, hier_budget_info = enforce_hierarchical_budget(
            adjusted_weights,
            growth_assets=growth_assets,
            defensive_assets=defensive_assets,
            bil_col=ctx.bil_col,
            hier_info=hier_info,
        )
        adjusted_weights = enforce_cash_floor(adjusted_weights, ctx.bil_col, float(policy_info["cash_floor"]))
        effective_rebalance_cfg = merge_policy_rebalance_cfg(rebalance_cfg, policy_info)
        adjusted_weights, rebalance_info = apply_rebalance_guard(
            prev_end_weights=prev_end_weights,
            target_weights=adjusted_weights,
            bil_col=ctx.bil_col,
            rebalance_cfg=effective_rebalance_cfg,
        )
        entry_turnover = turnover_cost(prev_end_weights, adjusted_weights, trade_cost_bps) if prev_end_weights is not None else 0.0
        effective_stop_cfg = merge_policy_stop_cfg(stop_cfg, policy_info)
        month_ret, stop_info, realized_avg_weights, end_weights = simulate_month_with_stateful_stop_v2(
            ctx=ctx,
            month_returns=ctx.daily_by_month.get(date, pd.DataFrame()),
            base_weights=adjusted_weights,
            regime_row=regime_row,
            stop_cfg=effective_stop_cfg,
            trade_cost_bps=trade_cost_bps,
            initial_turnover_cost=entry_turnover,
        )

        month_returns.append(month_ret)
        ret_history.append(month_ret)
        prev_end_weights = end_weights
        target_budget = budget_breakdown(adjusted_weights, growth_assets, defensive_assets, ctx.bil_col)
        avg_budget = budget_breakdown(realized_avg_weights, growth_assets, defensive_assets, ctx.bil_col)
        end_budget = budget_breakdown(end_weights, growth_assets, defensive_assets, ctx.bil_col)
        weights_rows.append(realized_avg_weights.rename(date))
        diagnostics_rows.append(
            {
                "date": date,
                "label": label,
                "sim": similarity,
                "dd_prev": drawdown_prev,
                "s3_factor": float(s3_factor),
                "s7_factor": float(s7_factor),
                "srb_factor": float(srb_factor),
                "realized_vol_prev": realized_prev,
                "target_vol": float(target_vol),
                "vt_scalar": float(vt_scalar),
                "pre_brake_growth_target": float(pre_brake_growth_target),
                "brake_factor": float(brake_info["factor"]),
                "brake_activation": float(brake_info["activation"]),
                "brake_loss_activation": float(brake_info["loss_activation"]),
                "brake_regime_activation": float(brake_info["regime_activation"]),
                "brake_vol_activation": float(brake_info["vol_activation"]),
                "brake_agreement_activation": float(brake_info["agreement_activation"]),
                "brake_crowding_signal": float(brake_info["crowding_signal"]),
                "brake_crowding_activation": float(brake_info["crowding_activation"]),
                "post_brake_growth_target": float(post_brake_growth_target),
                "meta_factor": float(meta_info["factor"]),
                "meta_activation": float(meta_info["activation"]),
                "meta_loss_activation": float(meta_info["loss_activation"]),
                "meta_stress_activation": float(meta_info["stress_activation"]),
                "meta_agreement_activation": float(meta_info["agreement_activation"]),
                "meta_vol_activation": float(meta_info["vol_activation"]),
                "allocator_budget_cap": float(allocator_info["budget_cap"]),
                "allocator_activation": float(allocator_info["activation"]),
                "allocator_loss_activation": float(allocator_info["loss_activation"]),
                "allocator_stress_activation": float(allocator_info["stress_activation"]),
                "allocator_consensus_activation": float(allocator_info["consensus_activation"]),
                "allocator_vol_activation": float(allocator_info["vol_activation"]),
                "allocator_binding": bool(pre_hier_growth_target < pre_allocator_growth_target - 1e-12),
                "pre_allocator_growth_target": float(pre_allocator_growth_target),
                "expert_dominant": expert_info["dominant_expert"],
                "expert_activation": float(expert_info["activation"]),
                "expert_trend_weight": float(expert_info["trend_weight"]),
                "expert_inflation_weight": float(expert_info["inflation_weight"]),
                "expert_crisis_weight": float(expert_info["crisis_weight"]),
                "expert_recovery_weight": float(expert_info["recovery_weight"]),
                "expert_loss_activation": float(expert_info["loss_activation"]),
                "expert_stress_activation": float(expert_info["stress_activation"]),
                "expert_inflation_activation": float(expert_info["inflation_activation"]),
                "expert_crisis_activation": float(expert_info["crisis_activation"]),
                "expert_recovery_activation": float(expert_info["recovery_activation"]),
                "expert_inflation_crisis_active": float(expert_info["inflation_crisis_activation"]),
                "expert_vol_activation": float(expert_info["vol_activation"]),
                "hier_state": hier_info["state"],
                "hier_profile": hier_dynamic_info["profile_name"],
                "hier_bridge_weight": float(hier_dynamic_info["bridge_weight"]),
                "hier_switch_active": bool(hier_dynamic_info["switch_active"]),
                "hier_switch_reason": hier_dynamic_info["switch_reason"],
                "hier_switch_inflation_signal": float(hier_dynamic_info["inflation_signal"]),
                "hier_switch_stress_signal": float(hier_dynamic_info["stress_signal"]),
                "hier_switch_vol_signal": hier_dynamic_info["vol_signal"],
                "hier_switch_drawdown_signal": float(hier_dynamic_info["drawdown_signal"]),
                "hier_activation": float(hier_info["activation"]),
                "hier_stress_activation": float(hier_info["stress_activation"]),
                "hier_drawdown_activation": float(hier_info["drawdown_activation"]),
                "hier_vol_activation": float(hier_info["vol_activation"]),
                "hier_risk_cap": float(hier_info["risk_cap"]) if np.isfinite(float(hier_info["risk_cap"])) else np.nan,
                "hier_growth_cap": float(hier_info["growth_cap"]) if np.isfinite(float(hier_info["growth_cap"])) else np.nan,
                "hier_defensive_floor": float(hier_info["defensive_floor"]),
                "hier_cash_floor": float(hier_info["cash_floor"]),
                "hier_binding": bool(pre_policy_growth_target < pre_hier_growth_target - 1e-12 or hier_budget_info["binding"] > 0.0),
                "hier_risk_cap_binding": bool(hier_budget_info["risk_cap_binding"] > 0.0),
                "hier_growth_cap_binding": bool(hier_budget_info["growth_cap_binding"] > 0.0),
                "hier_defensive_floor_binding": bool(hier_budget_info["defensive_floor_binding"] > 0.0),
                "hier_cash_floor_binding": bool(hier_budget_info["cash_floor_binding"] > 0.0),
                "pre_hier_growth_target": float(pre_hier_growth_target),
                "policy_state": policy_info["state"],
                "policy_activation": float(policy_info["activation"]),
                "policy_loss_activation": float(policy_info["loss_activation"]),
                "policy_stress_activation": float(policy_info["stress_activation"]),
                "policy_consensus_activation": float(policy_info["consensus_activation"]),
                "policy_vol_activation": float(policy_info["vol_activation"]),
                "policy_risk_cap": float(policy_info["risk_cap"]) if np.isfinite(float(policy_info["risk_cap"])) else np.nan,
                "policy_cash_floor": float(policy_info["cash_floor"]),
                "policy_binding": bool(raw_growth_target < pre_policy_growth_target - 1e-12),
                "pre_policy_growth_target": float(pre_policy_growth_target),
                "growth_floor_activation": float(growth_floor_info["activation"]),
                "growth_floor_value": float(growth_floor_info["floor"]),
                "growth_floor_binding": bool(growth_floor_info["binding"] > 0.0),
                "growth_floor_signal": float(growth_floor_info["signal"]),
                "growth_floor_stress_penalty": float(growth_floor_info["stress_penalty"]),
                "growth_floor_drawdown_penalty": float(growth_floor_info["drawdown_penalty"]),
                "growth_floor_vol_penalty": float(growth_floor_info["vol_penalty"]),
                "pre_growth_floor_target": float(pre_growth_floor_target),
                "policy_rebalance_deadband": float(policy_info["rebalance_deadband"]) if policy_info["rebalance_deadband"] is not None else np.nan,
                "policy_rebalance_fraction": float(policy_info["rebalance_fraction"]) if policy_info["rebalance_fraction"] is not None else np.nan,
                "policy_soft_threshold_scale": float(policy_info["soft_threshold_scale"]),
                "policy_hard_threshold_scale": float(policy_info["hard_threshold_scale"]),
                "policy_soft_transition_fraction": float(policy_info["soft_transition_fraction"]) if policy_info["soft_transition_fraction"] is not None else np.nan,
                "policy_hard_transition_fraction": float(policy_info["hard_transition_fraction"]) if policy_info["hard_transition_fraction"] is not None else np.nan,
                "policy_reentry_transition_fraction": float(policy_info["reentry_transition_fraction"]) if policy_info["reentry_transition_fraction"] is not None else np.nan,
                "policy_reentry_fraction_scale": float(policy_info["reentry_fraction_scale"]),
                "raw_growth_target": float(raw_growth_target),
                "target_growth_budget": target_budget["growth_budget"],
                "target_defensive_budget": target_budget["defensive_budget"],
                "target_cash_budget": target_budget["cash_budget"],
                "realized_avg_growth_budget": avg_budget["growth_budget"],
                "realized_avg_defensive_budget": avg_budget["defensive_budget"],
                "realized_avg_cash_budget": avg_budget["cash_budget"],
                "end_growth_budget": end_budget["growth_budget"],
                "end_defensive_budget": end_budget["defensive_budget"],
                "end_cash_budget": end_budget["cash_budget"],
                "bull_tilt_activation": sleeve_info["bull_tilt_activation"],
                "crisis_def_activation": sleeve_info["crisis_def_activation"],
                "gross_exposure": float(realized_avg_weights.sum()),
                "bil_weight": float(realized_avg_weights.get(ctx.bil_col, 0.0)),
                "final_risky_budget": psa.risky_budget_of(realized_avg_weights, ctx.bil_col),
                "w6_mix": mix_info["w6_mix"],
                "mix_active": mix_info["mix_active"],
                "preferred_sleeve": mix_info["preferred_sleeve"],
                "r6_trailing": mix_info["r6_trailing"],
                "r7_trailing": mix_info["r7_trailing"],
                "mix_perf_diff": mix_info.get("perf_diff", np.nan),
                "mix_hysteresis_kept": mix_info.get("mix_hysteresis_kept", False),
                "mix_cost_gate_blocked": mix_info.get("mix_cost_gate_blocked", False),
                "mix_estimated_switch_cost": mix_info.get("mix_estimated_switch_cost", np.nan),
                "mix_cost_gate_value": mix_info.get("mix_cost_gate_value", np.nan),
                "mix_sign_consistency": mix_info.get("mix_sign_consistency", np.nan),
                "mix_effective_edge": mix_info.get("mix_effective_edge", np.nan),
                "mix_edge_cost_ratio": mix_info.get("mix_edge_cost_ratio", np.nan),
                "mix_similarity_penalty": mix_info.get("mix_similarity_penalty", np.nan),
                "rebalance_guard_active": bool(rebalance_info["guard_active"]),
                "rebalance_deadband_hold_share": float(rebalance_info["deadband_hold_share"]),
                "rebalance_blend_ratio": float(rebalance_info["blend_ratio"]),
                "rebalance_turnover_before": float(rebalance_info["turnover_before"]),
                "rebalance_turnover_after": float(rebalance_info["turnover_after"]),
                "rebalance_cap_active": bool(rebalance_info["cap_active"]),
                "r6_abs_trailing": float(brake_info["r6_abs_trailing"]),
                "r7_abs_trailing": float(brake_info["r7_abs_trailing"]),
                "rmt_signal_mass": float(brake_info["rmt_signal_mass"]),
                "rmt_first_share": float(brake_info["rmt_first_share"]),
                "rmt_effective_rank_ratio": float(brake_info["rmt_effective_rank_ratio"]),
                "soft_triggered": stop_info["soft_triggered"],
                "hard_triggered": stop_info["hard_triggered"],
                "reentered": stop_info["reentered"],
                "switch_count": stop_info["switch_count"],
                "stop_days": stop_info["stop_days"],
                "trigger_soft_date": stop_info["trigger_soft_date"],
                "trigger_hard_date": stop_info["trigger_hard_date"],
                "reentry_date": stop_info["reentry_date"],
                "soft_threshold": stop_info["soft_threshold"],
                "hard_threshold": stop_info["hard_threshold"],
                "cost_floor_soft_blocked": stop_info["cost_floor_soft_blocked"],
                "cost_floor_hard_blocked": stop_info["cost_floor_hard_blocked"],
                "max_switch_blocked": stop_info["max_switch_blocked"],
                "reentry_regime_blocked": stop_info["reentry_regime_blocked"],
                "rmt_reentry_blocked": stop_info.get("rmt_reentry_blocked", 0),
                "stop_rmt_crowding_signal": stop_info.get("rmt_crowding_signal", np.nan),
                "post_reentry_immune_active_days": stop_info["post_reentry_immune_active_days"],
                "reentry_fraction_applied": stop_info["reentry_fraction_applied"],
                "execution_budget_blocked": stop_info["execution_budget_blocked"],
                "execution_cooldown_blocked": stop_info["execution_cooldown_blocked"],
                "execution_no_trade_blocked": stop_info["execution_no_trade_blocked"],
                "execution_reentry_cost_blocked": stop_info["execution_reentry_cost_blocked"],
                "execution_cooldown_active_days": stop_info["execution_cooldown_active_days"],
                "execution_mean_scale": stop_info["execution_mean_scale"],
                "entry_turnover_cost": stop_info["entry_turnover_cost"],
                "intramonth_turnover_cost": stop_info["intramonth_turnover_cost"],
                "total_turnover_cost": stop_info["total_turnover_cost"],
                "monthly_return": month_ret,
            }
        )

    returns = pd.Series(month_returns, index=pd.DatetimeIndex(eval_months), name="return")
    weights_df = pd.DataFrame(weights_rows)
    diagnostics_df = pd.DataFrame(diagnostics_rows).set_index("date")
    return returns, weights_df, diagnostics_df


def add_reference_records(ctx, records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    family_records: Dict[str, List[Dict[str, Any]]] = {}
    ref_specs = [
        ("ref_fullstack_nonlev", "REF_FULLSTACK_NONLEV", REFERENCE_FULLSTACK, False),
        ("ref_unified_nonlev", "REF_UNIFIED_NONLEV", REFERENCE_UNIFIED, True),
    ]
    for family, label, cfg, use_s7 in ref_specs:
        returns, weights, diagnostics = psa.simulate_paper_safe_strategy(
            ctx,
            label=label,
            regime=ctx.pit_regime,
            borrow_spread_bps=0.0,
            mix_cfg=cfg["mix"],
            s7_cfg=cfg.get("s7") if use_s7 else None,
            s3_cfg=cfg["s3"],
            srb_cfg=cfg["srb"],
            s1_cfg=cfg["s1"],
            s2_cfg=cfg["s2"],
        )
        family_records[family] = [
            psa.add_record(
                records,
                psa.evaluate_returns(returns, label),
                family=family,
                variant_bucket="reference_nonlev",
                config=cfg,
                issue_ids=["s3_conviction_controller", "srb_regime_budget", "s1_official_vol_target", "s2_stateful_stoploss"] + (["s7_drawdown_controller"] if use_s7 else []),
                regime_source="pit",
                returns=returns,
                weights=weights,
                diagnostics=diagnostics,
            )
        ]
    return family_records


def run_overlay_v2_suite(
    ctx,
    grids: Dict[str, List[Dict[str, Any]]],
    top_k: int,
    records: List[Dict[str, Any]],
    trade_cost_bps: float,
) -> Dict[str, List[Dict[str, Any]]]:
    if ctx.pit_regime is None:
        raise RuntimeError("PIT regime is required for the non-leveraged V2 benchmark.")

    family_records = add_reference_records(ctx, records)

    single_specs = [
        ("mix_v2", "V2_STACK_MIX", {"mix_cfg": "mix_v2"}),
        ("sleeve_v2", "V2_STACK_SLEEVE", {"sleeve_cfg": "sleeve_v2"}),
        ("tilt_v2", "V2_STACK_TILT", {"tilt_cfg": "tilt_v2"}),
        ("srb_v2", "V2_STACK_SRB", {"srb_cfg": "srb_v2"}),
        ("s1_v2", "V2_STACK_S1", {"s1_cfg": "s1_v2"}),
        ("s3_v2", "V2_STACK_S3", {"s3_cfg": "s3_v2"}),
        ("s7_v2", "V2_STACK_S7", {"s7_cfg": "s7_v2"}),
        ("brake_v2", "V2_STACK_BRAKE", {"brake_cfg": "brake_v2"}),
        ("stop_v2", "V2_STACK_STOP", {"stop_cfg": "stop_v2"}),
    ]

    default_bundle = {
        "mix_cfg": REFERENCE_FULLSTACK["mix"],
        "sleeve_cfg": grids["sleeve_v2"][0],
        "tilt_cfg": grids["tilt_v2"][0],
        "srb_cfg": REFERENCE_FULLSTACK["srb"],
        "s1_cfg": REFERENCE_FULLSTACK["s1"],
        "s3_cfg": REFERENCE_FULLSTACK["s3"],
        "s7_cfg": None,
        "brake_cfg": None,
        "stop_cfg": grids["stop_v2"][0],
    }

    for family_name, label_prefix, key_map in single_specs:
        items: List[Dict[str, Any]] = []
        for cfg in grids[family_name]:
            kwargs = dict(default_bundle)
            for arg_name, grid_name in key_map.items():
                kwargs[arg_name] = cfg
            returns, weights, diagnostics = simulate_overlay_v2_strategy(
                ctx=ctx,
                label=label_prefix,
                regime=ctx.pit_regime,
                trade_cost_bps=trade_cost_bps,
                **kwargs,
            )
            extra_issue_ids: List[str] = []
            if family_name == "mix_v2" and float(cfg.get("cost_gate_scale", 0.0)) > 0.0:
                extra_issue_ids.append("cost_aware_sleeve_switching")
            if family_name == "stop_v2":
                if any(str(key).startswith("rmt_") for key in cfg):
                    extra_issue_ids.append("rmt_crowding_reentry")
                if any(key in cfg for key in ["monthly_turnover_budget", "cost_floor_scale", "switch_cooldown_days"]):
                    extra_issue_ids.append("execution_cost_control")
            if family_name == "brake_v2":
                extra_issue_ids.append("rmt_crowding_brake")
            items.append(
                psa.add_record(
                    records,
                    psa.evaluate_returns(returns, f"{label_prefix} {cfg}"),
                    family=family_name,
                    variant_bucket="nonleveraged_v2",
                    config=cfg,
                    issue_ids=(
                        ["s3_conviction_controller", "srb_regime_budget", "s1_official_vol_target", "s2_stateful_stoploss"]
                        + (["s7_drawdown_controller"] if family_name == "s7_v2" else [])
                        + extra_issue_ids
                    ),
                    regime_source="pit",
                    returns=returns,
                    weights=weights,
                    diagnostics=diagnostics,
                )
            )
        family_records[family_name] = items

    top_mix = select_top_records_v2(family_records["mix_v2"], top_k)
    top_sleeve = select_top_records_v2(family_records["sleeve_v2"], top_k)
    top_tilt = select_top_records_v2(family_records["tilt_v2"], top_k)
    top_srb = select_top_records_v2(family_records["srb_v2"], top_k)
    top_s1 = select_top_records_v2(family_records["s1_v2"], top_k)
    top_s3 = select_top_records_v2(family_records["s3_v2"], top_k)
    top_s7 = select_top_records_v2(family_records["s7_v2"], top_k)
    top_brake = select_top_records_v2(family_records["brake_v2"], top_k)
    top_stop = select_top_records_v2(family_records["stop_v2"], top_k)

    fullstack_items: List[Dict[str, Any]] = []
    for mix_rec in top_mix:
        for sleeve_rec in top_sleeve:
            for tilt_rec in top_tilt:
                for srb_rec in top_srb:
                    for s1_rec in top_s1:
                        for s3_rec in top_s3:
                            for brake_rec in top_brake:
                                for stop_rec in top_stop:
                                    cfg = {
                                        "mix": json.loads(mix_rec["config_json"]),
                                        "sleeve": json.loads(sleeve_rec["config_json"]),
                                        "tilt": json.loads(tilt_rec["config_json"]),
                                        "srb": json.loads(srb_rec["config_json"]),
                                        "s1": json.loads(s1_rec["config_json"]),
                                        "s3": json.loads(s3_rec["config_json"]),
                                        "brake": json.loads(brake_rec["config_json"]),
                                        "stop": json.loads(stop_rec["config_json"]),
                                    }
                                    returns, weights, diagnostics = simulate_overlay_v2_strategy(
                                        ctx=ctx,
                                        label="FULLSTACK_V2_NONLEV",
                                        regime=ctx.pit_regime,
                                        mix_cfg=cfg["mix"],
                                        sleeve_cfg=cfg["sleeve"],
                                        tilt_cfg=cfg["tilt"],
                                        srb_cfg=cfg["srb"],
                                        s1_cfg=cfg["s1"],
                                        s3_cfg=cfg["s3"],
                                        s7_cfg=None,
                                        brake_cfg=cfg["brake"],
                                        stop_cfg=cfg["stop"],
                                        trade_cost_bps=trade_cost_bps,
                                    )
                                    fullstack_items.append(
                                        psa.add_record(
                                            records,
                                            psa.evaluate_returns(returns, "FULLSTACK_V2_NONLEV PIT"),
                                            family="fullstack_v2_nonlev",
                                            variant_bucket="nonleveraged_v2",
                                            config=cfg,
                                            issue_ids=["s3_conviction_controller", "srb_regime_budget", "s1_official_vol_target", "s2_stateful_stoploss", "rmt_crowding_brake"],
                                            regime_source="pit",
                                            returns=returns,
                                            weights=weights,
                                            diagnostics=diagnostics,
                                        )
                                    )
    family_records["fullstack_v2_nonlev"] = fullstack_items

    unified_items: List[Dict[str, Any]] = []
    for mix_rec in top_mix:
        for sleeve_rec in top_sleeve:
            for tilt_rec in top_tilt:
                for srb_rec in top_srb:
                    for s1_rec in top_s1:
                        for s3_rec in top_s3:
                            for s7_rec in top_s7:
                                for brake_rec in top_brake:
                                    for stop_rec in top_stop:
                                        cfg = {
                                            "mix": json.loads(mix_rec["config_json"]),
                                            "sleeve": json.loads(sleeve_rec["config_json"]),
                                            "tilt": json.loads(tilt_rec["config_json"]),
                                            "srb": json.loads(srb_rec["config_json"]),
                                            "s1": json.loads(s1_rec["config_json"]),
                                            "s3": json.loads(s3_rec["config_json"]),
                                            "s7": json.loads(s7_rec["config_json"]),
                                            "brake": json.loads(brake_rec["config_json"]),
                                            "stop": json.loads(stop_rec["config_json"]),
                                        }
                                        returns, weights, diagnostics = simulate_overlay_v2_strategy(
                                            ctx=ctx,
                                            label="UNIFIED_V2_NONLEV",
                                            regime=ctx.pit_regime,
                                            mix_cfg=cfg["mix"],
                                            sleeve_cfg=cfg["sleeve"],
                                            tilt_cfg=cfg["tilt"],
                                            srb_cfg=cfg["srb"],
                                            s1_cfg=cfg["s1"],
                                            s3_cfg=cfg["s3"],
                                            s7_cfg=cfg["s7"],
                                            brake_cfg=cfg["brake"],
                                            stop_cfg=cfg["stop"],
                                            trade_cost_bps=trade_cost_bps,
                                        )
                                        unified_items.append(
                                            psa.add_record(
                                                records,
                                                psa.evaluate_returns(returns, "UNIFIED_V2_NONLEV PIT"),
                                                family="unified_v2_nonlev",
                                                variant_bucket="nonleveraged_v2",
                                                config=cfg,
                                                issue_ids=["s7_drawdown_controller", "s3_conviction_controller", "srb_regime_budget", "s1_official_vol_target", "s2_stateful_stoploss", "rmt_crowding_brake"],
                                                regime_source="pit",
                                                returns=returns,
                                                weights=weights,
                                                diagnostics=diagnostics,
                                            )
                                        )
    family_records["unified_v2_nonlev"] = unified_items
    return family_records


def neutralize_mix_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    lookback = int(cfg.get("lookback", 3))
    tie_tol = float(cfg.get("tie_tol", 0.0))
    return {
        "mode": "hard",
        "high_threshold": 2.0,
        "high_mix": 0.5,
        "base_mix": 0.5,
        "lookback": lookback,
        "tie_tol": tie_tol,
    }


def neutralize_s3_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {"mode": "hard", "threshold": 2.0, "high": 1.0, "low": 1.0}


def neutralize_s7_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "dd0": 1.0,
        "dd3": 1.0,
        "dd6": 1.0,
        "dd9": 1.0,
        "allow_leverage": False,
        "gross_cap": 1.0,
    }


def neutralize_srb_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_s1_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_stop_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_tilt_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_brake_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_rebalance_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_meta_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_allocator_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_expert_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_hier_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_policy_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def neutralize_growth_floor_cfg(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return None


def build_component_ablation(ctx, best_record: Dict[str, Any], trade_cost_bps: float) -> pd.DataFrame:
    config = resolve_overlay_config(best_record)
    if not config:
        return pd.DataFrame()

    base_kwargs = {
        "mix_cfg": config["mix"],
        "sleeve_cfg": config["sleeve"],
        "tilt_cfg": config.get("tilt"),
        "srb_cfg": config["srb"],
        "s1_cfg": config["s1"],
        "expert_cfg": config.get("expert"),
        "s3_cfg": config["s3"],
        "s7_cfg": config.get("s7"),
        "stop_cfg": config["stop"],
        "brake_cfg": config.get("brake"),
        "meta_cfg": config.get("meta"),
        "allocator_cfg": config.get("allocator"),
        "hier_cfg": config.get("hier"),
        "policy_cfg": config.get("policy"),
        "growth_floor_cfg": config.get("growth_floor"),
        "rebalance_cfg": config.get("rebalance"),
    }

    ablation_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("full", base_kwargs),
        ("no_mix", {**base_kwargs, "mix_cfg": neutralize_mix_cfg(config["mix"])}),
        ("no_s3", {**base_kwargs, "s3_cfg": neutralize_s3_cfg(config["s3"])}),
        ("no_srb", {**base_kwargs, "srb_cfg": neutralize_srb_cfg(config["srb"])}),
        ("no_s1", {**base_kwargs, "s1_cfg": neutralize_s1_cfg(config["s1"])}),
        ("no_stop", {**base_kwargs, "stop_cfg": neutralize_stop_cfg(config["stop"])}),
        ("no_tilt", {**base_kwargs, "tilt_cfg": neutralize_tilt_cfg(config.get("tilt", {}))}),
    ]
    if "s7" in config:
        ablation_specs.append(("no_s7", {**base_kwargs, "s7_cfg": neutralize_s7_cfg(config["s7"])}))
    if config.get("brake") is not None:
        ablation_specs.append(("no_brake", {**base_kwargs, "brake_cfg": neutralize_brake_cfg(config["brake"])}))
    if config.get("meta") is not None:
        ablation_specs.append(("no_meta", {**base_kwargs, "meta_cfg": neutralize_meta_cfg(config["meta"])}))
    if config.get("allocator") is not None:
        ablation_specs.append(("no_allocator", {**base_kwargs, "allocator_cfg": neutralize_allocator_cfg(config["allocator"])}))
    if config.get("expert") is not None:
        ablation_specs.append(("no_expert", {**base_kwargs, "expert_cfg": neutralize_expert_cfg(config["expert"])}))
    if config.get("hier") is not None:
        ablation_specs.append(("no_hier", {**base_kwargs, "hier_cfg": neutralize_hier_cfg(config["hier"])}))
    if config.get("policy") is not None:
        ablation_specs.append(("no_policy", {**base_kwargs, "policy_cfg": neutralize_policy_cfg(config["policy"])}))
    if config.get("growth_floor") is not None:
        ablation_specs.append(("no_growth_floor", {**base_kwargs, "growth_floor_cfg": neutralize_growth_floor_cfg(config["growth_floor"])}))
    if config.get("rebalance") is not None:
        ablation_specs.append(("no_rebalance", {**base_kwargs, "rebalance_cfg": neutralize_rebalance_cfg(config["rebalance"])}))

    rows: List[Dict[str, Any]] = []
    for ablation_name, kwargs in ablation_specs:
        returns, _, diagnostics = simulate_overlay_v2_strategy(
            ctx=ctx,
            label=f"{best_record['label']} | {ablation_name}",
            regime=ctx.pit_regime,
            trade_cost_bps=trade_cost_bps,
            **kwargs,
        )
        metrics = psa.evaluate_returns(returns, ablation_name)
        rows.append(
            {
                "ablation": ablation_name,
                "sharpe": metrics["sharpe"],
                "return": metrics["return"],
                "mdd": metrics["mdd"],
                "triple": metrics["triple"],
                "mean_monthly_return": float(returns.mean()),
                "soft_trigger_rate": float(diagnostics["soft_triggered"].mean()) if "soft_triggered" in diagnostics else np.nan,
                "hard_trigger_rate": float(diagnostics["hard_triggered"].mean()) if "hard_triggered" in diagnostics else np.nan,
                "saturation_rate": float((diagnostics["raw_growth_target"] >= (1.0 - diagnostics["target_cash_budget"] - 1e-9)).mean())
                if "raw_growth_target" in diagnostics and "target_cash_budget" in diagnostics
                else np.nan,
            }
        )

    ablation_df = pd.DataFrame(rows)
    if ablation_df.empty:
        return ablation_df
    full_row = ablation_df.loc[ablation_df["ablation"] == "full"].iloc[0]
    ablation_df["delta_sharpe_vs_full"] = ablation_df["sharpe"] - float(full_row["sharpe"])
    ablation_df["delta_return_vs_full"] = ablation_df["return"] - float(full_row["return"])
    ablation_df["delta_mdd_vs_full"] = ablation_df["mdd"] - float(full_row["mdd"])
    return ablation_df


def build_trade_cost_sensitivity(
    ctx,
    best_record: Dict[str, Any],
    cost_grid: Sequence[float] = (0.0, 5.0, 10.0, 20.0),
) -> pd.DataFrame:
    config = resolve_overlay_config(best_record)
    if not config:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for cost_bps in cost_grid:
        returns, _, _ = simulate_overlay_v2_strategy(
            ctx=ctx,
            label=f"{best_record['label']} | {cost_bps:.1f}bps",
            regime=ctx.pit_regime,
            mix_cfg=config["mix"],
            sleeve_cfg=config["sleeve"],
            tilt_cfg=config.get("tilt"),
            srb_cfg=config.get("srb"),
            s1_cfg=config.get("s1"),
            expert_cfg=config.get("expert"),
            s3_cfg=config.get("s3"),
            s7_cfg=config.get("s7"),
            stop_cfg=config.get("stop"),
            brake_cfg=config.get("brake"),
            meta_cfg=config.get("meta"),
            allocator_cfg=config.get("allocator"),
            hier_cfg=config.get("hier"),
            policy_cfg=config.get("policy"),
            growth_floor_cfg=config.get("growth_floor"),
            rebalance_cfg=config.get("rebalance"),
            trade_cost_bps=float(cost_bps),
        )
        metrics = psa.evaluate_returns(returns, f"{cost_bps:.1f}bps")
        rows.append(
            {
                "trade_cost_bps": float(cost_bps),
                "sharpe": metrics["sharpe"],
                "return": metrics["return"],
                "mdd": metrics["mdd"],
                "triple": metrics["triple"],
            }
        )
    return pd.DataFrame(rows)


def build_layer_activity_summary(best_record: Dict[str, Any]) -> pd.DataFrame:
    diagnostics = best_record.get("diagnostics_obj")
    if not isinstance(diagnostics, pd.DataFrame) or diagnostics.empty:
        return pd.DataFrame()

    config = resolve_overlay_config(best_record)
    s1_cfg = config.get("s1", {})
    vt_upper_cap = float(s1_cfg.get("max_leverage", np.nan)) if s1_cfg else np.nan
    rows = [
        {"metric": "mix_active_rate", "value": float(diagnostics["mix_active"].mean()) if "mix_active" in diagnostics else np.nan},
        {"metric": "s3_high_rate", "value": float((diagnostics["s3_factor"] > 1.0 + 1e-9).mean()) if "s3_factor" in diagnostics else np.nan},
        {"metric": "s7_derisk_rate", "value": float((diagnostics["s7_factor"] < 1.0 - 1e-9).mean()) if "s7_factor" in diagnostics else np.nan},
        {"metric": "srb_riskoff_rate", "value": float((diagnostics["srb_factor"] < 1.0 - 1e-9).mean()) if "srb_factor" in diagnostics else np.nan},
        {"metric": "brake_active_rate", "value": float((diagnostics["brake_factor"] < 1.0 - 1e-9).mean()) if "brake_factor" in diagnostics else np.nan},
        {"metric": "avg_brake_factor", "value": float(diagnostics["brake_factor"].mean()) if "brake_factor" in diagnostics else np.nan},
        {"metric": "allocator_binding_rate", "value": float(diagnostics["allocator_binding"].mean()) if "allocator_binding" in diagnostics else np.nan},
        {"metric": "avg_allocator_budget_cap", "value": float(diagnostics["allocator_budget_cap"].mean()) if "allocator_budget_cap" in diagnostics else np.nan},
        {"metric": "avg_allocator_activation", "value": float(diagnostics["allocator_activation"].mean()) if "allocator_activation" in diagnostics else np.nan},
        {"metric": "expert_active_rate", "value": float((diagnostics["expert_dominant"] != "base").mean()) if "expert_dominant" in diagnostics else np.nan},
        {"metric": "avg_expert_activation", "value": float(diagnostics["expert_activation"].mean()) if "expert_activation" in diagnostics else np.nan},
        {"metric": "expert_inflation_rate", "value": float((diagnostics["expert_dominant"] == "inflation").mean()) if "expert_dominant" in diagnostics else np.nan},
        {"metric": "expert_crisis_rate", "value": float((diagnostics["expert_dominant"] == "crisis").mean()) if "expert_dominant" in diagnostics else np.nan},
        {"metric": "expert_recovery_rate", "value": float((diagnostics["expert_dominant"] == "recovery").mean()) if "expert_dominant" in diagnostics else np.nan},
        {"metric": "expert_inflation_crisis_rate", "value": float(diagnostics["expert_inflation_crisis_active"].mean()) if "expert_inflation_crisis_active" in diagnostics else np.nan},
        {"metric": "hier_caution_rate", "value": float((diagnostics["hier_state"] == "caution").mean()) if "hier_state" in diagnostics else np.nan},
        {"metric": "hier_defense_rate", "value": float((diagnostics["hier_state"] == "defense").mean()) if "hier_state" in diagnostics else np.nan},
        {"metric": "hier_stress_profile_rate", "value": float((diagnostics["hier_profile"] == "stress").mean()) if "hier_profile" in diagnostics else np.nan},
        {"metric": "hier_switch_active_rate", "value": float(diagnostics["hier_switch_active"].mean()) if "hier_switch_active" in diagnostics else np.nan},
        {"metric": "avg_hier_bridge_weight", "value": float(diagnostics["hier_bridge_weight"].mean()) if "hier_bridge_weight" in diagnostics else np.nan},
        {"metric": "avg_hier_activation", "value": float(diagnostics["hier_activation"].mean()) if "hier_activation" in diagnostics else np.nan},
        {"metric": "avg_hier_risk_cap", "value": float(diagnostics["hier_risk_cap"].dropna().mean()) if "hier_risk_cap" in diagnostics else np.nan},
        {"metric": "avg_hier_growth_cap", "value": float(diagnostics["hier_growth_cap"].dropna().mean()) if "hier_growth_cap" in diagnostics else np.nan},
        {"metric": "avg_hier_cash_floor", "value": float(diagnostics["hier_cash_floor"].mean()) if "hier_cash_floor" in diagnostics else np.nan},
        {"metric": "policy_caution_rate", "value": float((diagnostics["policy_state"] == "caution").mean()) if "policy_state" in diagnostics else np.nan},
        {"metric": "policy_defense_rate", "value": float((diagnostics["policy_state"] == "defense").mean()) if "policy_state" in diagnostics else np.nan},
        {"metric": "avg_policy_activation", "value": float(diagnostics["policy_activation"].mean()) if "policy_activation" in diagnostics else np.nan},
        {"metric": "avg_policy_risk_cap", "value": float(diagnostics["policy_risk_cap"].dropna().mean()) if "policy_risk_cap" in diagnostics else np.nan},
        {"metric": "avg_policy_cash_floor", "value": float(diagnostics["policy_cash_floor"].mean()) if "policy_cash_floor" in diagnostics else np.nan},
        {"metric": "growth_floor_active_rate", "value": float((diagnostics["growth_floor_activation"] > 0.0).mean()) if "growth_floor_activation" in diagnostics else np.nan},
        {"metric": "growth_floor_binding_rate", "value": float(diagnostics["growth_floor_binding"].mean()) if "growth_floor_binding" in diagnostics else np.nan},
        {"metric": "avg_growth_floor_value", "value": float(diagnostics["growth_floor_value"].mean()) if "growth_floor_value" in diagnostics else np.nan},
        {"metric": "mix_hysteresis_rate", "value": float(diagnostics["mix_hysteresis_kept"].mean()) if "mix_hysteresis_kept" in diagnostics else np.nan},
        {"metric": "rebalance_guard_active_rate", "value": float(diagnostics["rebalance_guard_active"].mean()) if "rebalance_guard_active" in diagnostics else np.nan},
        {"metric": "rebalance_cap_active_rate", "value": float(diagnostics["rebalance_cap_active"].mean()) if "rebalance_cap_active" in diagnostics else np.nan},
        {"metric": "avg_rebalance_turnover_before", "value": float(diagnostics["rebalance_turnover_before"].mean()) if "rebalance_turnover_before" in diagnostics else np.nan},
        {"metric": "avg_rebalance_turnover_after", "value": float(diagnostics["rebalance_turnover_after"].mean()) if "rebalance_turnover_after" in diagnostics else np.nan},
        {"metric": "vt_expansion_rate", "value": float((diagnostics["vt_scalar"] > 1.0 + 1e-9).mean()) if "vt_scalar" in diagnostics else np.nan},
        {"metric": "vt_contraction_rate", "value": float((diagnostics["vt_scalar"] < 1.0 - 1e-9).mean()) if "vt_scalar" in diagnostics else np.nan},
        {
            "metric": "vt_scalar_upper_clip_rate",
            "value": float((diagnostics["vt_scalar"] >= vt_upper_cap - 1e-9).mean())
            if "vt_scalar" in diagnostics and np.isfinite(vt_upper_cap)
            else np.nan,
        },
        {
            "metric": "allocator_risk_budget_clip_rate",
            "value": float((diagnostics["raw_growth_target"] > (1.0 - diagnostics["target_cash_budget"] + 1e-9)).mean())
            if "raw_growth_target" in diagnostics and "target_cash_budget" in diagnostics
            else np.nan,
        },
        {"metric": "soft_trigger_rate", "value": float(diagnostics["soft_triggered"].mean()) if "soft_triggered" in diagnostics else np.nan},
        {"metric": "hard_trigger_rate", "value": float(diagnostics["hard_triggered"].mean()) if "hard_triggered" in diagnostics else np.nan},
        {"metric": "reentry_rate", "value": float(diagnostics["reentered"].mean()) if "reentered" in diagnostics else np.nan},
        {"metric": "avg_stop_days_when_triggered", "value": float(diagnostics.loc[diagnostics["soft_triggered"] | diagnostics["hard_triggered"], "stop_days"].mean()) if {"soft_triggered", "hard_triggered", "stop_days"} <= set(diagnostics.columns) and (diagnostics["soft_triggered"] | diagnostics["hard_triggered"]).any() else 0.0},
        {"metric": "avg_entry_turnover_cost", "value": float(diagnostics["entry_turnover_cost"].mean()) if "entry_turnover_cost" in diagnostics else np.nan},
        {"metric": "avg_intramonth_turnover_cost", "value": float(diagnostics["intramonth_turnover_cost"].mean()) if "intramonth_turnover_cost" in diagnostics else np.nan},
        {"metric": "avg_total_turnover_cost", "value": float(diagnostics["total_turnover_cost"].mean()) if "total_turnover_cost" in diagnostics else np.nan},
        {"metric": "avg_execution_cooldown_blocks", "value": float(diagnostics["execution_cooldown_blocked"].mean()) if "execution_cooldown_blocked" in diagnostics else np.nan},
        {"metric": "avg_execution_no_trade_blocks", "value": float(diagnostics["execution_no_trade_blocked"].mean()) if "execution_no_trade_blocked" in diagnostics else np.nan},
        {"metric": "avg_execution_reentry_cost_blocks", "value": float(diagnostics["execution_reentry_cost_blocked"].mean()) if "execution_reentry_cost_blocked" in diagnostics else np.nan},
        {"metric": "avg_execution_cooldown_active_days", "value": float(diagnostics["execution_cooldown_active_days"].mean()) if "execution_cooldown_active_days" in diagnostics else np.nan},
    ]
    return pd.DataFrame(rows)


def maybe_write_excel(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        return
    try:
        frame.to_excel(path, index=False)
    except Exception:
        return


def write_audit_report(
    out_dir: Path,
    best_record: Dict[str, Any],
    layer_activity_df: pd.DataFrame,
    component_ablation_df: pd.DataFrame,
    trade_cost_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    significance_df: pd.DataFrame,
    subperiod_df: pd.DataFrame,
    search_methodology: Dict[str, Any],
    trade_cost_bps: float,
    bootstrap_samples: int,
    bootstrap_block_size: int,
) -> None:
    lines = [
        "# Non-Leveraged V2 Audit Summary",
        "",
        f"- Label: {best_record['label']}",
        f"- Sharpe: {best_record['sharpe']:.3f}",
        f"- Annual Return: {best_record['return']:.2%}",
        f"- MDD: {best_record['mdd']:.2%}",
        f"- Normalized minimum target margin: {best_record.get('target_min_margin', np.nan):.3f}",
        f"- Robust selection score: {best_record.get('robust_selection_score', np.nan):.3f}",
        f"- Trade Cost Assumption: {trade_cost_bps:.2f} bps per turnover event",
        "- PIT warm-up policy: pre-start regime rows are left blank in the PIT file and neutralized downstream; no future backfill is used.",
        "- Weight semantics: `weights.csv` stores realized average executed monthly weights, not pre-stop target weights.",
        "",
        "## Search Methodology",
        "",
        f"- Search style: {search_methodology['search_style']}",
        f"- Selection rule: {search_methodology['selection_rule']}",
        f"- Stage-1 single-family evaluations: {search_methodology['single_stage_evaluations']}",
        f"- Stage-2 full-stack evaluations: {search_methodology['fullstack_combo_evaluations']}",
        f"- Stage-2 unified evaluations: {search_methodology['unified_combo_evaluations']}",
        f"- Total audited evaluations: {search_methodology['total_evaluations']}",
        f"- Interpretation guardrail: {search_methodology['interpretation_guardrail']}",
        "",
    ]
    if not layer_activity_df.empty:
        lines.extend(["## Layer Activity", ""])
        for _, row in layer_activity_df.iterrows():
            if pd.notna(row["value"]):
                lines.append(f"- {row['metric']}: {row['value']:.6f}")
        lines.append("")
        lines.append("- Interpretation note: `vt_scalar_upper_clip_rate` counts saturation of the pre-allocation vol-target scalar. It is not a direct count of realized gross-cap binding after non-leveraged clipping.")
        lines.append("")
    if not component_ablation_df.empty:
        lines.extend(["## Leave-One-Layer-Out Ablation", ""])
        for _, row in component_ablation_df.iterrows():
            lines.append(
                f"- {row['ablation']}: Sharpe {row['sharpe']:.3f}, Return {row['return']:.2%}, "
                f"MDD {row['mdd']:.2%}, dRet {row['delta_return_vs_full']:+.2%}, "
                f"dSharpe {row['delta_sharpe_vs_full']:+.3f}"
            )
        lines.append("")
    if not trade_cost_df.empty:
        lines.extend(["## Trade Cost Sensitivity", ""])
        for _, row in trade_cost_df.iterrows():
            lines.append(
                f"- {row['trade_cost_bps']:.1f} bps: Sharpe {row['sharpe']:.3f}, "
                f"Return {row['return']:.2%}, MDD {row['mdd']:.2%}, Triple={bool(row['triple'])}"
            )
        lines.append("")
    if not bootstrap_df.empty:
        lines.extend(["## Bootstrap Validation", ""])
        lines.append(f"- Method: circular block bootstrap, {bootstrap_samples} samples, block size {bootstrap_block_size} months.")
        metric_order = ["sharpe", "annual_return", "mdd", "annual_vol", "positive_month_rate", "triple_success_rate"]
        metric_formats = {
            "sharpe": ".3f",
            "annual_return": ".2%",
            "mdd": ".2%",
            "annual_vol": ".2%",
            "positive_month_rate": ".2%",
            "triple_success_rate": ".2%",
        }
        for metric in metric_order:
            row = bootstrap_df.loc[bootstrap_df["metric"] == metric]
            if row.empty:
                continue
            row0 = row.iloc[0]
            fmt = metric_formats.get(metric, ".6f")
            lines.append(
                f"- {metric}: sample={row0['sample_value']:{fmt}}, "
                f"95% CI [{row0['ci_lower_95']:{fmt}}, {row0['ci_upper_95']:{fmt}}]"
            )
        lines.append("")
    if not significance_df.empty:
        lines.extend(["## Pairwise Significance", ""])
        lines.append("- These p-values are descriptive pairwise checks against the fixed references. They do not correct for the staged model-selection process.")
        for _, row in significance_df.iterrows():
            lines.append(
                f"- vs {row['benchmark_family']}: dRet {row['sample_delta_return']:+.2%} "
                f"(95% CI [{row['delta_return_ci_lower_95']:+.2%}, {row['delta_return_ci_upper_95']:+.2%}], "
                f"p<=0 {row['p_delta_return_le_zero']:.3f}), "
                f"dSharpe {row['sample_delta_sharpe']:+.3f} "
                f"(95% CI [{row['delta_sharpe_ci_lower_95']:+.3f}, {row['delta_sharpe_ci_upper_95']:+.3f}], "
                f"p<=0 {row['p_delta_sharpe_le_zero']:.3f}), "
                f"dMDD {row['sample_delta_mdd']:+.2%}"
            )
        lines.append("")
    if not subperiod_df.empty:
        lines.extend(["## Subperiod Stability", ""])
        best_rows = subperiod_df.loc[subperiod_df["model_role"] == "best_model"]
        for _, row in best_rows.iterrows():
            lines.append(
                f"- {row['period']} ({row['start']} to {row['end']}, {int(row['months'])} months): "
                f"Sharpe {row['sharpe']:.3f}, Return {row['return']:.2%}, MDD {row['mdd']:.2%}, Triple={bool(row['triple'])}"
            )
        lines.append("- Full reference comparison by subperiod is saved in `best_model_subperiod_analysis.csv`.")
        lines.append("")
    (out_dir / "audit_summary.md").write_text("\n".join(lines), encoding="utf-8")


def finalize_overlay_v2_outputs(
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    save_top: int,
    top_k: int,
    ctx,
    trade_cost_bps: float,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_block_size: int = DEFAULT_BOOTSTRAP_BLOCK_SIZE,
) -> None:
    for record in records:
        record.setdefault("trade_cost_bps", float(trade_cost_bps))
        record.setdefault("weights_semantics", "realized_average_executed_weights")
        record.setdefault("pit_warmup_policy", "pre_start_neutral_no_backfill")
        resolved_config = resolve_overlay_config(record)
        if resolved_config:
            record.setdefault("resolved_config_json", psa.stringify_config(resolved_config))

    all_df = safe_frame_v2(records)
    family_df = family_best_summary_v2(records)
    all_df.to_csv(out_dir / "all_experiments.csv", index=False)
    all_df.to_csv(out_dir / "leaderboard.csv", index=False)
    family_df.to_csv(out_dir / "family_summary.csv", index=False)
    maybe_write_excel(all_df.head(500), out_dir / "leaderboard_top500.xlsx")
    maybe_write_excel(family_df, out_dir / "family_summary.xlsx")

    search_methodology = build_search_methodology(records, top_k)
    with open(out_dir / "search_methodology.json", "w", encoding="utf-8") as handle:
        json.dump(search_methodology, handle, ensure_ascii=False, indent=2, default=psa._json_default)

    archive_upstream_snapshot(out_dir)

    if UPSTREAM_PIT_MANIFEST.exists():
        shutil.copy2(UPSTREAM_PIT_MANIFEST, out_dir / "upstream_pit_manifest.json")

    selected = {
        family: [strip_runtime_fields(record) for record in select_top_records_v2(items, top_k)]
        for family, items in {
            family: [record for record in records if record["family"] == family]
            for family in sorted({record["family"] for record in records})
        }.items()
    }
    with open(out_dir / "selected_top_configs.json", "w", encoding="utf-8") as handle:
        json.dump(selected, handle, ensure_ascii=False, indent=2, default=psa._json_default)

    best = select_top_records_v2(records, 1)
    if best:
        best_record = best[0]
        with open(out_dir / "best_overlay_v2_nonlev.json", "w", encoding="utf-8") as handle:
            json.dump(strip_runtime_fields(best_record), handle, ensure_ascii=False, indent=2, default=psa._json_default)

        layer_activity_df = build_layer_activity_summary(best_record)
        layer_activity_df.to_csv(out_dir / "best_model_layer_activity.csv", index=False)
        maybe_write_excel(layer_activity_df, out_dir / "best_model_layer_activity.xlsx")

        component_ablation_df = build_component_ablation(ctx, best_record, trade_cost_bps)
        component_ablation_df.to_csv(out_dir / "best_model_component_ablation.csv", index=False)
        maybe_write_excel(component_ablation_df, out_dir / "best_model_component_ablation.xlsx")

        trade_cost_df = build_trade_cost_sensitivity(ctx, best_record)
        trade_cost_df.to_csv(out_dir / "best_model_trade_cost_sensitivity.csv", index=False)
        maybe_write_excel(trade_cost_df, out_dir / "best_model_trade_cost_sensitivity.xlsx")

        bootstrap_df = build_bootstrap_metric_summary(best_record, bootstrap_samples, bootstrap_block_size)
        bootstrap_df.to_csv(out_dir / "best_model_bootstrap_metrics.csv", index=False)
        maybe_write_excel(bootstrap_df, out_dir / "best_model_bootstrap_metrics.xlsx")

        significance_df = build_pairwise_significance_summary(best_record, records, bootstrap_samples, bootstrap_block_size)
        significance_df.to_csv(out_dir / "best_model_significance_vs_references.csv", index=False)
        maybe_write_excel(significance_df, out_dir / "best_model_significance_vs_references.xlsx")

        subperiod_df = build_subperiod_summary(best_record, records)
        subperiod_df.to_csv(out_dir / "best_model_subperiod_analysis.csv", index=False)
        maybe_write_excel(subperiod_df, out_dir / "best_model_subperiod_analysis.xlsx")

        write_audit_report(
            out_dir,
            best_record,
            layer_activity_df,
            component_ablation_df,
            trade_cost_df,
            bootstrap_df,
            significance_df,
            subperiod_df,
            search_methodology,
            trade_cost_bps,
            bootstrap_samples,
            bootstrap_block_size,
        )

    psa.save_top_traces(out_dir, select_top_records_v2(records, save_top), save_top)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 18 non-leveraged Overlay V2 benchmark")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--refresh-regime", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--save-top", type=int, default=24)
    parser.add_argument("--trade-cost-bps", type=float, default=0.0)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-block-size", type=int, default=DEFAULT_BOOTSTRAP_BLOCK_SIZE)
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Phase 18 non-leveraged Overlay V2 benchmark")
    print("=" * 88)
    print(f"[INFO] Output directory: {args.out_dir}")
    print(f"[INFO] Mode: {'quick' if args.quick else 'full'}")
    print(f"[INFO] Trade cost (bps): {args.trade_cost_bps:.2f}")
    print(f"[INFO] Bootstrap samples: {args.bootstrap_samples} | block size: {args.bootstrap_block_size}")
    if args.daily_returns_path is not None:
        psa.DAILY_RETURNS_CACHE_PATH = args.daily_returns_path.resolve()
        print(f"[INFO] Daily returns cache: {psa.DAILY_RETURNS_CACHE_PATH}")

    ctx = psa.build_context(args.out_dir, args.refresh_data, args.refresh_regime)
    print(f"[INFO] Months: {len(ctx.month_ends)} | Assets: {ctx.assets}")
    print(f"[INFO] PIT regime available: {ctx.pit_regime is not None}")

    grids = quick_grids() if args.quick else full_grids()
    records: List[Dict[str, Any]] = []
    family_records = run_overlay_v2_suite(ctx, grids, args.top_k, records, args.trade_cost_bps)

    finalize_overlay_v2_outputs(
        args.out_dir,
        records,
        args.save_top,
        args.top_k,
        ctx,
        args.trade_cost_bps,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_block_size=args.bootstrap_block_size,
    )
    best = select_top_records_v2(records, 1)
    if best:
        print(
            f"[INFO] Best result: {best[0]['label']} | "
            f"Sh={best[0]['sharpe']:.3f} Ret={best[0]['return']:.2%} MDD={best[0]['mdd']:.2%}"
        )
    print(f"[INFO] Saved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
