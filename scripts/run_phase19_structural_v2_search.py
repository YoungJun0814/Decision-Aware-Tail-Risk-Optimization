"""
Phase 19 structural V2 search.

This runner is intentionally narrower than the broad Phase 18 grid. It starts
from a known full Overlay V2 configuration and tests structural hypotheses:

1. SRB removal or softening, because the Phase 19 ablation showed SRB was
   hurting the current best model.
2. Inflation/stress specialist routing, because the 2022-2023 subperiod was
   the weakest part of the otherwise triple-target result.
3. Mild drawdown gating, only when it preserves the non-leveraged semantics.
4. Cash-gated policy/hierarchical allocators, because fresh-upstream validation
   showed the remaining failure mode is an MDD breach during multi-asset stress,
   not insufficient Sharpe.

The selection rule is stricter than the base benchmark: candidates are ranked
by full-sample triple, 20 bps triple, inflation-tightening Sharpe, and then
normalized target headroom.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED_RESULT = ROOT / "results_runpod" / "phase19_structural_rmt_costaware_quick_runpod_v2" / "best_overlay_v2_nonlev.json"
DEFAULT_UPSTREAM_DIR = ROOT / "results_runpod" / "phase17" / "step1"
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase19_structural_v2_search"
INFLATION_START = pd.Timestamp("2022-01-31")
INFLATION_END = pd.Timestamp("2023-12-31")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 19 structural V2 candidate search.")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed-result", type=Path, default=DEFAULT_SEED_RESULT)
    parser.add_argument("--trade-cost-bps", type=float, default=10.0)
    parser.add_argument("--cost-stress-bps", type=float, default=20.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-block-size", type=int, default=6)
    parser.add_argument("--save-top", type=int, default=24)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--refresh-regime", action="store_true")
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    return parser.parse_args()


def load_benchmark(upstream_dir: Path):
    os.environ["PHASE17_STEP1_DIR"] = str(upstream_dir.resolve())
    path = ROOT / "scripts" / "run_phase18_nonleveraged_v2_benchmark.py"
    spec = importlib.util.spec_from_file_location("phase18_v2_benchmark_for_phase19", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load benchmark module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase18_v2_benchmark_for_phase19"] = module
    spec.loader.exec_module(module)
    return module


def clone_config(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if config is None:
        return None
    return json.loads(json.dumps(config, ensure_ascii=False))


def load_seed_config(path: Path, mod) -> Dict[str, Any]:
    if not path.exists():
        return mod.base_overlay_config()
    payload = json.loads(path.read_text(encoding="utf-8"))
    config_json = payload.get("resolved_config_json") or payload.get("config_json")
    if not config_json:
        return mod.base_overlay_config()
    config = json.loads(config_json)
    fallback = mod.base_overlay_config()
    for key, value in fallback.items():
        config.setdefault(key, clone_config(value))
    return config


def with_updates(base: Dict[str, Any], **updates: Any) -> Dict[str, Any]:
    cfg = clone_config(base) or {}
    for key, value in updates.items():
        cfg[key] = clone_config(value)
    return cfg


def deep_merge(base: Dict[str, Any], key: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = clone_config(base) or {}
    current = clone_config(cfg.get(key)) or {}
    current.update(clone_config(updates) or {})
    cfg[key] = current
    return cfg


def candidate_configs(seed: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any], List[str]]]:
    soft_srb_1 = {"bull_mult": 1.05, "crisis_mult": 0.75, "correction_alpha": 0.20}
    soft_srb_2 = {"bull_mult": 1.10, "crisis_mult": 0.65, "correction_alpha": 0.30}
    crisis_only_srb = {"bull_mult": 1.00, "crisis_mult": 0.60, "correction_alpha": 0.00}
    flat_srb = {"bull_mult": 1.00, "crisis_mult": 1.00, "correction_alpha": 0.00}
    inflation_expert = {
        "lookback": 4,
        "loss_floor": 0.025,
        "stress_floor": 0.28,
        "stress_cap": 0.62,
        "inflation_floor": 0.18,
        "inflation_cap": 0.62,
        "crisis_floor": 0.16,
        "crisis_cap": 0.58,
        "recovery_floor": 0.20,
        "recovery_cap": 0.55,
        "vol_trigger": 1.00,
        "vol_cap": 1.35,
        "trend_boost": 0.06,
        "inflation_boost": 0.70,
        "crisis_boost": 0.48,
        "recovery_boost": 0.14,
        "damp_scale": 0.28,
    }
    inflation_crisis_expert = {
        **inflation_expert,
        "inflation_crisis_switch": 0.55,
        "inflation_crisis_boost": 0.78,
        "inflation_crisis_damp_scale": 0.34,
    }
    mild_s7 = {"dd0": 1.03, "dd3": 1.00, "dd6": 0.88, "dd9": 0.72, "allow_leverage": False, "gross_cap": 1.0}
    calm_s1 = {
        **(clone_config(seed.get("s1")) or {}),
        "bull_scale": 1.20,
        "crisis_scale": 0.70,
        "correction_alpha": 0.45,
        "max_leverage": 1.60,
        "allow_leverage": False,
        "gross_cap": 1.0,
    }
    policy_soft_cash = {
        "lookback": 3,
        "loss_floor": 0.025,
        "stress_floor": 0.15,
        "stress_cap": 0.55,
        "similarity_floor": 0.0,
        "similarity_cap": 0.95,
        "vol_trigger": 0.90,
        "vol_cap": 1.30,
        "caution_threshold": 0.08,
        "defense_threshold": 0.18,
        "caution_risk_cap": 0.86,
        "caution_cash_floor": 0.08,
        "defense_risk_cap": 0.72,
        "defense_cash_floor": 0.18,
        "caution_deadband": 0.0,
        "defense_deadband": 0.0,
        "caution_rebalance_fraction": 1.0,
        "defense_rebalance_fraction": 1.0,
        "caution_soft_threshold_scale": 0.95,
        "caution_hard_threshold_scale": 0.95,
        "defense_soft_threshold_scale": 0.85,
        "defense_hard_threshold_scale": 0.90,
        "defense_reentry_fraction_scale": 0.85,
    }
    policy_balanced_cash = {
        **policy_soft_cash,
        "lookback": 2,
        "loss_floor": 0.020,
        "stress_floor": 0.10,
        "stress_cap": 0.45,
        "caution_threshold": 0.05,
        "defense_threshold": 0.12,
        "caution_risk_cap": 0.82,
        "caution_cash_floor": 0.10,
        "defense_risk_cap": 0.65,
        "defense_cash_floor": 0.25,
        "defense_soft_threshold_scale": 0.80,
        "defense_hard_threshold_scale": 0.85,
        "defense_reentry_fraction_scale": 0.75,
    }
    policy_strict_cash = {
        **policy_balanced_cash,
        "lookback": 1,
        "loss_floor": 0.016,
        "stress_floor": 0.05,
        "stress_cap": 0.35,
        "caution_threshold": 0.03,
        "defense_threshold": 0.08,
        "caution_risk_cap": 0.76,
        "caution_cash_floor": 0.14,
        "defense_risk_cap": 0.58,
        "defense_cash_floor": 0.32,
        "defense_soft_threshold_scale": 0.75,
        "defense_hard_threshold_scale": 0.80,
        "defense_reentry_fraction_scale": 0.65,
    }
    hier_balanced_cash = {
        "stress_floor": 0.10,
        "stress_cap": 0.50,
        "drawdown_floor": 0.030,
        "drawdown_cap": 0.070,
        "vol_trigger": 0.90,
        "vol_cap": 1.25,
        "caution_threshold": 0.15,
        "defense_threshold": 0.35,
        "caution_risk_cap": 0.84,
        "caution_growth_cap": 0.54,
        "caution_defensive_floor": 0.25,
        "caution_cash_floor": 0.09,
        "defense_risk_cap": 0.65,
        "defense_growth_cap": 0.36,
        "defense_defensive_floor": 0.30,
        "defense_cash_floor": 0.25,
    }
    hier_strict_cash = {
        **hier_balanced_cash,
        "stress_floor": 0.05,
        "stress_cap": 0.40,
        "drawdown_floor": 0.025,
        "drawdown_cap": 0.060,
        "caution_threshold": 0.10,
        "defense_threshold": 0.25,
        "caution_risk_cap": 0.78,
        "caution_growth_cap": 0.46,
        "caution_cash_floor": 0.14,
        "defense_risk_cap": 0.58,
        "defense_growth_cap": 0.30,
        "defense_cash_floor": 0.32,
    }
    stop_cash_guard = None
    if seed.get("stop"):
        stop_cash_guard = {
            **(clone_config(seed.get("stop")) or {}),
            "soft_sl_thresh": -0.017,
            "hard_sl_thresh": -0.032,
            "soft_growth_frac": 0.45,
            "soft_cash": 0.04,
            "hard_growth_frac": 0.15,
            "hard_cash": 0.18,
            "reentry_confirm_days": max(int((seed.get("stop") or {}).get("reentry_confirm_days", 1)), 2),
            "switch_cooldown_days": max(int((seed.get("stop") or {}).get("switch_cooldown_days", 0)), 2),
            "reentry_transition_fraction": min(float((seed.get("stop") or {}).get("reentry_transition_fraction", 1.0)), 0.55),
        }

    items: List[Tuple[str, str, Dict[str, Any], List[str]]] = [
        ("seed", "phase19_seed_config", clone_config(seed) or {}, ["baseline_reference"]),
        ("srb", "srb_off", with_updates(seed, srb=None), ["srb_regime_budget_removed"]),
        ("srb", "srb_flat_neutral", with_updates(seed, srb=flat_srb), ["srb_regime_budget_neutralized"]),
        ("srb", "srb_soft_105_075", with_updates(seed, srb=soft_srb_1), ["srb_regime_budget_softened"]),
        ("srb", "srb_soft_110_065", with_updates(seed, srb=soft_srb_2), ["srb_regime_budget_softened"]),
        ("srb", "srb_crisis_only", with_updates(seed, srb=crisis_only_srb), ["srb_crisis_only_budget"]),
        ("expert", "inflation_expert_seed_srb", with_updates(seed, expert=inflation_expert), ["inflation_specialist_router"]),
        ("expert", "inflation_crisis_expert_seed_srb", with_updates(seed, expert=inflation_crisis_expert), ["inflation_crisis_specialist_router"]),
        ("expert", "srb_off_inflation_expert", with_updates(seed, srb=None, expert=inflation_expert), ["srb_removed", "inflation_specialist_router"]),
        ("expert", "srb_off_inflation_crisis_expert", with_updates(seed, srb=None, expert=inflation_crisis_expert), ["srb_removed", "inflation_crisis_specialist_router"]),
        ("drawdown", "srb_off_mild_s7", with_updates(seed, srb=None, s7=mild_s7), ["srb_removed", "mild_drawdown_gate"]),
        ("drawdown", "srb_off_expert_mild_s7", with_updates(seed, srb=None, expert=inflation_crisis_expert, s7=mild_s7), ["srb_removed", "inflation_crisis_specialist_router", "mild_drawdown_gate"]),
        ("s1", "srb_off_calm_s1", with_updates(seed, srb=None, s1=calm_s1), ["srb_removed", "calibrated_vol_target"]),
        ("s1", "srb_off_expert_calm_s1", with_updates(seed, srb=None, expert=inflation_crisis_expert, s1=calm_s1), ["srb_removed", "inflation_crisis_specialist_router", "calibrated_vol_target"]),
        ("policy", "policy_soft_cash_gate", with_updates(seed, policy=policy_soft_cash), ["cash_floor_policy_gate"]),
        ("policy", "policy_balanced_cash_gate", with_updates(seed, policy=policy_balanced_cash), ["cash_floor_policy_gate"]),
        ("policy", "policy_strict_cash_gate", with_updates(seed, policy=policy_strict_cash), ["cash_floor_policy_gate"]),
        ("policy", "policy_balanced_cash_srb_off", with_updates(seed, srb=None, policy=policy_balanced_cash), ["srb_removed", "cash_floor_policy_gate"]),
        ("policy", "policy_strict_cash_srb_off", with_updates(seed, srb=None, policy=policy_strict_cash), ["srb_removed", "cash_floor_policy_gate"]),
        ("hier", "hier_balanced_cash_gate", with_updates(seed, hier=hier_balanced_cash), ["hierarchical_cash_gate"]),
        ("hier", "hier_strict_cash_gate", with_updates(seed, hier=hier_strict_cash), ["hierarchical_cash_gate"]),
        ("hier", "hier_balanced_cash_srb_off", with_updates(seed, srb=None, hier=hier_balanced_cash), ["srb_removed", "hierarchical_cash_gate"]),
        ("hier", "hier_strict_cash_srb_off", with_updates(seed, srb=None, hier=hier_strict_cash), ["srb_removed", "hierarchical_cash_gate"]),
        ("policy_hier", "policy_hier_balanced_cash_gate", with_updates(seed, policy=policy_balanced_cash, hier=hier_balanced_cash), ["cash_floor_policy_gate", "hierarchical_cash_gate"]),
        ("policy_hier", "policy_hier_strict_cash_gate", with_updates(seed, policy=policy_strict_cash, hier=hier_strict_cash), ["cash_floor_policy_gate", "hierarchical_cash_gate"]),
    ]

    stop = clone_config(seed.get("stop")) or {}
    if stop:
        slower_reentry_stop = {
            **stop,
            "reentry_confirm_days": max(int(stop.get("reentry_confirm_days", 1)), 3),
            "switch_cooldown_days": max(int(stop.get("switch_cooldown_days", 1)), 4),
            "reentry_transition_fraction": min(float(stop.get("reentry_transition_fraction", 0.70)), 0.60),
        }
        items.append(
            (
                "execution",
                "srb_off_expert_slower_reentry",
                with_updates(seed, srb=None, expert=inflation_crisis_expert, stop=slower_reentry_stop),
                ["srb_removed", "inflation_crisis_specialist_router", "execution_reentry_guard"],
            )
        )
        if stop_cash_guard is not None:
            items.extend(
                [
                    (
                        "execution",
                        "stop_cash_guard",
                        with_updates(seed, stop=stop_cash_guard),
                        ["execution_cash_stop_guard"],
                    ),
                    (
                        "policy_execution",
                        "policy_balanced_cash_stop_guard",
                        with_updates(seed, policy=policy_balanced_cash, stop=stop_cash_guard),
                        ["cash_floor_policy_gate", "execution_cash_stop_guard"],
                    ),
                    (
                        "policy_execution",
                        "policy_strict_cash_stop_guard",
                        with_updates(seed, policy=policy_strict_cash, stop=stop_cash_guard),
                        ["cash_floor_policy_gate", "execution_cash_stop_guard"],
                    ),
                    (
                        "hier_execution",
                        "hier_balanced_cash_stop_guard",
                        with_updates(seed, hier=hier_balanced_cash, stop=stop_cash_guard),
                        ["hierarchical_cash_gate", "execution_cash_stop_guard"],
                    ),
                ]
            )

    # A small sleeve structural variant, not a broad hyperparameter sweep.
    if seed.get("sleeve"):
        defensive_sleeve = deep_merge(
            seed,
            "sleeve",
            {"cash_crisis": 0.03, "cash_correction": 0.01, "confidence_cash_relief": 0.01, "sim_high": 0.90},
        )
        items.append(("sleeve", "srb_off_expert_defensive_sleeve", with_updates(defensive_sleeve, srb=None, expert=inflation_crisis_expert), ["srb_removed", "inflation_crisis_specialist_router", "defensive_sleeve_budget"]))

    return items


def simulate_config(mod, ctx, label: str, config: Dict[str, Any], trade_cost_bps: float):
    return mod.simulate_overlay_v2_strategy(
        ctx=ctx,
        label=label,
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
        trade_cost_bps=trade_cost_bps,
    )


def period_metrics(mod, returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, Any]:
    period = returns.loc[(returns.index >= start) & (returns.index <= end)]
    if len(period) < 12:
        return {"sharpe": np.nan, "return": np.nan, "mdd": np.nan, "triple": False, "months": int(len(period))}
    metrics = mod.summarize_returns(period)
    metrics["months"] = int(len(period))
    return metrics


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def probabilistic_sharpe_ratio(returns: pd.Series, annual_sharpe_threshold: float) -> float:
    clean = pd.Series(returns, dtype=float).dropna()
    n_obs = int(len(clean))
    if n_obs < 4:
        return np.nan
    monthly_std = float(clean.std(ddof=1))
    if not np.isfinite(monthly_std) or monthly_std <= 1e-12:
        return np.nan

    monthly_sr = float(clean.mean() / monthly_std)
    threshold_monthly_sr = float(annual_sharpe_threshold) / math.sqrt(12.0)
    skew = float(clean.skew())
    kurtosis = float(clean.kurt()) + 3.0
    denom_var = 1.0 - skew * monthly_sr + ((kurtosis - 1.0) / 4.0) * monthly_sr * monthly_sr
    if not np.isfinite(denom_var) or denom_var <= 1e-12:
        return np.nan
    z_score = (monthly_sr - threshold_monthly_sr) * math.sqrt(n_obs - 1.0) / math.sqrt(denom_var)
    return float(normal_cdf(z_score))


def attach_guardrail_metrics(
    mod,
    ctx,
    record: Dict[str, Any],
    label: str,
    config: Dict[str, Any],
    cost_stress_bps: float,
) -> None:
    returns = mod.coerce_returns(record)
    record["psr_sharpe_gt_0"] = probabilistic_sharpe_ratio(returns, 0.0)
    record["psr_sharpe_gt_1"] = probabilistic_sharpe_ratio(returns, 1.0)
    record["psr_sample_months"] = int(len(returns))
    inflation = period_metrics(mod, returns, INFLATION_START, INFLATION_END)
    record["inflation_sharpe"] = float(inflation["sharpe"]) if pd.notna(inflation["sharpe"]) else np.nan
    record["inflation_return"] = float(inflation["return"]) if pd.notna(inflation["return"]) else np.nan
    record["inflation_mdd"] = float(inflation["mdd"]) if pd.notna(inflation["mdd"]) else np.nan
    record["inflation_triple"] = bool(inflation["triple"])
    record["inflation_months"] = int(inflation["months"])

    stress_returns, _, _ = simulate_config(mod, ctx, f"{label}_cost{cost_stress_bps:g}", config, cost_stress_bps)
    stress_metrics = mod.psa.evaluate_returns(stress_returns, f"{label}_cost{cost_stress_bps:g}")
    record["cost_stress_bps"] = float(cost_stress_bps)
    record["cost_stress_sharpe"] = float(stress_metrics["sharpe"])
    record["cost_stress_return"] = float(stress_metrics["return"])
    record["cost_stress_mdd"] = float(stress_metrics["mdd"])
    record["cost_stress_triple"] = bool(stress_metrics["triple"])

    min_margin = float(record.get("target_min_margin", -999.0))
    inflation_sharpe = float(record["inflation_sharpe"]) if pd.notna(record["inflation_sharpe"]) else -999.0
    cost_margin = min(
        float(record["cost_stress_sharpe"]) - 1.0,
        (float(record["cost_stress_return"]) - 0.10) / 0.10,
        (float(record["cost_stress_mdd"]) + 0.10) / 0.10,
    )
    guard_pass = bool(record.get("triple")) and bool(record["cost_stress_triple"])
    record["selection_guard_pass"] = guard_pass
    record["cost_stress_min_margin"] = float(cost_margin)
    record["phase19_structural_score"] = float(
        (10.0 if guard_pass else 0.0)
        + max(min_margin, -2.0)
        + 0.35 * max(cost_margin, -2.0)
        + 0.15 * max(inflation_sharpe, -2.0)
        + 0.05 * max(float(record["psr_sharpe_gt_1"]) if pd.notna(record["psr_sharpe_gt_1"]) else 0.0, 0.0)
        + 0.03 * float(record.get("sharpe", 0.0))
    )


def rank_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def sort_key(record: Dict[str, Any]) -> Tuple[int, int, float, float, float, float, float]:
        return (
            1 if record.get("selection_guard_pass") else 0,
            1 if record.get("triple") else 0,
            float(record.get("phase19_structural_score", -999.0)),
            float(record.get("inflation_sharpe", -999.0) if pd.notna(record.get("inflation_sharpe", np.nan)) else -999.0),
            float(record.get("cost_stress_min_margin", -999.0)),
            float(record.get("target_min_margin", -999.0)),
            float(record.get("sharpe", -999.0)),
        )

    return sorted(records, key=sort_key, reverse=True)


def safe_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for record in records:
        row = {key: value for key, value in record.items() if key not in {"returns_obj", "weights_obj", "diagnostics_obj"}}
        rows.append(row)
    return pd.DataFrame(rows)


def family_summary(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    families = sorted({str(record.get("family", "unknown")) for record in records})
    for family in families:
        best = rank_records([record for record in records if record.get("family") == family])[0]
        rows.append(
            {
                "family": family,
                "label": best.get("label"),
                "sharpe": best.get("sharpe"),
                "return": best.get("return"),
                "mdd": best.get("mdd"),
                "triple": best.get("triple"),
                "cost_stress_triple": best.get("cost_stress_triple"),
                "inflation_sharpe": best.get("inflation_sharpe"),
                "target_min_margin": best.get("target_min_margin"),
                "phase19_structural_score": best.get("phase19_structural_score"),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["phase19_structural_score", "triple", "sharpe"],
        ascending=[False, False, False],
    )


def write_structural_summary(out_dir: Path, best: Dict[str, Any], ranked: Sequence[Dict[str, Any]], methodology: Dict[str, Any]) -> None:
    lines = [
        "# Phase 19 Structural V2 Search Summary",
        "",
        f"- Generated at UTC: {datetime.now(timezone.utc).isoformat()}",
        f"- Best label: {best['label']}",
        f"- Best family: {best['family']}",
        f"- Full sample: Sharpe {best['sharpe']:.3f}, Return {best['return']:.2%}, MDD {best['mdd']:.2%}, Triple={bool(best['triple'])}",
        f"- Cost stress {best['cost_stress_bps']:.1f} bps: Sharpe {best['cost_stress_sharpe']:.3f}, Return {best['cost_stress_return']:.2%}, MDD {best['cost_stress_mdd']:.2%}, Triple={bool(best['cost_stress_triple'])}",
        f"- Inflation-tightening 2022-01-31 to 2023-12-31: Sharpe {best['inflation_sharpe']:.3f}, Return {best['inflation_return']:.2%}, MDD {best['inflation_mdd']:.2%}, Triple={bool(best['inflation_triple'])}",
        f"- Probabilistic Sharpe Ratio P(SR > 1): {best['psr_sharpe_gt_1']:.2%}",
        f"- Structural score: {best['phase19_structural_score']:.3f}",
        "",
        "## Method",
        "",
        f"- Search style: {methodology['search_style']}",
        f"- Selection rule: {methodology['selection_rule']}",
        f"- Candidate evaluations: {methodology['total_evaluations']}",
        f"- Interpretation guardrail: {methodology['interpretation_guardrail']}",
        "",
        "## Top Candidates",
        "",
    ]
    for rank, record in enumerate(ranked[:10], start=1):
        lines.append(
            f"- {rank}. {record['label']}: score {record['phase19_structural_score']:.3f}, "
            f"Sharpe {record['sharpe']:.3f}, Return {record['return']:.2%}, MDD {record['mdd']:.2%}, "
            f"20bpsTriple={bool(record['cost_stress_triple'])}, InflationSharpe={record['inflation_sharpe']:.3f}"
        )
    lines.append("")
    lines.append("Full tables are saved in `leaderboard.csv`, `family_summary.csv`, and the best-model audit files.")
    (out_dir / "structural_search_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.daily_returns_path is not None:
        os.environ["PHASE_DAILY_RETURNS_PATH"] = str(args.daily_returns_path.resolve())
    mod = load_benchmark(args.upstream_dir)
    seed = load_seed_config(args.seed_result, mod)

    print("=" * 88)
    print("Phase 19 Structural V2 Search")
    print("=" * 88)
    print(f"[INFO] Upstream dir: {args.upstream_dir.resolve()}")
    print(f"[INFO] Output dir: {args.out_dir.resolve()}")
    print(f"[INFO] Seed result: {args.seed_result}")
    print(f"[INFO] Trade cost: {args.trade_cost_bps:.2f} bps | stress cost: {args.cost_stress_bps:.2f} bps")
    print(f"[INFO] Bootstrap samples: {args.bootstrap_samples} | block: {args.bootstrap_block_size}")

    ctx = mod.psa.build_context(args.out_dir, args.refresh_data, args.refresh_regime)
    if ctx.pit_regime is None:
        raise RuntimeError("PIT regime is required for Phase 19 structural V2 search.")

    records: List[Dict[str, Any]] = []
    mod.add_reference_records(ctx, records)

    candidates = candidate_configs(seed)
    for idx, (family_suffix, name, config, issue_ids) in enumerate(candidates, start=1):
        label = f"PHASE19_STRUCT_{idx:02d}_{name}"
        print(f"[RUN] {idx:02d}/{len(candidates)} {name}")
        returns, weights, diagnostics = simulate_config(mod, ctx, label, config, args.trade_cost_bps)
        record = mod.psa.add_record(
            records,
            mod.psa.evaluate_returns(returns, label),
            family=f"phase19_{family_suffix}",
            variant_bucket="structural_v2",
            config=config,
            issue_ids=["phase19_structural_v2", *issue_ids],
            regime_source="pit",
            returns=returns,
            weights=weights,
            diagnostics=diagnostics,
        )
        record["structural_candidate"] = name
        record["trade_cost_bps"] = float(args.trade_cost_bps)
        record["weights_semantics"] = "realized_average_executed_weights"
        record["pit_warmup_policy"] = "pre_start_neutral_no_backfill"
        record["resolved_config_json"] = mod.psa.stringify_config(config)
        mod.annotate_selection_metrics(record)
        attach_guardrail_metrics(mod, ctx, record, label, config, args.cost_stress_bps)

    # Add guardrail fields to reference records as well, using their resolved configs.
    for record in records:
        if str(record.get("family", "")).startswith("ref_"):
            record["trade_cost_bps"] = float(args.trade_cost_bps)
            record["weights_semantics"] = "realized_average_executed_weights"
            record["pit_warmup_policy"] = "pre_start_neutral_no_backfill"
            config = mod.resolve_overlay_config(record)
            record["resolved_config_json"] = mod.psa.stringify_config(config) if config else ""
            mod.annotate_selection_metrics(record)
            if config:
                attach_guardrail_metrics(mod, ctx, record, str(record["label"]), config, args.cost_stress_bps)

    ranked = rank_records(records)
    best_record = ranked[0]

    all_df = safe_frame(ranked)
    all_df.to_csv(args.out_dir / "all_experiments.csv", index=False)
    all_df.to_csv(args.out_dir / "leaderboard.csv", index=False)
    family_summary(ranked).to_csv(args.out_dir / "family_summary.csv", index=False)

    methodology = {
        "search_style": "seeded_structural_hypothesis_search",
        "selection_rule": "full triple, 20 bps triple, inflation-tightening Sharpe, cost-stress target margin, target headroom",
        "seed_result": str(args.seed_result),
        "upstream_dir": str(args.upstream_dir),
        "candidate_count": int(len(candidates)),
        "reference_count": int(sum(1 for record in records if str(record.get("family", "")).startswith("ref_"))),
        "total_evaluations": int(len(records)),
        "family_counts": all_df["family"].value_counts().to_dict() if "family" in all_df else {},
        "interpretation_guardrail": (
            "This is a structural same-OOS hypothesis search, not a final unbiased estimate. "
            "Fresh upstream reproduction and selection-bias discussion remain required for thesis claims."
        ),
    }
    (args.out_dir / "search_methodology.json").write_text(json.dumps(methodology, ensure_ascii=False, indent=2, default=mod.psa._json_default), encoding="utf-8")
    (args.out_dir / "best_overlay_v2_nonlev.json").write_text(json.dumps(mod.strip_runtime_fields(best_record), ensure_ascii=False, indent=2, default=mod.psa._json_default), encoding="utf-8")

    try:
        mod.archive_upstream_snapshot(args.out_dir)
    except Exception as exc:
        (args.out_dir / "upstream_snapshot_error.txt").write_text(str(exc), encoding="utf-8")

    layer_activity_df = mod.build_layer_activity_summary(best_record)
    component_ablation_df = mod.build_component_ablation(ctx, best_record, args.trade_cost_bps)
    trade_cost_df = mod.build_trade_cost_sensitivity(ctx, best_record)
    bootstrap_df = mod.build_bootstrap_metric_summary(best_record, args.bootstrap_samples, args.bootstrap_block_size)
    significance_df = mod.build_pairwise_significance_summary(best_record, records, args.bootstrap_samples, args.bootstrap_block_size)
    subperiod_df = mod.build_subperiod_summary(best_record, records)

    layer_activity_df.to_csv(args.out_dir / "best_model_layer_activity.csv", index=False)
    component_ablation_df.to_csv(args.out_dir / "best_model_component_ablation.csv", index=False)
    trade_cost_df.to_csv(args.out_dir / "best_model_trade_cost_sensitivity.csv", index=False)
    bootstrap_df.to_csv(args.out_dir / "best_model_bootstrap_metrics.csv", index=False)
    significance_df.to_csv(args.out_dir / "best_model_significance_vs_references.csv", index=False)
    subperiod_df.to_csv(args.out_dir / "best_model_subperiod_analysis.csv", index=False)

    audit_methodology = {
        "search_style": methodology["search_style"],
        "selection_rule": methodology["selection_rule"],
        "single_stage_evaluations": int(len(candidates)),
        "fullstack_combo_evaluations": 0,
        "unified_combo_evaluations": 0,
        "total_evaluations": int(len(records)),
        "interpretation_guardrail": methodology["interpretation_guardrail"],
    }
    mod.write_audit_report(
        args.out_dir,
        best_record,
        layer_activity_df,
        component_ablation_df,
        trade_cost_df,
        bootstrap_df,
        significance_df,
        subperiod_df,
        audit_methodology,
        args.trade_cost_bps,
        args.bootstrap_samples,
        args.bootstrap_block_size,
    )
    write_structural_summary(args.out_dir, best_record, ranked, methodology)
    mod.psa.save_top_traces(args.out_dir, ranked, args.save_top)

    print("=" * 88)
    print("[BEST]")
    print(
        f"{best_record['label']} | Sharpe {best_record['sharpe']:.3f} | "
        f"Return {best_record['return']:.2%} | MDD {best_record['mdd']:.2%} | "
        f"20bpsTriple={bool(best_record['cost_stress_triple'])} | "
        f"InflationSharpe={best_record['inflation_sharpe']:.3f}"
    )
    print(f"[INFO] Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
