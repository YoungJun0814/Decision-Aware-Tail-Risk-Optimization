"""Phase 19 cash-gate refinement search.

This runner starts from a fresh Overlay V2 seed and focuses on the remaining
failure mode found in fresh validation: Sharpe and return are above target, but
drawdown and transaction-cost robustness are thin. It searches structural
cash-gate variants only:

1. A monthly policy gate based on prior R6/R7 losses plus regime/vol stress.
2. SRB recovery variants to restore return after cash gating.
3. Rebalance guards to reduce turnover sensitivity.

The search is same-OOS and should be reported as candidate selection, not as an
unbiased final performance estimate.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_DIR = ROOT / "results_runpod" / "phase17" / "step1_phase19_fresh_overnight_v1"
DEFAULT_SEED_RESULT = ROOT / "results_runpod" / "phase19_fresh_upstream_overlay_quick_v1" / "best_overlay_v2_nonlev.json"
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase19_cashgate_refine_search"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 19 cash-gate refinement search.")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--seed-result", type=Path, default=DEFAULT_SEED_RESULT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--trade-cost-bps", type=float, default=10.0)
    parser.add_argument("--cost-stress-bps", type=float, default=20.0)
    parser.add_argument("--stage1-top", type=int, default=6)
    parser.add_argument("--save-top", type=int, default=24)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--refresh-regime", action="store_true")
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    return parser.parse_args()


def load_benchmark(upstream_dir: Path):
    os.environ["PHASE17_STEP1_DIR"] = str(upstream_dir.resolve())
    path = ROOT / "scripts" / "run_phase18_nonleveraged_v2_benchmark.py"
    spec = importlib.util.spec_from_file_location("phase18_v2_benchmark_for_cashgate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load benchmark module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase18_v2_benchmark_for_cashgate"] = module
    spec.loader.exec_module(module)
    return module


def clone_config(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if config is None:
        return None
    return json.loads(json.dumps(config, ensure_ascii=False))


def load_seed_config(path: Path, mod) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config_json = payload.get("resolved_config_json") or payload.get("config_json")
    if not config_json:
        raise ValueError(f"Seed result does not contain a config: {path}")
    config = json.loads(config_json)
    fallback = mod.base_overlay_config()
    for key, value in fallback.items():
        config.setdefault(key, clone_config(value))
    return config


def policy_cfg(
    lookback: int,
    loss_floor: float,
    stress_floor: float,
    stress_cap: float,
    caution_threshold: float,
    defense_threshold: float,
    defense_risk_cap: float,
    defense_cash_floor: float,
) -> Dict[str, Any]:
    return {
        "lookback": lookback,
        "loss_floor": loss_floor,
        "stress_floor": stress_floor,
        "stress_cap": stress_cap,
        "similarity_floor": 0.0,
        "similarity_cap": 0.95,
        "vol_trigger": 0.90,
        "vol_cap": 1.30,
        "caution_threshold": caution_threshold,
        "defense_threshold": defense_threshold,
        "caution_risk_cap": min(0.90, max(defense_risk_cap + 0.16, 0.76)),
        "caution_cash_floor": min(defense_cash_floor * 0.40, 0.16),
        "defense_risk_cap": defense_risk_cap,
        "defense_cash_floor": defense_cash_floor,
        "caution_deadband": 0.0,
        "defense_deadband": 0.0,
        "caution_rebalance_fraction": 1.0,
        "defense_rebalance_fraction": 1.0,
        "caution_soft_threshold_scale": 0.95,
        "caution_hard_threshold_scale": 0.95,
        "defense_soft_threshold_scale": 0.80,
        "defense_hard_threshold_scale": 0.85,
        "defense_reentry_fraction_scale": 0.75,
    }


def stage1_candidates(seed: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    for lookback in [1, 2]:
        for loss_floor in [0.018, 0.020]:
            for stress_floor, stress_cap in [(0.08, 0.40), (0.10, 0.45)]:
                for caution_threshold, defense_threshold in [(0.04, 0.10), (0.05, 0.12)]:
                    for defense_risk_cap, defense_cash_floor in [(0.62, 0.22), (0.65, 0.25), (0.70, 0.20)]:
                        cfg = clone_config(seed) or {}
                        cfg["policy"] = policy_cfg(
                            lookback=lookback,
                            loss_floor=loss_floor,
                            stress_floor=stress_floor,
                            stress_cap=stress_cap,
                            caution_threshold=caution_threshold,
                            defense_threshold=defense_threshold,
                            defense_risk_cap=defense_risk_cap,
                            defense_cash_floor=defense_cash_floor,
                        )
                        name = (
                            f"p_l{lookback}_lf{loss_floor:.3f}_sf{stress_floor:.2f}_"
                            f"c{caution_threshold:.2f}_r{defense_risk_cap:.2f}_cf{defense_cash_floor:.2f}"
                        )
                        candidates.append((name, cfg))
    return candidates


def stage2_candidates(stage1_top: Sequence[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    srb_variants = {
        "orig": None,
        "soft105075": {"bull_mult": 1.05, "crisis_mult": 0.75, "correction_alpha": 0.20},
        "soft110065": {"bull_mult": 1.10, "crisis_mult": 0.65, "correction_alpha": 0.30},
        "crisis_only": {"bull_mult": 1.00, "crisis_mult": 0.60, "correction_alpha": 0.00},
        "off": "__OFF__",
    }
    rebalance_variants = {
        "none": None,
        "deadband005_frac095": {"deadband": 0.005, "rebalance_fraction": 0.95},
        "deadband010_frac090": {"deadband": 0.010, "rebalance_fraction": 0.90},
    }

    candidates: List[Tuple[str, Dict[str, Any]]] = []
    for row in stage1_top:
        base_cfg = json.loads(row["config_json"])
        original_srb = clone_config(base_cfg.get("srb"))
        for srb_name, srb_value in srb_variants.items():
            for rebalance_name, rebalance_cfg in rebalance_variants.items():
                cfg = clone_config(base_cfg) or {}
                if srb_value == "__OFF__":
                    cfg["srb"] = None
                elif srb_value is None:
                    cfg["srb"] = clone_config(original_srb)
                else:
                    cfg["srb"] = clone_config(srb_value)
                if rebalance_cfg is None:
                    cfg.pop("rebalance", None)
                else:
                    cfg["rebalance"] = clone_config(rebalance_cfg)
                candidates.append((f"stage2_{row['name']}_srb{srb_name}_reb{rebalance_name}", cfg))
    return candidates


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


def target_margin(metrics: Dict[str, Any]) -> float:
    return float(
        min(
            float(metrics["sharpe"]) - 1.0,
            (float(metrics["return"]) - 0.10) / 0.10,
            (float(metrics["mdd"]) + 0.10) / 0.10,
        )
    )


def evaluate_candidate(mod, ctx, name: str, config: Dict[str, Any], trade_cost_bps: float, cost_stress_bps: float) -> Dict[str, Any]:
    returns, weights, diagnostics = simulate_config(mod, ctx, name, config, trade_cost_bps)
    metrics = mod.psa.evaluate_returns(returns, name)
    stress_returns, _, _ = simulate_config(mod, ctx, f"{name}_cost{cost_stress_bps:g}", config, cost_stress_bps)
    stress_metrics = mod.psa.evaluate_returns(stress_returns, f"{name}_cost{cost_stress_bps:g}")
    avg_turnover_cost = float(diagnostics["total_turnover_cost"].mean()) if "total_turnover_cost" in diagnostics else np.nan
    avg_cash = float(weights.get(ctx.bil_col, pd.Series(0.0, index=weights.index)).mean()) if ctx.bil_col in weights else np.nan
    record = {
        "name": name,
        "label": name,
        "family": "phase19_cashgate_refine",
        "sharpe": float(metrics["sharpe"]),
        "return": float(metrics["return"]),
        "mdd": float(metrics["mdd"]),
        "triple": bool(metrics["triple"]),
        "margin10": target_margin(metrics),
        "cost_stress_bps": float(cost_stress_bps),
        "cost_stress_sharpe": float(stress_metrics["sharpe"]),
        "cost_stress_return": float(stress_metrics["return"]),
        "cost_stress_mdd": float(stress_metrics["mdd"]),
        "cost_stress_triple": bool(stress_metrics["triple"]),
        "margin20": target_margin(stress_metrics),
        "avg_cash": avg_cash,
        "avg_turnover_cost": avg_turnover_cost,
        "policy_defense_rate": float((diagnostics["policy_state"] == "defense").mean()) if "policy_state" in diagnostics else 0.0,
        "policy_caution_rate": float((diagnostics["policy_state"] == "caution").mean()) if "policy_state" in diagnostics else 0.0,
        "config_json": json.dumps(config, sort_keys=True),
        "returns_obj": returns,
        "weights_obj": weights,
        "diagnostics_obj": diagnostics,
    }
    record["rank_score"] = (
        (10.0 if record["cost_stress_triple"] else 0.0)
        + (2.0 if record["triple"] else 0.0)
        + max(min(record["margin20"], 2.0), -2.0)
        + 0.25 * max(min(record["margin10"], 2.0), -2.0)
        + 0.02 * record["sharpe"]
    )
    return record


def rank_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        records,
        key=lambda row: (
            1 if row.get("cost_stress_triple") else 0,
            1 if row.get("triple") else 0,
            float(row.get("rank_score", -999.0)),
            float(row.get("margin20", -999.0)),
            float(row.get("margin10", -999.0)),
            float(row.get("sharpe", -999.0)),
        ),
        reverse=True,
    )


def safe_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{key: value for key, value in record.items() if not key.endswith("_obj")} for record in records]
    )


def strip_runtime_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in record.items() if not key.endswith("_obj")}


def write_summary(out_dir: Path, ranked: Sequence[Dict[str, Any]], methodology: Dict[str, Any]) -> None:
    best = ranked[0]
    lines = [
        "# Phase 19 Cash-Gate Refine Search Summary",
        "",
        f"- Generated at UTC: {datetime.now(timezone.utc).isoformat()}",
        f"- Best label: {best['label']}",
        f"- 10 bps: Sharpe {best['sharpe']:.3f}, Return {best['return']:.2%}, MDD {best['mdd']:.2%}, Triple={bool(best['triple'])}",
        f"- {best['cost_stress_bps']:.0f} bps stress: Sharpe {best['cost_stress_sharpe']:.3f}, Return {best['cost_stress_return']:.2%}, MDD {best['cost_stress_mdd']:.2%}, Triple={bool(best['cost_stress_triple'])}",
        f"- Average BIL/cash weight: {best['avg_cash']:.2%}",
        f"- Policy defense rate: {best['policy_defense_rate']:.2%}",
        f"- Search style: {methodology['search_style']}",
        f"- Candidate evaluations: {methodology['total_evaluations']}",
        f"- Interpretation guardrail: {methodology['interpretation_guardrail']}",
        "",
        "## Top Candidates",
        "",
    ]
    for rank, row in enumerate(ranked[:10], start=1):
        lines.append(
            f"- {rank}. {row['label']}: 10bps Sharpe {row['sharpe']:.3f}, Return {row['return']:.2%}, "
            f"MDD {row['mdd']:.2%}, Triple={bool(row['triple'])}; "
            f"20bps Return {row['cost_stress_return']:.2%}, MDD {row['cost_stress_mdd']:.2%}, "
            f"Triple={bool(row['cost_stress_triple'])}"
        )
    (out_dir / "cashgate_refine_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.daily_returns_path is not None:
        os.environ["PHASE_DAILY_RETURNS_PATH"] = str(args.daily_returns_path.resolve())
    mod = load_benchmark(args.upstream_dir)
    seed = load_seed_config(args.seed_result, mod)

    print("=" * 88)
    print("Phase 19 Cash-Gate Refine Search")
    print("=" * 88)
    print(f"[INFO] Upstream dir: {args.upstream_dir.resolve()}")
    print(f"[INFO] Seed result: {args.seed_result}")
    print(f"[INFO] Output dir: {args.out_dir.resolve()}")
    print(f"[INFO] Trade cost: {args.trade_cost_bps:.2f} bps | stress cost: {args.cost_stress_bps:.2f} bps")

    ctx = mod.psa.build_context(args.out_dir, args.refresh_data, args.refresh_regime)
    if ctx.pit_regime is None:
        raise RuntimeError("PIT regime is required for Phase 19 cash-gate refinement.")

    records: List[Dict[str, Any]] = []
    stage1 = stage1_candidates(seed)
    for idx, (name, config) in enumerate(stage1, start=1):
        print(f"[STAGE1] {idx:03d}/{len(stage1):03d} {name}")
        records.append(evaluate_candidate(mod, ctx, name, config, args.trade_cost_bps, args.cost_stress_bps))

    stage1_ranked = rank_records(records)
    stage2 = stage2_candidates(stage1_ranked[: max(int(args.stage1_top), 1)])
    for idx, (name, config) in enumerate(stage2, start=1):
        print(f"[STAGE2] {idx:03d}/{len(stage2):03d} {name}")
        records.append(evaluate_candidate(mod, ctx, name, config, args.trade_cost_bps, args.cost_stress_bps))

    ranked = rank_records(records)
    best = ranked[0]
    all_df = safe_frame(ranked)
    all_df.to_csv(args.out_dir / "leaderboard.csv", index=False)
    all_df.to_csv(args.out_dir / "all_experiments.csv", index=False)
    (args.out_dir / "best_overlay_v2_nonlev.json").write_text(
        json.dumps(strip_runtime_fields(best), ensure_ascii=False, indent=2, default=mod.psa._json_default),
        encoding="utf-8",
    )
    (args.out_dir / "selected_top_configs.json").write_text(
        json.dumps([strip_runtime_fields(row) for row in ranked[: args.save_top]], ensure_ascii=False, indent=2, default=mod.psa._json_default),
        encoding="utf-8",
    )
    methodology = {
        "search_style": "two_stage_policy_cashgate_srb_rebalance_refinement",
        "seed_result": str(args.seed_result),
        "upstream_dir": str(args.upstream_dir),
        "stage1_evaluations": int(len(stage1)),
        "stage2_evaluations": int(len(stage2)),
        "total_evaluations": int(len(records)),
        "selection_rule": "20 bps triple first, 10 bps triple second, then target margins and Sharpe",
        "interpretation_guardrail": "Same-OOS structural refinement; use fresh reruns, ablation, PSR/bootstrap, and selection-bias caveats for thesis claims.",
    }
    (args.out_dir / "search_methodology.json").write_text(
        json.dumps(methodology, ensure_ascii=False, indent=2, default=mod.psa._json_default),
        encoding="utf-8",
    )
    write_summary(args.out_dir, ranked, methodology)
    mod.psa.save_top_traces(args.out_dir, ranked, args.save_top)

    print("=" * 88)
    print("[BEST]")
    print(
        f"{best['label']} | 10bps Sharpe {best['sharpe']:.3f} | Return {best['return']:.2%} | "
        f"MDD {best['mdd']:.2%} | Triple={bool(best['triple'])} | "
        f"20bpsTriple={bool(best['cost_stress_triple'])}"
    )
    print(f"[INFO] Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
