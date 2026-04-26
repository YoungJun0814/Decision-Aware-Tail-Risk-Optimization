"""Focused Phase 19 cash-gate micro search.

The broad cash-gate refinement reached 20 bps stress return and Sharpe targets
but missed MDD by roughly 6 bps. This runner performs a narrow, reproducible
search around that winner: crisis-only/soft SRB plus slightly stricter policy
cash floors. It evaluates 20 bps first, then replays the best stress candidates
at 10 bps.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_DIR = ROOT / "results_runpod" / "phase17" / "step1_phase19_fresh_overnight_v1"
DEFAULT_SEED_RESULT = ROOT / "results_runpod" / "phase19_fresh_upstream_overlay_quick_v1" / "best_overlay_v2_nonlev.json"
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase19_cashgate_micro_search"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run focused Phase 19 cash-gate micro search.")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--seed-result", type=Path, default=DEFAULT_SEED_RESULT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--trade-cost-bps", type=float, default=10.0)
    parser.add_argument("--cost-stress-bps", type=float, default=20.0)
    parser.add_argument("--replay-top", type=int, default=36)
    parser.add_argument("--save-top", type=int, default=24)
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    return parser.parse_args()


def load_benchmark(upstream_dir: Path):
    os.environ["PHASE17_STEP1_DIR"] = str(upstream_dir.resolve())
    path = ROOT / "scripts" / "run_phase18_nonleveraged_v2_benchmark.py"
    spec = importlib.util.spec_from_file_location("phase18_v2_benchmark_for_cashgate_micro", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load benchmark module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase18_v2_benchmark_for_cashgate_micro"] = module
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


def policy_cfg(loss_floor: float, stress_floor: float, risk_cap: float, cash_floor: float) -> Dict[str, Any]:
    return {
        "lookback": 2,
        "loss_floor": loss_floor,
        "stress_floor": stress_floor,
        "stress_cap": max(stress_floor + 0.35, 0.40),
        "similarity_floor": 0.0,
        "similarity_cap": 0.95,
        "vol_trigger": 0.90,
        "vol_cap": 1.30,
        "caution_threshold": 0.04,
        "defense_threshold": 0.10,
        "caution_risk_cap": min(0.88, risk_cap + 0.16),
        "caution_cash_floor": min(cash_floor * 0.42, 0.18),
        "defense_risk_cap": risk_cap,
        "defense_cash_floor": cash_floor,
        "caution_deadband": 0.0,
        "defense_deadband": 0.0,
        "caution_rebalance_fraction": 1.0,
        "defense_rebalance_fraction": 1.0,
        "caution_soft_threshold_scale": 0.95,
        "caution_hard_threshold_scale": 0.95,
        "defense_soft_threshold_scale": 0.78,
        "defense_hard_threshold_scale": 0.83,
        "defense_reentry_fraction_scale": 0.72,
    }


def candidates(seed: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    srb_variants = {
        "crisis_only": {"bull_mult": 1.00, "crisis_mult": 0.60, "correction_alpha": 0.00},
        "soft105075": {"bull_mult": 1.05, "crisis_mult": 0.75, "correction_alpha": 0.20},
        "soft110065": {"bull_mult": 1.10, "crisis_mult": 0.65, "correction_alpha": 0.30},
    }
    rebalance_variants = {
        "none": None,
        "db005f095": {"deadband": 0.005, "rebalance_fraction": 0.95},
        "db010f090": {"deadband": 0.010, "rebalance_fraction": 0.90},
    }
    risk_cash_pairs = [(0.60, 0.32), (0.62, 0.30), (0.63, 0.28), (0.64, 0.27)]

    out: List[Tuple[str, Dict[str, Any]]] = []
    for loss_floor in [0.018, 0.020]:
        for stress_floor in [0.08, 0.10]:
            for risk_cap, cash_floor in risk_cash_pairs:
                for srb_name, srb_cfg in srb_variants.items():
                    for rebalance_name, rebalance_cfg in rebalance_variants.items():
                        cfg = clone_config(seed) or {}
                        cfg["policy"] = policy_cfg(loss_floor, stress_floor, risk_cap, cash_floor)
                        cfg["srb"] = clone_config(srb_cfg)
                        if rebalance_cfg is None:
                            cfg.pop("rebalance", None)
                        else:
                            cfg["rebalance"] = clone_config(rebalance_cfg)
                        name = (
                            f"micro_lf{loss_floor:.3f}_sf{stress_floor:.2f}_"
                            f"r{risk_cap:.2f}_cf{cash_floor:.2f}_{srb_name}_{rebalance_name}"
                        )
                        out.append((name, cfg))
    return out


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


def score(metrics: Dict[str, Any]) -> float:
    return (
        (10.0 if metrics.get("triple") else 0.0)
        + target_margin(metrics)
        + 0.05 * float(metrics.get("sharpe", 0.0))
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.daily_returns_path is not None:
        os.environ["PHASE_DAILY_RETURNS_PATH"] = str(args.daily_returns_path.resolve())
    mod = load_benchmark(args.upstream_dir)
    seed = load_seed_config(args.seed_result, mod)
    ctx = mod.psa.build_context(args.out_dir, False, False)
    if ctx.pit_regime is None:
        raise RuntimeError("PIT regime is required for Phase 19 cash-gate micro search.")

    print("=" * 88)
    print("Phase 19 Cash-Gate Micro Search")
    print("=" * 88)
    print(f"[INFO] Candidate count: {len(candidates(seed))}")

    stress_rows: List[Dict[str, Any]] = []
    cfg_by_name: Dict[str, Dict[str, Any]] = {}
    cand = candidates(seed)
    for idx, (name, cfg) in enumerate(cand, start=1):
        print(f"[STRESS] {idx:03d}/{len(cand):03d} {name}")
        stress_returns, _, stress_diag = simulate_config(mod, ctx, f"{name}_stress", cfg, args.cost_stress_bps)
        stress_metrics = mod.psa.evaluate_returns(stress_returns, f"{name}_stress")
        cfg_by_name[name] = cfg
        stress_rows.append(
            {
                "name": name,
                "stress_sharpe": float(stress_metrics["sharpe"]),
                "stress_return": float(stress_metrics["return"]),
                "stress_mdd": float(stress_metrics["mdd"]),
                "stress_triple": bool(stress_metrics["triple"]),
                "stress_margin": target_margin(stress_metrics),
                "stress_score": score(stress_metrics),
                "stress_avg_turnover_cost": float(stress_diag["total_turnover_cost"].mean()) if "total_turnover_cost" in stress_diag else np.nan,
                "config_json": json.dumps(cfg, sort_keys=True),
            }
        )

    stress_df = pd.DataFrame(stress_rows).sort_values(
        ["stress_triple", "stress_score", "stress_margin", "stress_sharpe"],
        ascending=[False, False, False, False],
    )
    stress_df.to_csv(args.out_dir / "stress_leaderboard.csv", index=False)

    records: List[Dict[str, Any]] = []
    replay_names = stress_df.head(max(int(args.replay_top), 1))["name"].tolist()
    for idx, name in enumerate(replay_names, start=1):
        cfg = cfg_by_name[name]
        print(f"[REPLAY10] {idx:03d}/{len(replay_names):03d} {name}")
        returns, weights, diagnostics = simulate_config(mod, ctx, name, cfg, args.trade_cost_bps)
        metrics = mod.psa.evaluate_returns(returns, name)
        stress_row = stress_df.loc[stress_df["name"] == name].iloc[0].to_dict()
        record = {
            "label": name,
            "family": "phase19_cashgate_micro",
            "sharpe": float(metrics["sharpe"]),
            "return": float(metrics["return"]),
            "mdd": float(metrics["mdd"]),
            "triple": bool(metrics["triple"]),
            "margin10": target_margin(metrics),
            "cost_stress_bps": float(args.cost_stress_bps),
            "cost_stress_sharpe": float(stress_row["stress_sharpe"]),
            "cost_stress_return": float(stress_row["stress_return"]),
            "cost_stress_mdd": float(stress_row["stress_mdd"]),
            "cost_stress_triple": bool(stress_row["stress_triple"]),
            "margin20": float(stress_row["stress_margin"]),
            "avg_cash": float(weights.get(ctx.bil_col, pd.Series(0.0, index=weights.index)).mean()) if ctx.bil_col in weights else np.nan,
            "avg_turnover_cost": float(diagnostics["total_turnover_cost"].mean()) if "total_turnover_cost" in diagnostics else np.nan,
            "policy_defense_rate": float((diagnostics["policy_state"] == "defense").mean()) if "policy_state" in diagnostics else 0.0,
            "policy_caution_rate": float((diagnostics["policy_state"] == "caution").mean()) if "policy_state" in diagnostics else 0.0,
            "config_json": json.dumps(cfg, sort_keys=True),
            "returns_obj": returns,
            "weights_obj": weights,
            "diagnostics_obj": diagnostics,
        }
        record["rank_score"] = (
            (10.0 if record["cost_stress_triple"] else 0.0)
            + (2.0 if record["triple"] else 0.0)
            + record["margin20"]
            + 0.25 * record["margin10"]
            + 0.02 * record["sharpe"]
        )
        records.append(record)

    ranked = sorted(
        records,
        key=lambda row: (
            1 if row["cost_stress_triple"] else 0,
            1 if row["triple"] else 0,
            float(row["rank_score"]),
            float(row["margin20"]),
            float(row["margin10"]),
        ),
        reverse=True,
    )
    safe_rows = [{k: v for k, v in row.items() if not k.endswith("_obj")} for row in ranked]
    pd.DataFrame(safe_rows).to_csv(args.out_dir / "leaderboard.csv", index=False)
    (args.out_dir / "best_overlay_v2_nonlev.json").write_text(
        json.dumps(safe_rows[0], ensure_ascii=False, indent=2, default=mod.psa._json_default),
        encoding="utf-8",
    )
    mod.psa.save_top_traces(args.out_dir, ranked, args.save_top)

    best = ranked[0]
    print("=" * 88)
    print("[BEST]")
    print(
        f"{best['label']} | 10bps Sharpe {best['sharpe']:.3f} | Return {best['return']:.2%} | "
        f"MDD {best['mdd']:.2%} | Triple={bool(best['triple'])} | "
        f"20bps Sharpe {best['cost_stress_sharpe']:.3f} | Return {best['cost_stress_return']:.2%} | "
        f"MDD {best['cost_stress_mdd']:.2%} | 20bpsTriple={bool(best['cost_stress_triple'])}"
    )
    print(f"[INFO] Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
