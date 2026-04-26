"""Phase 19 recovery growth-floor structural search.

The latest cash-gate candidate controls drawdown, but temporal diagnostics show
that 2024-2025 under-earns because the benign-state allocation stays almost
entirely defensive. This runner tests a causal recovery growth floor that only
activates when trailing sleeve returns are positive and stress/drawdown/vol
penalties are low.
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
DEFAULT_SEED_RESULT = ROOT / "results_runpod" / "phase19_cashgate_micro_fresh_overlay_seed_v1" / "best_overlay_v2_nonlev.json"
DEFAULT_OUT_DIR = ROOT / "results_runpod" / "phase19_growth_floor_search_v1"

POST_START = pd.Timestamp("2024-01-31")
POST_END = pd.Timestamp("2025-12-31")
INFLATION_START = pd.Timestamp("2022-01-31")
INFLATION_END = pd.Timestamp("2023-12-31")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 19 recovery growth-floor search.")
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--seed-result", type=Path, default=DEFAULT_SEED_RESULT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--trade-cost-bps", type=float, default=10.0)
    parser.add_argument("--cost-stress-bps", type=float, default=20.0)
    parser.add_argument("--save-top", type=int, default=16)
    parser.add_argument("--preset", choices=["standard", "aggressive"], default="standard")
    parser.add_argument("--daily-returns-path", type=Path, default=None)
    return parser.parse_args()


def load_benchmark(upstream_dir: Path):
    os.environ["PHASE17_STEP1_DIR"] = str(upstream_dir.resolve())
    path = ROOT / "scripts" / "run_phase18_nonleveraged_v2_benchmark.py"
    spec = importlib.util.spec_from_file_location("phase19_growth_floor_benchmark", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load benchmark module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase19_growth_floor_benchmark"] = module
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


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def summarize_period(returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, Any]:
    period = returns.loc[(returns.index >= start) & (returns.index <= end)].dropna().astype(float)
    if len(period) < 12:
        return {"months": int(len(period)), "sharpe": np.nan, "return": np.nan, "mdd": np.nan, "triple": False}
    annual_return = float(period.mean() * 12.0)
    annual_vol = float(period.std(ddof=1) * np.sqrt(12.0))
    sharpe = float(annual_return / annual_vol) if annual_vol > 0 else np.nan
    mdd = max_drawdown(period)
    return {
        "months": int(len(period)),
        "sharpe": sharpe,
        "return": annual_return,
        "mdd": mdd,
        "triple": bool(sharpe >= 1.0 and annual_return >= 0.10 and mdd >= -0.10),
    }


def target_margin(metrics: Dict[str, Any]) -> float:
    return min(
        float(metrics["sharpe"]) - 1.0,
        (float(metrics["return"]) - 0.10) / 0.10,
        (float(metrics["mdd"]) + 0.10) / 0.10,
    )


def candidate_configs(seed: Dict[str, Any], preset: str) -> List[Tuple[str, Dict[str, Any]]]:
    if preset == "aggressive":
        floors = [0.28, 0.36, 0.44, 0.52]
        min_floors = [0.05, 0.10]
        signal_floors = [0.000, 0.010, 0.020]
        signal_caps = [0.035, 0.055]
        stress_caps = [0.45, 0.65]
        both_positive = [True, False]
        min_activation = 0.0
    else:
        floors = [0.08, 0.12, 0.16, 0.20, 0.24]
        min_floors = [0.04]
        signal_floors = [0.015, 0.025, 0.035]
        signal_caps = [0.060, 0.085]
        stress_caps = [0.32, 0.45]
        both_positive = [True, False]
        min_activation = 0.10
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    candidates.append(("growth_floor_off_seed", clone_config(seed) or {}))
    for max_floor in floors:
        for min_floor in min_floors:
            for signal_floor in signal_floors:
                for signal_cap in signal_caps:
                    if signal_cap <= signal_floor:
                        continue
                    for stress_cap in stress_caps:
                        for require_both in both_positive:
                            cfg = clone_config(seed) or {}
                            cfg["growth_floor"] = {
                                "lookback": 3,
                                "require_policy_benign": True,
                                "require_both_positive": require_both,
                                "signal_floor": signal_floor,
                                "signal_cap": signal_cap,
                                "stress_floor": 0.05,
                                "stress_cap": stress_cap,
                                "drawdown_floor": 0.015,
                                "drawdown_cap": 0.080,
                                "vol_trigger": 0.85,
                                "vol_cap": 1.30,
                                "min_floor": min(min_floor, max_floor),
                                "max_floor": max_floor,
                                "min_activation": min_activation,
                            }
                            name = (
                                f"gf_{preset}_m{max_floor:.2f}_min{min_floor:.2f}_"
                                f"sf{signal_floor:.3f}_sc{signal_cap:.3f}_"
                                f"tc{stress_cap:.2f}_{'both' if require_both else 'either'}"
                            )
                            candidates.append((name, cfg))
    return candidates


def score_record(record: Dict[str, Any]) -> float:
    full_guard = bool(record["triple"]) and bool(record["cost_stress_triple"])
    post_return_gap = (float(record["post_return"]) - 0.10) / 0.10
    post_mdd_margin = (float(record["post_mdd"]) + 0.10) / 0.10
    return (
        (20.0 if full_guard else 0.0)
        + 2.0 * max(float(record["cost_stress_min_margin"]), -2.0)
        + 1.5 * max(post_return_gap, -2.0)
        + 0.5 * max(post_mdd_margin, -2.0)
        + 0.10 * float(record["post_sharpe"])
        + 0.05 * float(record["sharpe"])
    )


def safe_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in record.items() if not key.endswith("_obj")}


def write_summary(out_dir: Path, ranked: Sequence[Dict[str, Any]], trade_cost_bps: float, cost_stress_bps: float) -> None:
    best = ranked[0]
    full_triples = sum(1 for row in ranked if row["triple"])
    stress_triples = sum(1 for row in ranked if row["cost_stress_triple"])
    post_triples = sum(1 for row in ranked if row["post_triple"])
    lines = [
        "# Phase 19 Recovery Growth-Floor Search",
        "",
        f"- Candidates: {len(ranked)}",
        f"- Full {trade_cost_bps:.0f} bps triples: {full_triples}",
        f"- Full {cost_stress_bps:.0f} bps triples: {stress_triples}",
        f"- 2024-2025 standalone triples: {post_triples}",
        "",
        "## Best Candidate",
        "",
        f"- Label: `{best['label']}`",
        f"- 10 bps: Sharpe {best['sharpe']:.3f}, Return {best['return']:.2%}, MDD {best['mdd']:.2%}, Triple={bool(best['triple'])}",
        f"- {cost_stress_bps:.0f} bps: Sharpe {best['cost_stress_sharpe']:.3f}, Return {best['cost_stress_return']:.2%}, MDD {best['cost_stress_mdd']:.2%}, Triple={bool(best['cost_stress_triple'])}",
        f"- 2024-2025: Sharpe {best['post_sharpe']:.3f}, Return {best['post_return']:.2%}, MDD {best['post_mdd']:.2%}, Triple={bool(best['post_triple'])}",
        f"- 2022-2023: Sharpe {best['inflation_sharpe']:.3f}, Return {best['inflation_return']:.2%}, MDD {best['inflation_mdd']:.2%}, Triple={bool(best['inflation_triple'])}",
        f"- Growth-floor binding rate: {best['growth_floor_binding_rate']:.2%}",
        f"- Average growth-floor value: {best['avg_growth_floor_value']:.2%}",
        "",
        "## Top 10",
        "",
        "| Rank | Label | 10bps Sharpe | 10bps Return | 10bps MDD | 20bps Triple | 2024-2025 Return | 2024-2025 MDD | Score |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, row in enumerate(ranked[:10], start=1):
        lines.append(
            f"| {idx} | `{row['label']}` | {row['sharpe']:.3f} | {row['return']:.2%} | "
            f"{row['mdd']:.2%} | {bool(row['cost_stress_triple'])} | {row['post_return']:.2%} | "
            f"{row['post_mdd']:.2%} | {row['score']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The growth floor is causal: it uses only trailing sleeve returns, decision-time PIT regime probabilities, previous drawdown, and previous realized volatility.",
            "- A useful candidate must preserve the full-sample 10 bps and 20 bps triple target while improving 2024-2025 return without breaking MDD.",
            "- This is a structural recovery-participation experiment, not a final unbiased validation.",
        ]
    )
    (out_dir / "growth_floor_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.daily_returns_path is not None:
        os.environ["PHASE_DAILY_RETURNS_PATH"] = str(args.daily_returns_path.resolve())
    mod = load_benchmark(args.upstream_dir)
    seed = load_seed_config(args.seed_result, mod)
    ctx = mod.psa.build_context(args.out_dir, False, False)
    if ctx.pit_regime is None:
        raise RuntimeError("PIT regime is required for Phase 19 growth-floor search.")

    candidates = candidate_configs(seed, args.preset)
    records: List[Dict[str, Any]] = []
    print(f"[INFO] Candidate count: {len(candidates)}")
    for idx, (label, config) in enumerate(candidates, start=1):
        print(f"[RUN] {idx:03d}/{len(candidates):03d} {label}")
        returns, weights, diagnostics = simulate_config(mod, ctx, label, config, args.trade_cost_bps)
        metrics = mod.psa.evaluate_returns(returns, label)
        stress_returns, _, _ = simulate_config(mod, ctx, f"{label}_stress", config, args.cost_stress_bps)
        stress_metrics = mod.psa.evaluate_returns(stress_returns, f"{label}_stress")
        post = summarize_period(returns, POST_START, POST_END)
        inflation = summarize_period(returns, INFLATION_START, INFLATION_END)
        record: Dict[str, Any] = {
            "label": label,
            "family": "phase19_growth_floor",
            "sharpe": float(metrics["sharpe"]),
            "return": float(metrics["return"]),
            "mdd": float(metrics["mdd"]),
            "triple": bool(metrics["triple"]),
            "cost_stress_bps": float(args.cost_stress_bps),
            "cost_stress_sharpe": float(stress_metrics["sharpe"]),
            "cost_stress_return": float(stress_metrics["return"]),
            "cost_stress_mdd": float(stress_metrics["mdd"]),
            "cost_stress_triple": bool(stress_metrics["triple"]),
            "target_min_margin": target_margin(metrics),
            "cost_stress_min_margin": target_margin(stress_metrics),
            "post_sharpe": float(post["sharpe"]),
            "post_return": float(post["return"]),
            "post_mdd": float(post["mdd"]),
            "post_triple": bool(post["triple"]),
            "inflation_sharpe": float(inflation["sharpe"]),
            "inflation_return": float(inflation["return"]),
            "inflation_mdd": float(inflation["mdd"]),
            "inflation_triple": bool(inflation["triple"]),
            "growth_floor_active_rate": float((diagnostics["growth_floor_activation"] > 0.0).mean()) if "growth_floor_activation" in diagnostics else 0.0,
            "growth_floor_binding_rate": float(diagnostics["growth_floor_binding"].mean()) if "growth_floor_binding" in diagnostics else 0.0,
            "avg_growth_floor_value": float(diagnostics["growth_floor_value"].mean()) if "growth_floor_value" in diagnostics else 0.0,
            "avg_growth_budget": float(diagnostics["realized_avg_growth_budget"].mean()) if "realized_avg_growth_budget" in diagnostics else np.nan,
            "avg_bil": float(weights.get(ctx.bil_col, pd.Series(0.0, index=weights.index)).mean()) if ctx.bil_col in weights else np.nan,
            "config_json": json.dumps(config, sort_keys=True),
            "resolved_config_json": json.dumps(config, sort_keys=True),
            "returns_obj": returns,
            "weights_obj": weights,
            "diagnostics_obj": diagnostics,
        }
        record["score"] = score_record(record)
        records.append(record)

    ranked = sorted(
        records,
        key=lambda row: (
            1 if row["cost_stress_triple"] else 0,
            1 if row["triple"] else 0,
            float(row["score"]),
            float(row["post_return"]),
            float(row["cost_stress_min_margin"]),
        ),
        reverse=True,
    )
    safe_rows = [safe_record(row) for row in ranked]
    pd.DataFrame(safe_rows).to_csv(args.out_dir / "leaderboard.csv", index=False)
    (args.out_dir / "best_overlay_v2_nonlev.json").write_text(
        json.dumps(safe_rows[0], ensure_ascii=False, indent=2, default=mod.psa._json_default),
        encoding="utf-8",
    )
    mod.psa.save_top_traces(args.out_dir, ranked, args.save_top)
    write_summary(args.out_dir, ranked, args.trade_cost_bps, args.cost_stress_bps)

    best = ranked[0]
    print(
        f"[BEST] {best['label']} | 10bps Sharpe {best['sharpe']:.3f} Return {best['return']:.2%} "
        f"MDD {best['mdd']:.2%} | 20bpsTriple={bool(best['cost_stress_triple'])} | "
        f"PostReturn {best['post_return']:.2%} PostMDD {best['post_mdd']:.2%}"
    )
    print(f"[INFO] Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
