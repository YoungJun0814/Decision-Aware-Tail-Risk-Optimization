#!/bin/bash
set -euo pipefail

PROJ=/workspace/Decision-Aware-Tail-Risk-Optimization
OUT_DIR=${OUT_DIR:-results_runpod/phase17/step1}
R6_LABEL=${R6_LABEL:-R6_13_e2e_pit_shifted_safe}
R7_LABEL=${R7_LABEL:-R7_13_offline_ea_pit_shifted_safe}
RUN_START_DATE=${RUN_START_DATE:-2007-07-01}
RUN_END_DATE=${RUN_END_DATE:-2026-01-01}
OOS_START=${OOS_START:-2016-07-01}
TEST_WINDOW_MONTHS=${TEST_WINDOW_MONTHS:-24}
RUN_BATCH_SIZE=${RUN_BATCH_SIZE:-32}

cd "$PROJ"

mkdir -p logs "$OUT_DIR" results/walkforward

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $1"; }

log "Regenerating thesis-safe upstream sleeves (Phase 17 Step 1 base ExpA only)."

if ! python - <<'PYEOF'
import importlib.util

required = ["numpy", "pandas", "tqdm", "yfinance", "sklearn", "hmmlearn"]
missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
if missing:
    raise SystemExit("missing:" + ",".join(missing))
PYEOF
then
  log "Installing missing Python packages for thesis-safe upstream run."
  python -m pip install numpy pandas tqdm yfinance scikit-learn hmmlearn
fi

PYTHONUNBUFFERED=1 python -u run_walkforward.py \
  --model_type transformer --dist_type t --e2e_regime --assets_13 \
  --scaler-type expanding --pit_hmm \
  --start-date "$RUN_START_DATE" \
  --end-date "$RUN_END_DATE" \
  --oos-start "$OOS_START" \
  --test-window-months "$TEST_WINDOW_MONTHS" \
  --batch_size "$RUN_BATCH_SIZE" \
  --no_nfci \
  --label "$R6_LABEL" \
  2>&1 | tee "logs/phase17_step1_pit_safe_R6.log"

cp "results/walkforward/${R6_LABEL}_port_returns.csv" "$OUT_DIR/ExpA_R6_pit_shifted_returns.csv"
cp "results/walkforward/${R6_LABEL}_port_weights.csv" "$OUT_DIR/ExpA_R6_pit_shifted_weights.csv"
cp "results/walkforward/${R6_LABEL}_port_returns.csv" "$OUT_DIR/ExpA_R6_returns.csv"
cp "results/walkforward/${R6_LABEL}_port_weights.csv" "$OUT_DIR/ExpA_R6_weights.csv"

PYTHONUNBUFFERED=1 python -u run_walkforward.py \
  --model_type transformer --dist_type t --ea_midas --assets_13 \
  --scaler-type expanding --pit_hmm \
  --start-date "$RUN_START_DATE" \
  --end-date "$RUN_END_DATE" \
  --oos-start "$OOS_START" \
  --test-window-months "$TEST_WINDOW_MONTHS" \
  --batch_size "$RUN_BATCH_SIZE" \
  --no_nfci \
  --label "$R7_LABEL" \
  2>&1 | tee "logs/phase17_step1_pit_safe_R7.log"

cp "results/walkforward/${R7_LABEL}_port_returns.csv" "$OUT_DIR/ExpA_R7_pit_shifted_returns.csv"
cp "results/walkforward/${R7_LABEL}_port_weights.csv" "$OUT_DIR/ExpA_R7_pit_shifted_weights.csv"
cp "results/walkforward/${R7_LABEL}_port_returns.csv" "$OUT_DIR/ExpA_R7_returns.csv"
cp "results/walkforward/${R7_LABEL}_port_weights.csv" "$OUT_DIR/ExpA_R7_weights.csv"

python - <<'PYEOF'
import json
import os
from pathlib import Path

out_dir = Path(os.environ.get("OUT_DIR", "results_runpod/phase17/step1"))
manifest = {
    "pipeline": "phase17_step1_base_expA",
    "safe_variant": "pit_decision_time_shifted_model_inputs",
    "r6_label": os.environ.get("R6_LABEL", "R6_13_e2e_pit_shifted_safe"),
    "r7_label": os.environ.get("R7_LABEL", "R7_13_offline_ea_pit_shifted_safe"),
    "stored_files": {
        "r6_returns": "ExpA_R6_pit_shifted_returns.csv",
        "r6_weights": "ExpA_R6_pit_shifted_weights.csv",
        "r7_returns": "ExpA_R7_pit_shifted_returns.csv",
        "r7_weights": "ExpA_R7_pit_shifted_weights.csv",
    },
    "timing_notes": {
        "model_and_kd_regime_alignment": "Decision-time t-1 PIT regime rows are used for month-t training and inference.",
        "postprocessing_regime_alignment": "Vol-target postprocessing still uses same-month aligned regime rows because the postprocessor applies its own t-1 lag internally.",
        "warmup_policy": "Missing pre-start PIT rows are neutral-filled without future backfill.",
    },
}
(out_dir / "pit_shift_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
PYEOF

python scripts/validate_thesis_safe_coverage.py \
  --run-end-date "$RUN_END_DATE" \
  --upstream-dir "$OUT_DIR"

log "Saved thesis-safe upstream sleeves to $OUT_DIR."
