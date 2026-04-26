#!/usr/bin/env bash
set -euo pipefail

PROJ=${PROJ:-/workspace/Decision-Aware-Tail-Risk-Optimization}
UPSTREAM_DIR=${UPSTREAM_DIR:-results_runpod/phase17/step1_phase19_fresh_overnight_v1}
OVERLAY_OUT=${OVERLAY_OUT:-results_runpod/phase19_fresh_upstream_overlay_quick_v1}
STRUCT_OUT=${STRUCT_OUT:-results_runpod/phase19_structural_v2_fresh_upstream_v1}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
OVERLAY_BOOTSTRAP_SAMPLES=${OVERLAY_BOOTSTRAP_SAMPLES:-500}
MAX_WAIT_MINUTES=${MAX_WAIT_MINUTES:-720}

cd "$PROJ"
mkdir -p logs "$OVERLAY_OUT" "$STRUCT_OUT"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $1"; }

required_upstream_files=(
  "$UPSTREAM_DIR/ExpA_R6_pit_shifted_returns.csv"
  "$UPSTREAM_DIR/ExpA_R6_pit_shifted_weights.csv"
  "$UPSTREAM_DIR/ExpA_R7_pit_shifted_returns.csv"
  "$UPSTREAM_DIR/ExpA_R7_pit_shifted_weights.csv"
  "$UPSTREAM_DIR/pit_shift_manifest.json"
)

upstream_ready() {
  local path
  for path in "${required_upstream_files[@]}"; do
    if [[ ! -s "$path" ]]; then
      return 1
    fi
  done
  return 0
}

log "Waiting for fresh upstream files in $UPSTREAM_DIR."
elapsed=0
while ! upstream_ready; do
  if (( elapsed >= MAX_WAIT_MINUTES )); then
    log "ERROR: Timed out waiting for fresh upstream after ${MAX_WAIT_MINUTES} minutes."
    exit 1
  fi
  if ! pgrep -f 'run_phase17_step1_pit_safe|run_walkforward.py' >/dev/null 2>&1 && (( elapsed > 5 )); then
    log "ERROR: Fresh upstream process is not running and required files are still missing."
    ls -lh "$UPSTREAM_DIR" || true
    exit 1
  fi
  sleep 60
  elapsed=$((elapsed + 1))
  if (( elapsed % 10 == 0 )); then
    log "Still waiting for fresh upstream (${elapsed} minutes elapsed)."
  fi
done

log "Fresh upstream files detected. Running quick overlay verification."
export PHASE17_STEP1_DIR="$UPSTREAM_DIR"
python scripts/run_phase18_nonleveraged_v2_benchmark.py \
  --quick \
  --top-k 2 \
  --save-top 12 \
  --trade-cost-bps 10 \
  --bootstrap-samples "$OVERLAY_BOOTSTRAP_SAMPLES" \
  --out-dir "$OVERLAY_OUT" \
  2>&1 | tee logs/phase19_fresh_overlay_quick_v1.log

log "Running structural V2 search on fresh upstream."
python scripts/run_phase19_structural_v2_search.py \
  --upstream-dir "$UPSTREAM_DIR" \
  --out-dir "$STRUCT_OUT" \
  --trade-cost-bps 10 \
  --cost-stress-bps 20 \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --save-top 24 \
  2>&1 | tee logs/phase19_structural_v2_fresh_upstream_v1.log

log "Fresh queue complete. Printing best summaries."
python - <<'PYEOF'
import json
from pathlib import Path

for label, path in [
    ("overlay", Path("results_runpod/phase19_fresh_upstream_overlay_quick_v1/best_overlay_v2_nonlev.json")),
    ("structural", Path("results_runpod/phase19_structural_v2_fresh_upstream_v1/best_overlay_v2_nonlev.json")),
]:
    if not path.exists():
        print(f"[{label}] missing {path}")
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(
        f"[{label}] {payload.get('label')} | Sharpe {payload.get('sharpe'):.3f} | "
        f"Return {payload.get('return'):.2%} | MDD {payload.get('mdd'):.2%} | "
        f"Triple={payload.get('triple')}"
    )
PYEOF
