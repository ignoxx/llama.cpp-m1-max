#!/usr/bin/env bash
# M1 Max multi-model benchmark & quality gate for our unified llama.cpp runtime.
# Usage:
#   ./m1-max/bench-gate.sh              # bench all available local models
#   ./m1-max/bench-gate.sh qwen4        # bench only qwen4
#   ./m1-max/bench-gate.sh inkling      # bench only inkling-derisked
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="$REPO_ROOT/build-release/bin"
BENCH="$BIN_DIR/llama-bench"
PPL="$BIN_DIR/llama-perplexity"

[[ -x "$BENCH" ]] || { echo "Missing $BENCH — build build-release first." >&2; exit 1; }

if lsof -tiTCP:8085 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "WARNING: port 8085 is active (a server is holding unified memory). Results may be lower than idle." >&2
fi

FILTER="${1:-all}"

run_inkling() {
  local m="$HOME/models/Inkling-2-Mini-Derisked-IQ4_NL/Inkling-2-Mini-Derisked-IQ4_NL.gguf"
  [[ -f "$m" ]] || { echo "[skip] inkling-derisked not found at $m"; return 0; }
  echo "=== Inkling-2-Mini-Derisked (IQ4_NL) ==="
  "$BENCH" -m "$m" -p 512 -n 64 -r 3 -fa 1
  if [[ -x "$PPL" ]]; then
    "$PPL" -m "$m" -f "$REPO_ROOT/README.md" -c 512 --chunks 2 -fa on 2>&1 | grep -E "Final estimate|\[1\]"
  fi
}

run_qwen4() {
  local m="$HOME/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
  [[ -f "$m" ]] || { echo "[skip] qwen4 not found at $m"; return 0; }
  echo "=== Swift-Qwen4-35B-A3B (GSQ-RCO-IQ3_S, q8_0 KV) ==="
  "$BENCH" -m "$m" -p 512 -n 64 -r 3 -fa 1 -ctk q8_0 -ctv q8_0
  if [[ -x "$PPL" ]]; then
    "$PPL" -m "$m" -f "$REPO_ROOT/README.md" -c 512 --chunks 2 -fa on -ctk q8_0 -ctv q8_0 2>&1 | grep -E "Final estimate|\[1\]"
  fi
}

run_lfm_unc() {
  local m="$HOME/models/LFM2.5-24B-A2B-Uncensored-Q6_K/LFM2.5-24B-A2B-Uncensored-AD-Q6_K.gguf"
  [[ -f "$m" ]] || { echo "[skip] lfm-unc not found at $m"; return 0; }
  echo "=== LFM2.5-24B-A2B-Uncensored (Q6_K) ==="
  "$BENCH" -m "$m" -p 512 -n 64 -r 3 -fa 1
}

case "$FILTER" in
  all)     run_inkling; run_qwen4; run_lfm_unc ;;
  inkling) run_inkling ;;
  qwen4)   run_qwen4 ;;
  lfm-unc) run_lfm_unc ;;
  *)       echo "Unknown filter: $FILTER (use: all | inkling | qwen4 | lfm-unc)" >&2; exit 1 ;;
esac
