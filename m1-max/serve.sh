#!/usr/bin/env bash
# Unified M1 Max model launcher.
# Usage: ./m1-max/serve.sh <profile> [extra llama-server args...]
# Profiles live in ./m1-max/profiles/<profile>.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="$REPO_ROOT/build-release/bin/llama-server"

PROFILE="${1:-}"
[[ -n "$PROFILE" ]] || { echo "Usage: $0 <profile> [extra args...]" >&2; exit 1; }
shift

PROFILE_FILE="$SCRIPT_DIR/profiles/${PROFILE}.sh"
[[ -f "$PROFILE_FILE" ]] || { echo "Unknown profile: $PROFILE (expected $PROFILE_FILE)" >&2; exit 1; }
[[ -x "$BIN" ]] || { echo "Missing $BIN — build build-release first." >&2; exit 1; }

for port in 8081 8084 8085 8086 8087; do
  if lsof -tiTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port active. Finish requests and stop the current model before starting $PROFILE." >&2
    exit 1
  fi
done

HOST="${LOCALAI_HOST:-127.0.0.1}"
PORT="${LOCALAI_PORT:-8085}"
ALIAS="${LOCALAI_ALIAS:-local}"
MODEL=""
EXTRA_ARGS=()

# shellcheck source=/dev/null
source "$PROFILE_FILE"

[[ -n "$MODEL" && -f "$MODEL" ]] || { echo "Model GGUF missing: ${MODEL:-<unset>}" >&2; exit 1; }

export HF_HUB_OFFLINE=1
echo "Starting [$PROFILE] -> http://${HOST}:${PORT}/v1 (model: ${ALIAS})"
exec "$BIN" \
  -m "$MODEL" \
  --alias "$ALIAS" \
  --host "$HOST" --port "$PORT" \
  --jinja -ngl 99 -fa on --poll 0 --no-ui \
  "${EXTRA_ARGS[@]}" \
  "$@"
