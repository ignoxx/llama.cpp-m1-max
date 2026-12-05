# Qwen4-35B-A3B Q4_K_M (128K, q8_0 KV, lazy n-gram SSD)
MODEL="$HOME/models/Qwen4-35B-A3B-GGUF-13973011/Qwen4-35B-A3B-Q4_K_M.gguf"
SLOTS="$HOME/.cache/qwen4-slots"
mkdir -p "$SLOTS"

EXTRA_ARGS=(
  --fit off
  -c "${QWEN4_CONTEXT_WINDOW:-131072}" -np 1 -b 2048 -ub 512
  -ctk q8_0 -ctv q8_0
  --cache-ram 0
  --slot-save-path "$SLOTS"
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
)
