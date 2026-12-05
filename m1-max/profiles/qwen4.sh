# Qwen4-35B-A3B Q4_K_M (128K, q8_0 KV, zero-VRAM n-gram spec; set QWEN4_MTP=1 to add 1.2G MTP draft)
MODEL="$HOME/models/Qwen4-35B-A3B-GGUF-13973011/Qwen4-35B-A3B-Q4_K_M.gguf"
MTP_MODEL="$HOME/models/Qwen4-35B-A3B-GGUF-13973011/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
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

if [[ "${QWEN4_MTP:-0}" != "0" && -f "$MTP_MODEL" ]]; then
  EXTRA_ARGS+=(
    -md "$MTP_MODEL"
    --spec-type ngram-mod,draft-mtp
    --spec-draft-n-max 2
    -ngld 99
  )
else
  EXTRA_ARGS+=(
    --spec-type ngram-mod
  )
fi
