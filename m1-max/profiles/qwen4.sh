# Swift-Qwen4-35B-A3B GSQ-RCO-IQ3_S (15.47 GiB Metal + 10.73 GiB IQ4_NL PLE on CPU/SSD,
# 64K default ctx [override via QWEN4_CONTEXT_WINDOW=131072], q8_0 KV, vision, 411 MB Q8_0 DFlash-2 + n-gram spec;
# disable drafter with QWEN4_DFLASH2=0, or disable vision with QWEN4_VISION=0)
MODEL="${QWEN4_MODEL:-$HOME/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
MMPROJ="$HOME/models/Qwen4-35B-A3B-GGUF-13973011/mmproj-Qwen4-35B-A3B-BF16.gguf"
DFLASH2_MODEL="$HOME/models/Qwen4-35B-A3B-GGUF-13973011/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
MTP_MODEL="$HOME/models/Qwen4-35B-A3B-GGUF-13973011/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
SLOTS="${QWEN4_SLOTS:-$HOME/.cache/qwen4-slots}"
mkdir -p "$SLOTS"

# Selective prefill_f16 (Q5_K/Q6_K only, +1.42 GiB -> ~18.7 GiB total Metal with vision + DFlash-2 + 64K ctx):
# boosts long-context prefill without pushing near M1 Max's 24.96 GiB Metal cap.
export LLAMA_M1_PREFILL_F16_Q8_DISABLE="${LLAMA_M1_PREFILL_F16_Q8_DISABLE:-1}"

EXTRA_ARGS=(
  --fit off
  -c "${QWEN4_CONTEXT_WINDOW:-65536}" -np 1 -b 2048 -ub 512
  -ctk q8_0 -ctv q8_0
  --cache-ram 0
  --slot-save-path "$SLOTS"
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.2
)

if [[ "${QWEN4_VISION:-1}" != "0" && -f "$MMPROJ" ]]; then
  EXTRA_ARGS+=(--mmproj "$MMPROJ")
fi

if [[ "${QWEN4_DFLASH2:-1}" != "0" && -f "$DFLASH2_MODEL" ]]; then
  export LLAMA_DFLASH2_DCUT="${LLAMA_DFLASH2_DCUT:-0}"
  EXTRA_ARGS+=(
    -md "$DFLASH2_MODEL"
    --spec-type ngram-mod,draft-dflash2
    --spec-draft-n-max "${QWEN4_DFLASH2_N:-5}"
    --spec-draft-p-min 0
    -ngld 99
  )
elif [[ "${QWEN4_MTP:-0}" != "0" && -f "$MTP_MODEL" ]]; then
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
