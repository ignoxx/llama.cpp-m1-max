# Inkling 2 Mini IQ4_NL (128K, f16 KV, n-gram spec; optional INKLING_DFLASH2=1 / INKLING_TURBO=1|2)
MODEL="${INKLING_MODEL_PATH:-$HOME/models/Inkling-2-Mini-IQ4_NL-db61c5b4/Inkling-2-Mini-IQ4_NL.gguf}"
SLOTS="$HOME/.cache/inkling-slots"
mkdir -p "$SLOTS"

KV="${INKLING_KV_TYPE:-f16}"
SPEC=(--spec-type ngram-mod --spec-draft-n-max 8 --spec-draft-n-min 4)
if [[ "${INKLING_DFLASH2:-0}" == 1 ]]; then
  DRAFT="$HOME/models/hf/Inkling-2-Mini-DFlash2/Inkling-2-Mini-DFlash2-q8_0.gguf"
  [[ -f "$DRAFT" ]] || { echo "DFlash2 draft missing: $DRAFT" >&2; exit 1; }
  SPEC=(-md "$DRAFT" -ngld 99 --spec-type ngram-mod,draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0.0)
fi
if [[ "${INKLING_TURBO:-0}" != 0 ]]; then
  export LLAMA_INKLING_TURBO="${INKLING_TURBO}"
fi

EXTRA_ARGS=(
  -c "${INKLING_CONTEXT_WINDOW:-131072}" -np 1 -b 2048 -ub 1024
  -ctk "$KV" -ctv "$KV"
  "${SPEC[@]}"
  -cram 4096 -cms 2048 --slot-save-path "$SLOTS"
  --temp 1.0 --top-p 0.95 --top-k 20
)
