# Swift-Qwen4-35B-A3B IQ4_XS + Heretic v2 (128K, q8_0 KV, vision, DFlash-2 + n-gram spec;
# prefers baked Heretic GGUF to avoid the -30% runtime LoRA prefill penalty, falling back to --lora)
BAKED_HERETIC="${QWEN4_HERETIC_MODEL:-$HOME/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic.gguf}"
QWEN4_SLOTS="$HOME/.cache/qwen4-unc-slots"

if [[ -f "$BAKED_HERETIC" && -z "${QWEN4_LORA:-}" ]]; then
  QWEN4_MODEL="$BAKED_HERETIC"
  # shellcheck source=/dev/null
  source "$SCRIPT_DIR/profiles/qwen4.sh"
else
  LORA="${QWEN4_LORA:-$HOME/models/Qwen4-35B-A3B-GGUF-13973011/Qwen4-35B-A3B-Heretic-LoRA.gguf}"
  [[ -f "$LORA" ]] || { echo "LoRA GGUF missing: $LORA" >&2; exit 1; }
  # shellcheck source=/dev/null
  source "$SCRIPT_DIR/profiles/qwen4.sh"
  EXTRA_ARGS+=(--lora "$LORA")
fi
