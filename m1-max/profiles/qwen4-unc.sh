# Swift-Qwen4-35B-A3B Q4_0-exps + Heretic v2 (128K, q8_0 KV, vision, DFlash-2 + n-gram spec;
# prefers baked Q4_0-exps Heretic GGUF for fastest M1 Max prefill/decode, falling back to IQ4_XS or --lora)
BAKED_Q4_0="$HOME/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-Q4_0-Heretic.gguf"
BAKED_IQ4_XS="$HOME/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic.gguf"
BAKED_HERETIC="${QWEN4_HERETIC_MODEL:-$([[ -f "$BAKED_Q4_0" ]] && echo "$BAKED_Q4_0" || echo "$BAKED_IQ4_XS")}"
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
