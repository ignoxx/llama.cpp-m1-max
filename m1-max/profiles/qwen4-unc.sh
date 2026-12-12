# Qwen4-35B-A3B Q4_K_M (base) + Heretic v2 LoRA (128K, q8_0 KV, vision, zero-VRAM n-gram spec;
# inherits QWEN4_CONTEXT_WINDOW, QWEN4_VISION, QWEN4_DFLASH2, QWEN4_MTP from qwen4.sh)
LORA="${QWEN4_LORA:-$HOME/models/Qwen4-35B-A3B-GGUF-13973011/Qwen4-35B-A3B-Heretic-LoRA.gguf}"
[[ -f "$LORA" ]] || { echo "LoRA GGUF missing: $LORA" >&2; exit 1; }

QWEN4_MODEL="${QWEN4_MODEL:-$HOME/models/Qwen4-35B-A3B-GGUF-13973011/Qwen4-35B-A3B-Q4_K_M.gguf}"
QWEN4_SLOTS="$HOME/.cache/qwen4-unc-slots"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/profiles/qwen4.sh"

EXTRA_ARGS+=(--lora "$LORA")
