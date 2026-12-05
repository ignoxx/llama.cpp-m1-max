# LFM2.5-24B-A2B Uncensored AD-Q6_K (128K, f16 KV, n-gram spec)
MODEL="$HOME/models/LFM2.5-24B-A2B-Uncensored-Q6_K/LFM2.5-24B-A2B-Uncensored-AD-Q6_K.gguf"

EXTRA_ARGS=(
  -c "${LFM_CONTEXT_WINDOW:-131072}" -np 1 -b 2048 -ub 1024
  -ctk f16 -ctv f16
  --spec-type ngram-mod
  -cram 4096
  --temp 0.1 --top-k 50
)
