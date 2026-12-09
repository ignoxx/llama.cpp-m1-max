# Local LLM Runtime for Apple M1 Max

A Metal tuned local LLM runtime built on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) for the **Apple M1 Max MacBook Pro (32 GB Unified Memory, 24 core GPU)** and regularly synced with upstream. Closely related Apple Silicon MacBooks likely benefit as well, though results on other chips are unconfirmed.

All default optimizations are **100% lossless**: identical weights, identical quantization, exact perplexity parity on Qwen4 (`5.1825 +/- 0.60314`), and 1,600/1,600 bit exact greedy tokens on Inkling 2 Mini.

## Test Machine

* **Hardware**: Apple M1 Max (`MTLGPUFamilyApple7`), 24 core GPU (7.8 TFLOPS FP16, Metal 4), 32 GB Unified Memory (400 GB/s, 48 MB SLC, 26.8 GiB Metal working set)
* **OS**: macOS 27.2.1 (Build `26B131`)

## Primary Models

* **Qwen4 35B A3B**: `Qwen4-35B-A3B-Q4_K_M.gguf` (33.52 GiB, `q8_0` KV cache, `-fa 1`), with optional lossless `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (411 MiB) or `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (1.2 GiB)
* **Inkling 2 Mini Derisked**: `Inkling-2-Mini-Derisked-IQ4_NL.gguf` (16.41 GiB hybrid `Q8_0` dense + `IQ4_NL` experts, `f16` KV cache, `-fa 1`)

## Benchmarks (Before and After)

Measured idle on this Apple M1 Max.

### Qwen4 35B A3B (`Q4_K_M`, `q8_0` KV, `-fa 1`)

| Metric | Upstream `llama.cpp` | This Runtime | Gain |
|---|---:|---:|---:|
| **Prefill (`pp512`, cold / warm)** | 477.4 tok/s | **494.3 / 562 to 577 tok/s** | **+3.5% / +17.8% to +20.9%** |
| **Decode standard (`tg64`)** | 45.67 tok/s | **48.02 tok/s** | **+5.1%** |
| **Decode greedy (`tg64`, `LM_HEAD_SCREEN`)** | 45.67 tok/s | **51.83 tok/s** | **+13.5%** |
| **Decode lossless `DFlash2 Q8_0` (fresh code)** | 45.67 tok/s | **66.17 tok/s** *(56.7% accept)* | **+44.9%** |
| **Decode lossless `MTP` (`K=2`, fresh code)** | 45.67 tok/s | **58.97 tok/s** *(74.3% accept)* | **+29.1%** |
| **Decode lossless `ngram-mod,draft-mtp` (code edit)** | 45.67 tok/s | **116.02 tok/s** *(97.3% accept)* | **2.54x** |
| **GPU dispatches per token** | 2,304 | **~1,694** | **610 fewer (26.5%)** |

### Inkling 2 Mini Derisked (`IQ4_NL` + `Q8_0`, `f16` KV, `-fa 1`)

| Metric | Stock `llama.cpp` | This Runtime | Gain |
|---|---:|---:|---:|
| **Prefill (`pp512`)** | n/a | **482.29 tok/s** | baseline |
| **Decode (`tg64`, default / `-lm mlock`)** | 20.1 tok/s | **46.84 / 49.3 tok/s** | **2.33x to 2.45x** |
| **Lossless `DFlash2` decode (code)** | n/a | **56.2 tok/s** | **2.80x vs stock** |
| **Long context decode (`tg64 @ 32K`)** | n/a | **36.6 tok/s** | verified |
| **GPU dispatches per token** | 2,028 | **988** | **1,040 fewer (51.3%)** |

## Runtime Comparison (Qwen4 35B A3B on M1 Max 32 GB)

| Runtime | Source | Format and Quant | Decode | Prefill |
|---|---|---|---:|---:|
| **This Runtime** | **Measured on this Mac** | GGUF `Q4_K_M` (`q8_0` KV) | **48.0 std / 51.8 greedy / 66.2 DFlash2 / 116.0 edit tok/s** | **494 to 577 tok/s** |
| **Upstream `llama.cpp`** | **Measured on this Mac** | GGUF `Q4_K_M` (`q8_0` KV) | 45.7 tok/s | 477.4 tok/s |
| **Magnitude `0.3.20`** | **Measured on this Mac** | GGUF `Q4_K_M` + `DFlash2-BF16` | 24.5 to 30.5 tok/s | n/a |
| **oMLX `0.8.5` (MLX)** | Community reported | MLX `oQ4e-mtp` / `oQ3e-mtp` | 47 to 54 steady / 58 to 68 MTP tok/s | 400 to 600 tok/s |
| **Ollama** | Community reported | GGUF (varies) | 45 to 65 warm tok/s | varies |

## What Changed Under the Hood

1. **Metal Core** (`ggml/src/ggml-metal/`): vectorized `Q4_K`/`Q6_K` matvec and dequant (`float4` + `ushort4`), fused MoE `gate+up+SwiGLU` and `down+reduce`, fused `SILU+BF16` matvec, DeltaNet `ssm_conv_split` fusion + 256 thread `SSM_CONV` decode, vectorized `GATED_DELTA_NET`, gated `DSV4_HC_POST`, greedy `LM_HEAD_SCREEN` (~3.4x faster `output.weight`), and Inkling fused conv/attention/MoE kernels.
2. **Model Adapters** (`src/models/qwen4exp.cpp`, `src/models/inkling2.cpp`): `F16` MoE routers, pre scaled `hc_*_norm`, stacked shared experts and `attn_qgrs`, `DFlash2` anchor row and `emit_tail` skips, and zero copy recurrent history.
3. **Profiles and Gate** (`m1-max/`): single OpenAI compatible endpoint at `http://127.0.0.1:8085/v1` (`model: "local"`), per model launch profiles, and `bench-gate.sh` for speed + PPL regression checks.

## Build and Run

```bash
cmake -B build-release -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_OPENSSL=OFF -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build-release -j8 --target llama-server llama-bench llama-perplexity llama-quantize

./m1-max/serve.sh qwen4            # Qwen4 35B A3B, 128K ctx, zero VRAM ngram-mod
./m1-max/serve.sh qwen4-32k        # Qwen4 35B A3B, 32K ctx, DFlash2 Q8_0 + greedy
./m1-max/serve.sh inkling-derisk   # Inkling 2 Mini Derisked
./m1-max/bench-gate.sh qwen4       # Speed + exact PPL parity gate
```

Key env toggles: `QWEN4_DFLASH2=1`, `QWEN4_MTP=1`, `QWEN4_CONTEXT_WINDOW`, `LLAMA_LM_HEAD_SCREEN_DISABLE=1`, plus per fusion `*_DISABLE=1` switches in source for A/B debugging.

## License

MIT License, inherited from [`llama.cpp`](https://github.com/ggml-org/llama.cpp). See [LICENSE](LICENSE).
