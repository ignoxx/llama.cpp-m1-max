# llama.cpp — Apple M1 Max (32 GB / 24-Core GPU) Edition

> **Unified Metal-fused `llama.cpp` runtime** tuned for **Apple M1 Max (24-core GPU, 32 GB unified memory, 400 GB/s, 48 MB SLC)** across **Qwen4-35B-A3B**, **Inkling 2 Mini**, and **LFM2.5-24B-A2B**.
>
> All default-on optimizations are **100% lossless**: identical weights, quantization, and perplexity (`Qwen4 2-chunk PPL = 8.3761 +/- 1.02484`, exact 5-digit parity; `Inkling 2 Mini` 1,600/1,600 bit-exact greedy tokens). Lossy options are opt-in only.

## Architecture (3 Layers)

1. **Layer 1 — General M1 Max Metal Core** (`ggml/src/ggml-metal/`): Fused & vectorized Metal kernels that benefit all models (`Q4_K`/`Q6_K` vectorized matvec & MoE fusions, `SILU+BF16` matvec, `LM_HEAD_SCREEN`, `SSM_CONV` 256-thread decode, `GATED_DELTA_NET` `float4`, `fa_gqa`).
2. **Layer 2 — Thin Model Adapters** (`src/models/qwen4exp.cpp`, `src/models/inkling2.cpp`): Architecture-specific load-time transforms & graph cleanups, gated behind env toggles.
3. **Layer 3 — Profiles & Tooling** (`m1-max/serve.sh`, `m1-max/profiles/*.sh`, `m1-max/bench-gate.sh`): Single `http://127.0.0.1:8085/v1` launcher (`model: "local"`), per-model profiles, and benchmark/PPL gate.

## Target Machine

| Spec | Value |
|---|---|
| **Chip** | Apple M1 Max (`MTLGPUFamilyApple7`) |
| **GPU** | 24-core GPU (7.8 TFLOPS FP16, 48 MB System-Level Cache) |
| **Memory** | 32 GB Unified Memory (400 GB/s, 26.8 GiB Metal working set) |
| **Primary Workload** | Long-context local coding & agentic inference (up to 128K ctx) with lossless speculative decoding |

## Performance

### Qwen4-35B-A3B (`Q4_K_M`, `q8_0` KV, `-fa 1`)

| Benchmark | Upstream (`2b11d5586`) | This fork (`main`) | Gain |
|---|---:|---:|---:|
| **Prefill (`pp512`, warm)** | 477.4 t/s | **562–577 t/s** | **+17.8% – +20.9%** |
| **Decode — standard (`tg64`)** | 45.67 t/s | **47.55 t/s** | **+4.1%** |
| **Decode — greedy (`tg64`, `LM_HEAD_SCREEN`)** | 45.67 t/s | **51.75 t/s** | **+13.3%** |
| **Decode — lossless MTP (`draft-mtp K=2`, fresh code)** | 45.67 t/s | **58.97 t/s** *(74.3% accept)* | **+29.1%** |
| **Decode — lossless `ngram-mod,draft-mtp` (code edit)** | 45.67 t/s | **116.02 t/s** *(97.3% accept)* | **+154% (2.54×)** |
| **GPU dispatches / decode token** | 2,304 | **~1,784** | **−520 (−22.6%)** |

### Inkling 2 Mini (`-fa 1 -ngl 99 -lm mlock`)

| Benchmark | Stock `llama.cpp` | Pre-tuning fork (`115b307eb`) | This fork (`main`) |
|---|---:|---:|---:|
| **Short-ctx decode (`tg64`, IQ4_NL experts + Q8_0 dense)** | 20.1 t/s | 43.7 t/s | **49.3 t/s** |
| **Short-ctx decode (`tg64`, full IQ4_NL, 14.56 GiB)** | — | — | **50.1 t/s** |
| **DFlash2 speculative decode, code prompt** | — | — | **56.2 t/s** |
| **Long-ctx decode (`tg64 @ 32K`, f16 KV)** | — | 33.6 t/s | **36.6 t/s** ¹ |
| **Long-ctx verify (`pp8 @ 32K`, f16 KV)** | — | 84.3 t/s | **88.5 t/s** ¹ |

¹ Measured at `b2ab871a8`. GPU dispatches per decode token: **2,028 → 988**.

## Key Optimizations

**Layer 1 — General Metal Kernels & Fusions**
- **Vectorized `Q4_K` & `Q6_K` matvec / dequant**: 128-bit `float4` activation loads, 64-bit `ushort4` / `ushort2` quant loads, hardware `dot()`, and vectorized `dequantize_q4_K` (`uchar4` + `float4` FMA).
- **Fused MoE `Q4_K` `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU)`**: Zero extra RAM, reads activations once (`GGML_METAL_FUSION_MUL_MAT_ID_SWIGLU`).
- **Fused MoE `Q6_K`/`Q4_K` `MUL_MAT_ID(down_exps) + MOE_REDUCE`**: Eliminates intermediate `[n_embd, 8]` writes; `Q4_K` `nb==2` runs 2 experts/simdgroup for 100% SIMD utilization (`GGML_METAL_FUSION_MUL_MAT_ID_REDUCE`).
- **Fused `UNARY(SILU) + MUL_MAT(BF16)`**: Inline SiLU in BF16 decode matvec (`NR0=2, NSG=4`, `GGML_METAL_FUSION_SILU_MUL_MAT`).
- **`SSM_CONV` 256-thread decode dispatch**: Fixes 1-thread-per-threadgroup decode dispatch (3.1% → 100% SIMD utilization) for DeltaNet/Mamba/LFM2.
- **Vectorized `GATED_DELTA_NET` (`NSG=4`, `S_v=128`)**: 128-bit `float4` state/K/Q loads & stores and register-cached `K`.
- **Gated `DSV4_HC_POST`**: Inline `2 * sigmoid(inject)` in Metal & CPU (`−160` dispatches/tok on Qwen4).
- **`BF16` few-row MMA threshold lowered `4 → 3`**: Cuts `pp3` verify latency (`75.2 → 80.0 tok/s`).
- **`LM_HEAD_SCREEN` (`Q8_0` & `Q6_K`)**: 1-bit popcount screen + exact rescore of top candidates (~3.4× faster `output.weight`: `1.52 ms → 0.45 ms`), strictly gated to greedy argmax (`n_tokens <= 8`).
- **Inkling 2 Mini fused kernels**: `MUL_MAT_ID + GLU (SITU)`, `MOE_DOWN_CONV`, `ATTN_OUT_CONV`, `SSM_CONV_STEP_NORM`, `REL_BIAS_TABLE`, `depth_mix/gate_mix + norm`, `rms_norm_pair`, `UNARY(sigmoid) + MUL`, `fa_gqa`, indirect MoE verify.

**Layer 2 — Model Adapters (Load-time & Graph)**
- **Qwen4 (`qwen4exp.cpp`)**: MoE router `F32 → F16` (`−42 MB/tok`), pre-scaled `hc_*_norm` (`1/hc`, bit-exact, `−80` `SCALE` dispatches/tok), stacked `ffn_gate_up_shexp` (`−40` dispatches/tok), and MTP catch-up `output.weight` skip when `n_outputs == 0`.
- **Inkling 2 (`inkling2.cpp`)**: Stacked `attn_qgrs`, F16 loop controllers & MoE router, zero-copy recurrent history, prefill output trim.

## Build & Run (macOS / Apple Silicon)

```bash
cmake -B build-release -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_OPENSSL=OFF -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build-release -j8 --target llama-server llama-bench llama-perplexity llama-quantize
```

Launch any configured profile on `http://127.0.0.1:8085/v1` (`model: "local"`):

```bash
./m1-max/serve.sh qwen4              # Qwen4-35B-A3B Q4_K_M (zero-VRAM ngram-mod spec; QWEN4_MTP=1 for native MTP)
./m1-max/serve.sh inkling-derisk     # Inkling 2 Mini Derisked
./m1-max/serve.sh lfm-unc            # LFM2.5-24B-A2B Uncensored Q6_K
./m1-max/bench-gate.sh qwen4         # Benchmark + PPL parity gate
```

## Runtime Switches (A/B & Debugging)

All are env vars. Set to `1` unless noted.

| Disable a default-on optimization | |
|---|---|
| `GGML_METAL_MMID_SWIGLU_DISABLE` | fused `Q4_K` `MUL_MAT_ID(gate+up) + SwiGLU` |
| `GGML_METAL_MMID_REDUCE_DISABLE` | fused `Q6_K`/`Q4_K` `MUL_MAT_ID(down) + MOE_REDUCE` |
| `GGML_METAL_SILU_MM_DISABLE` | fused `UNARY(SILU) + MUL_MAT(BF16)` |
| `LLAMA_QWEN4_ROUTER_F32` | keep Qwen4 MoE router in F32 |
| `LLAMA_QWEN4_SHEXP_UNSTACKED` | keep Qwen4 shared-expert `gate`/`up` separate |
| `LLAMA_QWEN4_HC_NORM_UNSCALED` | disable pre-scaled `hc_*_norm` |
| `LLAMA_QGRS_DISABLE` | stacked `attn_qgrs` projection |
| `GGML_METAL_MMID_SITU_DISABLE` | fused `MUL_MAT_ID + GLU (SITU)` |
| `GGML_METAL_MOE_DOWN_CONV_DISABLE` | fused expert down + sum + conv |
| `LLAMA_ATTN_OUT_CONV_DISABLE` | fused attention output + post-conv |
| `LLAMA_KV_FUSE_DISABLE` | direct K/V cache store |
| `LLAMA_GATE_MIX_DISABLE` | fused `gate_mix + norm` / `rms_norm_pair` |
| `LLAMA_CONV_STEP_DISABLE` / `LLAMA_CONV_SPLIT_DISABLE` / `LLAMA_CONV_FOLD_DISABLE` | fused short-conv kernels |
| `LLAMA_REL_CLIP_FUSE_DISABLE` / `LLAMA_REL_TRIM_DISABLE` / `LLAMA_REL_TABLE_UNFUSED` | relative-bias table fusions |
| `LLAMA_MIX_UNFUSED` / `LLAMA_CTRL_MM_UNFUSED` | loop mix / controller fusions |
| `LLAMA_LM_HEAD_SCREEN_DISABLE` | screened LM head (`_FORCE` forces it on) |
| `LLAMA_HIST_COPY_FORCE` | zero-copy history (forces the copy) |
| `LLAMA_PREFILL_TRIM_DISABLE` | prefill output trim |
| `LLAMA_INKLING_ROUTER_F32` | keep Inkling MoE router in F32 |
| `GGML_METAL_MV_ID_IND=0` | indirect MoE verify |
| `GGML_METAL_FA_MMA=0` | `fa_gqa` verify attention (`GGML_METAL_FA_MMA_MIN_KV` sets cache threshold) |

| Opt-in / tuning | |
|---|---|
| `QWEN4_MTP=1` | enable native `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (+1.5 GiB VRAM) in `qwen4.sh` |
| `QWEN4_CONTEXT_WINDOW` | override Qwen4 context size (default `131072`) |
| `LLAMA_MOE_PRUNE_RATIO`, `LLAMA_MOE_PRUNE_MIN_K` | **lossy** MoE expert pruning |
| `LLAMA_INKLING_TURBO=1\|2\|3` | **lossy**: drop the weakest experts in late layers |
| `LLAMA_QUANT_HADAMARD` (`_NO_WO`) | Hadamard-rotated quantization in `llama-quantize` |
| `LLAMA_DFLASH2_DCUT`, `LLAMA_DFLASH2_DCUT_RMIN`, `LLAMA_DFLASH2_SKIP` | DFlash2 draft-length policy |
| `GGML_METAL_MV_ID_GRP` | grouped expert mat-vec (slower; experimental) |
| `GGML_METAL_CHUNK_NODES` | graph nodes per command-buffer chunk |

---

# Upstream `llama.cpp`

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
