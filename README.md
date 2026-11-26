# llama.cpp — Apple M1 Max (32 GB / 24-Core GPU) Edition

> **Custom Metal-fused `llama.cpp` fork** tailored for **MacBook Pro 14" Apple M1 Max (24-core GPU, 32 GB unified memory, 400 GB/s bandwidth, 48 MB SLC)**.
>
> All optimizations are **100% lossless** (exact same model weights and quantization — no quant reduction).

## Target Machine

| Spec | Value |
|---|---|
| **Chip** | Apple M1 Max (`MTLGPUFamilyApple7`) |
| **GPU** | 24-core GPU (48 MB System-Level Cache) |
| **Memory** | 32 GB Unified Memory (400 GB/s) |
| **Primary Workload** | Local long-context inference (up to 128K ctx) & speculative decoding (DFlash2 / Inkling 2 Mini IQ4_NL) |

## Performance Highlights (Inkling 2 Mini `IQ4_NL`, `-fa 1 -lm mlock`)

| Benchmark | Pre-tuning Fork (`115b307eb`) | This Engine (`main`) | Gain |
|---|---:|---:|---:|
| **Metal dispatches / decode token** | 2,028 | **1,411** | **-30.4%** (-617 dispatches) |
| **Short-ctx decode (`tg128`)** | 43.72 t/s | **46.8+ t/s** | **+7.1%** |
| **Speculative verify (`pp2`)** | 56.15 t/s | **66.0 t/s** | **+17.5%** |
| **Speculative verify (`pp4`)** | 86.27 t/s | **92.1 t/s** | **+6.8%** |
| **Speculative verify (`pp8`)** | 110.45 t/s | **117.7 t/s** | **+6.6%** |
| **Long-ctx decode (`tg64 @ 32K`, f16 KV)** | 33.58 t/s | **36.64 t/s** | **+9.1%** |
| **Long-ctx verify (`pp8 @ 32K`, f16 KV)** | 84.27 t/s | **88.47 t/s** | **+5.0%** |

## Key Custom Metal & Graph Optimizations

- **Fused `MUL_MAT_ID (IQ4_NL) + GLU (SITU)`** (`kernel_mul_mv_id_situ_iq4_nl_f32`): pairs `(gate, up)` rows in a single pass, halves `src1` activation loads, eliminates the `[2304, 8, n_tok]` intermediate round-trip, and removes 43 dispatches/barriers per token.
- **Load-time stacked `attn_qgrs` projection**: concatenates `wq + wqkv_gate + attn_rel + attn_sink_proj` (`Q8_0`) at model load and slices zero-copy strided views (-144 dispatches/tok).
- **Fused `UNARY (sigmoid) + MUL`** (`GGML_METAL_FUSION_UNARY_SIGMOID_MUL`) in `binbcast.metal`.
- **Fused `depth_mix + norm`, `gate_mix + norm` (with SWA broadcast), and `rms_norm_pair`** in `ssm.metal`.
- **Fused `moe_reduce + ssm_conv_step`**, SWA K/V `conv + norm`, and extended `ssm_conv_split_to` (direct state-cache update, scale, residual, and `pp2` support).
- **Vectorized small-K (`32..256`) & skinny-N (`nr0=1`) F32/F16/BF16 mat-vec kernels** + batched per-pass loop `msg_query` and grouped recurrent state fills/gathers.
- **Long-context `q8_0` KV FlashAttention**: routes 1-token `q8_0` KV (`ne11 >= 8192`) to `fa_gqa` MMA kernel.

## Build (macOS / Apple Silicon)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 10 --target llama-server llama-bench llama-cli
```

## Runtime Escape Hatches (A/B & Debugging)

Every major fusion can be toggled off at runtime without rebuilding:
- `LLAMA_QGRS_DISABLE=1` — disable stacked `attn_qgrs` attention projections
- `GGML_METAL_MMID_SITU_DISABLE=1` — disable fused `MUL_MAT_ID (IQ4_NL) + GLU (SITU)`
- `LLAMA_GATE_MIX_DISABLE=1` — disable fused `gate_mix + norm` / `rms_norm_pair`
- `LLAMA_CONV_STEP_DISABLE=1` / `LLAMA_CONV_SPLIT_DISABLE=1` — disable fused short-conv kernels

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

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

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
