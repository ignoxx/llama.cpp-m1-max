# llama.cpp — Apple M1 Max (32 GB / 24-Core GPU) Edition

> **Custom Metal-fused `llama.cpp` fork** tuned for **Inkling 2 Mini** on a **MacBook Pro 14" Apple M1 Max (24-core GPU, 32 GB unified memory, 400 GB/s, 48 MB SLC)**.
>
> Default-on optimizations are **lossless**: same weights and quantization, identical perplexity (`PPL = 8.5911`), and 1,600/1,600 bit-exact greedy tokens against the unfused path. Lossy options (MoE pruning, Hadamard quantization) are opt-in only.

## Target Machine

| Spec | Value |
|---|---|
| **Chip** | Apple M1 Max (`MTLGPUFamilyApple7`) |
| **GPU** | 24-core GPU (48 MB System-Level Cache) |
| **Memory** | 32 GB Unified Memory (400 GB/s) |
| **Primary Workload** | Long-running, long-context inference (up to 128K ctx) with speculative decoding (DFlash2 draft) |

## Performance (Inkling 2 Mini, `-fa 1 -ngl 99 -lm mlock`)

| Benchmark | Stock `llama.cpp` | Pre-tuning fork (`115b307eb`) | This fork (`main`) |
|---|---:|---:|---:|
| **Short-ctx decode (`tg64`, IQ4_NL experts + Q8_0 dense)** | 20.1 t/s | 43.7 t/s | **49.3 t/s** |
| **Short-ctx decode (`tg64`, full IQ4_NL, 14.56 GiB)** | — | — | **50.1 t/s** |
| **DFlash2 speculative decode, code prompt** | — | — | **56.2 t/s** |
| **Long-ctx decode (`tg64 @ 32K`, f16 KV)** | — | 33.6 t/s | **36.6 t/s** ¹ |
| **Long-ctx verify (`pp8 @ 32K`, f16 KV)** | — | 84.3 t/s | **88.5 t/s** ¹ |

¹ Measured at `b2ab871a8`. Not re-measured since; later commits only add work-saving changes on these paths.

GPU dispatches per decode token: **2,028 → 988**.

## Key Optimizations

**Fused decode kernels (Metal)**
- `MUL_MAT_ID + GLU (SITU)` for IQ4_NL, Q8_0 and Q4_0 experts: gate and up projections in one pass.
- `MOE_DOWN_CONV`: expert down-projection fused with the expert sum and the short-conv step (−96 dispatches/tok).
- `ATTN_OUT_CONV`: attention `wo` mat-vec + sigmoid gate + causal post-conv + residual + state store in one kernel.
- `SSM_CONV_STEP_NORM` writes normalized F16 K/V straight into the KV cache (−96 `SET_ROWS`/tok).
- `REL_BIAS_TABLE` fuses the relative-position L2 clip and tau scale, and only computes the active position bins.
- `depth_mix + norm`, `gate_mix + norm`, `rms_norm_pair`, `UNARY(sigmoid) + MUL`.
- Vectorized Q8_0 and small-K / skinny-N mat-vec kernels (64-bit loads, half4 ALU, FP32 accumulation).

**LM head**
- `LM_HEAD_SCREEN`: a 4-bit popcount screen of the vocabulary followed by an exact Q8_0 rescore of the candidates. It is about 3.3× faster than the full head and is used only for greedy argmax with 1–2 rows. Larger verify batches use the shared-weight `mul_mv_mma` path.

**Load-time weight transforms**
- Stacked `attn_qgrs` projection: `wq + wqkv_gate + attn_rel + attn_sink_proj` (+ SWA pass-0 `wk + wv`) in one matmul with zero-copy views.
- Loop controllers and MoE router (`ffn_gate_inp`) converted to F16 (−28 MB read per token, same PPL).

**Speculative verify (DFlash2)**
- `fa_gqa` attention for verify batches: GQA on the simdgroup matrix units, with f16 or q8_0 K/V. It is 1.4–3× faster than the vec kernel on long caches.
- Indirect MoE verify (on by default): GPU-compacted expert lists, so each active expert's weights are read once per batch. Covers IQ4_NL and the Q8_0 tail layers (`blk.20–23`), and the compacted list is shared between gate_up and down.
- Calibrated D-cut draft-length buckets and draft skipping when the predicted acceptance rate is low.

**Graph / state**
- Zero-copy recurrent history on 1-token decode (skips 48 `GET_ROWS`/tok), also with multi-slot `-np N`.
- Empty state fills skipped and prefill output trimmed.

## Build (macOS / Apple Silicon)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 10 --target llama-server llama-bench llama-cli
```

## Runtime Switches (A/B & Debugging)

All are env vars. Set to `1` unless noted.

| Disable a default-on optimization | |
|---|---|
| `LLAMA_QGRS_DISABLE` | stacked `attn_qgrs` projection |
| `GGML_METAL_MMID_SITU_DISABLE` | fused `MUL_MAT_ID + GLU` |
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
| `LLAMA_INKLING_ROUTER_F32` | keep the MoE router in F32 |
| `GGML_METAL_MV_ID_IND=0` | indirect MoE verify |
| `GGML_METAL_FA_MMA=0` | `fa_gqa` verify attention (`GGML_METAL_FA_MMA_MIN_KV` sets the cache-length threshold) |

| Opt-in / tuning | |
|---|---|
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
