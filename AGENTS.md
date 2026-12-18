# M1 Max llama.cpp Fork - Agent Guide

Personal fork of `llama.cpp` optimized exclusively for a single machine: **Apple M1 Max (24-core GPU, 32 GB unified RAM, 400 GB/s DRAM)**.
Public source, not an open-source project - ignore upstream PR rules, contributor bureaucracy, and non-Metal backends. Optimize aggressively for this hardware.

## Hardware Ceilings (M1 Max 24-core)

- **Metal working-set cap:** `~26.8 GiB` (`recommendedMaxWorkingSetSize`). Models above this evict/page-in early layers (`~15-20%` tax on layers `0-9`).
- **Compute peak:** `~7.96 TFLOPs` theoretical FP16, `~5.2-5.9 TFLOPs` sustained Metal `simdgroup_matrix` MMA.
- **Bandwidth peak:** `400 GB/s` unified DRAM (1-token decode is strictly memory-bound).
- **Threadgroup memory:** `32 KB/core`. Keeping TG shmem `<= 8 KB` allows 4-5 TGs/core; `>= 12-16 KB` halves occupancy and usually regresses.
- **Constant cache:** L0 constant cache beats `simd_shuffle` for tiny LUTs (e.g. 64 B `kvalues_iq4nl_f`).
- **Transposed `simdgroup_load`:** slow inside inner K-loops on Apple GPU.

## Optimization Log (Read First, Keep Updated)

Before proposing or implementing Metal/graph/quant optimizations, read [docs/m1-max-optimizations.md](docs/m1-max-optimizations.md).
- It tracks current baselines, shipped wins (with kill switches), and previously tested dead ends with exact numbers, HW reasons, and **revisit conditions**.
- Dead ends are **not set in stone** - re-test if the stated assumption changes (different quant/working-set fit, model, Metal compiler, or serving architecture).
- When you ship a win or revert a dead end, append a dense 1-line row to [docs/m1-max-optimizations.md](docs/m1-max-optimizations.md).

## Workflow & Commands

- **Build:** `cmake --build build-release --target llama-bench llama-perplexity llama-server -j`
- **Multi-model gate:** `./m1-max/bench-gate.sh [all|qwen4|inkling|lfm-unc]`
- **Serve (`localhost:8085`):** `./m1-max/serve.sh <profile>` (profiles in `m1-max/profiles/`). Note: stop port `8085` before benchmarking or unified memory contention will skew numbers.
- **Standard Qwen4 bench:**
  `./build-release/bin/llama-bench -m ~/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic.gguf -p 512,2048 -n 64 -r 3 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`
- **PPL gate (8 chunks):**
  `./build-release/bin/llama-perplexity -m ~/models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic.gguf -f README.md -c 512 --chunks 8 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`
- **Per-op GPU profiling:** prefix `llama-bench` with `GGML_METAL_PROFILE=1` (add `GGML_METAL_PROFILE_SKIP=M` to profile decode after `M` prefill graphs).

## Rules That Actually Matter

- **Verify quality:** any kernel/graph optimization must preserve PPL (or exact greedy parity) unless the user explicitly asks for a lossy tradeoff.
- **Kill switches:** guard non-trivial Metal kernel or graph rewrites with an env var (`*_DISABLE=1`) so A/B testing and regression bisecting take seconds.
- **No upstream bloat:** don't add compatibility shims for CUDA/Vulkan/HIP/CPU unless trivial; focus on `ggml/src/ggml-metal/` and active model graphs (`qwen4exp`, `inkling2`, etc.).
- **Local overrides:** if `AGENTS.local.md` exists, it takes precedence.
