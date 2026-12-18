# M1 Max Optimization Log

Dense history of shipped wins and tested dead ends on **Apple M1 Max (24-core, 32 GB, 400 GB/s, 26.8 GiB Metal cap)**.
**Dead ends are NOT set in stone** - each row lists the baseline and **Revisit when** trigger so agents skip blind retries but re-evaluate when assumptions change.

## Current Baseline (`aaf950f4d`)

Model: `Swift-Qwen4-35B-A3B-Q4_0-Heretic.gguf` (`30.34 GiB`, `Q4_0` MoE exps + baked Heretic LoRA), flags: `-fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`, port `8085` off.

| Metric | Start (runtime LoRA) | Post LoRA bake | `IQ4_XS` (`7908eb533`) | **Now (`aaf950f4d` + `Q4_0` exps)** |
| :--- | ---: | ---: | ---: | ---: |
| `pp512` | `321 tok/s` | `464 tok/s` | `639-656 tok/s` | **`630-661 tok/s`** (desktop) |
| `pp2048` | - | `505-518 tok/s` | `589-619 tok/s` | **`633-687 tok/s`** |
| `pp4096` | - | - | `548.9 tok/s` | **`605.0 tok/s`** |
| `tg64` | `39.0 tok/s` | `43.4 tok/s` | `46.86 tok/s` | **`47.9-49.1 tok/s`** |
| 4-chunk PPL (`README.md`) | - | - | `4.2100 +/- 0.32485` | **`4.2145 +/- 0.32269`** (`+0.1%`) |

**`pp512` time budget (~780 ms):** `MUL_MAT` `366 ms` (`46%`, `4.8-5.9 TFLOPs` = ~92-100% sustained MMA peak; `attn_qkv_gate` Q5_K `162 ms`, `hc_*` `95 ms`, `ssm_out` `44 ms`, `attn_q/o` `43 ms`, `shexp` `22 ms`) | `MUL_MAT_ID` `310 ms` (`39%`, `17.1 GB` reads) | `GDN R=4` `42.5 ms` (`5.4%`, `1416 us/L`) | `FA` `11 ms` (`1.4%`; `56 ms` at `n_kv=2048`, `109 ms` at `n_kv=4096`) | working-set eviction tax `~20-30 ms` on layers `0-9` (`29.83 > 26.8 GiB`).

---

## Shipped Wins

| Commit | Area | Change | Measured win | Kill switch / notes |
| :--- | :--- | :--- | :--- | :--- |
| `HEAD` | Flash Attn `DK=256` | `kernel_flash_attn_ext_f16_dk256_dv256_steel` (`NSG=8`, `nqptg=64`, 2-pass `Q` staging `17.5 KB` shmem); covers both `F16` and upfront-dequantized `Q8_0` KV | `FLASH_ATTN_EXT` @ 2048 keys `63.86->46.50 ms` (`-27.2%`!), `pp4096 576.9->588.4 tok/s` (`+2.0%`), `49/49` `MTL0` `hs=256` tests PASS, PPL `4.1829` | `GGML_FA_STEEL_DK256_DISABLE=1` |
| `fcaf9a563` | DFlash-2 LM head | 4x-unrolled Stage 1 `b` loop in `kernel_lm_head_screen_q6_K` / `_q8_0` (pipelines 4 global loads in flight) | `LM_HEAD_SCREEN 2264->1124 us` (`2.01x` faster!), DFlash-2 drafter `4.97->3.72 ms` (`985 ms` wall, total `4.68 s`), bit-exact output | Lossless |
| `30298bd2e` | Qwen4 shexp | Fused `GGML_OP_SIGMOID_MUL_ADD` (`a + b * sigmoid(g)` `float4` kernel) replacing 40x `SIGMOID + MUL + ADD` | Kills 80 dispatches/tok: `pp512 638->764.7 +/- 0.6`, `pp6 136.4->150.2`, `tg64 47.37->47.84`, DFlash-2 256t `4.93->4.76 s`, PPL `4.2145->4.1890` | `LLAMA_SHEXP_FUSE_DISABLE=1` |
| `a16c61dcb` | Metal `TOP_K` | 2-stage parallel `TOP_K` (`32` TGs/row, exact k-th thread-max lower-bound filter) for `ne00>=8192, k<=32` | `TOP_K 519.7->81.1 us` (`6.4x` faster!), DFlash-2 drafter `5.23->4.57 ms`, `534/534` `test-backend-ops` PASS, bit-exact DFlash-2 | `GGML_METAL_TOPK_PAR_DISABLE=1` |
| `4f46b8e29` | Qwen4 GDN | Fused `GGML_OP_GDN_GATE_BETA` (`SIGMOID(beta)` + `ADD(dt)` + `SOFTPLUS` + `MUL(ssm_a)` into 1 kernel, planar `[H,T,2]`, exact 7-term `log1p`) | Kills 90 dispatches/tok: `tg64 47.91->48.58` (`+/-0.12`), `pp6 145.8->149.9`, DFlash-2 256t `5.08->4.77 s`, bit-exact PPL `4.2145` | `LLAMA_GDN_GATE_BETA_DISABLE=1` |
| `ae13411bf` | DFlash-2 drafter | Fused `GGML_OP_DFLASH2_CONV` (`kernel_dflash2_conv_f32/f16`) replacing 20x unfused grouped causal convs | Drafter `297->157` nodes (`6.65->5.23 ms`, `-21%`), DFlash-2 256t `-126 ms` avg (best `4.83 s`), bit-exact output | `LLAMA_DFLASH2_CONV_FUSE_DISABLE=1` |
| `1cc48f9bc` | Decode `Q8_0` | Bump `NSG` `2->8` for skinny-`M` `Q8_0` matvecs (`ne01<=512 && ne00>=2048`: `hc_*_down_inject`, `ssm_beta_alpha`, `attn_k/v`) | `tg64 47.28->48.15 tok/s` (`+0.87`, peak `49.76`), bit-exact PPL `4.2145` | `GGML_METAL_Q8_SKINNY_NSG=2` |
| `144b6832b` | DFlash-2 verify | Lower `prefill_f16` shadow threshold `32 -> 4` (hits DFlash-2 verify batches!) + default `LLAMA_DFLASH2_DCUT=0` for `Q4_0-Heretic` | `pp6` verify `126.8->146.7 tok/s` (`+15.7%`, `-6.4 ms`/round), DFlash-2 coding `55.0->59.5+ tok/s` | `LLAMA_M1_PREFILL_F16_MIN_N=32`, `LLAMA_DFLASH2_DCUT=1` |
| `aaf950f4d` | MoE `Q4_0` | Fused zero-LUT `Q4_0` `MUL_MAT_ID+SwiGLU` + `MUL_MAT_ID+MOE_REDUCE` decode kernels; `Q4_0` MoE experts (`+523 MiB`, `4.25 TFLOPS` prefill, `1.66x` decode) | `Q4_0` exps + fusion: `pp512 630-661`, `pp2048 633-687`, `pp4096 605` (`+80-100 tok/s`), `tg64 47.9-49.1` (`+1.8` from fusion, `+4.0` vs `IQ4_XS`), PPL `4.2100->4.2145`, exact greedy parity | `GGML_METAL_MMID_SWIGLU_DISABLE=1`, `GGML_METAL_MMID_REDUCE_DISABLE=1` |
| `bad5d104e` | Qwen4 MoE | Opt-in prefill-only MoE top-k (`LLAMA_QWEN4_PREFILL_TOPK=N`, default off = lossless 8/8) | `TOPK=6`: `pp2048 +49-80 tok/s` (`PPL 4.21->4.43`), `TOPK=4`: `pp2048 701+` (`PPL 5.10`); decode stays 8/8 | Opt-in only (`LLAMA_QWEN4_PREFILL_TOPK`) |
| `4b576472e` | MoE + Qwen4 | Cache `mul_mm_id` `map0` across `gate/up/down_exps` (48B dual indirect header) + extend prefill `F16` shadow to `Q8_0` dense (`hc_down_inject`, `ssm_out`, `wo`, `shexp`) | `pp512 +14.2` (`603.5->617.7`), `pp2048 570->583.4` (`+100` over pre-F16 baseline), `tg64 44.7`, bit-exact PPL `4.2100` | `GGML_METAL_MMID_CACHE_DISABLE=1`, `LLAMA_M1_PREFILL_F16_Q8_DISABLE=1` |
| `f41641d95` | Qwen4 prefill | Dual-representation prefill `F16` shadow weights for `Q5_K` `attn_qkv_gate` (`1.44 GiB`) + `Q6_K` `hc_*_up` (`0.32 GiB`); decode keeps compact quants | `attn_qkv_gate 6585->3795 us/L` (`6.79 TFLOPs`, 1.74x), `pp2048 483->518` (`+7.2%`), `tg64` unchanged, bit-exact PPL | `LLAMA_M1_PREFILL_F16_DISABLE=1`; `+1.76 GiB` RAM |
| `7908eb533` | MoE prefill | Indirect dispatch for `kernel_mul_mm_id` (skip ~244k empty TG launches/`pp512`) | `+1.4 tok/s` `pp512` | `GGML_METAL_MMID_IND_DISABLE=1` |
| `6ffabbc3b` | Qwen4 PLE | Dilated `SSM_CONV_SPLIT` (`dil=3`) replacing `IM2COL+CONCAT+MUL_MAT+CONT+SILU` | `-6 ms/pp512` (`->654.8`), `tg64 ->46.86` | `LLAMA_PLE_CONV_SPLIT_DISABLE=1`; cast F16 conv weights to F32 |
| `6b910f9aa` | Qwen4 attn | Skip `ggml_cont_2d` on attn gate; `UNARY_SIGMOID_MUL` fuses strided 3D view | `-5 ms/pp512` (`->649`) | Lossless |
| `f946c7fdf` | Qwen4 SSM | Prefill `SSM_CONV_SPLIT` + `float4` `n=4` kernel + barrier-separated state store | `525->94.6 us/L` (`-13 ms`, `pp512->646`) | `LLAMA_CONV_SPLIT_DISABLE=1`, `GGML_SSM_N4_DISABLE=1`; must accumulate left-to-right `fma` for exact PPL |
| `9dc2da212` | Flash Attn | Dense MMA FA in prefill when `ne11 <= 4 * n_kv_max` | FA `4.67->1.15 ms/L` (`pp512->635`), `26.4->5.6 ms/L` (`pp2048->590-603`) | `GGML_FA_SPARSE_FORCE=1` |
| `bf2397dab` | MoE prefill | Cache `mul_mm_id` `map0` across `gate/up` + indirect-skip `mul_mm_id_zero` | `pp512 ->601.8` | `GGML_METAL_MMID_CACHE_DISABLE=1` |
| `6a94c52a2` | Qwen4 GDN | `R=4` register-resident `kernel_gated_delta_net_f32_4_r4` | `2544->1415 us/L` (`-35 ms`, `pp512->597`) | `GGML_METAL_GDN_R4_DISABLE=1` |
| `609808a89` | LoRA bake | Keep base quant types when baking Heretic LoRA into GGUF | `pp512 321->464`, `tg64 39.0->43.4`, PPL `2.4400->2.4316` | Eliminates runtime LoRA adapter overhead |
| `48169f411` | Qwen4 HC | Fuse `DSV4_HC_POST + RMS_NORM + MUL` dual-output kernel | `tg64 45.2->46.0` | `GGML_METAL_HC_POST_NORM_DISABLE=1` |
| `312ab63b5` | Decode | Vectorize `Q5_K` matvec + fuse `SILU + Q6_K + DSV4_HC_PRE` | Decode win, exact PPL | - |
| `0f51db4eb` | MoE decode | Fuse `IQ4_XS` `gate_exps + up_exps + SwiGLU` decode kernel | Decode win, exact PPL | - |
| `5fbae13b7` | Qwen4 SSM | Decode `ssm_conv_split` fusing DeltaNet conv + state store + SiLU | `tg64 48.22` (base Qwen4), exact PPL | - |
| `14cd1a835` / `4192b608c` | DFlash-2 | Calibrate D-cut, skip anchor row, reuse screened LM head | `+20-29%` draft, `64-69 tok/s` greedy | Opt-in in profiles |
| `bc277577a` | Qwen4 decode | Vectorize `Q4_K` dequant, tune BF16 MMA/MTP, native MTP+ngram spec | `51.75 tg64`, `116 tok/s` edit | `QWEN4_MTP=1` |
| `31abd95c5` / `ae5c78ff7` | Qwen4 decode | Vectorize `Q6_K` `mul_mv`, fuse `Q4_K`/`Q6_K` MoE+SwiGLU/reduce, `Q6_K` `LM_HEAD_SCREEN`, F16 router, stacked `shexp` | `-920 dispatches/tok`, `-3.74 ms/tok` | Exact PPL |
| `1872ffeb3` / `7594f4187` | Inkling2 MoE | GPU-compacted indirect MoE verify (`Q8_0`/`IQ4_NL`), cache `ind_buf` across `gate_up+down` | `-48 barriers`, faster verify | Default on |
| `115b307eb` | Tooling | `GGML_METAL_PROFILE_SKIP=M` | Profiles decode graphs after `M` prefill graphs | Env flag |

---

## Dead Ends / Reverted (Not Set In Stone)

| Area | Idea | Result vs baseline | Why it lost (M1 Max HW) | Revisit when |
| :--- | :--- | :--- | :--- | :--- |
| Batching | `-ub 256 / 1024 / 2048` | `pp2048`: `429` (`256`), `438` (`1024`), `372` (`2048`) vs `466` (`512`) | `ub=512` hits sweet spot between MoE expert tile fill and L2/working-set pressure | Model fits `<26.8 GiB` or different MoE `n_expert` |
| MoE prefill | Fused `kernel_mul_mm_id_swiglu_iq4_xs_f32` (16 accums, `16 KB` shmem) | `443` vs `522 tok/s` | Doubled accumulators + `16 KB` shmem halved GPU occupancy | Sequential 2-pass `gate+up` reusing `sb` without doubling accums |
| MoE prefill | `kernel_mul_mm_id_128x16` (`NR1=16`) | `605` vs `634 tok/s` | Splitting 17-32 token experts into 2 tiles caused ~43% extra weight reads/dequants | Smaller `ub` or much sparser expert routing (`<12` tok/expert) |
| MoE prefill | `simd_shuffle` LUT for `IQ4_XS` in `mul_mm_id` | `544` vs `635 tok/s` (`4090` vs `2650 us/L`) | 64 B `kvalues_iq4nl_f` already hits L0 constant cache; shuffle adds ALU/sync | Wider/larger LUTs that miss L0 constant cache |
| MoE prefill | In-kernel `if (has_hi)` 4-SG branch in `mul_mm_id` | `586` vs `597 tok/s` (`3239` vs `2617 us/L`) | Branch divergence / register pressure inside hot loop | Replaced by indirect dispatch (`7908eb533`) |
| MoE prefill | 2-pass 16-row `6144 B` epilogue in `mul_mm_id` | `633.3` vs `633.0` (neutral) | Already register-bound at 4 TGs/core; shmem reduction didn't lift occupancy | Kernel register count drops below 4-TG threshold |
| GEMM (`mul_mm` / `mul_mm_id`) | Double-buffered `sa`/`sb` (`12 KB` shmem, 1 barrier/K-step) | `579` vs `634 tok/s` | Cut occupancy `5 -> 2` TGs/core (`32 KB` TG mem/core) | Hardware with `>=64 KB` TG mem/core |
| GEMM | Vectorized `vec<S0,4>` `sa` stores + `simdgroup_load(..., transpose=true)` | `595` vs `635 tok/s` | Apple GPU transposed `simdgroup_load` adds overhead inside inner `ik` loop | Newer Apple GPU arch / Metal compiler improves transposed load |
| Dequant | Simple `uchar4`/`uint2` rewrite of `dequantize_iq4_xs` & `dequantize_q5_K` | `508` vs `522 tok/s` (neutral/slightly slower) | Existing scalar loads already coalesce; extra bit-packing ALU | Different quant layout or compiler |
| Dequant | FP16 vectorized `dequantize_q5_K` | `619` vs `634 tok/s` (`5476` vs `5377 us/L`), PPL `2.4252` | Half-precision ALU + conversion overhead + slight accuracy drift | Native FP16 scale format |
| Dequant | `half4` `dequantize_iq4_xs` (`kvalues_iq4nl_h`) | `pp512 583` vs `618`, `pp2048 555` vs `583`, PPL `4.2100->4.2297` | `half(d)` subnormal underflow + `half4` packing overhead | Native FP16 scale format without subnormal `d` |
| Dequant | `half4` `dequantize_q4_0` (`uchar4` + `half4 fma`) | `MUL_MAT_ID`: `3074 us` (`4.19 TFLOPS`) vs `3033 us` (`4.25 TFLOPS`) | `Q4_0` dequant is already hidden behind MMA/memory in `mul_mm_id` | Higher-ALU kernels or non-MMA paths |
| Verify | `GGML_METAL_MMID_MIN=4` (`mul_mm_id` on `p=6` verify) | `pp6 106.0` vs `143.6`, DFlash-2 `50.2` vs `59.5 t/s` | `mul_mm_id` (`NR1=32`) wastes 30/32 cols at 1-2 tok/expert; fused `Q4_0` `mul_mv_id` wins | Smaller `NR1=4` expert-grouped verify kernel (`can_ind` for `ne02=256, Q4_0`) |
| Verify | Expert-grouped `Q4_0` `can_ind` (`ind_swiglu` + `ind_q4_0`, indirect & direct) on `p=6` | `pp6 106-112` vs `145.8`, DFlash-2 `120.2` vs `139.3 t/s` | 256 experts x top-8 has high unique count; M1 Max 12MB L2/48MB SLC already caches repeated 589KB experts, while 40 compaction barriers + `NT=6` regs hurt | Larger `p>=16` verify or smaller `ne02<=64` models |
| DFlash-2 | Batched 4-tok/TG `kernel_lm_head_screen_q6_K_mt4` | DFlash-2 256t `5041` vs `5003 ms` median (neutral/slightly slower) | `MT1` concurrent TGs already hit 48MB SLC on 64.5MB sign table; `MT4` adds reg pressure & serializes 4 tokens | Models with sign table `>48 MB` or `n_tok >= 16` |
| DFlash-2 | `simd_all` atomic coalescing in `kernel_top_k_f32_i32` | `TOP_K` `650` vs `520 us` | Per-chunk `simd_all`/`simd_broadcast_first` overhead; real bottleneck is 1 TG/row (7/24 cores) x 5 passes | 2-stage multi-TG parallel top-K (`32 TGs/row`, 1 scan) |
| MoE prefill | Epilogue-fused `MUL_MM_ID + SWIGLU` (`FC_mul_mm_id_swiglu`) | `pp2048 533` vs `620`, `pp512 631` vs `662` (`up_exps 2610` vs `2221 us/L`), bit-exact PPL | Extra `swiglu_other` ptr + `exp()` pushed `mul_mm_id` over 4-TG/core occupancy cliff & serialized `gate`/`up` | Higher reg budget or non-overlapping `gate`/`up` |
| Qwen4 HC | `float4` vectorization of `DSV4_HC_PRE` / `DSV4_HC_POST` (`misc.metal`) | `HC_PRE 74.6` vs `65.6 us`, `HC_POST 133.7` vs `131.4 us` | Scalar `float` across 32 threads already coalesces into 128B cache lines; `float4` cut TG count 4x & raised reg pressure | Non-coalesced or much larger `n_embd` |
| Decode `Q6_K` | `half4` arithmetic in `kernel_mul_mv_q6_K_f32_impl` | `output.weight 1782` vs `1730 us`, `tg64 47.13` vs `48.5` | `output.weight` is memory-bound by unaligned 210B `block_q6_K` stride, not ALU-bound | Aligned quant block layout |
| GDN | Algebraic `k`/`q` decoupling in `GDN R=4` (`dot(ls_new,q) = gexp*dot(ls,q) + d*dot(k,q)`) | `1520` vs `1412 us/L` (`+108 us/L`), PPL `4.1784` | Extra `kq` `simd_sum` + `sk[4], sq[4]` registers slightly hurt occupancy/ALU | Higher reg budget or larger `R` |
| Prefill F16 | Promote `blk.*.attn_q.weight` (`Q8_0` -> `F16`, `+320 MiB`) | `pp2048 613` vs `633-687` | `+320 MiB` pushed total footprint closer to RAM cap for only 10 layers | Larger RAM machine |
| Flash Attn | Naive `dk256_dv256_steel` (`NSG=4`, Q+O in regs) | `493` vs `509 tok/s` | `mq[32]+mo[32]` (~100 regs) spilled to thread-local memory | Hardware with `>=256` regs/thread |
| Flash Attn | `Q`-in-shmem `dk256_dv256_steel` (`NSG=4` `25.6 KB` aliased 4-barrier; `NSG=2` `25.7 KB` 2-barrier) | `NSG=4`: `pp4096 512` vs `527 tok/s` (though `-16%` FA at `n_kv=2048`); `NSG=2`: `15.5` vs `8.0 ms/L` | `25.6 KB` shmem caps at 1 TG/core (`NSG=4` pays 4 barriers/16 keys; `NSG=2` starves latency hiding) | `n_kv >= 8192` or hardware with `>=64 KB` TG mem/core |
| Flash Attn | `dk256_dv256_q16` / `NSG=8` on `fa_common.metal` | `pp512 632.7-633.1` vs `634.9`; `pp2048 572.6-584.0` vs `589.6` | `Q8+NSG4` (`16 KB`, 2 TGs/core) beats `Q16` (`32 KB`, 1 TG/core) & `NSG8` | Smaller `DK/DV` heads (`<=128`) |
| GDN | `GDN R=8` (8 rows/simdgroup) | `1541` vs `1417 us/L` | Register pressure / spill vs `R=4` | Smaller state dim or higher reg budget |
| GDN | Pipelined `float4` `simd_sum` in `GDN R=4` | `1398` vs `1416 us/L`, PPL `2.4325->2.4414` | Negligible gain (`-0.5 ms` total) with FP accumulation drift | Not worth PPL drift |
| GDN | Chunkwise Parallel WY GDN (`C=16` F32, `C=16` F16, 2-pass `C=32` F16) | `2779 / 2011 / 2176 us/L` vs `1416 us/L` (`R=4`), lossless PPL `2.4288-2.4354` | `col_inv` stack spill + TG memory/barrier overhead beats MMA savings at `d=128` | Larger state dim (`d>=256`) or longer chunks with register-only `col_inv` |

---

## Custom Model Recipe (`Swift-Qwen4-35B-A3B-Q4_0-Heretic.gguf`)

1. **Bake Heretic v2 LoRA** (keeping base quant types, commit `609808a89`):
   `./build-release/bin/llama-export-lora -m <base-IQ4_XS.gguf> --lora <Qwen4-35B-A3B-Heretic-LoRA.gguf> -o Swift-Qwen4-35B-A3B-IQ4_XS-Heretic.gguf`
2. **Convert MoE experts only (`ffn_{gate,up,down}_exps`) to zero-LUT `Q4_0`** (all other tensors untouched; or run directly from NAS `BF16` without `--allow-requantize`):
   ```sh
   ./build-release/bin/llama-quantize --allow-requantize --leave-output-tensor \
     --tensor-type "per_layer_token_embd=iq4_nl" --tensor-type "attn_qkv_gate=q5_K" --tensor-type "token_embd=q5_K" \
     --tensor-type "ssm_out|ssm_beta_alpha|attn_q\.|attn_output|attn_k\.|attn_v\.|hc_.*_down_inject|shexp=q8_0" \
     --tensor-type "hc_.*_up=q6_K" --tensor-type "blk\.[0-9]+\.ffn_(gate|up|down)_exps=q4_0" \
     Swift-Qwen4-35B-A3B-IQ4_XS-Heretic.gguf Swift-Qwen4-35B-A3B-Q4_0-Heretic.gguf Q4_0 8
   ```

## High-ROI Open Targets

1. **Trim GGUF `<26.8 GiB` (lossy, PPL-gated):** Eliminates `~20-30 ms` layer `0-9` eviction tax (`+20-30 tok/s` `pp512`, `+10-15%` `tg64`) by re-quantizing `Q5_K` `attn_qkv_gate` / `Q8_0` `hc_*`/shexp or `down_exps`.
2. **Split-DV (`128+128`) register-resident `DK=256` steel FA (lossless):** Targets `56 ms` (`pp2048`) / `109 ms` (`pp4096`) FA bottleneck (`2.88` vs `5.2 TFLOPs` peak).
3. **Cache `map0` for `down_exps` + sequential 2-pass `gate/up` (lossless):** Kills 40 `map0` passes + 40 GPU barriers (`~5-15 ms/pp512`).
4. **MTP / DFlash-2 decode acceleration (lossless):** Only path past the `400 GB/s` 1-token decode wall (`47 -> 70-90+ tok/s`).
