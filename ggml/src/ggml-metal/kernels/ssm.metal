#include "common.h"

constant bool FC_ssm_conv_silu [[function_constant(FC_SSM_CONV + 1)]];
constant int  FC_ssm_conv_nc    [[function_constant(FC_SSM_CONV + 2)]];

// ref: ggml.c:ggml_compute_forward_ssm_conv_f32
kernel void kernel_ssm_conv_f32_f32(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * (int64_t) ntg.x + (int64_t) tpitg.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;
    if (ir >= args.ne01) {
        return;
    }

    const int64_t nc  = FC_ssm_conv_nc;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device       float * x = (device       float *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    FOR_UNROLL (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * (int64_t) ntg.x + (int64_t) tpitg.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;
    if (ir >= args.ne01) {
        return;
    }

    const int64_t nc  = FC_ssm_conv_nc;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);
    device       float  * x = (device       float  *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

constant short FC_ssm_conv_bs   [[function_constant(FC_SSM_CONV + 0)]];

// Batched version: each threadgroup processes multiple tokens for better efficiency
// Thread layout: each thread handles one token, threadgroup covers BATCH_SIZE tokens
kernel void kernel_ssm_conv_f32_f32_batched(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = FC_ssm_conv_nc;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = 0.0f;
    FOR_UNROLL (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_batched_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = FC_ssm_conv_nc;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = 0.0f;
    FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

// ref: ggml.c:ggml_compute_forward_ssm_scan_f32, Mamba-2 part
// Optimized version: reduces redundant memory loads by having one thread load shared values
// TAIL == false is the whole-sequence / decode path: token_offset folds away at compile time.
template<bool TAIL>
kernel void kernel_ssm_scan_impl(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[simdgroups_per_threadgroup]],
        uint3    tgpg[[threadgroups_per_grid]]) {
    constexpr short NW = N_SIMDWIDTH;

    // Shared memory layout:
    // [0..sgptg*NW-1]: partial sums for reduction (existing)
    // [sgptg*NW..sgptg*NW+sgptg-1]: pre-computed x_dt values for each token in batch
    // [sgptg*NW+sgptg..sgptg*NW+2*sgptg-1]: pre-computed dA values for each token in batch
    threadgroup float * shared_sums = shared;
    threadgroup float * shared_x_dt = shared + sgptg * NW;
    threadgroup float * shared_dA   = shared + sgptg * NW + sgptg;

    shared_sums[tpitg.x] = 0.0f;

    const int32_t i0 = tpitg.x;
    const int32_t i1 = tgpig.x;
    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t n_s = args.n_seqs;
    const int32_t K   = args.K;
    const int32_t n_t_total = TAIL ? args.n_seq_tokens_total : n_t;
    const int32_t t_off     = TAIL ? args.token_offset       : 0;

    const int32_t s_off = args.s_off;

    device const int32_t * ids = (device const int32_t *) src6;

    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + s_off);
    device const float * s0_buff = t_off != 0 ?
        s_buff :
        (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);

    const int32_t i = i0 + i1*nc;
    const int32_t g = ir / (nh / ng); // repeat_interleave

    float s0 = s0_buff[i];
    float s  = 0.0f;

    device const float * A = (device const float *) ((device const char *) src3 + ir*args.nb31); // {ne30, nh}

    const float A0 = A[i0%args.ne30];

    device const float * x  = (device const float *)((device const char *) src1 + i1*args.nb10 + ir*args.nb11 + t_off*args.nb12 + i3*args.nb13); // {dim, nh, nt, ns}
    device const float * dt = (device const float *)((device const char *) src2 + ir*args.nb20 + t_off*args.nb21 + i3*args.nb22);                 // {nh, nt, ns}
    device const float * B  = (device const float *)((device const char *) src4 + g*args.nb41 + t_off*args.nb42 + i3*args.nb43);                  // {d_state, ng, nt, ns}
    device const float * C  = (device const float *)((device const char *) src5 + g*args.nb51 + t_off*args.nb52 + i3*args.nb53);                  // {d_state, ng, nt, ns}

    device float * y = dst + (i1 + ir*nr + t_off*nh*nr + i3*(n_t_total*nh*nr)); // {dim, nh, nt, ns}

    for (int i2 = 0; i2 < n_t; i2 += sgptg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pre-compute x_dt and dA for this batch of tokens
        // Only first sgptg threads do the loads and expensive math
        if (i0 < sgptg && i2 + i0 < n_t) {
            // ns12 and ns21 are element strides (nb12/nb10, nb21/nb20)
            device const float * x_t  = x  + i0 * args.ns12;
            device const float * dt_t = dt + i0 * args.ns21;

            const float dt0  = dt_t[0];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_x_dt[i0] = x_t[0] * dtsp;
            shared_dA[i0]   = dtsp;  // Store dtsp, compute exp(dtsp * A0) per-thread since A0 varies
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < sgptg && i2 + t < n_t; t++) {
            const float x_dt = shared_x_dt[t];
            const float dA   = exp(shared_dA[t] * A0);

            s = (s0 * dA) + (B[i0] * x_dt);

            const float sumf = simd_sum(s * C[i0]);

            if (tiisg == 0) {
                shared_sums[t*NW + sgitg] = sumf;
            }

            // recurse
            s0 = s;

            const int32_t slot = n_t - 1 - (i2 + t);
            if (slot > 0 && slot < K) {
                device float * s_snapshot = (device float *) ((device char *) s_buff + (int64_t) slot*n_s*args.nb03);
                s_snapshot[i] = s;
            }

            B  += args.ns42;
            C  += args.ns52;
        }

        // Advance pointers for next batch
        x  += sgptg * args.ns12;
        dt += sgptg * args.ns21;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sumf = simd_sum(shared_sums[sgitg*NW + tiisg]);

        if (tiisg == 0 && i2 + sgitg < n_t) {
            y[sgitg*nh*nr] = sumf;
        }

        y += sgptg*nh*nr;
    }

    s_buff[i] = s;
}

typedef decltype(kernel_ssm_scan_impl<false>) kernel_ssm_scan_t;

template [[host_name("kernel_ssm_scan_f32")]]      kernel kernel_ssm_scan_t kernel_ssm_scan_impl<false>;
template [[host_name("kernel_ssm_scan_f32_tail")]] kernel kernel_ssm_scan_t kernel_ssm_scan_impl<true>;

// Chunked SSD SSM scan via Metal simdgroup MMatrix Multiply-Accumulate (simdgroup_float8x8) fast path.
// One threadgroup per (head, sequence) and tokens are processed in chunks.
// C*B^T computed in each chunk one time and reused across the head_dim channel tiles.
kernel void kernel_ssm_scan_ssd_mma_f32(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    constexpr short CS  = OP_SSM_SCAN_SSD_CS;
    constexpr short TC  = 8; // Tile Count of each edge in a simdgroup 8x8 tile
    constexpr short HD  = OP_SSM_SCAN_SSD_HD;
    constexpr short NSG = OP_SSM_SCAN_SSD_NSG;

    // acs/exp(acs)/state-decay vectors, dtX[CS][HD], four private SAM row tiles [8][CS],
    // and two 8x8 scratch tiles per simdgroup. Total: 26.75 KiB.
    threadgroup float * shared_acs         = shared;
    threadgroup float * shared_exp_acs     = shared + CS;
    threadgroup float * shared_state_decay = shared + 2*CS;
    threadgroup float * shared_dtx         = shared + 3*CS;
    threadgroup float * shared_sam         = shared + 3*CS + CS*HD;
    threadgroup float * sam_rows    = shared_sam + sgitg*TC*CS;
    threadgroup float * shared_tile = shared_sam + NSG*TC*CS;
    threadgroup float * tile0       = shared_tile + sgitg*2*TC*TC;
    threadgroup float * tile1       = tile0 + TC*TC;

    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t n_t_total = args.n_seq_tokens_total;
    const int32_t g   = ir / (nh / ng);

    device const int32_t * ids = (device const int32_t *) src6;

    device const float * s0_buff = (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);
    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + args.s_off);

    device const float * A  = (device const float *) ((device const char *) src3 + ir*args.nb31);
    device const float * x  = (device const float *) ((device const char *) src1 + ir*args.nb11 + i3*args.nb13);
    device const float * dt = (device const float *) ((device const char *) src2 + ir*args.nb20 + i3*args.nb22);
    device const float * B  = (device const float *) ((device const char *) src4 +  g*args.nb41 + i3*args.nb43);
    device const float * C  = (device const float *) ((device const char *) src5 +  g*args.nb51 + i3*args.nb53);

    device float * y = dst + (ir*nr + i3*(n_t_total*nh*nr));

    for (int32_t t0 = 0; t0 < n_t; t0 += CS) {
        for (int32_t idx = tiitg; idx < CS*HD; idx += NSG*N_SIMDWIDTH) {
            const int32_t t = idx / HD;
            const int32_t c = idx % HD;
            const float dt0  = dt[(t0 + t) * (int32_t) args.ns21];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_dtx[idx] = x[(t0 + t) * (int32_t) args.ns12 + c] * dtsp;
        }
        if (tiitg < CS) {
            const float dt0  = dt[(t0 + tiitg) * (int32_t) args.ns21];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_acs[tiitg] = dtsp * A[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            float acc = 0.0f;
            for (short t = 0; t < CS; ++t) {
                acc += shared_acs[t];
                shared_acs[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < CS) {
            shared_exp_acs[tiitg] = exp(shared_acs[tiitg]);
            shared_state_decay[tiitg] = exp(shared_acs[CS - 1] - shared_acs[tiitg]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float * state = t0 == 0 ? s0_buff : s_buff;

        // Build one 8x64 row tile of SAM per simdgroup, then reuse it across every channel tile.
        for (short ib = sgitg; ib < CS/TC; ib += NSG) {
            for (short jb = 0; jb <= ib; ++jb) {
                simdgroup_float8x8 cb = make_filled_simdgroup_matrix<float, 8>(0.0f);

                for (int32_t k0 = 0; k0 < nc; k0 += TC) {
                    simdgroup_float8x8 mc;
                    simdgroup_float8x8 mb;
                    simdgroup_load(mc, C + (t0 + ib*TC)*(int32_t) args.ns52 + k0, args.ns52);
                    simdgroup_load(mb, B + (t0 + jb*TC)*(int32_t) args.ns42 + k0, args.ns42, 0, true);
                    simdgroup_multiply_accumulate(cb, mc, mb, cb);
                }

                threadgroup float * sam = sam_rows + jb*TC;
                simdgroup_store(cb, sam, CS);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (short e = tiisg; e < TC*TC; e += N_SIMDWIDTH) {
                    const short ri = e / TC;
                    const short rj = e % TC;
                    const short i  = ib*TC + ri;
                    const short j  = jb*TC + rj;
                    sam[ri*CS + rj] = j <= i ?
                        sam[ri*CS + rj] * exp(shared_acs[i] - shared_acs[j]) : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (short ch = 0; ch < HD/TC; ++ch) {
                simdgroup_float8x8 y_diag  = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_float8x8 y_inter = make_filled_simdgroup_matrix<float, 8>(0.0f);

                for (short jb = 0; jb <= ib; ++jb) {
                    simdgroup_float8x8 sam;
                    simdgroup_float8x8 mdtx;
                    simdgroup_load(sam,  sam_rows + jb*TC,                   CS);
                    simdgroup_load(mdtx, shared_dtx + jb*TC*HD + ch*TC,     HD);
                    simdgroup_multiply_accumulate(y_diag, sam, mdtx, y_diag);
                }

                for (int32_t k0 = 0; k0 < nc; k0 += TC) {
                    simdgroup_float8x8 mc;
                    simdgroup_float8x8 ms;
                    simdgroup_load(mc, C + (t0 + ib*TC)*(int32_t) args.ns52 + k0, args.ns52);
                    simdgroup_load(ms, state + ch*TC*nc + k0, nc, 0, true);
                    simdgroup_multiply_accumulate(y_inter, mc, ms, y_inter);
                }

                simdgroup_store(y_diag,  tile0, TC);
                simdgroup_store(y_inter, tile1, TC);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (short e = tiisg; e < TC*TC; e += N_SIMDWIDTH) {
                    const short ri = e / TC;
                    const short ci = e % TC;
                    const int32_t token = t0 + ib*TC + ri;
                    y[token*nh*nr + ch*TC + ci] =
                        tile0[e] + shared_exp_acs[ib*TC + ri] * tile1[e];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // All simdgroups must finish reading s_buff before any thread overwrites it.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Keep the carried-state reduction in token order. Reassociating this particular product
        // with MMA compounds rounding differences at every chunk boundary; CB, y_diag, and C*S
        // remain on the matrix unit.
        const float chunk_decay = exp(shared_acs[CS - 1]);
        for (int32_t idx = tiitg; idx < nc*HD; idx += NSG*N_SIMDWIDTH) {
            const int32_t ci = idx / nc;
            const int32_t si = idx % nc;
            float state_c = 0.0f;
            for (short t = 0; t < CS; ++t) {
                state_c += shared_state_decay[t] *
                    B[(t0 + t)*(int32_t) args.ns42 + si] *
                    shared_dtx[t*HD + ci];
            }
            s_buff[idx] = chunk_decay * state[idx] + state_c;
        }

        // All state tiles must be visible before the next chunk consumes s_buff as S_prev.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

constant int  FC_depth_mix_ns       [[function_constant(FC_DEPTH_MIX + 0)]];
constant bool FC_depth_mix_has_norm [[function_constant(FC_DEPTH_MIX + 1)]];

// threadgroups (token, query, slice): each computes the scores over the whole row and writes one slice of the output.
// The state count is a function constant, so the per-state accumulators stay in registers
kernel void kernel_depth_mix_f32(
        constant ggml_metal_kargs_depth_mix & args,
        device const char * cur,
        device const char * query,
        device const char * states,
        device       char * dst,
        device const char * norm_w,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]],
        ushort   nsg[[simdgroups_per_threadgroup]]) {
    constexpr int NS_MAX = GGML_METAL_DEPTH_MIX_MAX_STATES;
    const int ns  = FC_depth_mix_ns;
    const int ntg = ntg3.x;
    const int t = tgpig.x;
    const int j = tgpig.y;

    const int n_embd  = args.n_embd;
    const int n_slice = (n_embd + args.n_split - 1)/args.n_split;
    const int e0 = tgpig.z*n_slice;
    const int e1 = min(n_embd, e0 + n_slice);

    device const float * c = (device const float *) (cur   + t*args.nb_c1);
    device const float * q = (device const float *) (query + j*args.nb_q1);
    device const char  * s = states + t*args.nb_s2;

    float a_ss = 0.0f;
    float a_cq = 0.0f;
    float a_sq[NS_MAX];
    FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
        a_sq[i] = 0.0f;
    }

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        device const float4 * c4 = (device const float4 *) c;
        device const float4 * q4 = (device const float4 *) q;
        for (int e = tiitg; e < n4; e += ntg) {
            const float4 qe = q4[e];
            const float4 ce = c4[e];
            a_ss += dot(ce, ce);
            a_cq += dot(ce, qe);
            FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
                if (i < ns) {
                    a_sq[i] += dot(((device const float4 *) (s + i*args.nb_s1))[e], qe);
                }
            }
        }
    } else {
        for (int e = tiitg; e < n_embd; e += ntg) {
            const float qe = q[e];
            const float ce = c[e];
            a_ss += ce*ce;
            a_cq += ce*qe;
            FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
                if (i < ns) {
                    a_sq[i] += ((device const float *) (s + i*args.nb_s1))[e]*qe;
                }
            }
        }
    }

    const int n_acc = ns + 2;
    a_ss = simd_sum(a_ss);
    a_cq = simd_sum(a_cq);
    if (tiisg == 0) {
        shmem[sgitg*n_acc + 0] = a_ss;
        shmem[sgitg*n_acc + 1] = a_cq;
    }
    FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
        if (i < ns) {
            const float v = simd_sum(a_sq[i]);
            if (tiisg == 0) {
                shmem[sgitg*n_acc + 2 + i] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the first n_acc threads sum over the simdgroups, then every thread reads the n_acc totals
    threadgroup float * tot = shmem + nsg*n_acc;
    if (tiitg < n_acc) {
        float v = 0.0f;
        for (int g = 0; g < nsg; ++g) {
            v += shmem[g*n_acc + tiitg];
        }
        tot[tiitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float t_ss = tot[0];
    const float t_cq = tot[1];
    float p[NS_MAX];
    FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
        p[i] = i < ns ? tot[2 + i] : 0.0f;
    }

    const float scale    = 1.0f/sqrt(t_ss/n_embd + args.eps);
    const float kq_scale = 1.0f/sqrt((float) n_embd);

    // softmax over [norm(cur), s_0, ..., s_n-1]
    float p_c = t_cq*scale*kq_scale;
    float max = p_c;
    FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
        if (i < ns) {
            p[i] *= kq_scale;
            max = fmax(max, p[i]);
        }
    }
    p_c = exp(p_c - max);
    float sum = p_c;
    FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
        if (i < ns) {
            p[i] = exp(p[i] - max);
            sum += p[i];
        }
    }
    const float inv_sum = 1.0f/sum;

    device float * d = (device float *) dst + ((int64_t) j*args.n_tokens + t)*n_embd;
    if (!FC_depth_mix_has_norm) {
        for (int e = e0 + tiitg; e < e1; e += ntg) {
            float v = p_c*(c[e]*scale);
            FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
                if (i < ns) {
                    v += p[i]*((device const float *) (s + i*args.nb_s1))[e];
                }
            }
            d[e] = v*inv_sum;
        }
        return;
    }

    // fused RMSNorm * norm_w: vectorized float4 when n_embd % 4 == 0
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        device const float4 * c4  = (device const float4 *) c;
        device       float4 * d4  = (device       float4 *) d;
        device const float4 * nw4 = (device const float4 *) (norm_w + (j % args.nw1)*args.nb_w1);
        float4 reg4[4];
        const bool use_reg = n4 <= ntg*4;
        float ss_out = 0.0f;
        const float pc_sc = p_c*scale;
        int k = 0;
        for (int e = tiitg; e < n4; e += ntg, ++k) {
            float4 v = pc_sc*c4[e];
            FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
                if (i < ns) {
                    v += p[i]*((device const float4 *) (s + i*args.nb_s1))[e];
                }
            }
            v *= inv_sum;
            ss_out += dot(v, v);
            if (use_reg) {
                reg4[k] = v;
            } else {
                d4[e] = v;
            }
        }
        ss_out = simd_sum(ss_out);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            shmem[sgitg] = ss_out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ss = 0.0f;
        for (int g = 0; g < nsg; ++g) {
            tot_ss += shmem[g];
        }
        const float r_scale = rsqrt(tot_ss/n_embd + args.norm_eps);
        k = 0;
        for (int e = tiitg; e < n4; e += ntg, ++k) {
            const float4 v = use_reg ? reg4[k] : d4[e];
            d4[e] = (v*r_scale)*nw4[e];
        }
        return;
    }

    float reg[8];
    const bool use_reg = n_embd <= ntg*8;
    float ss_out = 0.0f;
    int k = 0;
    for (int e = tiitg; e < n_embd; e += ntg, ++k) {
        float v = p_c*(c[e]*scale);
        FOR_UNROLL (int i = 0; i < NS_MAX; ++i) {
            if (i < ns) {
                v += p[i]*((device const float *) (s + i*args.nb_s1))[e];
            }
        }
        v *= inv_sum;
        ss_out += v*v;
        if (use_reg) {
            reg[k] = v;
        } else {
            d[e] = v;
        }
    }

    ss_out = simd_sum(ss_out);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem[sgitg] = ss_out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = 0.0f;
    for (int g = 0; g < nsg; ++g) {
        tot_ss += shmem[g];
    }
    const float r_scale = rsqrt(tot_ss/n_embd + args.norm_eps);
    device const float * nw = (device const float *) (norm_w + (j % args.nw1)*args.nb_w1);
    k = 0;
    for (int e = tiitg; e < n_embd; e += ntg, ++k) {
        const float v = use_reg ? reg[k] : d[e];
        d[e] = (v*r_scale)*nw[e];
    }
}

// one thread per channel, see ggml_ssm_conv_step (also fuses MoE expert reduction when n_exp > 1)
kernel void kernel_ssm_conv_step_f32(
        constant ggml_metal_kargs_ssm_conv_step & args,
        device const char * past,
        device const char * cur,
        device const char * c,
        device       char * dst,
        device const char * res,
        device       char * sto,
        device const char * moe_w,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int r = tgpig.x*ntg.x + tpitg.x;
    const int s = tgpig.y;
    if (r >= args.d_inner) {
        return;
    }

    const int n = args.n;

    device const float * p  = (device const float *) (past + r*args.nb_p1 + s*args.nb_p2);
    device const float * cw = (device const float *) (c    + r*args.nb_c1);
    device       float * y  = (device       float *) (dst  + s*args.nb1);
    device       float * st = (args.has_sto ? (device float *) (sto + s*args.nb_s1) : y + args.d_inner) + r*(n - 1);

    float x;
    if (args.n_exp > 1) {
        device const char  * xb = cur + s*args.nb_x2;
        device const float * mw = (device const float *) (moe_w + s*args.nb_m2);
        x = 0.0f;
        for (int e = 0; e < args.n_exp; ++e) {
            x += ((device const float *) (xb + e*args.nb_x1))[r] * mw[e];
        }
    } else {
        x = ((device const float *) (cur + s*args.nb_x1))[r];
    }

    float sumf = 0.0f;
    for (int k = 0; k < n - 1; ++k) {
        sumf += p[k]*cw[k];
    }
    sumf += x*cw[n - 1];
    y[r] = args.has_res ? sumf + ((device const float *) (res + s*args.nb_r1))[r] : sumf;

    for (int k = 0; k < n - 2; ++k) {
        st[k] = p[k + 1];
    }
    st[n - 2] = x;
}

// ggml_ssm_conv_step_norm_to: one threadgroup per (head, seq), fuses short conv + cache update + per-head L2 clip or RMS norm
kernel void kernel_ssm_conv_step_norm_f32(
        constant ggml_metal_kargs_ssm_conv_step & args,
        device const char * past,
        device const char * cur,
        device const char * c,
        device       char * dst,
        device const char * res,
        device       char * sto,
        device const char * moe_w,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg3[[threads_per_threadgroup]],
        ushort   nsg[[simdgroups_per_threadgroup]]) {
    const int h   = tgpig.x;
    const int s   = tgpig.y;
    const int hd  = args.head_dim;
    const int n   = args.n;
    const int ntg = ntg3.x;
    const int r0  = h*hd;

    device const float * x_row = (device const float *) (cur + s*args.nb_x1);
    device       float * y_row = (device       float *) (dst + s*args.nb1);
    device       float * st_base = args.has_sto ? (device float *) (sto + s*args.nb_s1) : y_row + args.d_inner;
    device const float * dyn = args.has_res ? (device const float *) (res + s*args.nb_r1) + h*n : nullptr;

    float reg[4];
    const bool use_reg = hd <= ntg*4;
    float ss = 0.0f;
    int idx = 0;
    for (int d = tiitg; d < hd; d += ntg, ++idx) {
        const int r = r0 + d;
        device const float * p  = (device const float *) (past + r*args.nb_p1 + s*args.nb_p2);
        device const float * cw = (device const float *) (c    + r*args.nb_c1);
        const float x = x_row[r];

        float sumf = 0.0f;
        if (dyn) {
            for (int k = 0; k < n - 1; ++k) {
                sumf += p[k]*(cw[k] + dyn[k]);
            }
            sumf += x*(cw[n - 1] + dyn[n - 1]);
            sumf *= args.out_scale;
        } else {
            for (int k = 0; k < n - 1; ++k) {
                sumf += p[k]*cw[k];
            }
            sumf += x*cw[n - 1];
        }

        device float * st = st_base + r*(n - 1);
        for (int k = 0; k < n - 2; ++k) {
            st[k] = p[k + 1];
        }
        st[n - 2] = x;

        ss += sumf*sumf;
        if (use_reg) {
            reg[idx] = sumf;
        } else {
            y_row[r] = sumf;
        }
    }

    ss = simd_sum(ss);
    if (tiisg == 0) {
        shmem[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = 0.0f;
    for (int g = 0; g < nsg; ++g) {
        tot_ss += shmem[g];
    }

    const float scale = args.norm_mode == 1
        ? args.norm_param / max(sqrt(tot_ss), args.norm_param)
        : rsqrt(tot_ss/hd + args.norm_param);

    if (args.kv_f16) {
        const int64_t kv_row = ((device const int64_t *) moe_w)[s];
        device half * kv_dst = (device half *) (dst + (uint64_t) kv_row * args.nb1);
        idx = 0;
        for (int d = tiitg; d < hd; d += ntg, ++idx) {
            const int r = r0 + d;
            const float v = use_reg ? reg[idx] : 0.0f;
            kv_dst[r] = half(v * scale);
        }
        return;
    }

    idx = 0;
    for (int d = tiitg; d < hd; d += ntg, ++idx) {
        const int r = r0 + d;
        const float v = use_reg ? reg[idx] : y_row[r];
        y_row[r] = v*scale;
    }
}

// see ggml_gate_mix: one threadgroup per row chunk
kernel void kernel_gate_mix_f32(
        constant ggml_metal_kargs_gate_mix & args,
        device const char * cur,
        device const char * msg,
        device const char * g,
        device const char * f,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i0 = tgpig.z*ntg.x + tpitg.x;

    device const float * c  = (device const float *) (cur + i1*args.nb1[0] + (i2 % args.nc2)*args.nb2[0]);
    device const float * m  = (device const float *) (msg + i1*args.nb1[1] + i2*args.nb2[1]);
    device const float * gr = (device const float *) (g   + i1*args.nb1[2] + i2*args.nb2[2]);
    device const float * fr = (device const float *) (f   + i1*args.nb1[3] + i2*args.nb2[3]);
    device       float * d  = (device       float *) (dst + i1*args.nb1[4] + i2*args.nb2[4]);

    if (i0 < args.ne0) {
        const int i = i0;
        const float tf = precise::tanh(fr[i]);
        const float tg = precise::tanh(gr[i]);
        d[i] = (c[i] - tf*c[i]) + tg*m[i];
    }
}

// ggml_gate_mix_norm_mm: fused F16 gain_forget mat-vec + tanh + gate_mix + RMSNorm * norm_w
// One threadgroup per (token, slice), nth = 256, caches tiny gate [rank] in shmem.
kernel void kernel_gate_mix_norm_mm_f16(
        constant ggml_metal_kargs_gate_mix & args,
        device const char * cur,
        device const char * msg,
        device const char * w_gf,
        device const char * gate,
        device       char * dst,
        device const char * norm_w,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const int i1   = tgpig.x;
    const int i2   = tgpig.y;
    const int ne0  = args.ne0;
    const int rank = args.rank;
    const int r4   = rank >> 2;
    const int ntg  = ntg3.x;

    device const float * g_in = (device const float *) (gate + i1*args.nb1[3] + i2*args.nb2[3]);
    for (int i = tiitg; i < rank; i += ntg) {
        shmem[i] = g_in[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 * sh_g = (threadgroup const float4 *) shmem;
    threadgroup float * sh_ss = shmem + rank;

    device const float * c  = (device const float *) (cur + i1*args.nb1[0] + (i2 % args.nc2)*args.nb2[0]);
    device const float * m  = (device const float *) (msg + i1*args.nb1[1] + i2*args.nb2[1]);
    device       float * d  = (device       float *) (dst + i1*args.nb1[4] + i2*args.nb2[4]);
    device const float * nw = (device const float *) (norm_w + (i2 % args.nw1)*args.nb_w1);
    device const char  * ws = w_gf + (uint64_t)(i2 % args.nwg2) * args.nb2[2];

    float reg[12];
    const bool use_reg = ne0 <= ntg*12;
    float ss = 0.0f;
    int k = 0;
    for (int i = tiitg; i < ne0; i += ntg, ++k) {
        device const half4 * wg = (device const half4 *) (ws + (uint64_t)i * args.nb1[2]);
        device const half4 * wf = (device const half4 *) (ws + (uint64_t)(ne0 + i) * args.nb1[2]);
        float dg = 0.0f;
        float df = 0.0f;
        for (int r = 0; r < r4; ++r) {
            const float4 gv = sh_g[r];
            dg += dot(float4(wg[r]), gv);
            df += dot(float4(wf[r]), gv);
        }
        const float tf = tanh(clamp(df, -10.0f, 10.0f));
        const float tg = tanh(clamp(dg, -10.0f, 10.0f));
        const float ci = c[i];
        const float v  = (ci - tf*ci) + tg*m[i];
        ss += v*v;
        if (use_reg) {
            reg[k] = v;
        } else {
            d[i] = v;
        }
    }

    ss = simd_sum(ss);
    if (tiisg == 0) {
        sh_ss[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_ss = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        tot_ss += sh_ss[s];
    }
    const float r_scale = rsqrt(tot_ss/ne0 + args.eps);

    k = 0;
    for (int i = tiitg; i < ne0; i += ntg, ++k) {
        const float v = use_reg ? reg[k] : d[i];
        d[i] = v*r_scale*nw[i];
    }
}

// ggml_gate_mix fused with RMSNorm * norm_w: one threadgroup per (token, slice)
kernel void kernel_gate_mix_norm_f32(
        constant ggml_metal_kargs_gate_mix & args,
        device const char * cur,
        device const char * msg,
        device const char * g,
        device const char * f,
        device       char * dst,
        device const char * norm_w,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const int i1  = tgpig.x;
    const int i2  = tgpig.y;
    const int ne0 = args.ne0;
    const int ntg = ntg3.x;

    device const float * c  = (device const float *) (cur + i1*args.nb1[0] + (i2 % args.nc2)*args.nb2[0]);
    device const float * m  = (device const float *) (msg + i1*args.nb1[1] + i2*args.nb2[1]);
    device const float * gr = (device const float *) (g   + i1*args.nb1[2] + i2*args.nb2[2]);
    device const float * fr = (device const float *) (f   + i1*args.nb1[3] + i2*args.nb2[3]);
    device       float * d  = (device       float *) (dst + i1*args.nb1[4] + i2*args.nb2[4]);
    device const float * nw = (device const float *) (norm_w + (i2 % args.nw1)*args.nb_w1);

    if ((ne0 & 3) == 0) {
        const int n4 = ne0 >> 2;
        device const float4 * c4  = (device const float4 *) c;
        device const float4 * m4  = (device const float4 *) m;
        device const float4 * gr4 = (device const float4 *) gr;
        device const float4 * fr4 = (device const float4 *) fr;
        device       float4 * d4  = (device       float4 *) d;
        device const float4 * nw4 = (device const float4 *) nw;

        float4 reg4[4];
        const bool use_reg = n4 <= ntg*4;
        float ss = 0.0f;
        int k = 0;
        for (int i = tiitg; i < n4; i += ntg, ++k) {
            const float4 tf = tanh(clamp(fr4[i], -10.0f, 10.0f));
            const float4 tg = tanh(clamp(gr4[i], -10.0f, 10.0f));
            const float4 ci = c4[i];
            const float4 v  = (ci - tf*ci) + tg*m4[i];
            ss += dot(v, v);
            if (use_reg) {
                reg4[k] = v;
            } else {
                d4[i] = v;
            }
        }
        ss = simd_sum(ss);
        if (tiisg == 0) {
            shmem[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ss = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            tot_ss += shmem[s];
        }
        const float r_scale = rsqrt(tot_ss/ne0 + args.eps);
        k = 0;
        for (int i = tiitg; i < n4; i += ntg, ++k) {
            const float4 v = use_reg ? reg4[k] : d4[i];
            d4[i] = (v*r_scale)*nw4[i];
        }
        return;
    }

    float reg[8];
    const bool use_reg = ne0 <= ntg*8;
    float ss = 0.0f;
    int k = 0;
    for (int i = tiitg; i < ne0; i += ntg, ++k) {
        const float tf = tanh(clamp(fr[i], -10.0f, 10.0f));
        const float tg = tanh(clamp(gr[i], -10.0f, 10.0f));
        const float v  = (c[i] - tf*c[i]) + tg*m[i];
        ss += v*v;
        if (use_reg) {
            reg[k] = v;
        } else {
            d[i] = v;
        }
    }

    ss = simd_sum(ss);
    if (tiisg == 0) {
        shmem[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        tot_ss += shmem[s];
    }
    const float r_scale = rsqrt(tot_ss/ne0 + args.eps);
    k = 0;
    for (int i = tiitg; i < ne0; i += ntg, ++k) {
        const float v = use_reg ? reg[k] : d[i];
        d[i] = (v*r_scale)*nw[i];
    }
}

// Two-stage 1-bit screened Q8_0 lm_head with 3-bit bit-plane XNOR+popcount:
// Stage 1: 256 TGs screen all n_vocab rows with 1-bit sign + row norm (~58.7 MB) using 100% broadcast bit-planes.
// Stage 2: Each simdgroup (256 * 8 * 3 = 6,144 candidates) computes exact Q8_0 dot product for its top-3 rows.
kernel void kernel_lm_head_screen_q8_0(
        constant ggml_metal_kargs_lm_head_screen & args,
        device const char * w_q8,
        device const char * cur,
        device const char * sign,
        device       char * dst,
        threadgroup uint32_t * smem_u32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]]) {
    const int g   = (int) tgpig.x;
    const int tok = (int) tgpig.y;
    const int ne0 = args.ne0;
    const int n4  = ne0 >> 2;
    const int nb  = ne0 >> 5; // ne0 / 32
    const int ntg = ntg3.x;

    device const float  * h  = (device const float  *) (cur + (uint64_t)tok * args.nb11);
    device const float4 * h4 = (device const float4 *) h;

    threadgroup uint32_t * h_sgn = smem_u32;
    threadgroup uint32_t * h_b0  = smem_u32 + nb;
    threadgroup uint32_t * h_b1  = smem_u32 + 2 * nb;
    threadgroup uint32_t * h_b2  = smem_u32 + 3 * nb;
    threadgroup uint32_t * h_b3  = smem_u32 + 4 * nb;
    threadgroup float    * rbuf  = (threadgroup float *) (smem_u32 + 5 * nb);

    // Compute RMS(h) across ne0 so 1-2 outlier channels clamp cleanly instead of crushing all other channels
    float lss = 0.0f;
    for (int i = tiitg; i < n4; i += ntg) {
        const float4 v = h4[i];
        lss += dot(v, v);
    }
    lss = simd_sum(lss);
    if (tiisg == 0) {
        rbuf[sgitg] = lss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (int s = 0; s < 8; ++s) {
        ss += rbuf[s];
    }
    const float rms = sqrt(ss / float(ne0) + 1e-12f);
    const float inv_scale = 15.0f / (4.0f * rms);

    // Pack 5 uniform bit-planes (sign, b0..b3) for each 32-element block of h
    uint local_mag_sum = 0;
    for (int b = tiitg; b < nb; b += ntg) {
        uint32_t ms = 0, m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        const int base = b * 32;
        for (int k = 0; k < 32; ++k) {
            const float v = h[base + k];
            const uint32_t bit = 1u << k;
            if (v >= 0.0f) ms |= bit;
            const int q = min(15, (int) rint(fabs(v) * inv_scale));
            if (q & 1) m0 |= bit;
            if (q & 2) m1 |= bit;
            if (q & 4) m2 |= bit;
            if (q & 8) m3 |= bit;
            local_mag_sum += (uint) q;
        }
        h_sgn[b] = ms;
        h_b0[b]  = m0;
        h_b1[b]  = m1;
        h_b2[b]  = m2;
        h_b3[b]  = m3;
    }
    local_mag_sum = simd_sum(local_mag_sum);
    if (tiisg == 0) {
        ((threadgroup uint32_t *) rbuf)[sgitg] = local_mag_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int h_mag_sum = 0;
    for (int s = 0; s < 8; ++s) {
        h_mag_sum += (int) ((threadgroup uint32_t *) rbuf)[s];
    }

    const int n_tiles = (args.n_vocab + 31) / 32;
    const int tiles_per_tg = (n_tiles + 255) / 256;
    const int t0 = g * tiles_per_tg;
    const int t1 = min(t0 + tiles_per_tg, n_tiles);

    device float * dst_tok = (device float *) (dst + (uint64_t)tok * args.nb1);

    float best0_s = -INFINITY; int best0_r = -1;
    float best1_s = -INFINITY; int best1_r = -1;
    float best2_s = -INFINITY; int best2_r = -1;

    // Coalesced 32-row AoSoA tiles: 1 XNOR + 4 popcounts per 32 weights, 100% uniform bit-plane broadcast
    for (int t = t0 + (int) sgitg; t < t1; t += 8) {
        const int r = t * 32 + (int) tiisg;
        if (r < args.n_vocab) {
            dst_tok[r] = -1e9f;
            device const uint32_t * tile_base = (device const uint32_t *) (sign + (uint64_t)t * args.nb21);
            uint acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            int b = 0;
            for (; b + 3 < nb; b += 4) {
                const uint32_t x0 = ~(tile_base[(b + 0) * 32 + tiisg] ^ h_sgn[b + 0]);
                const uint32_t x1 = ~(tile_base[(b + 1) * 32 + tiisg] ^ h_sgn[b + 1]);
                const uint32_t x2 = ~(tile_base[(b + 2) * 32 + tiisg] ^ h_sgn[b + 2]);
                const uint32_t x3 = ~(tile_base[(b + 3) * 32 + tiisg] ^ h_sgn[b + 3]);
                acc0 += popcount(x0 & h_b0[b + 0]) + popcount(x1 & h_b0[b + 1]) + popcount(x2 & h_b0[b + 2]) + popcount(x3 & h_b0[b + 3]);
                acc1 += popcount(x0 & h_b1[b + 0]) + popcount(x1 & h_b1[b + 1]) + popcount(x2 & h_b1[b + 2]) + popcount(x3 & h_b1[b + 3]);
                acc2 += popcount(x0 & h_b2[b + 0]) + popcount(x1 & h_b2[b + 1]) + popcount(x2 & h_b2[b + 2]) + popcount(x3 & h_b2[b + 3]);
                acc3 += popcount(x0 & h_b3[b + 0]) + popcount(x1 & h_b3[b + 1]) + popcount(x2 & h_b3[b + 2]) + popcount(x3 & h_b3[b + 3]);
            }
            for (; b < nb; ++b) {
                const uint32_t x = ~(tile_base[b * 32 + tiisg] ^ h_sgn[b]);
                acc0 += popcount(x & h_b0[b]);
                acc1 += popcount(x & h_b1[b]);
                acc2 += popcount(x & h_b2[b]);
                acc3 += popcount(x & h_b3[b]);
            }
            const float acc = float(2 * int(acc0 + (acc1 << 1) + (acc2 << 2) + (acc3 << 3)) - h_mag_sum);
            const float rnorm = as_type<float>(tile_base[nb * 32 + tiisg]);
            const float score = acc * rnorm;
            if (score > best0_s) {
                best2_s = best1_s; best2_r = best1_r;
                best1_s = best0_s; best1_r = best0_r;
                best0_s = score;   best0_r = r;
            } else if (score > best1_s) {
                best2_s = best1_s; best2_r = best1_r;
                best1_s = score;   best1_r = r;
            } else if (score > best2_s) {
                best2_s = score;   best2_r = r;
            }
        }
    }

    // Stage 2: pick top-3 rows per simdgroup (256 * 8 * 3 = 6,144 exact Q8_0 rows)
    // Coalesced 4-lanes/block Q8_0 dot product (8 blocks/iter, 0 idle lanes for nb=72)
    const int ix = (int) tiisg / 4; // 0..7
    const int il = (int) tiisg % 4; // 0..3
    for (int pass = 0; pass < 3; ++pass) {
        float win_s = best0_s;
        int   win_r = best0_r;
        int   win_l = (int) tiisg;
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float os = simd_shuffle_xor(win_s, mask);
            const int   orow = simd_shuffle_xor(win_r, mask);
            const int   ol = simd_shuffle_xor(win_l, mask);
            if (os > win_s || (os == win_s && orow > win_r)) {
                win_s = os;
                win_r = orow;
                win_l = ol;
            }
        }
        if ((int) tiisg == win_l) {
            best0_s = best1_s; best0_r = best1_r;
            best1_s = best2_s; best1_r = best2_r;
            best2_s = -INFINITY; best2_r = -1;
        }
        if (win_r >= 0) {
            device const char * brow = w_q8 + (uint64_t)win_r * args.nb01;
            float sum = 0.0f;
            for (int b = ix; b < nb; b += 8) {
                device const char * blk = brow + (uint64_t)b * 34;
                const float d = float(*(device const half *) blk);
                device const char * qs = blk + 2 + il * 8;
                const int base4 = b * 8 + il * 2;
                const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
                const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);
                sum += d * (dot(q0, h4[base4 + 0]) + dot(q1, h4[base4 + 1]));
            }
            sum = simd_sum(sum);
            if (tiisg == 0) {
                dst_tok[win_r] = sum;
            }
        }
    }
}

// Two-stage 1-bit screened Q6_K lm_head (exact Stage 2 Q6_K dot product for 6,144 top candidates)
kernel void kernel_lm_head_screen_q6_K(
        constant ggml_metal_kargs_lm_head_screen & args,
        device const char * w_q6,
        device const char * cur,
        device const char * sign,
        device       char * dst,
        threadgroup uint32_t * smem_u32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]]) {
    const int g   = (int) tgpig.x;
    const int tok = (int) tgpig.y;
    const int ne0 = args.ne0;
    const int n4  = ne0 >> 2;
    const int nb  = ne0 >> 5; // ne0 / 32
    const int nb_k = ne0 >> 8; // ne0 / 256
    const int ntg = ntg3.x;

    device const float  * h  = (device const float  *) (cur + (uint64_t)tok * args.nb11);
    device const float4 * h4 = (device const float4 *) h;

    threadgroup uint32_t * h_sgn = smem_u32;
    threadgroup uint32_t * h_b0  = smem_u32 + nb;
    threadgroup uint32_t * h_b1  = smem_u32 + 2 * nb;
    threadgroup uint32_t * h_b2  = smem_u32 + 3 * nb;
    threadgroup uint32_t * h_b3  = smem_u32 + 4 * nb;
    threadgroup float    * rbuf  = (threadgroup float *) (smem_u32 + 5 * nb);

    float lss = 0.0f;
    for (int i = tiitg; i < n4; i += ntg) {
        const float4 v = h4[i];
        lss += dot(v, v);
    }
    lss = simd_sum(lss);
    if (tiisg == 0) {
        rbuf[sgitg] = lss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (int s = 0; s < 8; ++s) {
        ss += rbuf[s];
    }
    const float rms = sqrt(ss / float(ne0) + 1e-12f);
    const float inv_scale = 15.0f / (4.0f * rms);

    uint local_mag_sum = 0;
    for (int b = tiitg; b < nb; b += ntg) {
        uint32_t ms = 0, m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        const int base = b * 32;
        for (int k = 0; k < 32; ++k) {
            const float v = h[base + k];
            const uint32_t bit = 1u << k;
            if (v >= 0.0f) ms |= bit;
            const int q = min(15, (int) rint(fabs(v) * inv_scale));
            if (q & 1) m0 |= bit;
            if (q & 2) m1 |= bit;
            if (q & 4) m2 |= bit;
            if (q & 8) m3 |= bit;
            local_mag_sum += (uint) q;
        }
        h_sgn[b] = ms;
        h_b0[b]  = m0;
        h_b1[b]  = m1;
        h_b2[b]  = m2;
        h_b3[b]  = m3;
    }
    local_mag_sum = simd_sum(local_mag_sum);
    if (tiisg == 0) {
        ((threadgroup uint32_t *) rbuf)[sgitg] = local_mag_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int h_mag_sum = 0;
    for (int s = 0; s < 8; ++s) {
        h_mag_sum += (int) ((threadgroup uint32_t *) rbuf)[s];
    }

    const int n_tiles = (args.n_vocab + 31) / 32;
    const int tiles_per_tg = (n_tiles + 255) / 256;
    const int t0 = g * tiles_per_tg;
    const int t1 = min(t0 + tiles_per_tg, n_tiles);

    device float * dst_tok = (device float *) (dst + (uint64_t)tok * args.nb1);

    float best0_s = -INFINITY; int best0_r = -1;
    float best1_s = -INFINITY; int best1_r = -1;
    float best2_s = -INFINITY; int best2_r = -1;

    for (int t = t0 + (int) sgitg; t < t1; t += 8) {
        const int r = t * 32 + (int) tiisg;
        if (r < args.n_vocab) {
            dst_tok[r] = -1e9f;
            device const uint32_t * tile_base = (device const uint32_t *) (sign + (uint64_t)t * args.nb21);
            uint acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            int b = 0;
            for (; b + 3 < nb; b += 4) {
                const uint32_t x0 = ~(tile_base[(b + 0) * 32 + tiisg] ^ h_sgn[b + 0]);
                const uint32_t x1 = ~(tile_base[(b + 1) * 32 + tiisg] ^ h_sgn[b + 1]);
                const uint32_t x2 = ~(tile_base[(b + 2) * 32 + tiisg] ^ h_sgn[b + 2]);
                const uint32_t x3 = ~(tile_base[(b + 3) * 32 + tiisg] ^ h_sgn[b + 3]);
                acc0 += popcount(x0 & h_b0[b + 0]) + popcount(x1 & h_b0[b + 1]) + popcount(x2 & h_b0[b + 2]) + popcount(x3 & h_b0[b + 3]);
                acc1 += popcount(x0 & h_b1[b + 0]) + popcount(x1 & h_b1[b + 1]) + popcount(x2 & h_b1[b + 2]) + popcount(x3 & h_b1[b + 3]);
                acc2 += popcount(x0 & h_b2[b + 0]) + popcount(x1 & h_b2[b + 1]) + popcount(x2 & h_b2[b + 2]) + popcount(x3 & h_b2[b + 3]);
                acc3 += popcount(x0 & h_b3[b + 0]) + popcount(x1 & h_b3[b + 1]) + popcount(x2 & h_b3[b + 2]) + popcount(x3 & h_b3[b + 3]);
            }
            for (; b < nb; ++b) {
                const uint32_t x = ~(tile_base[b * 32 + tiisg] ^ h_sgn[b]);
                acc0 += popcount(x & h_b0[b]);
                acc1 += popcount(x & h_b1[b]);
                acc2 += popcount(x & h_b2[b]);
                acc3 += popcount(x & h_b3[b]);
            }
            const float acc = float(2 * int(acc0 + (acc1 << 1) + (acc2 << 2) + (acc3 << 3)) - h_mag_sum);
            const float rnorm = as_type<float>(tile_base[nb * 32 + tiisg]);
            const float score = acc * rnorm;
            if (score > best0_s) {
                best2_s = best1_s; best2_r = best1_r;
                best1_s = best0_s; best1_r = best0_r;
                best0_s = score;   best0_r = r;
            } else if (score > best1_s) {
                best2_s = best1_s; best2_r = best1_r;
                best1_s = score;   best1_r = r;
            } else if (score > best2_s) {
                best2_s = score;   best2_r = r;
            }
        }
    }

    // Stage 2: exact Q6_K dot product for top-3 rows per simdgroup
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;         // 0 or 1
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    for (int pass = 0; pass < 3; ++pass) {
        float win_s = best0_s;
        int   win_r = best0_r;
        int   win_l = (int) tiisg;
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float os = simd_shuffle_xor(win_s, mask);
            const int   orow = simd_shuffle_xor(win_r, mask);
            const int   ol = simd_shuffle_xor(win_l, mask);
            if (os > win_s || (os == win_s && orow > win_r)) {
                win_s = os;
                win_r = orow;
                win_l = ol;
            }
        }
        if ((int) tiisg == win_l) {
            best0_s = best1_s; best0_r = best1_r;
            best1_s = best2_s; best1_r = best2_r;
            best2_s = -INFINITY; best2_r = -1;
        }
        if (win_r >= 0) {
            device const char * brow = w_q6 + (uint64_t)win_r * args.nb01;
            float sum = 0.0f;
            for (int i = ix; i < nb_k; i += 2) {
                // block_q6_K layout: ql[128], qh[64], scales[16], half d (total 210 bytes)
                device const char    * blk = brow + (uint64_t)i * 210;
                device const uint8_t * q1  = (device const uint8_t *)(blk)       + q_offset_l;
                device const uint8_t * q2  = q1 + 32;
                device const uint8_t * qh  = (device const uint8_t *)(blk + 128) + q_offset_h;
                device const int8_t  * sc  = (device const int8_t  *)(blk + 192) + is;
                const float d = float(*(device const half *)(blk + 208));
                device const float * y = h + i * 256 + y_offset;

                float4 sums = {0.f, 0.f, 0.f, 0.f};
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    sums[0] += y[l +  0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                    sums[1] += y[l + 32] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                    sums[2] += y[l + 64] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                    sums[3] += y[l + 96] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
                }
                sum += d * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
            }
            sum = simd_sum(sum);
            if (tiisg == 0) {
                dst_tok[win_r] = sum;
            }
        }
    }
}

// DFlash2 fused grouped dynamic causal conv:
// result[c, tok] = sum_{tap=0}^{min(pos, K-1)} (base[c, tap, side] + dynamic[c/group_size, tap, side, tok]) * hidden[c, tok - tap]
template<typename base_t>
void kernel_dflash2_conv_impl(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const float  * hidden,
        device const float  * dynamic,
        device const base_t * base,
        device       float  * dst,
        uint3  tgpig,
        ushort tiitg,
        ushort3 ntg3) {
    const int c   = (int) (tgpig.x * ntg3.x + tiitg);
    const int tok = (int) tgpig.y;
    if (c >= args.hidden_size || tok >= args.n_tokens) {
        return;
    }

    const int pos    = tok % args.block_size;
    const int n_taps = min(args.kernel_size, pos + 1);
    const int grp    = c / args.group_size;
    const int ng     = args.n_groups;
    const int K      = args.kernel_size;
    const int H      = args.hidden_size;

    const int dyn_base  = tok * (ng * K * 2) + args.side * (ng * K) + grp;
    const int base_off  = args.side * (H * K) + c;

    float acc = 0.0f;
    for (int tap = 0; tap < n_taps; ++tap) {
        const float w = float(base[base_off + tap * H]) + dynamic[dyn_base + tap * ng];
        acc += w * hidden[(tok - tap) * H + c];
    }
    dst[tok * H + c] = acc;
}

kernel void kernel_dflash2_conv_f32(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const float * hidden,
        device const float * dynamic,
        device const float * base,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    kernel_dflash2_conv_impl<float>(args, hidden, dynamic, base, dst, tgpig, tiitg, ntg3);
}

kernel void kernel_dflash2_conv_f16(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const float * hidden,
        device const float * dynamic,
        device const half  * base,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    kernel_dflash2_conv_impl<half>(args, hidden, dynamic, base, dst, tgpig, tiitg, ntg3);
}

// Gated DeltaNet fused beta=sigmoid(ba[0..H-1]) + gate=softplus(ba[H..2H-1] + dt) * a
kernel void kernel_gdn_gate_beta_f32(
        constant ggml_metal_kargs_gdn_gate_beta & args,
        device const float * ba,
        device const float * dt,
        device const float * a,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int h   = (int) (tgpig.x * ntg3.x + tiitg);
    const int tok = (int) tgpig.y;
    const int H   = args.n_heads;
    if (h >= H || tok >= args.n_tokens) {
        return;
    }

    const int row = tok * (2 * H);
    const float b  = ba[row + h];
    const float ab = ba[row + H + h] + dt[h];

    const int plane = args.n_tokens * H;
    dst[tok * H + h] = 1.0f / (1.0f + exp(-b));
    float sp;
    if (ab > 20.0f) {
        sp = ab;
    } else {
        const float ex = precise::exp(ab);
        if (ex <= 1.0f) {
            const float y  = ex / (2.0f + ex);
            const float y2 = y * y;
            float p = 1.0f / 13.0f;
            p = p * y2 + 1.0f / 11.0f;
            p = p * y2 + 1.0f / 9.0f;
            p = p * y2 + 1.0f / 7.0f;
            p = p * y2 + 1.0f / 5.0f;
            p = p * y2 + 1.0f / 3.0f;
            p = p * y2 + 1.0f;
            sp = 2.0f * y * p;
        } else {
            sp = precise::log(1.0f + ex);
        }
    }
    dst[plane + tok * H + h] = sp * a[h];
}

// Fused shared-expert gate + add: dst[c, tok] = a[c, tok] + b[c, tok] * sigmoid(g[tok])
kernel void kernel_sigmoid_mul_add_f32(
        constant ggml_metal_kargs_sigmoid_mul_add & args,
        device const float * a,
        device const float * b,
        device const float * g,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int tok = (int) tgpig.y;
    if (tok >= args.n_tokens) {
        return;
    }
    const float s = 1.0f / (1.0f + exp(-g[tok]));
    const int ne0 = args.ne0;
    const int off = tok * ne0;

    if ((ne0 & 3) == 0) {
        const int iv = (int) (tgpig.x * ntg3.x + tiitg);
        if (iv < (ne0 >> 2)) {
            const device float4 * a4 = (const device float4 *) (a + off);
            const device float4 * b4 = (const device float4 *) (b + off);
            device       float4 * d4 = (      device float4 *) (dst + off);
            d4[iv] = a4[iv] + b4[iv] * s;
        }
    } else {
        const int i = (int) (tgpig.x * ntg3.x + tiitg);
        if (i < ne0) {
            dst[off + i] = a[off + i] + b[off + i] * s;
        }
    }
}

// ggml_rms_norm_pair_mm: fused [rms_norm(cur); rms_norm(msg)] @ w^T (F16)
// tgpig = (token, slice, row_tile_of_4), nth = 128 (4 simdgroups, 1 row/sg, 64B shmem for full GPU occupancy)
kernel void kernel_rms_norm_pair_mm_f16(
        constant ggml_metal_kargs_rms_norm_pair & args,
        device const char * cur,
        device const char * msg,
        device const char * w,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const int i1  = tgpig.x;
    const int i2  = tgpig.y;
    const int ne0 = args.ne0;
    const int n4  = ne0 >> 2;
    const int ntg = ntg3.x;

    device const float4 * c4 = (device const float4 *) (cur + i1*args.nb_c1 + (i2 % args.nc2)*args.nb_c2);
    device const float4 * m4 = (device const float4 *) (msg + i1*args.nb_m1 + i2*args.nb_m2);

    float ss_c = 0.0f;
    float ss_m = 0.0f;
    for (int i = tiitg; i < n4; i += ntg) {
        const float4 vc = c4[i];
        const float4 vm = m4[i];
        ss_c += dot(vc, vc);
        ss_m += dot(vm, vm);
    }

    ss_c = simd_sum(ss_c);
    ss_m = simd_sum(ss_m);
    if (tiisg == 0) {
        shmem[sgitg]     = ss_c;
        shmem[8 + sgitg] = ss_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_c = 0.0f;
    float tot_m = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        tot_c += shmem[s];
        tot_m += shmem[8 + s];
    }
    const float r_c = rsqrt(tot_c/ne0 + args.eps);
    const float r_m = rsqrt(tot_m/ne0 + args.eps);

    const int row = (int) tgpig.z * 4 + (int) sgitg;
    if (row >= args.rank) {
        return;
    }

    const uint64_t w_off = (uint64_t)(i2 % args.nw2) * args.nb_w2 + (uint64_t)row * args.nb_w1;
    device const half4 * wc = (device const half4 *) (w + w_off);
    device const half4 * wm = wc + n4;

    float acc_c = 0.0f;
    float acc_m = 0.0f;
    for (int i = tiisg; i < n4; i += 32) {
        acc_c += dot(c4[i], float4(wc[i]));
        acc_m += dot(m4[i], float4(wm[i]));
    }

    const float dc = simd_sum(acc_c);
    const float dm = simd_sum(acc_m);
    if (tiisg == 0) {
        device float * d = (device float *) (dst + i1*args.nb1 + i2*args.nb2);
        d[row] = dc*r_c + dm*r_m;
    }
}

// ggml_rms_norm_pair: tgpig = (token, slice, half 0=cur / 1=msg)
kernel void kernel_rms_norm_pair_f32(
        constant ggml_metal_kargs_rms_norm_pair & args,
        device const char * cur,
        device const char * msg,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const int i1   = tgpig.x;
    const int i2   = tgpig.y;
    const int side = tgpig.z;
    const int ne0  = args.ne0;
    const int ntg  = ntg3.x;

    device const float * src = side == 0
        ? (device const float *) (cur + i1*args.nb_c1 + (i2 % args.nc2)*args.nb_c2)
        : (device const float *) (msg + i1*args.nb_m1 + i2*args.nb_m2);
    device float * d = (device float *) (dst + i1*args.nb1 + i2*args.nb2) + side*ne0;

    if ((ne0 & 3) == 0) {
        const int n4 = ne0 >> 2;
        device const float4 * s4 = (device const float4 *) src;
        device       float4 * d4 = (device       float4 *) d;
        float4 reg4[4];
        const bool use_reg = n4 <= ntg*4;
        float ss = 0.0f;
        int k = 0;
        for (int i = tiitg; i < n4; i += ntg, ++k) {
            const float4 v = s4[i];
            ss += dot(v, v);
            if (use_reg) {
                reg4[k] = v;
            }
        }
        ss = simd_sum(ss);
        if (tiisg == 0) {
            shmem[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ss = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            tot_ss += shmem[s];
        }
        const float r_scale = rsqrt(tot_ss/ne0 + args.eps);
        k = 0;
        for (int i = tiitg; i < n4; i += ntg, ++k) {
            const float4 v = use_reg ? reg4[k] : s4[i];
            d4[i] = v*r_scale;
        }
        return;
    }

    float reg[8];
    const bool use_reg = ne0 <= ntg*8;
    float ss = 0.0f;
    int k = 0;
    for (int i = tiitg; i < ne0; i += ntg, ++k) {
        const float v = src[i];
        ss += v*v;
        if (use_reg) {
            reg[k] = v;
        }
    }

    ss = simd_sum(ss);
    if (tiisg == 0) {
        shmem[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        tot_ss += shmem[s];
    }
    const float r_scale = rsqrt(tot_ss/ne0 + args.eps);
    k = 0;
    for (int i = tiitg; i < ne0; i += ntg, ++k) {
        const float v = use_reg ? reg[k] : src[i];
        d[i] = v*r_scale;
    }
}

// see ggml_rel_bias_table: threadgroups (bin chunk, token); a thread computes one bin for all heads, with the r of
// the token in threadgroup memory, so each bias row is read once per token
kernel void kernel_rel_bias_table_f32(
        constant ggml_metal_kargs_rel_bias_table & args,
        device const char * bias,
        device const char * r,
        device const char * sinks,
        device       char * dst,
        device const char * clip_w,
        device const char * tau,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int idx = tgpig.x*ntg.x + tpitg.x;
    const int t = tgpig.z;
    const int n_rel  = args.n_rel;
    const int h0     = tgpig.y*args.n_head_tg;
    const int n_head = min(args.n_head_tg, args.n_head - h0);

    // r of the heads of this threadgroup (optionally scaled by clip_w), then their sinks
    const bool do_clip = args.clip_thresh > 0.0f;
    for (int i = tpitg.x; i < n_head*n_rel; i += ntg.x) {
        const int h = h0 + i / n_rel;
        const int k = i % n_rel;
        float rv = ((device const float *) (r + h*args.nb_r1 + t*args.nb_r2))[k];
        if (do_clip) {
            rv *= ((device const float *) (clip_w + h*args.nb_cw1))[k];
        }
        shmem[i] = rv;
    }
    for (int h = tpitg.x; h < n_head; h += ntg.x) {
        shmem[n_head*n_rel + h] = *(device const float *) (sinks + (h0 + h)*args.nb_s0 + t*args.nb_s1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (do_clip) {
        if (tpitg.x < (ushort) n_head) {
            const int h = (int) tpitg.x;
            threadgroup float * rr = shmem + h*n_rel;
            float ss = 0.0f;
            for (int k = 0; k < n_rel; ++k) {
                ss += rr[k]*rr[k];
            }
            float sc = args.clip_thresh / max(sqrt(ss), args.clip_thresh);
            if (args.has_tau) {
                sc *= *(device const float *) (tau + t*args.nb_t2);
            }
            for (int k = 0; k < n_rel; ++k) {
                rr[k] *= sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (idx > args.n_active) {
        return;
    }

    const bool pad = idx == args.n_active;
    const int  b   = pad ? (args.n_bins - 1) : idx;
    device const float * brow = (device const float *) (bias + (pad ? 0 : b)*args.nb_b1);

    if (n_rel == 16) {
        // the bias row in four float4 registers
        const float4 z = 0.0f;
        const float4 b0 = pad ? z : ((device const float4 *) brow)[0];
        const float4 b1 = pad ? z : ((device const float4 *) brow)[1];
        const float4 b2 = pad ? z : ((device const float4 *) brow)[2];
        const float4 b3 = pad ? z : ((device const float4 *) brow)[3];
        for (int h = 0; h < n_head; ++h) {
            threadgroup const float4 * rr = (threadgroup const float4 *) (shmem + h*16);
            const float v = dot(b0, rr[0]) + dot(b1, rr[1]) + dot(b2, rr[2]) + dot(b3, rr[3]);
            ((device float *) (dst + (h0 + h)*args.nb1 + t*args.nb2))[b] = v - shmem[n_head*n_rel + h];
        }
        return;
    }

    float bb[32];
    for (int k = 0; k < n_rel; ++k) {
        bb[k] = pad ? 0.0f : brow[k];
    }

    for (int h = 0; h < n_head; ++h) {
        threadgroup const float * rr = shmem + h*n_rel;
        float v = 0.0f;
        for (int k = 0; k < n_rel; ++k) {
            v += bb[k]*rr[k];
        }
        ((device float *) (dst + (h0 + h)*args.nb1 + t*args.nb2))[b] = v - shmem[n_head*n_rel + h];
    }
}

// the few-token layout: threadgroups (bin chunk, head, token), one bin per thread, no threadgroup memory
kernel void kernel_rel_bias_table_tok_f32(
        constant ggml_metal_kargs_rel_bias_table & args,
        device const char * bias,
        device const char * r,
        device const char * sinks,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int idx = tgpig.x*ntg.x + tpitg.x;
    const int h = tgpig.y;
    const int t = tgpig.z;
    if (idx > args.n_active) {
        return;
    }
    const bool pad = idx == args.n_active;
    const int  b   = pad ? (args.n_bins - 1) : idx;

    device const float * rr = (device const float *) (r + h*args.nb_r1 + t*args.nb_r2);
    const float s = *(device const float *) (sinks + h*args.nb_s0 + t*args.nb_s1);

    float v = 0.0f;
    if (!pad) {
        device const float * bb = (device const float *) (bias + b*args.nb_b1);
        if (args.n_rel % 4 == 0) {
            for (int k = 0; k < args.n_rel; k += 4) {
                v += dot(*(device const float4 *) (bb + k), *(device const float4 *) (rr + k));
            }
        } else {
            for (int k = 0; k < args.n_rel; ++k) {
                v += bb[k]*rr[k];
            }
        }
    }
    ((device float *) (dst + h*args.nb1 + t*args.nb2))[b] = v - s;
}

// see ggml_ssm_conv_dyn: one thread per (channel, token), threads along the channels
kernel void kernel_ssm_conv_dyn_f32(
        constant ggml_metal_kargs_ssm_conv_dyn & args,
        device const char * x,
        device const char * cw,
        device const char * taps,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int c = tgpig.x*ntg.x + tpitg.x;
    const int t = tgpig.y;
    if (c >= args.d_inner) {
        return;
    }

    device const float * xr = (device const float *) (x  + c*args.nb_x1) + t;
    device const float * w  = (device const float *) (cw + c*args.nb_c1);
    device const float * tp = (device const float *) (taps + (c/args.per_h)*args.nb_t1 + t*args.nb_t2);

    float sumf = 0.0f;
    for (int k = 0; k < args.n; ++k) {
        sumf += xr[k]*(w[k] + tp[k]);
    }
    ((device float *) (dst + t*args.nb1))[c] = sumf;
}

// see ggml_ssm_conv_split: one thread per (channel, token), threads along the channels
kernel void kernel_ssm_conv_split_f32(
        constant ggml_metal_kargs_ssm_conv_split & args,
        device const char * past,
        device const char * cur,
        device const char * cw,
        device const char * taps,
        device const char * res,
        device       char * sto,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int c = tgpig.x*ntg.x + tpitg.x;
    const int t = tgpig.y;
    if (c >= args.d_inner) {
        return;
    }

    const int n = args.n;
    device const float * p  = (device const float *) (past + c*args.nb_p1);
    device const float * w  = (device const float *) (cw   + c*args.nb_c1);

    if (args.dil == 1 && args.n_t <= 8 && n <= 8) {
        // Load past[0..n-2] and w[0..n-1] once into registers (race-free even when past aliases sto)
        float hist[15];
        float wreg[8];
        for (int k = 0; k < n - 1; ++k) {
            hist[k] = p[k];
        }
        for (int k = 0; k < n; ++k) {
            wreg[k] = w[k];
        }
        for (int ti = 0; ti < args.n_t; ++ti) {
            hist[(n - 1) + ti] = ((device const float *) (cur + ti*args.nb_x1))[c];
        }
        for (int ti = 0; ti < args.n_t; ++ti) {
            device const float * tp = (device const float *) (taps + (c/args.per_h)*args.nb_t1 + ti*args.nb_t2);
            float sumf = 0.0f;
            for (int k = 0; k < n; ++k) {
                sumf += hist[ti + k] * (args.has_taps ? wreg[k] + tp[k] : wreg[k]);
            }
            sumf *= args.out_scale;
            if (args.has_res) {
                sumf += ((device const float *) (res + ti*args.nb_r1))[c];
            }
            if (args.apply_silu) {
                sumf = sumf / (1.0f + exp(-sumf));
            }
            ((device float *) (dst + ti*args.nb1))[c] = sumf;

            if (args.has_sto) {
                const int s = (args.n_t - 1) - ti;
                if (s < args.kw) {
                    device float * st = (device float *) (sto + (size_t) s * args.nb_sto_slot) + c*(n - 1);
                    for (int k = 0; k < n - 1; ++k) {
                        st[k] = hist[(ti + 1) + k];
                    }
                }
            }
        }
        return;
    }

    if (args.dil == 1 && n <= 8 && !args.has_taps && !args.has_sto) {
        // Prefill fast path: 1 thread handles 8 consecutive tokens along t with a register sliding window.
        // Loads weights once per 8 tokens and reads each cur[t][c] once instead of n times.
        const int t0 = t * 8;
        if (t0 >= args.n_t) {
            return;
        }
        float wreg[8];
        for (int k = 0; k < n; ++k) {
            wreg[k] = w[k];
        }
        float win[8];
        for (int k = 0; k < n - 1; ++k) {
            const int j = t0 + k;
            win[k] = j < n - 1 ? p[j] : ((device const float *) (cur + (j - (n - 1))*args.nb_x1))[c];
        }
        const int t_end = min(t0 + 8, args.n_t);
        for (int ti = t0; ti < t_end; ++ti) {
            win[n - 1] = ((device const float *) (cur + ti*args.nb_x1))[c];
            float sumf = 0.0f;
            for (int k = 0; k < n; ++k) {
                sumf += win[k] * wreg[k];
            }
            sumf *= args.out_scale;
            if (args.has_res) {
                sumf += ((device const float *) (res + ti*args.nb_r1))[c];
            }
            if (args.apply_silu) {
                sumf = sumf / (1.0f + exp(-sumf));
            }
            ((device float *) (dst + ti*args.nb1))[c] = sumf;
            for (int k = 0; k < n - 1; ++k) {
                win[k] = win[k + 1];
            }
        }
        return;
    }

    device const float * tp = (device const float *) (taps + (c/args.per_h)*args.nb_t1 + t*args.nb_t2);

    const int dil  = args.dil;
    const int hist = (n - 1) * dil;

    float sumf = 0.0f;
    for (int k = 0; k < n; ++k) {
        const int j = t + k * dil;
        const float xv = j < hist ? p[j] : ((device const float *) (cur + (uint64_t)(j - hist)*args.nb_x1))[c];
        sumf += xv*(args.has_taps ? w[k] + tp[k] : w[k]);
    }
    sumf *= args.out_scale;
    if (args.has_res) {
        sumf += ((device const float *) (res + t*args.nb_r1))[c];
    }
    if (args.apply_silu) {
        sumf = sumf / (1.0f + exp(-sumf));
    }
    ((device float *) (dst + t*args.nb1))[c] = sumf;

    if (args.has_sto) {
        const int s = (args.n_t - 1) - t;
        if (s < args.kw) {
            device float * st = (device float *) (sto + (size_t) s * args.nb_sto_slot) + c*hist;
            for (int k = 0; k < hist; ++k) {
                const int j = (t + 1) + k;
                st[k] = j < hist ? p[j] : ((device const float *) (cur + (uint64_t)(j - hist)*args.nb_x1))[c];
            }
        }
    }
}

// Prefill fast path for n==4, no taps, no inline sto, d_inner%4==0:
// 1 thread handles 4 consecutive channels x 16 consecutive tokens in pure float4 registers (zero stack spill).
kernel void kernel_ssm_conv_split_n4_f32(
        constant ggml_metal_kargs_ssm_conv_split & args,
        device const char * past,
        device const char * cur,
        device const char * cw,
        device const char * res,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int c4 = tgpig.x*ntg.x + tpitg.x;
    const int c  = c4 * 4;
    const int t0 = tgpig.y * 16;
    if (c >= args.d_inner || t0 >= args.n_t) {
        return;
    }

    device const float * w_c0 = (device const float *) (cw + (c + 0)*args.nb_c1);
    device const float * w_c1 = (device const float *) (cw + (c + 1)*args.nb_c1);
    device const float * w_c2 = (device const float *) (cw + (c + 2)*args.nb_c1);
    device const float * w_c3 = (device const float *) (cw + (c + 3)*args.nb_c1);

    const float4 w0 = float4(w_c0[0], w_c1[0], w_c2[0], w_c3[0]);
    const float4 w1 = float4(w_c0[1], w_c1[1], w_c2[1], w_c3[1]);
    const float4 w2 = float4(w_c0[2], w_c1[2], w_c2[2], w_c3[2]);
    const float4 w3 = float4(w_c0[3], w_c1[3], w_c2[3], w_c3[3]);

    device const float * p0 = (device const float *) (past + (c + 0)*args.nb_p1);
    device const float * p1 = (device const float *) (past + (c + 1)*args.nb_p1);
    device const float * p2 = (device const float *) (past + (c + 2)*args.nb_p1);
    device const float * p3 = (device const float *) (past + (c + 3)*args.nb_p1);

    float4 x0 = (t0 + 0 < 3) ? float4(p0[t0 + 0], p1[t0 + 0], p2[t0 + 0], p3[t0 + 0])
                             : *((device const float4 *) (cur + (uint64_t)(t0 - 3)*args.nb_x1) + c4);
    float4 x1 = (t0 + 1 < 3) ? float4(p0[t0 + 1], p1[t0 + 1], p2[t0 + 1], p3[t0 + 1])
                             : *((device const float4 *) (cur + (uint64_t)(t0 - 2)*args.nb_x1) + c4);
    float4 x2 = (t0 + 2 < 3) ? float4(p0[t0 + 2], p1[t0 + 2], p2[t0 + 2], p3[t0 + 2])
                             : *((device const float4 *) (cur + (uint64_t)(t0 - 1)*args.nb_x1) + c4);

    const int t_end = min(t0 + 16, args.n_t);
    for (int ti = t0; ti < t_end; ++ti) {
        const float4 x3 = *((device const float4 *) (cur + (uint64_t)ti*args.nb_x1) + c4);
        float4 sumf = fma(x3, w3, fma(x2, w2, fma(x1, w1, x0 * w0)));
        sumf *= args.out_scale;
        if (args.has_res) {
            sumf += *((device const float4 *) (res + (uint64_t)ti*args.nb_r1) + c4);
        }
        if (args.apply_silu) {
            sumf = sumf / (1.0f + exp(-sumf));
        }
        *((device float4 *) (dst + (uint64_t)ti*args.nb1) + c4) = sumf;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}

// Companion state-store pass for kernel_ssm_conv_split_f32 when n_t > 8 (dispatched after a barrier
// so past and sto can safely alias in-place).
kernel void kernel_ssm_conv_split_sto_f32(
        constant ggml_metal_kargs_ssm_conv_split & args,
        device const char * past,
        device const char * cur,
        device       char * sto,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int c = tgpig.x*ntg.x + tpitg.x;
    if (c >= args.d_inner) {
        return;
    }

    const int n    = args.n;
    const int hist = (n - 1) * args.dil;
    device const float * p = (device const float *) (past + c*args.nb_p1);

    for (int s = 0; s < args.kw; ++s) {
        const int t = (args.n_t - 1) - s;
        if (t < 0) {
            break;
        }
        device float * st = (device float *) (sto + (size_t) s * args.nb_sto_slot) + c*hist;
        for (int k = 0; k < hist; ++k) {
            const int j = (t + 1) + k;
            st[k] = j < hist ? p[j] : ((device const float *) (cur + (uint64_t)(j - hist)*args.nb_x1))[c];
        }
    }
}
