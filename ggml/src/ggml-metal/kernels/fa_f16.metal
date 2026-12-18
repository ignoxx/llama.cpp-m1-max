#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

// TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them as
//       template to be able to explore different combinations

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

#define FA_TYPES_BF \
    bfloat, \
    bfloat, \
    bfloat, \
    float,  \
    float,  \
    bfloat

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f16_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f16_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f16_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f16_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f16_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128_q16")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128, 16>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv96" )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 96>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk320_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  320, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk512_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  512, 512>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  576, 512>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_bf16_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 32,  32>;
template [[host_name("kernel_flash_attn_ext_bf16_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 40,  40>;
template [[host_name("kernel_flash_attn_ext_bf16_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 48,  48>;
template [[host_name("kernel_flash_attn_ext_bf16_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 64,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 72,  72>;
template [[host_name("kernel_flash_attn_ext_bf16_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 80,  80>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 112, 112>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 192>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 256, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 320, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 512, 512>;
template [[host_name("kernel_flash_attn_ext_bf16_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 576, 512>;
#endif

#undef FA_TYPES
#undef FA_TYPES_BF

#ifndef FA_STEEL_NSG
#define FA_STEEL_NSG 8
#endif

// Prompt attention for an f16 K/V cache with 128-wide heads (the MLX steel / MFA work split, tuned on M1 Max).
// Each simdgroup owns 8 query rows and walks all keys: Q and O stay in registers and the online softmax (exp2 domain)
// runs on the simdgroup's own S fragments, so there is no cross-simdgroup reduction. Per step of KB keys the
// threadgroup stages K (transposed, padded rows) and V tiles in shared memory, two barriers per step.
// Masked blocks are skipped per threadgroup with the blk pre-pass at 32 rows x C keys.
// Supports the f16 mask, sinks and the positions-mode relative bias; the host selects it only without ALiBi,
// softcap or kv padding. Same buffer bindings as kernel_flash_attn_ext.
template<short DK, short DV, short C, short KB>
kernel void kernel_flash_attn_ext_steel(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device       char * dst,
        device const float * bias_table,
        device const int   * bias_indices,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = FA_STEEL_NSG;
    constexpr short NQ  = 8*NSG;
    constexpr short DK8 = DK/8;
    constexpr short DV8 = DV/8;
    constexpr short KB8 = KB/8;

    // shared memory: K^T as [DK][LDK], V as [KB][LDV] (padded against bank conflicts), Q staging aliases K
    constexpr short LDK = KB + 2;
    constexpr short LDV = DV + 4;

    threadgroup half * sk = shmem_f16;
    threadgroup half * sv = shmem_f16 + DK*LDK;

    constexpr float LOG2E = 1.4426950408889634f;

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq0 = tgpig[0]*NQ;     // first query row of the threadgroup
    const int iq1 = iq0 + 8*sgitg;   // first query row of this simdgroup

    // simdgroup 8x8 fragment layout: this thread holds row fm, columns fn and fn + 1
    const short qid = tiisg/4;
    const short fm  = (qid & 4) + ((tiisg/2) % 4);
    const short fn  = (qid & 2)*2 + (tiisg % 2)*2;

    const int ikv2 = iq2/(args.ne02/args.ne_12_2);
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    device const half * pk = (device const half *) (k + ikv2*args.nb12 + ikv3*args.nb13);
    device const half * pv = (device const half *) (v + ikv2*args.nb22 + ikv3*args.nb23);

    // Q -> registers, pre-scaled into the log2 domain (staged through shared memory, 4 simdgroups at a time to cap shmem)
    simdgroup_half8x8 mq[DK8];
    {
        for (short pass = 0; pass < NSG; pass += 4) {
            if (sgitg >= pass && sgitg < pass + 4) {
                threadgroup half * sq = shmem_f16 + (sgitg - pass)*8*DK;

                device const char * q0 = q + iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;
                const float qs = args.scale*LOG2E;

                for (short j = 0; j < 8; ++j) {
                    device const float4 * q4 = (device const float4 *) (q0 + j*args.nb01);
                    const bool ok = iq1 + j < args.ne01;

                    for (short i = tiisg; i < DK/4; i += N_SIMDWIDTH) {
                        ((threadgroup half4 *) sq)[j*(DK/4) + i] = ok ? (half4) (q4[i]*qs) : half4(0.0h);
                    }
                }

                simdgroup_barrier(mem_flags::mem_threadgroup);

                FOR_UNROLL (short d = 0; d < DK8; ++d) {
                    simdgroup_load(mq[d], sq + 8*d, DK);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_float8x8 mo[DV8];
    FOR_UNROLL (short d = 0; d < DV8; ++d) {
        mo[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // running max / sum of row fm (each of the 4 threads of a row holds a copy)
    float M = -FLT_MAX/2;
    float S = 0.0f;

    const int row  = iq1 + fm;
    const int mrow = min(row, args.ne31 - 1);

    device const half * pm = (device const half *) (mask + mrow*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

    const int nblk1 = (args.ne01 + NQ - 1)/NQ;
    const int nblk0 = (args.ne11 + C - 1)/C;

    device const char * pblk = blk + (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq0/NQ)*nblk0;

    // positions-mode relative bias: query position and bias row of row fm
    const bool relpos = FC_flash_attn_ext_has_indexed_bias && args.bias_n_keys < 0;
    const int  blast  = args.bias_n_bins - 1;

    int qp = 0;
    device const float * brow = bias_table;
    if (relpos) {
        const int64_t flat_q = (int64_t) iq3*args.ne01 + min(row, args.ne01 - 1);
        qp   = bias_indices[-args.bias_n_keys + flat_q];
        brow = bias_table + flat_q*(int64_t) args.bias_query_stride + (int64_t) iq2*args.bias_n_bins;
    }

    // cooperative tile loads: each thread copies 8 consecutive halfs of one K row and one V row per pass
    constexpr short NT  = 32*NSG;
    constexpr short D8K = DK/8;
    constexpr short D8V = DV/8;

    for (int ic0 = 0; ic0 < nblk0; ++ic0) {
        const char bc = FC_flash_attn_ext_has_mask ? pblk[ic0] : 2;
        if (bc == 0) {
            continue;
        }

        for (short ib = 0; ib < C/KB; ++ib) {
            const int ik = ic0*C + ib*KB;

            // (with more threads than 8-half pieces, the extra threads idle)
            for (short idx = tiitg; idx < KB*D8K; idx += NT) {
                const short kr  = idx/D8K;
                const short kd  = (idx%D8K)*8;

                device const half4 * k4 = (device const half4 *) (pk + (int64_t) (ik + kr)*FC_flash_attn_ext_ns10 + kd);
                const half4 k0 = k4[0];
                const half4 k1 = k4[1];
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    sk[(kd + e    )*LDK + kr] = k0[e];
                    sk[(kd + e + 4)*LDK + kr] = k1[e];
                }
            }

            for (short idx = tiitg; idx < KB*D8V; idx += NT) {
                const short vr  = idx/D8V;
                const short vd  = (idx%D8V)*8;

                device const half4 * v4 = (device const half4 *) (pv + (int64_t) (ik + vr)*FC_flash_attn_ext_ns20 + vd);
                threadgroup  half4 * s4 = (threadgroup  half4 *) (sv + vr*LDV + vd);
                s4[0] = v4[0];
                s4[1] = v4[1];
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // S = Q*K^T (log2 domain)
            simdgroup_float8x8 ms[KB8];
            FOR_UNROLL (short c = 0; c < KB8; ++c) {
                ms[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short d = 0; d < DK8; ++d) {
                FOR_UNROLL (short c = 0; c < KB8; ++c) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, sk + 8*d*LDK + 8*c, LDK);
                    simdgroup_multiply_accumulate(ms[c], mq[d], mk, ms[c]);
                }
            }

            // mask + bias, step row max
            float mx = M;
            FOR_UNROLL (short c = 0; c < KB8; ++c) {
                thread auto & e = ms[c].thread_elements();

                const int kc = ik + 8*c + fn;

                if (bc != 2) {
                    const half2 m2 = *((device const half2 *) (pm + kc));
                    e[0] += float(m2[0])*LOG2E;
                    e[1] += float(m2[1])*LOG2E;
                }

                if (relpos) {
                    const int kp0 = bias_indices[kc];
                    const int kp1 = bias_indices[kc + 1];
                    const int d0  = qp - kp0;
                    const int d1  = qp - kp1;
                    e[0] += brow[kp0 >= 0 && d0 >= 0 && d0 < blast ? d0 : blast]*LOG2E;
                    e[1] += brow[kp1 >= 0 && d1 >= 0 && d1 < blast ? d1 : blast]*LOG2E;
                }

                mx = max(mx, max(e[0], e[1]));
            }

            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 8));

            const float f = exp2(M - mx);
            M = mx;

            // P = exp2(S - M) in half for the PV product
            simdgroup_half8x8 mp[KB8];
            float sum = 0.0f;
            FOR_UNROLL (short c = 0; c < KB8; ++c) {
                thread auto & e  = ms[c].thread_elements();
                thread auto & pe = mp[c].thread_elements();

                const float p0 = exp2(e[0] - M);
                const float p1 = exp2(e[1] - M);

                sum += p0 + p1;

                pe[0] = half(p0);
                pe[1] = half(p1);
            }

            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);

            S = S*f + sum;

            // O = O*f + P*V (the rescale is skipped while no row max of the simdgroup moved)
            if (!simd_all(f == 1.0f)) {
                FOR_UNROLL (short d = 0; d < DV8; ++d) {
                    thread auto & oe = mo[d].thread_elements();
                    oe[0] *= f;
                    oe[1] *= f;
                }
            }

            FOR_UNROLL (short d = 0; d < DV8; ++d) {
                FOR_UNROLL (short c = 0; c < KB8; ++c) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sv + 8*c*LDV + 8*d, LDV);
                    simdgroup_multiply_accumulate(mo[d], mp[c], mv, mo[d]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (FC_flash_attn_ext_has_sinks) {
        const float s  = ((device const float *) sinks)[iq2]*LOG2E;
        const float mx = max(M, s);
        const float f  = exp2(M - mx);

        S = S*f + exp2(s - mx);

        FOR_UNROLL (short d = 0; d < DV8; ++d) {
            thread auto & oe = mo[d].thread_elements();
            oe[0] *= f;
            oe[1] *= f;
        }
    }

    if (row < args.ne01) {
        const float inv = S == 0.0f ? 0.0f : 1.0f/S;

        device float * pd = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) row*args.ne1)*DV;

        FOR_UNROLL (short d = 0; d < DV8; ++d) {
            thread auto & oe = mo[d].thread_elements();
            *((device float2 *) (pd + 8*d + fn)) = float2(oe[0], oe[1])*inv;
        }
    }
}

#define FA_STEEL_KB 16
// simdgroups per threadgroup (8 query rows each); keep in sync with steel_nsg in ggml-metal-ops.cpp
#ifndef FA_STEEL_NSG
#define FA_STEEL_NSG 8
#endif

template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128_steel")]] kernel decltype(kernel_flash_attn_ext_steel<128, 128, 64, FA_STEEL_KB>) kernel_flash_attn_ext_steel<128, 128, 64, FA_STEEL_KB>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256_steel")]] kernel decltype(kernel_flash_attn_ext_steel<256, 256, 64, FA_STEEL_KB>) kernel_flash_attn_ext_steel<256, 256, 64, FA_STEEL_KB>;
