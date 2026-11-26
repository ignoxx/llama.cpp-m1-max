#include "common.h"
#include "dequantize.h"

// Decode attention for grouped-query heads on the simdgroup matrix units (Apple7+, no tensor API).
//
// The vec kernels run one threadgroup per query head, so every K/V block is read and dequantized once per query head
// and each key costs a simdgroup reduction. Here one simdgroup takes one KV head, 8 query rows (token, query head) of
// that KV head and a strided share of the KV blocks (32 keys each), all in registers:
//   S^T[32 keys, 8 rows] = K[32, DK] * Q^T[DK, 8]     (8x8 MMAs, K dequantized straight into the fragments)
//   online softmax per row on the fragment elements (3 lane shuffles per reduction)
//   O^T[DV, 8 rows] += V^T[DV, 32] * P^T[32, 8]        (P^T is S^T's fragment layout: P never leaves the registers)
// Each simdgroup writes its partial O, S and M into its own slot of the vec kernels' split buffer, and
// kernel_flash_attn_ext_vec_reduce merges the NWG slots. K/V are f16 or q8_0, DK = DV = 128.
// Masks, sinks and the indexed (relative position) bias as in the vec kernels; no ALiBi, softcap or K/V row lists.
//
// Fragment layout (8x8): lane l holds the elements (fm, fn) and (fm, fn + 1), fm from the lane bits 4, 2, 1 and
// fn from the lane bits 3, 0 - so a reduction over the rows fm of a column is a shuffle-xor over 2, 4 and 16.

constant bool    FC_flash_attn_ext_gqa_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_GQA + 0)]];
constant bool    FC_flash_attn_ext_gqa_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_GQA + 1)]];
constant bool    FC_flash_attn_ext_gqa_has_ib    [[function_constant(FC_FLASH_ATTN_EXT_GQA + 2)]];
constant int32_t FC_flash_attn_ext_gqa_G         [[function_constant(FC_FLASH_ATTN_EXT_GQA + 3)]];
constant int32_t FC_flash_attn_ext_gqa_nwg       [[function_constant(FC_FLASH_ATTN_EXT_GQA + 4)]];

// N consecutive elements [i0, i0 + N) of a K/V row (i0 % N == 0, N = 16 or 32: within one q8_0 block)
template <typename T> struct fa_gqa_kv;

template <> struct fa_gqa_kv<half> {
    template <short N>
    static inline void load(device const char * row, int i0, thread half * out) {
        device const half4 * p = (device const half4 *) row + i0/4;
        FOR_UNROLL (short i = 0; i < N/4; ++i) {
            const half4 x = p[i];
            out[4*i + 0] = x[0];
            out[4*i + 1] = x[1];
            out[4*i + 2] = x[2];
            out[4*i + 3] = x[3];
        }
    }
};

template <> struct fa_gqa_kv<block_q8_0> {
    template <short N>
    static inline void load(device const char * row, int i0, thread half * out) {
        device const block_q8_0 * b = (device const block_q8_0 *) row + i0/QK8_0;
        const half d = b->d;
        // the quants are 2-byte aligned (34-byte blocks)
        device const ushort * qs = (device const ushort *) b->qs + (i0%QK8_0)/2;
        FOR_UNROLL (short i = 0; i < N/2; ++i) {
            const half2 x = half2(as_type<char2>(qs[i]))*d;
            out[2*i + 0] = x[0];
            out[2*i + 1] = x[1];
        }
    }
};

template <typename KV, short DK, short DV>
kernel void kernel_flash_attn_ext_gqa(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        device const char * idx,
        device const float * bias_table,
        device const int   * bias_indices,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    constexpr short R   = 8;  // query rows per simdgroup
    constexpr short C   = 32; // keys per block
    constexpr short NDK = DK/8;
    constexpr short NDV = DV/8;
    constexpr short DV4 = DV/4;

    static_assert(DK == 128 && DV == 128, "the fragment loads assume 128-wide heads");

    const int G   = FC_flash_attn_ext_gqa_G;
    const int NWG = FC_flash_attn_ext_gqa_nwg;

    const int iwg  = tgpig[2]%NWG;
    const int iq3  = tgpig[2]/NWG;
    const int ikv2 = tgpig[1];
    const int iq1  = tgpig[0];

    const int ikv3 = iq3/(args.ne03/args.ne_12_3);
    k += ikv2*args.nb12 + ikv3*args.nb13;
    v += ikv2*args.nb22 + ikv3*args.nb23;

    const short fm = 4*((tiisg >> 4) & 1) + 2*((tiisg >> 2) & 1) + ((tiisg >> 1) & 1);
    const short fn = 4*((tiisg >> 3) & 1) + 2*(tiisg & 1);

    // this lane's two query rows fn + p: token, query head, validity (padded rows clamp to the first row)
    const int NR = args.ne01*G;
    bool ok[2];
    int  rt[2];
    int  rh[2];
    FOR_UNROLL (short p = 0; p < 2; ++p) {
        const int r  = iq1*R + fn + p;
        ok[p] = r < NR;
        const int rc = ok[p] ? r : iq1*R;
        rt[p] = rc/G;
        rh[p] = ikv2*G + rc%G;
    }

    // Q^T fragments, prescaled: rows are the head dimension, permuted so that a lane's K elements are contiguous:
    // row m of fragment j is element 32*(m/2) + 2*j + m%2 (the same permutation as the K loads below)
    simdgroup_half8x8 qb[NDK];
    {
        device const float * q0 = (device const float *) (q + rt[0]*args.nb01 + rh[0]*args.nb02 + iq3*args.nb03);
        device const float * q1 = (device const float *) (q + rt[1]*args.nb01 + rh[1]*args.nb02 + iq3*args.nb03);
        FOR_UNROLL (short j = 0; j < NDK; ++j) {
            // fragment element (fm, fn + p) = Q[row fn + p][d(j, fm)]
            const short d = 32*(fm/2) + 2*j + fm%2;
            qb[j].thread_elements()[0] = ok[0] ? (half) (q0[d]*args.scale) : (half) 0.0f;
            qb[j].thread_elements()[1] = ok[1] ? (half) (q1[d]*args.scale) : (half) 0.0f;
        }
    }

    // O^T: rows are the value dimension, row m of fragment j is element 16*m + j (contiguous V loads)
    simdgroup_float8x8 o[NDV];
    FOR_UNROLL (short j = 0; j < NDV; ++j) {
        o[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    float M[2] = { -FLT_MAX/2, -FLT_MAX/2 };
    float S[2] = { 0.0f, 0.0f };

    const bool relpos = FC_flash_attn_ext_gqa_has_ib && args.bias_n_keys < 0;

    device const half * pm[2];
    int qpos[2];
    device const float * brow[2];
    FOR_UNROLL (short p = 0; p < 2; ++p) {
        pm[p] = (device const half *) (mask + (iq3%args.ne33)*args.nb33 + rt[p]*args.nb31 + (rh[p]%args.ne32)*args.nb32);
        const int64_t flat_q = (int64_t) iq3*args.ne01 + rt[p];
        qpos[p] = relpos ? bias_indices[-args.bias_n_keys + flat_q] : 0;
        brow[p] = bias_table + flat_q*(int64_t) args.bias_query_stride + (int64_t) rh[p]*args.bias_n_bins;
    }

    for (int ib = iwg; ib*C < args.ne11; ib += NWG) {
        const int ic = ib*C;

        // S^T = K Q^T: fragment element (fm, fn + p) of tile kt = score of key ic + 8*kt + fm, row fn + p
        float s[C/8][2];
        FOR_UNROLL (short kt = 0; kt < C/8; ++kt) {
            half kr[32];
            fa_gqa_kv<KV>::template load<32>(k + min(ic + kt*8 + fm, args.ne11 - 1)*args.nb11, 32*(fn/2), kr);

            simdgroup_float8x8 st = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short j = 0; j < NDK; ++j) {
                // element (fm, c) of K tile j: key fm, head element d(j, c) = 32*(c/2) + 2*j + c%2, c = fn, fn + 1
                simdgroup_half8x8 ka;
                ka.thread_elements()[0] = kr[2*j + 0];
                ka.thread_elements()[1] = kr[2*j + 1];
                simdgroup_multiply_accumulate(st, ka, qb[j], st);
            }
            s[kt][0] = st.thread_elements()[0];
            s[kt][1] = st.thread_elements()[1];
        }

        // mask and bias
        FOR_UNROLL (short kt = 0; kt < C/8; ++kt) {
            const int  kk = ic + kt*8 + fm;
            const bool kv = kk < args.ne11;
            const int  kpos = relpos && kv ? bias_indices[kk] : 0;
            FOR_UNROLL (short p = 0; p < 2; ++p) {
                float m = 0.0f;
                if (!kv || !ok[p]) {
                    m = -INFINITY;
                } else {
                    if (FC_flash_attn_ext_gqa_has_mask) {
                        m = (float) pm[p][kk];
                    }
                    if (FC_flash_attn_ext_gqa_has_ib && m != -INFINITY) {
                        if (relpos) {
                            const int d    = qpos[p] - kpos;
                            const int last = args.bias_n_bins - 1;
                            m += brow[p][kpos >= 0 && d >= 0 && d < last ? d : last];
                        } else {
                            const int64_t flat_q = (int64_t) iq3*args.ne01 + rt[p];
                            m = (float) fa_add_indexed_bias((half) m, bias_table, bias_indices, flat_q, rh[p], kk, args.bias_n_bins, args.bias_n_keys, args.bias_query_stride);
                        }
                    }
                }
                // a masked key stays -inf even when K holds garbage
                s[kt][p] = m == -INFINITY ? -INFINITY : s[kt][p] + m;
            }
        }

        // online softmax per row: the keys of a row are spread over the 4 tiles and the lane bits 4, 2, 1
        float ms[2];
        simdgroup_half8x8 pb[C/8];
        FOR_UNROLL (short p = 0; p < 2; ++p) {
            float mx = max(max(s[0][p], s[1][p]), max(s[2][p], s[3][p]));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 16));

            const float mn = max(M[p], mx);
            ms[p] = exp(M[p] - mn);

            float sum = 0.0f;
            FOR_UNROLL (short kt = 0; kt < C/8; ++kt) {
                const float e = exp(s[kt][p] - mn);
                pb[kt].thread_elements()[p] = (half) e;
                sum += e;
            }
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 4);
            sum += simd_shuffle_xor(sum, 16);

            S[p] = S[p]*ms[p] + sum;
            M[p] = mn;
        }

        // O^T = O^T diag(ms) + V^T P^T
        FOR_UNROLL (short j = 0; j < NDV; ++j) {
            o[j].thread_elements()[0] *= ms[0];
            o[j].thread_elements()[1] *= ms[1];
        }
        FOR_UNROLL (short kt = 0; kt < C/8; ++kt) {
            // element (fm, fn + p) of V^T tile j: value element 16*fm + j of key ic + 8*kt + fn + p
            half vr0[16];
            half vr1[16];
            fa_gqa_kv<KV>::template load<16>(v + min(ic + kt*8 + fn + 0, args.ne11 - 1)*args.nb21, 16*fm, vr0);
            fa_gqa_kv<KV>::template load<16>(v + min(ic + kt*8 + fn + 1, args.ne11 - 1)*args.nb21, 16*fm, vr1);
            FOR_UNROLL (short j = 0; j < NDV; ++j) {
                simdgroup_half8x8 va;
                va.thread_elements()[0] = vr0[j];
                va.thread_elements()[1] = vr1[j];
                simdgroup_multiply_accumulate(o[j], va, pb[kt], o[j]);
            }
        }
    }

    // the sinks join the softmax once, in slot 0
    if (FC_flash_attn_ext_gqa_has_sinks && iwg == 0) {
        FOR_UNROLL (short p = 0; p < 2; ++p) {
            const float sk = ok[p] ? ((device const float *) sinks)[rh[p]] : -INFINITY;
            const float mn = max(M[p], sk);
            const float a  = exp(M[p] - mn);

            S[p] = S[p]*a + exp(sk - mn);
            M[p] = mn;
            FOR_UNROLL (short j = 0; j < NDV; ++j) {
                o[j].thread_elements()[p] *= a;
            }
        }
    }

    // partial results in the split layout of kernel_flash_attn_ext_vec_reduce: lane (fm, fn + p) holds the value
    // elements 16*fm + [0, 16) of row fn + p
    const int64_t nrows = (int64_t) args.ne3*args.ne2*args.ne1;

    device float4 * dst4 = (device float4 *) dst;
    device float  * dst1 = (device float  *) dst + nrows*DV*NWG;

    FOR_UNROLL (short p = 0; p < 2; ++p) {
        if (!ok[p]) {
            continue;
        }
        const int64_t rid = (int64_t) iq3*args.ne2*args.ne1 + rh[p] + rt[p]*args.ne1;

        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const float4 x = float4(o[4*i + 0].thread_elements()[p], o[4*i + 1].thread_elements()[p],
                                    o[4*i + 2].thread_elements()[p], o[4*i + 3].thread_elements()[p]);
            dst4[rid*DV4*NWG + NWG*(4*fm + i) + iwg] = x;
        }
        if (fm == 0) {
            dst1[rid*(2*NWG) + 2*iwg + 0] = S[p];
            dst1[rid*(2*NWG) + 2*iwg + 1] = M[p];
        }
    }
}

typedef decltype(kernel_flash_attn_ext_gqa<half, 128, 128>) flash_attn_ext_gqa_t;

template [[host_name("kernel_flash_attn_ext_gqa_f16_dk128_dv128")]]  kernel flash_attn_ext_gqa_t kernel_flash_attn_ext_gqa<half,       128, 128>;
template [[host_name("kernel_flash_attn_ext_gqa_q8_0_dk128_dv128")]] kernel flash_attn_ext_gqa_t kernel_flash_attn_ext_gqa<block_q8_0, 128, 128>;
