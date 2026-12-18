#include "common.h"
#include "dequantize.h"
// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ=8 quants at a time via 64-bit short4 loads + half4 ALU
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        device const float4 * yb4 = (device const float4 *) yb;
        const half4 y0 = half4(yb4[0]);
        const half4 y1 = half4(yb4[1]);

        short4 sv[NR0];
        half   dd[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sv[row] = *(device const short4 *) (ax[row][ib].qs + il*NQ);
            dd[row] = ax[row][ib].d;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const char4 q0 = as_type<char4>(sv[row].xy);
            const char4 q1 = as_type<char4>(sv[row].zw);
            const half4 p  = half4(q0) * y0 + half4(q1) * y1;
            sumf[row] += float(dd[row]) * ((float(p.x) + float(p.y)) + (float(p.z) + float(p.w)));
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;

// Fused UNARY(SILU) + MUL_MAT(BF16, F32): each simdgroup computes silu(x) once in registers and dots against 8 BF16 rows
[[host_name("kernel_mul_mv_silu_bf16_f32")]]
kernel void kernel_mul_mv_silu_bf16_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int NR0 = 2;

    const int first_row = ((int) tgpig.x * NSG + (int) sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const int r1 = (int) tgpig.y;
    const int n4 = args.ne00 >> 2;

    device const float4 * y4 = (device const float4 *) (src1 + (uint64_t) r1 * args.nb11);

    float sumf[NR0] = { 0.f };

    for (int i = (int) tiisg; i < n4; i += 32) {
        const float4 xv = y4[i];
        const float4 sv = xv / (1.0f + exp(-xv));

        device const char * row_ptr = src0 + (uint64_t) first_row * args.nb01 + (uint64_t) i * 8;
        FOR_UNROLL (int row = 0; row < NR0; ++row) {
            if (first_row + row < args.ne01) {
                const bfloat4 wv = *(device const bfloat4 *) row_ptr;
                sumf[row] += dot(float4(wv), sv);
            }
            row_ptr += args.nb01;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) r1 * args.ne0;
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        if (first_row + row < args.ne01) {
            const float s = simd_sum(sumf[row]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = s;
            }
        }
    }
}
#endif

template<short NR0, typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    threadgroup float * lut = (threadgroup float *) shmem;
    for (int i = tiisg + sgitg*NW; i < 256; i += NSG*NW) {
        lut[i] = f8_e4m3_to_fp32((uint8_t) i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const uint8_t * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const uint8_t *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short row = 0; row < NR0; row++) {
            device const uint8_t * xb = ax[row] + ib*NB + il*NF;
            device const T1      * yb = y       + ib*NB + il*NF;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += lut[xb[i]] * (float) yb[i];
            }

            sumf[row] += sumq;
        }
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += lut[ax[row][i]] * (float) y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem + 256*sizeof(float));
}

template<typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f8_e4m3_impl<2, T1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T1>
kernel void kernel_mul_mv_f8_e4m3(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f8_e4m3_disp<T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_f8_e4m3<float>) mul_mv_f8_e4m3;

template [[host_name("kernel_mul_mv_f8_e4m3_f32")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<float>;
template [[host_name("kernel_mul_mv_f8_e4m3_f16")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_f8_e4m3_bf16")]] kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

// Vectorized mat-vec for small K (32 <= ne00 <= 256, ne00 % 4 == 0): L lanes per row, 32/L rows per simdgroup,
// coalesced vec4 loads and warp-only shuffle reduction (no threadgroup memory or barriers).
template<typename T0, typename T1, short L>
kernel void kernel_mul_mv_t_t_small_k(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    constexpr short RPSG = N_SIMDWIDTH / L;

    const short row_in_sg = tiisg / L;
    const short lx        = tiisg % L;

    const int r0 = tgpig.x*args.nr0 + sgitg*RPSG + row_in_sg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    if (r0 >= args.ne01) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t) r1*args.nb11 + (i12             )*args.nb12 + (i13             )*args.nb13;

    device const T04 * x4 = (device const T04 *) (src0 + offset0);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    const int n4 = args.ne00 / 4;

    float sum = 0.0f;
    for (int i = lx; i < n4; i += L) {
        sum += dot(float4(x4[i]), float4(y4[i]));
    }

    FOR_UNROLL (short o = L / 2; o >= 1; o >>= 1) {
        sum += simd_shuffle_xor(sum, o);
    }

    if (lx == 0) {
        device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
        dst_f32[r0] = sum;
    }
}

typedef decltype(kernel_mul_mv_t_t_small_k<half, float, 4>) mul_mv_t_t_small_k_t;

template [[host_name("kernel_mul_mv_f32_f32_sk4")]]   kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<float, float, 4>;
template [[host_name("kernel_mul_mv_f16_f32_sk4")]]   kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<half,  float, 4>;
template [[host_name("kernel_mul_mv_f16_f16_sk4")]]   kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<half,  half,  4>;
template [[host_name("kernel_mul_mv_f32_f32_sk8")]]   kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<float, float, 8>;
template [[host_name("kernel_mul_mv_f16_f32_sk8")]]   kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<half,  float, 8>;
template [[host_name("kernel_mul_mv_f16_f16_sk8")]]   kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<half,  half,  8>;
template [[host_name("kernel_mul_mv_f32_f32_sk16")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<float, float, 16>;
template [[host_name("kernel_mul_mv_f16_f32_sk16")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<half,  float, 16>;
template [[host_name("kernel_mul_mv_f16_f16_sk16")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<half,  half,  16>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_sk4")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<bfloat, float,  4>;
template [[host_name("kernel_mul_mv_bf16_bf16_sk4")]] kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<bfloat, bfloat, 4>;
template [[host_name("kernel_mul_mv_f32_bf16_sk4")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<float,  bfloat, 4>;
template [[host_name("kernel_mul_mv_bf16_f32_sk8")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<bfloat, float,  8>;
template [[host_name("kernel_mul_mv_bf16_bf16_sk8")]] kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<bfloat, bfloat, 8>;
template [[host_name("kernel_mul_mv_f32_bf16_sk8")]]  kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<float,  bfloat, 8>;
template [[host_name("kernel_mul_mv_bf16_f32_sk16")]] kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<bfloat, float,  16>;
template [[host_name("kernel_mul_mv_bf16_bf16_sk16")]]kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<bfloat, bfloat, 16>;
template [[host_name("kernel_mul_mv_f32_bf16_sk16")]] kernel mul_mv_t_t_small_k_t kernel_mul_mv_t_t_small_k<float,  bfloat, 16>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        const float4 yl0 = *(device const float4 *)(y4 +   0);
        const float4 yl1 = *(device const float4 *)(y4 +   4);
        const float4 yl2 = *(device const float4 *)(y4 +  32);
        const float4 yl3 = *(device const float4 *)(y4 +  36);
        const float4 yh0 = *(device const float4 *)(y4 + 128);
        const float4 yh1 = *(device const float4 *)(y4 + 132);
        const float4 yh2 = *(device const float4 *)(y4 + 160);
        const float4 yh3 = *(device const float4 *)(y4 + 164);

        const float4 sumy = {
            (yl0[0] + yl0[1] + yl0[2] + yl0[3]) + (yl1[0] + yl1[1] + yl1[2] + yl1[3]),
            (yl2[0] + yl2[1] + yl2[2] + yl2[3]) + (yl3[0] + yl3[1] + yl3[2] + yl3[3]),
            (yh0[0] + yh0[1] + yh0[2] + yh0[3]) + (yh1[0] + yh1[1] + yh1[2] + yh1[3]),
            (yh2[0] + yh2[1] + yh2[2] + yh2[3]) + (yh3[0] + yh3[1] + yh3[2] + yh3[3]),
        };

        const float4 yl_e = { yl0[0], yl0[2], yl1[0], yl1[2] };
        const float4 yl_o = { yl0[1], yl0[3], yl1[1], yl1[3] };
        const float4 yl_he = { yl2[0], yl2[2], yl3[0], yl3[2] };
        const float4 yl_ho = { yl2[1], yl2[3], yl3[1], yl3[3] };
        const float4 yh_e = { yh0[0], yh0[2], yh1[0], yh1[2] };
        const float4 yh_o = { yh0[1], yh0[3], yh1[1], yh1[3] };
        const float4 yh_he = { yh2[0], yh2[2], yh3[0], yh3[2] };
        const float4 yh_ho = { yh2[1], yh2[3], yh3[1], yh3[3] };

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            const ushort4 v1 = *(device const ushort4 *) q1;
            const ushort4 v2 = *(device const ushort4 *) (q1 + 32);

            const float a10 = dot(yl_e,  float4(v1 & 0x000Fu));
            const float a11 = dot(yl_o,  float4(v1 & 0x0F00u));
            const float a12 = dot(yl_he, float4(v1 & 0x00F0u));
            const float a13 = dot(yl_ho, float4(v1 & 0xF000u));
            const float a20 = dot(yh_e,  float4(v2 & 0x000Fu));
            const float a21 = dot(yh_o,  float4(v2 & 0x0F00u));
            const float a22 = dot(yh_he, float4(v2 & 0x00F0u));
            const float a23 = dot(yh_ho, float4(v2 & 0xF000u));

            sumf[row] += dh[0] * ((a10 + 1.f/256.f * a11) * sc8[0] +
                                  (a12 + 1.f/256.f * a13) * sc8[1] * 1.f/16.f +
                                  (a20 + 1.f/256.f * a21) * sc8[4] +
                                  (a22 + 1.f/256.f * a23) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_id_swiglu_q4_K_f32")]]
kernel void kernel_mul_mv_id_swiglu_q4_K_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = N_R0_Q4_K;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0  = tgpig.x;
    const int ii1 = tgpig.y;
    const int ii2 = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const int i02 = *(device const int32_t *) (ids + ii1*sizeof(int32_t) + ii2*args.nbi1);
    if (i02 < 0 || i02 >= args.ne02) {
        return;
    }

    const int i11 = ii1 % args.ne11;
    const int i12 = ii2;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (uint64_t) i02*args.nb02;
    const uint64_t offset1 = (uint64_t) i11*args.nb11 + (uint64_t) i12*args.nb12;

    device const block_q4_K * xg = (device const block_q4_K *) (src0_gate + offset0);
    device const block_q4_K * xu = (device const block_q4_K *) (src0_up   + offset0);
    device const float      * y  = (device const float      *) (src1      + offset1);

    float sumg[nr0] = {0.f};
    float sumu[nr0] = {0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        const float4 yl0 = *(device const float4 *)(y4 +   0);
        const float4 yl1 = *(device const float4 *)(y4 +   4);
        const float4 yl2 = *(device const float4 *)(y4 +  32);
        const float4 yl3 = *(device const float4 *)(y4 +  36);
        const float4 yh0 = *(device const float4 *)(y4 + 128);
        const float4 yh1 = *(device const float4 *)(y4 + 132);
        const float4 yh2 = *(device const float4 *)(y4 + 160);
        const float4 yh3 = *(device const float4 *)(y4 + 164);

        const float4 sumy = {
            (yl0[0] + yl0[1] + yl0[2] + yl0[3]) + (yl1[0] + yl1[1] + yl1[2] + yl1[3]),
            (yl2[0] + yl2[1] + yl2[2] + yl2[3]) + (yl3[0] + yl3[1] + yl3[2] + yl3[3]),
            (yh0[0] + yh0[1] + yh0[2] + yh0[3]) + (yh1[0] + yh1[1] + yh1[2] + yh1[3]),
            (yh2[0] + yh2[1] + yh2[2] + yh2[3]) + (yh3[0] + yh3[1] + yh3[2] + yh3[3]),
        };

        const float4 yl_e  = { yl0[0], yl0[2], yl1[0], yl1[2] };
        const float4 yl_o  = { yl0[1], yl0[3], yl1[1], yl1[3] };
        const float4 yl_he = { yl2[0], yl2[2], yl3[0], yl3[2] };
        const float4 yl_ho = { yl2[1], yl2[3], yl3[1], yl3[3] };
        const float4 yh_e  = { yh0[0], yh0[2], yh1[0], yh1[2] };
        const float4 yh_o  = { yh0[1], yh0[3], yh1[1], yh1[3] };
        const float4 yh_he = { yh2[0], yh2[2], yh3[0], yh3[2] };
        const float4 yh_ho = { yh2[1], yh2[3], yh3[1], yh3[3] };

        // gate rows
        {
            device const uint16_t * sc = (device const uint16_t *) xg[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) xg[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xg[ib].d;

            for (short row = 0; row < nr0; row++) {
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

                const ushort4 v1 = *(device const ushort4 *) q1;
                const ushort4 v2 = *(device const ushort4 *) (q1 + 32);

                const float a10 = dot(yl_e,  float4(v1 & 0x000Fu));
                const float a11 = dot(yl_o,  float4(v1 & 0x0F00u));
                const float a12 = dot(yl_he, float4(v1 & 0x00F0u));
                const float a13 = dot(yl_ho, float4(v1 & 0xF000u));
                const float a20 = dot(yh_e,  float4(v2 & 0x000Fu));
                const float a21 = dot(yh_o,  float4(v2 & 0x0F00u));
                const float a22 = dot(yh_he, float4(v2 & 0x00F0u));
                const float a23 = dot(yh_ho, float4(v2 & 0xF000u));

                sumg[row] += dh[0] * ((a10 + 1.f/256.f * a11) * sc8[0] +
                                      (a12 + 1.f/256.f * a13) * sc8[1] * 1.f/16.f +
                                      (a20 + 1.f/256.f * a21) * sc8[4] +
                                      (a22 + 1.f/256.f * a23) * sc8[5] * 1.f/16.f) -
                             dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

                q1 += args.nb01/2;
                sc += args.nb01/2;
                dh += args.nb01/2;
            }
        }

        // up rows
        {
            device const uint16_t * sc = (device const uint16_t *) xu[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) xu[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xu[ib].d;

            for (short row = 0; row < nr0; row++) {
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

                const ushort4 v1 = *(device const ushort4 *) q1;
                const ushort4 v2 = *(device const ushort4 *) (q1 + 32);

                const float a10 = dot(yl_e,  float4(v1 & 0x000Fu));
                const float a11 = dot(yl_o,  float4(v1 & 0x0F00u));
                const float a12 = dot(yl_he, float4(v1 & 0x00F0u));
                const float a13 = dot(yl_ho, float4(v1 & 0xF000u));
                const float a20 = dot(yh_e,  float4(v2 & 0x000Fu));
                const float a21 = dot(yh_o,  float4(v2 & 0x0F00u));
                const float a22 = dot(yh_he, float4(v2 & 0x00F0u));
                const float a23 = dot(yh_ho, float4(v2 & 0xF000u));

                sumu[row] += dh[0] * ((a10 + 1.f/256.f * a11) * sc8[0] +
                                      (a12 + 1.f/256.f * a13) * sc8[1] * 1.f/16.f +
                                      (a20 + 1.f/256.f * a21) * sc8[4] +
                                      (a22 + 1.f/256.f * a23) * sc8[5] * 1.f/16.f) -
                             dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

                q1 += args.nb01/2;
                sc += args.nb01/2;
                dh += args.nb01/2;
            }
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) (dst + (uint64_t) ii1*args.nb1 + (uint64_t) ii2*(args.ne1*args.nb1));

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// Fused Q4_0 MoE gate_exps + up_exps + SwiGLU decode kernel (zero-LUT half4 arithmetic).
[[host_name("kernel_mul_mv_id_swiglu_q4_0_f32")]]
kernel void kernel_mul_mv_id_swiglu_q4_0_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = N_R0_Q4_0;

    const int r0  = tgpig.x;
    const int ii1 = tgpig.y;
    const int ii2 = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const int i02 = *(device const int32_t *) (ids + ii1*sizeof(int32_t) + ii2*args.nbi1);
    if (i02 < 0 || i02 >= args.ne02) {
        return;
    }

    const int i11 = ii1 % args.ne11;
    const int i12 = ii2;

    const int nb   = args.ne00 / QK4_0;
    const short ix = tiisg / 2; // 0..15 blocks per step
    const short it = tiisg % 2; // 0 or 1 (16 elements per thread)

    device const block_q4_0 * xgp[nr0];
    device const block_q4_0 * xup[nr0];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t off = (uint64_t) rr*args.nb01 + (uint64_t) i02*args.nb02;
        xgp[row] = (device const block_q4_0 *) (src0_gate + off) + ix;
        xup[row] = (device const block_q4_0 *) (src0_up   + off) + ix;
    }

    device const float * yb = (device const float *) (src1 + (uint64_t) i11*args.nb11 + (uint64_t) i12*args.nb12) + ix*QK4_0 + it*8;

    float sumg[nr0] = {0.f};
    float sumu[nr0] = {0.f};

    for (int ib = ix; ib < nb; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;
        const half4 y0 = (half4) y4[0];
        const half4 y1 = (half4) y4[4];
        const half4 y2 = (half4) y4[1];
        const half4 y3 = (half4) y4[5];
        const half4 ys = y0 + y1 + y2 + y3;
        const float sy = -8.0f * ((float) ys[0] + (float) ys[1] + (float) ys[2] + (float) ys[3]);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const uint16_t * q4g = (device const uint16_t *) (xgp[row]->qs + 8*it);
            const uint32_t wg0 = q4g[0] | ((uint32_t) q4g[1] << 16);
            const uint32_t wg1 = q4g[2] | ((uint32_t) q4g[3] << 16);
            const half4 ag = half4(as_type<uchar4>(wg0 & 0x0f0f0f0fu)) * y0
                           + half4(as_type<uchar4>((wg0 >> 4) & 0x0f0f0f0fu)) * y1
                           + half4(as_type<uchar4>(wg1 & 0x0f0f0f0fu)) * y2
                           + half4(as_type<uchar4>((wg1 >> 4) & 0x0f0f0f0fu)) * y3;
            sumg[row] += (float) xgp[row]->d * (((float) ag[0] + (float) ag[1] + (float) ag[2] + (float) ag[3]) + sy);
            xgp[row] += 16;

            device const uint16_t * q4u = (device const uint16_t *) (xup[row]->qs + 8*it);
            const uint32_t wu0 = q4u[0] | ((uint32_t) q4u[1] << 16);
            const uint32_t wu1 = q4u[2] | ((uint32_t) q4u[3] << 16);
            const half4 au = half4(as_type<uchar4>(wu0 & 0x0f0f0f0fu)) * y0
                           + half4(as_type<uchar4>((wu0 >> 4) & 0x0f0f0f0fu)) * y1
                           + half4(as_type<uchar4>(wu1 & 0x0f0f0f0fu)) * y2
                           + half4(as_type<uchar4>((wu1 >> 4) & 0x0f0f0f0fu)) * y3;
            sumu[row] += (float) xup[row]->d * (((float) au[0] + (float) au[1] + (float) au[2] + (float) au[3]) + sy);
            xup[row] += 16;
        }

        yb += 16 * QK4_0;
    }

    device float * dst_f32 = (device float *) (dst + (uint64_t) ii1*args.nb1 + (uint64_t) ii2*(args.ne1*args.nb1));

    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0 && first_row + row < args.ne0) {
            dst_f32[first_row + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// Fused Q4_0 MoE down_exps + weighted expert reduction decode kernel (zero-LUT half4 arithmetic).
[[host_name("kernel_mul_mv_id_reduce_q4_0_f32")]]
kernel void kernel_mul_mv_id_reduce_q4_0_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const char * weights,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = N_R0_Q4_0;

    const int r0  = tgpig.x;
    const int ii2 = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const int nb   = args.ne00 / QK4_0;
    const short ix = tiisg / 2; // 0..15
    const short it = tiisg % 2; // 0 or 1

    float total[nr0] = { 0.f };
    device const float * w_tok = (device const float *) weights + (uint64_t) ii2 * args.nei0;

    for (int ii1 = 0; ii1 < args.nei0; ++ii1) {
        const int i02 = *(device const int32_t *) (ids + ii1 * sizeof(int32_t) + ii2 * args.nbi1);
        if (i02 < 0 || i02 >= args.ne02) {
            continue;
        }
        const float w_exp = w_tok[ii1];
        const int i11 = ii1 % args.ne11;

        device const block_q4_0 * xp[nr0];
        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            const int rr = min(first_row + row, args.ne01 - 1);
            xp[row] = (device const block_q4_0 *) (src0 + (uint64_t) rr * args.nb01 + (uint64_t) i02 * args.nb02) + ix;
        }

        device const float * yb = (device const float *) (src1 + (uint64_t) i11 * args.nb11 + (uint64_t) ii2 * args.nb12) + ix*QK4_0 + it*8;

        float sumf[nr0] = { 0.f };
        for (int ib = ix; ib < nb; ib += 16) {
            device const float4 * y4 = (device const float4 *) yb;
            const half4 y0 = (half4) y4[0];
            const half4 y1 = (half4) y4[4];
            const half4 y2 = (half4) y4[1];
            const half4 y3 = (half4) y4[5];
            const half4 ys = y0 + y1 + y2 + y3;
            const float sy = -8.0f * ((float) ys[0] + (float) ys[1] + (float) ys[2] + (float) ys[3]);

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const uint16_t * q4 = (device const uint16_t *) (xp[row]->qs + 8*it);
                const uint32_t w0 = q4[0] | ((uint32_t) q4[1] << 16);
                const uint32_t w1 = q4[2] | ((uint32_t) q4[3] << 16);
                const half4 a = half4(as_type<uchar4>(w0 & 0x0f0f0f0fu)) * y0
                              + half4(as_type<uchar4>((w0 >> 4) & 0x0f0f0f0fu)) * y1
                              + half4(as_type<uchar4>(w1 & 0x0f0f0f0fu)) * y2
                              + half4(as_type<uchar4>((w1 >> 4) & 0x0f0f0f0fu)) * y3;
                sumf[row] += (float) xp[row]->d * (((float) a[0] + (float) a[1] + (float) a[2] + (float) a[3]) + sy);
                xp[row] += 16;
            }
            yb += 16 * QK4_0;
        }

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            total[row] += w_exp * sumf[row];
        }
    }

    device float * dst_f32 = (device float *) (dst + (uint64_t) ii2 * args.nb1);

    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const float sum_all = simd_sum(total[row]);
        if (tiisg == 0 && first_row + row < args.ne0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uchar s1 = 2*iq;
    const uchar s2 = s1 + 1;
    const uchar s3 = s1 + 4;
    const uchar s4 = s2 + 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        const float4 yl0 = *(device const float4 *)(y1 +  0);
        const float4 yl1 = *(device const float4 *)(y1 +  4);
        const float4 yl2 = *(device const float4 *)(y1 + 32);
        const float4 yl3 = *(device const float4 *)(y1 + 36);
        const float4 yh0 = *(device const float4 *)(y2 +  0);
        const float4 yh1 = *(device const float4 *)(y2 +  4);
        const float4 yh2 = *(device const float4 *)(y2 + 32);
        const float4 yh3 = *(device const float4 *)(y2 + 36);

        const float4 s_yl01 = yl0 + yl1;
        const float4 s_yl23 = yl2 + yl3;
        const float4 s_yh01 = yh0 + yh1;
        const float4 s_yh23 = yh2 + yh3;
        const float4 sumy = {
            (s_yl01[0] + s_yl01[1]) + (s_yl01[2] + s_yl01[3]),
            (s_yl23[0] + s_yl23[1]) + (s_yl23[2] + s_yl23[3]),
            (s_yh01[0] + s_yh01[1]) + (s_yh01[2] + s_yh01[3]),
            (s_yh23[0] + s_yh23[1]) + (s_yh23[2] + s_yh23[3]),
        };

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            const uchar4 q1_0 = *(device const uchar4 *)(q1 + 0);
            const uchar4 q1_1 = *(device const uchar4 *)(q1 + 4);
            const uchar4 q2_0 = *(device const uchar4 *)(q2 + 0);
            const uchar4 q2_1 = *(device const uchar4 *)(q2 + 4);
            const uchar4 h0   = *(device const uchar4 *)(qh + 0);
            const uchar4 h1   = *(device const uchar4 *)(qh + 4);

            const float acc0 = dot(yl0, float4((q1_0 & 0x0Fu) | (((h0 >> s1) & 1u) << 4)))
                             + dot(yl1, float4((q1_1 & 0x0Fu) | (((h1 >> s1) & 1u) << 4)));
            const float acc1 = dot(yl2, float4((q1_0 >> 4)    | (((h0 >> s2) & 1u) << 4)))
                             + dot(yl3, float4((q1_1 >> 4)    | (((h1 >> s2) & 1u) << 4)));
            const float acc2 = dot(yh0, float4((q2_0 & 0x0Fu) | (((h0 >> s3) & 1u) << 4)))
                             + dot(yh1, float4((q2_1 & 0x0Fu) | (((h1 >> s3) & 1u) << 4)));
            const float acc3 = dot(yh2, float4((q2_0 >> 4)    | (((h0 >> s4) & 1u) << 4)))
                             + dot(yh3, float4((q2_1 >> 4)    | (((h1 >> s4) & 1u) << 4)));

            sumf[row] += dh[0] * (sc8[0] * acc0 + sc8[1] * acc1 + sc8[4] * acc2 + sc8[5] * acc3) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        const float4 y0 = *(device const float4 *)(y +  0);
        const float4 y1 = *(device const float4 *)(y + 32);
        const float4 y2 = *(device const float4 *)(y + 64);
        const float4 y3 = *(device const float4 *)(y + 96);

        for (short row = 0; row < nr0; ++row) {
            const uchar4 v1 = as_type<uchar4>(*(device const ushort2 *) q1);
            const uchar4 v2 = as_type<uchar4>(*(device const ushort2 *) q2);
            const uchar4 vh = as_type<uchar4>(*(device const ushort2 *) qh);

            const float4 w0 = float4(int4((v1 & 0x0Fu) | ((vh & kmask1) << 4)) - 32);
            const float4 w1 = float4(int4((v2 & 0x0Fu) | ((vh & kmask2) << 2)) - 32);
            const float4 w2 = float4(int4((v1 >> 4)    | ((vh & kmask3) << 0)) - 32);
            const float4 w3 = float4(int4((v2 >> 4)    | ((vh & kmask4) >> 2)) - 32);

            sumf[row] += float(dh[0]) * (
                dot(y0, w0) * float(sc[0]) +
                dot(y1, w1) * float(sc[2]) +
                dot(y2, w2) * float(sc[4]) +
                dot(y3, w3) * float(sc[6]));

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// Fused UNARY(SILU) + MUL_MAT(Q6_K, K=256) + RESHAPE + DSV4_HC_PRE(gated, hc=4).
// Uses all 32 SIMD lanes on K=256 (1 Q6_K block/row): ix=0 computes streams 0 & 2,
// ix=1 computes streams 1 & 3, then reduces within each half-simdgroup and collapses
// directly into dst without writing the intermediate [4*n_embd] gate tensor.
[[host_name("kernel_mul_mv_silu_hc_pre_q6_K_f32")]]
kernel void kernel_mul_mv_silu_hc_pre_q6_K_f32(
        constant ggml_metal_kargs_silu_mm_hc_pre & args,
        device const char * src_w,
        device const char * src_lo,
        device const char * src_xn,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = 2;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int first_col = (tgpig.x * NSG + sgitg) * nr0;
    const uint t        = tgpig.y;

    const short tid = tiisg / 2;   // 0..15
    const short ix  = tiisg % 2;   // 0 -> streams (0, 2), 1 -> streams (1, 3)
    const short ip  = tid / 8;     // 0 or 1
    const short il  = tid % 8;     // 0..7
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    device const float * y = (device const float *) (src_lo + (uint64_t) t * args.nb_lo1) + y_offset;
    float4 y0 = *(device const float4 *) (y +  0); y0 = y0 / (1.0f + exp(-y0));
    float4 y1 = *(device const float4 *) (y + 32); y1 = y1 / (1.0f + exp(-y1));
    float4 y2 = *(device const float4 *) (y + 64); y2 = y2 / (1.0f + exp(-y2));
    float4 y3 = *(device const float4 *) (y + 96); y3 = y3 / (1.0f + exp(-y3));

    device const char * xp = src_xn + (uint64_t) t * args.nb_x2;
    device float * dp      = (device float *) (dst + (uint64_t) t * args.nb_d1);

    for (int row = 0; row < nr0; ++row) {
        const int col = first_col + row;
        float sa = 0.0f;
        float sb = 0.0f;

        if (col < args.n_embd) {
            // stream ca = ix (0 or 1)
            {
                const uint64_t row_a = (uint64_t) ix * args.n_embd + col;
                device const block_q6_K * xa = (device const block_q6_K *) (src_w + row_a * args.nb01);
                device const uint8_t * q1 = xa->ql + q_offset_l;
                device const uint8_t * q2 = q1 + 32;
                device const uint8_t * qh = xa->qh + q_offset_h;
                device const int8_t  * sc = xa->scales + is;

                const uchar4 v1 = as_type<uchar4>(*(device const ushort2 *) q1);
                const uchar4 v2 = as_type<uchar4>(*(device const ushort2 *) q2);
                const uchar4 vh = as_type<uchar4>(*(device const ushort2 *) qh);

                const float4 w0 = float4(int4((v1 & 0x0Fu) | ((vh & kmask1) << 4)) - 32);
                const float4 w1 = float4(int4((v2 & 0x0Fu) | ((vh & kmask2) << 2)) - 32);
                const float4 w2 = float4(int4((v1 >> 4)    | ((vh & kmask3) << 0)) - 32);
                const float4 w3 = float4(int4((v2 >> 4)    | ((vh & kmask4) >> 2)) - 32);

                sa = float(xa->d) * (
                    dot(y0, w0) * float(sc[0]) +
                    dot(y1, w1) * float(sc[2]) +
                    dot(y2, w2) * float(sc[4]) +
                    dot(y3, w3) * float(sc[6]));
            }
            // stream cb = ix + 2 (2 or 3)
            {
                const uint64_t row_b = (uint64_t) (ix + 2) * args.n_embd + col;
                device const block_q6_K * xb = (device const block_q6_K *) (src_w + row_b * args.nb01);
                device const uint8_t * q1 = xb->ql + q_offset_l;
                device const uint8_t * q2 = q1 + 32;
                device const uint8_t * qh = xb->qh + q_offset_h;
                device const int8_t  * sc = xb->scales + is;

                const uchar4 v1 = as_type<uchar4>(*(device const ushort2 *) q1);
                const uchar4 v2 = as_type<uchar4>(*(device const ushort2 *) q2);
                const uchar4 vh = as_type<uchar4>(*(device const ushort2 *) qh);

                const float4 w0 = float4(int4((v1 & 0x0Fu) | ((vh & kmask1) << 4)) - 32);
                const float4 w1 = float4(int4((v2 & 0x0Fu) | ((vh & kmask2) << 2)) - 32);
                const float4 w2 = float4(int4((v1 >> 4)    | ((vh & kmask3) << 0)) - 32);
                const float4 w3 = float4(int4((v2 >> 4)    | ((vh & kmask4) >> 2)) - 32);

                sb = float(xb->d) * (
                    dot(y0, w0) * float(sc[0]) +
                    dot(y1, w1) * float(sc[2]) +
                    dot(y2, w2) * float(sc[4]) +
                    dot(y3, w3) * float(sc[6]));
            }
        }

        // Reduce across tid = 0..15 while keeping ix=0 and ix=1 separate
        sa += simd_shuffle_xor(sa,  2);
        sa += simd_shuffle_xor(sa,  4);
        sa += simd_shuffle_xor(sa,  8);
        sa += simd_shuffle_xor(sa, 16);

        sb += simd_shuffle_xor(sb,  2);
        sb += simd_shuffle_xor(sb,  4);
        sb += simd_shuffle_xor(sb,  8);
        sb += simd_shuffle_xor(sb, 16);

        const float g0 = sa;
        const float g1 = simd_shuffle_xor(sa, 1);
        const float g2 = sb;
        const float g3 = simd_shuffle_xor(sb, 1);

        if (tiisg == 0 && col < args.n_embd) {
            const float x0 = ((device const float *) (xp + 0 * args.nb_x1))[col];
            const float x1 = ((device const float *) (xp + 1 * args.nb_x1))[col];
            const float x2 = ((device const float *) (xp + 2 * args.nb_x1))[col];
            const float x3 = ((device const float *) (xp + 3 * args.nb_x1))[col];
            const float acc = x0 / (1.0f + exp(-g0))
                            + x1 / (1.0f + exp(-g1))
                            + x2 / (1.0f + exp(-g2))
                            + x3 / (1.0f + exp(-g3));
            dp[col] = args.scale * acc;
        }
    }
}

[[host_name("kernel_mul_mv_id_reduce_q6_K_f32")]]
kernel void kernel_mul_mv_id_reduce_q6_K_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const char * weights,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = N_R0_Q6_K;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00 / QK_K;

    const int r0  = tgpig.x;
    const int ii2 = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;         // 0 or 1
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    float total[nr0] = { 0.f };

    device const float * w_tok = (device const float *) weights + (uint64_t) ii2 * args.nei0;

    for (int ii1 = 0; ii1 < args.nei0; ++ii1) {
        const int i02 = *(device const int32_t *) (ids + ii1 * sizeof(int32_t) + ii2 * args.nbi1);
        if (i02 < 0 || i02 >= args.ne02) {
            continue;
        }

        const float w_exp = w_tok[ii1];
        const int i11 = ii1 % args.ne11;

        const uint64_t offset0 = (uint64_t) first_row * args.nb01 + (uint64_t) i02 * args.nb02;
        const uint64_t offset1 = (uint64_t) i11       * args.nb11 + (uint64_t) ii2 * args.nb12;

        device const block_q6_K * x  = (device const block_q6_K *) (src0 + offset0);
        device const float      * yy = (device const float      *) (src1 + offset1);

        float sumf[nr0] = { 0.f };

        for (int i = ix; i < nb; i += 2) {
            device const uint8_t * q1 = x[i].ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = x[i].qh + q_offset_h;
            device const int8_t  * sc = x[i].scales + is;
            device const half    * dh = &x[i].d;

            device const float * y = yy + i * QK_K + y_offset;

            const float4 y0 = *(device const float4 *)(y +  0);
            const float4 y1 = *(device const float4 *)(y + 32);
            const float4 y2 = *(device const float4 *)(y + 64);
            const float4 y3 = *(device const float4 *)(y + 96);

            for (short row = 0; row < nr0; ++row) {
                const uchar4 v1 = as_type<uchar4>(*(device const ushort2 *) q1);
                const uchar4 v2 = as_type<uchar4>(*(device const ushort2 *) q2);
                const uchar4 vh = as_type<uchar4>(*(device const ushort2 *) qh);

                const float4 w0 = float4(int4((v1 & 0x0Fu) | ((vh & kmask1) << 4)) - 32);
                const float4 w1 = float4(int4((v2 & 0x0Fu) | ((vh & kmask2) << 2)) - 32);
                const float4 w2 = float4(int4((v1 >> 4)    | ((vh & kmask3) << 0)) - 32);
                const float4 w3 = float4(int4((v2 >> 4)    | ((vh & kmask4) >> 2)) - 32);

                sumf[row] += float(dh[0]) * (
                    dot(y0, w0) * float(sc[0]) +
                    dot(y1, w1) * float(sc[2]) +
                    dot(y2, w2) * float(sc[4]) +
                    dot(y3, w3) * float(sc[6]));

                q1 += args.nb01;
                q2 += args.nb01;
                qh += args.nb01;
                sc += args.nb01;
                dh += args.nb01/2;
            }
        }

        for (short row = 0; row < nr0; ++row) {
            total[row] += w_exp * sumf[row];
        }
    }

    device float * dst_f32 = (device float *) (dst + (uint64_t) ii2 * args.nb1);

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float sum_all = simd_sum(total[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_id_reduce_q4_K_f32")]]
kernel void kernel_mul_mv_id_reduce_q4_K_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const char * weights,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = N_R0_Q4_K;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;  // 0...3
    const short it = tiisg % 8;  // 0...7
    const short iq = it / 4;     // 0 or 1
    const short ir = it % 4;     // 0...3

    const int nb = args.ne00 / QK_K;

    const int r0  = tgpig.x;
    const int ii2 = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    float yl[16];
    float yh[16];
    float total[nr0] = { 0.f };

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    device const float * w_tok = (device const float *) weights + (uint64_t) ii2 * args.nei0;

    if (nb == 2) {
        // 2 experts in parallel per simdgroup (lanes 0..15 -> expert 2k, lanes 16..31 -> expert 2k+1): 100% SIMD utilization!
        const short half_sg = ix >> 1; // 0 or 1
        const short ib      = ix & 1;  // 0 or 1
        for (int pair = 0; pair < args.nei0; pair += 2) {
            const int ii1 = pair + half_sg;
            if (ii1 >= args.nei0) {
                continue;
            }
            const int i02 = *(device const int32_t *) (ids + ii1 * sizeof(int32_t) + ii2 * args.nbi1);
            if (i02 < 0 || i02 >= args.ne02) {
                continue;
            }
            const float w_exp = w_tok[ii1];
            const int i11 = ii1 % args.ne11;

            const uint64_t offset0 = (uint64_t) first_row * args.nb01 + (uint64_t) i02 * args.nb02;
            const uint64_t offset1 = (uint64_t) i11       * args.nb11 + (uint64_t) ii2 * args.nb12;

            device const block_q4_K * x  = (device const block_q4_K *) (src0 + offset0);
            device const float      * y4 = (device const float      *) (src1 + offset1) + ib * QK_K + 64 * iq + 8 * ir;

            const float4 yl0 = *(device const float4 *)(y4 +   0);
            const float4 yl1 = *(device const float4 *)(y4 +   4);
            const float4 yl2 = *(device const float4 *)(y4 +  32);
            const float4 yl3 = *(device const float4 *)(y4 +  36);
            const float4 yh0 = *(device const float4 *)(y4 + 128);
            const float4 yh1 = *(device const float4 *)(y4 + 132);
            const float4 yh2 = *(device const float4 *)(y4 + 160);
            const float4 yh3 = *(device const float4 *)(y4 + 164);

            const float4 sumy = {
                (yl0[0] + yl0[1] + yl0[2] + yl0[3]) + (yl1[0] + yl1[1] + yl1[2] + yl1[3]),
                (yl2[0] + yl2[1] + yl2[2] + yl2[3]) + (yl3[0] + yl3[1] + yl3[2] + yl3[3]),
                (yh0[0] + yh0[1] + yh0[2] + yh0[3]) + (yh1[0] + yh1[1] + yh1[2] + yh1[3]),
                (yh2[0] + yh2[1] + yh2[2] + yh2[3]) + (yh3[0] + yh3[1] + yh3[2] + yh3[3]),
            };

            const float4 yl_e  = { yl0[0], yl0[2], yl1[0], yl1[2] };
            const float4 yl_o  = { yl0[1], yl0[3], yl1[1], yl1[3] };
            const float4 yl_he = { yl2[0], yl2[2], yl3[0], yl3[2] };
            const float4 yl_ho = { yl2[1], yl2[3], yl3[1], yl3[3] };
            const float4 yh_e  = { yh0[0], yh0[2], yh1[0], yh1[2] };
            const float4 yh_o  = { yh0[1], yh0[3], yh1[1], yh1[3] };
            const float4 yh_he = { yh2[0], yh2[2], yh3[0], yh3[2] };
            const float4 yh_ho = { yh2[1], yh2[3], yh3[1], yh3[3] };

            device const uint16_t * sc = (device const uint16_t *) x[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) x[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &x[ib].d;

            for (short row = 0; row < nr0; ++row) {
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

                const ushort4 v1 = *(device const ushort4 *) q1;
                const ushort4 v2 = *(device const ushort4 *) (q1 + 32);

                const float a10 = dot(yl_e,  float4(v1 & 0x000Fu));
                const float a11 = dot(yl_o,  float4(v1 & 0x0F00u));
                const float a12 = dot(yl_he, float4(v1 & 0x00F0u));
                const float a13 = dot(yl_ho, float4(v1 & 0xF000u));
                const float a20 = dot(yh_e,  float4(v2 & 0x000Fu));
                const float a21 = dot(yh_o,  float4(v2 & 0x0F00u));
                const float a22 = dot(yh_he, float4(v2 & 0x00F0u));
                const float a23 = dot(yh_ho, float4(v2 & 0xF000u));

                const float dot_v = dh[0] * ((a10 + 1.f/256.f * a11) * sc8[0] +
                                             (a12 + 1.f/256.f * a13) * sc8[1] * 1.f/16.f +
                                             (a20 + 1.f/256.f * a21) * sc8[4] +
                                             (a22 + 1.f/256.f * a23) * sc8[5] * 1.f/16.f) -
                                    dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

                total[row] += w_exp * dot_v;

                q1 += args.nb01/2;
                sc += args.nb01/2;
                dh += args.nb01/2;
            }
        }
    } else {
        for (int ii1 = 0; ii1 < args.nei0; ++ii1) {
            const int i02 = *(device const int32_t *) (ids + ii1 * sizeof(int32_t) + ii2 * args.nbi1);
            if (i02 < 0 || i02 >= args.ne02) {
                continue;
            }
            const float w_exp = w_tok[ii1];
            const int i11 = ii1 % args.ne11;

            const uint64_t offset0 = (uint64_t) first_row * args.nb01 + (uint64_t) i02 * args.nb02;
            const uint64_t offset1 = (uint64_t) i11       * args.nb11 + (uint64_t) ii2 * args.nb12;

            device const block_q4_K * x  = (device const block_q4_K *) (src0 + offset0);
            device const float      * y4 = (device const float      *) (src1 + offset1) + ix * QK_K + 64 * iq + 8 * ir;

            float sumf[nr0] = { 0.f };

            for (int ib = ix; ib < nb; ib += 4) {
                float4 sumy = {0.f, 0.f, 0.f, 0.f};
                for (short i = 0; i < 8; ++i) {
                    yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
                    yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
                    yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
                    yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
                }

                device const uint16_t * sc = (device const uint16_t *) x[ib].scales + iq;
                device const uint16_t * q1 = (device const uint16_t *) x[ib].qs + 16 * iq + 4 * ir;
                device const half     * dh = &x[ib].d;

                for (short row = 0; row < nr0; ++row) {
                    sc16[0] = sc[0] & kmask1;
                    sc16[1] = sc[2] & kmask1;
                    sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                    sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

                    device const uint16_t * q2 = q1 + 32;

                    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                    float4 acc2 = {0.f, 0.f, 0.f, 0.f};

                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                        acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                        acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                        acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                        acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                        acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                        acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                        acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
                    }

                    sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                          (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                          (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                          (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                                 dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

                    q1 += args.nb01/2;
                    sc += args.nb01/2;
                    dh += args.nb01/2;
                }
                y4 += 4 * QK_K;
            }

            for (short row = 0; row < nr0; ++row) {
                total[row] += w_exp * sumf[row];
            }
        }
    }

    device float * dst_f32 = (device float *) (dst + (uint64_t) ii2 * args.nb1);

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float sum_all = simd_sum(total[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// LK: lanes along K per row group (16 or 8). With 8, a simdgroup runs two row groups of NR0 rows each (lanes 0-15 and
// 16-31): twice the blocks per lane, which balances short rows better (the expert down projection, K = 1152)
template<int NR0, typename args_t, short LK = 16>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup half * shmem_h = (threadgroup half *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    constexpr short RG = 16/LK; // row groups per simdgroup

    const short rg = (tiisg/2)/LK;

    const int first_row = ((r0 * NSG + sgitg) * RG + rg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) min(first_row, (int) args.ne01 - 1)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = (tiisg/2)%LK; // 0...LK-1
    const short it = tiisg%2;      // 0 or 1

    // the row of this group used for the clamp below (a group past the matrix reads its last row)
    const int row_base = min(first_row, (int) args.ne01 - 1);

    shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    half4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += LK) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = (half4) y4[0];
        yl[1] = (half4) y4[4];
        yl[2] = (half4) y4[1];
        yl[3] = (half4) y4[5];

        // all rows' quants and scales first, so their loads are in flight together
        uint32_t w0[NR0], w1[NR0];
        half     dd[NR0];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            // the last rows of a matrix whose row count is not a multiple of NR0*NSG read the last row (their sums are not written)
            device const block_iq4_nl & xb = x[(min(first_row + row, (int) args.ne01 - 1) - row_base)*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);
            w0[row] = q4[0] | (q4[1] << 16);
            w1[row] = q4[2] | (q4[3] << 16);
            dd[row] = xb.d;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            half4 acc1 = {0.h}, acc2 = {0.h};

            aux32[0] = w0[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = w1[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)dd[row] * ((float)acc1[0] + (float)acc1[1] + (float)acc1[2] + (float)acc1[3]);
        }

        yb += LK * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (LK == 16) {
        for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
            float sum_all = simd_sum(sumf[row]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = sum_all;
            }
        }
    } else {
        // reduce within each half of the simdgroup
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            float v = sumf[row];
            for (short o = LK; o >= 1; o >>= 1) {
                v += simd_shuffle_xor(v, o);
            }
            if (tiisg % (2*LK) == 0 && first_row + row < args.ne0) {
                dst_f32[first_row + row] = v;
            }
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Fused Q8_0 mat-vec (exact 4-lanes/block, NR0=4, NSG=2 layout) + 1-tok causal attn_post_conv + residual + state store
kernel void kernel_attn_out_conv_q8_0(
        constant ggml_metal_kargs_attn_out_conv & args,
        device const char * wo,
        device const char * cur,
        device const char * gate,
        device const char * past,
        device const char * c,
        device       char * sto,
        device const char * res,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short NSG = 2;
    constexpr short NR0 = 4;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = (int) tgpig.x * NR0;
    if (r0 >= args.ne01) {
        return;
    }

    device const float * y = (device const float *) cur;
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (wo + (uint64_t)rr * args.nb01);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0  = sgitg * NQ + ix;

    device const float * yb = y + ib0 * QK8_0 + il * NQ;
    device const float * gb = (device const float *) gate + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        device const float4 * yb4 = (device const float4 *) yb;
        device const float4 * gb4 = (device const float4 *) gb;
        const half4 y0 = half4(yb4[0] / (1.0f + fast::exp(-gb4[0])));
        const half4 y1 = half4(yb4[1] / (1.0f + fast::exp(-gb4[1])));

        short4 sv[NR0];
        half   dd[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sv[row] = *(device const short4 *) (ax[row][ib].qs + il * NQ);
            dd[row] = ax[row][ib].d;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const char4 q0 = as_type<char4>(sv[row].xy);
            const char4 q1 = as_type<char4>(sv[row].zw);
            const half4 p  = half4(q0) * y0 + half4(q1) * y1;
            sumf[row] += float(dd[row]) * ((float(p.x) + float(p.y)) + (float(p.z) + float(p.w)));
        }
        yb += NSG * NQ * QK8_0;
        gb += NSG * NQ * QK8_0;
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sumf[row] = simd_sum(sumf[row]);
    }
    if (tiisg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            shmem[sgitg * NR0 + row] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < NR0) {
        const int r = r0 + (int) tiisg;
        if (r < args.ne01) {
            const float x = shmem[tiisg] + shmem[NR0 + tiisg];
            const int n = args.n_conv;
            device const float * p  = (device const float *) (past + (uint64_t)r * args.nb_p1);
            device const float * cw = (device const float *) (c    + (uint64_t)r * args.nb_c1);
            float out_y = 0.0f;
            for (int k = 0; k < n - 1; ++k) {
                out_y += p[k] * cw[k];
            }
            out_y += x * cw[n - 1];
            if (args.has_res) {
                out_y += ((device const float *) res)[r];
            }
            device float * st = (device float *) sto + (uint64_t)r * (n - 1);
            for (int k = 0; k < n - 2; ++k) {
                st[k] = p[k + 1];
            }
            st[n - 2] = x;
            ((device float *) dst)[r] = out_y;
        }
    }
}

// Fused IQ4_NL mat-vec (NR0=4, NSG=2, LK=16) + sigmoid(gate) + 1-tok causal attn_post_conv + residual + state store
kernel void kernel_attn_out_conv_iq4_nl(
        constant ggml_metal_kargs_attn_out_conv & args,
        device const char * wo,
        device const char * cur,
        device const char * gate,
        device const char * past,
        device const char * c,
        device       char * sto,
        device const char * res,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short NSG = 2;
    constexpr short NR0 = 4;
    constexpr short LK  = 16;

    threadgroup half  * shmem_h = (threadgroup half  *) shmem;
    threadgroup float * shmem_f = (threadgroup float *) (shmem + 64);

    if (sgitg == 0) {
        shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg % 16];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00 / QK4_NL;
    const int r0 = (int) tgpig.x * NR0;
    if (r0 >= args.ne01) {
        return;
    }

    device const block_iq4_nl * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        ax[row] = (device const block_iq4_nl *) (wo + (uint64_t) rr * args.nb01);
    }

    const short ix = tiisg / 2; // 0..15
    const short it = tiisg % 2; // 0 or 1
    const int ib0  = sgitg * LK + ix;

    device const float * yb = (device const float *) cur  + ib0 * QK4_NL + it * 8;
    device const float * gb = (device const float *) gate + ib0 * QK4_NL + it * 8;

    float sumf[NR0] = { 0.0f };
    half4 yl[4];
    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;
    half4 qf1, qf2;

    for (int ib = ib0; ib < nb; ib += NSG * LK) {
        device const float4 * y4 = (device const float4 *) yb;
        device const float4 * g4 = (device const float4 *) gb;
        yl[0] = half4(y4[0] / (1.0f + fast::exp(-g4[0])));
        yl[1] = half4(y4[4] / (1.0f + fast::exp(-g4[4])));
        yl[2] = half4(y4[1] / (1.0f + fast::exp(-g4[1])));
        yl[3] = half4(y4[5] / (1.0f + fast::exp(-g4[5])));

        uint32_t w0[NR0], w1[NR0];
        half     dd[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_iq4_nl & xb = ax[row][ib];
            device const uint16_t * q4 = (device const uint16_t *) (xb.qs + 8*it);
            w0[row] = q4[0] | (q4[1] << 16);
            w1[row] = q4[2] | (q4[3] << 16);
            dd[row] = xb.d;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            half4 acc1 = {0.h}, acc2 = {0.h};
            aux32[0] = w0[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = w1[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;
            sumf[row] += (float) dd[row] * ((float) acc1[0] + (float) acc1[1] + (float) acc1[2] + (float) acc1[3]);
        }

        yb += NSG * LK * QK4_NL;
        gb += NSG * LK * QK4_NL;
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sumf[row] = simd_sum(sumf[row]);
    }
    if (tiisg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            shmem_f[sgitg * NR0 + row] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < NR0) {
        const int r = r0 + (int) tiisg;
        if (r < args.ne01) {
            const float x = shmem_f[tiisg] + shmem_f[NR0 + tiisg];
            const int n = args.n_conv;
            device const float * p  = (device const float *) (past + (uint64_t)r * args.nb_p1);
            device const float * cw = (device const float *) (c    + (uint64_t)r * args.nb_c1);
            float out_y = 0.0f;
            for (int k = 0; k < n - 1; ++k) {
                out_y += p[k] * cw[k];
            }
            out_y += x * cw[n - 1];
            if (args.has_res) {
                out_y += ((device const float *) res)[r];
            }
            device float * st = (device float *) sto + (uint64_t)r * (n - 1);
            for (int k = 0; k < n - 2; ++k) {
                st[k] = p[k + 1];
            }
            st[n - 2] = x;
            ((device float *) dst)[r] = out_y;
        }
    }
}

// Fused zero-LUT Q4_0 mat-vec (NR0=4, NSG=2, LK=16) + sigmoid(gate) + 1-tok causal attn_post_conv + residual + state store
kernel void kernel_attn_out_conv_q4_0(
        constant ggml_metal_kargs_attn_out_conv & args,
        device const char * wo,
        device const char * cur,
        device const char * gate,
        device const char * past,
        device const char * c,
        device       char * sto,
        device const char * res,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short NSG = 2;
    constexpr short NR0 = 4;
    constexpr short LK  = 16;

    const int nb = args.ne00 / QK4_0;
    const int r0 = (int) tgpig.x * NR0;
    if (r0 >= args.ne01) {
        return;
    }

    device const block_q4_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        ax[row] = (device const block_q4_0 *) (wo + (uint64_t) rr * args.nb01);
    }

    const short ix = tiisg / 2;
    const short it = tiisg % 2;
    const int ib0  = sgitg * LK + ix;

    device const float * yb = (device const float *) cur  + ib0 * QK4_0 + it * 8;
    device const float * gb = (device const float *) gate + ib0 * QK4_0 + it * 8;

    float sumf[NR0] = { 0.0f };
    for (int ib = ib0; ib < nb; ib += NSG * LK) {
        device const float4 * y4 = (device const float4 *) yb;
        device const float4 * g4 = (device const float4 *) gb;
        const half4 y0 = half4(y4[0] / (1.0f + fast::exp(-g4[0])));
        const half4 y1 = half4(y4[4] / (1.0f + fast::exp(-g4[4])));
        const half4 y2 = half4(y4[1] / (1.0f + fast::exp(-g4[1])));
        const half4 y3 = half4(y4[5] / (1.0f + fast::exp(-g4[5])));
        const half4 ys = y0 + y1 + y2 + y3;
        const float sy = -8.0f * ((float) ys[0] + (float) ys[1] + (float) ys[2] + (float) ys[3]);

        uint32_t w0[NR0], w1[NR0];
        half     dd[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const uint16_t * q4 = (device const uint16_t *) (ax[row][ib].qs + 8 * it);
            w0[row] = q4[0] | ((uint32_t) q4[1] << 16);
            w1[row] = q4[2] | ((uint32_t) q4[3] << 16);
            dd[row] = ax[row][ib].d;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uchar4 q0 = as_type<uchar4>(w0[row] & 0x0f0f0f0fu);
            const uchar4 q1 = as_type<uchar4>((w0[row] >> 4) & 0x0f0f0f0fu);
            const uchar4 q2 = as_type<uchar4>(w1[row] & 0x0f0f0f0fu);
            const uchar4 q3 = as_type<uchar4>((w1[row] >> 4) & 0x0f0f0f0fu);
            const half4 a = half4(q0) * y0 + half4(q1) * y1 + half4(q2) * y2 + half4(q3) * y3;
            sumf[row] += (float) dd[row] * (((float) a[0] + (float) a[1] + (float) a[2] + (float) a[3]) + sy);
        }

        yb += NSG * LK * QK4_0;
        gb += NSG * LK * QK4_0;
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sumf[row] = simd_sum(sumf[row]);
    }
    if (tiisg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            shmem[sgitg * NR0 + row] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < NR0) {
        const int r = r0 + (int) tiisg;
        if (r < args.ne01) {
            const float x = shmem[tiisg] + shmem[NR0 + tiisg];
            const int n = args.n_conv;
            device const float * p  = (device const float *) (past + (uint64_t) r * args.nb_p1);
            device const float * cw = (device const float *) (c    + (uint64_t) r * args.nb_c1);
            float out_y = 0.0f;
            for (int k = 0; k < n - 1; ++k) {
                out_y += p[k] * cw[k];
            }
            out_y += x * cw[n - 1];
            if (args.has_res) {
                out_y += ((device const float *) res)[r];
            }
            device float * st = (device float *) sto + (uint64_t) r * (n - 1);
            for (int k = 0; k < n - 2; ++k) {
                st[k] = p[k + 1];
            }
            st[n - 2] = x;
            ((device float *) dst)[r] = out_y;
        }
    }
}

// Fused MUL_MAT_ID (IQ4_NL) + GLU (SITU) for MoE gate_up projections:
// Each row group computes NR0_OUT gate rows [first_row..first_row+NR0_OUT-1] and their paired up rows
// [+half_rows], loading src1 once per pair and applying SITU in registers before writing [half_rows, nei0, nei1].
template<int NR0_OUT, short LK>
kernel void kernel_mul_mv_id_situ_iq4_nl_f32_impl(
        constant ggml_metal_kargs_mul_mv_id_situ & args_s,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_s.base;
    const short NSG = FC_mul_mv_nsg;

    const int i11 = tgpig.z % args.nei0; // slot
    const int i12 = tgpig.z / args.nei0; // token

    const int expert = ((device const int32_t *) (ids + i12*args.nbi1))[i11];

    constexpr short RG = 16/LK;
    const short rg = (tiisg/2)/LK;
    const int half_rows = args.ne01 / 2;
    const int first_row = ((tgpig.x*NSG + sgitg)*RG + rg)*NR0_OUT;

    device float * dst_f32 = (device float *) dst + (uint64_t) i11*half_rows + (uint64_t) i12*args.ne1*half_rows;

    if (expert < 0) {
        if (tiisg % (2*LK) == 0) {
            for (int row = 0; row < NR0_OUT && first_row + row < half_rows; ++row) {
                dst_f32[first_row + row] = 0.0f;
            }
        }
        return;
    }

    threadgroup half * shmem_h = (threadgroup half *) shmem;
    shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb   = args.ne00/QK4_NL;
    const short ix = (tiisg/2)%LK;
    const short it = tiisg%2;

    device const block_iq4_nl * xgp[NR0_OUT];
    device const block_iq4_nl * xup[NR0_OUT];
    FOR_UNROLL (short row = 0; row < NR0_OUT; row++) {
        const int rr = min(first_row + row, half_rows - 1);
        xgp[row] = (device const block_iq4_nl *) (src0s + (uint64_t) expert*args.nb02 + (uint64_t) rr*args.nb01) + ix;
        xup[row] = (device const block_iq4_nl *) (src0s + (uint64_t) expert*args.nb02 + (uint64_t) (rr + half_rows)*args.nb01) + ix;
    }
    device const float * y = (device const float *) (src1 + (i11%args.ne11)*args.nb11 + i12*args.nb12);

    half4 yl[4];
    float sum_g[NR0_OUT] = {0.f};
    float sum_u[NR0_OUT] = {0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;

    half4 qf1, qf2;

    for (int ib = ix; ib < nb; ib += LK) {
        device const float4 * y4 = (device const float4 *) yb;
        yl[0] = (half4) y4[0];
        yl[1] = (half4) y4[4];
        yl[2] = (half4) y4[1];
        yl[3] = (half4) y4[5];

        uint32_t wg0[NR0_OUT], wg1[NR0_OUT], wu0[NR0_OUT], wu1[NR0_OUT];
        half     dg[NR0_OUT],  du[NR0_OUT];

        FOR_UNROLL (short row = 0; row < NR0_OUT; row++) {
            device const uint16_t * q4g = (device const uint16_t *) (xgp[row]->qs + 8*it);
            wg0[row] = q4g[0] | ((uint32_t) q4g[1] << 16);
            wg1[row] = q4g[2] | ((uint32_t) q4g[3] << 16);
            dg[row]  = xgp[row]->d;
            xgp[row] += LK;

            device const uint16_t * q4u = (device const uint16_t *) (xup[row]->qs + 8*it);
            wu0[row] = q4u[0] | ((uint32_t) q4u[1] << 16);
            wu1[row] = q4u[2] | ((uint32_t) q4u[3] << 16);
            du[row]  = xup[row]->d;
            xup[row] += LK;
        }

        FOR_UNROLL (short row = 0; row < NR0_OUT; row++) {
            half4 acc1 = {0.h}, acc2 = {0.h};
            aux32[0] = wg0[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = wg1[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;
            acc1 += acc2;
            sum_g[row] += (float) dg[row] * ((float) acc1[0] + (float) acc1[1] + (float) acc1[2] + (float) acc1[3]);

            acc1 = {0.h}; acc2 = {0.h};
            aux32[0] = wu0[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = wu1[row];
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
            qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;
            acc1 += acc2;
            sum_u[row] += (float) du[row] * ((float) acc1[0] + (float) acc1[1] + (float) acc1[2] + (float) acc1[3]);
        }

        yb += LK * QK4_NL;
    }

    FOR_UNROLL (short row = 0; row < NR0_OUT; ++row) {
        float vg = sum_g[row];
        float vu = sum_u[row];
        for (short o = LK; o >= 1; o >>= 1) {
            vg += simd_shuffle_xor(vg, o);
            vu += simd_shuffle_xor(vu, o);
        }
        if (tiisg % (2*LK) == 0 && first_row + row < half_rows) {
            const float x0  = args_s.swapped ? vu : vg;
            const float x1  = args_s.swapped ? vg : vu;
            const float sig = 1.0f / (1.0f + exp(-x0));
            const float act = (args_s.alpha * precise::tanh(args_s.inv_alpha * x0)) * sig;
            const float up  = args_s.limit > 0.0f ? args_s.limit * precise::tanh(args_s.inv_limit * x1) : x1;
            dst_f32[first_row + row] = act * up;
        }
    }
}

typedef decltype(kernel_mul_mv_id_situ_iq4_nl_f32_impl<N_R0_IQ4_NL_ID/2, N_LK_IQ4_NL_ID>) kernel_mul_mv_id_situ_t;

template [[host_name("kernel_mul_mv_id_situ_iq4_nl_f32")]] kernel kernel_mul_mv_id_situ_t kernel_mul_mv_id_situ_iq4_nl_f32_impl<N_R0_IQ4_NL_ID/2, N_LK_IQ4_NL_ID>;

// Fused zero-LUT Q4_0 MUL_MAT_ID_SITU (zero shmem, zero barrier!)
template<int NR0_OUT, short LK>
kernel void kernel_mul_mv_id_situ_q4_0_f32_impl(
        constant ggml_metal_kargs_mul_mv_id_situ & args_s,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_s.base;
    const short NSG = FC_mul_mv_nsg;

    const int i11 = tgpig.z % args.nei0;
    const int i12 = tgpig.z / args.nei0;
    const int expert = ((device const int32_t *) (ids + i12*args.nbi1))[i11];

    constexpr short RG = 16/LK;
    const short rg = (tiisg/2)/LK;
    const int half_rows = args.ne01 / 2;
    const int first_row = ((tgpig.x*NSG + sgitg)*RG + rg)*NR0_OUT;

    device float * dst_f32 = (device float *) (dst + i11*args.nb1 + (int64_t) i12*args.ne1*args.nb1);
    if (expert < 0) {
        if (tiisg % (2*LK) == 0) {
            for (short row = 0; row < NR0_OUT && first_row + row < half_rows; ++row) {
                dst_f32[first_row + row] = 0.0f;
            }
        }
        return;
    }

    const int nb   = args.ne00 / QK4_0;
    const short ix = (tiisg/2) % LK;
    const short it = tiisg % 2;

    device const block_q4_0 * xgp[NR0_OUT];
    device const block_q4_0 * xup[NR0_OUT];
    FOR_UNROLL (short row = 0; row < NR0_OUT; row++) {
        const int rr = min(first_row + row, half_rows - 1);
        xgp[row] = (device const block_q4_0 *) (src0s + (uint64_t) expert*args.nb02 + (uint64_t) rr*args.nb01) + ix;
        xup[row] = (device const block_q4_0 *) (src0s + (uint64_t) expert*args.nb02 + (uint64_t) (rr + half_rows)*args.nb01) + ix;
    }

    device const float * yb = (device const float *) (src1 + (i11%args.ne11)*args.nb11 + i12*args.nb12) + ix*QK4_0 + it*8;
    float sum_g[NR0_OUT] = {0.f};
    float sum_u[NR0_OUT] = {0.f};

    for (int ib = ix; ib < nb; ib += LK) {
        device const float4 * y4 = (device const float4 *) yb;
        const half4 y0 = (half4) y4[0];
        const half4 y1 = (half4) y4[4];
        const half4 y2 = (half4) y4[1];
        const half4 y3 = (half4) y4[5];
        const half4 ys = y0 + y1 + y2 + y3;
        const float sy = -8.0f * ((float) ys[0] + (float) ys[1] + (float) ys[2] + (float) ys[3]);

        uint32_t wg0[NR0_OUT], wg1[NR0_OUT], wu0[NR0_OUT], wu1[NR0_OUT];
        half     dg[NR0_OUT],  du[NR0_OUT];
        FOR_UNROLL (short row = 0; row < NR0_OUT; row++) {
            device const uint16_t * q4g = (device const uint16_t *) (xgp[row]->qs + 8*it);
            wg0[row] = q4g[0] | ((uint32_t) q4g[1] << 16);
            wg1[row] = q4g[2] | ((uint32_t) q4g[3] << 16);
            dg[row]  = xgp[row]->d;
            xgp[row] += LK;

            device const uint16_t * q4u = (device const uint16_t *) (xup[row]->qs + 8*it);
            wu0[row] = q4u[0] | ((uint32_t) q4u[1] << 16);
            wu1[row] = q4u[2] | ((uint32_t) q4u[3] << 16);
            du[row]  = xup[row]->d;
            xup[row] += LK;
        }

        FOR_UNROLL (short row = 0; row < NR0_OUT; row++) {
            const half4 ag = half4(as_type<uchar4>(wg0[row] & 0x0f0f0f0fu)) * y0
                           + half4(as_type<uchar4>((wg0[row] >> 4) & 0x0f0f0f0fu)) * y1
                           + half4(as_type<uchar4>(wg1[row] & 0x0f0f0f0fu)) * y2
                           + half4(as_type<uchar4>((wg1[row] >> 4) & 0x0f0f0f0fu)) * y3;
            sum_g[row] += (float) dg[row] * (((float) ag[0] + (float) ag[1] + (float) ag[2] + (float) ag[3]) + sy);

            const half4 au = half4(as_type<uchar4>(wu0[row] & 0x0f0f0f0fu)) * y0
                           + half4(as_type<uchar4>((wu0[row] >> 4) & 0x0f0f0f0fu)) * y1
                           + half4(as_type<uchar4>(wu1[row] & 0x0f0f0f0fu)) * y2
                           + half4(as_type<uchar4>((wu1[row] >> 4) & 0x0f0f0f0fu)) * y3;
            sum_u[row] += (float) du[row] * (((float) au[0] + (float) au[1] + (float) au[2] + (float) au[3]) + sy);
        }

        yb += LK * QK4_0;
    }

    FOR_UNROLL (short row = 0; row < NR0_OUT; ++row) {
        float vg = sum_g[row];
        float vu = sum_u[row];
        for (short o = LK; o >= 1; o >>= 1) {
            vg += simd_shuffle_xor(vg, o);
            vu += simd_shuffle_xor(vu, o);
        }
        if (tiisg % (2*LK) == 0 && first_row + row < half_rows) {
            const float x0  = args_s.swapped ? vu : vg;
            const float x1  = args_s.swapped ? vg : vu;
            const float sig = 1.0f / (1.0f + fast::exp(-x0));
            const float act = (args_s.alpha * precise::tanh(args_s.inv_alpha * x0)) * sig;
            const float up  = args_s.limit > 0.0f ? args_s.limit * precise::tanh(args_s.inv_limit * x1) : x1;
            dst_f32[first_row + row] = act * up;
        }
    }
}

typedef decltype(kernel_mul_mv_id_situ_q4_0_f32_impl<N_R0_IQ4_NL_ID/2, N_LK_IQ4_NL_ID>) kernel_mul_mv_id_situ_q4_0_t;
template [[host_name("kernel_mul_mv_id_situ_q4_0_f32")]] kernel kernel_mul_mv_id_situ_q4_0_t kernel_mul_mv_id_situ_q4_0_f32_impl<N_R0_IQ4_NL_ID/2, N_LK_IQ4_NL_ID>;

// Fused MUL_MAT_ID (Q8_0) + split SITU activation (for Q8_0 MoE gate_up layers)
[[host_name("kernel_mul_mv_id_situ_q8_0_f32")]]
kernel void kernel_mul_mv_id_situ_q8_0_f32(
        constant ggml_metal_kargs_mul_mv_id_situ & args_s,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_s.base;
    constexpr short NR0_OUT = 2;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int i11 = tgpig.z % args.nei0; // slot
    const int i12 = tgpig.z / args.nei0; // token
    const int expert = ((device const int32_t *) (ids + i12*args.nbi1))[i11];

    const int half_rows = args.ne01 / 2;
    const int first_row = (tgpig.x * FC_mul_mv_nsg + sgitg) * NR0_OUT;

    device float * dst_f32 = (device float *) (dst + i11*args.nb1 + (int64_t) i12*args.ne1*args.nb1);

    if (expert < 0) {
        if (tiisg == 0) {
            for (short row = 0; row < NR0_OUT && first_row + row < half_rows; ++row) {
                dst_f32[first_row + row] = 0.0f;
            }
        }
        return;
    }

    device const char * src0 = src0s + (uint64_t) expert * args.nb02;
    device const float * y = (device const float *) (src1 + (i11 % args.ne11)*args.nb11 + i12*args.nb12);

    device const block_q8_0 * ag[NR0_OUT];
    device const block_q8_0 * au[NR0_OUT];
    FOR_UNROLL (short row = 0; row < NR0_OUT; ++row) {
        const int r = min(first_row + row, half_rows - 1);
        ag[row] = (device const block_q8_0 *) (src0 + (uint64_t) r * args.nb01);
        au[row] = (device const block_q8_0 *) (src0 + (uint64_t) (half_rows + r) * args.nb01);
    }

    const int nb = args.ne00 / QK8_0;
    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    float sum_g[NR0_OUT] = { 0.0f };
    float sum_u[NR0_OUT] = { 0.0f };

    device const float * yb = y + ix*QK8_0 + il*NQ;
    for (int ib = ix; ib < nb; ib += NQ) {
        device const float4 * yb4 = (device const float4 *) yb;
        const half4 y0 = half4(yb4[0]);
        const half4 y1 = half4(yb4[1]);

        short4 svg[NR0_OUT], svu[NR0_OUT];
        half   dg[NR0_OUT],  du[NR0_OUT];
        FOR_UNROLL (short row = 0; row < NR0_OUT; ++row) {
            svg[row] = *(device const short4 *) (ag[row][ib].qs + il*NQ);
            dg[row]  = ag[row][ib].d;
            svu[row] = *(device const short4 *) (au[row][ib].qs + il*NQ);
            du[row]  = au[row][ib].d;
        }
        FOR_UNROLL (short row = 0; row < NR0_OUT; ++row) {
            const char4 g0 = as_type<char4>(svg[row].xy);
            const char4 g1 = as_type<char4>(svg[row].zw);
            const half4 hg = half4(g0) * y0 + half4(g1) * y1;
            sum_g[row] += (float) dg[row] * ((float) hg[0] + (float) hg[1] + (float) hg[2] + (float) hg[3]);

            const char4 u0 = as_type<char4>(svu[row].xy);
            const char4 u1 = as_type<char4>(svu[row].zw);
            const half4 hu = half4(u0) * y0 + half4(u1) * y1;
            sum_u[row] += (float) du[row] * ((float) hu[0] + (float) hu[1] + (float) hu[2] + (float) hu[3]);
        }
        yb += NQ * QK8_0;
    }

    FOR_UNROLL (short row = 0; row < NR0_OUT; ++row) {
        const float vg = simd_sum(sum_g[row]);
        const float vu = simd_sum(sum_u[row]);
        if (tiisg == 0 && first_row + row < half_rows) {
            const float x0  = args_s.swapped ? vu : vg;
            const float x1  = args_s.swapped ? vg : vu;
            const float sig = 1.0f / (1.0f + exp(-x0));
            const float act = (args_s.alpha * precise::tanh(args_s.inv_alpha * x0)) * sig;
            const float up  = args_s.limit > 0.0f ? args_s.limit * precise::tanh(args_s.inv_limit * x1) : x1;
            dst_f32[first_row + row] = act * up;
        }
    }
}

// Fused MUL_MAT_ID (IQ4_NL) + MoE weighted expert reduction + SSM_CONV_STEP (conv + residual + recurrent state store)
template<int NR0, short LK>
kernel void kernel_moe_down_conv_iq4_nl_f32_impl(
        constant ggml_metal_kargs_moe_down_conv & args_m,
        device const char * src0s,
        device const char * src1,
        device const char * ids,
        device const char * moe_w,
        device const char * past,
        device const char * c,
        device       char * dst,
        device const char * res,
        device       char * sto,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_m.base;
    const short NSG = FC_mul_mv_nsg;

    threadgroup half * shmem_h = (threadgroup half *) shmem;
    shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg % 16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr short RG = 16/LK;
    const short rg = (tiisg/2)/LK;
    const int first_row = ((tgpig.x*NSG + sgitg)*RG + rg)*NR0;
    const int row_base  = min(first_row, (int) args.ne01 - 1);

    const int nb   = args.ne00 / QK4_NL;
    const int ns01 = args.nb01 / args.nb00;

    const short ix = (tiisg/2) % LK;
    const short it = tiisg % 2;

    float acc[NR0] = { 0.0f };
    half4 yl[4];
    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;
    half4 qf1, qf2;

    device const int32_t * exp_ids = (device const int32_t *) ids;
    device const float   * exp_w   = (device const float   *) moe_w;

    for (int e = 0; e < args.nei0; ++e) {
        const int expert = exp_ids[e];
        const float mw   = exp_w[e];
        if (expert < 0 || mw == 0.0f) {
            continue;
        }

        device const block_iq4_nl * xp[NR0];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const int rr = min(first_row + row, (int) args.ne01 - 1);
            xp[row] = (device const block_iq4_nl *) (src0s + (uint64_t) expert*args.nb02 + (uint64_t) rr*args.nb01) + ix;
        }
        device const float * yb = (device const float *) (src1 + (e % args.ne11)*args.nb11) + ix*QK4_NL + it*8;

        float sumf[NR0] = { 0.0f };
        for (int ib = ix; ib < nb; ib += LK) {
            device const float4 * y4 = (device const float4 *) yb;
            yl[0] = (half4) y4[0];
            yl[1] = (half4) y4[4];
            yl[2] = (half4) y4[1];
            yl[3] = (half4) y4[5];

            uint32_t w0[NR0], w1[NR0];
            half     dd[NR0];
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const uint16_t * q4 = (device const uint16_t *) (xp[row]->qs + 8*it);
                w0[row] = q4[0] | ((uint32_t) q4[1] << 16);
                w1[row] = q4[2] | ((uint32_t) q4[3] << 16);
                dd[row] = xp[row]->d;
                xp[row] += LK;
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                half4 acc1 = {0.h}, acc2 = {0.h};

                aux32[0] = w0[row];
                aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
                aux32[0] &= 0x0f0f0f0f;
                qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
                qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
                acc1 += yl[0] * qf1;
                acc2 += yl[1] * qf2;

                aux32[0] = w1[row];
                aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
                aux32[0] &= 0x0f0f0f0f;
                qf1 = {shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]};
                qf2 = {shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]};
                acc1 += yl[2] * qf1;
                acc2 += yl[3] * qf2;

                acc1 += acc2;
                sumf[row] += (float) dd[row] * ((float) acc1[0] + (float) acc1[1] + (float) acc1[2] + (float) acc1[3]);
            }

            yb += LK * QK4_NL;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            acc[row] += sumf[row] * mw;
        }
    }

    const int n = args_m.n;
    device float * y_out = (device float *) dst;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        float xval = acc[row];
        for (short o = LK; o >= 1; o >>= 1) {
            xval += simd_shuffle_xor(xval, o);
        }
        const int r = first_row + row;
        if (tiisg % (2*LK) == 0 && r < args_m.d_inner) {
            device const float * p  = (device const float *) (past + r*args_m.nb_p1);
            device const float * cw = (device const float *) (c    + r*args_m.nb_c1);
            device       float * st = (args_m.has_sto ? (device float *) sto : y_out + args_m.d_inner) + r*(n - 1);

            float sumc = 0.0f;
            for (int k = 0; k < n - 1; ++k) {
                sumc += p[k]*cw[k];
            }
            sumc += xval*cw[n - 1];
            y_out[r] = args_m.has_res ? sumc + ((device const float *) res)[r] : sumc;

            for (int k = 0; k < n - 2; ++k) {
                st[k] = p[k + 1];
            }
            st[n - 2] = xval;
        }
    }
}

typedef decltype(kernel_moe_down_conv_iq4_nl_f32_impl<2, 8>) kernel_moe_down_conv_iq4_nl_t;
template [[host_name("kernel_moe_down_conv_iq4_nl_f32")]] kernel kernel_moe_down_conv_iq4_nl_t kernel_moe_down_conv_iq4_nl_f32_impl<2, 8>;

// Fused zero-LUT Q4_0 MOE_DOWN_CONV (zero shmem, zero barrier!)
template<int NR0, short LK>
kernel void kernel_moe_down_conv_q4_0_f32_impl(
        constant ggml_metal_kargs_moe_down_conv & args_m,
        device const char * src0s,
        device const char * src1,
        device const char * ids,
        device const char * moe_w,
        device const char * past,
        device const char * c,
        device       char * dst,
        device const char * res,
        device       char * sto,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_m.base;
    const short NSG = FC_mul_mv_nsg;

    constexpr short RG = 16/LK;
    const short rg = (tiisg/2)/LK;
    const int first_row = ((tgpig.x*NSG + sgitg)*RG + rg)*NR0;
    const int nb   = args.ne00 / QK4_0;
    const short ix = (tiisg/2) % LK;
    const short it = tiisg % 2;

    float acc[NR0] = { 0.0f };
    device const int32_t * exp_ids = (device const int32_t *) ids;
    device const float   * exp_w   = (device const float   *) moe_w;

    for (int e = 0; e < args.nei0; ++e) {
        const int expert = exp_ids[e];
        const float mw   = exp_w[e];
        if (expert < 0 || mw == 0.0f) {
            continue;
        }

        device const block_q4_0 * xp[NR0];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const int rr = min(first_row + row, (int) args.ne01 - 1);
            xp[row] = (device const block_q4_0 *) (src0s + (uint64_t) expert*args.nb02 + (uint64_t) rr*args.nb01) + ix;
        }
        device const float * yb = (device const float *) (src1 + (e % args.ne11)*args.nb11) + ix*QK4_0 + it*8;

        float sumf[NR0] = { 0.0f };
        for (int ib = ix; ib < nb; ib += LK) {
            device const float4 * y4 = (device const float4 *) yb;
            const half4 y0 = (half4) y4[0];
            const half4 y1 = (half4) y4[4];
            const half4 y2 = (half4) y4[1];
            const half4 y3 = (half4) y4[5];
            const half4 ys = y0 + y1 + y2 + y3;
            const float sy = -8.0f * ((float) ys[0] + (float) ys[1] + (float) ys[2] + (float) ys[3]);

            uint32_t w0[NR0], w1[NR0];
            half     dd[NR0];
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const uint16_t * q4 = (device const uint16_t *) (xp[row]->qs + 8*it);
                w0[row] = q4[0] | ((uint32_t) q4[1] << 16);
                w1[row] = q4[2] | ((uint32_t) q4[3] << 16);
                dd[row] = xp[row]->d;
                xp[row] += LK;
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                const half4 a = half4(as_type<uchar4>(w0[row] & 0x0f0f0f0fu)) * y0
                              + half4(as_type<uchar4>((w0[row] >> 4) & 0x0f0f0f0fu)) * y1
                              + half4(as_type<uchar4>(w1[row] & 0x0f0f0f0fu)) * y2
                              + half4(as_type<uchar4>((w1[row] >> 4) & 0x0f0f0f0fu)) * y3;
                sumf[row] += (float) dd[row] * (((float) a[0] + (float) a[1] + (float) a[2] + (float) a[3]) + sy);
            }

            yb += LK * QK4_0;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            acc[row] += sumf[row] * mw;
        }
    }

    const int n = args_m.n;
    device float * y_out = (device float *) dst;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        float xval = acc[row];
        for (short o = LK; o >= 1; o >>= 1) {
            xval += simd_shuffle_xor(xval, o);
        }
        const int r = first_row + row;
        if (tiisg % (2*LK) == 0 && r < args_m.d_inner) {
            device const float * p  = (device const float *) (past + r*args_m.nb_p1);
            device const float * cw = (device const float *) (c    + r*args_m.nb_c1);
            device       float * st = (args_m.has_sto ? (device float *) sto : y_out + args_m.d_inner) + r*(n - 1);

            float sumc = 0.0f;
            for (int k = 0; k < n - 1; ++k) {
                sumc += p[k]*cw[k];
            }
            sumc += xval*cw[n - 1];
            y_out[r] = args_m.has_res ? sumc + ((device const float *) res)[r] : sumc;

            for (int k = 0; k < n - 2; ++k) {
                st[k] = p[k + 1];
            }
            st[n - 2] = xval;
        }
    }
}

typedef decltype(kernel_moe_down_conv_q4_0_f32_impl<2, 8>) kernel_moe_down_conv_q4_0_t;
template [[host_name("kernel_moe_down_conv_q4_0_f32")]] kernel kernel_moe_down_conv_q4_0_t kernel_moe_down_conv_q4_0_f32_impl<2, 8>;

// Fused MUL_MAT_ID (Q8_0) + MoE weighted expert reduction + SSM_CONV_STEP
[[host_name("kernel_moe_down_conv_q8_0_f32")]]
kernel void kernel_moe_down_conv_q8_0_f32(
        constant ggml_metal_kargs_moe_down_conv & args_m,
        device const char * src0s,
        device const char * src1,
        device const char * ids,
        device const char * moe_w,
        device const char * past,
        device const char * c,
        device       char * dst,
        device const char * res,
        device       char * sto,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_m.base;
    constexpr short NR0 = N_R0_Q8_0;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const int first_row = (tgpig.x * FC_mul_mv_nsg + sgitg) * NR0;
    const int nb = args.ne00 / QK8_0;
    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    float acc[NR0] = { 0.0f };
    device const int32_t * exp_ids = (device const int32_t *) ids;
    device const float   * exp_w   = (device const float   *) moe_w;

    for (int e = 0; e < args.nei0; ++e) {
        const int expert = exp_ids[e];
        const float mw   = exp_w[e];
        if (expert < 0 || mw == 0.0f) {
            continue;
        }

        device const char * src0 = src0s + (uint64_t) expert * args.nb02;
        device const block_q8_0 * ax[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int r = min(first_row + row, (int) args.ne01 - 1);
            ax[row] = (device const block_q8_0 *) (src0 + (uint64_t) r * args.nb01);
        }

        device const float * yb = (device const float *) (src1 + (e % args.ne11)*args.nb11) + ix*QK8_0 + il*NQ;
        float sumf[NR0] = { 0.0f };
        for (int ib = ix; ib < nb; ib += NQ) {
            device const float4 * yb4 = (device const float4 *) yb;
            const half4 y0 = half4(yb4[0]);
            const half4 y1 = half4(yb4[1]);

            short4 sv[NR0];
            half   dd[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sv[row] = *(device const short4 *) (ax[row][ib].qs + il*NQ);
                dd[row] = ax[row][ib].d;
            }
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const char4 q0 = as_type<char4>(sv[row].xy);
                const char4 q1 = as_type<char4>(sv[row].zw);
                const half4 h  = half4(q0) * y0 + half4(q1) * y1;
                sumf[row] += (float) dd[row] * ((float) h[0] + (float) h[1] + (float) h[2] + (float) h[3]);
            }
            yb += NQ * QK8_0;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            acc[row] += sumf[row] * mw;
        }
    }

    const int n = args_m.n;
    device float * y_out = (device float *) dst;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float xval = simd_sum(acc[row]);
        const int r = first_row + row;
        if (tiisg == 0 && r < args_m.d_inner) {
            device const float * p  = (device const float *) (past + r*args_m.nb_p1);
            device const float * cw = (device const float *) (c    + r*args_m.nb_c1);
            device       float * st = (args_m.has_sto ? (device float *) sto : y_out + args_m.d_inner) + r*(n - 1);

            float sumc = 0.0f;
            for (int k = 0; k < n - 1; ++k) {
                sumc += p[k]*cw[k];
            }
            sumc += xval*cw[n - 1];
            y_out[r] = args_m.has_res ? sumc + ((device const float *) res)[r] : sumc;

            for (int k = 0; k < n - 2; ++k) {
                st[k] = p[k + 1];
            }
            st[n - 2] = xval;
        }
    }
}

// Expert mat-vec for a few tokens (speculative verify), grouped by expert: threadgroup z = e takes expert e, finds the
// (token, slot) pairs routed to it (none: it exits) and streams its weight rows once for all of them (up to NT tokens),
// instead of once per pair as kernel_mul_mv_id does. Same lane layout as kernel_mul_mv_iq4_nl_f32_impl (NR0 rows per row
// group, LK lanes along K). The host dispatches z over the experts plus one: the last threadgroup zeroes the outputs of
// the pairs without an expert (id -1)
template<int NR0, short LK, short NT>
kernel void kernel_mul_mv_id_grp_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup half * shmem_h = (threadgroup half *) shmem;           // the IQ4_NL values [32]
    threadgroup int  * sel     = (threadgroup int  *) (shmem + 64);    // expert, pair count, pairs [NT]

    const int n_pairs = args.nei0*args.nei1;
    const int k = tgpig.z;

    auto pair_id = [&](int p) {
        return ((device const int32_t *) (ids + (p/args.nei0)*args.nbi1))[p%args.nei0];
    };

    if (sgitg == 0) {
        // the pairs of expert k, or for the last threadgroup the pairs without an expert
        const bool zero_tg = k == args.ne02;
        const int  expert  = zero_tg ? -1 : k;
        int cnt = 0;
        for (int p0 = 0; p0 < n_pairs; p0 += 32) {
            const int  p     = p0 + tiisg;
            const bool match = p < n_pairs && (zero_tg ? pair_id(p) < 0 : pair_id(p) == expert);
            const int  pos   = cnt + (int) simd_prefix_exclusive_sum((int) match);
            if (match && pos < NT) {
                sel[2 + pos] = p;
            }
            cnt += (int) simd_sum((int) match);
        }
        if (tiisg == 0) {
            sel[0] = zero_tg ? -2 : expert;
            sel[1] = min(cnt, (int) NT);
        }
    }

    shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int expert = sel[0];
    const int n      = sel[1];
    if (expert == -1 || n == 0) {
        return;
    }

    constexpr short RG = 16/LK; // row groups per simdgroup

    const short rg = (tiisg/2)/LK;
    const int first_row = ((tgpig.x*NSG + sgitg)*RG + rg)*NR0;

    // the token inputs and outputs of the pairs
    device const float * yb[NT];
    device       float * dp[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int p    = sel[2 + min((int) t, n - 1)];
        const int slot = p%args.nei0;
        const int tok  = p/args.nei0;
        yb[t] = (device const float *) (src1 + (slot%args.ne11)*args.nb11 + tok*args.nb12);
        dp[t] = (device       float *) dst + slot*args.ne0 + (int64_t) tok*args.ne1*args.ne0;
    }

    if (expert == -2) {
        // pairs without an expert: zero outputs, as kernel_mul_mv_id does
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n && tiisg % (2*LK) == 0) {
                for (short row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
                    dp[t][first_row + row] = 0.0f;
                }
            }
        }
        return;
    }

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0s + expert*args.nb02 + (uint64_t) min(first_row, args.ne01 - 1)*args.nb01);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = (tiisg/2)%LK;
    const short it = tiisg%2;

    const int row_base = min(first_row, args.ne01 - 1);

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        yb[t] += ix*QK4_NL + it*8;
    }

    float sumf[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            sumf[row][t] = 0.0f;
        }
    }

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;

    for (int ib = ix; ib < nb; ib += LK) {
        // all rows' weights of the block, decoded once (scale folded in)
        half4 qf[NR0][4];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[(min(first_row + row, args.ne01 - 1) - row_base)*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);
            const half d = xb.d;

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf[row][0] = d*half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
            qf[row][1] = d*half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf[row][2] = d*half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
            qf[row][3] = d*half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);
        }

        // then one token at a time
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                device const float4 * y4 = (device const float4 *) yb[t];
                const half4 y0 = (half4) y4[0], y1 = (half4) y4[4], y2 = (half4) y4[1], y3 = (half4) y4[5];
                FOR_UNROLL (short row = 0; row < NR0; row++) {
                    const half4 acc = y0*qf[row][0] + y1*qf[row][1] + y2*qf[row][2] + y3*qf[row][3];
                    sumf[row][t] += (float) acc[0] + (float) acc[1] + (float) acc[2] + (float) acc[3];
                }
                yb[t] += LK*QK4_NL;
            }
        }
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float v = sumf[row][t];
            for (short o = LK; o >= 1; o >>= 1) {
                v += simd_shuffle_xor(v, o);
            }
            if (t < n && tiisg % (2*LK) == 0 && first_row + row < args.ne0) {
                dp[t][first_row + row] = v;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_id_grp_iq4_nl_f32<N_R0_IQ4_NL_ID, N_LK_IQ4_NL_ID, 2>) kernel_mul_mv_id_grp_t;

template [[host_name("kernel_mul_mv_id_grp_iq4_nl_f32_nt2")]] kernel kernel_mul_mv_id_grp_t kernel_mul_mv_id_grp_iq4_nl_f32<N_R0_IQ4_NL_ID, N_LK_IQ4_NL_ID, 2>;
template [[host_name("kernel_mul_mv_id_grp_iq4_nl_f32_nt4")]] kernel kernel_mul_mv_id_grp_t kernel_mul_mv_id_grp_iq4_nl_f32<N_R0_IQ4_NL_ID, N_LK_IQ4_NL_ID, 4>;
template [[host_name("kernel_mul_mv_id_grp_iq4_nl_f32_nt8")]] kernel kernel_mul_mv_id_grp_t kernel_mul_mv_id_grp_iq4_nl_f32<N_R0_IQ4_NL_ID, N_LK_IQ4_NL_ID, 8>;

// 1-TG GPU compaction of active experts for n=2..8 MoE verify (<=128 experts, <=64 pairs):
// writes MTLDispatchThreadgroupsIndirectArguments {grid_x, 1, n_active} at offset 0
// and dense ggml_metal_moe_ind_entry[n_active] at offset 16.
kernel void kernel_moe_compact_experts(
        constant ggml_metal_kargs_moe_compact & args,
        device const char * ids,
        device       char * ind_buf,
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    threadgroup int32_t s_ids[64];
    threadgroup int32_t sg_totals[4];

    const int n_pairs = args.nei0 * args.nei1;
    if (tiitg < n_pairs) {
        const int tok  = tiitg / args.nei0;
        const int slot = tiitg % args.nei0;
        s_ids[tiitg] = ((device const int32_t *) (ids + tok * args.nbi1))[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int e = (int) tiitg;
    int32_t my_p[8];
    int my_cnt = 0;
    if (e < args.ne02) {
        for (int p = 0; p < n_pairs; ++p) {
            if (s_ids[p] == e && my_cnt < 8) {
                my_p[my_cnt++] = p;
            }
        }
    }

    const int active = my_cnt > 0 ? 1 : 0;
    const int sg_off = (int) simd_prefix_exclusive_sum(active);
    const int sg_sum = (int) simd_sum(active);
    if (tiisg == 0) {
        sg_totals[sgitg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base = 0;
    for (int g = 0; g < (int) sgitg; ++g) {
        base += sg_totals[g];
    }
    const int out_slot = base + sg_off;
    device ggml_metal_moe_ind_entry * entries = (device ggml_metal_moe_ind_entry *) (ind_buf + 16);

    if (active) {
        entries[out_slot].expert = e;
        entries[out_slot].count  = my_cnt;
        for (int j = 0; j < my_cnt; ++j) {
            entries[out_slot].pairs[j] = my_p[j];
        }
    }

    if (tiitg == 0) {
        int n_active = sg_totals[0] + sg_totals[1] + sg_totals[2] + sg_totals[3];
        bool has_neg = false;
        for (int p = 0; p < n_pairs; ++p) {
            if (s_ids[p] < 0) {
                has_neg = true;
                break;
            }
        }
        if (has_neg) {
            entries[n_active].expert = -2;
            entries[n_active].count  = 0;
            n_active++;
        }
        device uint32_t * ind_args = (device uint32_t *) ind_buf;
        ind_args[0] = (uint32_t) args.grid_x;
        ind_args[1] = 1u;
        ind_args[2] = (uint32_t) n_active;
    }
}

// Indirect-dispatch expert-major MUL_MAT_ID (IQ4_NL) + split SITU for n=2..8 (zero empty-expert TGs!)
template<short LK, short NT>
kernel void kernel_mul_mv_id_ind_situ_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv_id_situ & args_s,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ind_buf,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_s.base;
    const short NSG = FC_mul_mv_nsg;

    device const ggml_metal_moe_ind_entry & ent = ((device const ggml_metal_moe_ind_entry *) (ind_buf + 16))[tgpig.z];
    const int expert = ent.expert;

    const int half_rows = args.ne01 / 2;
    constexpr short RG = 16 / LK;
    const short rg = (tiisg / 2) / LK;
    const int row = (tgpig.x * NSG + sgitg) * RG + rg;

    if (expert == -2) {
        if (tiisg % (2 * LK) == 0 && row < half_rows) {
            const int n_pairs = args.nei0 * args.nei1;
            for (int p = 0; p < n_pairs; ++p) {
                const int tok  = p / args.nei0;
                const int slot = p % args.nei0;
                if (((device const int32_t *) (ids + tok * args.nbi1))[slot] < 0) {
                    device float * dp = (device float *) (dst + slot * args.nb1 + (int64_t) tok * args.ne1 * args.nb1);
                    dp[row] = 0.0f;
                }
            }
        }
        return;
    }

    threadgroup half * shmem_h = (threadgroup half *) shmem;
    shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg % 16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n = ent.count;
    const int r_clamped = min(row, half_rows - 1);
    const short ix = (tiisg / 2) % LK;
    const short it = tiisg % 2;
    const int nb   = args.ne00 / QK4_NL;

    device const block_iq4_nl * xgp = (device const block_iq4_nl *) (src0s + (uint64_t) expert * args.nb02 + (uint64_t) r_clamped * args.nb01) + ix;
    device const block_iq4_nl * xup = (device const block_iq4_nl *) (src0s + (uint64_t) expert * args.nb02 + (uint64_t) (half_rows + r_clamped) * args.nb01) + ix;

    device const float * yb[NT];
    device       float * dp[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int p    = ent.pairs[min((int) t, n - 1)];
        const int slot = p % args.nei0;
        const int tok  = p / args.nei0;
        yb[t] = (device const float *) (src1 + (slot % args.ne11) * args.nb11 + tok * args.nb12) + ix * QK4_NL + it * 8;
        dp[t] = (device       float *) (dst  + slot * args.nb1 + (int64_t) tok * args.ne1 * args.nb1);
    }

    float sum_g[NT];
    float sum_u[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        sum_g[t] = 0.0f;
        sum_u[t] = 0.0f;
    }

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;

    for (int ib = ix; ib < nb; ib += LK) {
        device const uint16_t * q4g = (device const uint16_t *) (xgp->qs + 8 * it);
        const uint32_t wg0 = q4g[0] | ((uint32_t) q4g[1] << 16);
        const uint32_t wg1 = q4g[2] | ((uint32_t) q4g[3] << 16);
        const half dg = xgp->d;
        xgp += LK;

        device const uint16_t * q4u = (device const uint16_t *) (xup->qs + 8 * it);
        const uint32_t wu0 = q4u[0] | ((uint32_t) q4u[1] << 16);
        const uint32_t wu1 = q4u[2] | ((uint32_t) q4u[3] << 16);
        const half du = xup->d;
        xup += LK;

        aux32[0] = wg0;
        aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
        aux32[0] &= 0x0f0f0f0f;
        const half4 qg0 = dg * half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
        const half4 qg1 = dg * half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);
        aux32[0] = wg1;
        aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
        aux32[0] &= 0x0f0f0f0f;
        const half4 qg2 = dg * half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
        const half4 qg3 = dg * half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);

        aux32[0] = wu0;
        aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
        aux32[0] &= 0x0f0f0f0f;
        const half4 qu0 = du * half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
        const half4 qu1 = du * half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);
        aux32[0] = wu1;
        aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
        aux32[0] &= 0x0f0f0f0f;
        const half4 qu2 = du * half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
        const half4 qu3 = du * half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                device const float4 * y4 = (device const float4 *) yb[t];
                const half4 y0 = (half4) y4[0], y1 = (half4) y4[4], y2 = (half4) y4[1], y3 = (half4) y4[5];
                const half4 ag = y0 * qg0 + y1 * qg1 + y2 * qg2 + y3 * qg3;
                const half4 au = y0 * qu0 + y1 * qu1 + y2 * qu2 + y3 * qu3;
                sum_g[t] += (float) ag[0] + (float) ag[1] + (float) ag[2] + (float) ag[3];
                sum_u[t] += (float) au[0] + (float) au[1] + (float) au[2] + (float) au[3];
                yb[t] += LK * QK4_NL;
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < n) {
            float vg = sum_g[t];
            float vu = sum_u[t];
            for (short o = LK; o >= 1; o >>= 1) {
                vg += simd_shuffle_xor(vg, o);
                vu += simd_shuffle_xor(vu, o);
            }
            if (tiisg % (2 * LK) == 0 && row < half_rows) {
                const float x0  = args_s.swapped ? vu : vg;
                const float x1  = args_s.swapped ? vg : vu;
                const float sig = 1.0f / (1.0f + fast::exp(-x0));
                const float act = (args_s.alpha * precise::tanh(args_s.inv_alpha * x0)) * sig;
                const float up  = args_s.limit > 0.0f ? args_s.limit * precise::tanh(args_s.inv_limit * x1) : x1;
                dp[t][row] = act * up;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_id_ind_situ_iq4_nl_f32<N_LK_IQ4_NL_ID, 2>) kernel_mul_mv_id_ind_situ_t;
template [[host_name("kernel_mul_mv_id_ind_situ_iq4_nl_f32_nt2")]] kernel kernel_mul_mv_id_ind_situ_t kernel_mul_mv_id_ind_situ_iq4_nl_f32<N_LK_IQ4_NL_ID, 2>;
template [[host_name("kernel_mul_mv_id_ind_situ_iq4_nl_f32_nt4")]] kernel kernel_mul_mv_id_ind_situ_t kernel_mul_mv_id_ind_situ_iq4_nl_f32<N_LK_IQ4_NL_ID, 4>;
template [[host_name("kernel_mul_mv_id_ind_situ_iq4_nl_f32_nt8")]] kernel kernel_mul_mv_id_ind_situ_t kernel_mul_mv_id_ind_situ_iq4_nl_f32<N_LK_IQ4_NL_ID, 8>;

// Indirect-dispatch expert-major MUL_MAT_ID (IQ4_NL) for n=2..8 (ffn_down_exps, NR0=2)
template<int NR0, short LK, short NT>
kernel void kernel_mul_mv_id_ind_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ind_buf,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    device const ggml_metal_moe_ind_entry & ent = ((device const ggml_metal_moe_ind_entry *) (ind_buf + 16))[tgpig.z];
    const int expert = ent.expert;

    constexpr short RG = 16 / LK;
    const short rg = (tiisg / 2) / LK;
    const int first_row = ((tgpig.x * NSG + sgitg) * RG + rg) * NR0;

    if (expert == -2) {
        if (tiisg % (2 * LK) == 0) {
            const int n_pairs = args.nei0 * args.nei1;
            for (int p = 0; p < n_pairs; ++p) {
                const int tok  = p / args.nei0;
                const int slot = p % args.nei0;
                if (((device const int32_t *) (ids + tok * args.nbi1))[slot] < 0) {
                    device float * dp = (device float *) dst + slot * args.ne0 + (int64_t) tok * args.ne1 * args.ne0;
                    for (short row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
                        dp[first_row + row] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    threadgroup half * shmem_h = (threadgroup half *) shmem;
    shmem_h[tiisg] = (half) kvalues_iq4nl_f[tiisg % 16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n = ent.count;
    const short ix = (tiisg / 2) % LK;
    const short it = tiisg % 2;
    const int nb   = args.ne00 / QK4_NL;

    device const block_iq4_nl * xp[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(first_row + row, (int) args.ne01 - 1);
        xp[row] = (device const block_iq4_nl *) (src0s + (uint64_t) expert * args.nb02 + (uint64_t) rr * args.nb01) + ix;
    }

    device const float * yb[NT];
    device       float * dp[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int p    = ent.pairs[min((int) t, n - 1)];
        const int slot = p % args.nei0;
        const int tok  = p / args.nei0;
        yb[t] = (device const float *) (src1 + (slot % args.ne11) * args.nb11 + tok * args.nb12) + ix * QK4_NL + it * 8;
        dp[t] = (device       float *) dst + slot * args.ne0 + (int64_t) tok * args.ne1 * args.ne0;
    }

    float sumf[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            sumf[row][t] = 0.0f;
        }
    }

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;

    for (int ib = ix; ib < nb; ib += LK) {
        half4 qf[NR0][4];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const uint16_t * q4 = (device const uint16_t *) (xp[row]->qs + 8 * it);
            const uint32_t w0 = q4[0] | ((uint32_t) q4[1] << 16);
            const uint32_t w1 = q4[2] | ((uint32_t) q4[3] << 16);
            const half d = xp[row]->d;
            xp[row] += LK;

            aux32[0] = w0;
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf[row][0] = d * half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
            qf[row][1] = d * half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);

            aux32[0] = w1;
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf[row][2] = d * half4(shmem_h[q8[0]], shmem_h[q8[1]], shmem_h[q8[2]], shmem_h[q8[3]]);
            qf[row][3] = d * half4(shmem_h[q8[4]], shmem_h[q8[5]], shmem_h[q8[6]], shmem_h[q8[7]]);
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                device const float4 * y4 = (device const float4 *) yb[t];
                const half4 y0 = (half4) y4[0], y1 = (half4) y4[4], y2 = (half4) y4[1], y3 = (half4) y4[5];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    const half4 a = y0 * qf[row][0] + y1 * qf[row][1] + y2 * qf[row][2] + y3 * qf[row][3];
                    sumf[row][t] += (float) a[0] + (float) a[1] + (float) a[2] + (float) a[3];
                }
                yb[t] += LK * QK4_NL;
            }
        }
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                float v = sumf[row][t];
                for (short o = LK; o >= 1; o >>= 1) {
                    v += simd_shuffle_xor(v, o);
                }
                if (tiisg % (2 * LK) == 0 && first_row + row < args.ne0) {
                    dp[t][first_row + row] = v;
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mv_id_ind_iq4_nl_f32<2, N_LK_IQ4_NL_ID, 2>) kernel_mul_mv_id_ind_t;
template [[host_name("kernel_mul_mv_id_ind_iq4_nl_f32_nt2")]] kernel kernel_mul_mv_id_ind_t kernel_mul_mv_id_ind_iq4_nl_f32<2, N_LK_IQ4_NL_ID, 2>;
template [[host_name("kernel_mul_mv_id_ind_iq4_nl_f32_nt4")]] kernel kernel_mul_mv_id_ind_t kernel_mul_mv_id_ind_iq4_nl_f32<2, N_LK_IQ4_NL_ID, 4>;
template [[host_name("kernel_mul_mv_id_ind_iq4_nl_f32_nt8")]] kernel kernel_mul_mv_id_ind_t kernel_mul_mv_id_ind_iq4_nl_f32<2, N_LK_IQ4_NL_ID, 8>;

// Indirect-dispatch expert-major MUL_MAT_ID (Q8_0) + split SITU for n=2..8 (deduplicates Q8_0 tail layers blk.20-23!)
template<short LK, short NT>
kernel void kernel_mul_mv_id_ind_situ_q8_0_f32(
        constant ggml_metal_kargs_mul_mv_id_situ & args_s,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ind_buf,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ggml_metal_kargs_mul_mv_id args = args_s.base;
    const short NSG = FC_mul_mv_nsg;

    device const ggml_metal_moe_ind_entry & ent = ((device const ggml_metal_moe_ind_entry *) (ind_buf + 16))[tgpig.z];
    const int expert = ent.expert;

    const int half_rows = args.ne01 / 2;
    constexpr short RG = 16 / LK;
    const short rg = (tiisg / 2) / LK;
    const int row = (tgpig.x * NSG + sgitg) * RG + rg;

    if (expert == -2) {
        if (tiisg % (2 * LK) == 0 && row < half_rows) {
            const int n_pairs = args.nei0 * args.nei1;
            for (int p = 0; p < n_pairs; ++p) {
                const int tok  = p / args.nei0;
                const int slot = p % args.nei0;
                if (((device const int32_t *) (ids + tok * args.nbi1))[slot] < 0) {
                    device float * dp = (device float *) (dst + slot * args.nb1 + (int64_t) tok * args.ne1 * args.nb1);
                    dp[row] = 0.0f;
                }
            }
        }
        return;
    }

    const int n = ent.count;
    const int r_clamped = min(row, half_rows - 1);
    const short ix = (tiisg / 2) % LK;
    const short it = tiisg % 2;
    const int nb   = args.ne00 / QK8_0;

    device const block_q8_0 * xgp = (device const block_q8_0 *) (src0s + (uint64_t) expert * args.nb02 + (uint64_t) r_clamped * args.nb01) + ix;
    device const block_q8_0 * xup = (device const block_q8_0 *) (src0s + (uint64_t) expert * args.nb02 + (uint64_t) (half_rows + r_clamped) * args.nb01) + ix;

    device const float * yb[NT];
    device       float * dp[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int p    = ent.pairs[min((int) t, n - 1)];
        const int slot = p % args.nei0;
        const int tok  = p / args.nei0;
        yb[t] = (device const float *) (src1 + (slot % args.ne11) * args.nb11 + tok * args.nb12) + ix * QK8_0 + it * 16;
        dp[t] = (device       float *) (dst  + slot * args.nb1 + (int64_t) tok * args.ne1 * args.nb1);
    }

    float sum_g[NT];
    float sum_u[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        sum_g[t] = 0.0f;
        sum_u[t] = 0.0f;
    }

    for (int ib = ix; ib < nb; ib += LK) {
        const packed_short4 sg0 = *(device const packed_short4 *) (xgp->qs + 16 * it);
        const packed_short4 sg1 = *(device const packed_short4 *) (xgp->qs + 16 * it + 8);
        const half dg = xgp->d;
        xgp += LK;

        const packed_short4 su0 = *(device const packed_short4 *) (xup->qs + 16 * it);
        const packed_short4 su1 = *(device const packed_short4 *) (xup->qs + 16 * it + 8);
        const half du = xup->d;
        xup += LK;

        const half4 qg0 = dg * half4(as_type<char4>(short2(sg0.x, sg0.y)));
        const half4 qg1 = dg * half4(as_type<char4>(short2(sg0.z, sg0.w)));
        const half4 qg2 = dg * half4(as_type<char4>(short2(sg1.x, sg1.y)));
        const half4 qg3 = dg * half4(as_type<char4>(short2(sg1.z, sg1.w)));

        const half4 qu0 = du * half4(as_type<char4>(short2(su0.x, su0.y)));
        const half4 qu1 = du * half4(as_type<char4>(short2(su0.z, su0.w)));
        const half4 qu2 = du * half4(as_type<char4>(short2(su1.x, su1.y)));
        const half4 qu3 = du * half4(as_type<char4>(short2(su1.z, su1.w)));

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                device const float4 * y4 = (device const float4 *) yb[t];
                const half4 y0 = (half4) y4[0], y1 = (half4) y4[1], y2 = (half4) y4[2], y3 = (half4) y4[3];
                const half4 ag = y0 * qg0 + y1 * qg1 + y2 * qg2 + y3 * qg3;
                const half4 au = y0 * qu0 + y1 * qu1 + y2 * qu2 + y3 * qu3;
                sum_g[t] += (float) ag[0] + (float) ag[1] + (float) ag[2] + (float) ag[3];
                sum_u[t] += (float) au[0] + (float) au[1] + (float) au[2] + (float) au[3];
                yb[t] += LK * QK8_0;
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < n) {
            float vg = sum_g[t];
            float vu = sum_u[t];
            for (short o = LK; o >= 1; o >>= 1) {
                vg += simd_shuffle_xor(vg, o);
                vu += simd_shuffle_xor(vu, o);
            }
            if (tiisg % (2 * LK) == 0 && row < half_rows) {
                const float x0  = args_s.swapped ? vu : vg;
                const float x1  = args_s.swapped ? vg : vu;
                const float sig = 1.0f / (1.0f + fast::exp(-x0));
                const float act = (args_s.alpha * precise::tanh(args_s.inv_alpha * x0)) * sig;
                const float up  = args_s.limit > 0.0f ? args_s.limit * precise::tanh(args_s.inv_limit * x1) : x1;
                dp[t][row] = act * up;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_id_ind_situ_q8_0_f32<N_LK_IQ4_NL_ID, 2>) kernel_mul_mv_id_ind_situ_q8_0_t;
template [[host_name("kernel_mul_mv_id_ind_situ_q8_0_f32_nt2")]] kernel kernel_mul_mv_id_ind_situ_q8_0_t kernel_mul_mv_id_ind_situ_q8_0_f32<N_LK_IQ4_NL_ID, 2>;
template [[host_name("kernel_mul_mv_id_ind_situ_q8_0_f32_nt4")]] kernel kernel_mul_mv_id_ind_situ_q8_0_t kernel_mul_mv_id_ind_situ_q8_0_f32<N_LK_IQ4_NL_ID, 4>;
template [[host_name("kernel_mul_mv_id_ind_situ_q8_0_f32_nt8")]] kernel kernel_mul_mv_id_ind_situ_q8_0_t kernel_mul_mv_id_ind_situ_q8_0_f32<N_LK_IQ4_NL_ID, 8>;

// Indirect-dispatch expert-major MUL_MAT_ID (Q8_0) for n=2..8 (ffn_down_exps, NR0=2)
template<int NR0, short LK, short NT>
kernel void kernel_mul_mv_id_ind_q8_0_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ind_buf,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    device const ggml_metal_moe_ind_entry & ent = ((device const ggml_metal_moe_ind_entry *) (ind_buf + 16))[tgpig.z];
    const int expert = ent.expert;

    constexpr short RG = 16 / LK;
    const short rg = (tiisg / 2) / LK;
    const int first_row = ((tgpig.x * NSG + sgitg) * RG + rg) * NR0;

    if (expert == -2) {
        if (tiisg % (2 * LK) == 0) {
            const int n_pairs = args.nei0 * args.nei1;
            for (int p = 0; p < n_pairs; ++p) {
                const int tok  = p / args.nei0;
                const int slot = p % args.nei0;
                if (((device const int32_t *) (ids + tok * args.nbi1))[slot] < 0) {
                    device float * dp = (device float *) dst + slot * args.ne0 + (int64_t) tok * args.ne1 * args.ne0;
                    for (short row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
                        dp[first_row + row] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int n = ent.count;
    const short ix = (tiisg / 2) % LK;
    const short it = tiisg % 2;
    const int nb   = args.ne00 / QK8_0;

    device const block_q8_0 * xp[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(first_row + row, (int) args.ne01 - 1);
        xp[row] = (device const block_q8_0 *) (src0s + (uint64_t) expert * args.nb02 + (uint64_t) rr * args.nb01) + ix;
    }

    device const float * yb[NT];
    device       float * dp[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int p    = ent.pairs[min((int) t, n - 1)];
        const int slot = p % args.nei0;
        const int tok  = p / args.nei0;
        yb[t] = (device const float *) (src1 + (slot % args.ne11) * args.nb11 + tok * args.nb12) + ix * QK8_0 + it * 16;
        dp[t] = (device       float *) dst + slot * args.ne0 + (int64_t) tok * args.ne1 * args.ne0;
    }

    float sumf[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            sumf[row][t] = 0.0f;
        }
    }

    for (int ib = ix; ib < nb; ib += LK) {
        half4 qf[NR0][4];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const packed_short4 s0 = *(device const packed_short4 *) (xp[row]->qs + 16 * it);
            const packed_short4 s1 = *(device const packed_short4 *) (xp[row]->qs + 16 * it + 8);
            const half d = xp[row]->d;
            xp[row] += LK;

            qf[row][0] = d * half4(as_type<char4>(short2(s0.x, s0.y)));
            qf[row][1] = d * half4(as_type<char4>(short2(s0.z, s0.w)));
            qf[row][2] = d * half4(as_type<char4>(short2(s1.x, s1.y)));
            qf[row][3] = d * half4(as_type<char4>(short2(s1.z, s1.w)));
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                device const float4 * y4 = (device const float4 *) yb[t];
                const half4 y0 = (half4) y4[0], y1 = (half4) y4[1], y2 = (half4) y4[2], y3 = (half4) y4[3];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    const half4 a = y0 * qf[row][0] + y1 * qf[row][1] + y2 * qf[row][2] + y3 * qf[row][3];
                    sumf[row][t] += (float) a[0] + (float) a[1] + (float) a[2] + (float) a[3];
                }
                yb[t] += LK * QK8_0;
            }
        }
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < n) {
                float v = sumf[row][t];
                for (short o = LK; o >= 1; o >>= 1) {
                    v += simd_shuffle_xor(v, o);
                }
                if (tiisg % (2 * LK) == 0 && first_row + row < args.ne0) {
                    dp[t][first_row + row] = v;
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mv_id_ind_q8_0_f32<2, N_LK_IQ4_NL_ID, 2>) kernel_mul_mv_id_ind_q8_0_t;
template [[host_name("kernel_mul_mv_id_ind_q8_0_f32_nt2")]] kernel kernel_mul_mv_id_ind_q8_0_t kernel_mul_mv_id_ind_q8_0_f32<2, N_LK_IQ4_NL_ID, 2>;
template [[host_name("kernel_mul_mv_id_ind_q8_0_f32_nt4")]] kernel kernel_mul_mv_id_ind_q8_0_t kernel_mul_mv_id_ind_q8_0_f32<2, N_LK_IQ4_NL_ID, 4>;
template [[host_name("kernel_mul_mv_id_ind_q8_0_f32_nt8")]] kernel kernel_mul_mv_id_ind_q8_0_t kernel_mul_mv_id_ind_q8_0_f32<2, N_LK_IQ4_NL_ID, 8>;

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_id_swiglu_iq4_xs_f32")]]
kernel void kernel_mul_mv_id_swiglu_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr int nr0 = N_R0_IQ4_XS;

    // Load the 16-entry non-linear LUT before any early return so every thread reaches the barrier.
    threadgroup float shmem_f32[16];
    if (sgitg == 0 && tiisg < 16) {
        shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0  = tgpig.x;
    const int ii1 = tgpig.y;
    const int ii2 = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const int i02 = *(device const int32_t *) (ids + ii1*sizeof(int32_t) + ii2*args.nbi1);
    if (i02 < 0 || i02 >= args.ne02) {
        return;
    }

    const int i11 = ii1 % args.ne11;
    const int i12 = ii2;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (uint64_t) i02*args.nb02;
    const uint64_t offset1 = (uint64_t) i11*args.nb11 + (uint64_t) i12*args.nb12;

    device const block_iq4_xs * xg = (device const block_iq4_xs *) (src0_gate + offset0);
    device const block_iq4_xs * xu = (device const block_iq4_xs *) (src0_up   + offset0);
    device const float        * y  = (device const float        *) (src1      + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    float4 yl[4];
    float sumg[nr0] = {0.f};
    float sumu[nr0] = {0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *) aux32;

    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *) yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        // gate rows
        for (short row = 0; row < nr0; ++row) {
            device const block_iq4_xs & xb = xg[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *) (xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            acc1 += yl[0] * float4(shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]);
            acc2 += yl[1] * float4(shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]);

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            acc1 += yl[2] * float4(shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]);
            acc2 += yl[3] * float4(shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]);

            acc1 += acc2;
            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumg[row] += (float) xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        // up rows
        for (short row = 0; row < nr0; ++row) {
            device const block_iq4_xs & xb = xu[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *) (xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            acc1 += yl[0] * float4(shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]);
            acc2 += yl[1] * float4(shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]);

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            acc1 += yl[2] * float4(shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]);
            acc2 += yl[3] * float4(shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]);

            acc1 += acc2;
            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumu[row] += (float) xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) (dst + (uint64_t) ii1*args.nb1 + (uint64_t) ii2*(args.ne1*args.nb1));

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: a 64-weight block holds four 16-weight sub-blocks, each scaled by its own UE4M3 value.
// a thread handles the two sub-blocks of one half of the block, so 16 blocks per loop iteration
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[8];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_NVFP4 + it*32;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];

            // a block is 36 bytes, so its 16 quant bytes are 4-byte aligned and read as four words
            device const uint32_t * pw = (device const uint32_t *)(xb.qs + 16*it);

            const uint32_t w0 = pw[0];
            const uint32_t w1 = pw[1];
            const uint32_t w2 = pw[2];
            const uint32_t w3 = pw[3];

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            float4 acc5 = yl[4]*e2m1_lo4(w2);
            float4 acc6 = yl[5]*e2m1_hi4(w2);
            float4 acc7 = yl[6]*e2m1_lo4(w3);
            float4 acc8 = yl[7]*e2m1_hi4(w3);

            acc1 = (acc1 + acc3) + (acc2 + acc4);
            acc5 = (acc5 + acc7) + (acc6 + acc8);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += ue4m3_to_fp32(xb.d[2*it + 0])*16384.0f*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3])) +
                         ue4m3_to_fp32(xb.d[2*it + 1])*16384.0f*((acc5[0] + acc5[1]) + (acc5[2] + acc5[3]));
        }

        yb += 16 * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 == -1) {
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_f8_e4m3_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<float>>>;
template [[host_name("kernel_mul_mv_id_f8_e4m3_f16")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<half>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_f8_e4m3_bf16")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<bfloat>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL_ID, ggml_metal_kargs_mul_mv, N_LK_IQ4_NL_ID>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;
