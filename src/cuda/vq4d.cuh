// =============================================================================
// vq4d.cuh — Device-only VQ4D-u8 AoSoA16 + Block-FWHT (H_768 / H_384) kernels
// Zero external headers; compiles with Clang (--cuda-device-only -nocudainc)
// and nvcc into pure PTX for SM 8.0 / 8.6 / 8.9 (RTX 4060) / 12.0.
// =============================================================================
#pragma once

DEVICE unsigned vq_block_y() {
    unsigned x;
    asm("mov.u32 %0, %%ctaid.y;" : "=r"(x));
    return x;
}
DEVICE unsigned vq_block_z() {
    unsigned x;
    asm("mov.u32 %0, %%ctaid.z;" : "=r"(x));
    return x;
}
DEVICE float vq_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
DEVICE void vq_sync() {
    asm volatile("bar.sync 0;" ::: "memory");
}
DEVICE float vq_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
DEVICE float vq_sign_bit(const Byte *bits, unsigned idx) {
    return ((bits[idx >> 3u] >> (7u - (idx & 7u))) & 1u) ? 1.0f : -1.0f;
}

__attribute__((constant)) static const signed char VQ_H12[144] = {
     1,-1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    -1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1,
     1, 1, 1,-1, 1, 1,-1,-1,-1,-1, 1, 1,
     1,-1,-1,-1, 1,-1,-1, 1,-1, 1, 1,-1,
     1, 1, 1, 1, 1,-1, 1, 1,-1,-1,-1,-1,
     1,-1, 1,-1,-1,-1, 1,-1,-1, 1,-1, 1,
     1, 1,-1,-1, 1, 1, 1,-1, 1, 1,-1,-1,
     1,-1,-1, 1, 1,-1,-1,-1, 1,-1,-1, 1,
     1, 1,-1,-1,-1,-1, 1, 1, 1,-1, 1, 1,
     1,-1,-1, 1,-1, 1, 1,-1,-1,-1, 1,-1,
     1, 1, 1, 1,-1,-1,-1,-1, 1, 1, 1,-1,
     1,-1, 1,-1,-1, 1,-1, 1, 1,-1,-1,-1
};

DEVICE void vq_fwht_radix12_sm(float *sm, float *sm_out, unsigned N, unsigned t) {
    const unsigned sub = N / 12u;
    const float inv_sub = vq_rsqrt((float)sub);
    for (unsigned h = 1u; h < sub; h <<= 1u) {
        const unsigned pairs = N >> 1u;
        for (unsigned p = t; p < pairs; p += 256u) {
            const unsigned g = p / (sub >> 1u);
            const unsigned loc = p - g * (sub >> 1u);
            const unsigned blk = loc / h;
            const unsigned rem = loc - blk * h;
            const unsigned i0 = g * sub + blk * (h << 1u) + rem;
            const unsigned i1 = i0 + h;
            const float a = sm[i0];
            const float b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        vq_sync();
    }
    const float inv12 = vq_rsqrt(12.0f) * inv_sub;
    for (unsigned idx = t; idx < N; idx += 256u) {
        const unsigned r = idx / sub;
        const unsigned c = idx - r * sub;
        const signed char *hrow = VQ_H12 + r * 12u;
        float acc = 0.0f;
        #pragma unroll
        for (unsigned j = 0u; j < 12u; ++j) {
            acc += (float)hrow[j] * sm[j * sub + c];
        }
        sm_out[idx] = acc * inv12;
    }
    vq_sync();
}

DEVICE float vq_dot4_lut(const float *x, const unsigned short *lut4) {
    return x[0] * vq_f16_to_f32(lut4[0])
         + x[1] * vq_f16_to_f32(lut4[1])
         + x[2] * vq_f16_to_f32(lut4[2])
         + x[3] * vq_f16_to_f32(lut4[3]);
}

// Stage 1: Input FWHT-768 with per-expert SU signs (gate & up)
// Grid: (D/768 = 3, top_k, B), Block: 256
KERNEL void vq4d_moe_fwht_in_f32(
    const float *x_in, const Byte *signs_buf, const unsigned *router_ids,
    float *x_rot_g, float *x_rot_u,
    unsigned D, unsigned top_k, unsigned B
) {
    const unsigned blk_idx = block();
    const unsigned k_slot  = vq_block_y();
    const unsigned b       = vq_block_z();
    if (b >= B || k_slot >= top_k) return;

    const unsigned N = 768u;
    const unsigned base_col = blk_idx * N;
    const unsigned slot_idx = b * top_k + k_slot;
    const unsigned eid      = router_ids[slot_idx];
    const unsigned t        = tid();

    const Byte *su_g = signs_buf + (U64)eid * 1296ull + 0ull;
    const Byte *su_u = signs_buf + (U64)eid * 1296ull + 432ull;
    const float *xr  = x_in + (U64)b * D + base_col;

    __attribute__((shared)) static float sm[768];
    __attribute__((shared)) static float sm_out[768];

    for (unsigned i = t; i < N; i += 256u) sm[i] = xr[i] * vq_sign_bit(su_g, base_col + i);
    vq_sync();
    vq_fwht_radix12_sm(sm, sm_out, N, t);
    float *dst_g = x_rot_g + (U64)slot_idx * D + base_col;
    for (unsigned i = t; i < N; i += 256u) dst_g[i] = sm_out[i];

    for (unsigned i = t; i < N; i += 256u) sm[i] = xr[i] * vq_sign_bit(su_u, base_col + i);
    vq_sync();
    vq_fwht_radix12_sm(sm, sm_out, N, t);
    float *dst_u = x_rot_u + (U64)slot_idx * D + base_col;
    for (unsigned i = t; i < N; i += 256u) dst_u[i] = sm_out[i];
}

// Stage 2: Parallel Gate + Up VQ4D-u8 AoSoA16 GEMV (2 KB shared LUT)
// Grid: (N_FF/16, top_k * 2, B), Block: 128 (16 r_local x 8 c_lane)
KERNEL void vq4d_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned short *s_u,
    const unsigned short *lut_in, // [1024] f16 = 256 x 4 f16 (2 KB)
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static unsigned short sm_lut[1024];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) sm_lut[i * 128u + t] = lut_in[i * 128u + t];
    vq_sync();

    const unsigned tr     = block();
    const unsigned by     = vq_block_y();
    const unsigned is_up  = (by >= top_k) ? 1u : 0u;
    const unsigned k_slot = is_up ? (by - top_k) : by;
    const unsigned b      = vq_block_z();
    if (b >= B || k_slot >= top_k) return;

    const unsigned r_local  = t & 15u;
    const unsigned c_lane   = t >> 4u;
    const unsigned row      = tr * 16u + r_local;
    const unsigned slot_idx = b * top_k + k_slot;
    const unsigned eid      = router_ids[slot_idx];

    const unsigned n_tiles = M >> 4u;
    const unsigned k16     = K >> 4u;
    const unsigned k128    = K >> 7u;

    const U64 tile_idx = (U64)eid * n_tiles + tr;
    const unsigned *w_tile       = (is_up ? w_u : w_g) + tile_idx * k16 * 16ull;
    const unsigned short *s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16ull;
    const float *x_row           = (is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K;

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx  = blk * 8u + c_lane;
        const unsigned pack   = w_tile[w_idx * 16u + r_local];
        const float sc        = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const float *xb       = x_row + w_idx * 16u;

        unsigned i0 = (pack       ) & 0xFFu;
        unsigned i1 = (pack >>  8u) & 0xFFu;
        unsigned i2 = (pack >> 16u) & 0xFFu;
        unsigned i3 = (pack >> 24u) & 0xFFu;

        float sum = vq_dot4_lut(xb +  0u, sm_lut + i0 * 4u)
                  + vq_dot4_lut(xb +  4u, sm_lut + i1 * 4u)
                  + vq_dot4_lut(xb +  8u, sm_lut + i2 * 4u)
                  + vq_dot4_lut(xb + 12u, sm_lut + i3 * 4u);
        acc += sum * sc;
    }

    __attribute__((shared)) static float red[16][9];
    red[r_local][c_lane] = acc;
    vq_sync();

    if (c_lane == 0u && row < M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        float *z_dst = is_up ? z_u : z_g;
        z_dst[(U64)slot_idx * M + row] = total;
    }
}

// Stage 3: Fused H_384(z_g, z_u) * SV -> SwiGLU(softcap) -> H_384(SU_down * h)
// Grid: (N_FF/384 = 3, top_k, B), Block: 256
KERNEL void vq4d_moe_swiglu_fwht_f32(
    const float *z_g, const float *z_u, const Byte *signs_buf,
    const unsigned *router_ids, float *h_rot,
    unsigned N_FF, unsigned top_k, unsigned B, float gate_cap, float up_cap
) {
    const unsigned blk_idx  = block();
    const unsigned k_slot   = vq_block_y();
    const unsigned b        = vq_block_z();
    if (b >= B || k_slot >= top_k) return;

    const unsigned N = 384u;
    const unsigned base_col = blk_idx * N;
    const unsigned slot_idx = b * top_k + k_slot;
    const unsigned eid      = router_ids[slot_idx];
    const unsigned t        = tid();

    const Byte *sv_g = signs_buf + (U64)eid * 1296ull + 288ull;
    const Byte *sv_u = signs_buf + (U64)eid * 1296ull + 720ull;
    const Byte *su_d = signs_buf + (U64)eid * 1296ull + 864ull;

    __attribute__((shared)) static float sm[384];
    __attribute__((shared)) static float sm_out[384];
    __attribute__((shared)) static float sm_g[384];

    const float *zg_r = z_g + (U64)slot_idx * N_FF + base_col;
    for (unsigned i = t; i < N; i += 256u) sm[i] = zg_r[i];
    vq_sync();
    vq_fwht_radix12_sm(sm, sm_out, N, t);
    for (unsigned i = t; i < N; i += 256u) sm_g[i] = sm_out[i] * vq_sign_bit(sv_g, base_col + i);
    vq_sync();

    const float *zu_r = z_u + (U64)slot_idx * N_FF + base_col;
    for (unsigned i = t; i < N; i += 256u) sm[i] = zu_r[i];
    vq_sync();
    vq_fwht_radix12_sm(sm, sm_out, N, t);

    for (unsigned i = t; i < N; i += 256u) {
        float h = activate(sm_g[i], sm_out[i] * vq_sign_bit(sv_u, base_col + i), gate_cap, up_cap);
        sm[i] = h * vq_sign_bit(su_d, base_col + i);
    }
    vq_sync();

    vq_fwht_radix12_sm(sm, sm_out, N, t);
    float *dst_h = h_rot + (U64)slot_idx * N_FF + base_col;
    for (unsigned i = t; i < N; i += 256u) dst_h[i] = sm_out[i];
}

// Stage 4: Down VQ4D-u8 AoSoA16 GEMV (2 KB shared LUT)
// Grid: (D/16, top_k, B), Block: 128
KERNEL void vq4d_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned short *s_d,
    const unsigned short *lut_in, const unsigned *router_ids,
    const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static unsigned short sm_lut[1024];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) sm_lut[i * 128u + t] = lut_in[i * 128u + t];
    vq_sync();

    const unsigned tr     = block();
    const unsigned k_slot = vq_block_y();
    const unsigned b      = vq_block_z();
    if (b >= B || k_slot >= top_k) return;

    const unsigned r_local  = t & 15u;
    const unsigned c_lane   = t >> 4u;
    const unsigned row      = tr * 16u + r_local;
    const unsigned slot_idx = b * top_k + k_slot;
    const unsigned eid      = router_ids[slot_idx];

    const unsigned n_tiles = M >> 4u;
    const unsigned k16     = K >> 4u;
    const unsigned k128    = K >> 7u;

    const U64 tile_idx = (U64)eid * n_tiles + tr;
    const unsigned *w_tile       = w_d + tile_idx * k16 * 16ull;
    const unsigned short *s_tile = s_d + tile_idx * k128 * 16ull;
    const float *x_row           = h_rot + (U64)slot_idx * K;

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const float *xb      = x_row + w_idx * 16u;

        unsigned i0 = (pack       ) & 0xFFu;
        unsigned i1 = (pack >>  8u) & 0xFFu;
        unsigned i2 = (pack >> 16u) & 0xFFu;
        unsigned i3 = (pack >> 24u) & 0xFFu;

        float sum = vq_dot4_lut(xb +  0u, sm_lut + i0 * 4u)
                  + vq_dot4_lut(xb +  4u, sm_lut + i1 * 4u)
                  + vq_dot4_lut(xb +  8u, sm_lut + i2 * 4u)
                  + vq_dot4_lut(xb + 12u, sm_lut + i3 * 4u);
        acc += sum * sc;
    }

    __attribute__((shared)) static float red[16][9];
    red[r_local][c_lane] = acc;
    vq_sync();

    if (c_lane == 0u && row < M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        z_d[(U64)slot_idx * M + row] = total;
    }
}

// Stage 5: Output FWHT-768 * SV_down + Weighted Reduce -> moe_out
// Grid: (D/768 = 3, B, 1), Block: 256
KERNEL void vq4d_moe_fwht_out_reduce_f32(
    const float *z_d, const Byte *signs_buf,
    const unsigned *router_ids, const float *router_w,
    float *moe_out, unsigned D, unsigned top_k, unsigned B
) {
    const unsigned blk_idx = block();
    const unsigned b       = vq_block_y();
    if (b >= B) return;

    const unsigned N = 768u;
    const unsigned base_col = blk_idx * N;
    const unsigned t        = tid();

    __attribute__((shared)) static float sm[768];
    __attribute__((shared)) static float sm_out[768];
    __attribute__((shared)) static float acc[768];

    for (unsigned i = t; i < N; i += 256u) acc[i] = 0.0f;
    vq_sync();

    for (unsigned k = 0u; k < top_k; ++k) {
        const unsigned slot_idx = b * top_k + k;
        const unsigned eid      = router_ids[slot_idx];
        const float rw          = router_w[slot_idx];
        const Byte *sv_d        = signs_buf + (U64)eid * 1296ull + 1008ull;
        const float *zd_r       = z_d + (U64)slot_idx * D + base_col;

        for (unsigned i = t; i < N; i += 256u) sm[i] = zd_r[i];
        vq_sync();
        vq_fwht_radix12_sm(sm, sm_out, N, t);
        for (unsigned i = t; i < N; i += 256u) {
            acc[i] += sm_out[i] * vq_sign_bit(sv_d, base_col + i) * rw;
        }
        vq_sync();
    }

    float *dst = moe_out + (U64)b * D + base_col;
    for (unsigned i = t; i < N; i += 256u) dst[i] = acc[i];
}
