// =============================================================================
// vq4d.cuh — High-throughput CUDA SM 8.9 / SM 12.0 VQ4D/VQ8D AoSoA16 + FWHT
// Uses 128-bit float4 shared LUT (0 f16->f32 conversions in hot loop),
// 128-bit float4 activation loads, and warp shfl.sync.bfly.b32 reduction.
// Zero external headers; compiles with Clang (--cuda-device-only -nocudainc).
// =============================================================================
#pragma once

typedef float vq_f4 __attribute__((ext_vector_type(4)));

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
DEVICE float vq_shfl_xor(float v, unsigned lane_mask) {
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane_mask));
    return r;
}
DEVICE float vq_sign_bit(const Byte *bits, unsigned idx) {
    return ((bits[idx >> 3u] >> (7u - (idx & 7u))) & 1u) ? 1.0f : -1.0f;
}
DEVICE float vq_dot4(vq_f4 a, vq_f4 b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
DEVICE vq_f4 vq_load_f16x4(const unsigned short *p) {
    vq_f4 v = { vq_f16_to_f32(p[0]), vq_f16_to_f32(p[1]), vq_f16_to_f32(p[2]), vq_f16_to_f32(p[3]) };
    return v;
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
    for (unsigned s = 1u; s < sub; s <<= 1u) {
        const unsigned half_N = N >> 1u;
        for (unsigned pair = t; pair < half_N; pair += 256u) {
            const unsigned grp = pair / s;
            const unsigned off = pair - grp * s;
            const unsigned i0  = grp * (s << 1u) + off;
            const unsigned i1  = i0 + s;
            const float a = sm[i0];
            const float b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        vq_sync();
    }
    const float inv_sub = (sub == 64u) ? 0.125f : 0.176776695f;
    const float inv12   = 0.288675135f * inv_sub;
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

// Stage 1: Input FWHT-768 with per-expert SU signs (gate & up)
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

// Stage 2 (Mode 0): VQ4D-u8 Gate + Up (float4[256] = 4 KB SRAM, warp-shfl reduce)
KERNEL void vq4d_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned short *s_u,
    const unsigned short *lut_in,
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[256];
    const unsigned t = tid();
    sm_lut[t]        = vq_load_f16x4(lut_in + t * 4u);
    sm_lut[t + 128u] = vq_load_f16x4(lut_in + (t + 128u) * 4u);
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
    const vq_f4 *x4              = (const vq_f4 *)((is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float sum = vq_dot4(x4[xb + 0u], sm_lut[(pack       ) & 0xFFu])
                  + vq_dot4(x4[xb + 1u], sm_lut[(pack >>  8u) & 0xFFu])
                  + vq_dot4(x4[xb + 2u], sm_lut[(pack >> 16u) & 0xFFu])
                  + vq_dot4(x4[xb + 3u], sm_lut[(pack >> 24u) & 0xFFu]);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        (is_up ? z_u : z_g)[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Stage 3: Fused H_384(z_g, z_u) * SV -> SwiGLU(softcap) -> H_384(SU_down * h)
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

// Stage 4 (Mode 0): VQ4D-u8 Down (float4[256] = 4 KB SRAM, warp-shfl reduce)
KERNEL void vq4d_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned short *s_d,
    const unsigned short *lut_in, const unsigned *router_ids,
    const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[256];
    const unsigned t = tid();
    sm_lut[t]        = vq_load_f16x4(lut_in + t * 4u);
    sm_lut[t + 128u] = vq_load_f16x4(lut_in + (t + 128u) * 4u);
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
    const vq_f4 *x4              = (const vq_f4 *)(h_rot + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float sum = vq_dot4(x4[xb + 0u], sm_lut[(pack       ) & 0xFFu])
                  + vq_dot4(x4[xb + 1u], sm_lut[(pack >>  8u) & 0xFFu])
                  + vq_dot4(x4[xb + 2u], sm_lut[(pack >> 16u) & 0xFFu])
                  + vq_dot4(x4[xb + 3u], sm_lut[(pack >> 24u) & 0xFFu]);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        z_d[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Stage 5: Output FWHT-768 + Weighted Reduce -> moe_out
KERNEL void vq4d_moe_fwht_out_reduce_f32(
    const float *z_d, const Byte *signs_buf,
    const unsigned *router_ids, const float *router_w, float *moe_out,
    unsigned D, unsigned top_k, unsigned B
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

// ============================================================================
// Lattice v0.2 Hybrid Codebook Kernels (float4 SRAM LUT + warp-shfl reduce)
// ============================================================================

// Mode 1: VQ4D-9b-sgn Gate + Up (float4[256] = 4 KB SRAM, 2.375 bpw)
KERNEL void vq4d9b_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned *h_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned *h_u, const unsigned short *s_u,
    const unsigned short *lut_in,
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[256];
    const unsigned t = tid();
    sm_lut[t]        = vq_load_f16x4(lut_in + t * 4u);
    sm_lut[t + 128u] = vq_load_f16x4(lut_in + (t + 128u) * 4u);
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
    const unsigned *h_tile       = (is_up ? h_u : h_g) + tile_idx * k128 * 16ull;
    const unsigned short *s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)((is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned sgn   = h_tile[blk * 16u + r_local] >> (c_lane * 4u);
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float d0 = vq_dot4(x4[xb + 0u], sm_lut[(pack       ) & 0xFFu]);
        float d1 = vq_dot4(x4[xb + 1u], sm_lut[(pack >>  8u) & 0xFFu]);
        float d2 = vq_dot4(x4[xb + 2u], sm_lut[(pack >> 16u) & 0xFFu]);
        float d3 = vq_dot4(x4[xb + 3u], sm_lut[(pack >> 24u) & 0xFFu]);
        float sum = ((sgn & 1u) ? -d0 : d0) + ((sgn & 2u) ? -d1 : d1)
                  + ((sgn & 4u) ? -d2 : d2) + ((sgn & 8u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        (is_up ? z_u : z_g)[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 1: VQ4D-9b-sgn Down
KERNEL void vq4d9b_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned *h_d, const unsigned short *s_d,
    const unsigned short *lut_in,
    const unsigned *router_ids, const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[256];
    const unsigned t = tid();
    sm_lut[t]        = vq_load_f16x4(lut_in + t * 4u);
    sm_lut[t + 128u] = vq_load_f16x4(lut_in + (t + 128u) * 4u);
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
    const unsigned *h_tile       = h_d + tile_idx * k128 * 16ull;
    const unsigned short *s_tile = s_d + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)(h_rot + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned sgn   = h_tile[blk * 16u + r_local] >> (c_lane * 4u);
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float d0 = vq_dot4(x4[xb + 0u], sm_lut[(pack       ) & 0xFFu]);
        float d1 = vq_dot4(x4[xb + 1u], sm_lut[(pack >>  8u) & 0xFFu]);
        float d2 = vq_dot4(x4[xb + 2u], sm_lut[(pack >> 16u) & 0xFFu]);
        float d3 = vq_dot4(x4[xb + 3u], sm_lut[(pack >> 24u) & 0xFFu]);
        float sum = ((sgn & 1u) ? -d0 : d0) + ((sgn & 2u) ? -d1 : d1)
                  + ((sgn & 4u) ? -d2 : d2) + ((sgn & 8u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        z_d[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 2: VQ4D-10b-sgn Gate + Up (float4[512] = 8 KB SRAM, 2.625 bpw)
KERNEL void vq4d10b_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned *h_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned *h_u, const unsigned short *s_u,
    const unsigned short *lut_in,
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[512];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 4u; ++i) sm_lut[i * 128u + t] = vq_load_f16x4(lut_in + (i * 128u + t) * 4u);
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
    const unsigned *h_tile       = (is_up ? h_u : h_g) + tile_idx * (k128 * 2u) * 16ull;
    const unsigned short *s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)((is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned hi32  = h_tile[(blk * 2u + (c_lane >> 2u)) * 16u + r_local];
        const unsigned hi    = (hi32 >> ((c_lane & 3u) * 8u)) & 0xFFu;
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float d0 = vq_dot4(x4[xb + 0u], sm_lut[((pack       ) & 0xFFu) | ((hi & 0x01u) << 8u)]);
        float d1 = vq_dot4(x4[xb + 1u], sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x04u) << 6u)]);
        float d2 = vq_dot4(x4[xb + 2u], sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x10u) << 4u)]);
        float d3 = vq_dot4(x4[xb + 3u], sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x40u) << 2u)]);
        float sum = ((hi & 0x02u) ? -d0 : d0) + ((hi & 0x08u) ? -d1 : d1)
                  + ((hi & 0x20u) ? -d2 : d2) + ((hi & 0x80u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        (is_up ? z_u : z_g)[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 2: VQ4D-10b-sgn Down
KERNEL void vq4d10b_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned *h_d, const unsigned short *s_d,
    const unsigned short *lut_in,
    const unsigned *router_ids, const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[512];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 4u; ++i) sm_lut[i * 128u + t] = vq_load_f16x4(lut_in + (i * 128u + t) * 4u);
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
    const unsigned *h_tile       = h_d + tile_idx * (k128 * 2u) * 16ull;
    const unsigned short *s_tile = s_d + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)(h_rot + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned hi32  = h_tile[(blk * 2u + (c_lane >> 2u)) * 16u + r_local];
        const unsigned hi    = (hi32 >> ((c_lane & 3u) * 8u)) & 0xFFu;
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float d0 = vq_dot4(x4[xb + 0u], sm_lut[((pack       ) & 0xFFu) | ((hi & 0x01u) << 8u)]);
        float d1 = vq_dot4(x4[xb + 1u], sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x04u) << 6u)]);
        float d2 = vq_dot4(x4[xb + 2u], sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x10u) << 4u)]);
        float d3 = vq_dot4(x4[xb + 3u], sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x40u) << 2u)]);
        float sum = ((hi & 0x02u) ? -d0 : d0) + ((hi & 0x08u) ? -d1 : d1)
                  + ((hi & 0x20u) ? -d2 : d2) + ((hi & 0x80u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        z_d[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 3: VQ8D-u8 Gate + Up (float4[512] = 8 KB SRAM, 1.125 bpw, Block: 64)
KERNEL void vq8du8_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned short *s_u,
    const unsigned short *lut_in,
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[512];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) sm_lut[i * 64u + t] = vq_load_f16x4(lut_in + (i * 64u + t) * 4u);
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
    const unsigned k32     = K >> 5u;
    const unsigned k128    = K >> 7u;

    const U64 tile_idx = (U64)eid * n_tiles + tr;
    const unsigned *w_tile       = (is_up ? w_u : w_g) + tile_idx * k32 * 16ull;
    const unsigned short *s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)((is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 4u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 8u;

        unsigned i0 = ((pack       ) & 0xFFu) * 2u;
        unsigned i1 = ((pack >>  8u) & 0xFFu) * 2u;
        unsigned i2 = ((pack >> 16u) & 0xFFu) * 2u;
        unsigned i3 = ((pack >> 24u) & 0xFFu) * 2u;
        float sum = vq_dot4(x4[xb + 0u], sm_lut[i0]) + vq_dot4(x4[xb + 1u], sm_lut[i0 + 1u])
                  + vq_dot4(x4[xb + 2u], sm_lut[i1]) + vq_dot4(x4[xb + 3u], sm_lut[i1 + 1u])
                  + vq_dot4(x4[xb + 4u], sm_lut[i2]) + vq_dot4(x4[xb + 5u], sm_lut[i2 + 1u])
                  + vq_dot4(x4[xb + 6u], sm_lut[i3]) + vq_dot4(x4[xb + 7u], sm_lut[i3 + 1u]);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][2];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        (is_up ? z_u : z_g)[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1];
    }
}

// Mode 3: VQ8D-u8 Down (float4[512] = 8 KB SRAM, Block: 64)
KERNEL void vq8du8_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned short *s_d,
    const unsigned short *lut_in,
    const unsigned *router_ids, const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[512];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) sm_lut[i * 64u + t] = vq_load_f16x4(lut_in + (i * 64u + t) * 4u);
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
    const unsigned k32     = K >> 5u;
    const unsigned k128    = K >> 7u;

    const U64 tile_idx = (U64)eid * n_tiles + tr;
    const unsigned *w_tile       = w_d + tile_idx * k32 * 16ull;
    const unsigned short *s_tile = s_d + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)(h_rot + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 4u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 8u;

        unsigned i0 = ((pack       ) & 0xFFu) * 2u;
        unsigned i1 = ((pack >>  8u) & 0xFFu) * 2u;
        unsigned i2 = ((pack >> 16u) & 0xFFu) * 2u;
        unsigned i3 = ((pack >> 24u) & 0xFFu) * 2u;
        float sum = vq_dot4(x4[xb + 0u], sm_lut[i0]) + vq_dot4(x4[xb + 1u], sm_lut[i0 + 1u])
                  + vq_dot4(x4[xb + 2u], sm_lut[i1]) + vq_dot4(x4[xb + 3u], sm_lut[i1 + 1u])
                  + vq_dot4(x4[xb + 4u], sm_lut[i2]) + vq_dot4(x4[xb + 5u], sm_lut[i2 + 1u])
                  + vq_dot4(x4[xb + 6u], sm_lut[i3]) + vq_dot4(x4[xb + 7u], sm_lut[i3 + 1u]);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][2];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        z_d[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1];
    }
}

// Mode 4: VQ8D-11b-sgn Gate + Up (float4[2048] = 32 KB SRAM, 1.500 bpw, Block: 64)
KERNEL void vq8d11b_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned *h_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned *h_u, const unsigned short *s_u,
    const unsigned short *lut_in, // [8192] f16 = 1024 * 8 f16 -> 2048 float4 (32 KB)
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[2048];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 32u; ++i) sm_lut[i * 64u + t] = vq_load_f16x4(lut_in + (i * 64u + t) * 4u);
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
    const unsigned k32     = K >> 5u;
    const unsigned k128    = K >> 7u;

    const U64 tile_idx = (U64)eid * n_tiles + tr;
    const unsigned *w_tile       = (is_up ? w_u : w_g) + tile_idx * k32 * 16ull;
    const unsigned *h_tile       = (is_up ? h_u : h_g) + tile_idx * (k128 * 2u) * 16ull;
    const unsigned short *s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)((is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 4u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned hi32  = h_tile[(blk * 2u + (c_lane >> 1u)) * 16u + r_local];
        const unsigned hi    = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 8u;

        unsigned i0 = (((pack       ) & 0xFFu) | ((hi & 0x0003u) << 8u)) * 2u;
        unsigned i1 = (((pack >>  8u) & 0xFFu) | ((hi & 0x0030u) << 4u)) * 2u;
        unsigned i2 = (((pack >> 16u) & 0xFFu) | ((hi & 0x0300u)      )) * 2u;
        unsigned i3 = (((pack >> 24u) & 0xFFu) | ((hi & 0x3000u) >> 4u)) * 2u;
        float d0 = vq_dot4(x4[xb + 0u], sm_lut[i0]) + vq_dot4(x4[xb + 1u], sm_lut[i0 + 1u]);
        float d1 = vq_dot4(x4[xb + 2u], sm_lut[i1]) + vq_dot4(x4[xb + 3u], sm_lut[i1 + 1u]);
        float d2 = vq_dot4(x4[xb + 4u], sm_lut[i2]) + vq_dot4(x4[xb + 5u], sm_lut[i2 + 1u]);
        float d3 = vq_dot4(x4[xb + 6u], sm_lut[i3]) + vq_dot4(x4[xb + 7u], sm_lut[i3 + 1u]);
        float sum = ((hi & 0x0004u) ? -d0 : d0) + ((hi & 0x0040u) ? -d1 : d1)
                  + ((hi & 0x0400u) ? -d2 : d2) + ((hi & 0x4000u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][2];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        (is_up ? z_u : z_g)[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1];
    }
}

// Mode 4: VQ8D-11b-sgn Down (float4[2048] = 32 KB SRAM, Block: 64)
KERNEL void vq8d11b_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned *h_d, const unsigned short *s_d,
    const unsigned short *lut_in,
    const unsigned *router_ids, const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[2048];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 32u; ++i) sm_lut[i * 64u + t] = vq_load_f16x4(lut_in + (i * 64u + t) * 4u);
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
    const unsigned k32     = K >> 5u;
    const unsigned k128    = K >> 7u;

    const U64 tile_idx = (U64)eid * n_tiles + tr;
    const unsigned *w_tile       = w_d + tile_idx * k32 * 16ull;
    const unsigned *h_tile       = h_d + tile_idx * (k128 * 2u) * 16ull;
    const unsigned short *s_tile = s_d + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)(h_rot + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 4u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned hi32  = h_tile[(blk * 2u + (c_lane >> 1u)) * 16u + r_local];
        const unsigned hi    = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 8u;

        unsigned i0 = (((pack       ) & 0xFFu) | ((hi & 0x0003u) << 8u)) * 2u;
        unsigned i1 = (((pack >>  8u) & 0xFFu) | ((hi & 0x0030u) << 4u)) * 2u;
        unsigned i2 = (((pack >> 16u) & 0xFFu) | ((hi & 0x0300u)      )) * 2u;
        unsigned i3 = (((pack >> 24u) & 0xFFu) | ((hi & 0x3000u) >> 4u)) * 2u;
        float d0 = vq_dot4(x4[xb + 0u], sm_lut[i0]) + vq_dot4(x4[xb + 1u], sm_lut[i0 + 1u]);
        float d1 = vq_dot4(x4[xb + 2u], sm_lut[i1]) + vq_dot4(x4[xb + 3u], sm_lut[i1 + 1u]);
        float d2 = vq_dot4(x4[xb + 4u], sm_lut[i2]) + vq_dot4(x4[xb + 5u], sm_lut[i2 + 1u]);
        float d3 = vq_dot4(x4[xb + 6u], sm_lut[i3]) + vq_dot4(x4[xb + 7u], sm_lut[i3 + 1u]);
        float sum = ((hi & 0x0004u) ? -d0 : d0) + ((hi & 0x0040u) ? -d1 : d1)
                  + ((hi & 0x0400u) ? -d2 : d2) + ((hi & 0x4000u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][2];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        z_d[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1];
    }
}

// Mode 5: VQ4D-12b-sgn Gate + Up (float4[2048] = 32 KB SRAM, 3.125 bpw, ~16.1 dB SQNR)
KERNEL void vq4d12b_moe_gemv_gu_top8_f32(
    const unsigned *w_g, const unsigned *h_g, const unsigned short *s_g,
    const unsigned *w_u, const unsigned *h_u, const unsigned short *s_u,
    const unsigned short *lut_in, // [8192] f16 = 2048 * 4 f16 -> 2048 float4 (32 KB)
    const unsigned *router_ids,
    const float *x_rot_g, const float *x_rot_u,
    float *z_g, float *z_u,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[2048];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 16u; ++i) sm_lut[i * 128u + t] = vq_load_f16x4(lut_in + (i * 128u + t) * 4u);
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
    const unsigned *h_tile       = (is_up ? h_u : h_g) + tile_idx * (k128 * 4u) * 16ull;
    const unsigned short *s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)((is_up ? x_rot_u : x_rot_g) + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned hi32  = h_tile[(blk * 4u + (c_lane >> 1u)) * 16u + r_local];
        const unsigned hi    = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float d0 = vq_dot4(x4[xb + 0u], sm_lut[((pack       ) & 0xFFu) | ((hi & 0x0007u) << 8u)]);
        float d1 = vq_dot4(x4[xb + 1u], sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x0070u) << 4u)]);
        float d2 = vq_dot4(x4[xb + 2u], sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x0700u)      )]);
        float d3 = vq_dot4(x4[xb + 3u], sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x7000u) >> 4u)]);
        float sum = ((hi & 0x0008u) ? -d0 : d0) + ((hi & 0x0080u) ? -d1 : d1)
                  + ((hi & 0x0800u) ? -d2 : d2) + ((hi & 0x8000u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        (is_up ? z_u : z_g)[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 5: VQ4D-12b-sgn Down (float4[2048] = 32 KB SRAM, 3.125 bpw)
KERNEL void vq4d12b_moe_gemv_dn_top8_f32(
    const unsigned *w_d, const unsigned *h_d, const unsigned short *s_d,
    const unsigned short *lut_in,
    const unsigned *router_ids, const float *h_rot, float *z_d,
    unsigned M, unsigned K, unsigned top_k, unsigned B
) {
    __attribute__((shared)) static vq_f4 sm_lut[2048];
    const unsigned t = tid();
    #pragma unroll
    for (unsigned i = 0u; i < 16u; ++i) sm_lut[i * 128u + t] = vq_load_f16x4(lut_in + (i * 128u + t) * 4u);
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
    const unsigned *h_tile       = h_d + tile_idx * (k128 * 4u) * 16ull;
    const unsigned short *s_tile = s_d + tile_idx * k128 * 16ull;
    const vq_f4 *x4              = (const vq_f4 *)(h_rot + (U64)slot_idx * K);

    float acc = 0.0f;
    for (unsigned blk = 0u; blk < k128; ++blk) {
        const unsigned w_idx = blk * 8u + c_lane;
        const unsigned pack  = w_tile[w_idx * 16u + r_local];
        const unsigned hi32  = h_tile[(blk * 4u + (c_lane >> 1u)) * 16u + r_local];
        const unsigned hi    = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const float sc       = vq_f16_to_f32(s_tile[blk * 16u + r_local]);
        const unsigned xb    = w_idx * 4u;

        float d0 = vq_dot4(x4[xb + 0u], sm_lut[((pack       ) & 0xFFu) | ((hi & 0x0007u) << 8u)]);
        float d1 = vq_dot4(x4[xb + 1u], sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x0070u) << 4u)]);
        float d2 = vq_dot4(x4[xb + 2u], sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x0700u)      )]);
        float d3 = vq_dot4(x4[xb + 3u], sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x7000u) >> 4u)]);
        float sum = ((hi & 0x0008u) ? -d0 : d0) + ((hi & 0x0080u) ? -d1 : d1)
                  + ((hi & 0x0800u) ? -d2 : d2) + ((hi & 0x8000u) ? -d3 : d3);
        acc += sum * sc;
    }

    acc += vq_shfl_xor(acc, 16u);
    __attribute__((shared)) static float red[16][4];
    if ((c_lane & 1u) == 0u) red[r_local][c_lane >> 1u] = acc;
    vq_sync();
    if (c_lane == 0u && row < M) {
        z_d[(U64)slot_idx * M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}
