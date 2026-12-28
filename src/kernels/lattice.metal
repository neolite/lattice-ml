#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Inkling 2 Mini — Core Metal Kernels (M1 Pro Unified Memory)
//   - All reductions use 32-thread simdgroup intrinsics (simd_sum / simd_max)
//   - Zero threadgroup_barrier inside GEMV inner loops
// ============================================================================

// Branchless E2M1 x 2 decode (returns 2 * E2M1 in float, zero LUT traffic)
inline float decode_e2m1_x2(uint c) {
    uint mag = c & 7u;
    uint i2 = select((2u + (mag & 1u)) << ((mag >> 1) - 1u), mag, mag < 4u);
    return as_type<float>(as_type<uint>(float(i2)) | ((c & 8u) << 28));
}

// Branchless UE4M3 * 0.5 decode (folds the 0.5 factor from decode_e2m1_x2!)
inline float decode_ue4m3_half(uchar raw) {
    uint x = uint(raw) & 0x7Fu;
    uint e = (x >> 3) & 0xFu;
    uint m = x & 0x7u;
    float sub = float(m) * (1.0f / 1024.0f); // (m / 8) * 2^-7
    float norm = as_type<float>(((e + 119u) << 23) | (m << 20)); // (1 + m/8) * 2^(e - 8)
    float val = select(norm, sub, e == 0u);
    return select(val, 0.0f, x == 0x7Fu);
}

// ============================================================================
struct GemvParams {
    uint M;
    uint K;
};
// ============================================================================
struct RmsNormParams {
    uint N;
    float eps;
    uint has_weight; // 1 = multiply by weight, 0 = no gamma
    uint in_stride;  // stride in floats between input rows (usually N, or 3*D for QKV mix)
};

kernel void rmsnorm_f32(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant RmsNormParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    threadgroup float smem[32];
    device const float* xr = x + size_t(tgid.y) * size_t(p.in_stride);
    device float* orow = out + size_t(tgid.y) * size_t(p.N);
    float ss = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_simds = tg_size >> 5;
    float total_ss = (tid < n_simds) ? smem[tid] : 0.0f;
    if (simd_id == 0u) {
        total_ss = simd_sum(total_ss);
        if (lane == 0u) smem[0] = rsqrt(total_ss / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem[0];
    for (uint i = tid; i < p.N; i += tg_size) {
        float v = xr[i] * inv;
        orow[i] = p.has_weight ? (v * weight[i]) : v;
    }
}

// Update the residual and normalize it in one dispatch. Each lane rereads
// only its own channels. Match rmsnorm_f32's reduction order for parity.
kernel void residual_rmsnorm_f32(
    device float* x            [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant RmsNormParams& p  [[buffer(3)]],
    device const float* delta  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    threadgroup float smem[32];
    device float* xr = x + size_t(tgid.y) * p.N;
    device const float* dr = delta + size_t(tgid.y) * p.N;
    device float* orow = out + size_t(tgid.y) * size_t(p.N);
    float ss = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) {
        float v = xr[i] + dr[i];
        xr[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_simds = tg_size >> 5;
    float total_ss = (tid < n_simds) ? smem[tid] : 0.0f;
    if (simd_id == 0u) {
        total_ss = simd_sum(total_ss);
        if (lane == 0u) smem[0] = rsqrt(total_ss / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem[0];
    for (uint i = tid; i < p.N; i += tg_size) {
        float v = xr[i] * inv;
        orow[i] = v * weight[i];
    }
}

// ============================================================================
// 5. Inkling 2 Softcapped SwiGLU (exact formula from ref/expert_tile.cuh:172):
//      (cg * tanh(g / cg)) * sigmoid(g) * (cu * tanh(u / cu))
//    NOTE: sigmoid uses the UNCAPPED g!
// ============================================================================
struct SwiGluParams {
    uint N;
    float gate_softcap;
    float up_softcap;
};

kernel void swiglu_softcap_f32(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    float g = gate[gid];
    float u = up[gid];
    float sig_g = 1.0f / (1.0f + exp(-g));
    if (p.gate_softcap > 0.0f) {
        float cg = p.gate_softcap;
        float cu = p.up_softcap;
        out[gid] = (cg * tanh(g / cg) * sig_g) * (cu * tanh(u / cu));
    } else {
        out[gid] = (g * sig_g) * u;
    }
}

// ============================================================================
// 6. Attention Residuals Mix (exact ref/ops.cu:93-171):
//    Inputs: n_states pointers (packed in a contiguous [n_states, D] buffer
//            or via state_offsets[8]), queries[n_q, D], eps
//    Output: out[n_q, D]
//    Dispatch: grid=(n_q, 1, 1), threads=(256, 1, 1)
// ============================================================================
struct RouterParams {
    uint K;          // 2304
    uint top_k;      // 8
    float scale;     // 8.0
};

kernel void moe_route_top8_f32(
    device const float* W_router [[buffer(0)]], // [128, K]
    device const float* bias     [[buffer(1)]], // [128]
    device const float* x        [[buffer(2)]], // [B, K]
    device int* out_ids          [[buffer(3)]], // [B, 8]
    device float* out_weights    [[buffer(4)]], // [B, 8]
    constant RouterParams& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint e [[thread_index_in_threadgroup]],     // 0..127
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sb[128];
    threadgroup float sc_buf[128];
    threadgroup float sel_sc[16];
    threadgroup float sg_vals[4];
    threadgroup uint  sg_ids[4];

    uint b_idx = tgid.y;
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    device int* o_ids = out_ids + size_t(b_idx) * size_t(p.top_k);
    device float* o_w = out_weights + size_t(b_idx) * size_t(p.top_k);

    // 1. 100% coalesced float4 GEMV: 4 simdgroups x 32 experts = 128 experts
    for (uint ex = simd_id; ex < 128u; ex += 4u) {
        device const float* row = W_router + size_t(ex) * size_t(p.K);
        float acc = 0.0f;
        for (uint k = lane * 4u; k < p.K; k += 128u) {
            acc += dot(*reinterpret_cast<device const float4*>(row + k),
                       *reinterpret_cast<device const float4*>(xr + k));
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float sc = 1.0f / (1.0f + exp(-acc));
            sc_buf[ex] = sc;
            sb[ex] = sc + bias[ex];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. O(top_k) hardware simd_max Top-8 selection with exact lowest-index tie-breaking
    float my_b = sb[e];
    for (uint r = 0u; r < p.top_k; ++r) {
        float smax = simd_max(my_b);
        if (lane == 0u) sg_vals[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = max(max(sg_vals[0], sg_vals[1]), max(sg_vals[2], sg_vals[3]));

        uint cand = (my_b == gmax) ? e : 128u;
        uint smin = simd_min(cand);
        if (lane == 0u) sg_ids[simd_id] = smin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best_e = min(min(sg_ids[0], sg_ids[1]), min(sg_ids[2], sg_ids[3]));

        if (e == best_e) {
            my_b = -INFINITY;
            sel_sc[r] = sc_buf[e];
            o_ids[r] = int(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (e == 0u) {
        float sum = 0.0f;
        for (uint r = 0u; r < p.top_k; ++r) sum += sel_sc[r];
        float denom = sum + 1e-20f;
        for (uint r = 0u; r < p.top_k; ++r) o_w[r] = (sel_sc[r] / denom) * p.scale;
    }
}

// D3: Multi-TG Router Pass 1 (4 to 32 groups per row, 4 SIMD groups per group)
//     Preserves exact f32 dot-product reduction order of moe_route_top8_f32.
kernel void moe_route_gemv_f32(
    device const float* W_router [[buffer(0)]], // [128, K]
    device const float* bias     [[buffer(1)]], // [128]
    device const float* x        [[buffer(2)]], // [B, K]
    device float* scratch        [[buffer(3)]], // [B, 2, 128] (sc, sb)
    constant RouterParams& p     [[buffer(4)]],
    uint2 grid [[threadgroups_per_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_idx = tgid.y;
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    device float* sc_row = scratch + size_t(b_idx) * 256u;
    device float* sb_row = sc_row + 128u;

    uint count = 32u / grid.x;
    uint ex_base = (tgid.x * 4u + simd_id) * count;
    for (uint j = 0u; j < count; ++j) {
        uint ex = ex_base + j;
        device const float* row = W_router + size_t(ex) * size_t(p.K);
        float acc = 0.0f;
        for (uint k = lane * 4u; k < p.K; k += 128u) {
            acc += dot(*reinterpret_cast<device const float4*>(row + k),
                       *reinterpret_cast<device const float4*>(xr + k));
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float sc = 1.0f / (1.0f + exp(-acc));
            sc_row[ex] = sc;
            sb_row[ex] = sc + bias[ex];
        }
    }
}

// D3: Multi-TG Router Pass 2 (grid=(1, B, 1), threads=(128, 1, 1))
//     Exact O(top_k) hardware simd_max Top-8 selection with lowest-index tie-breaking.
kernel void moe_route_select_f32(
    device const float* scratch  [[buffer(0)]], // [B, 2, 128] (sc, sb)
    device int* out_ids          [[buffer(1)]], // [B, 8]
    device float* out_weights    [[buffer(2)]], // [B, 8]
    constant RouterParams& p     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint e [[thread_index_in_threadgroup]],     // 0..127
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sel_sc[16];
    threadgroup float sg_vals[4];
    threadgroup uint  sg_ids[4];

    uint b_idx = tgid.y;
    device const float* sc_row = scratch + size_t(b_idx) * 256u;
    device const float* sb_row = sc_row + 128u;
    device int* o_ids = out_ids + size_t(b_idx) * size_t(p.top_k);
    device float* o_w = out_weights + size_t(b_idx) * size_t(p.top_k);

    float my_sc = sc_row[e];
    float my_b  = sb_row[e];
    for (uint r = 0u; r < p.top_k; ++r) {
        float smax = simd_max(my_b);
        if (lane == 0u) sg_vals[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = max(max(sg_vals[0], sg_vals[1]), max(sg_vals[2], sg_vals[3]));

        uint cand = (my_b == gmax) ? e : 128u;
        uint smin = simd_min(cand);
        if (lane == 0u) sg_ids[simd_id] = smin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best_e = min(min(sg_ids[0], sg_ids[1]), min(sg_ids[2], sg_ids[3]));

        if (e == best_e) {
            my_b = -INFINITY;
            sel_sc[r] = my_sc;
            o_ids[r] = int(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (e == 0u) {
        float sum = 0.0f;
        for (uint r = 0u; r < p.top_k; ++r) sum += sel_sc[r];
        float denom = sum + 1e-20f;
        for (uint r = 0u; r < p.top_k; ++r) o_w[r] = (sel_sc[r] / denom) * p.scale;
    }
}

// ============================================================================
// 12. Fused 8-Expert MoE NVFP4 (Gate + Up + SwiGLU Softcap in ONE dispatch!)
//     Each expert blob: [gate(1152*1296) | up(1152*1296) | down(2304*648) | tail(16B: s_gate, s_up, s_down, 0)]
//     Dispatch: grid=(ceil(N_ff / 8), 8, 1), threads=(256, 1, 1) (8 simdgroups = 8 rows per TG)
//     grid.y = expert slot 0..7!
// ============================================================================
struct MoeFusedParams {
    uint D;          // 2304
    uint N_ff;       // 1152
    uint top_k;      // 8
    float gate_cap;  // 4.0
    float up_cap;    // 25.0
    uint64_t blob_bytes; // 4478992 for NVFP4, 8460288 for Q8_0
};

// ============================================================================
// qwen4exp router: softmax over ALL experts (256), top-8, renorm, x scale.
// Unlike Inkling's moe_route_top8_f32 (sigmoid + bias, 128 experts).
// One thread per expert; lowest-index tie-breaking as in the Inkling router.
// Dispatch: grid=(1, B, 1), threads=(256, 1, 1). K must be a multiple of 4.
// ============================================================================
struct RouterSoftmaxParams {
    uint K;
    uint n_expert;
    uint top_k;
    float scale;
};

kernel void moe_route_softmax_top8_f32(
    device const float* W_router    [[buffer(0)]], // [n_expert, K]
    device const float* x           [[buffer(1)]], // [B, K]
    device int* out_ids             [[buffer(2)]], // [B, top_k]
    device float* out_weights       [[buffer(3)]], // [B, top_k]
    constant RouterSoftmaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint e [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sc_buf[256];
    threadgroup float red[8];
    threadgroup float sel_sc[8];
    threadgroup float sg_vals[8];
    threadgroup uint  sg_ids[8];

    uint b_idx = tgid.y;
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    device int* o_ids = out_ids + size_t(b_idx) * size_t(p.top_k);
    device float* o_w = out_weights + size_t(b_idx) * size_t(p.top_k);

    // 1. logits: one expert per thread, float4 dot
    float acc = -INFINITY;
    if (e < p.n_expert) {
        acc = 0.0f;
        device const float* row = W_router + size_t(e) * size_t(p.K);
        for (uint k = 0u; k < p.K; k += 4u) {
            acc += dot(*reinterpret_cast<device const float4*>(row + k),
                       *reinterpret_cast<device const float4*>(xr + k));
        }
    }
    // softmax: max reduction
    float m = simd_max(acc);
    if (lane == 0u) red[simd_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = red[0];
    for (uint i = 1u; i < 8u; ++i) gmax = max(gmax, red[i]);
    float ex = (e < p.n_expert) ? exp(acc - gmax) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup); // red reuse: all reads done
    // softmax: sum reduction
    float ssum = simd_sum(ex);
    if (lane == 0u) red[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = red[0];
    for (uint i = 1u; i < 8u; ++i) gsum += red[i];
    float prob = ex / gsum;
    if (e < p.n_expert) sc_buf[e] = prob;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. O(top_k) hardware simd_max Top-8 selection, exact lowest-index ties
    float my_b = (e < p.n_expert) ? prob : -INFINITY;
    for (uint r = 0u; r < p.top_k; ++r) {
        float smax = simd_max(my_b);
        if (lane == 0u) sg_vals[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax2 = sg_vals[0];
        for (uint i = 1u; i < 8u; ++i) gmax2 = max(gmax2, sg_vals[i]);

        uint cand = (my_b == gmax2) ? e : 256u;
        uint smin = simd_min(cand);
        if (lane == 0u) sg_ids[simd_id] = smin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best_e = sg_ids[0];
        for (uint i = 1u; i < 8u; ++i) best_e = min(best_e, sg_ids[i]);

        if (e == best_e) {
            my_b = -INFINITY;
            sel_sc[r] = sc_buf[e];
            o_ids[r] = int(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. renorm selected probs (expert_weights_norm), x scale
    if (e == 0u) {
        float sum = 0.0f;
        for (uint r = 0u; r < p.top_k; ++r) sum += sel_sc[r];
        float denom = sum + 1e-20f;
        for (uint r = 0u; r < p.top_k; ++r) o_w[r] = (sel_sc[r] / denom) * p.scale;
    }
}

// Pass 1 of coalesced 2-pass router: 1 simdgroup per expert, float4 coalesced loads along K.
// Dispatch: grid=((n_expert + 3) / 4, B, 1), threads=(128, 1, 1).
kernel void moe_route_softmax_gemv_f32(
    device const float* W_router    [[buffer(0)]], // [n_expert, K]
    device const float* x           [[buffer(1)]], // [B, K]
    device float* logits_out        [[buffer(2)]], // [B, 256]
    constant RouterSoftmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint e = tgid.x * 4u + simd_id;
    uint b_idx = tgid.y;
    if (e >= p.n_expert) return;
    device const float* row = W_router + size_t(e) * size_t(p.K);
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lane * 4u; k < p.K; k += 128u) {
        acc += dot(*reinterpret_cast<device const float4*>(row + k),
                   *reinterpret_cast<device const float4*>(xr + k));
    }
    acc = simd_sum(acc);
    if (lane == 0u) logits_out[size_t(b_idx) * 256u + e] = acc;
}

// bf16 variant of pass 1: router weights stored as bf16 (2 B), expanded to
// f32 on load. W_router is ushort* over [n_expert, K] bf16 bit patterns.
// Dispatch: grid=((n_expert + 3) / 4, B, 1), threads=(128, 1, 1). K % 4 == 0.
kernel void moe_route_softmax_gemv_bf16(
    device const ushort* W_router   [[buffer(0)]], // [n_expert, K] bf16
    device const float* x            [[buffer(1)]], // [B, K]
    device float* logits_out         [[buffer(2)]], // [B, 256]
    constant RouterSoftmaxParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint e = tgid.x * 4u + simd_id;
    uint b_idx = tgid.y;
    if (e >= p.n_expert) return;
    device const ushort* w16 = W_router + size_t(e) * size_t(p.K);
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    float acc = 0.0f;
    for (uint k4 = lane; k4 < p.K / 4u; k4 += 32u) {
        // 4 bf16 = 8 B; lane-strided so warp reads are fully coalesced.
        uint2 pk = *reinterpret_cast<device const uint2*>(w16 + k4 * 4u);
        float4 w = float4(
            as_type<float>(pk.x << 16),
            as_type<float>(pk.x & 0xFFFF0000u),
            as_type<float>(pk.y << 16),
            as_type<float>(pk.y & 0xFFFF0000u));
        acc += dot(w, *reinterpret_cast<device const float4*>(xr + k4 * 4u));
    }
    acc = simd_sum(acc);
    if (lane == 0u) logits_out[size_t(b_idx) * 256u + e] = acc;
}

// Fused bf16 router + F32 shared expert gate GEMV (eliminates 40 1-TG dispatches/tok).
// Dispatch: grid=((n_expert + 1 + 3) / 4, B, 1), threads=(128, 1, 1). K % 4 == 0.
kernel void moe_route_softmax_gemv_bf16_shgate(
    device const ushort* W_router   [[buffer(0)]], // [n_expert, K] bf16
    device const float* x            [[buffer(1)]], // [B, K]
    device float* logits_out         [[buffer(2)]], // [B, 256]
    device const float* W_shgate     [[buffer(3)]], // [1, K] f32
    device float* shgate_out         [[buffer(4)]], // [B]
    constant RouterSoftmaxParams& p  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint e = tgid.x * 4u + simd_id;
    uint b_idx = tgid.y;
    if (e > p.n_expert) return;
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    if (e < p.n_expert) {
        device const ushort* w16 = W_router + size_t(e) * size_t(p.K);
        float acc = 0.0f;
        for (uint k4 = lane; k4 < p.K / 4u; k4 += 32u) {
            uint2 pk = *reinterpret_cast<device const uint2*>(w16 + k4 * 4u);
            float4 w = float4(
                as_type<float>(pk.x << 16),
                as_type<float>(pk.x & 0xFFFF0000u),
                as_type<float>(pk.y << 16),
                as_type<float>(pk.y & 0xFFFF0000u));
            acc += dot(w, *reinterpret_cast<device const float4*>(xr + k4 * 4u));
        }
        acc = simd_sum(acc);
        if (lane == 0u) logits_out[size_t(b_idx) * 256u + e] = acc;
    } else {
        float acc = 0.0f;
        for (uint k4 = lane; k4 < p.K / 4u; k4 += 32u) {
            float4 w = *reinterpret_cast<device const float4*>(W_shgate + k4 * 4u);
            acc += dot(w, *reinterpret_cast<device const float4*>(xr + k4 * 4u));
        }
        acc = simd_sum(acc);
        if (lane == 0u) shgate_out[b_idx] = acc;
    }
}

// Single-dispatch bf16 router (fallback for B > 128): one thread per expert.
// Dispatch: grid=(1, B, 1), threads=(256, 1, 1). K must be a multiple of 4.
kernel void moe_route_softmax_top8_bf16(
    device const ushort* W_router   [[buffer(0)]], // [n_expert, K] bf16
    device const float* x            [[buffer(1)]], // [B, K]
    device int* out_ids              [[buffer(2)]], // [B, top_k]
    device float* out_weights        [[buffer(3)]], // [B, top_k]
    constant RouterSoftmaxParams& p  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint e [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sc_buf[256];
    threadgroup float red[8];
    threadgroup float sel_sc[8];
    threadgroup float sg_vals[8];
    threadgroup uint  sg_ids[8];

    uint b_idx = tgid.y;
    device const float* xr = x + size_t(b_idx) * size_t(p.K);
    device int* o_ids = out_ids + size_t(b_idx) * size_t(p.top_k);
    device float* o_w = out_weights + size_t(b_idx) * size_t(p.top_k);

    // 1. logits: one expert per thread, bf16->f32 expand + float4 dot
    float acc = -INFINITY;
    if (e < p.n_expert) {
        acc = 0.0f;
        device const ushort* w16 = W_router + size_t(e) * size_t(p.K);
        for (uint k4 = 0u; k4 < p.K / 4u; ++k4) {
            uint2 pk = *reinterpret_cast<device const uint2*>(w16 + k4 * 4u);
            float4 w = float4(
                as_type<float>(pk.x << 16),
                as_type<float>(pk.x & 0xFFFF0000u),
                as_type<float>(pk.y << 16),
                as_type<float>(pk.y & 0xFFFF0000u));
            acc += dot(w, *reinterpret_cast<device const float4*>(xr + k4 * 4u));
        }
    }
    // softmax: max reduction
    float m = simd_max(acc);
    if (lane == 0u) red[simd_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = red[0];
    for (uint i = 1u; i < 8u; ++i) gmax = max(gmax, red[i]);
    float ex = (e < p.n_expert) ? exp(acc - gmax) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup); // red reuse: all reads done
    // softmax: sum reduction
    float ssum = simd_sum(ex);
    if (lane == 0u) red[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = red[0];
    for (uint i = 1u; i < 8u; ++i) gsum += red[i];
    float prob = ex / gsum;
    if (e < p.n_expert) sc_buf[e] = prob;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. O(top_k) hardware simd_max Top-8 selection, exact lowest-index ties
    float my_b = (e < p.n_expert) ? prob : -INFINITY;
    for (uint r = 0u; r < p.top_k; ++r) {
        float smax = simd_max(my_b);
        if (lane == 0u) sg_vals[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax2 = sg_vals[0];
        for (uint i = 1u; i < 8u; ++i) gmax2 = max(gmax2, sg_vals[i]);

        uint cand = (my_b == gmax2) ? e : 256u;
        uint smin = simd_min(cand);
        if (lane == 0u) sg_ids[simd_id] = smin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best_e = sg_ids[0];
        for (uint i = 1u; i < 8u; ++i) best_e = min(best_e, sg_ids[i]);

        if (e == best_e) {
            my_b = -INFINITY;
            sel_sc[r] = sc_buf[e];
            o_ids[r] = int(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. renorm selected probs (expert_weights_norm), x scale
    if (e == 0u) {
        float sum = 0.0f;
        for (uint r = 0u; r < p.top_k; ++r) sum += sel_sc[r];
        float denom = sum + 1e-20f;
        for (uint r = 0u; r < p.top_k; ++r) o_w[r] = (sel_sc[r] / denom) * p.scale;
    }
}

// Pass 2 of coalesced 2-pass router: softmax + Top-8 + renorm from precomputed logits.
// Dispatch: grid=(1, B, 1), threads=(256, 1, 1).
kernel void moe_route_softmax_select_f32(
    device const float* logits_in   [[buffer(0)]], // [B, 256]
    device int* out_ids             [[buffer(1)]], // [B, top_k]
    device float* out_weights       [[buffer(2)]], // [B, top_k]
    constant RouterSoftmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint e [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sc_buf[256];
    threadgroup float red[8];
    threadgroup float sel_sc[8];
    threadgroup float sg_vals[8];
    threadgroup uint  sg_ids[8];

    uint b_idx = tgid.y;
    device int* o_ids = out_ids + size_t(b_idx) * size_t(p.top_k);
    device float* o_w = out_weights + size_t(b_idx) * size_t(p.top_k);

    float acc = (e < p.n_expert) ? logits_in[size_t(b_idx) * 256u + e] : -INFINITY;

    float m = simd_max(acc);
    if (lane == 0u) red[simd_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = red[0];
    for (uint i = 1u; i < 8u; ++i) gmax = max(gmax, red[i]);
    float ex = (e < p.n_expert) ? exp(acc - gmax) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ssum = simd_sum(ex);
    if (lane == 0u) red[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = red[0];
    for (uint i = 1u; i < 8u; ++i) gsum += red[i];
    float prob = ex / gsum;
    if (e < p.n_expert) sc_buf[e] = prob;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_b = (e < p.n_expert) ? prob : -INFINITY;
    for (uint r = 0u; r < p.top_k; ++r) {
        float smax = simd_max(my_b);
        if (lane == 0u) sg_vals[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax2 = sg_vals[0];
        for (uint i = 1u; i < 8u; ++i) gmax2 = max(gmax2, sg_vals[i]);

        uint cand = (my_b == gmax2) ? e : 256u;
        uint smin = simd_min(cand);
        if (lane == 0u) sg_ids[simd_id] = smin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best_e = sg_ids[0];
        for (uint i = 1u; i < 8u; ++i) best_e = min(best_e, sg_ids[i]);

        if (e == best_e) {
            my_b = -INFINITY;
            sel_sc[r] = sc_buf[e];
            o_ids[r] = int(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (e == 0u) {
        float sum = 0.0f;
        for (uint r = 0u; r < p.top_k; ++r) sum += sel_sc[r];
        float denom = sum + 1e-20f;
        for (uint r = 0u; r < p.top_k; ++r) o_w[r] = (sel_sc[r] / denom) * p.scale;
    }
}

struct MoeLutParams {
    uint count;
    uint layer_off;
    uint _pad0;
    uint _pad1;
};

// Map logical expert ids -> physical cache slot ids via resident LUT on GPU.
// Dispatch: grid=((count+63)/64, 1, 1), threads=(64, 1, 1).
kernel void moe_route_map_lut_f32(
    device const int* ids        [[buffer(0)]],
    device const int* lut        [[buffer(1)]],
    device int* out_slots        [[buffer(2)]],
    constant MoeLutParams& p     [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.count) {
        out_slots[tid] = lut[p.layer_off + uint(ids[tid])];
    }
}

// ============================================================================
struct SoftcapParams {
    uint N;
    float cap;
};

kernel void logit_softcap_f32(
    device float* x             [[buffer(0)]],
    constant SoftcapParams& p   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    x[gid] = p.cap * tanh(x[gid] / p.cap);
}

// ============================================================================
// 17. DSpark Feature Mix (exact ref/dspark.cu:66-93)
//     mix[j, r] = rmsnorm(sum_{k=0..3} alpha[j, k] * tap[k, r], norm[j])
//     Dispatch: grid=(B, 4, 1), threads=(256, 1, 1)
//     j=0..2 -> out[j, r], j=3 -> fr[(pos0 + r) % 32]
// ============================================================================
struct VecAddParams {
    uint N;
    uint D;
    uint has_bias;
};

kernel void vec_add_f32(
    device const float* a    [[buffer(0)]],
    device const float* b    [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* dst        [[buffer(3)]],
    constant VecAddParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    float v = a[gid] + b[gid];
    if (p.has_bias) v += bias[gid % p.D];
    dst[gid] = v;
}

kernel void copy_f32(
    device const uint* src [[buffer(0)]],
    device uint* dst       [[buffer(1)]],
    constant uint& N       [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = src[gid];
}

// ============================================================================
// 21b. LoopCD-Hidden extrapolation (arXiv 2610.02185), batched:
//   e = f + omega * (f - r); then global RMS-match e to f: e *= rms(f)/rms(e).
// Grid = (B,1,1), 256 threads per group; one threadgroup per batch row.
// omega==0 callers never encode this command (bit-identical default).
// ============================================================================
struct GemmQ8Params {
    uint M;
    uint K;
    uint B;
};
// ============================================================================
struct MoeGroupMeta {
    uint n_unique;            // number of active tiles (<= 256)
    uint B;
    uint top_k;
    uint _pad;
    int  unique_id[256];      // expert/slot ID for tile u
    uint group_start[256];    // start index in pair_* (0..1023)
    uint group_count[256];    // token count in tile (1..8 or 1..16)
    uint pair_row[1024];      // token row r in 0..B-1
    float pair_w[1024];       // router weight for (r, slot)
    uint row_slot_pair[1024]; // [r * top_k + k] -> pair index p in 0..B*top_k-1
};

struct MoeGroupParams {
    uint B;
    uint top_k;
    uint tile_cap;            // max tokens per tile: 8 or 16
};

kernel void moe_group_batch_f32(
    device const int* expert_ids   [[buffer(0)]], // [B * top_k], values in 0..1023
    device const float* expert_w   [[buffer(1)]], // [B * top_k]
    device MoeGroupMeta* meta      [[buffer(2)]],
    constant MoeGroupParams& p     [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // 128-thread parallel histogram + SRAM tile build + parallel scatter (9 KiB SRAM, zero spill!)
    threadgroup atomic_uint slot_cnt[1024];
    threadgroup atomic_uint slot_cur[1024];
    threadgroup uint unique_slots[128];
    threadgroup uint unique_cnt[128];
    threadgroup atomic_uint tg_ne;

    uint total = p.B * p.top_k;
    for (uint i = tid; i < 1024u; i += 128u) {
        atomic_store_explicit(&slot_cnt[i], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&tg_ne, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Parallel O(1) histogram across all B*top_k pairs
    for (uint i = tid; i < total; i += 128u) {
        uint id = uint(expert_ids[i]);
        uint prev = atomic_fetch_add_explicit(&slot_cnt[id], 1u, memory_order_relaxed);
        if (prev == 0u) {
            uint pos = atomic_fetch_add_explicit(&tg_ne, 1u, memory_order_relaxed);
            unique_slots[pos] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_e = atomic_load_explicit(&tg_ne, memory_order_relaxed);
    if (tid < n_e) {
        unique_cnt[tid] = atomic_load_explicit(&slot_cnt[unique_slots[tid]], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Build tile headers in SRAM (n_e <= 128)
    if (tid == 0u) {
        uint cap = (p.tile_cap >= 16u) ? 16u : 8u;
        uint off = 0u;
        uint n_tiles = 0u;
        for (uint e = 0u; e < n_e; ++e) {
            uint id = unique_slots[e];
            uint rem = unique_cnt[e];
            atomic_store_explicit(&slot_cur[id], off, memory_order_relaxed);
            uint t_off = off;
            while (rem > 0u) {
                uint take = min(cap, rem);
                meta->unique_id[n_tiles] = int(id);
                meta->group_start[n_tiles] = t_off;
                meta->group_count[n_tiles] = take;
                n_tiles++;
                t_off += take;
                rem -= take;
            }
            off += unique_cnt[e];
        }
        meta->n_unique = n_tiles;
        meta->B = p.B;
        meta->top_k = p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Parallel O(1) scatter into pair_row, pair_w, row_slot_pair
    for (uint idx = tid; idx < total; idx += 128u) {
        uint id = uint(expert_ids[idx]);
        uint p_idx = atomic_fetch_add_explicit(&slot_cur[id], 1u, memory_order_relaxed);
        meta->pair_row[p_idx] = idx / p.top_k;
        meta->pair_w[p_idx] = expert_w[idx];
        meta->row_slot_pair[idx] = p_idx;
    }
}

// ============================================================================
// 24. Grouped MoE NVFP4 Gate+Up+SwiGLU & Down (reads each unique expert ONCE!)
//     Dispatch: grid=(ceil(N_ff/8), 64, 1) and (ceil(D/8), 64, 1), threads=(256,1,1)
// ============================================================================
struct MoeReduceParams {
    uint D;
    uint B;
    uint top_k;
};

kernel void moe_reduce_rows_f32(
    device const MoeGroupMeta* meta [[buffer(0)]],
    device const float* down_tmp    [[buffer(1)]], // [B*top_k, D] (unweighted expert outputs)
    device float* y_out             [[buffer(2)]], // [B, D]
    constant MoeReduceParams& p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.D || r >= p.B) return;
    float sum = 0.0f;
    uint base = r * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint p_idx = meta->row_slot_pair[base + k];
        sum = fma(meta->pair_w[p_idx], down_tmp[size_t(p_idx) * size_t(p.D) + c], sum);
    }
    y_out[size_t(r) * size_t(p.D) + c] = sum;
}

// ============================================================================
// 27. Batched Controller Pair Norm & Blend (eliminates 73,728 dispatches at B=128!)
//     Dispatch: pair_norm grid=(1, B, 1) tg=(256,1,1); blend grid=(ceil(D/256), B, 1) tg=(256,1,1)
// ============================================================================
struct ArgmaxParams {
    uint V;
    uint compute_conf;
};

kernel void argmax_conf_f32(
    device const float* logits [[buffer(0)]], // [B, V]
    device uint* out_ids       [[buffer(1)]], // [B] (0xFFFFFFFF on NaN)
    device float* out_confs    [[buffer(2)]], // [B]
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_val[8];
    threadgroup uint  sm_id[8];
    threadgroup uint  sm_nan[8];

    uint b = tgid.y;
    device const float* row = logits + size_t(b) * size_t(p.V);

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint  has_nan = 0u;

    for (uint i = tid; i < p.V; i += 256u) {
        float v = row[i];
        if (isnan(v)) {
            has_nan = 1u;
        } else if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    float sg_max = simd_max(best_v);
    uint  sg_nan = simd_or(has_nan);
    uint  cand   = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint  sg_id  = simd_min(cand);
    if (lane == 0u) {
        sm_val[simd_id] = sg_max;
        sm_id[simd_id]  = sg_id;
        sm_nan[simd_id] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float v = (lane < 8u) ? sm_val[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sm_id[lane]  : 0xFFFFFFFFu;
        uint  n = (lane < 8u) ? sm_nan[lane] : 0u;
        float g_max = simd_max(v);
        uint  g_nan = simd_or(n);
        uint  g_id  = simd_min((v == g_max) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            sm_val[0] = g_max;
            sm_id[0]  = g_id;
            sm_nan[0] = g_nan;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g_nan = sm_nan[0];
    if (tid == 0u) {
        out_ids[b] = g_nan ? 0xFFFFFFFFu : sm_id[0];
        if (!p.compute_conf || g_nan) out_confs[b] = 0.0f;
    }

    if (p.compute_conf && !g_nan) {
        float g_max = sm_val[0];
        float thresh = g_max - 16.0f;
        float sum_e = 0.0f;
        for (uint i = tid; i < p.V; i += 256u) {
            float v = row[i];
            if (v > thresh) sum_e += exp(v - g_max);
        }
        sum_e = simd_sum(sum_e);
        if (lane == 0u) sm_val[simd_id] = sum_e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum((lane < 8u) ? sm_val[lane] : 0.0f);
            if (lane == 0u) out_confs[b] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
    }
}

// D6: Split-V Argmax + Optional Top-1 Softmax Confidence
//     Pass 1: grid=(S, B, 1), threads=(256, 1, 1) — each TG scans a contiguous V/S slice (~25 KB, L1 resident!)
//     Pass 2: grid=(1, B, 1), threads=(32, 1, 1)  — 1 simdgroup reduces S<=32 partials
struct ArgmaxSplitParams {
    uint V;
    uint compute_conf;
    uint S;
    float softcap;
};

struct ArgmaxPartial {
    float best_v;
    uint  best_i;
    uint  has_nan;
    float sum_e;
};

kernel void argmax_conf_pass1_f32(
    device float* logits            [[buffer(0)]], // [B, V]
    device ArgmaxPartial* partials  [[buffer(1)]], // [B, S]
    constant ArgmaxSplitParams& p   [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_val[8];
    threadgroup uint  sm_id[8];
    threadgroup uint  sm_nan[8];

    uint s = tgid.x;
    uint b = tgid.y;
    uint slice = (p.V + p.S - 1u) / p.S;
    uint start = min(s * slice, p.V);
    uint end   = min(start + slice, p.V);
    device float* row = logits + size_t(b) * size_t(p.V);

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint  has_nan = 0u;

    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (p.softcap > 0.0f) {
            v = p.softcap * tanh(v / p.softcap);
            row[i] = v;
        }
        if (isnan(v)) {
            has_nan = 1u;
        } else if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    float sg_max = simd_max(best_v);
    uint  sg_nan = simd_or(has_nan);
    uint  cand   = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint  sg_id  = simd_min(cand);
    if (lane == 0u) {
        sm_val[simd_id] = sg_max;
        sm_id[simd_id]  = sg_id;
        sm_nan[simd_id] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float v = (lane < 8u) ? sm_val[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sm_id[lane]  : 0xFFFFFFFFu;
        uint  n = (lane < 8u) ? sm_nan[lane] : 0u;
        float g_max = simd_max(v);
        uint  g_nan = simd_or(n);
        uint  g_id  = simd_min((v == g_max) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            sm_val[0] = g_max;
            sm_id[0]  = g_id;
            sm_nan[0] = g_nan;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tg_max = sm_val[0];
    uint  tg_nan = sm_nan[0];
    float tg_sum_e = 0.0f;

    if (p.compute_conf && !tg_nan && tg_max > -INFINITY) {
        float thresh = tg_max - 16.0f;
        float sum_e = 0.0f;
        for (uint i = start + tid; i < end; i += 256u) {
            float v = row[i];
            if (v > thresh) sum_e += exp(v - tg_max);
        }
        sum_e = simd_sum(sum_e);
        if (lane == 0u) sm_val[simd_id] = sum_e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum((lane < 8u) ? sm_val[lane] : 0.0f);
            if (lane == 0u) sm_val[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_sum_e = sm_val[0];
    }

    if (tid == 0u) {
        partials[size_t(b) * size_t(p.S) + s] = ArgmaxPartial{ tg_max, sm_id[0], tg_nan, tg_sum_e };
    }
}

kernel void argmax_conf_pass2_f32(
    device const ArgmaxPartial* partials [[buffer(0)]], // [B, S]
    device uint* out_ids                 [[buffer(1)]], // [B]
    device float* out_confs              [[buffer(2)]], // [B]
    constant ArgmaxSplitParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    ArgmaxPartial part = (lane < p.S)
        ? partials[size_t(b) * size_t(p.S) + lane]
        : ArgmaxPartial{ -INFINITY, 0xFFFFFFFFu, 0u, 0.0f };

    float g_max = simd_max(part.best_v);
    uint  g_nan = simd_or(part.has_nan);
    uint  g_id  = simd_min((part.best_v == g_max) ? part.best_i : 0xFFFFFFFFu);

    if (lane == 0u) {
        out_ids[b] = g_nan ? 0xFFFFFFFFu : g_id;
        if (!p.compute_conf || g_nan) out_confs[b] = 0.0f;
    }

    if (p.compute_conf && !g_nan) {
        float scaled = (part.best_v > g_max - 16.0f && part.sum_e > 0.0f)
            ? (part.sum_e * exp(part.best_v - g_max))
            : 0.0f;
        float tot = simd_sum(scaled);
        if (lane == 0u) out_confs[b] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

// ============================================================================
// 40. MLX Affine 2-bit (g64) MoE Gate + Up + SwiGLU(softcap) for oQ2.5e-mtp
//     2-bit packing: 16 weights per uint32, 4 uint32 = 16 bytes per group of 64.
// ============================================================================

struct GgufGemvParams {
    uint M;
    uint K;
    uint B;
    uint _pad;
};

// Q4_K batched GEMV: W is [M, K] in GGML Q4_K (144 bytes per 256 elements)
struct VecScaleParams {
    uint N;
    float scale;
    uint _pad0;
    uint _pad1;
};

// In-place x *= scale (qwen4exp shared-expert sigmoid gate fold into down input).
// Dispatch: grid=(ceil(N/256),1,1), threads=(256,1,1).
kernel void vec_scale_f32(
    device float* x           [[buffer(0)]],
    constant VecScaleParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    x[gid] *= p.scale;
}

struct VecScaleSigParams {
    uint N;
    uint B;
    uint _pad0;
    uint _pad1;
};

// In-place x[b, i] *= sigmoid(gate[b]) for B rows of length N.
// Eliminates GPU->CPU shgate readback and collapses B dispatches to 1.
// Dispatch: grid=(ceil(N/256), B, 1), threads=(256, 1, 1).
kernel void vec_scale_sigmoid_rows_f32(
    device float* x               [[buffer(0)]],
    device const float* gate      [[buffer(1)]],
    constant VecScaleSigParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint i = tgid.x * 256u + tid;
    uint b = tgid.y;
    if (i >= p.N || b >= p.B) return;
    float s = 1.0f / (1.0f + exp(-gate[b]));
    x[size_t(b) * p.N + i] *= s;
}

// Fused SwiGLU(gate, up) * sigmoid(shgate[b]) -> out[b, i].
// Eliminates separate swiglu + vec_scale_sigmoid_rows dispatches and intermediate shh traffic.
// Dispatch: grid=(ceil(N/256), B, 1), threads=(256, 1, 1).
kernel void swiglu_scale_sigmoid_f32(
    device const float* gate      [[buffer(0)]],
    device const float* up        [[buffer(1)]],
    device const float* shgate    [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant VecScaleSigParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint i = tgid.x * 256u + tid;
    uint b = tgid.y;
    if (i >= p.N || b >= p.B) return;
    size_t idx = size_t(b) * p.N + i;
    float g = gate[idx];
    float u = up[idx];
    float sig_g = 1.0f / (1.0f + exp(-g));
    float s = 1.0f / (1.0f + exp(-shgate[b]));
    out[idx] = ((g * sig_g) * u) * s;
}


// One word per SIMD group. The CPU checks the exact threshold before sampling.
// Conservative margin covers Metal fast-math rounding near the cutoff.
kernel void min_p_mask_f32(
    device const float* logits [[buffer(0)]],
    device const uint* best [[buffer(1)]],
    device uint* mask [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    constant float& offset [[buffer(4)]],
    uint id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint winner = best[0];
    const float peak = winner < vocab ? logits[winner] : -INFINITY;
    const float threshold = peak + offset - 1e-6f * (1.0f + abs(peak) + abs(offset));
    uint flag = (id < vocab && logits[id] >= threshold) ? (1u << lane) : 0u;
    uint bits = simd_or(flag);
    if (lane == 0u && id < vocab) mask[id >> 5] = bits;
}


kernel void gemv_q8_0_f32(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y       [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    device float* y_row = y + size_t(b_idx) * size_t(p.M);

    uint n_blocks = p.K >> 5; // K / 32
    // Each 34-byte block is 17 ushort words (2-byte aligned)
    device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W + size_t(row) * size_t(n_blocks) * 34u);

    uint blk_lane = lane >> 3; // 0..3 (4 blocks in parallel)
    uint sub      = lane & 7u; // 0..7 (4 int8 values per lane = 2 ushorts)
    uint x_off    = sub << 2;

    float acc = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* blk = row_u16 + b * 17u;
        float d = float(as_type<half>(blk[0]));
        packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
        float4 qv = float4(q4);
        float4 xv = *reinterpret_cast<device const float4*>(x_row + (b << 5) + x_off);
        acc = fma(d, dot(qv, xv), acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        y_row[row] = sum;
    }
}

// Intra-TG Split-K Q8_0 GEMV for narrow matrices (M <= 512, K >= 2048):
// 4 simdgroups (128 threads) cooperatively compute 1 output row across K.
// Dispatch: grid=(M, B, 1), threads=(128, 1, 1).
kernel void gemv_q8_0_narrow_f32(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y       [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    device float* y_row = y + size_t(b_idx) * size_t(p.M);

    uint n_blocks = p.K >> 5;
    device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W + size_t(row) * size_t(n_blocks) * 34u);

    uint blk_lane = (simd_id << 2) + (lane >> 3); // 0..15 (16 blocks/iter)
    uint sub      = lane & 7u;
    uint x_off    = sub << 2;

    float acc = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 16u) {
        device const ushort* blk = row_u16 + b * 17u;
        float d = float(as_type<half>(blk[0]));
        packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
        float4 qv = float4(q4);
        float4 xv = *reinterpret_cast<device const float4*>(x_row + (b << 5) + x_off);
        acc = fma(d, dot(qv, xv), acc);
    }

    threadgroup float red[4];
    float sum = simd_sum(acc);
    if (lane == 0u) red[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && lane == 0u) {
        y_row[row] = (red[0] + red[1]) + (red[2] + red[3]);
    }
}

// Fused hyper-connection down_inject + split/scale/SiLU (B=1..small batch).
// Rows [0,rank) produce lo = silu(acc/hc); rows [rank,rank+hc) produce raw inj.
// Dispatch: grid=(rank+hc, B, 1), threads=(128,1,1).
struct HcDownParams {
    uint K;
    uint rank;
    uint hc;
    float inv_hc;
};

kernel void hc_down_inject_q8_f32(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* lo      [[buffer(2)]],
    device float* inj     [[buffer(3)]],
    constant HcDownParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint b_idx = tgid.y;
    uint n_rows = p.rank + p.hc;
    if (row >= n_rows) return;

    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    uint n_blocks = p.K >> 5;
    device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W + size_t(row) * size_t(n_blocks) * 34u);

    uint blk_lane = (simd_id << 2) + (lane >> 3);
    uint sub = lane & 7u;
    uint x_off = sub << 2;
    float acc = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 16u) {
        device const ushort* blk = row_u16 + b * 17u;
        float d = float(as_type<half>(blk[0]));
        packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
        float4 xv = *reinterpret_cast<device const float4*>(x_row + (b << 5) + x_off);
        acc = fma(d, dot(float4(q4), xv), acc);
    }

    threadgroup float red[4];
    float sum = simd_sum(acc);
    if (lane == 0u) red[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && lane == 0u) {
        float total = (red[0] + red[1]) + (red[2] + red[3]);
        if (row < p.rank) {
            float v = total * p.inv_hc;
            lo[size_t(b_idx) * size_t(p.rank) + row] = v / (1.0f + exp(-v));
        } else {
            inj[size_t(b_idx) * size_t(p.hc) + (row - p.rank)] = total;
        }
    }
}

// Fused hyper-connection up projection + stream mix.
// Each simdgroup computes the four rows (one per stream) for one output dimension d,
// then directly writes mixed[d] = inv_hc * sum_s xn[s,d] * sigmoid(up[s,d]).
// Dispatch: grid=(ceil(D/8), B, 1), threads=(256,1,1).
struct HcUpMixParams {
    uint D;
    uint hc;
    float inv_hc;
    uint K;
};

kernel void hc_up_mix_q8_f32(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed   [[buffer(3)]],
    constant HcUpMixParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint d_out = tgid.x * 8u + simd_id;
    if (d_out >= p.D) return;
    uint b_idx = tgid.y;

    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    uint n_blocks = p.K >> 5;
    uint row_bytes = size_t(n_blocks) * 34u;

    uint blk_lane = lane >> 3;
    uint sub = lane & 7u;
    uint x_off = sub << 2;

    // K=256 in Qwen4 HC: at most two float4 slices per lane. Keep them in registers
    // and reuse for all hc rows.
    float4 xv0 = 0.0f;
    float4 xv1 = 0.0f;
    uint b0 = blk_lane;
    uint b1 = blk_lane + 4u;
    if (b0 < n_blocks) xv0 = *reinterpret_cast<device const float4*>(x_row + (b0 << 5) + x_off);
    if (b1 < n_blocks) xv1 = *reinterpret_cast<device const float4*>(x_row + (b1 << 5) + x_off);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        if (s >= p.hc) break;
        uint row = s * p.D + d_out;
        device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W + size_t(row) * row_bytes);
        float acc = 0.0f;
        if (b0 < n_blocks) {
            device const ushort* blk = row_u16 + b0 * 17u;
            float d = float(as_type<half>(blk[0]));
            packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
            acc = fma(d, dot(float4(q4), xv0), acc);
        }
        if (b1 < n_blocks) {
            device const ushort* blk = row_u16 + b1 * 17u;
            float d = float(as_type<half>(blk[0]));
            packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
            acc = fma(d, dot(float4(q4), xv1), acc);
        }
        if (s == 0u) acc0 = acc;
        else if (s == 1u) acc1 = acc;
        else if (s == 2u) acc2 = acc;
        else acc3 = acc;
    }

    float g0 = simd_sum(acc0);
    float g1 = simd_sum(acc1);
    float g2 = simd_sum(acc2);
    float g3 = simd_sum(acc3);
    if (lane == 0u) {
        size_t base = size_t(b_idx) * size_t(p.hc) * size_t(p.D) + d_out;
        float acc = 0.0f;
        acc = fma(xn[base], 1.0f / (1.0f + exp(-g0)), acc);
        if (p.hc > 1u) acc = fma(xn[base + size_t(p.D)], 1.0f / (1.0f + exp(-g1)), acc);
        if (p.hc > 2u) acc = fma(xn[base + 2u * size_t(p.D)], 1.0f / (1.0f + exp(-g2)), acc);
        if (p.hc > 3u) acc = fma(xn[base + 3u * size_t(p.D)], 1.0f / (1.0f + exp(-g3)), acc);
        mixed[size_t(b_idx) * size_t(p.D) + d_out] = acc * p.inv_hc;
    }
}

// Fused hyper-connection Q6_K up projection + stream mix for K=256.
// Uses the dense q6_k_v4 lane mapping so every lane covers 8 values of the
// single 256-element block, then reduces one row per stream and applies hc_mix.
// Dispatch: grid=(ceil(D/8), B, 1), threads=(256,1,1).
kernel void hc_up_mix_q6_f32(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed   [[buffer(3)]],
    constant HcUpMixParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint d_out = tgid.x * 8u + simd_id;
    if (d_out >= p.D) return;
    uint b_idx = tgid.y;

    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    const uint h = lane >> 4;
    const uint l0 = lane & 15u;
    const uint xb = h * 128u + l0;
    float x0 = x_row[xb];
    float x1 = x_row[xb + 32u];
    float x2 = x_row[xb + 64u];
    float x3 = x_row[xb + 96u];
    float x4 = x_row[xb + 16u];
    float x5 = x_row[xb + 48u];
    float x6 = x_row[xb + 80u];
    float x7 = x_row[xb + 112u];

    float accv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint s = 0u; s < 4u; ++s) {
        if (s >= p.hc) break;
        uint row = s * p.D + d_out;
        device const uchar* blk = W + size_t(row) * 210u;
        float d = float(*reinterpret_cast<device const half*>(blk + 208u));
        device const uchar* ql = blk + h * 64u + l0;
        device const uchar* qh = blk + 128u + h * 32u + l0;
        device const packed_char2* sc2 = reinterpret_cast<device const packed_char2*>(blk + 192u + h * 8u);
        packed_char2 sc01 = sc2[0], sc23 = sc2[1], sc45 = sc2[2], sc67 = sc2[3];
        uint ql0 = ql[0], ql1 = ql[32], ql2 = ql[16], ql3 = ql[48];
        uint qh0 = qh[0], qh1 = qh[16];
        float acc = fma(float(int(sc01.x) * (int((ql0 & 0x0Fu) | ((qh0 & 3u) << 4)) - 32)), x0, 0.0f);
        acc = fma(float(int(sc23.x) * (int((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32)), x1, acc);
        acc = fma(float(int(sc45.x) * (int((ql0 >> 4)   | (((qh0 >> 4) & 3u) << 4)) - 32)), x2, acc);
        acc = fma(float(int(sc67.x) * (int((ql1 >> 4)   | (((qh0 >> 6) & 3u) << 4)) - 32)), x3, acc);
        acc = fma(float(int(sc01.y) * (int((ql2 & 0x0Fu) | ((qh1 & 3u) << 4)) - 32)), x4, acc);
        acc = fma(float(int(sc23.y) * (int((ql3 & 0x0Fu) | (((qh1 >> 2) & 3u) << 4)) - 32)), x5, acc);
        acc = fma(float(int(sc45.y) * (int((ql2 >> 4)   | (((qh1 >> 4) & 3u) << 4)) - 32)), x6, acc);
        acc = fma(float(int(sc67.y) * (int((ql3 >> 4)   | (((qh1 >> 6) & 3u) << 4)) - 32)), x7, acc);
        accv[s] = acc * d;
    }

    float g0 = simd_sum(accv[0]);
    float g1 = simd_sum(accv[1]);
    float g2 = simd_sum(accv[2]);
    float g3 = simd_sum(accv[3]);
    if (lane == 0u) {
        size_t base = size_t(b_idx) * size_t(p.hc) * size_t(p.D) + d_out;
        float acc = 0.0f;
        acc = fma(xn[base], 1.0f / (1.0f + exp(-g0)), acc);
        if (p.hc > 1u) acc = fma(xn[base + size_t(p.D)], 1.0f / (1.0f + exp(-g1)), acc);
        if (p.hc > 2u) acc = fma(xn[base + 2u * size_t(p.D)], 1.0f / (1.0f + exp(-g2)), acc);
        if (p.hc > 3u) acc = fma(xn[base + 3u * size_t(p.D)], 1.0f / (1.0f + exp(-g3)), acc);
        mixed[size_t(b_idx) * size_t(p.D) + d_out] = acc * p.inv_hc;
    }
}

kernel void shexp_gu_swiglu_q8_f32(
    device const uchar* W_g [[buffer(0)]],
    device const uchar* W_u [[buffer(1)]],
    device const float* x   [[buffer(2)]],
    device const float* shgate [[buffer(3)]],
    device float* out       [[buffer(4)]],
    constant GemvParams& p  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    uint n_blocks = p.K >> 5;
    device const ushort* g_u16 = reinterpret_cast<device const ushort*>(W_g + size_t(row) * size_t(n_blocks) * 34u);
    device const ushort* u_u16 = reinterpret_cast<device const ushort*>(W_u + size_t(row) * size_t(n_blocks) * 34u);
    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    uint blk_lane = lane >> 3;
    uint sub = lane & 7u;
    uint x_off = sub << 2;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* gb = g_u16 + b * 17u;
        device const ushort* ub = u_u16 + b * 17u;
        float dg = float(as_type<half>(gb[0]));
        float du = float(as_type<half>(ub[0]));
        packed_char4 qg = *reinterpret_cast<device const packed_char4*>(gb + 1u + (sub << 1));
        packed_char4 qu = *reinterpret_cast<device const packed_char4*>(ub + 1u + (sub << 1));
        float4 xv = *reinterpret_cast<device const float4*>(x_row + (b << 5) + x_off);
        acc_g = fma(dg, dot(float4(qg), xv), acc_g);
        acc_u = fma(du, dot(float4(qu), xv), acc_u);
    }
    float g = simd_sum(acc_g);
    float u = simd_sum(acc_u);
    if (lane == 0u) {
        float sig_g = 1.0f / (1.0f + exp(-g));
        float s = 1.0f / (1.0f + exp(-shgate[b_idx]));
        out[size_t(b_idx) * size_t(p.M) + row] = ((g * sig_g) * u) * s;
    }
}

struct ShexpDownHcParams {
    uint M;
    uint K;
    uint D;
    uint hc;
    float inv_hc;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void shexp_down_hc_q8_f32(
    device const uchar* W_d [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device const float* moe [[buffer(2)]],
    device float* streams   [[buffer(3)]],
    device const float* inj [[buffer(4)]],
    constant ShexpDownHcParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    uint n_blocks = p.K >> 5;
    device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W_d + size_t(row) * size_t(n_blocks) * 34u);
    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    uint blk_lane = lane >> 3;
    uint sub = lane & 7u;
    uint x_off = sub << 2;

    float acc = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* blk = row_u16 + b * 17u;
        float d = float(as_type<half>(blk[0]));
        packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
        float4 xv = *reinterpret_cast<device const float4*>(x_row + (b << 5) + x_off);
        acc = fma(d, dot(float4(q4), xv), acc);
    }
    float shy = simd_sum(acc);
    if (lane < p.hc) {
        float o = moe[size_t(b_idx) * size_t(p.D) + row] + shy;
        float w = 2.0f / (1.0f + exp(-inj[size_t(b_idx) * size_t(p.hc) + lane] * p.inv_hc));
        streams[(size_t(b_idx) * size_t(p.hc) + lane) * size_t(p.D) + row] += o * w;
    }
}

// Weight-reuse Q8_0 fused shared expert gate+up+SwiGLU for small verify batches (B = 2..4).
// Reads W_g and W_u once per block across all B batch rows.
// Dispatch: grid=(ceil(M/8), 1, 1), threads=(256, 1, 1).
kernel void shexp_gu_swiglu_q8_b24_f32(
    device const uchar* W_g  [[buffer(0)]],
    device const uchar* W_u  [[buffer(1)]],
    device const float* x    [[buffer(2)]],
    device const float* shgate [[buffer(3)]],
    device float* out        [[buffer(4)]],
    constant GemmQ8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    if (row >= p.M || p.B < 2u || p.B > 4u) return;

    uint n_blocks = p.K >> 5;
    device const ushort* g_u16 = reinterpret_cast<device const ushort*>(W_g + size_t(row) * size_t(n_blocks) * 34u);
    device const ushort* u_u16 = reinterpret_cast<device const ushort*>(W_u + size_t(row) * size_t(n_blocks) * 34u);
    uint blk_lane = lane >> 3;
    uint sub = lane & 7u;
    uint x_off = sub << 2;

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* gb = g_u16 + b * 17u;
        device const ushort* ub = u_u16 + b * 17u;
        float dg = float(as_type<half>(gb[0]));
        float du = float(as_type<half>(ub[0]));
        float4 qgv = float4(*reinterpret_cast<device const packed_char4*>(gb + 1u + (sub << 1)));
        float4 quv = float4(*reinterpret_cast<device const packed_char4*>(ub + 1u + (sub << 1)));
        uint x_idx = (b << 5) + x_off;
        for (uint bb = 0u; bb < p.B; ++bb) {
            float4 xv = *reinterpret_cast<device const float4*>(x + size_t(bb) * size_t(p.K) + x_idx);
            acc_g[bb] = fma(dg, dot(qgv, xv), acc_g[bb]);
            acc_u[bb] = fma(du, dot(quv, xv), acc_u[bb]);
        }
    }
    for (uint bb = 0u; bb < p.B; ++bb) {
        float g = simd_sum(acc_g[bb]);
        float u = simd_sum(acc_u[bb]);
        if (lane == 0u) {
            float sig_g = 1.0f / (1.0f + exp(-g));
            float s = 1.0f / (1.0f + exp(-shgate[bb]));
            out[size_t(bb) * size_t(p.M) + row] = ((g * sig_g) * u) * s;
        }
    }
}

// Weight-reuse Q8_0 fused shared expert down + HC combine for small verify batches (B = 2..4).
// Uses ShexpDownHcParams._pad0 as B. Reads W_d once per block across all B batch rows.
// Dispatch: grid=(ceil(M/8), 1, 1), threads=(256, 1, 1).
kernel void shexp_down_hc_q8_b24_f32(
    device const uchar* W_d [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device const float* moe [[buffer(2)]],
    device float* streams   [[buffer(3)]],
    device const float* inj [[buffer(4)]],
    constant ShexpDownHcParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint B = p._pad0;
    if (row >= p.M || B < 2u || B > 4u) return;

    uint n_blocks = p.K >> 5;
    device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W_d + size_t(row) * size_t(n_blocks) * 34u);
    uint blk_lane = lane >> 3;
    uint sub = lane & 7u;
    uint x_off = sub << 2;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* blk = row_u16 + b * 17u;
        float d = float(as_type<half>(blk[0]));
        float4 qv = float4(*reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1)));
        uint x_idx = (b << 5) + x_off;
        for (uint bb = 0u; bb < B; ++bb) {
            float4 xv = *reinterpret_cast<device const float4*>(x + size_t(bb) * size_t(p.K) + x_idx);
            acc[bb] = fma(d, dot(qv, xv), acc[bb]);
        }
    }
    for (uint bb = 0u; bb < B; ++bb) {
        float shy = simd_sum(acc[bb]);
        if (lane < p.hc) {
            float o = moe[size_t(bb) * size_t(p.D) + row] + shy;
            float w = 2.0f / (1.0f + exp(-inj[size_t(bb) * size_t(p.hc) + lane] * p.inv_hc));
            streams[(size_t(bb) * size_t(p.hc) + lane) * size_t(p.D) + row] += o * w;
        }
    }
}

// ============================================================================
// 3. BF16 (type 30) GEMV: y[B, M] = W_bf16[M, K] @ x[B, K]
//    Dispatch: 1 simdgroup (32 threads) per output row; grid.y = batch row.
// ============================================================================
inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

kernel void gemv_bf16_f32(
    device const ushort* W [[buffer(0)]],
    device const float* x  [[buffer(1)]],
    device float* y        [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    device float* y_row = y + size_t(b_idx) * size_t(p.M);
    device const ushort* row_ptr = W + size_t(row) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(bf16_to_f32(row_ptr[k]), x_row[k], acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        y_row[row] = sum;
    }
}

// ============================================================================
// 4. RMSNorm (F32): out[r, i] = (x[r, i] * rsqrt(mean(x^2) + eps)) * weight[i]
//    Dispatch: grid=(1, B, 1), threads=(256, 1, 1)
// ============================================================================
kernel void moe_q8_0_gate_up_swiglu_f32(
    device const uchar* experts_base [[buffer(0)]],
    device const int* expert_ids     [[buffer(1)]],
    device const float* x            [[buffer(2)]],
    device float* h_out              [[buffer(3)]],
    constant MoeFusedParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint slot = tgid.y;
    uint row = tgid.x * simds_per_tg + simd_id;
    if (slot >= p.top_k || row >= p.N_ff) return;

    int raw_e = expert_ids[slot];
    if (raw_e < 0) return;
    uint e_idx = uint(raw_e);
    device const uchar* blob = experts_base + size_t(e_idx) * size_t(p.blob_bytes);
    uint n_blocks = p.D >> 5; // 72
    size_t row_bytes = size_t(n_blocks) * 34u;
    size_t mat_bytes = size_t(p.N_ff) * row_bytes;
    device const ushort* g_row = reinterpret_cast<device const ushort*>(blob + size_t(row) * row_bytes);
    device const ushort* u_row = reinterpret_cast<device const ushort*>(blob + mat_bytes + size_t(row) * row_bytes);

    uint blk_lane = lane >> 3; // 0..3
    uint sub      = lane & 7u; // 0..7
    uint x_off    = sub << 2;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        float4 xv = *reinterpret_cast<device const float4*>(x + (b << 5) + x_off);

        device const ushort* gb = g_row + b * 17u;
        float gd = float(as_type<half>(gb[0]));
        ushort gp0 = gb[1u + (sub << 1)];
        ushort gp1 = gb[2u + (sub << 1)];
        float4 gqv = float4(
            float(as_type<char>(uchar(gp0 & 0xFFu))), float(as_type<char>(uchar(gp0 >> 8))),
            float(as_type<char>(uchar(gp1 & 0xFFu))), float(as_type<char>(uchar(gp1 >> 8)))
        );
        acc_g = fma(gd, dot(gqv, xv), acc_g);

        device const ushort* ub = u_row + b * 17u;
        float ud = float(as_type<half>(ub[0]));
        ushort up0 = ub[1u + (sub << 1)];
        ushort up1 = ub[2u + (sub << 1)];
        float4 uqv = float4(
            float(as_type<char>(uchar(up0 & 0xFFu))), float(as_type<char>(uchar(up0 >> 8))),
            float(as_type<char>(uchar(up1 & 0xFFu))), float(as_type<char>(uchar(up1 >> 8)))
        );
        acc_u = fma(ud, dot(uqv, xv), acc_u);
    }

    float g = simd_sum(acc_g);
    float u = simd_sum(acc_u);
    if (lane == 0u) {
        float sig_g = 1.0f / (1.0f + exp(-g));
        float res = (p.gate_cap > 0.0f)
            ? ((p.gate_cap * tanh(g / p.gate_cap) * sig_g) * (p.up_cap * tanh(u / p.up_cap)))
            : ((g * sig_g) * u);
        h_out[size_t(slot) * size_t(p.N_ff) + row] = res;
    }
}

// ============================================================================
// 15. Fused 8-Expert MoE Q8_0 Down + Weighted Combine (Layers 20..23)
//     Dispatch: grid=(ceil(D / 8), 1, 1), threads=(256, 1, 1)
// ============================================================================
kernel void moe_q8_0_down_combine_f32(
    device const uchar* experts_base [[buffer(0)]],
    device const int* expert_ids     [[buffer(1)]],
    device const float* expert_w     [[buffer(2)]],
    device const float* h_in         [[buffer(3)]],
    device float* y_out              [[buffer(4)]],
    constant MoeFusedParams& p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.D) return;

    uint n_blocks_d = p.N_ff >> 5; // 36
    size_t gu_total = 2u * size_t(p.N_ff) * size_t(p.D >> 5) * 34u;
    size_t d_row_bytes = size_t(n_blocks_d) * 34u;

    uint blk_lane = lane >> 3;
    uint sub      = lane & 7u;
    uint x_off    = sub << 2;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        int raw_e = expert_ids[slot];
        if (raw_e < 0) continue;
        uint e_idx = uint(raw_e);
        device const uchar* blob = experts_base + size_t(e_idx) * size_t(p.blob_bytes);
        device const ushort* d_row = reinterpret_cast<device const ushort*>(blob + gu_total + size_t(row) * d_row_bytes);
        device const float* h_ptr = h_in + size_t(slot) * size_t(p.N_ff);

        float acc = 0.0f;
        for (uint b = blk_lane; b < n_blocks_d; b += 4u) {
            device const ushort* db = d_row + b * 17u;
            float dd = float(as_type<half>(db[0]));
            ushort p0 = db[1u + (sub << 1)];
            ushort p1 = db[2u + (sub << 1)];
            float4 qv = float4(
                float(as_type<char>(uchar(p0 & 0xFFu))), float(as_type<char>(uchar(p0 >> 8))),
                float(as_type<char>(uchar(p1 & 0xFFu))), float(as_type<char>(uchar(p1 >> 8)))
            );
            float4 hv = *reinterpret_cast<device const float4*>(h_ptr + (b << 5) + x_off);
            acc = fma(dd, dot(qv, hv), acc);
        }
        total = fma(expert_w[slot], simd_sum(acc), total);
    }

    if (lane == 0u) {
        y_out[row] = total;
    }
}

// ============================================================================
// 16. Final Logit Softcap (cap = 30.0): x[i] = cap * tanh(x[i] / cap)

kernel void gemm_q8_0_b_f32(
    device const uchar* W      [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant GemmQ8Params& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b0  = tgid.y * 8u;
    if (row >= p.M || b0 >= p.B) return;
    uint b_cnt = min(8u, p.B - b0);

    uint n_blocks = p.K >> 5;
    device const ushort* row_u16 = reinterpret_cast<device const ushort*>(W + size_t(row) * size_t(n_blocks) * 34u);

    uint blk_lane = lane >> 3;
    uint sub      = lane & 7u;
    uint x_off    = sub << 2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* blk = row_u16 + b * 17u;
        float d = float(as_type<half>(blk[0]));
        packed_char4 q4 = *reinterpret_cast<device const packed_char4*>(blk + 1u + (sub << 1));
        float4 qv = float4(q4);
        uint x_pos = (b << 5) + x_off;
        for (uint r = 0u; r < b_cnt; ++r) {
            float4 xv = *reinterpret_cast<device const float4*>(x + size_t(b0 + r) * size_t(p.K) + x_pos);
            acc[r] = fma(d, dot(qv, xv), acc[r]);
        }
    }

    for (uint r = 0u; r < b_cnt; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[size_t(b0 + r) * size_t(p.M) + row] = sum;
        }
    }
}

// ============================================================================
// 22b. Hardware simdgroup_float8x8 MMA Q8_0 GEMM (for B >= 16: prefill)
//      Tile: 32 output rows (4 simdgroups x 8) x 32 batch rows x 32 K (1 Q8_0 block).
//      Uses 9.0 KiB threadgroup SRAM -> full occupancy on M1-M5!
//      Dispatch: grid=(ceil(M / 32), ceil(B / 32), 1), threads=(128, 1, 1)
// ============================================================================
kernel void gemm_q8_0_mma_f32(
    device const uchar* W      [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant GemmQ8Params& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 32u;
    uint b0 = tgid.y * 32u;
    if (m0 >= p.M || b0 >= p.B) return;

    uint n_blocks = p.K >> 5;
    size_t row_bytes = size_t(n_blocks) * 34u;

    // Padded (+8 half = 16 B) SRAM strides eliminate bank conflicts and keep 5.0 KiB total!
    threadgroup float sm_buf[32 * 40];
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_buf);
    threadgroup half* sm_w = sm_x + 32u * 40u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2;          // 0..31 row (batch for X, output row for W)
    uint q = tid & 3u;          // 0..3 (8 elems per thread)
    uint c = q << 3;            // 0, 8, 16, 24

    uint g_m = m0 + r;
    bool w_valid = (g_m < p.M);
    device const ushort* w_row_u16 = w_valid
        ? reinterpret_cast<device const ushort*>(W + size_t(g_m) * row_bytes)
        : nullptr;

    uint g_b = b0 + r;
    bool x_valid = (g_b < p.B);

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint k_base = blk << 5;

        // 1. Load X[32, 32] into SRAM as half4
        threadgroup half* dst_x = sm_x + r * 40u + c;
        if (x_valid) {
            device const float* xp = x + size_t(g_b) * size_t(p.K) + k_base + c;
            *reinterpret_cast<threadgroup half4*>(dst_x)      = half4(*reinterpret_cast<device const float4*>(xp));
            *reinterpret_cast<threadgroup half4*>(dst_x + 4u) = half4(*reinterpret_cast<device const float4*>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4*>(dst_x)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(dst_x + 4u) = half4(0.0h);
        }

        // 2. Dequantize W[32, 32] (1 Q8_0 block per row) into SRAM as half4
        threadgroup half* dst_w = sm_w + r * 40u + c;
        if (w_valid) {
            device const ushort* bp = w_row_u16 + blk * 17u;
            float d = float(as_type<half>(bp[0]));
            ushort u0 = bp[1u + (q << 2)];
            ushort u1 = bp[2u + (q << 2)];
            ushort u2 = bp[3u + (q << 2)];
            ushort u3 = bp[4u + (q << 2)];
            float4 fa = float4(float(as_type<char>(uchar(u0 & 0xFFu))),
                               float(as_type<char>(uchar(u0 >> 8))),
                               float(as_type<char>(uchar(u1 & 0xFFu))),
                               float(as_type<char>(uchar(u1 >> 8)))) * d;
            float4 fb = float4(float(as_type<char>(uchar(u2 & 0xFFu))),
                               float(as_type<char>(uchar(u2 >> 8))),
                               float(as_type<char>(uchar(u3 & 0xFFu))),
                               float(as_type<char>(uchar(u3 >> 8)))) * d;
            *reinterpret_cast<threadgroup half4*>(dst_w)      = half4(fa);
            *reinterpret_cast<threadgroup half4*>(dst_w + 4u) = half4(fb);
        } else {
            *reinterpret_cast<threadgroup half4*>(dst_w)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(dst_w + 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware half8x8 -> float8x8 MMA: 4 x acc[8(m), 8(b)] += W[8(m), 32(k)] @ X[32(b), 32(k)]^T
        threadgroup const half* sg_w = sm_w + simd_id * 8u * 40u;
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sg_w + kk, 40u);
            simdgroup_load(mb, sm_x + 0u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
            simdgroup_load(mb, sm_x + 1u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            simdgroup_load(mb, sm_x + 2u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc2, ma, mb, acc2);
            simdgroup_load(mb, sm_x + 3u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc3, ma, mb, acc3);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 4 x acc[8(m), 8(b)] via sm_buf (16 * 64 = 1024 floats <= 1280)
    simdgroup_store(acc0, sm_buf + (simd_id * 4u + 0u) * 64u, 8u);
    simdgroup_store(acc1, sm_buf + (simd_id * 4u + 1u) * 64u, 8u);
    simdgroup_store(acc2, sm_buf + (simd_id * 4u + 2u) * 64u, 8u);
    simdgroup_store(acc3, sm_buf + (simd_id * 4u + 3u) * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced write out y[gb, gm] along contiguous M
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint idx = tid + pass * 128u;
        uint blk64 = idx >> 6;
        uint sg = blk64 >> 2;
        uint jb = blk64 & 3u;
        uint rem = idx & 63u;
        uint lm = rem & 7u;
        uint lb = rem >> 3;
        uint gm = m0 + sg * 8u + lm;
        uint gb = b0 + jb * 8u + lb;
        if (gm < p.M && gb < p.B) {
            y[size_t(gb) * size_t(p.M) + gm] = sm_buf[blk64 * 64u + lm * 8u + lb];
        }
    }
}

// ============================================================================
// 22c. Simdgroup-MMA Matrix Multiply for BF16 (Router / Dense BF16, B >= 16)
//      Tile: 32 output rows x 32 batch rows x 32 K. K must be multiple of 32.
//      Dispatch: grid=(ceil(M / 32), ceil(B / 32), 1), threads=(128, 1, 1)
// ============================================================================
kernel void gemm_bf16_mma_f32(
    device const ushort* W     [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant GemmQ8Params& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 32u;
    uint b0 = tgid.y * 32u;
    if (m0 >= p.M || b0 >= p.B) return;

    uint n_blocks = p.K >> 5;

    threadgroup float sm_x[32 * 36];
    threadgroup float sm_w[32 * 36];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2;          // 0..31
    uint q = tid & 3u;          // 0..3
    uint c = q << 3;            // 0, 8, 16, 24

    uint g_m = m0 + r;
    bool w_valid = (g_m < p.M);
    device const ushort* w_row = w_valid ? (W + size_t(g_m) * size_t(p.K)) : nullptr;

    uint g_b = b0 + r;
    bool x_valid = (g_b < p.B);

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint k_base = blk << 5;

        threadgroup float* dst_x = sm_x + r * 36u + c;
        if (x_valid) {
            device const float* xp = x + size_t(g_b) * size_t(p.K) + k_base + c;
            *reinterpret_cast<threadgroup float4*>(dst_x)      = *reinterpret_cast<device const float4*>(xp);
            *reinterpret_cast<threadgroup float4*>(dst_x + 4u) = *reinterpret_cast<device const float4*>(xp + 4u);
        } else {
            *reinterpret_cast<threadgroup float4*>(dst_x)      = float4(0.0f);
            *reinterpret_cast<threadgroup float4*>(dst_x + 4u) = float4(0.0f);
        }

        threadgroup float* dst_w = sm_w + r * 36u + c;
        if (w_valid) {
            device const ushort* wp = w_row + k_base + c;
            ushort4 u0 = *reinterpret_cast<device const ushort4*>(wp);
            ushort4 u1 = *reinterpret_cast<device const ushort4*>(wp + 4u);
            *reinterpret_cast<threadgroup float4*>(dst_w)      = as_type<float4>(uint4(u0) << 16);
            *reinterpret_cast<threadgroup float4*>(dst_w + 4u) = as_type<float4>(uint4(u1) << 16);
        } else {
            *reinterpret_cast<threadgroup float4*>(dst_w)      = float4(0.0f);
            *reinterpret_cast<threadgroup float4*>(dst_w + 4u) = float4(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float* sg_w = sm_w + simd_id * 8u * 36u;
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, sg_w + kk, 36u);
            simdgroup_load(mb, sm_x + 0u * 8u * 36u + kk, 36u, 0, true);
            simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
            simdgroup_load(mb, sm_x + 1u * 8u * 36u + kk, 36u, 0, true);
            simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            simdgroup_load(mb, sm_x + 2u * 8u * 36u + kk, 36u, 0, true);
            simdgroup_multiply_accumulate(acc2, ma, mb, acc2);
            simdgroup_load(mb, sm_x + 3u * 8u * 36u + kk, 36u, 0, true);
            simdgroup_multiply_accumulate(acc3, ma, mb, acc3);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, sm_x + (simd_id * 4u + 0u) * 64u, 8u);
    simdgroup_store(acc1, sm_x + (simd_id * 4u + 1u) * 64u, 8u);
    simdgroup_store(acc2, sm_x + (simd_id * 4u + 2u) * 64u, 8u);
    simdgroup_store(acc3, sm_x + (simd_id * 4u + 3u) * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 8u; ++pass) {
        uint idx = tid + pass * 128u;
        uint blk64 = idx >> 6;
        uint sg = blk64 >> 2;
        uint jb = blk64 & 3u;
        uint rem = idx & 63u;
        uint lm = rem & 7u;
        uint lb = rem >> 3;
        uint gm = m0 + sg * 8u + lm;
        uint gb = b0 + jb * 8u + lb;
        if (gm < p.M && gb < p.B) {
            y[size_t(gb) * size_t(p.M) + gm] = sm_x[blk64 * 64u + lm * 8u + lb];
        }
    }
}

// ============================================================================
// 23. Grouped MoE Batch Metadata (supports B = 1..128, top_k = 8 -> 1024 pairs!)
//     Tiles each unique expert into <= 8-token tiles so inner loop stays in
//     8 FP32 registers with zero spill. Supports both GPU-side grouping (resident
//     Core) and CPU-side wave grouping (streamed layers with pool_cap < 128)!
// ============================================================================
kernel void moe_q8_0_grouped_gu_f32(
    device const uchar* experts_base [[buffer(0)]],
    device const MoeGroupMeta* meta  [[buffer(1)]],
    device const float* x            [[buffer(2)]],
    device float* h_out              [[buffer(3)]],
    constant MoeFusedParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= meta->n_unique) return;
    uint row = tgid.x * simds_per_tg + simd_id;
    if (row >= p.N_ff) return;

    uint start = meta->group_start[u];
    uint count = meta->group_count[u];
    uint e_idx = uint(meta->unique_id[u]);
    device const uchar* blob = experts_base + size_t(e_idx) * size_t(p.blob_bytes);
    uint n_blocks = p.D >> 5;
    size_t row_bytes = size_t(n_blocks) * 34u;
    size_t mat_bytes = size_t(p.N_ff) * row_bytes;
    device const ushort* g_row = reinterpret_cast<device const ushort*>(blob + size_t(row) * row_bytes);
    device const ushort* u_row = reinterpret_cast<device const ushort*>(blob + mat_bytes + size_t(row) * row_bytes);

    uint blk_lane = lane >> 3;
    uint sub      = lane & 7u;
    uint x_off    = sub << 2;

    uint rows[8];
    for (uint c = 0u; c < count; ++c) rows[c] = meta->pair_row[start + c];

    float acc_g[8] = {0,0,0,0,0,0,0,0};
    float acc_u[8] = {0,0,0,0,0,0,0,0};
    for (uint b = blk_lane; b < n_blocks; b += 4u) {
        device const ushort* gb = g_row + b * 17u;
        float gd = float(as_type<half>(gb[0]));
        ushort gp0 = gb[1u + (sub << 1)];
        ushort gp1 = gb[2u + (sub << 1)];
        float4 gqv = float4(
            float(as_type<char>(uchar(gp0 & 0xFFu))), float(as_type<char>(uchar(gp0 >> 8))),
            float(as_type<char>(uchar(gp1 & 0xFFu))), float(as_type<char>(uchar(gp1 >> 8)))
        );

        device const ushort* ub = u_row + b * 17u;
        float ud = float(as_type<half>(ub[0]));
        ushort up0 = ub[1u + (sub << 1)];
        ushort up1 = ub[2u + (sub << 1)];
        float4 uqv = float4(
            float(as_type<char>(uchar(up0 & 0xFFu))), float(as_type<char>(uchar(up0 >> 8))),
            float(as_type<char>(uchar(up1 & 0xFFu))), float(as_type<char>(uchar(up1 >> 8)))
        );

        uint x_pos = (b << 5) + x_off;
        for (uint c = 0u; c < count; ++c) {
            float4 xv = *reinterpret_cast<device const float4*>(x + size_t(rows[c]) * size_t(p.D) + x_pos);
            acc_g[c] = fma(gd, dot(gqv, xv), acc_g[c]);
            acc_u[c] = fma(ud, dot(uqv, xv), acc_u[c]);
        }
    }

    for (uint c = 0u; c < count; ++c) {
        float g = simd_sum(acc_g[c]);
        float uv = simd_sum(acc_u[c]);
        if (lane == 0u) {
            float sig_g = 1.0f / (1.0f + exp(-g));
            float res = (p.gate_cap > 0.0f)
                ? ((p.gate_cap * tanh(g / p.gate_cap) * sig_g) * (p.up_cap * tanh(uv / p.up_cap)))
                : ((g * sig_g) * uv);
            h_out[size_t(start + c) * size_t(p.N_ff) + row] = res;
        }
    }
}

kernel void moe_q8_0_grouped_down_f32(
    device const uchar* experts_base [[buffer(0)]],
    device const MoeGroupMeta* meta  [[buffer(1)]],
    device const float* h_in         [[buffer(2)]],
    device float* down_tmp           [[buffer(3)]],
    constant MoeFusedParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= meta->n_unique) return;
    uint row = tgid.x * simds_per_tg + simd_id;
    if (row >= p.D) return;

    uint start = meta->group_start[u];
    uint count = meta->group_count[u];
    uint e_idx = uint(meta->unique_id[u]);
    device const uchar* blob = experts_base + size_t(e_idx) * size_t(p.blob_bytes);
    uint n_blocks_d = p.N_ff >> 5;
    size_t gu_total = 2u * size_t(p.N_ff) * size_t(p.D >> 5) * 34u;
    size_t d_row_bytes = size_t(n_blocks_d) * 34u;
    device const ushort* d_row = reinterpret_cast<device const ushort*>(blob + gu_total + size_t(row) * d_row_bytes);

    uint blk_lane = lane >> 3;
    uint sub      = lane & 7u;
    uint x_off    = sub << 2;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint b = blk_lane; b < n_blocks_d; b += 4u) {
        device const ushort* db = d_row + b * 17u;
        float dd = float(as_type<half>(db[0]));
        ushort dp0 = db[1u + (sub << 1)];
        ushort dp1 = db[2u + (sub << 1)];
        float4 dqv = float4(
            float(as_type<char>(uchar(dp0 & 0xFFu))), float(as_type<char>(uchar(dp0 >> 8))),
            float(as_type<char>(uchar(dp1 & 0xFFu))), float(as_type<char>(uchar(dp1 >> 8)))
        );
        uint h_pos = (b << 5) + x_off;
        for (uint c = 0u; c < count; ++c) {
            float4 hv = *reinterpret_cast<device const float4*>(h_in + size_t(start + c) * size_t(p.N_ff) + h_pos);
            acc[c] = fma(dd, dot(dqv, hv), acc[c]);
        }
    }

    for (uint c = 0u; c < count; ++c) {
        float val = simd_sum(acc[c]);
        if (lane == 0u) {
            down_tmp[size_t(start + c) * size_t(p.D) + row] = val;
        }
    }
}

// ============================================================================
// 26. Deterministic Slot-Order FMA Reduce for Grouped MoE (bit-identical to scalar!):
//     y_out[r, c] = fma(pair_w[p], down_tmp[p, c], sum) for k = 0..top_k-1
//     Dispatch: grid=(ceil(D/256), B, 1), threads=(256, 1, 1)
// ============================================================================
kernel void gemv_bf16_add_b_f32(
    device const ushort* W     [[buffer(0)]], // [M, K] bf16
    device const float* x      [[buffer(1)]], // [B, K]
    device float* y            [[buffer(2)]], // [B, M] (in-place +=)
    constant GemvParams& p     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    device const ushort* w_row = W + size_t(row) * size_t(p.K);
    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        float wv = as_type<float>(uint(w_row[k]) << 16);
        acc = fma(wv, x_row[k], acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        y[size_t(b_idx) * size_t(p.M) + row] += sum;
    }
}

// ============================================================================
// 36. Inkling 2 Q8 KV-Cache Attention Prepare (per-head symmetric int8 + half scale)
//     Cuts KV cache RAM & attention memory traffic by ~2x for long contexts (16K-64K)!
//     Dispatch: grid=(1, 1, 1), threads=(256, 1, 1) (8 simdgroups = 8 KV heads)
// Plain F32 batched GEMV (qwen4exp ffn_gate_inp_shexp M=1 etc.).
// Dispatch: grid=(M, B, 1), threads=(256,1,1).
kernel void gemv_f32_b_f32(
    device const float* W      [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant GgufGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m = tgid.x;
    uint b = tgid.y;
    if (m >= p.M || b >= p.B) return;
    device const float* wr = W + size_t(m) * size_t(p.K);
    device const float* xr = x + size_t(b) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = tid; k < p.K; k += 256u) acc = fma(wr[k], xr[k], acc);
    acc = simd_sum(acc);
    threadgroup float red[8];
    if (lane == 0u) red[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        y[size_t(b) * size_t(p.M) + m] = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    }
}


// ============================================================================
struct AttnResParams {
    uint D;        // 2304
    uint n_states; // 1..8
    uint n_q;      // 1, 3, or 4
    float eps;
    uint state_offsets[8]; // offset in floats into state_pool
};

kernel void attnres_mix_f32(
    device const float* state_pool [[buffer(0)]],
    device const float* queries    [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant AttnResParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint q_idx = tgid.x;
    uint row = tgid.y;
    uint tg_size = tg_size_v.x;
    if (q_idx >= p.n_q) return;
    threadgroup float smem[32];
    threadgroup float inv_rms[8];
    threadgroup float scores[8];
    threadgroup float weights[8];

    device const float* q_ptr = queries + size_t(q_idx) * size_t(p.D);
    size_t row_off = size_t(row) * size_t(p.D);
    uint n_simds = tg_size >> 5;

    for (uint s = 0; s < p.n_states; ++s) {
        device const float* sp = state_pool + size_t(p.state_offsets[s]) + row_off;
        float ss = 0.0f;
        float dp = 0.0f;
        for (uint c = tid; c < p.D; c += tg_size) {
            float x = sp[c];
            ss = fma(x, x, ss);
            dp = fma(q_ptr[c], x, dp);
        }
        ss = simd_sum(ss);
        if (lane == 0u) smem[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ss = (tid < n_simds) ? smem[tid] : 0.0f;
        if (simd_id == 0u) {
            tot_ss = simd_sum(tot_ss);
            if (lane == 0u) smem[0] = tot_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(smem[0] / float(p.D) + p.eps);

        dp = simd_sum(dp);
        if (lane == 0u) smem[simd_id] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dp = (tid < n_simds) ? smem[tid] : 0.0f;
        if (simd_id == 0u) {
            tot_dp = simd_sum(tot_dp);
            if (lane == 0u) smem[0] = tot_dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            inv_rms[s] = inv;
            scores[s] = smem[0] * inv * rsqrt(float(p.D));
        }
    }

    if (tid == 0u) {
        float m = -INFINITY;
        for (uint s = 0; s < p.n_states; ++s) m = max(m, scores[s]);
        float den = 0.0f;
        for (uint s = 0; s < p.n_states; ++s) {
            scores[s] = exp(scores[s] - m);
            den += scores[s];
        }
        float inv_den = 1.0f / den;
        for (uint s = 0; s < p.n_states; ++s) {
            weights[s] = (scores[s] * inv_den) * inv_rms[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* o_ptr = out + (size_t(row) * size_t(p.n_q) + size_t(q_idx)) * size_t(p.D);
    for (uint c = tid; c < p.D; c += tg_size) {
        float acc = 0.0f;
        for (uint s = 0; s < p.n_states; ++s) {
            acc = fma(weights[s], state_pool[size_t(p.state_offsets[s]) + row_off + c], acc);
        }
        o_ptr[c] = acc;
    }
}

struct AttnResNormParams {
    uint D;            // 2304
    uint n_states;     // 1..8
    uint n_q;          // 1 or 3
    uint out_q_stride; // float stride between Q/K/V output slots (MAX_BATCH * D for n_q=3, D for n_q=1)
    float eps;
    uint state_offsets[8];
};

// Fused attnres_mix_f32 + rmsnorm_f32 (handles n_q=1 and n_q=3 strided QKV in 1 dispatch)
// Dispatch: grid=(n_q, B, 1), threads=(256, 1, 1)
kernel void attnres_mix_rmsnorm_f32(
    device const float* state_pool [[buffer(0)]],
    device const float* queries    [[buffer(1)]],
    device const float* w0         [[buffer(2)]],
    device const float* w1         [[buffer(3)]],
    device const float* w2         [[buffer(4)]],
    device float* out              [[buffer(5)]],
    constant AttnResNormParams& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint q_idx = tgid.x;
    uint row = tgid.y;
    uint tg_size = tg_size_v.x;
    if (q_idx >= p.n_q) return;
    threadgroup float smem[32];
    threadgroup float inv_rms[8];
    threadgroup float scores[8];
    threadgroup float weights[8];

    device const float* q_ptr = queries + size_t(q_idx) * size_t(p.D);
    size_t row_off = size_t(row) * size_t(p.D);
    uint n_simds = tg_size >> 5;

    for (uint s = 0; s < p.n_states; ++s) {
        device const float* sp = state_pool + size_t(p.state_offsets[s]) + row_off;
        float ss = 0.0f;
        float dp = 0.0f;
        for (uint c = tid; c < p.D; c += tg_size) {
            float x = sp[c];
            ss = fma(x, x, ss);
            dp = fma(q_ptr[c], x, dp);
        }
        ss = simd_sum(ss);
        if (lane == 0u) smem[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ss = (tid < n_simds) ? smem[tid] : 0.0f;
        if (simd_id == 0u) {
            tot_ss = simd_sum(tot_ss);
            if (lane == 0u) smem[0] = tot_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(smem[0] / float(p.D) + p.eps);

        dp = simd_sum(dp);
        if (lane == 0u) smem[simd_id] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dp = (tid < n_simds) ? smem[tid] : 0.0f;
        if (simd_id == 0u) {
            tot_dp = simd_sum(tot_dp);
            if (lane == 0u) smem[0] = tot_dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            inv_rms[s] = inv;
            scores[s] = smem[0] * inv * rsqrt(float(p.D));
        }
    }

    if (tid == 0u) {
        float m = -INFINITY;
        for (uint s = 0; s < p.n_states; ++s) m = max(m, scores[s]);
        float den = 0.0f;
        for (uint s = 0; s < p.n_states; ++s) {
            scores[s] = exp(scores[s] - m);
            den += scores[s];
        }
        float inv_den = 1.0f / den;
        for (uint s = 0; s < p.n_states; ++s) {
            weights[s] = (scores[s] * inv_den) * inv_rms[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vals[9]; // D=2304 -> 9 channels per thread at tg_size=256
    float ss_norm = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * tg_size;
        if (c < p.D) {
            float acc = 0.0f;
            for (uint s = 0; s < p.n_states; ++s) {
                acc = fma(weights[s], state_pool[size_t(p.state_offsets[s]) + row_off + c], acc);
            }
            vals[k] = acc;
            ss_norm = fma(acc, acc, ss_norm);
        }
    }

    ss_norm = simd_sum(ss_norm);
    if (lane == 0u) smem[simd_id] = ss_norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_norm = (tid < n_simds) ? smem[tid] : 0.0f;
    if (simd_id == 0u) {
        tot_norm = simd_sum(tot_norm);
        if (lane == 0u) smem[0] = rsqrt(tot_norm / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_norm = smem[0];
    device const float* nw = (q_idx == 0u) ? w0 : ((q_idx == 1u) ? w1 : w2);
    device float* o_ptr = out + size_t(q_idx) * size_t(p.out_q_stride) + size_t(row) * size_t(p.D);
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * tg_size;
        if (c < p.D) {
            o_ptr[c] = (vals[k] * inv_norm) * nw[c];
        }
    }
}

struct AttnResDualParams {
    uint D;
    uint n_states_a;
    uint n_q_a;
    uint n_states_b;
    uint n_q_b;
    float eps;
    uint state_offsets_a[8];
    uint state_offsets_b[8];
};

// Dual-stream attnres_mix_f32: computes arq (n_q_a) + loop_msg_query (n_q_b) in 1 dispatch!
// Dispatch: grid=(n_q_a + n_q_b, B, 1), threads=(256, 1, 1)
kernel void attnres_mix_dual_f32(
    device const float* state_pool [[buffer(0)]],
    device const float* queries_a  [[buffer(1)]],
    device const float* queries_b  [[buffer(2)]],
    device float* out_a            [[buffer(3)]],
    device float* out_b            [[buffer(4)]],
    constant AttnResDualParams& p  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint gq = tgid.x;
    uint row = tgid.y;
    uint tg_size = tg_size_v.x;
    bool is_b = (gq >= p.n_q_a);
    uint q_idx = is_b ? (gq - p.n_q_a) : gq;
    uint n_states = is_b ? p.n_states_b : p.n_states_a;
    uint n_q = is_b ? p.n_q_b : p.n_q_a;
    if (q_idx >= n_q) return;

    threadgroup float smem[32];
    threadgroup float inv_rms[8];
    threadgroup float scores[8];
    threadgroup float weights[8];

    device const float* q_ptr = (is_b ? queries_b : queries_a) + size_t(q_idx) * size_t(p.D);
    size_t row_off = size_t(row) * size_t(p.D);
    uint n_simds = tg_size >> 5;

    for (uint s = 0; s < n_states; ++s) {
        uint so = is_b ? p.state_offsets_b[s] : p.state_offsets_a[s];
        device const float* sp = state_pool + size_t(so) + row_off;
        float ss = 0.0f;
        float dp = 0.0f;
        for (uint c = tid; c < p.D; c += tg_size) {
            float x = sp[c];
            ss = fma(x, x, ss);
            dp = fma(q_ptr[c], x, dp);
        }
        ss = simd_sum(ss);
        if (lane == 0u) smem[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ss = (tid < n_simds) ? smem[tid] : 0.0f;
        if (simd_id == 0u) {
            tot_ss = simd_sum(tot_ss);
            if (lane == 0u) smem[0] = tot_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(smem[0] / float(p.D) + p.eps);

        dp = simd_sum(dp);
        if (lane == 0u) smem[simd_id] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dp = (tid < n_simds) ? smem[tid] : 0.0f;
        if (simd_id == 0u) {
            tot_dp = simd_sum(tot_dp);
            if (lane == 0u) smem[0] = tot_dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            inv_rms[s] = inv;
            scores[s] = smem[0] * inv * rsqrt(float(p.D));
        }
    }

    if (tid == 0u) {
        float m = -INFINITY;
        for (uint s = 0; s < n_states; ++s) m = max(m, scores[s]);
        float den = 0.0f;
        for (uint s = 0; s < n_states; ++s) {
            scores[s] = exp(scores[s] - m);
            den += scores[s];
        }
        float inv_den = 1.0f / den;
        for (uint s = 0; s < n_states; ++s) {
            weights[s] = (scores[s] * inv_den) * inv_rms[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* o_ptr = (is_b ? out_b : out_a) + (size_t(row) * size_t(n_q) + size_t(q_idx)) * size_t(p.D);
    for (uint c = tid; c < p.D; c += tg_size) {
        float acc = 0.0f;
        for (uint s = 0; s < n_states; ++s) {
            uint so = is_b ? p.state_offsets_b[s] : p.state_offsets_a[s];
            acc = fma(weights[s], state_pool[size_t(so) + row_off + c], acc);
        }
        o_ptr[c] = acc;
    }
}

// ============================================================================
// 7. Loop Controller Pair Norm & Blend (exact ref/ops.cu:175-205)
// ============================================================================
kernel void ctrl_pair_norm_f32(
    device const float* dest [[buffer(0)]],
    device const float* msg  [[buffer(1)]],
    device float* pair       [[buffer(2)]],
    constant uint& D         [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float smem_a[32];
    threadgroup float smem_b[32];
    uint n_simds = tg_size >> 5;
    float sa = 0.0f, sb = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float a = dest[c], b = msg[c];
        sa = fma(a, a, sa);
        sb = fma(b, b, sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { smem_a[simd_id] = sa; smem_b[simd_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ta = (tid < n_simds) ? smem_a[tid] : 0.0f;
    float tb = (tid < n_simds) ? smem_b[tid] : 0.0f;
    if (simd_id == 0u) {
        ta = simd_sum(ta);
        tb = simd_sum(tb);
        if (lane == 0u) {
            smem_a[0] = rsqrt(ta / float(D) + 1e-6f);
            smem_b[0] = rsqrt(tb / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ia = smem_a[0], ib = smem_b[0];
    for (uint c = tid; c < D; c += tg_size) {
        pair[c] = dest[c] * ia;
        pair[D + c] = msg[c] * ib;
    }
}

kernel void ctrl_blend_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const float* gain   [[buffer(2)]],
    device const float* forget [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& D           [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= D) return;
    float g = tanh(gain[gid]);
    float f = tanh(forget[gid]);
    out[gid] = (1.0f - f) * dest[gid] + g * msg[gid];
}

// ============================================================================
// 8. Causal k=4 Short-Conv + Residual (post_conv_f32, exact ref/ops.cu:379-410)
//    ring layout: [4, D], indexed by (pos % 4)
//    taps layout: [D, 4] (tp[3] -> x0, tp[2] -> x1, tp[1] -> x2, tp[0] -> x3)
// ============================================================================
struct PostConvParams {
    uint D;
    uint pos;
    uint has_resid;
    uint B;
};

kernel void post_conv_f32(
    device const float* x     [[buffer(0)]],
    device const float* taps  [[buffer(1)]],
    device float* ring        [[buffer(2)]], // [16, D] (16-cell ring avoids wrap collision on B=8 rollback!)
    device const float* resid [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant PostConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.D) return;
    float4 tp = *reinterpret_cast<device const float4*>(taps + size_t(c) * 4u);
    float a1 = (p.pos >= 1u) ? ring[size_t((p.pos - 1u) & 15u) * p.D + c] : 0.0f;
    float a2 = (p.pos >= 2u) ? ring[size_t((p.pos - 2u) & 15u) * p.D + c] : 0.0f;
    float a3 = (p.pos >= 3u) ? ring[size_t((p.pos - 3u) & 15u) * p.D + c] : 0.0f;
    uint ring_start = (p.B > 16u) ? (p.B - 16u) : 0u;
    for (uint r = 0u; r < p.B; ++r) {
        size_t roff = size_t(r) * size_t(p.D) + c;
        float a0 = x[roff];
        float acc = fma(tp.w, a0, fma(tp.z, a1, fma(tp.y, a2, tp.x * a3)));
        float y = (acc + a0) * rsqrt(5.0f);
        if (p.has_resid) y += resid[roff];
        out[roff] = y;
        if (r >= ring_start) {
            ring[size_t((p.pos + r) & 15u) * p.D + c] = a0;
        }
        a3 = a2;
        a2 = a1;
        a1 = a0;
    }
}

kernel void post_conv_par_f32(
    device const float* x     [[buffer(0)]],
    device const float* taps  [[buffer(1)]],
    device const float* ring  [[buffer(2)]], // [16, D] read-only in pass 1
    device const float* resid [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant PostConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.D || r >= p.B) return;
    float4 tp = *reinterpret_cast<device const float4*>(taps + size_t(c) * 4u);
    size_t roff = size_t(r) * size_t(p.D) + c;
    float a0 = x[roff];
    float a1 = (r >= 1u) ? x[size_t(r - 1u) * size_t(p.D) + c]
                         : ((p.pos + r >= 1u) ? ring[size_t((p.pos + r - 1u) & 15u) * p.D + c] : 0.0f);
    float a2 = (r >= 2u) ? x[size_t(r - 2u) * size_t(p.D) + c]
                         : ((p.pos + r >= 2u) ? ring[size_t((p.pos + r - 2u) & 15u) * p.D + c] : 0.0f);
    float a3 = (r >= 3u) ? x[size_t(r - 3u) * size_t(p.D) + c]
                         : ((p.pos + r >= 3u) ? ring[size_t((p.pos + r - 3u) & 15u) * p.D + c] : 0.0f);
    float acc = fma(tp.w, a0, fma(tp.z, a1, fma(tp.y, a2, tp.x * a3)));
    float y = (acc + a0) * rsqrt(5.0f);
    if (p.has_resid) y += resid[roff];
    out[roff] = y;
}

kernel void post_conv_ring_write_f32(
    device const float* x     [[buffer(0)]],
    device float* ring        [[buffer(1)]],
    constant PostConvParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint k = gid.y;
    uint n = (p.B > 16u) ? 16u : p.B;
    if (c >= p.D || k >= n) return;
    uint r = p.B - n + k;
    ring[size_t((p.pos + r) & 15u) * p.D + c] = x[size_t(r) * size_t(p.D) + c];
}

// ============================================================================
// 9. Attention Prepare (single-token or batched causal scan, exact ref/ops.cu:259-344)
//    - K/V short-conv (static + optional dynamic dt[B, 8, 4] on global layers)
//    - K l2_clip -> FP16 k_cache[cell, 8, 128]
//    - V rmsnorm (no gamma) -> FP16 v_cache[cell, 8, 128]
//    - Q scale + l2_clip * tau -> q_out[B, 24, 128]
//    - R scale + l2_clip * tau -> r_out[B, 24, 16]
//    Dispatch: grid=(1,1,1), threads=(256,1,1) (8 simdgroups = 8 KV heads)
// ============================================================================
struct AttnPrepParams {
    uint pos;
    uint cap;        // KV ring capacity (1024 for SWA, max_ctx for global)
    uint full;       // 1 = global layer (dynamic taps, inv_k=1/3, tau), 0 = SWA (inv_k=rsqrt(5), tau=1)
    float qk_clip;   // 22.627417
    float rel_clip;  // 8.0
    float log_floor; // 8192.0
    float log_alpha; // 0.1
    float eps;       // 1e-6
    uint B;          // batch size (1..MAX_BATCH)
};

kernel void attn_prepare_f32(
    device const float* yq      [[buffer(0)]], // [B, 24*128]
    device const float* yk      [[buffer(1)]], // [B, 8*128]
    device const float* yv      [[buffer(2)]], // [B, 8*128]
    device const float* yr      [[buffer(3)]], // [B, 24*16]
    device const float* k_taps  [[buffer(4)]], // [1024, 4]
    device const float* v_taps  [[buffer(5)]], // [1024, 4]
    device const float* k_dt    [[buffer(6)]], // [B, 8, 4] (if full)
    device const float* v_dt    [[buffer(7)]], // [B, 8, 4] (if full)
    device const float* q_scale [[buffer(8)]], // [24*128]
    device const float* r_scale [[buffer(9)]], // [24*16]
    device float* k_ring        [[buffer(10)]],// [16, 1024]
    device float* v_ring        [[buffer(11)]],// [16, 1024]
    device half* k_cache        [[buffer(12)]],// [cap, 8, 128]
    device half* v_cache        [[buffer(13)]],// [cap, 8, 128]
    device float* q_out         [[buffer(14)]],// [B, 24, 128]
    device float* r_out         [[buffer(15)]],// [B, 24, 16]
    constant AttnPrepParams& p  [[buffer(16)]],
    uint simd_id [[simdgroup_index_in_threadgroup]], // 0..7 = KV head w
    uint lane [[thread_index_in_simdgroup]]          // 0..31 (4 channels per lane)
) {
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint ring_start = (p.B > 16u) ? (p.B - 16u) : 0u;

    // K and V (each simdgroup handles 1 KV head = 128 channels = 4 per lane)
    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device float* ring = which ? v_ring : k_ring;
        device half* cache = which ? v_cache : k_cache;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 a1 = (p.pos >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 1u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a2 = (p.pos >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 2u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a3 = (p.pos >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 3u) & 15u) * 1024u + c0) : float4(0.0f);

        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            uint cell = pr % p.cap;
            float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
            float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);

            float4 tps[4] = { tp0, tp1, tp2, tp3 };
            float val[4];
            for (uint u = 0u; u < 4u; ++u) {
                float4 tp = tps[u];
                float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
                float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                            fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                            fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                                (p.full ? (tp.x + dt.w) : tp.x) * x3)));
                val[u] = (acc + x0) * inv_k;
            }
            float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
            ss = simd_sum(ss);
            float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                    : rsqrt(ss / 128.0f + p.eps);

            device half* dst = cache + (size_t(cell) * 8u + w) * 128u + lane * 4u;
            dst[0] = half(val[0] * f);
            dst[1] = half(val[1] * f);
            dst[2] = half(val[2] * f);
            dst[3] = half(val[3] * f);

            if (r >= ring_start) {
                *reinterpret_cast<device float4*>(ring + size_t(pr & 15u) * 1024u + c0) = a0;
            }
            a3 = a2;
            a2 = a1;
            a1 = a0;
        }
    }

    // Q and R (each KV head w owns 3 query heads: 3*w .. 3*w + 2)
    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

            float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
            float ss = simd_sum(dot(qv, qv));
            float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
            *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = qv * fq;

            float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
            float rs = simd_sum(rv * rv);
            float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
        }
    }
}

kernel void attn_prepare_par_f32(
    device const float* yq      [[buffer(0)]], // [B, 24*128]
    device const float* yk      [[buffer(1)]], // [B, 8*128]
    device const float* yv      [[buffer(2)]], // [B, 8*128]
    device const float* yr      [[buffer(3)]], // [B, 24*16]
    device const float* k_taps  [[buffer(4)]], // [1024, 4]
    device const float* v_taps  [[buffer(5)]], // [1024, 4]
    device const float* k_dt    [[buffer(6)]], // [B, 8, 4] (if full)
    device const float* v_dt    [[buffer(7)]], // [B, 8, 4] (if full)
    device const float* q_scale [[buffer(8)]], // [24*128]
    device const float* r_scale [[buffer(9)]], // [24*16]
    device const float* k_ring  [[buffer(10)]],// [16, 1024] read-only in pass 1
    device const float* v_ring  [[buffer(11)]],// [16, 1024] read-only in pass 1
    device half* k_cache        [[buffer(12)]],// [cap, 8, 128]
    device half* v_cache        [[buffer(13)]],// [cap, 8, 128]
    device float* q_out         [[buffer(14)]],// [B, 24, 128]
    device float* r_out         [[buffer(15)]],// [B, 24, 16]
    constant AttnPrepParams& p  [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]], // 0..7 = KV head w
    uint lane [[thread_index_in_simdgroup]]          // 0..31 (4 channels per lane)
) {
    uint r = tgid.y;
    if (r >= p.B) return;
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint pr = p.pos + r;
    uint cell = pr % p.cap;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device const float* ring = which ? v_ring : k_ring;
        device half* cache = which ? v_cache : k_cache;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
        float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);
        float4 a1 = (r >= 1u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 1u) * 1024u + c0)
                              : ((pr >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 1u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a2 = (r >= 2u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 2u) * 1024u + c0)
                              : ((pr >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 2u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a3 = (r >= 3u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 3u) * 1024u + c0)
                              : ((pr >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 3u) & 15u) * 1024u + c0) : float4(0.0f));

        float4 tps[4] = { tp0, tp1, tp2, tp3 };
        float val[4];
        for (uint u = 0u; u < 4u; ++u) {
            float4 tp = tps[u];
            float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
            float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                        fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                        fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                            (p.full ? (tp.x + dt.w) : tp.x) * x3)));
            val[u] = (acc + x0) * inv_k;
        }
        float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
        ss = simd_sum(ss);
        float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                : rsqrt(ss / 128.0f + p.eps);

        device half* dst = cache + (size_t(cell) * 8u + w) * 128u + lane * 4u;
        dst[0] = half(val[0] * f);
        dst[1] = half(val[1] * f);
        dst[2] = half(val[2] * f);
        dst[3] = half(val[3] * f);
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

        float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
        float ss = simd_sum(dot(qv, qv));
        float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
        *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = qv * fq;

        float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
        float rs = simd_sum(rv * rv);
        float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
        if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
    }
}

kernel void attn_ring_write_f32(
    device const float* yk     [[buffer(0)]],
    device const float* yv     [[buffer(1)]],
    device float* k_ring       [[buffer(2)]],
    device float* v_ring       [[buffer(3)]],
    constant AttnPrepParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint k = tgid.y;
    uint n = (p.B > 16u) ? 16u : p.B;
    if (k >= n) return;
    uint r = p.B - n + k;
    uint c0 = tid * 4u;
    size_t dst_off = size_t((p.pos + r) & 15u) * 1024u + c0;
    size_t src_off = size_t(r) * 1024u + c0;
    *reinterpret_cast<device float4*>(k_ring + dst_off) = *reinterpret_cast<device const float4*>(yk + src_off);
    *reinterpret_cast<device float4*>(v_ring + dst_off) = *reinterpret_cast<device const float4*>(yv + src_off);
}

// ============================================================================
// 10. Inkling 2 Decode Attention (24 Q heads, 8 KV heads, dim=128, FP16 KV)
//     - Relative bias over last 1024 positions: rel_table[16, 1024]
//     - Per-head sink logit in softmax denominator
//     - Output gate: out *= sigmoid(gate_attn)
//     Dispatch: grid=(24, 1, 1), threads=(32, 1, 1) (1 simdgroup per Q head)
// ============================================================================
struct AttnDecodeParams {
    uint pos;
    uint cap;
    uint window; // 1024 for SWA, 0 for global
};

kernel void attn_decode_f32(
    device const float* q         [[buffer(0)]], // [B, 24, 128]
    device const float* r         [[buffer(1)]], // [B, 24, 16]
    device const float* sink      [[buffer(2)]], // [B, 24]
    device const float* gate_attn [[buffer(3)]], // [B, 24, 128]
    device const float* rel_table [[buffer(4)]], // [16, 1024]
    device const half* k_cache    [[buffer(5)]], // [cap, 8, 128]
    device const half* v_cache    [[buffer(6)]], // [cap, 8, 128]
    device float* out             [[buffer(7)]], // [B, 24, 128]
    constant AttnDecodeParams& p  [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x=0..23 head, y=0..B-1 query row
    uint lane [[thread_index_in_simdgroup]]      // 0..31 (4 dims per lane)
) {
    uint h = tgid.x;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint kvh = h / 3u;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    size_t q_base = size_t(row) * 3072u + size_t(h) * 128u;
    size_t r_base = size_t(row) * 384u  + size_t(h) * 16u;
    float4 qv = *reinterpret_cast<device const float4*>(q + q_base + lane * 4u);
    float r_lane = (lane < 16u) ? r[r_base + lane] : 0.0f;

    float scale = rsqrt(128.0f);
    // Start online softmax with the sink logit (zero value contribution)
    float m = sink[size_t(row) * 24u + h];
    float l = 1.0f; // exp(sink - sink) = 1.0
    float4 acc = float4(0.0f);

    uint cell = lo % p.cap;
    for (uint key = lo; key <= pos; ++key) {
        device const half4* kp = reinterpret_cast<device const half4*>(k_cache + (size_t(cell) * 8u + kvh) * 128u + lane * 4u);
        float4 kv = float4(*kp);
        float sc = simd_sum(dot(qv, kv)) * scale;

        uint dist = pos - key;
        if (dist < 1024u) {
            float rb = (lane < 16u) ? (r_lane * rel_table[size_t(lane) * 1024u + dist]) : 0.0f;
            sc += simd_sum(rb);
        }

        float mn = max(m, sc);
        float corr = exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;

        device const half4* vp = reinterpret_cast<device const half4*>(v_cache + (size_t(cell) * 8u + kvh) * 128u + lane * 4u);
        float4 vv = float4(*vp);
        acc = acc * corr + vv * w;
        m = mn;
        if (++cell == p.cap) cell = 0u;
    }

    float4 gv = *reinterpret_cast<device const float4*>(gate_attn + q_base + lane * 4u);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + q_base + lane * 4u) = (acc / l) * sig;
}

// ============================================================================
// 11. MoE Router Top-8 (128 experts, coalesced float4 GEMV + simd_max Top-8)
//     logits[128] = W_router[128, 2304] @ x[2304]
//     sc[e] = sigmoid(logits[e]), rank by (sc[e] + bias[e]), tie-break lower e
//     weights[r] = (sc[id[r]] / (sum_top8(sc) + 1e-20)) * route_scale
//     Dispatch: grid=(1, B, 1), threads=(128, 1, 1) (4 simdgroups)
// ============================================================================
struct DsparkMixParams {
    uint D;        // 2304
    uint B;        // 1..8
    uint tap_stride; // MAX_BATCH * D (in floats)
    uint pos0;
    float eps;
    float alpha[16]; // 4x4 softmaxed fuse_weight
};

kernel void dspark_mix_f32(
    device const float* tap    [[buffer(0)]], // [4, tap_stride]
    device const float* norm0  [[buffer(1)]],
    device const float* norm1  [[buffer(2)]],
    device const float* norm2  [[buffer(3)]],
    device const float* norm3  [[buffer(4)]],
    device float* out_mix      [[buffer(5)]], // [3, B, D]
    device float* fr_ring      [[buffer(6)]], // [32, D]
    constant DsparkMixParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint r = tgid.x;
    uint j = tgid.y;
    if (r >= p.B || j >= 4u) return;

    threadgroup float smem[32];
    float a0 = p.alpha[j * 4u + 0u];
    float a1 = p.alpha[j * 4u + 1u];
    float a2 = p.alpha[j * 4u + 2u];
    float a3 = p.alpha[j * 4u + 3u];

    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += tg_size) {
        float m = a0 * tap[0u * p.tap_stride + r * p.D + c] +
                  a1 * tap[1u * p.tap_stride + r * p.D + c] +
                  a2 * tap[2u * p.tap_stride + r * p.D + c] +
                  a3 * tap[3u * p.tap_stride + r * p.D + c];
        ss = fma(m, m, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_simds = tg_size >> 5;
    float tot = (tid < n_simds) ? smem[tid] : 0.0f;
    if (simd_id == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    device const float* nw = (j == 0u) ? norm0 : ((j == 1u) ? norm1 : ((j == 2u) ? norm2 : norm3));
    device float* dst = (j < 3u)
        ? (out_mix + (size_t(j) * p.B + r) * p.D)
        : (fr_ring + size_t((p.pos0 + r) & 31u) * p.D);

    for (uint c = tid; c < p.D; c += tg_size) {
        float m = a0 * tap[0u * p.tap_stride + r * p.D + c] +
                  a1 * tap[1u * p.tap_stride + r * p.D + c] +
                  a2 * tap[2u * p.tap_stride + r * p.D + c] +
                  a3 * tap[3u * p.tap_stride + r * p.D + c];
        dst[c] = m * inv * nw[c];
    }
}

// ============================================================================
// 18. DSpark Per-Head RMSNorm + NeoX RoPE (head_dim = 128, theta = 1e6)
//     mode=0: in-place f32 (for Q/K block rows [B, n_heads, 128])
//     mode=1: write K + V into FP16 KV cache at (pos0 + r) % cap
//     Dispatch: grid=(n_heads, B, 1), threads=(128, 1, 1)
// ============================================================================
struct DsparkRopeParams {
    uint n_heads;
    uint pos0;
    uint cap;
    uint write_kv; // 0 = f32 out_k, 1 = fp16 k_cache + v_cache
    float eps;
    float rope_base;
};

kernel void dspark_qk_rope_f32(
    device const float* x_in     [[buffer(0)]], // [B, n_heads, 128]
    device const float* v_in     [[buffer(1)]], // [B, n_heads, 128] (if write_kv)
    device const float* h_norm   [[buffer(2)]], // [128]
    device float* out_f32        [[buffer(3)]], // [B, n_heads, 128] (if !write_kv)
    device half* k_cache         [[buffer(4)]], // [cap, 8, 128] (if write_kv)
    device half* v_cache         [[buffer(5)]], // [cap, 8, 128] (if write_kv)
    constant DsparkRopeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]], // 0..127
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint r = tgid.y;
    threadgroup float smem[4];
    threadgroup float xs[128];

    size_t idx = (size_t(r) * p.n_heads + head) * 128u + d;
    float x = x_in[idx];
    float ss = simd_sum(x * x);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float inv = rsqrt(tot / 128.0f + p.eps);
    float y = x * inv * h_norm[d];
    xs[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = (d < 64u) ? d : (d - 64u);
    float freq = pow(p.rope_base, -2.0f * float(i) / 128.0f);
    float angle = float(p.pos0 + r) * freq;
    float cs;
    float sn = sincos(angle, cs);
    float rot = (d < 64u) ? (y * cs - xs[d + 64u] * sn) : (y * cs + xs[d - 64u] * sn);

    if (p.write_kv) {
        uint cell = (p.pos0 + r) % p.cap;
        size_t c_idx = (size_t(cell) * p.n_heads + head) * 128u + d;
        k_cache[c_idx] = half(rot);
        v_cache[c_idx] = half(v_in[idx]);
    } else {
        out_f32[idx] = rot;
    }
}

// ============================================================================
// 19. DSpark Block Attention (24 Q heads, 8 KV heads, dim=128)
//     Each row r in [0..B-1] attends to:
//       - History keys in KV cache [lo .. pos0 - 1]
//       - All B block keys in k_blk[0..B-1] / v_blk[0..B-1] (bidirectional over draft block!)
//     Dispatch: grid=(24, B, 1), threads=(32, 1, 1)
// ============================================================================
struct DsparkAttnParams {
    uint pos0;
    uint B;      // 8
    uint cap;
    uint window; // 1024 for SWA layers 0 & 2, 0 for global layer 1
};

kernel void dspark_attn_f32(
    device const float* q_blk    [[buffer(0)]], // [B, 24, 128]
    device const float* k_blk    [[buffer(1)]], // [B, 8, 128]
    device const float* v_blk    [[buffer(2)]], // [B, 8, 128]
    device const half* k_cache   [[buffer(3)]], // [cap, 8, 128]
    device const half* v_cache   [[buffer(4)]], // [cap, 8, 128]
    device float* out            [[buffer(5)]], // [B, 24, 128]
    constant DsparkAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint r = tgid.y;
    uint kvh = h / 3u;
    uint cur_pos = p.pos0 + r;
    uint lo = (p.window > 0u && cur_pos + 1u > p.window) ? (cur_pos + 1u - p.window) : 0u;

    float4 qv = *reinterpret_cast<device const float4*>(q_blk + (size_t(r) * 24u + h) * 128u + lane * 4u);
    float scale = rsqrt(128.0f);
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    // 1. Attend to committed history KV cache [lo .. pos0 - 1]
    for (uint key = lo; key < p.pos0; ++key) {
        uint cell = key % p.cap;
        device const half* kp = k_cache + (size_t(cell) * 8u + kvh) * 128u + lane * 4u;
        float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
        float sc = simd_sum(dot(qv, kv)) * scale;
        float mn = max(m, sc);
        float corr = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;
        device const half* vp = v_cache + (size_t(cell) * 8u + kvh) * 128u + lane * 4u;
        float4 vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
        acc = acc * corr + vv * w;
        m = mn;
    }

    // 2. Attend to all B block rows [0 .. B - 1]
    for (uint t = 0u; t < p.B; ++t) {
        float4 kv = *reinterpret_cast<device const float4*>(k_blk + (size_t(t) * 8u + kvh) * 128u + lane * 4u);
        float sc = simd_sum(dot(qv, kv)) * scale;
        float mn = max(m, sc);
        float corr = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;
        float4 vv = *reinterpret_cast<device const float4*>(v_blk + (size_t(t) * 8u + kvh) * 128u + lane * 4u);
        acc = acc * corr + vv * w;
        m = mn;
    }

    *reinterpret_cast<device float4*>(out + (size_t(r) * 24u + h) * 128u + lane * 4u) = acc / l;
}

// ============================================================================
// 20. DSpark Markov RNN Step (exact ref/dspark.cu:171-200)
//     raw[0..2] (256 each) = w_sp @ [state(256), w1_row(256)] + ctx_h + ctx_f + rnn_b
//     gate = sigmoid(raw[0]); state_out = gate * state_in + (1 - gate) * tanh(raw[1]);
//     latent = tanh(raw[2])
//     Dispatch: grid=(1, 1, 1), threads=(256, 1, 1)
// ============================================================================
kernel void dspark_markov_step_f32(
    device const float* ctx_h    [[buffer(0)]], // [768]
    device const float* ctx_f    [[buffer(1)]], // [768]
    device const float* rnn_b    [[buffer(2)]], // [768]
    device const ushort* w_sp    [[buffer(3)]], // [768, 512] BF16
    device const ushort* w1_row  [[buffer(4)]], // [256] BF16
    device const float* state_in [[buffer(5)]], // [256]
    device float* state_out      [[buffer(6)]], // [256]
    device float* latent         [[buffer(7)]], // [256]
    uint j [[thread_index_in_threadgroup]]      // 0..255
) {
    threadgroup float xs[512];
    xs[j] = state_in[j];
    xs[256u + j] = bf16_to_f32(w1_row[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float raw[3];
    for (uint g = 0u; g < 3u; ++g) {
        uint o = g * 256u + j;
        device const ushort* row = w_sp + size_t(o) * 512u;
        float acc = 0.0f;
        for (uint k = 0u; k < 512u; ++k) {
            acc = fma(bf16_to_f32(row[k]), xs[k], acc);
        }
        raw[g] = acc + ctx_h[o] + ctx_f[o] + rnn_b[o];
    }
    float gate = 1.0f / (1.0f + exp(-raw[0]));
    state_out[j] = gate * xs[j] + (1.0f - gate) * tanh(raw[1]);
    latent[j] = tanh(raw[2]);
}

struct DsparkMarkovFbParams {
    uint step;
    uint w1_vocab;
};

kernel void dspark_markov_step_fb_f32(
    device const float* ctx_h       [[buffer(0)]], // [768]
    device const float* ctx_f       [[buffer(1)]], // [768]
    device const float* rnn_b       [[buffer(2)]], // [768]
    device const ushort* w_sp       [[buffer(3)]], // [768, 512] BF16
    device const ushort* w1_full    [[buffer(4)]], // [n_vocab, 256] BF16
    device const float* state_in    [[buffer(5)]], // [256]
    device float* state_out         [[buffer(6)]], // [256]
    device float* latent            [[buffer(7)]], // [256]
    device const uint* draft_ids    [[buffer(8)]], // [MAX_SPEC_BATCH + 1]
    constant DsparkMarkovFbParams& p [[buffer(9)]],
    uint j [[thread_index_in_threadgroup]]         // 0..255
) {
    threadgroup float xs[512];
    uint prev_tok = draft_ids[p.step];
    xs[j] = state_in[j];
    xs[256u + j] = (p.w1_vocab == 0u || prev_tok < p.w1_vocab)
        ? bf16_to_f32(w1_full[size_t(prev_tok) * 256u + j])
        : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float raw[3];
    for (uint g = 0u; g < 3u; ++g) {
        uint o = g * 256u + j;
        device const ushort* row = w_sp + size_t(o) * 512u;
        float acc = 0.0f;
        for (uint k = 0u; k < 512u; ++k) {
            acc = fma(bf16_to_f32(row[k]), xs[k], acc);
        }
        raw[g] = acc + ctx_h[o] + ctx_f[o] + rnn_b[o];
    }
    float gate = 1.0f / (1.0f + exp(-raw[0]));
    state_out[j] = gate * xs[j] + (1.0f - gate) * tanh(raw[1]);
    latent[j] = tanh(raw[2]);
}

// ============================================================================
// 21. Vector Add / Combine: dst[i] = a[i] + b[i] (+ optional bias c[i % D])
// ============================================================================
struct LoopCdParams {
    uint D;
    float omega;
    float eps;
};
kernel void loopcd_extrap_b(
    device float* state      [[buffer(0)]],   // final core-exit rows, [B, D]
    device const float* ref  [[buffer(1)]],   // previous-pass exit rows, [B, D]
    constant LoopCdParams& p [[buffer(2)]],
    uint row                 [[threadgroup_position_in_grid]],
    uint t                   [[thread_position_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint sl                  [[thread_index_in_simdgroup]]
) {
    threadgroup float s_fp[8], s_ep[8];
    device float* f = state + row * p.D;
    device const float* r = ref + row * p.D;
    const uint tg = 256u;
    float pf = 0.0f, pe = 0.0f;
    for (uint c = t; c < p.D; c += tg) {
        float fv = f[c];
        float d = p.omega * (fv - r[c]);
        float ev = fv + d;
        pf += fv * fv;
        pe += ev * ev;
    }
    pf = simd_sum(pf);
    pe = simd_sum(pe);
    if (sl == 0) { s_fp[sg] = pf; s_ep[sg] = pe; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sf = 0.0f, se = 0.0f;
    for (uint i = 0; i < 8u; ++i) { sf += s_fp[i]; se += s_ep[i]; }
    const float rms_f = sqrt(sf / float(p.D) + p.eps);
    const float rms_e = sqrt(se / float(p.D) + p.eps);
    const float scale = rms_f / rms_e;
    for (uint c = t; c < p.D; c += tg) {
        float fv = f[c];
        f[c] = (fv + p.omega * (fv - r[c])) * scale;
    }
}

// ============================================================================
// 22. Batched Q8_0 GEMM (any B >= 1, tiled by 8 along grid.y):
//     Reads W_q8_0[M, K] ONCE per 8 batch rows! Bit-identical to gemv_q8_0_f32.
//     Dispatch: grid=(ceil(M / 8), ceil(B / 8), 1), threads=(256, 1, 1)
// ============================================================================
struct CtrlBatchParams {
    uint D;
    uint dest_stride; // float stride between consecutive batch rows in dest
    uint msg_stride;  // float stride between consecutive batch rows in msg
    uint out_stride;  // float stride between consecutive batch rows in out
};

kernel void ctrl_pair_norm_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device float* pair         [[buffer(2)]],
    constant CtrlBatchParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    uint D = p.D;
    uint tg_size = tg_size_v.x;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride);
    device float* p_ptr       = pair + size_t(r) * size_t(2u * D);

    threadgroup float smem_a[32];
    threadgroup float smem_b[32];
    uint n_simds = tg_size >> 5;
    float sa = 0.0f, sb = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float a = d_ptr[c], b = m_ptr[c];
        sa = fma(a, a, sa);
        sb = fma(b, b, sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { smem_a[simd_id] = sa; smem_b[simd_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ta = (tid < n_simds) ? smem_a[tid] : 0.0f;
    float tb = (tid < n_simds) ? smem_b[tid] : 0.0f;
    if (simd_id == 0u) {
        ta = simd_sum(ta);
        tb = simd_sum(tb);
        if (lane == 0u) {
            smem_a[0] = rsqrt(ta / float(D) + 1e-6f);
            smem_b[0] = rsqrt(tb / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ia = smem_a[0], ib = smem_b[0];
    for (uint c = tid; c < D; c += tg_size) {
        p_ptr[c]     = d_ptr[c] * ia;
        p_ptr[D + c] = m_ptr[c] * ib;
    }
}

kernel void ctrl_blend_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const float* gain   [[buffer(2)]],
    device const float* forget [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant CtrlBatchParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    uint D = p.D;
    if (c >= D) return;
    float d = dest[size_t(r) * size_t(p.dest_stride) + c];
    float m = msg[size_t(r) * size_t(p.msg_stride) + c];
    float g = tanh(gain[size_t(r) * size_t(D) + c]);
    float f = tanh(forget[size_t(r) * size_t(D) + c]);
    out[size_t(r) * size_t(p.out_stride) + c] = (1.0f - f) * d + g * m;
}

// ============================================================================
// 27b. Fused Loop Controllers (6 kernels -> 2 kernels per controller, -384 dispatches/step!)
//      1) ctrl_fused_down_b_f32: pair_norm(dest, msg) in 18 KiB SRAM + W_down[64, 4608] -> h64[B, 64]
//      2) ctrl_fused_blend_norm_b_f32: h64[64] in SRAM -> W_gain/W_forget + tanh blend + RMSNorm -> out[B, D]
// ============================================================================
struct CtrlFusedParams {
    uint D;           // 2304
    uint dest_stride; // float stride between consecutive batch rows in dest
    uint msg_stride;  // float stride between consecutive batch rows in msg
    uint out_stride;  // float stride between consecutive batch rows in out
    float eps;        // 1e-6f
};

kernel void ctrl_fused_down_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const ushort* W_dn  [[buffer(2)]], // [64, 2*D] bf16
    device float* h64_out      [[buffer(3)]], // [B, 64] f32
    constant CtrlFusedParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    uint D = p.D;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride);
    device float* h_ptr       = h64_out + size_t(r) * 64u;

    threadgroup float pair[4608]; // 18 KiB SRAM (2 * 2304 floats)
    threadgroup float smem_a[8];
    threadgroup float smem_b[8];

    float sa = 0.0f, sb = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float a = d_ptr[c], b = m_ptr[c];
        sa = fma(a, a, sa);
        sb = fma(b, b, sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { smem_a[simd_id] = sa; smem_b[simd_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float ta = (lane < 8u) ? smem_a[lane] : 0.0f;
        float tb = (lane < 8u) ? smem_b[lane] : 0.0f;
        ta = simd_sum(ta);
        tb = simd_sum(tb);
        if (lane == 0u) {
            smem_a[0] = rsqrt(ta / float(D) + 1e-6f);
            smem_b[0] = rsqrt(tb / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ia = smem_a[0], ib = smem_b[0];
    for (uint c = tid; c < D; c += 256u) {
        pair[c]     = d_ptr[c] * ia;
        pair[D + c] = m_ptr[c] * ib;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups x 8 rows = 64 rows of W_dn[64, 2*D]
    uint K = 2u * D;
    for (uint k = 0u; k < 8u; ++k) {
        uint row = simd_id * 8u + k;
        device const ushort* w_row = W_dn + size_t(row) * size_t(K);
        float acc = 0.0f;
        for (uint col = lane * 4u; col < K; col += 128u) {
            ushort4 wb = *reinterpret_cast<device const ushort4*>(w_row + col);
            float4 wf = float4(
                as_type<float>(uint(wb.x) << 16),
                as_type<float>(uint(wb.y) << 16),
                as_type<float>(uint(wb.z) << 16),
                as_type<float>(uint(wb.w) << 16)
            );
            float4 pv = *reinterpret_cast<threadgroup const float4*>(pair + col);
            acc += dot(wf, pv);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) h_ptr[row] = sum;
    }
}

kernel void ctrl_fused_blend_norm_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const float* h64_in [[buffer(2)]], // [B, 64] f32
    device const ushort* W_g   [[buffer(3)]], // [D, 64] bf16
    device const ushort* W_f   [[buffer(4)]], // [D, 64] bf16
    device const float* norm_w [[buffer(5)]], // [D] f32
    device float* out          [[buffer(6)]], // [B, out_stride] f32
    constant CtrlFusedParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    uint D = p.D;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride);
    device const float* h_ptr = h64_in + size_t(r) * 64u;
    device float* o_ptr       = out + size_t(r) * size_t(p.out_stride);

    threadgroup float h64[64];
    threadgroup float smem[8];
    if (tid < 64u) h64[tid] = h_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vals[9]; // D=2304 -> 2304/256 = 9 channels per thread
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * 256u;
        if (c < D) {
            device const ushort* wg = W_g + size_t(c) * 64u;
            device const ushort* wf = W_f + size_t(c) * 64u;
            float ga = 0.0f, fa = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 64u; j += 4u) {
                float4 hv = *reinterpret_cast<threadgroup const float4*>(h64 + j);
                ushort4 gb = *reinterpret_cast<device const ushort4*>(wg + j);
                ushort4 fb = *reinterpret_cast<device const ushort4*>(wf + j);
                float4 gv = float4(
                    as_type<float>(uint(gb.x) << 16),
                    as_type<float>(uint(gb.y) << 16),
                    as_type<float>(uint(gb.z) << 16),
                    as_type<float>(uint(gb.w) << 16)
                );
                float4 fv = float4(
                    as_type<float>(uint(fb.x) << 16),
                    as_type<float>(uint(fb.y) << 16),
                    as_type<float>(uint(fb.z) << 16),
                    as_type<float>(uint(fb.w) << 16)
                );
                ga += dot(gv, hv);
                fa += dot(fv, hv);
            }
            float v = (1.0f - tanh(fa)) * d_ptr[c] + tanh(ga) * m_ptr[c];
            vals[k] = v;
            ss = fma(v, v, ss);
        }
    }

    ss = simd_sum(ss);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float tot = (lane < 8u) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem[0];
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * 256u;
        if (c < D) {
            o_ptr[c] = (vals[k] * inv) * norm_w[c];
        }
    }
}

// Single-dispatch Fused Loop Controller: pair_norm + W_dn + W_g/W_f + blend + RMSNorm
// Eliminates h64 DRAM round-trip and barrier between down and blend_norm.
// Dispatch: grid=(1, B, 1), threads=(256, 1, 1)
kernel void ctrl_fused_single_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const ushort* W_dn  [[buffer(2)]], // [64, 2*D] bf16
    device const ushort* W_g   [[buffer(3)]], // [D, 64] bf16
    device const ushort* W_f   [[buffer(4)]], // [D, 64] bf16
    device const float* norm_w [[buffer(5)]], // [D] f32
    device float* out          [[buffer(6)]], // [B, out_stride] f32
    constant CtrlFusedParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    uint D = p.D;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride);
    device float* o_ptr       = out  + size_t(r) * size_t(p.out_stride);

    threadgroup float pair[4608]; // 18 KiB SRAM
    threadgroup float h64[64];    // 256 B SRAM
    threadgroup float smem_a[8];
    threadgroup float smem_b[8];

    float sa = 0.0f, sb = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float a = d_ptr[c], b = m_ptr[c];
        sa = fma(a, a, sa);
        sb = fma(b, b, sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { smem_a[simd_id] = sa; smem_b[simd_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float ta = (lane < 8u) ? smem_a[lane] : 0.0f;
        float tb = (lane < 8u) ? smem_b[lane] : 0.0f;
        ta = simd_sum(ta);
        tb = simd_sum(tb);
        if (lane == 0u) {
            smem_a[0] = rsqrt(ta / float(D) + 1e-6f);
            smem_b[0] = rsqrt(tb / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ia = smem_a[0], ib = smem_b[0];
    for (uint c = tid; c < D; c += 256u) {
        pair[c]     = d_ptr[c] * ia;
        pair[D + c] = m_ptr[c] * ib;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint K = 2u * D;
    for (uint k = 0u; k < 8u; ++k) {
        uint row = simd_id * 8u + k;
        device const ushort* w_row = W_dn + size_t(row) * size_t(K);
        float acc = 0.0f;
        for (uint col = lane * 4u; col < K; col += 128u) {
            ushort4 wb = *reinterpret_cast<device const ushort4*>(w_row + col);
            float4 wf = float4(
                as_type<float>(uint(wb.x) << 16),
                as_type<float>(uint(wb.y) << 16),
                as_type<float>(uint(wb.z) << 16),
                as_type<float>(uint(wb.w) << 16)
            );
            float4 pv = *reinterpret_cast<threadgroup const float4*>(pair + col);
            acc += dot(wf, pv);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) h64[row] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vals[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * 256u;
        if (c < D) {
            device const ushort* wg = W_g + size_t(c) * 64u;
            device const ushort* wf = W_f + size_t(c) * 64u;
            float ga = 0.0f, fa = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 64u; j += 4u) {
                float4 hv = *reinterpret_cast<threadgroup const float4*>(h64 + j);
                ushort4 gb = *reinterpret_cast<device const ushort4*>(wg + j);
                ushort4 fb = *reinterpret_cast<device const ushort4*>(wf + j);
                float4 gv = float4(
                    as_type<float>(uint(gb.x) << 16),
                    as_type<float>(uint(gb.y) << 16),
                    as_type<float>(uint(gb.z) << 16),
                    as_type<float>(uint(gb.w) << 16)
                );
                float4 fv = float4(
                    as_type<float>(uint(fb.x) << 16),
                    as_type<float>(uint(fb.y) << 16),
                    as_type<float>(uint(fb.z) << 16),
                    as_type<float>(uint(fb.w) << 16)
                );
                ga += dot(gv, hv);
                fa += dot(fv, hv);
            }
            float v = (1.0f - tanh(fa)) * d_ptr[c] + tanh(ga) * m_ptr[c];
            vals[k] = v;
            ss = fma(v, v, ss);
        }
    }

    ss = simd_sum(ss);
    if (lane == 0u) smem_a[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float tot = (lane < 8u) ? smem_a[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem_a[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem_a[0];
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * 256u;
        if (c < D) {
            o_ptr[c] = (vals[k] * inv) * norm_w[c];
        }
    }
}

struct CtrlFusedQkvParams {
    uint D;
    uint dest_stride;
    uint dest_is_full;
    uint msg_stride;
    uint out_slot_stride;
    uint out_stride;
    float eps;
};

// Parallel 3-slot Q/K/V Fused Loop Controller in 1 dispatch (grid=(3, B, 1), threads=(256, 1, 1))
kernel void ctrl_fused_single_qkv_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const ushort* W_dn0 [[buffer(2)]],
    device const ushort* W_dn1 [[buffer(3)]],
    device const ushort* W_dn2 [[buffer(4)]],
    device const ushort* W_g0  [[buffer(5)]],
    device const ushort* W_g1  [[buffer(6)]],
    device const ushort* W_g2  [[buffer(7)]],
    device const ushort* W_f0  [[buffer(8)]],
    device const ushort* W_f1  [[buffer(9)]],
    device const ushort* W_f2  [[buffer(10)]],
    device const float* norm0  [[buffer(11)]],
    device const float* norm1  [[buffer(12)]],
    device const float* norm2  [[buffer(13)]],
    device float* out          [[buffer(14)]],
    constant CtrlFusedQkvParams& p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x;
    uint r = tgid.y;
    uint D = p.D;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride) + (p.dest_is_full ? size_t(s) * size_t(D) : 0u);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride) + size_t(s) * size_t(D);
    device float* o_ptr       = out  + size_t(s) * size_t(p.out_slot_stride) + size_t(r) * size_t(p.out_stride);

    device const ushort* W_dn  = (s == 0u) ? W_dn0 : ((s == 1u) ? W_dn1 : W_dn2);
    device const ushort* W_g   = (s == 0u) ? W_g0  : ((s == 1u) ? W_g1  : W_g2);
    device const ushort* W_f   = (s == 0u) ? W_f0  : ((s == 1u) ? W_f1  : W_f2);
    device const float* norm_w = (s == 0u) ? norm0 : ((s == 1u) ? norm1 : norm2);

    threadgroup float pair[4608]; // 18 KiB SRAM
    threadgroup float h64[64];    // 256 B SRAM
    threadgroup float smem_a[8];
    threadgroup float smem_b[8];

    float sa = 0.0f, sb = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float a = d_ptr[c], b = m_ptr[c];
        sa = fma(a, a, sa);
        sb = fma(b, b, sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { smem_a[simd_id] = sa; smem_b[simd_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float ta = (lane < 8u) ? smem_a[lane] : 0.0f;
        float tb = (lane < 8u) ? smem_b[lane] : 0.0f;
        ta = simd_sum(ta);
        tb = simd_sum(tb);
        if (lane == 0u) {
            smem_a[0] = rsqrt(ta / float(D) + 1e-6f);
            smem_b[0] = rsqrt(tb / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ia = smem_a[0], ib = smem_b[0];
    for (uint c = tid; c < D; c += 256u) {
        pair[c]     = d_ptr[c] * ia;
        pair[D + c] = m_ptr[c] * ib;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint K = 2u * D;
    for (uint k = 0u; k < 8u; ++k) {
        uint row = simd_id * 8u + k;
        device const ushort* w_row = W_dn + size_t(row) * size_t(K);
        float acc = 0.0f;
        for (uint col = lane * 4u; col < K; col += 128u) {
            ushort4 wb = *reinterpret_cast<device const ushort4*>(w_row + col);
            float4 wf = float4(
                as_type<float>(uint(wb.x) << 16),
                as_type<float>(uint(wb.y) << 16),
                as_type<float>(uint(wb.z) << 16),
                as_type<float>(uint(wb.w) << 16)
            );
            float4 pv = *reinterpret_cast<threadgroup const float4*>(pair + col);
            acc += dot(wf, pv);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) h64[row] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vals[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * 256u;
        if (c < D) {
            device const ushort* wg = W_g + size_t(c) * 64u;
            device const ushort* wf = W_f + size_t(c) * 64u;
            float ga = 0.0f, fa = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 64u; j += 4u) {
                float4 hv = *reinterpret_cast<threadgroup const float4*>(h64 + j);
                ushort4 gb = *reinterpret_cast<device const ushort4*>(wg + j);
                ushort4 fb = *reinterpret_cast<device const ushort4*>(wf + j);
                float4 gv = float4(
                    as_type<float>(uint(gb.x) << 16),
                    as_type<float>(uint(gb.y) << 16),
                    as_type<float>(uint(gb.z) << 16),
                    as_type<float>(uint(gb.w) << 16)
                );
                float4 fv = float4(
                    as_type<float>(uint(fb.x) << 16),
                    as_type<float>(uint(fb.y) << 16),
                    as_type<float>(uint(fb.z) << 16),
                    as_type<float>(uint(fb.w) << 16)
                );
                ga += dot(gv, hv);
                fa += dot(fv, hv);
            }
            float v = (1.0f - tanh(fa)) * d_ptr[c] + tanh(ga) * m_ptr[c];
            vals[k] = v;
            ss = fma(v, v, ss);
        }
    }

    ss = simd_sum(ss);
    if (lane == 0u) smem_a[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float tot = (lane < 8u) ? smem_a[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem_a[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem_a[0];
    for (uint k = 0u; k < 9u; ++k) {
        uint c = tid + k * 256u;
        if (c < D) {
            o_ptr[c] = (vals[k] * inv) * norm_w[c];
        }
    }
}

// Coalesced Multi-TG Loop Controller Pipeline (handles both n_slots=1 FFN and n_slots=3 QKV):
//   1) ctrl_down_par_b_f32:  grid=(8, B, n_slots), threads=256 (8 TGs per slot instead of 1)
//   2) ctrl_blend_par_b_f32: grid=(ceil(D/8), B, n_slots), threads=128 (288 coalesced TGs per slot!)
//   3) ctrl_norm_par_b_f32:  grid=(1, B, n_slots), threads=256 (in-place RMSNorm with out_stride)
kernel void ctrl_down_par_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const ushort* W_dn0 [[buffer(2)]],
    device const ushort* W_dn1 [[buffer(3)]],
    device const ushort* W_dn2 [[buffer(4)]],
    device float* h64_out      [[buffer(5)]], // [n_slots, 128, 64]
    constant CtrlFusedQkvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 8u + simd_id;
    uint r = tgid.y;
    uint s = tgid.z;
    uint D = p.D;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride) + (p.dest_is_full ? size_t(s) * size_t(D) : 0u);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride) + size_t(s) * size_t(D);
    device const ushort* W_dn = (s == 0u) ? W_dn0 : ((s == 1u) ? W_dn1 : W_dn2);
    device float* h_ptr       = h64_out + (size_t(s) * 128u + size_t(r)) * 64u;

    threadgroup float pair[4608]; // 18 KiB SRAM
    threadgroup float smem_a[8];
    threadgroup float smem_b[8];

    float sa = 0.0f, sb = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float a = d_ptr[c], b = m_ptr[c];
        sa = fma(a, a, sa);
        sb = fma(b, b, sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { smem_a[simd_id] = sa; smem_b[simd_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float ta = (lane < 8u) ? smem_a[lane] : 0.0f;
        float tb = (lane < 8u) ? smem_b[lane] : 0.0f;
        ta = simd_sum(ta);
        tb = simd_sum(tb);
        if (lane == 0u) {
            smem_a[0] = rsqrt(ta / float(D) + 1e-6f);
            smem_b[0] = rsqrt(tb / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ia = smem_a[0], ib = smem_b[0];
    for (uint c = tid; c < D; c += 256u) {
        pair[c]     = d_ptr[c] * ia;
        pair[D + c] = m_ptr[c] * ib;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < 64u) {
        uint K = 2u * D;
        device const ushort* w_row = W_dn + size_t(row) * size_t(K);
        float acc = 0.0f;
        for (uint col = lane * 4u; col < K; col += 128u) {
            ushort4 wb = *reinterpret_cast<device const ushort4*>(w_row + col);
            float4 wf = float4(
                as_type<float>(uint(wb.x) << 16),
                as_type<float>(uint(wb.y) << 16),
                as_type<float>(uint(wb.z) << 16),
                as_type<float>(uint(wb.w) << 16)
            );
            float4 pv = *reinterpret_cast<threadgroup const float4*>(pair + col);
            acc += dot(wf, pv);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) h_ptr[row] = sum;
    }
}

kernel void ctrl_blend_par_b_f32(
    device const float* dest   [[buffer(0)]],
    device const float* msg    [[buffer(1)]],
    device const float* h64_in [[buffer(2)]], // [n_slots, 128, 64]
    device const ushort* W_g0  [[buffer(3)]],
    device const ushort* W_g1  [[buffer(4)]],
    device const ushort* W_g2  [[buffer(5)]],
    device const ushort* W_f0  [[buffer(6)]],
    device const ushort* W_f1  [[buffer(7)]],
    device const ushort* W_f2  [[buffer(8)]],
    device float* out          [[buffer(9)]],
    constant CtrlFusedQkvParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = tgid.y;
    uint s = tgid.z;
    uint D = p.D;
    device const float* d_ptr = dest + size_t(r) * size_t(p.dest_stride) + (p.dest_is_full ? size_t(s) * size_t(D) : 0u);
    device const float* m_ptr = msg  + size_t(r) * size_t(p.msg_stride) + size_t(s) * size_t(D);
    device const float* h_ptr = h64_in + (size_t(s) * 128u + size_t(r)) * 64u;
    device const ushort* W_g  = (s == 0u) ? W_g0 : ((s == 1u) ? W_g1 : W_g2);
    device const ushort* W_f  = (s == 0u) ? W_f0 : ((s == 1u) ? W_f1 : W_f2);
    device float* o_ptr       = out + size_t(s) * size_t(p.out_slot_stride) + size_t(r) * size_t(p.out_stride);

    threadgroup float sm_h[64];
    if (tid < 64u) sm_h[tid] = h_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_id = tid >> 4u; // 0..7 output row within TG
    uint sl     = tid & 15u; // 0..15 -> j = 0, 4, ..., 60 (100% coalesced 128B load!)
    uint c      = tgid.x * 8u + sub_id;
    uint j      = sl << 2u;

    float ga = 0.0f;
    float fa = 0.0f;
    if (c < D) {
        ushort4 gb = *reinterpret_cast<device const ushort4*>(W_g + size_t(c) * 64u + j);
        ushort4 fb = *reinterpret_cast<device const ushort4*>(W_f + size_t(c) * 64u + j);
        float4 hv  = *reinterpret_cast<threadgroup const float4*>(sm_h + j);
        float4 gv  = float4(
            as_type<float>(uint(gb.x) << 16),
            as_type<float>(uint(gb.y) << 16),
            as_type<float>(uint(gb.z) << 16),
            as_type<float>(uint(gb.w) << 16)
        );
        float4 fv  = float4(
            as_type<float>(uint(fb.x) << 16),
            as_type<float>(uint(fb.y) << 16),
            as_type<float>(uint(fb.z) << 16),
            as_type<float>(uint(fb.w) << 16)
        );
        ga = dot(gv, hv);
        fa = dot(fv, hv);
    }
    ga += simd_shuffle_xor(ga, 8u);
    ga += simd_shuffle_xor(ga, 4u);
    ga += simd_shuffle_xor(ga, 2u);
    ga += simd_shuffle_xor(ga, 1u);
    fa += simd_shuffle_xor(fa, 8u);
    fa += simd_shuffle_xor(fa, 4u);
    fa += simd_shuffle_xor(fa, 2u);
    fa += simd_shuffle_xor(fa, 1u);

    if (sl == 0u && c < D) {
        o_ptr[c] = (1.0f - tanh(fa)) * d_ptr[c] + tanh(ga) * m_ptr[c];
    }
}

kernel void ctrl_norm_par_b_f32(
    device float* out          [[buffer(0)]],
    device const float* norm0  [[buffer(1)]],
    device const float* norm1  [[buffer(2)]],
    device const float* norm2  [[buffer(3)]],
    constant CtrlFusedQkvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    uint s = tgid.z;
    uint D = p.D;
    device float* o_ptr        = out + size_t(s) * size_t(p.out_slot_stride) + size_t(r) * size_t(p.out_stride);
    device const float* norm_w = (s == 0u) ? norm0 : ((s == 1u) ? norm1 : norm2);

    threadgroup float smem[8];
    float ss = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float v = o_ptr[c];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float tot = (lane < 8u) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem[0];
    for (uint c = tid; c < D; c += 256u) {
        o_ptr[c] = (o_ptr[c] * inv) * norm_w[c];
    }
}

// ============================================================================
kernel void attn_prepare_q8_f32(
    device const float* yq      [[buffer(0)]],
    device const float* yk      [[buffer(1)]],
    device const float* yv      [[buffer(2)]],
    device const float* yr      [[buffer(3)]],
    device const float* k_taps  [[buffer(4)]],
    device const float* v_taps  [[buffer(5)]],
    device const float* k_dt    [[buffer(6)]],
    device const float* v_dt    [[buffer(7)]],
    device const float* q_scale [[buffer(8)]],
    device const float* r_scale [[buffer(9)]],
    device float* k_ring        [[buffer(10)]],
    device float* v_ring        [[buffer(11)]],
    device char* k_cache        [[buffer(12)]], // [cap, 8, 128] int8
    device char* v_cache        [[buffer(13)]], // [cap, 8, 128] int8
    device half* k_scale        [[buffer(14)]], // [cap, 8] half
    device half* v_scale        [[buffer(15)]], // [cap, 8] half
    device float* q_out         [[buffer(16)]],
    device float* r_out         [[buffer(17)]],
    constant AttnPrepParams& p  [[buffer(18)]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint ring_start = (p.B > 16u) ? (p.B - 16u) : 0u;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device float* ring = which ? v_ring : k_ring;
        device char* cache = which ? v_cache : k_cache;
        device half* scales = which ? v_scale : k_scale;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 a1 = (p.pos >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 1u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a2 = (p.pos >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 2u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a3 = (p.pos >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 3u) & 15u) * 1024u + c0) : float4(0.0f);

        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            uint cell = pr % p.cap;
            float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
            float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);

            float4 tps[4] = { tp0, tp1, tp2, tp3 };
            float val[4];
            for (uint u = 0u; u < 4u; ++u) {
                float4 tp = tps[u];
                float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
                float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                            fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                            fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                                (p.full ? (tp.x + dt.w) : tp.x) * x3)));
                val[u] = (acc + x0) * inv_k;
            }
            float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
            ss = simd_sum(ss);
            float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                    : rsqrt(ss / 128.0f + p.eps);

            float4 vf = float4(val[0], val[1], val[2], val[3]) * f;
            float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            char4 qc = char4(clamp(rint(vf * inv_sc), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(cache + (size_t(cell) * 8u + w) * 128u + lane * 4u) = qc;
            if (lane == 0u) scales[size_t(cell) * 8u + w] = half(sc);

            if (r >= ring_start) {
                *reinterpret_cast<device float4*>(ring + size_t(pr & 15u) * 1024u + c0) = a0;
            }
            a3 = a2;
            a2 = a1;
            a1 = a0;
        }
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

            float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
            float ss = simd_sum(dot(qv, qv));
            float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
            *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = qv * fq;

            float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
            float rs = simd_sum(rv * rv);
            float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
        }
    }
}

kernel void attn_prepare_q8_par_f32(
    device const float* yq      [[buffer(0)]],
    device const float* yk      [[buffer(1)]],
    device const float* yv      [[buffer(2)]],
    device const float* yr      [[buffer(3)]],
    device const float* k_taps  [[buffer(4)]],
    device const float* v_taps  [[buffer(5)]],
    device const float* k_dt    [[buffer(6)]],
    device const float* v_dt    [[buffer(7)]],
    device const float* q_scale [[buffer(8)]],
    device const float* r_scale [[buffer(9)]],
    device const float* k_ring  [[buffer(10)]],
    device const float* v_ring  [[buffer(11)]],
    device char* k_cache        [[buffer(12)]], // [cap, 8, 128] int8
    device char* v_cache        [[buffer(13)]], // [cap, 8, 128] int8
    device half* k_scale        [[buffer(14)]], // [cap, 8] half
    device half* v_scale        [[buffer(15)]], // [cap, 8] half
    device float* q_out         [[buffer(16)]],
    device float* r_out         [[buffer(17)]],
    constant AttnPrepParams& p  [[buffer(18)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    if (r >= p.B) return;
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint pr = p.pos + r;
    uint cell = pr % p.cap;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device const float* ring = which ? v_ring : k_ring;
        device char* cache = which ? v_cache : k_cache;
        device half* scales = which ? v_scale : k_scale;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
        float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);
        float4 a1 = (r >= 1u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 1u) * 1024u + c0)
                              : ((pr >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 1u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a2 = (r >= 2u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 2u) * 1024u + c0)
                              : ((pr >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 2u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a3 = (r >= 3u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 3u) * 1024u + c0)
                              : ((pr >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 3u) & 15u) * 1024u + c0) : float4(0.0f));

        float4 tps[4] = { tp0, tp1, tp2, tp3 };
        float val[4];
        for (uint u = 0u; u < 4u; ++u) {
            float4 tp = tps[u];
            float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
            float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                        fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                        fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                            (p.full ? (tp.x + dt.w) : tp.x) * x3)));
            val[u] = (acc + x0) * inv_k;
        }
        float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
        ss = simd_sum(ss);
        float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                : rsqrt(ss / 128.0f + p.eps);

        float4 vf = float4(val[0], val[1], val[2], val[3]) * f;
        float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 qc = char4(clamp(rint(vf * inv_sc), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(cache + (size_t(cell) * 8u + w) * 128u + lane * 4u) = qc;
        if (lane == 0u) scales[size_t(cell) * 8u + w] = half(sc);
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

        float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
        float ss = simd_sum(dot(qv, qv));
        float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
        *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = qv * fq;

        float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
        float rs = simd_sum(rv * rv);
        float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
        if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
    }
}

// ============================================================================
// 37. Inkling 2 Q8 KV-Cache Decode Attention (24 Q heads x B rows, char4 loads)
//     Dispatch: grid=(24, B, 1), threads=(32, 1, 1)
// ============================================================================
kernel void attn_decode_q8_f32(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* gate_attn [[buffer(3)]],
    device const float* rel_table [[buffer(4)]],
    device const char* k_cache    [[buffer(5)]], // [cap, 8, 128] int8
    device const char* v_cache    [[buffer(6)]], // [cap, 8, 128] int8
    device const half* k_scale    [[buffer(7)]], // [cap, 8] half
    device const half* v_scale    [[buffer(8)]], // [cap, 8] half
    device float* out             [[buffer(9)]],
    constant AttnDecodeParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint kvh = h / 3u;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    size_t q_base = size_t(row) * 3072u + size_t(h) * 128u;
    size_t r_base = size_t(row) * 384u  + size_t(h) * 16u;
    float4 qv = *reinterpret_cast<device const float4*>(q + q_base + lane * 4u);
    float r_lane = (lane < 16u) ? r[r_base + lane] : 0.0f;

    float scale = rsqrt(128.0f);
    float m = sink[size_t(row) * 24u + h];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    uint cell = lo % p.cap;
    for (uint key = lo; key <= pos; ++key) {
        size_t sc_idx = size_t(cell) * 8u + kvh;
        char4 kq = *reinterpret_cast<device const char4*>(k_cache + sc_idx * 128u + lane * 4u);
        float4 kv = float4(kq) * float(k_scale[sc_idx]);
        float sc = simd_sum(dot(qv, kv)) * scale;

        uint dist = pos - key;
        if (dist < 1024u) {
            float rb = (lane < 16u) ? (r_lane * rel_table[size_t(lane) * 1024u + dist]) : 0.0f;
            sc += simd_sum(rb);
        }

        float mn = max(m, sc);
        float corr = exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;

        char4 vq = *reinterpret_cast<device const char4*>(v_cache + sc_idx * 128u + lane * 4u);
        float4 vv = float4(vq) * float(v_scale[sc_idx]);
        acc = acc * corr + vv * w;
        m = mn;
        if (++cell == p.cap) cell = 0u;
    }

    float4 gv = *reinterpret_cast<device const float4*>(gate_attn + q_base + lane * 4u);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + q_base + lane * 4u) = (acc / l) * sig;
}

// ============================================================================
// 38. GPU Argmax + Optional Top-1 Softmax Confidence (exact NaN check + tie-break)
//     Replaces 800 KiB - 11.2 MiB CPU logit scans with 4-32 byte readback!
//     Dispatch: grid=(1, B, 1), threads=(256, 1, 1) (8 simdgroups)
// ============================================================================
struct VitParams {
    uint N;
    uint D;
    uint n_heads;
    uint head_dim;
    float eps;
    float theta;
};

kernel void vit_layernorm_f32(
    device const float* x       [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device const ushort* b_bf16 [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant VitParams& p       [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.N) return;
    device const float* xr = x + size_t(row) * size_t(p.D);
    device float* yr = out + size_t(row) * size_t(p.D);

    threadgroup float sm_s1[8];
    threadgroup float sm_s2[8];
    threadgroup float sm_mean;
    threadgroup float sm_inv;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xr[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm_s1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_s1[lane] : 0.0f);
        if (lane == 0u) sm_mean = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_mean;

    float s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = xr[i] - mean;
        s2 += d * d;
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm_s2[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_s2[lane] : 0.0f);
        if (lane == 0u) sm_inv = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;

    for (uint i = tid; i < p.D; i += 256u) {
        float w = as_type<float>(uint(w_bf16[i]) << 16);
        float b = as_type<float>(uint(b_bf16[i]) << 16);
        yr[i] = fma((xr[i] - mean) * inv, w, b);
    }
}

kernel void vit_add_bias_bf16_f32(
    device float* y             [[buffer(0)]],
    device const ushort* b_bf16 [[buffer(1)]],
    constant VitParams& p       [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    size_t total = size_t(p.N) * size_t(p.D);
    if (tid >= total) return;
    uint c = tid % p.D;
    y[tid] += as_type<float>(uint(b_bf16[c]) << 16);
}

kernel void vit_rope_2d_f32(
    device float* q          [[buffer(0)]],
    device float* k          [[buffer(1)]],
    device const int* pos_hw [[buffer(2)]],
    constant VitParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x;
    uint h = tgid.y;
    uint n_pairs = p.head_dim >> 1;
    if (n >= p.N || h >= p.n_heads || lane >= n_pairs) return;

    int h_pos = pos_hw[n * 2u + 0u];
    int w_pos = pos_hw[n * 2u + 1u];
    uint half_pairs = n_pairs >> 1; // 16
    uint axis_idx = (lane < half_pairs) ? lane : (lane - half_pairs);
    float coord = float((lane < half_pairs) ? w_pos : h_pos);
    float freq = 1.0f / pow(p.theta, float(axis_idx * 2u) / float(n_pairs));
    float angle = coord * freq;
    float cs = cos(angle);
    float sn = sin(angle);

    size_t off = (size_t(n) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim) + size_t(lane * 2u);
    float q0 = q[off];
    float q1 = q[off + 1u];
    q[off]      = q0 * cs - q1 * sn;
    q[off + 1u] = q1 * cs + q0 * sn;

    float k0 = k[off];
    float k1 = k[off + 1u];
    k[off]      = k0 * cs - k1 * sn;
    k[off + 1u] = k1 * cs + k0 * sn;
}

kernel void vit_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out     [[buffer(3)]],
    constant VitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint hi = tgid.y;
    if (qi >= p.N || hi >= p.n_heads) return;

    float scale = rsqrt(float(p.head_dim));
    size_t q_off = (size_t(qi) * size_t(p.n_heads) + size_t(hi)) * size_t(p.head_dim);
    float q0 = q[q_off + lane];
    float q1 = q[q_off + lane + 32u];

    float m = -INFINITY;
    float denom = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    size_t head_stride = size_t(p.n_heads) * size_t(p.head_dim);
    size_t k_base = size_t(hi) * size_t(p.head_dim);
    for (uint kj = 0u; kj < p.N; ++kj) {
        size_t koff = k_base + size_t(kj) * head_stride;
        float k0 = k[koff + lane];
        float k1 = k[koff + lane + 32u];
        float dot_val = simd_sum(q0 * k0 + q1 * k1) * scale;
        float m_new = max(m, dot_val);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float prob = exp(dot_val - m_new);
        float v0 = v[koff + lane];
        float v1 = v[koff + lane + 32u];
        acc0 = fma(alpha, acc0, prob * v0);
        acc1 = fma(alpha, acc1, prob * v1);
        denom = fma(alpha, denom, prob);
        m = m_new;
    }

    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    out[q_off + lane]       = acc0 * inv_d;
    out[q_off + lane + 32u] = acc1 * inv_d;
}

// Fast SIMDgroup MMA Vision Transformer Attention kernel (vit_attn_mma_f32).
// Layout of q, k, v, out in inkling_ops.metal is [token, head, 64] (row_stride = p.n_heads * 64u).
kernel void vit_attn_mma_f32(
    device const float* q         [[buffer(0)]],
    device const float* k         [[buffer(1)]],
    device const float* v         [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant VitParams& p         [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q0 = tgid.x * 32u;
    uint h = tgid.y;
    if (q0 >= p.N || h >= p.n_heads) return;

    threadgroup uint4 sm_kv_raw[64 * 9]; // 64 * 72 halfs = 9216 B
    threadgroup half* sm_kv = reinterpret_cast<threadgroup half*>(sm_kv_raw);
    threadgroup float sm_s[4 * 256];     // 4096 B
    threadgroup half* sm_p = reinterpret_cast<threadgroup half*>(sm_s); // aliased [32 * 64] halfs = 4096 B
    threadgroup float sm_m[32];          // 128 B
    threadgroup float sm_l[32];          // 128 B
    threadgroup float sm_scale[32];      // 128 B

    uint r = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 4; // 0, 16, 32, 48
    size_t row_stride = size_t(p.n_heads) * 64u;
    half hscale_log2 = half(rsqrt(float(p.head_dim)) * 1.4426950408889634f);

    // 1. Load Q[q0..q0+31, h, 0..63] * scale_log2 into sm_kv in ONE pass
    {
        uint gq = q0 + r;
        threadgroup half* dst = sm_kv + r * 72u + c;
        if (gq < p.N) {
            device const float* qp = q + size_t(gq) * row_stride + size_t(h) * 64u + c;
            half4 hq0 = half4(qp[0], qp[1], qp[2], qp[3]) * hscale_log2;
            half4 hq1 = half4(qp[4], qp[5], qp[6], qp[7]) * hscale_log2;
            half4 hq2 = half4(qp[8], qp[9], qp[10], qp[11]) * hscale_log2;
            half4 hq3 = half4(qp[12], qp[13], qp[14], qp[15]) * hscale_log2;
            *reinterpret_cast<threadgroup half4*>(dst +  0u) = hq0;
            *reinterpret_cast<threadgroup half4*>(dst +  4u) = hq1;
            *reinterpret_cast<threadgroup half4*>(dst +  8u) = hq2;
            *reinterpret_cast<threadgroup half4*>(dst + 12u) = hq3;
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst +  0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst +  8u) = uint4(0u);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 mq[8];
    for (uint kd = 0u; kd < 8u; ++kd) {
        simdgroup_load(mq[kd], sm_kv + (simd_id * 8u) * 72u + kd * 8u, 72u);
    }
    simdgroup_float8x8 mo[8];
    for (uint kd = 0u; kd < 8u; ++kd) {
        mo[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
        // Load 64 x 64 K into sm_kv
        uint gk0 = k0 + r;
        uint gk1 = k0 + 32u + r;
        threadgroup half* dst0 = sm_kv + r * 72u + c;
        threadgroup half* dst1 = sm_kv + (r + 32u) * 72u + c;
        if (gk0 < p.N) {
            device const float* kp0 = k + size_t(gk0) * row_stride + size_t(h) * 64u + c;
            half4 hk0_0 = half4(kp0[0], kp0[1], kp0[2], kp0[3]);
            half4 hk0_1 = half4(kp0[4], kp0[5], kp0[6], kp0[7]);
            half4 hk0_2 = half4(kp0[8], kp0[9], kp0[10], kp0[11]);
            half4 hk0_3 = half4(kp0[12], kp0[13], kp0[14], kp0[15]);
            *reinterpret_cast<threadgroup half4*>(dst0 +  0u) = hk0_0;
            *reinterpret_cast<threadgroup half4*>(dst0 +  4u) = hk0_1;
            *reinterpret_cast<threadgroup half4*>(dst0 +  8u) = hk0_2;
            *reinterpret_cast<threadgroup half4*>(dst0 + 12u) = hk0_3;
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst0 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst0 + 8u) = uint4(0u);
        }
        if (gk1 < p.N) {
            device const float* kp1 = k + size_t(gk1) * row_stride + size_t(h) * 64u + c;
            half4 hk1_0 = half4(kp1[0], kp1[1], kp1[2], kp1[3]);
            half4 hk1_1 = half4(kp1[4], kp1[5], kp1[6], kp1[7]);
            half4 hk1_2 = half4(kp1[8], kp1[9], kp1[10], kp1[11]);
            half4 hk1_3 = half4(kp1[12], kp1[13], kp1[14], kp1[15]);
            *reinterpret_cast<threadgroup half4*>(dst1 +  0u) = hk1_0;
            *reinterpret_cast<threadgroup half4*>(dst1 +  4u) = hk1_1;
            *reinterpret_cast<threadgroup half4*>(dst1 +  8u) = hk1_2;
            *reinterpret_cast<threadgroup half4*>(dst1 + 12u) = hk1_3;
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst1 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst1 + 8u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[8];
        for (uint jb = 0u; jb < 8u; ++jb) {
            ms[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0u; kd < 8u; ++kd) {
            for (uint jb = 0u; jb < 8u; ++jb) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u, 0, true);
                simdgroup_multiply_accumulate(ms[jb], mq[kd], mk, ms[jb]);
            }
        }

        threadgroup float* sg_tmp = sm_s + simd_id * 256u;
        uint jb_l = lane >> 3;
        uint col_l = lane & 7u;

        simdgroup_store(ms[0], sg_tmp +   0u, 8u);
        simdgroup_store(ms[1], sg_tmp +  64u, 8u);
        simdgroup_store(ms[2], sg_tmp + 128u, 8u);
        simdgroup_store(ms[3], sg_tmp + 192u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lo[8];
        bool k_in_lo = (k0 + lane) < p.N;
        for (uint rr = 0u; rr < 8u; ++rr) {
            s_lo[rr] = k_in_lo ? sg_tmp[jb_l * 64u + rr * 8u + col_l] : -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(ms[4], sg_tmp +   0u, 8u);
        simdgroup_store(ms[5], sg_tmp +  64u, 8u);
        simdgroup_store(ms[6], sg_tmp + 128u, 8u);
        simdgroup_store(ms[7], sg_tmp + 192u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_hi[8];
        bool k_in_hi = (k0 + 32u + lane) < p.N;
        for (uint rr = 0u; rr < 8u; ++rr) {
            s_hi[rr] = k_in_hi ? sg_tmp[jb_l * 64u + rr * 8u + col_l] : -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half hp_lo[8], hp_hi[8];
        uint sg_need = 0u;
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint row = simd_id * 8u + rr;
            float m_blk = simd_max(max(s_lo[rr], s_hi[rr]));
            float m_old = sm_m[row];
            float m_new = (k0 == 0u) ? m_blk : max(m_old, m_blk);
            float plo = k_in_lo ? fast::exp2(s_lo[rr] - m_new) : 0.0f;
            float phi = k_in_hi ? fast::exp2(s_hi[rr] - m_new) : 0.0f;
            float l_blk = simd_sum(plo + phi);
            float rescale = (k0 == 0u) ? 0.0f : fast::exp2(m_old - m_new);
            if (lane == 0u) {
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * rescale + l_blk;
                sm_scale[row] = rescale;
                if (rescale < 0.999999f) sg_need = 1u;
            }
            hp_lo[rr] = half(plo);
            hp_hi[rr] = half(phi);
        }

        if (k0 > 0u && simd_broadcast_first(sg_need) != 0u) {
            for (uint base = 0u; base < 8u; base += 4u) {
                simdgroup_store(mo[base + 0u], sg_tmp +   0u, 8u);
                simdgroup_store(mo[base + 1u], sg_tmp +  64u, 8u);
                simdgroup_store(mo[base + 2u], sg_tmp + 128u, 8u);
                simdgroup_store(mo[base + 3u], sg_tmp + 192u, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 8u; ++pass) {
                    uint idx = lane + pass * 32u;
                    uint rr = (idx & 63u) >> 3;
                    sg_tmp[idx] *= sm_scale[simd_id * 8u + rr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(mo[base + 0u], sg_tmp +   0u, 8u);
                simdgroup_load(mo[base + 1u], sg_tmp +  64u, 8u);
                simdgroup_load(mo[base + 2u], sg_tmp + 128u, 8u);
                simdgroup_load(mo[base + 3u], sg_tmp + 192u, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < 8u; ++rr) {
            sm_p[(simd_id * 8u + rr) * 64u + lane] = hp_lo[rr];
            sm_p[(simd_id * 8u + rr) * 64u + 32u + lane] = hp_hi[rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load 64 x 64 V into sm_kv
        if (gk0 < p.N) {
            device const float* vp0 = v + size_t(gk0) * row_stride + size_t(h) * 64u + c;
            *reinterpret_cast<threadgroup half4*>(dst0 +  0u) = half4(vp0[ 0], vp0[ 1], vp0[ 2], vp0[ 3]);
            *reinterpret_cast<threadgroup half4*>(dst0 +  4u) = half4(vp0[ 4], vp0[ 5], vp0[ 6], vp0[ 7]);
            *reinterpret_cast<threadgroup half4*>(dst0 +  8u) = half4(vp0[ 8], vp0[ 9], vp0[10], vp0[11]);
            *reinterpret_cast<threadgroup half4*>(dst0 + 12u) = half4(vp0[12], vp0[13], vp0[14], vp0[15]);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst0 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst0 + 8u) = uint4(0u);
        }
        if (gk1 < p.N) {
            device const float* vp1 = v + size_t(gk1) * row_stride + size_t(h) * 64u + c;
            *reinterpret_cast<threadgroup half4*>(dst1 +  0u) = half4(vp1[ 0], vp1[ 1], vp1[ 2], vp1[ 3]);
            *reinterpret_cast<threadgroup half4*>(dst1 +  4u) = half4(vp1[ 4], vp1[ 5], vp1[ 6], vp1[ 7]);
            *reinterpret_cast<threadgroup half4*>(dst1 +  8u) = half4(vp1[ 8], vp1[ 9], vp1[10], vp1[11]);
            *reinterpret_cast<threadgroup half4*>(dst1 + 12u) = half4(vp1[12], vp1[13], vp1[14], vp1[15]);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst1 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst1 + 8u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jb = 0u; jb < 8u; ++jb) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sm_p + (simd_id * 8u) * 64u + jb * 8u, 64u);
            for (uint kd = 0u; kd < 8u; ++kd) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u);
                simdgroup_multiply_accumulate(mo[kd], mp, mv, mo[kd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: normalize and store float output
    threadgroup float* sg_tmp = sm_s + simd_id * 256u;
    for (uint base = 0u; base < 8u; base += 4u) {
        simdgroup_store(mo[base + 0u], sg_tmp +   0u, 8u);
        simdgroup_store(mo[base + 1u], sg_tmp +  64u, 8u);
        simdgroup_store(mo[base + 2u], sg_tmp + 128u, 8u);
        simdgroup_store(mo[base + 3u], sg_tmp + 192u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint idx = lane + pass * 32u;
            uint blk = idx >> 6;
            uint rem = idx & 63u;
            uint rr = rem >> 3;
            uint cc = rem & 7u;
            uint gq = q0 + simd_id * 8u + rr;
            if (gq < p.N) {
                float inv_l = 1.0f / sm_l[simd_id * 8u + rr];
                out[size_t(gq) * row_stride + size_t(h) * 64u + (base + blk) * 8u + cc] = sg_tmp[idx] * inv_l;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float vit_erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return s * (1.0f - poly * exp(-ax * ax));
}

kernel void vit_gelu_f32(
    device float* x       [[buffer(0)]],
    constant uint& count  [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float v = x[tid];
    x[tid] = 0.5f * v * (1.0f + vit_erf_approx(v * 0.7071067811865475f));
}

kernel void vit_layerscale_resid_f32(
    device float* resid          [[buffer(0)]],
    device const float* x        [[buffer(1)]],
    device const ushort* g_bf16  [[buffer(2)]],
    constant VitParams& p        [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    size_t total = size_t(p.N) * size_t(p.D);
    if (tid >= total) return;
    uint c = tid % p.D;
    float g = as_type<float>(uint(g_bf16[c]) << 16);
    resid[tid] = fma(g, x[tid], resid[tid]);
}

// ============================================================================
// Native GGUF Kernels (Q4_K GEMV + Mixed-Quant MoE: IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S
//                       + Q2_0/NVFP4/MXFP4/Q8_0)
// ============================================================================
struct AttnPrefillParams {
    uint pos;
    uint cap;
    uint window; // 1024 for SWA, 0 for global
    uint B;
};

kernel void attn_prefill_q8_f32(
    device const float* q         [[buffer(0)]],  // [B, 24, 128]
    device const float* r         [[buffer(1)]],  // [B, 24, 16]
    device const float* sink      [[buffer(2)]],  // [B, 24]
    device const float* gate_attn [[buffer(3)]],  // [B, 24, 128]
    device const float* rel_table [[buffer(4)]],  // [16, 1024]
    device const char* k_cache    [[buffer(5)]],  // [cap, 8, 128] int8
    device const char* v_cache    [[buffer(6)]],  // [cap, 8, 128] int8
    device const half* k_scale    [[buffer(7)]],  // [cap, 8] half
    device const half* v_scale    [[buffer(8)]],  // [cap, 8] half
    device float* out             [[buffer(9)]],  // [B, 24, 128]
    constant AttnPrefillParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],  // x=0..7 kvh, y=row_tile
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint row_base = tgid.y * 16u;
    if (row_base >= p.B) return;

    union AttnPrefillSmem {
        half q[48][136];
        struct {
            half kv[32][136];
            float s[48][36];
        } loop;
    };
    threadgroup AttnPrefillSmem smem;
    threadgroup float l_sm[48];
    threadgroup float corr_sm[48];

    // 1. Load Q [48, 128] into smem.q, then into simdgroup_half8x8 registers
    for (uint i = tid; i < 1536u; i += 192u) {
        uint q_vec = i >> 5;
        uint d4 = i & 31u;
        uint r_loc = q_vec / 3u;
        uint h_loc = q_vec % 3u;
        uint row = row_base + r_loc;
        uint h = kvh * 3u + h_loc;
        half4 qh = half4(0.0h);
        if (row < p.B) {
            float4 qv = *reinterpret_cast<device const float4*>(
                q + size_t(row) * 3072u + size_t(h) * 128u + d4 * 4u);
            qh = half4(qv);
        }
        *reinterpret_cast<threadgroup half4*>(&smem.q[q_vec][d4 * 4u]) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[16];
    for (uint kd = 0u; kd < 16u; ++kd) {
        simdgroup_load(q_frag[kd], &smem.q[sg * 8u][kd * 8u], 136u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Discover simdgroup_matrix row mapping portably via 1-time 8x8 load
    if (tid < 64u) {
        smem.loop.s[tid >> 3][tid & 7u] = float(tid >> 3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_frag;
    simdgroup_load(id_frag, &smem.loop.s[0][0], 36u);
    uint r0 = uint(id_frag.thread_elements()[0]);
    uint r1 = uint(id_frag.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Per-thread softmax state & r_vec[16]
    uint r_sg = lane >> 2; // 0..7
    uint sub  = lane & 3u; // 0..3 (8 keys per thread)
    uint my_qvec = sg * 8u + r_sg;
    uint my_rloc = my_qvec / 3u;
    uint my_hloc = my_qvec % 3u;
    uint my_row  = row_base + my_rloc;
    uint my_h    = kvh * 3u + my_hloc;
    uint my_pos  = p.pos + my_row;
    bool my_valid = (my_row < p.B);

    float m_row = my_valid ? sink[size_t(my_row) * 24u + my_h] : 0.0f;
    float l_row = 1.0f;
    float r_vec[16];
    if (my_valid) {
        size_t r_off = size_t(my_row) * 384u + size_t(my_h) * 16u;
        float4 r0v = *reinterpret_cast<device const float4*>(r + r_off);
        float4 r1v = *reinterpret_cast<device const float4*>(r + r_off + 4u);
        float4 r2v = *reinterpret_cast<device const float4*>(r + r_off + 8u);
        float4 r3v = *reinterpret_cast<device const float4*>(r + r_off + 12u);
        r_vec[0] = r0v.x; r_vec[1] = r0v.y; r_vec[2] = r0v.z; r_vec[3] = r0v.w;
        r_vec[4] = r1v.x; r_vec[5] = r1v.y; r_vec[6] = r1v.z; r_vec[7] = r1v.w;
        r_vec[8] = r2v.x; r_vec[9] = r2v.y; r_vec[10] = r2v.z; r_vec[11] = r2v.w;
        r_vec[12] = r3v.x; r_vec[13] = r3v.y; r_vec[14] = r3v.z; r_vec[15] = r3v.w;
    }

    simdgroup_float8x8 o_acc[16];
    for (uint kd = 0u; kd < 16u; ++kd) {
        o_acc[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint n_valid_rows = min(16u, p.B - row_base);
    uint pos_lo = p.pos + row_base;
    uint pos_hi = p.pos + row_base + n_valid_rows - 1u;
    uint lo_min = (p.window > 0u && pos_lo + 1u > p.window) ? (pos_lo + 1u - p.window) : 0u;

    const float scale = rsqrt(128.0f);
    const float LOG2E = 1.4426950408889634f;
    threadgroup half* p_tile = reinterpret_cast<threadgroup half*>(&smem.loop.s[0][0]);

    // 3. FlashAttention K/V tile loop (Bc = 32)
    for (uint key_base = lo_min; key_base <= pos_hi; key_base += 32u) {
        uint tile_keys = min(32u, pos_hi - key_base + 1u);
        uint key_hi = key_base + tile_keys - 1u;

        // Load & dequantize K tile [32, 128] -> smem.loop.kv[32][136]
        for (uint idx = tid; idx < 1024u; idx += 192u) {
            uint k_off = idx >> 5;
            uint d4 = idx & 31u;
            half4 kh = half4(0.0h);
            if (k_off < tile_keys) {
                uint key = key_base + k_off;
                uint cell = key % p.cap;
                size_t sc_idx = size_t(cell) * 8u + kvh;
                char4 kq = *reinterpret_cast<device const char4*>(k_cache + sc_idx * 128u + d4 * 4u);
                float ks = float(k_scale[sc_idx]);
                kh = half4(float4(kq) * ks);
            }
            *reinterpret_cast<threadgroup half4*>(&smem.loop.kv[k_off][d4 * 4u]) = kh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T ([8, 128] @ [128, 32] -> [8, 32] per simdgroup)
        simdgroup_float8x8 s_acc[4];
        for (uint nb = 0u; nb < 4u; ++nb) {
            s_acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0u; kd < 16u; ++kd) {
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &smem.loop.kv[nb * 8u][kd * 8u], 136u, 0, true);
                simdgroup_multiply_accumulate(s_acc[nb], q_frag[kd], k_frag, s_acc[nb]);
            }
        }
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_store(s_acc[nb], &smem.loop.s[sg * 8u][nb * 8u], 36u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax + rel_table bias (skipped when pos_lo >= key_hi + 1024)
        bool has_rel = (pos_lo < key_hi + 1024u);
        bool full_interior = (n_valid_rows == 16u) && (key_hi <= pos_lo) &&
            (p.window == 0u || pos_hi + 1u <= p.window || key_base >= pos_hi + 1u - p.window);

        half w_h[8] = { 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h };
        if (my_valid) {
            float sc[8];
            float local_max = -INFINITY;
            if (full_interior && !has_rel) {
                for (uint k = 0u; k < 8u; ++k) {
                    float val = smem.loop.s[my_qvec][sub * 8u + k] * scale;
                    sc[k] = val;
                    local_max = max(local_max, val);
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = sub * 8u + k;
                    uint key = key_base + c;
                    if (c < tile_keys && key <= my_pos &&
                        (p.window == 0u || my_pos + 1u <= p.window || key >= my_pos + 1u - p.window)) {
                        float val = smem.loop.s[my_qvec][c] * scale;
                        if (has_rel) {
                            uint dist = my_pos - key;
                            if (dist < 1024u) {
                                float rb = 0.0f;
                                for (uint d = 0u; d < 16u; ++d) {
                                    rb += r_vec[d] * rel_table[size_t(d) * 1024u + dist];
                                }
                                val += rb;
                            }
                        }
                        sc[k] = val;
                        local_max = max(local_max, val);
                    } else {
                        sc[k] = -INFINITY;
                    }
                }
            }
            local_max = max(local_max, simd_shuffle_xor(local_max, 1));
            local_max = max(local_max, simd_shuffle_xor(local_max, 2));

            float mn = max(m_row, local_max);
            float corr = exp2((m_row - mn) * LOG2E);
            if (sub == 0u) corr_sm[my_qvec] = corr;

            float local_sum = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float w = (sc[k] > -1e30f) ? exp2((sc[k] - mn) * LOG2E) : 0.0f;
                local_sum += w;
                w_h[k] = half(w);
            }
            local_sum += simd_shuffle_xor(local_sum, 1);
            local_sum += simd_shuffle_xor(local_sum, 2);

            l_row = l_row * corr + local_sum;
            m_row = mn;
        } else {
            if (sub == 0u) corr_sm[my_qvec] = 1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        *reinterpret_cast<threadgroup half4*>(&p_tile[my_qvec * 72u + sub * 8u])      = half4(w_h[0], w_h[1], w_h[2], w_h[3]);
        *reinterpret_cast<threadgroup half4*>(&p_tile[my_qvec * 72u + sub * 8u + 4u]) = half4(w_h[4], w_h[5], w_h[6], w_h[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale O accumulators
        float c0 = corr_sm[sg * 8u + r0];
        float c1 = corr_sm[sg * 8u + r1];
        for (uint kd = 0u; kd < 16u; ++kd) {
            o_acc[kd].thread_elements()[0] *= c0;
            o_acc[kd].thread_elements()[1] *= c1;
        }

        // Wait for all simdgroups to finish reading K from smem.loop.kv before loading V
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load & dequantize V tile [32, 128] -> smem.loop.kv[32][136]
        for (uint idx = tid; idx < 1024u; idx += 192u) {
            uint k_off = idx >> 5;
            uint d4 = idx & 31u;
            half4 vh = half4(0.0h);
            if (k_off < tile_keys) {
                uint key = key_base + k_off;
                uint cell = key % p.cap;
                size_t sc_idx = size_t(cell) * 8u + kvh;
                char4 vq = *reinterpret_cast<device const char4*>(v_cache + sc_idx * 128u + d4 * 4u);
                float vs = float(v_scale[sc_idx]);
                vh = half4(float4(vq) * vs);
            }
            *reinterpret_cast<threadgroup half4*>(&smem.loop.kv[k_off][d4 * 4u]) = vh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P @ V ([8, 32] @ [32, 128] -> [8, 128] per simdgroup)
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_half8x8 p_frag;
            simdgroup_load(p_frag, &p_tile[sg * 8u * 72u + nb * 8u], 72u);
            for (uint kd = 0u; kd < 16u; ++kd) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &smem.loop.kv[nb * 8u][kd * 8u], 136u);
                simdgroup_multiply_accumulate(o_acc[kd], p_frag, v_frag, o_acc[kd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Final epilogue: (O / l) * sigmoid(gate_attn)
    if (sub == 0u) l_sm[my_qvec] = l_row;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        for (uint k4 = 0u; k4 < 4u; ++k4) {
            simdgroup_store(o_acc[chunk * 4u + k4], &smem.loop.s[sg * 8u][k4 * 8u], 36u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_valid) {
            float inv_l = 1.0f / l_sm[my_qvec];
            size_t out_off = size_t(my_row) * 3072u + size_t(my_h) * 128u + chunk * 32u + sub * 8u;
            float4 o0 = *reinterpret_cast<threadgroup float4*>(&smem.loop.s[my_qvec][sub * 8u]);
            float4 o1 = *reinterpret_cast<threadgroup float4*>(&smem.loop.s[my_qvec][sub * 8u + 4u]);
            float4 g0 = *reinterpret_cast<device const float4*>(gate_attn + out_off);
            float4 g1 = *reinterpret_cast<device const float4*>(gate_attn + out_off + 4u);
            float4 s0 = 1.0f / (1.0f + exp(-g0));
            float4 s1 = 1.0f / (1.0f + exp(-g1));
            *reinterpret_cast<device float4*>(out + out_off)      = (o0 * inv_l) * s0;
            *reinterpret_cast<device float4*>(out + out_off + 4u) = (o1 * inv_l) * s1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 46. Apple Silicon Tiled FlashAttention Prefill (FP16 KV-Cache, GQA 3:1, MMA)
//     Same Br=16 x 3 GQA heads = 48 Q-vecs across 6 simdgroups (192 threads).
//     Dispatch: grid=(8, (B + 15) / 16, 1), threads=(192, 1, 1)
// ============================================================================
kernel void attn_prefill_f16_f32(
    device const float* q         [[buffer(0)]],  // [B, 24, 128]
    device const float* r         [[buffer(1)]],  // [B, 24, 16]
    device const float* sink      [[buffer(2)]],  // [B, 24]
    device const float* gate_attn [[buffer(3)]],  // [B, 24, 128]
    device const float* rel_table [[buffer(4)]],  // [16, 1024]
    device const half* k_cache    [[buffer(5)]],  // [cap, 8, 128] half
    device const half* v_cache    [[buffer(6)]],  // [cap, 8, 128] half
    device float* out             [[buffer(7)]],  // [B, 24, 128]
    constant AttnPrefillParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint row_base = tgid.y * 16u;
    if (row_base >= p.B) return;

    union AttnPrefillF16Smem {
        half q[48][136];
        struct {
            half kv[32][136];
            float s[48][36];
        } loop;
    };
    threadgroup AttnPrefillF16Smem smem;
    threadgroup float l_sm[48];
    threadgroup float corr_sm[48];

    for (uint i = tid; i < 1536u; i += 192u) {
        uint q_vec = i >> 5;
        uint d4 = i & 31u;
        uint r_loc = q_vec / 3u;
        uint h_loc = q_vec % 3u;
        uint row = row_base + r_loc;
        uint h = kvh * 3u + h_loc;
        half4 qh = half4(0.0h);
        if (row < p.B) {
            float4 qv = *reinterpret_cast<device const float4*>(
                q + size_t(row) * 3072u + size_t(h) * 128u + d4 * 4u);
            qh = half4(qv);
        }
        *reinterpret_cast<threadgroup half4*>(&smem.q[q_vec][d4 * 4u]) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[16];
    for (uint kd = 0u; kd < 16u; ++kd) {
        simdgroup_load(q_frag[kd], &smem.q[sg * 8u][kd * 8u], 136u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        smem.loop.s[tid >> 3][tid & 7u] = float(tid >> 3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_frag;
    simdgroup_load(id_frag, &smem.loop.s[0][0], 36u);
    uint r0 = uint(id_frag.thread_elements()[0]);
    uint r1 = uint(id_frag.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_sg = lane >> 2;
    uint sub  = lane & 3u;
    uint my_qvec = sg * 8u + r_sg;
    uint my_rloc = my_qvec / 3u;
    uint my_hloc = my_qvec % 3u;
    uint my_row  = row_base + my_rloc;
    uint my_h    = kvh * 3u + my_hloc;
    uint my_pos  = p.pos + my_row;
    bool my_valid = (my_row < p.B);

    float m_row = my_valid ? sink[size_t(my_row) * 24u + my_h] : 0.0f;
    float l_row = 1.0f;
    float r_vec[16];
    if (my_valid) {
        size_t r_off = size_t(my_row) * 384u + size_t(my_h) * 16u;
        float4 r0v = *reinterpret_cast<device const float4*>(r + r_off);
        float4 r1v = *reinterpret_cast<device const float4*>(r + r_off + 4u);
        float4 r2v = *reinterpret_cast<device const float4*>(r + r_off + 8u);
        float4 r3v = *reinterpret_cast<device const float4*>(r + r_off + 12u);
        r_vec[0] = r0v.x; r_vec[1] = r0v.y; r_vec[2] = r0v.z; r_vec[3] = r0v.w;
        r_vec[4] = r1v.x; r_vec[5] = r1v.y; r_vec[6] = r1v.z; r_vec[7] = r1v.w;
        r_vec[8] = r2v.x; r_vec[9] = r2v.y; r_vec[10] = r2v.z; r_vec[11] = r2v.w;
        r_vec[12] = r3v.x; r_vec[13] = r3v.y; r_vec[14] = r3v.z; r_vec[15] = r3v.w;
    }

    simdgroup_float8x8 o_acc[16];
    for (uint kd = 0u; kd < 16u; ++kd) {
        o_acc[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint n_valid_rows = min(16u, p.B - row_base);
    uint pos_lo = p.pos + row_base;
    uint pos_hi = p.pos + row_base + n_valid_rows - 1u;
    uint lo_min = (p.window > 0u && pos_lo + 1u > p.window) ? (pos_lo + 1u - p.window) : 0u;

    const float scale = rsqrt(128.0f);
    const float LOG2E = 1.4426950408889634f;
    threadgroup half* p_tile = reinterpret_cast<threadgroup half*>(&smem.loop.s[0][0]);

    for (uint key_base = lo_min; key_base <= pos_hi; key_base += 32u) {
        uint tile_keys = min(32u, pos_hi - key_base + 1u);
        uint key_hi = key_base + tile_keys - 1u;

        for (uint idx = tid; idx < 1024u; idx += 192u) {
            uint k_off = idx >> 5;
            uint d4 = idx & 31u;
            half4 kh = half4(0.0h);
            if (k_off < tile_keys) {
                uint key = key_base + k_off;
                uint cell = key % p.cap;
                size_t sc_idx = size_t(cell) * 8u + kvh;
                kh = *reinterpret_cast<device const half4*>(k_cache + sc_idx * 128u + d4 * 4u);
            }
            *reinterpret_cast<threadgroup half4*>(&smem.loop.kv[k_off][d4 * 4u]) = kh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        for (uint nb = 0u; nb < 4u; ++nb) {
            s_acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0u; kd < 16u; ++kd) {
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &smem.loop.kv[nb * 8u][kd * 8u], 136u, 0, true);
                simdgroup_multiply_accumulate(s_acc[nb], q_frag[kd], k_frag, s_acc[nb]);
            }
        }
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_store(s_acc[nb], &smem.loop.s[sg * 8u][nb * 8u], 36u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool has_rel = (pos_lo < key_hi + 1024u);
        bool full_interior = (n_valid_rows == 16u) && (key_hi <= pos_lo) &&
            (p.window == 0u || pos_hi + 1u <= p.window || key_base >= pos_hi + 1u - p.window);

        half w_h[8] = { 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h };
        if (my_valid) {
            float sc[8];
            float local_max = -INFINITY;
            if (full_interior && !has_rel) {
                for (uint k = 0u; k < 8u; ++k) {
                    float val = smem.loop.s[my_qvec][sub * 8u + k] * scale;
                    sc[k] = val;
                    local_max = max(local_max, val);
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = sub * 8u + k;
                    uint key = key_base + c;
                    if (c < tile_keys && key <= my_pos &&
                        (p.window == 0u || my_pos + 1u <= p.window || key >= my_pos + 1u - p.window)) {
                        float val = smem.loop.s[my_qvec][c] * scale;
                        if (has_rel) {
                            uint dist = my_pos - key;
                            if (dist < 1024u) {
                                float rb = 0.0f;
                                for (uint d = 0u; d < 16u; ++d) {
                                    rb += r_vec[d] * rel_table[size_t(d) * 1024u + dist];
                                }
                                val += rb;
                            }
                        }
                        sc[k] = val;
                        local_max = max(local_max, val);
                    } else {
                        sc[k] = -INFINITY;
                    }
                }
            }
            local_max = max(local_max, simd_shuffle_xor(local_max, 1));
            local_max = max(local_max, simd_shuffle_xor(local_max, 2));

            float mn = max(m_row, local_max);
            float corr = exp2((m_row - mn) * LOG2E);
            if (sub == 0u) corr_sm[my_qvec] = corr;

            float local_sum = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float w = (sc[k] > -1e30f) ? exp2((sc[k] - mn) * LOG2E) : 0.0f;
                local_sum += w;
                w_h[k] = half(w);
            }
            local_sum += simd_shuffle_xor(local_sum, 1);
            local_sum += simd_shuffle_xor(local_sum, 2);

            l_row = l_row * corr + local_sum;
            m_row = mn;
        } else {
            if (sub == 0u) corr_sm[my_qvec] = 1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        *reinterpret_cast<threadgroup half4*>(&p_tile[my_qvec * 72u + sub * 8u])      = half4(w_h[0], w_h[1], w_h[2], w_h[3]);
        *reinterpret_cast<threadgroup half4*>(&p_tile[my_qvec * 72u + sub * 8u + 4u]) = half4(w_h[4], w_h[5], w_h[6], w_h[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float c0 = corr_sm[sg * 8u + r0];
        float c1 = corr_sm[sg * 8u + r1];
        for (uint kd = 0u; kd < 16u; ++kd) {
            o_acc[kd].thread_elements()[0] *= c0;
            o_acc[kd].thread_elements()[1] *= c1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 192u) {
            uint k_off = idx >> 5;
            uint d4 = idx & 31u;
            half4 vh = half4(0.0h);
            if (k_off < tile_keys) {
                uint key = key_base + k_off;
                uint cell = key % p.cap;
                size_t sc_idx = size_t(cell) * 8u + kvh;
                vh = *reinterpret_cast<device const half4*>(v_cache + sc_idx * 128u + d4 * 4u);
            }
            *reinterpret_cast<threadgroup half4*>(&smem.loop.kv[k_off][d4 * 4u]) = vh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_half8x8 p_frag;
            simdgroup_load(p_frag, &p_tile[sg * 8u * 72u + nb * 8u], 72u);
            for (uint kd = 0u; kd < 16u; ++kd) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &smem.loop.kv[nb * 8u][kd * 8u], 136u);
                simdgroup_multiply_accumulate(o_acc[kd], p_frag, v_frag, o_acc[kd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub == 0u) l_sm[my_qvec] = l_row;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        for (uint k4 = 0u; k4 < 4u; ++k4) {
            simdgroup_store(o_acc[chunk * 4u + k4], &smem.loop.s[sg * 8u][k4 * 8u], 36u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_valid) {
            float inv_l = 1.0f / l_sm[my_qvec];
            size_t out_off = size_t(my_row) * 3072u + size_t(my_h) * 128u + chunk * 32u + sub * 8u;
            float4 o0 = *reinterpret_cast<threadgroup float4*>(&smem.loop.s[my_qvec][sub * 8u]);
            float4 o1 = *reinterpret_cast<threadgroup float4*>(&smem.loop.s[my_qvec][sub * 8u + 4u]);
            float4 g0 = *reinterpret_cast<device const float4*>(gate_attn + out_off);
            float4 g1 = *reinterpret_cast<device const float4*>(gate_attn + out_off + 4u);
            float4 s0 = 1.0f / (1.0f + exp(-g0));
            float4 s1 = 1.0f / (1.0f + exp(-g1));
            *reinterpret_cast<device float4*>(out + out_off)      = (o0 * inv_l) * s0;
            *reinterpret_cast<device float4*>(out + out_off + 4u) = (o1 * inv_l) * s1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 47. G32: Split-K Global Decode Attention (S=16 splits, FP16 & Q8 KV)
//     Scratch layout per (row, h, s): 130 floats [m_s, l_s, acc_s[128]]
//     Pass 1: grid=(24 * 16, B, 1), threads=(32, 1, 1)
//     Pass 2: grid=(24, B, 1),      threads=(32, 1, 1)
// ============================================================================
inline void splitk_rel_bias_gqa3(device const float* rel_table, uint dist, uint lane,
                                   float r0, float r1, float r2,
                                   thread float& sc0, thread float& sc1, thread float& sc2) {
    float rv = (lane < 16u) ? rel_table[size_t(lane) * 1024u + dist] : 0.0f;
    sc0 += simd_sum(r0 * rv);
    sc1 += simd_sum(r1 * rv);
    sc2 += simd_sum(r2 * rv);
}

inline void splitk_gqa3_accum(float4 qv0, float4 qv1, float4 qv2,
                                float4 kv, float4 vv, float scale,
                                bool apply_rel, device const float* rel_table, uint dist, uint lane,
                                float r0, float r1, float r2,
                                thread float& m0, thread float& l0, thread float4& acc0,
                                thread float& m1, thread float& l1, thread float4& acc1,
                                thread float& m2, thread float& l2, thread float4& acc2) {
    float sc0 = simd_sum(dot(qv0, kv)) * scale;
    float sc1 = simd_sum(dot(qv1, kv)) * scale;
    float sc2 = simd_sum(dot(qv2, kv)) * scale;
    if (apply_rel) {
        splitk_rel_bias_gqa3(rel_table, dist, lane, r0, r1, r2, sc0, sc1, sc2);
    }

    float mn0 = max(m0, sc0); float c0 = (l0 > 0.0f) ? exp(m0 - mn0) : 0.0f; float w0 = exp(sc0 - mn0);
    float mn1 = max(m1, sc1); float c1 = (l1 > 0.0f) ? exp(m1 - mn1) : 0.0f; float w1 = exp(sc1 - mn1);
    float mn2 = max(m2, sc2); float c2 = (l2 > 0.0f) ? exp(m2 - mn2) : 0.0f; float w2 = exp(sc2 - mn2);

    l0 = l0 * c0 + w0; m0 = mn0; acc0 = acc0 * c0 + vv * w0;
    l1 = l1 * c1 + w1; m1 = mn1; acc1 = acc1 * c1 + vv * w1;
    l2 = l2 * c2 + w2; m2 = mn2; acc2 = acc2 * c2 + vv * w2;
}

inline void splitk_gqa3_tg_merge(
    device float* scratch, uint row, uint h0, uint s, uint simd_id, uint lane,
    float m0, float l0, float4 acc0,
    float m1, float l1, float4 acc1,
    float m2, float l2, float4 acc2,
    threadgroup float* sm_m, threadgroup float* sm_l, threadgroup float4* sm_acc
) {
    if (lane == 0u) {
        sm_m[0u * 4u + simd_id] = m0; sm_l[0u * 4u + simd_id] = l0;
        sm_m[1u * 4u + simd_id] = m1; sm_l[1u * 4u + simd_id] = l1;
        sm_m[2u * 4u + simd_id] = m2; sm_l[2u * 4u + simd_id] = l2;
    }
    sm_acc[(0u * 4u + simd_id) * 32u + lane] = acc0;
    sm_acc[(1u * 4u + simd_id) * 32u + lane] = acc1;
    sm_acc[(2u * 4u + simd_id) * 32u + lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id < 3u) {
        uint j = simd_id;
        float mg = max(max(sm_m[j * 4u + 0u], sm_m[j * 4u + 1u]),
                       max(sm_m[j * 4u + 2u], sm_m[j * 4u + 3u]));
        float lg = 0.0f;
        float4 ag = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            float lk = sm_l[j * 4u + k];
            if (lk > 0.0f) {
                float c = exp(sm_m[j * 4u + k] - mg);
                lg += lk * c;
                ag += sm_acc[(j * 4u + k) * 32u + lane] * c;
            }
        }
        size_t out_idx = ((size_t(row) * 24u + (h0 + j)) * 16u + s) * 130u;
        if (lane == 0u) {
            scratch[out_idx + 0u] = mg;
            scratch[out_idx + 1u] = lg;
        }
        *reinterpret_cast<device float4*>(scratch + out_idx + 2u + lane * 4u) = ag;
    }
}

kernel void attn_splitk_f16_pass1(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* rel_table [[buffer(3)]],
    device const half* k_cache    [[buffer(4)]], // [cap, 8, 128]
    device const half* v_cache    [[buffer(5)]], // [cap, 8, 128]
    device float* scratch         [[buffer(6)]], // [B, 24, 16, 130]
    constant AttnDecodeParams& p  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x >> 4;
    uint s = tgid.x & 15u;
    uint h0 = kvh * 3u;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint total_keys = pos + 1u - lo;
    uint chunk = (total_keys + 15u) >> 4;
    uint key_lo = lo + s * chunk;
    uint key_hi = min(pos + 1u, key_lo + chunk);

    uint sub_total = (key_hi > key_lo) ? (key_hi - key_lo) : 0u;
    uint sub_chunk = (sub_total + 3u) >> 2;
    uint sub_lo = key_lo + simd_id * sub_chunk;
    uint sub_hi = min(key_hi, sub_lo + sub_chunk);

    bool is_first = (s == 0u && simd_id == 0u);
    float m0 = is_first ? sink[size_t(row) * 24u + h0 + 0u] : -INFINITY;
    float m1 = is_first ? sink[size_t(row) * 24u + h0 + 1u] : -INFINITY;
    float m2 = is_first ? sink[size_t(row) * 24u + h0 + 2u] : -INFINITY;
    float l0 = is_first ? 1.0f : 0.0f;
    float l1 = l0, l2 = l0;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f);

    if (sub_lo < sub_hi) {
        size_t q_base = size_t(row) * 3072u + size_t(h0) * 128u + lane * 4u;
        size_t r_base = size_t(row) * 384u  + size_t(h0) * 16u;
        float4 qv0 = *reinterpret_cast<device const float4*>(q + q_base);
        float4 qv1 = *reinterpret_cast<device const float4*>(q + q_base + 128u);
        float4 qv2 = *reinterpret_cast<device const float4*>(q + q_base + 256u);
        float r0 = (lane < 16u) ? r[r_base + lane] : 0.0f;
        float r1 = (lane < 16u) ? r[r_base + 16u + lane] : 0.0f;
        float r2 = (lane < 16u) ? r[r_base + 32u + lane] : 0.0f;
        float scale = rsqrt(128.0f);

        uint cell = sub_lo % p.cap;
        bool has_rel = (pos - (sub_hi - 1u) < 1024u);
        if (!has_rel) {
            for (uint key = sub_lo; key < sub_hi; ++key) {
                size_t kv_off = (size_t(cell) * 8u + kvh) * 128u + lane * 4u;
                half4 kh = *reinterpret_cast<device const half4*>(k_cache + kv_off);
                half4 vh = *reinterpret_cast<device const half4*>(v_cache + kv_off);
                splitk_gqa3_accum(qv0, qv1, qv2, float4(kh), float4(vh), scale,
                                  false, rel_table, 0u, lane, r0, r1, r2,
                                  m0, l0, acc0, m1, l1, acc1, m2, l2, acc2);
                if (++cell == p.cap) cell = 0u;
            }
        } else {
            for (uint key = sub_lo; key < sub_hi; ++key) {
                size_t kv_off = (size_t(cell) * 8u + kvh) * 128u + lane * 4u;
                half4 kh = *reinterpret_cast<device const half4*>(k_cache + kv_off);
                half4 vh = *reinterpret_cast<device const half4*>(v_cache + kv_off);
                uint dist = pos - key;
                splitk_gqa3_accum(qv0, qv1, qv2, float4(kh), float4(vh), scale,
                                  dist < 1024u, rel_table, dist, lane, r0, r1, r2,
                                  m0, l0, acc0, m1, l1, acc1, m2, l2, acc2);
                if (++cell == p.cap) cell = 0u;
            }
        }
    }

    threadgroup float  sm_m[12];
    threadgroup float  sm_l[12];
    threadgroup float4 sm_acc[12 * 32];
    splitk_gqa3_tg_merge(scratch, row, h0, s, simd_id, lane,
                         m0, l0, acc0, m1, l1, acc1, m2, l2, acc2,
                         sm_m, sm_l, sm_acc);
}

kernel void attn_splitk_q8_pass1(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* rel_table [[buffer(3)]],
    device const char* k_cache    [[buffer(4)]], // [cap, 8, 128] int8
    device const char* v_cache    [[buffer(5)]], // [cap, 8, 128] int8
    device const half* k_scale    [[buffer(6)]], // [cap, 8] half
    device const half* v_scale    [[buffer(7)]], // [cap, 8] half
    device float* scratch         [[buffer(8)]], // [B, 24, 16, 130]
    constant AttnDecodeParams& p  [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x >> 4;
    uint s = tgid.x & 15u;
    uint h0 = kvh * 3u;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint total_keys = pos + 1u - lo;
    uint chunk = (total_keys + 15u) >> 4;
    uint key_lo = lo + s * chunk;
    uint key_hi = min(pos + 1u, key_lo + chunk);

    uint sub_total = (key_hi > key_lo) ? (key_hi - key_lo) : 0u;
    uint sub_chunk = (sub_total + 3u) >> 2;
    uint sub_lo = key_lo + simd_id * sub_chunk;
    uint sub_hi = min(key_hi, sub_lo + sub_chunk);

    bool is_first = (s == 0u && simd_id == 0u);
    float m0 = is_first ? sink[size_t(row) * 24u + h0 + 0u] : -INFINITY;
    float m1 = is_first ? sink[size_t(row) * 24u + h0 + 1u] : -INFINITY;
    float m2 = is_first ? sink[size_t(row) * 24u + h0 + 2u] : -INFINITY;
    float l0 = is_first ? 1.0f : 0.0f;
    float l1 = l0, l2 = l0;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f);

    if (sub_lo < sub_hi) {
        size_t q_base = size_t(row) * 3072u + size_t(h0) * 128u + lane * 4u;
        size_t r_base = size_t(row) * 384u  + size_t(h0) * 16u;
        float4 qv0 = *reinterpret_cast<device const float4*>(q + q_base);
        float4 qv1 = *reinterpret_cast<device const float4*>(q + q_base + 128u);
        float4 qv2 = *reinterpret_cast<device const float4*>(q + q_base + 256u);
        float r0 = (lane < 16u) ? r[r_base + lane] : 0.0f;
        float r1 = (lane < 16u) ? r[r_base + 16u + lane] : 0.0f;
        float r2 = (lane < 16u) ? r[r_base + 32u + lane] : 0.0f;
        float scale = rsqrt(128.0f);

        uint cell = sub_lo % p.cap;
        bool has_rel = (pos - (sub_hi - 1u) < 1024u);
        if (!has_rel) {
            for (uint key = sub_lo; key < sub_hi; ++key) {
                size_t sc_idx = size_t(cell) * 8u + kvh;
                char4 kq = *reinterpret_cast<device const char4*>(k_cache + sc_idx * 128u + lane * 4u);
                char4 vq = *reinterpret_cast<device const char4*>(v_cache + sc_idx * 128u + lane * 4u);
                float4 kv = float4(kq) * float(k_scale[sc_idx]);
                float4 vv = float4(vq) * float(v_scale[sc_idx]);
                splitk_gqa3_accum(qv0, qv1, qv2, kv, vv, scale,
                                  false, rel_table, 0u, lane, r0, r1, r2,
                                  m0, l0, acc0, m1, l1, acc1, m2, l2, acc2);
                if (++cell == p.cap) cell = 0u;
            }
        } else {
            for (uint key = sub_lo; key < sub_hi; ++key) {
                size_t sc_idx = size_t(cell) * 8u + kvh;
                char4 kq = *reinterpret_cast<device const char4*>(k_cache + sc_idx * 128u + lane * 4u);
                char4 vq = *reinterpret_cast<device const char4*>(v_cache + sc_idx * 128u + lane * 4u);
                float4 kv = float4(kq) * float(k_scale[sc_idx]);
                float4 vv = float4(vq) * float(v_scale[sc_idx]);
                uint dist = pos - key;
                splitk_gqa3_accum(qv0, qv1, qv2, kv, vv, scale,
                                  dist < 1024u, rel_table, dist, lane, r0, r1, r2,
                                  m0, l0, acc0, m1, l1, acc1, m2, l2, acc2);
                if (++cell == p.cap) cell = 0u;
            }
        }
    }

    threadgroup float  sm_m[12];
    threadgroup float  sm_l[12];
    threadgroup float4 sm_acc[12 * 32];
    splitk_gqa3_tg_merge(scratch, row, h0, s, simd_id, lane,
                         m0, l0, acc0, m1, l1, acc1, m2, l2, acc2,
                         sm_m, sm_l, sm_acc);
}

kernel void attn_splitk_reduce(
    device const float* scratch   [[buffer(0)]], // [B, 24, 16, 130]
    device const float* gate_attn [[buffer(1)]], // [B, 24, 128]
    device float* out             [[buffer(2)]], // [B, 24, 128]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    size_t base = (size_t(row) * 24u + h) * 16u * 130u;

    float m = scratch[base + 0u];
    float l = scratch[base + 1u];
    float4 acc = *reinterpret_cast<device const float4*>(scratch + base + 2u + lane * 4u);

    for (uint s = 1u; s < 16u; ++s) {
        size_t s_off = base + size_t(s) * 130u;
        float m_s = scratch[s_off + 0u];
        float l_s = scratch[s_off + 1u];
        if (l_s > 0.0f) {
            float4 acc_s = *reinterpret_cast<device const float4*>(scratch + s_off + 2u + lane * 4u);
            float mn = max(m, m_s);
            float ca = (l > 0.0f) ? exp(m - mn) : 0.0f;
            float cb = exp(m_s - mn);
            l = l * ca + l_s * cb;
            acc = acc * ca + acc_s * cb;
            m = mn;
        }
    }

    size_t q_base = size_t(row) * 3072u + size_t(h) * 128u;
    float4 gv = *reinterpret_cast<device const float4*>(gate_attn + q_base + lane * 4u);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + q_base + lane * 4u) = (acc / l) * sig;
}

// ============================================================================
// 45. Inkling 2 FWHT-128 + Symmetric INT4 KV-Cache Kernels
//     64 B/head (2 bytes per lane for 4 packed INT4 [-7..+7] values, bias +8)
//     Applies normalized 128-pt FWHT across Q and K; keeps V in value space.
// ============================================================================

inline float4 fwht128_simd(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        float4 p = float4(
            simd_shuffle_xor(v.x, mask),
            simd_shuffle_xor(v.y, mask),
            simd_shuffle_xor(v.z, mask),
            simd_shuffle_xor(v.w, mask)
        );
        v = ((lane & mask) == 0u) ? (v + p) : (p - v);
    }
    return v * rsqrt(128.0f);
}

inline float4 ink_unpack_q4(uchar2 p, float sc) {
    int q0 = int(p.x & 0xFu) - 8;
    int q1 = int(p.x >> 4) - 8;
    int q2 = int(p.y & 0xFu) - 8;
    int q3 = int(p.y >> 4) - 8;
    return float4(float(q0), float(q1), float(q2), float(q3)) * sc;
}

kernel void attn_prepare_q4_f32(
    device const float* yq      [[buffer(0)]],
    device const float* yk      [[buffer(1)]],
    device const float* yv      [[buffer(2)]],
    device const float* yr      [[buffer(3)]],
    device const float* k_taps  [[buffer(4)]],
    device const float* v_taps  [[buffer(5)]],
    device const float* k_dt    [[buffer(6)]],
    device const float* v_dt    [[buffer(7)]],
    device const float* q_scale [[buffer(8)]],
    device const float* r_scale [[buffer(9)]],
    device float* k_ring        [[buffer(10)]],
    device float* v_ring        [[buffer(11)]],
    device uchar* k_cache       [[buffer(12)]], // [cap, 8, 64] packed INT4
    device uchar* v_cache       [[buffer(13)]], // [cap, 8, 64] packed INT4
    device half* k_scale        [[buffer(14)]], // [cap, 8] half
    device half* v_scale        [[buffer(15)]], // [cap, 8] half
    device float* q_out         [[buffer(16)]],
    device float* r_out         [[buffer(17)]],
    constant AttnPrepParams& p  [[buffer(18)]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint ring_start = (p.B > 16u) ? (p.B - 16u) : 0u;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device float* ring = which ? v_ring : k_ring;
        device uchar* cache = which ? v_cache : k_cache;
        device half* scales = which ? v_scale : k_scale;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 a1 = (p.pos >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 1u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a2 = (p.pos >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 2u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a3 = (p.pos >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 3u) & 15u) * 1024u + c0) : float4(0.0f);

        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            uint cell = pr % p.cap;
            float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
            float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);

            float4 tps[4] = { tp0, tp1, tp2, tp3 };
            float val[4];
            for (uint u = 0u; u < 4u; ++u) {
                float4 tp = tps[u];
                float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
                float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                            fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                            fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                                (p.full ? (tp.x + dt.w) : tp.x) * x3)));
                val[u] = (acc + x0) * inv_k;
            }
            float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
            ss = simd_sum(ss);
            float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                    : rsqrt(ss / 128.0f + p.eps);

            float4 vf = float4(val[0], val[1], val[2], val[3]) * f;
            if (which == 0u) vf = fwht128_simd(vf, lane);
            float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
            float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int4 qi = int4(clamp(rint(vf * inv_sc), -7.0f, 7.0f)) + 8;
            uchar2 packed = uchar2(
                uchar((qi.x & 0xF) | ((qi.y & 0xF) << 4)),
                uchar((qi.z & 0xF) | ((qi.w & 0xF) << 4))
            );
            *reinterpret_cast<device uchar2*>(cache + (size_t(cell) * 8u + w) * 64u + lane * 2u) = packed;
            if (lane == 0u) scales[size_t(cell) * 8u + w] = half(sc);

            if (r >= ring_start) {
                *reinterpret_cast<device float4*>(ring + size_t(pr & 15u) * 1024u + c0) = a0;
            }
            a3 = a2;
            a2 = a1;
            a1 = a0;
        }
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

            float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
            float ss = simd_sum(dot(qv, qv));
            float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
            *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = fwht128_simd(qv * fq, lane);

            float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
            float rs = simd_sum(rv * rv);
            float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
        }
    }
}

kernel void attn_prepare_q4_par_f32(
    device const float* yq      [[buffer(0)]],
    device const float* yk      [[buffer(1)]],
    device const float* yv      [[buffer(2)]],
    device const float* yr      [[buffer(3)]],
    device const float* k_taps  [[buffer(4)]],
    device const float* v_taps  [[buffer(5)]],
    device const float* k_dt    [[buffer(6)]],
    device const float* v_dt    [[buffer(7)]],
    device const float* q_scale [[buffer(8)]],
    device const float* r_scale [[buffer(9)]],
    device const float* k_ring  [[buffer(10)]],
    device const float* v_ring  [[buffer(11)]],
    device uchar* k_cache       [[buffer(12)]], // [cap, 8, 64] packed INT4
    device uchar* v_cache       [[buffer(13)]], // [cap, 8, 64] packed INT4
    device half* k_scale        [[buffer(14)]], // [cap, 8] half
    device half* v_scale        [[buffer(15)]], // [cap, 8] half
    device float* q_out         [[buffer(16)]],
    device float* r_out         [[buffer(17)]],
    constant AttnPrepParams& p  [[buffer(18)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    if (r >= p.B) return;
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint pr = p.pos + r;
    uint cell = pr % p.cap;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device const float* ring = which ? v_ring : k_ring;
        device uchar* cache = which ? v_cache : k_cache;
        device half* scales = which ? v_scale : k_scale;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
        float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);
        float4 a1 = (r >= 1u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 1u) * 1024u + c0)
                              : ((pr >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 1u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a2 = (r >= 2u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 2u) * 1024u + c0)
                              : ((pr >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 2u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a3 = (r >= 3u) ? *reinterpret_cast<device const float4*>(y_in + size_t(r - 3u) * 1024u + c0)
                              : ((pr >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 3u) & 15u) * 1024u + c0) : float4(0.0f));

        float4 tps[4] = { tp0, tp1, tp2, tp3 };
        float val[4];
        for (uint u = 0u; u < 4u; ++u) {
            float4 tp = tps[u];
            float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
            float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                        fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                        fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                            (p.full ? (tp.x + dt.w) : tp.x) * x3)));
            val[u] = (acc + x0) * inv_k;
        }
        float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
        ss = simd_sum(ss);
        float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                : rsqrt(ss / 128.0f + p.eps);

        float4 vf = float4(val[0], val[1], val[2], val[3]) * f;
        if (which == 0u) vf = fwht128_simd(vf, lane);
        float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
        float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        int4 qi = int4(clamp(rint(vf * inv_sc), -7.0f, 7.0f)) + 8;
        uchar2 packed = uchar2(
            uchar((qi.x & 0xF) | ((qi.y & 0xF) << 4)),
            uchar((qi.z & 0xF) | ((qi.w & 0xF) << 4))
        );
        *reinterpret_cast<device uchar2*>(cache + (size_t(cell) * 8u + w) * 64u + lane * 2u) = packed;
        if (lane == 0u) scales[size_t(cell) * 8u + w] = half(sc);
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

        float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
        float ss = simd_sum(dot(qv, qv));
        float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
        *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = fwht128_simd(qv * fq, lane);

        float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
        float rs = simd_sum(rv * rv);
        float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
        if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
    }
}

kernel void attn_decode_q4_f32(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* gate_attn [[buffer(3)]],
    device const float* rel_table [[buffer(4)]],
    device const uchar* k_cache   [[buffer(5)]], // [cap, 8, 64] packed INT4
    device const uchar* v_cache   [[buffer(6)]], // [cap, 8, 64] packed INT4
    device const half* k_scale    [[buffer(7)]], // [cap, 8] half
    device const half* v_scale    [[buffer(8)]], // [cap, 8] half
    device float* out             [[buffer(9)]],
    constant AttnDecodeParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint kvh = h / 3u;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    size_t q_base = size_t(row) * 3072u + size_t(h) * 128u;
    size_t r_base = size_t(row) * 384u  + size_t(h) * 16u;
    float4 qv = *reinterpret_cast<device const float4*>(q + q_base + lane * 4u);
    float r_lane = (lane < 16u) ? r[r_base + lane] : 0.0f;

    float scale = rsqrt(128.0f);
    float m = sink[size_t(row) * 24u + h];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    uint cell = lo % p.cap;
    for (uint key = lo; key <= pos; ++key) {
        size_t sc_idx = size_t(cell) * 8u + kvh;
        uchar2 kq = *reinterpret_cast<device const uchar2*>(k_cache + sc_idx * 64u + lane * 2u);
        float4 kv = ink_unpack_q4(kq, float(k_scale[sc_idx]));
        float sc = simd_sum(dot(qv, kv)) * scale;

        uint dist = pos - key;
        if (dist < 1024u) {
            float rb = (lane < 16u) ? (r_lane * rel_table[size_t(lane) * 1024u + dist]) : 0.0f;
            sc += simd_sum(rb);
        }

        float mn = max(m, sc);
        float corr = exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;

        uchar2 vq = *reinterpret_cast<device const uchar2*>(v_cache + sc_idx * 64u + lane * 2u);
        float4 vv = ink_unpack_q4(vq, float(v_scale[sc_idx]));
        acc = acc * corr + vv * w;
        m = mn;
        if (++cell == p.cap) cell = 0u;
    }

    float4 gv = *reinterpret_cast<device const float4*>(gate_attn + q_base + lane * 4u);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + q_base + lane * 4u) = (acc / l) * sig;
}

kernel void attn_prefill_q4_f32(
    device const float* q         [[buffer(0)]],  // [B, 24, 128]
    device const float* r         [[buffer(1)]],  // [B, 24, 16]
    device const float* sink      [[buffer(2)]],  // [B, 24]
    device const float* gate_attn [[buffer(3)]],  // [B, 24, 128]
    device const float* rel_table [[buffer(4)]],  // [16, 1024]
    device const uchar* k_cache   [[buffer(5)]],  // [cap, 8, 64] packed INT4
    device const uchar* v_cache   [[buffer(6)]],  // [cap, 8, 64] packed INT4
    device const half* k_scale    [[buffer(7)]],  // [cap, 8] half
    device const half* v_scale    [[buffer(8)]],  // [cap, 8] half
    device float* out             [[buffer(9)]],  // [B, 24, 128]
    constant AttnPrefillParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint row_base = tgid.y * 16u;
    if (row_base >= p.B) return;

    union AttnPrefillSmem {
        half q[48][136];
        struct {
            half kv[32][136];
            float s[48][36];
        } loop;
    };
    threadgroup AttnPrefillSmem smem;
    threadgroup float l_sm[48];
    threadgroup float corr_sm[48];

    for (uint i = tid; i < 1536u; i += 192u) {
        uint q_vec = i >> 5;
        uint d4 = i & 31u;
        uint r_loc = q_vec / 3u;
        uint h_loc = q_vec % 3u;
        uint row = row_base + r_loc;
        uint h = kvh * 3u + h_loc;
        half4 qh = half4(0.0h);
        if (row < p.B) {
            float4 qv = *reinterpret_cast<device const float4*>(
                q + size_t(row) * 3072u + size_t(h) * 128u + d4 * 4u);
            qh = half4(qv);
        }
        *reinterpret_cast<threadgroup half4*>(&smem.q[q_vec][d4 * 4u]) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[16];
    for (uint kd = 0u; kd < 16u; ++kd) {
        simdgroup_load(q_frag[kd], &smem.q[sg * 8u][kd * 8u], 136u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        smem.loop.s[tid >> 3][tid & 7u] = float(tid >> 3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_frag;
    simdgroup_load(id_frag, &smem.loop.s[0][0], 36u);
    uint r0 = uint(id_frag.thread_elements()[0]);
    uint r1 = uint(id_frag.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_sg = lane >> 2;
    uint sub  = lane & 3u;
    uint my_qvec = sg * 8u + r_sg;
    uint my_rloc = my_qvec / 3u;
    uint my_hloc = my_qvec % 3u;
    uint my_row  = row_base + my_rloc;
    uint my_h    = kvh * 3u + my_hloc;
    uint my_pos  = p.pos + my_row;
    bool my_valid = (my_row < p.B);

    float m_row = my_valid ? sink[size_t(my_row) * 24u + my_h] : 0.0f;
    float l_row = 1.0f;
    float r_vec[16];
    if (my_valid) {
        size_t r_off = size_t(my_row) * 384u + size_t(my_h) * 16u;
        float4 r0v = *reinterpret_cast<device const float4*>(r + r_off);
        float4 r1v = *reinterpret_cast<device const float4*>(r + r_off + 4u);
        float4 r2v = *reinterpret_cast<device const float4*>(r + r_off + 8u);
        float4 r3v = *reinterpret_cast<device const float4*>(r + r_off + 12u);
        r_vec[0] = r0v.x; r_vec[1] = r0v.y; r_vec[2] = r0v.z; r_vec[3] = r0v.w;
        r_vec[4] = r1v.x; r_vec[5] = r1v.y; r_vec[6] = r1v.z; r_vec[7] = r1v.w;
        r_vec[8] = r2v.x; r_vec[9] = r2v.y; r_vec[10] = r2v.z; r_vec[11] = r2v.w;
        r_vec[12] = r3v.x; r_vec[13] = r3v.y; r_vec[14] = r3v.z; r_vec[15] = r3v.w;
    }

    simdgroup_float8x8 o_acc[16];
    for (uint kd = 0u; kd < 16u; ++kd) {
        o_acc[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint n_valid_rows = min(16u, p.B - row_base);
    uint pos_lo = p.pos + row_base;
    uint pos_hi = p.pos + row_base + n_valid_rows - 1u;
    uint lo_min = (p.window > 0u && pos_lo + 1u > p.window) ? (pos_lo + 1u - p.window) : 0u;

    const float scale = rsqrt(128.0f);
    const float LOG2E = 1.4426950408889634f;
    threadgroup half* p_tile = reinterpret_cast<threadgroup half*>(&smem.loop.s[0][0]);

    for (uint key_base = lo_min; key_base <= pos_hi; key_base += 32u) {
        uint tile_keys = min(32u, pos_hi - key_base + 1u);
        uint key_hi = key_base + tile_keys - 1u;

        for (uint idx = tid; idx < 1024u; idx += 192u) {
            uint k_off = idx >> 5;
            uint d4 = idx & 31u;
            half4 kh = half4(0.0h);
            if (k_off < tile_keys) {
                uint key = key_base + k_off;
                uint cell = key % p.cap;
                size_t sc_idx = size_t(cell) * 8u + kvh;
                uchar2 kq = *reinterpret_cast<device const uchar2*>(k_cache + sc_idx * 64u + d4 * 2u);
                kh = half4(ink_unpack_q4(kq, float(k_scale[sc_idx])));
            }
            *reinterpret_cast<threadgroup half4*>(&smem.loop.kv[k_off][d4 * 4u]) = kh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        for (uint nb = 0u; nb < 4u; ++nb) {
            s_acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0u; kd < 16u; ++kd) {
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &smem.loop.kv[nb * 8u][kd * 8u], 136u, 0, true);
                simdgroup_multiply_accumulate(s_acc[nb], q_frag[kd], k_frag, s_acc[nb]);
            }
        }
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_store(s_acc[nb], &smem.loop.s[sg * 8u][nb * 8u], 36u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool has_rel = (pos_lo < key_hi + 1024u);
        bool full_interior = (n_valid_rows == 16u) && (key_hi <= pos_lo) &&
            (p.window == 0u || pos_hi + 1u <= p.window || key_base >= pos_hi + 1u - p.window);

        half w_h[8] = { 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h };
        if (my_valid) {
            float sc[8];
            float local_max = -INFINITY;
            if (full_interior && !has_rel) {
                for (uint k = 0u; k < 8u; ++k) {
                    float val = smem.loop.s[my_qvec][sub * 8u + k] * scale;
                    sc[k] = val;
                    local_max = max(local_max, val);
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = sub * 8u + k;
                    uint key = key_base + c;
                    if (c < tile_keys && key <= my_pos &&
                        (p.window == 0u || my_pos + 1u <= p.window || key >= my_pos + 1u - p.window)) {
                        float val = smem.loop.s[my_qvec][c] * scale;
                        if (has_rel) {
                            uint dist = my_pos - key;
                            if (dist < 1024u) {
                                float rb = 0.0f;
                                for (uint d = 0u; d < 16u; ++d) {
                                    rb += r_vec[d] * rel_table[size_t(d) * 1024u + dist];
                                }
                                val += rb;
                            }
                        }
                        sc[k] = val;
                        local_max = max(local_max, val);
                    } else {
                        sc[k] = -INFINITY;
                    }
                }
            }
            local_max = max(local_max, simd_shuffle_xor(local_max, 1));
            local_max = max(local_max, simd_shuffle_xor(local_max, 2));

            float mn = max(m_row, local_max);
            float corr = exp2((m_row - mn) * LOG2E);
            if (sub == 0u) corr_sm[my_qvec] = corr;

            float local_sum = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float w = (sc[k] > -1e30f) ? exp2((sc[k] - mn) * LOG2E) : 0.0f;
                local_sum += w;
                w_h[k] = half(w);
            }
            local_sum += simd_shuffle_xor(local_sum, 1);
            local_sum += simd_shuffle_xor(local_sum, 2);

            l_row = l_row * corr + local_sum;
            m_row = mn;
        } else {
            if (sub == 0u) corr_sm[my_qvec] = 1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        *reinterpret_cast<threadgroup half4*>(&p_tile[my_qvec * 72u + sub * 8u])      = half4(w_h[0], w_h[1], w_h[2], w_h[3]);
        *reinterpret_cast<threadgroup half4*>(&p_tile[my_qvec * 72u + sub * 8u + 4u]) = half4(w_h[4], w_h[5], w_h[6], w_h[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float c0 = corr_sm[sg * 8u + r0];
        float c1 = corr_sm[sg * 8u + r1];
        for (uint kd = 0u; kd < 16u; ++kd) {
            o_acc[kd].thread_elements()[0] *= c0;
            o_acc[kd].thread_elements()[1] *= c1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 192u) {
            uint k_off = idx >> 5;
            uint d4 = idx & 31u;
            half4 vh = half4(0.0h);
            if (k_off < tile_keys) {
                uint key = key_base + k_off;
                uint cell = key % p.cap;
                size_t sc_idx = size_t(cell) * 8u + kvh;
                uchar2 vq = *reinterpret_cast<device const uchar2*>(v_cache + sc_idx * 64u + d4 * 2u);
                vh = half4(ink_unpack_q4(vq, float(v_scale[sc_idx])));
            }
            *reinterpret_cast<threadgroup half4*>(&smem.loop.kv[k_off][d4 * 4u]) = vh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_half8x8 p_frag;
            simdgroup_load(p_frag, &p_tile[sg * 8u * 72u + nb * 8u], 72u);
            for (uint kd = 0u; kd < 16u; ++kd) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &smem.loop.kv[nb * 8u][kd * 8u], 136u);
                simdgroup_multiply_accumulate(o_acc[kd], p_frag, v_frag, o_acc[kd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub == 0u) l_sm[my_qvec] = l_row;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        for (uint k4 = 0u; k4 < 4u; ++k4) {
            simdgroup_store(o_acc[chunk * 4u + k4], &smem.loop.s[sg * 8u][k4 * 8u], 36u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_valid) {
            float inv_l = 1.0f / l_sm[my_qvec];
            size_t out_off = size_t(my_row) * 3072u + size_t(my_h) * 128u + chunk * 32u + sub * 8u;
            float4 o0 = *reinterpret_cast<threadgroup float4*>(&smem.loop.s[my_qvec][sub * 8u]);
            float4 o1 = *reinterpret_cast<threadgroup float4*>(&smem.loop.s[my_qvec][sub * 8u + 4u]);
            float4 g0 = *reinterpret_cast<device const float4*>(gate_attn + out_off);
            float4 g1 = *reinterpret_cast<device const float4*>(gate_attn + out_off + 4u);
            float4 s0 = 1.0f / (1.0f + exp(-g0));
            float4 s1 = 1.0f / (1.0f + exp(-g1));
            *reinterpret_cast<device float4*>(out + out_off)      = (o0 * inv_l) * s0;
            *reinterpret_cast<device float4*>(out + out_off + 4u) = (o1 * inv_l) * s1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attn_splitk_q4_pass1(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* rel_table [[buffer(3)]],
    device const uchar* k_cache   [[buffer(4)]], // [cap, 8, 64] packed INT4
    device const uchar* v_cache   [[buffer(5)]], // [cap, 8, 64] packed INT4
    device const half* k_scale    [[buffer(6)]], // [cap, 8] half
    device const half* v_scale    [[buffer(7)]], // [cap, 8] half
    device float* scratch         [[buffer(8)]], // [B, 24, 16, 130]
    constant AttnDecodeParams& p  [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x >> 4;
    uint s = tgid.x & 15u;
    uint h0 = kvh * 3u;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint total_keys = pos + 1u - lo;
    uint chunk = (total_keys + 15u) >> 4;
    uint key_lo = lo + s * chunk;
    uint key_hi = min(pos + 1u, key_lo + chunk);

    uint sub_total = (key_hi > key_lo) ? (key_hi - key_lo) : 0u;
    uint sub_chunk = (sub_total + 3u) >> 2;
    uint sub_lo = key_lo + simd_id * sub_chunk;
    uint sub_hi = min(key_hi, sub_lo + sub_chunk);

    bool is_first = (s == 0u && simd_id == 0u);
    float m0 = is_first ? sink[size_t(row) * 24u + h0 + 0u] : -INFINITY;
    float m1 = is_first ? sink[size_t(row) * 24u + h0 + 1u] : -INFINITY;
    float m2 = is_first ? sink[size_t(row) * 24u + h0 + 2u] : -INFINITY;
    float l0 = is_first ? 1.0f : 0.0f;
    float l1 = l0, l2 = l0;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f);

    if (sub_lo < sub_hi) {
        size_t q_base = size_t(row) * 3072u + size_t(h0) * 128u + lane * 4u;
        size_t r_base = size_t(row) * 384u  + size_t(h0) * 16u;
        float4 qv0 = *reinterpret_cast<device const float4*>(q + q_base);
        float4 qv1 = *reinterpret_cast<device const float4*>(q + q_base + 128u);
        float4 qv2 = *reinterpret_cast<device const float4*>(q + q_base + 256u);
        float r0 = (lane < 16u) ? r[r_base + lane] : 0.0f;
        float r1 = (lane < 16u) ? r[r_base + 16u + lane] : 0.0f;
        float r2 = (lane < 16u) ? r[r_base + 32u + lane] : 0.0f;
        float scale = rsqrt(128.0f);

        uint cell = sub_lo % p.cap;
        bool has_rel = (pos - (sub_hi - 1u) < 1024u);
        if (!has_rel) {
            for (uint key = sub_lo; key < sub_hi; ++key) {
                size_t sc_idx = size_t(cell) * 8u + kvh;
                uchar2 kq = *reinterpret_cast<device const uchar2*>(k_cache + sc_idx * 64u + lane * 2u);
                uchar2 vq = *reinterpret_cast<device const uchar2*>(v_cache + sc_idx * 64u + lane * 2u);
                float4 kv = ink_unpack_q4(kq, float(k_scale[sc_idx]));
                float4 vv = ink_unpack_q4(vq, float(v_scale[sc_idx]));
                splitk_gqa3_accum(qv0, qv1, qv2, kv, vv, scale,
                                  false, rel_table, 0u, lane, r0, r1, r2,
                                  m0, l0, acc0, m1, l1, acc1, m2, l2, acc2);
                if (++cell == p.cap) cell = 0u;
            }
        } else {
            for (uint key = sub_lo; key < sub_hi; ++key) {
                size_t sc_idx = size_t(cell) * 8u + kvh;
                uchar2 kq = *reinterpret_cast<device const uchar2*>(k_cache + sc_idx * 64u + lane * 2u);
                uchar2 vq = *reinterpret_cast<device const uchar2*>(v_cache + sc_idx * 64u + lane * 2u);
                float4 kv = ink_unpack_q4(kq, float(k_scale[sc_idx]));
                float4 vv = ink_unpack_q4(vq, float(v_scale[sc_idx]));
                uint dist = pos - key;
                splitk_gqa3_accum(qv0, qv1, qv2, kv, vv, scale,
                                  dist < 1024u, rel_table, dist, lane, r0, r1, r2,
                                  m0, l0, acc0, m1, l1, acc1, m2, l2, acc2);
                if (++cell == p.cap) cell = 0u;
            }
        }
    }

    threadgroup float  sm_m[12];
    threadgroup float  sm_l[12];
    threadgroup float4 sm_acc[12 * 32];
    splitk_gqa3_tg_merge(scratch, row, h0, s, simd_id, lane,
                         m0, l0, acc0, m1, l1, acc1, m2, l2, acc2,
                         sm_m, sm_l, sm_acc);
}


// =============================================================================
// Runtime Dual-Direction Refusal Ablation (per-visit orthogonal projection)
//   row[i] -= scale * (dot(row, d0) * d0[i] + dot(row, d1) * d1[i])
// Grid: B threadgroups x 256 threads (8 simdgroups).
// =============================================================================
struct Ablate2DirParams {
    uint D;
    uint B;
    float scale;
};

kernel void ablate_project_out_2dir_f32(
    device float* x [[buffer(0)]],
    device const float* dirs [[buffer(1)]],
    constant Ablate2DirParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.B) return;
    const uint D = p.D;
    device float* xr = x + size_t(row) * D;
    device const float* d0 = dirs;
    device const float* d1 = dirs + D;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = xr[i];
        sum0 = fma(v, d0[i], sum0);
        sum1 = fma(v, d1[i], sum1);
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup float sm_s0;
    threadgroup float sm_s1;
    if (lane == 0u) {
        sm0[sg] = sum0;
        sm1[sg] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float t0 = 0.0f;
        float t1 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            t0 += sm0[s];
            t1 += sm1[s];
        }
        sm_s0 = t0 * p.scale;
        sm_s1 = t1 * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float c0 = sm_s0;
    const float c1 = sm_s1;
    for (uint i = tid; i < D; i += 256u) {
        xr[i] -= fma(c0, d0[i], c1 * d1[i]);
    }
}

// ============================================================================
// 48. Inkling 2 Asymmetric K4V2 KV-Cache (Fermion-KV Balanced style)
//     K: FWHT-128 + Symmetric INT4 (64 B/head, k_scale: half [cap, 8])
//     V: Affine 2-bit (32 B/head = 1 byte per lane for 4 values, v_scale: half2(step, vmin) [cap, 8])
//     Total Global KV: 6.375 KB/tok (5.1x smaller than FP16 -> 131K in ~835 MiB!)
// ============================================================================
inline float4 ink_unpack_v2(uchar p, half2 sc_min) {
    float step = float(sc_min.x);
    float vmin = float(sc_min.y);
    return float4(
        fma(float( p        & 3u), step, vmin),
        fma(float((p >> 2u) & 3u), step, vmin),
        fma(float((p >> 4u) & 3u), step, vmin),
        fma(float((p >> 6u) & 3u), step, vmin)
    );
}

kernel void attn_prepare_k4v2_f32(
    device const float* yq      [[buffer(0)]],
    device const float* yk      [[buffer(1)]],
    device const float* yv      [[buffer(2)]],
    device const float* yr      [[buffer(3)]],
    device const float* k_taps  [[buffer(4)]],
    device const float* v_taps  [[buffer(5)]],
    device const float* k_dt    [[buffer(6)]],
    device const float* v_dt    [[buffer(7)]],
    device const float* q_scale [[buffer(8)]],
    device const float* r_scale [[buffer(9)]],
    device float* k_ring        [[buffer(10)]],
    device float* v_ring        [[buffer(11)]],
    device uchar* k_cache       [[buffer(12)]], // [cap, 8, 64] packed INT4
    device uchar* v_cache       [[buffer(13)]], // [cap, 8, 32] packed 2-bit
    device half* k_scale        [[buffer(14)]], // [cap, 8] half
    device half2* v_scale       [[buffer(15)]], // [cap, 8] half2(step, vmin)
    device float* q_out         [[buffer(16)]],
    device float* r_out         [[buffer(17)]],
    constant AttnPrepParams& p  [[buffer(18)]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint ring_start = (p.B > 16u) ? (p.B - 16u) : 0u;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device float* ring = which ? v_ring : k_ring;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 a1 = (p.pos >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 1u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a2 = (p.pos >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 2u) & 15u) * 1024u + c0) : float4(0.0f);
        float4 a3 = (p.pos >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((p.pos - 3u) & 15u) * 1024u + c0) : float4(0.0f);

        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            uint cell = pr % p.cap;
            float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
            float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);

            float4 tps[4] = { tp0, tp1, tp2, tp3 };
            float val[4];
            for (uint u = 0u; u < 4u; ++u) {
                float4 tp = tps[u];
                float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
                float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                            fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                            fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                                (p.full ? (tp.x + dt.w) : tp.x) * x3)));
                val[u] = (acc + x0) * inv_k;
            }
            float ss = val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3];
            ss = simd_sum(ss);
            float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                    : rsqrt(ss / 128.0f + p.eps);

            float4 vf = float4(val[0], val[1], val[2], val[3]) * f;
            if (which == 0u) {
                vf = fwht128_simd(vf, lane);
                float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
                float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
                float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int4 qi = int4(clamp(rint(vf * inv_sc), -7.0f, 7.0f)) + 8;
                uchar2 packed = uchar2(
                    uchar((qi.x & 0xF) | ((qi.y & 0xF) << 4)),
                    uchar((qi.z & 0xF) | ((qi.w & 0xF) << 4))
                );
                *reinterpret_cast<device uchar2*>(k_cache + (size_t(cell) * 8u + w) * 64u + lane * 2u) = packed;
                if (lane == 0u) k_scale[size_t(cell) * 8u + w] = half(sc);
            } else {
                float vmin = simd_min(min(min(vf.x, vf.y), min(vf.z, vf.w)));
                float vmax = simd_max(max(max(vf.x, vf.y), max(vf.z, vf.w)));
                float span = vmax - vmin;
                float step = (span > 0.0f) ? (span / 3.0f) : 1.0f;
                float inv_step = (span > 0.0f) ? (3.0f / span) : 0.0f;
                uint4 q2 = uint4(clamp(rint((vf - vmin) * inv_step), 0.0f, 3.0f));
                uchar packed = uchar((q2.x & 3u) | ((q2.y & 3u) << 2u) | ((q2.z & 3u) << 4u) | ((q2.w & 3u) << 6u));
                v_cache[(size_t(cell) * 8u + w) * 32u + lane] = packed;
                if (lane == 0u) v_scale[size_t(cell) * 8u + w] = half2(half(step), half(vmin));
            }

            if (r >= ring_start) {
                *reinterpret_cast<device float4*>(ring + size_t(pr & 15u) * 1024u + c0) = a0;
            }
            a3 = a2;
            a2 = a1;
            a1 = a0;
        }
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        for (uint r = 0u; r < p.B; ++r) {
            uint pr = p.pos + r;
            float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

            float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
            float ss = simd_sum(dot(qv, qv));
            float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
            *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = fwht128_simd(qv * fq, lane);

            float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
            float rs = simd_sum(rv * rv);
            float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
        }
    }
}

kernel void attn_decode_k4v2_f32(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* gate_attn [[buffer(3)]],
    device const float* rel_table [[buffer(4)]],
    device const uchar* k_cache   [[buffer(5)]], // [cap, 8, 64] packed INT4
    device const uchar* v_cache   [[buffer(6)]], // [cap, 8, 32] packed 2-bit
    device const half* k_scale    [[buffer(7)]], // [cap, 8] half
    device const half2* v_scale   [[buffer(8)]], // [cap, 8] half2(step, vmin)
    device float* out             [[buffer(9)]],
    constant AttnDecodeParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    uint pos = p.pos + row;
    uint kvh = h / 3u;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    size_t q_base = size_t(row) * 3072u + size_t(h) * 128u;
    size_t r_base = size_t(row) * 384u  + size_t(h) * 16u;
    float4 qv = *reinterpret_cast<device const float4*>(q + q_base + lane * 4u);
    float r_lane = (lane < 16u) ? r[r_base + lane] : 0.0f;

    float scale = rsqrt(128.0f);
    float m = sink[size_t(row) * 24u + h];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    uint cell = lo % p.cap;
    for (uint key = lo; key <= pos; ++key) {
        size_t sc_idx = size_t(cell) * 8u + kvh;
        uchar2 kq = *reinterpret_cast<device const uchar2*>(k_cache + sc_idx * 64u + lane * 2u);
        float4 kv = ink_unpack_q4(kq, float(k_scale[sc_idx]));
        float sc = simd_sum(dot(qv, kv)) * scale;

        uint dist = pos - key;
        if (dist < 1024u) {
            float rb = (lane < 16u) ? (r_lane * rel_table[size_t(lane) * 1024u + dist]) : 0.0f;
            sc += simd_sum(rb);
        }

        float mn = max(m, sc);
        float corr = exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;

        uchar vq = v_cache[sc_idx * 32u + lane];
        float4 vv = ink_unpack_v2(vq, v_scale[sc_idx]);
        acc = acc * corr + vv * w;
        m = mn;
        if (++cell == p.cap) cell = 0u;
    }

    float4 gv = *reinterpret_cast<device const float4*>(gate_attn + q_base + lane * 4u);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + q_base + lane * 4u) = (acc / l) * sig;
}

// ============================================================================
// #23 TREE-SPEC: Tree-Aware Causal Conv & Q8 KV Attention (B <= 8 nodes)
//     parent[0] = -1, parent[r] < r; depth[0] = 0; anc_mask[r] has ancestor bits
//     Ring buffers are READ-ONLY during tree verification; raw x/k/v are saved
//     to hist[B, ...] so host compacts ONLY the accepted branch into rings!
// ============================================================================
struct TreeSpecMeta {
    uint B;
    int  parent[8];
    uint depth[8];
    uint anc_mask[8];
};

kernel void post_conv_tree_f32(
    device const float* x       [[buffer(0)]],
    device const float* taps    [[buffer(1)]],
    device const float* ring    [[buffer(2)]], // [16, D] read-only
    device const float* resid   [[buffer(3)]],
    device float* out           [[buffer(4)]],
    device float* hist          [[buffer(5)]], // [B, D] raw x saved for accepted-branch ring commit
    constant PostConvParams& p  [[buffer(6)]],
    constant TreeSpecMeta& tr   [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.D || r >= tr.B) return;
    float4 tp = *reinterpret_cast<device const float4*>(taps + size_t(c) * 4u);
    size_t roff = size_t(r) * size_t(p.D) + c;
    float a0 = x[roff];
    hist[roff] = a0;

    uint pr = p.pos + tr.depth[r];
    int p1 = tr.parent[r];
    int p2 = (p1 >= 0) ? tr.parent[p1] : -1;
    int p3 = (p2 >= 0) ? tr.parent[p2] : -1;

    float a1 = (p1 >= 0) ? x[size_t(p1) * size_t(p.D) + c]
                         : ((pr >= 1u) ? ring[size_t((pr - 1u) & 15u) * p.D + c] : 0.0f);
    float a2 = (p2 >= 0) ? x[size_t(p2) * size_t(p.D) + c]
                         : ((pr >= 2u) ? ring[size_t((pr - 2u) & 15u) * p.D + c] : 0.0f);
    float a3 = (p3 >= 0) ? x[size_t(p3) * size_t(p.D) + c]
                         : ((pr >= 3u) ? ring[size_t((pr - 3u) & 15u) * p.D + c] : 0.0f);
    float acc = fma(tp.w, a0, fma(tp.z, a1, fma(tp.y, a2, tp.x * a3)));
    float y = (acc + a0) * rsqrt(5.0f);
    if (p.has_resid) y += resid[roff];
    out[roff] = y;
}

kernel void attn_prepare_q8_tree_f32(
    device const float* yq      [[buffer(0)]],
    device const float* yk      [[buffer(1)]],
    device const float* yv      [[buffer(2)]],
    device const float* yr      [[buffer(3)]],
    device const float* k_taps  [[buffer(4)]],
    device const float* v_taps  [[buffer(5)]],
    device const float* k_dt    [[buffer(6)]],
    device const float* v_dt    [[buffer(7)]],
    device const float* q_scale [[buffer(8)]],
    device const float* r_scale [[buffer(9)]],
    device const float* k_ring  [[buffer(10)]],
    device const float* v_ring  [[buffer(11)]],
    device char* k_cache        [[buffer(12)]],
    device char* v_cache        [[buffer(13)]],
    device half* k_scale        [[buffer(14)]],
    device half* v_scale        [[buffer(15)]],
    device float* q_out         [[buffer(16)]],
    device float* r_out         [[buffer(17)]],
    device float* k_hist        [[buffer(18)]], // [B, 1024] raw yk saved
    device float* v_hist        [[buffer(19)]], // [B, 1024] raw yv saved
    constant AttnPrepParams& p  [[buffer(20)]],
    constant TreeSpecMeta& tr   [[buffer(21)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.y;
    if (r >= tr.B) return;
    uint w = simd_id;
    float inv_k = p.full ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint pr = p.pos + tr.depth[r];
    uint cell = (p.pos + r) % p.cap;

    int p1 = tr.parent[r];
    int p2 = (p1 >= 0) ? tr.parent[p1] : -1;
    int p3 = (p2 >= 0) ? tr.parent[p2] : -1;

    for (uint which = 0u; which < 2u; ++which) {
        device const float* y_in = which ? yv : yk;
        device const float* taps = which ? v_taps : k_taps;
        device const float* dt_buf = which ? v_dt : k_dt;
        device const float* ring = which ? v_ring : k_ring;
        device char* cache = which ? v_cache : k_cache;
        device half* scales = which ? v_scale : k_scale;
        device float* hist = which ? v_hist : k_hist;

        uint c0 = w * 128u + lane * 4u;
        float4 tp0 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 0u) * 4u);
        float4 tp1 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 1u) * 4u);
        float4 tp2 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 2u) * 4u);
        float4 tp3 = *reinterpret_cast<device const float4*>(taps + size_t(c0 + 3u) * 4u);

        float4 dt = p.full ? *reinterpret_cast<device const float4*>(dt_buf + size_t(r) * 32u + w * 4u) : float4(0.0f);
        float4 a0 = *reinterpret_cast<device const float4*>(y_in + size_t(r) * 1024u + c0);
        *reinterpret_cast<device float4*>(hist + size_t(r) * 1024u + c0) = a0;

        float4 a1 = (p1 >= 0) ? *reinterpret_cast<device const float4*>(y_in + size_t(p1) * 1024u + c0)
                              : ((pr >= 1u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 1u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a2 = (p2 >= 0) ? *reinterpret_cast<device const float4*>(y_in + size_t(p2) * 1024u + c0)
                              : ((pr >= 2u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 2u) & 15u) * 1024u + c0) : float4(0.0f));
        float4 a3 = (p3 >= 0) ? *reinterpret_cast<device const float4*>(y_in + size_t(p3) * 1024u + c0)
                              : ((pr >= 3u) ? *reinterpret_cast<device const float4*>(ring + size_t((pr - 3u) & 15u) * 1024u + c0) : float4(0.0f));

        float4 tps[4] = { tp0, tp1, tp2, tp3 };
        float val[4];
        for (uint u = 0u; u < 4u; ++u) {
            float4 tp = tps[u];
            float x0 = a0[u], x1 = a1[u], x2 = a2[u], x3 = a3[u];
            float acc = fma(p.full ? (tp.w + dt.x) : tp.w, x0,
                        fma(p.full ? (tp.z + dt.y) : tp.z, x1,
                        fma(p.full ? (tp.y + dt.z) : tp.y, x2,
                            (p.full ? (tp.x + dt.w) : tp.x) * x3)));
            val[u] = (acc + x0) * inv_k;
        }
        float ss = simd_sum(val[0]*val[0] + val[1]*val[1] + val[2]*val[2] + val[3]*val[3]);
        float f = (which == 0u) ? min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f)
                                : rsqrt(ss / 128.0f + p.eps);

        float4 vf = float4(val[0], val[1], val[2], val[3]) * f;
        float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 qc = char4(clamp(rint(vf * inv_sc), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(cache + (size_t(cell) * 8u + w) * 128u + lane * 4u) = qc;
        if (lane == 0u) scales[size_t(cell) * 8u + w] = half(sc);
    }

    for (uint h = w * 3u; h < w * 3u + 3u; ++h) {
        uint i = lane * 4u;
        float4 qs = *reinterpret_cast<device const float4*>(q_scale + h * 128u + i);
        float rs_w = (lane < 16u) ? r_scale[h * 16u + lane] : 0.0f;
        float tau = p.full ? (1.0f + p.log_alpha * log(max(float(pr + 1u) / p.log_floor, 1.0f))) : 1.0f;

        float4 qv = *reinterpret_cast<device const float4*>(yq + size_t(r) * 3072u + h * 128u + i) * qs;
        float ss = simd_sum(dot(qv, qv));
        float fq = min(p.qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tau;
        *reinterpret_cast<device float4*>(q_out + size_t(r) * 3072u + h * 128u + i) = qv * fq;

        float rv = (lane < 16u) ? (yr[size_t(r) * 384u + h * 16u + lane] * rs_w) : 0.0f;
        float rs = simd_sum(rv * rv);
        float fr = min(p.rel_clip / (sqrt(rs) + 1e-6f), 1.0f) * tau;
        if (lane < 16u) r_out[size_t(r) * 384u + h * 16u + lane] = rv * fr;
    }
}

kernel void attn_decode_q8_tree_f32(
    device const float* q         [[buffer(0)]],
    device const float* r         [[buffer(1)]],
    device const float* sink      [[buffer(2)]],
    device const float* gate_attn [[buffer(3)]],
    device const float* rel_table [[buffer(4)]],
    device const char* k_cache    [[buffer(5)]],
    device const char* v_cache    [[buffer(6)]],
    device const half* k_scale    [[buffer(7)]],
    device const half* v_scale    [[buffer(8)]],
    device float* out             [[buffer(9)]],
    constant AttnDecodeParams& p  [[buffer(10)]],
    constant TreeSpecMeta& tr     [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    if (row >= tr.B) return;
    uint pos = p.pos + tr.depth[row];
    uint kvh = h / 3u;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    size_t q_base = size_t(row) * 3072u + size_t(h) * 128u;
    size_t r_base = size_t(row) * 384u  + size_t(h) * 16u;
    float4 qv = *reinterpret_cast<device const float4*>(q + q_base + lane * 4u);
    float r_lane = (lane < 16u) ? r[r_base + lane] : 0.0f;

    float scale = rsqrt(128.0f);
    float m = sink[size_t(row) * 24u + h];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    // 1. Committed prefix keys: [lo .. p.pos - 1]
    if (lo < p.pos) {
        uint cell = lo % p.cap;
        for (uint key = lo; key < p.pos; ++key) {
            size_t sc_idx = size_t(cell) * 8u + kvh;
            char4 kq = *reinterpret_cast<device const char4*>(k_cache + sc_idx * 128u + lane * 4u);
            float4 kv = float4(kq) * float(k_scale[sc_idx]);
            float sc = simd_sum(dot(qv, kv)) * scale;

            uint dist = pos - key;
            if (dist < 1024u) {
                float rb = (lane < 16u) ? (r_lane * rel_table[size_t(lane) * 1024u + dist]) : 0.0f;
                sc += simd_sum(rb);
            }

            float mn = max(m, sc);
            float corr = exp(m - mn);
            float w = exp(sc - mn);
            l = l * corr + w;

            char4 vq = *reinterpret_cast<device const char4*>(v_cache + sc_idx * 128u + lane * 4u);
            float4 vv = float4(vq) * float(v_scale[sc_idx]);
            acc = acc * corr + vv * w;
            m = mn;
            if (++cell == p.cap) cell = 0u;
        }
    }

    // 2. Tree ancestor keys in [0 .. tr.B - 1]
    uint mask = tr.anc_mask[row];
    for (uint j = 0u; j < tr.B; ++j) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint key_pos = p.pos + tr.depth[j];
        if (key_pos < lo) continue;
        uint cell = (p.pos + j) % p.cap;
        size_t sc_idx = size_t(cell) * 8u + kvh;
        char4 kq = *reinterpret_cast<device const char4*>(k_cache + sc_idx * 128u + lane * 4u);
        float4 kv = float4(kq) * float(k_scale[sc_idx]);
        float sc = simd_sum(dot(qv, kv)) * scale;

        uint dist = pos - key_pos;
        if (dist < 1024u) {
            float rb = (lane < 16u) ? (r_lane * rel_table[size_t(lane) * 1024u + dist]) : 0.0f;
            sc += simd_sum(rb);
        }

        float mn = max(m, sc);
        float corr = exp(m - mn);
        float w = exp(sc - mn);
        l = l * corr + w;

        char4 vq = *reinterpret_cast<device const char4*>(v_cache + sc_idx * 128u + lane * 4u);
        float4 vv = float4(vq) * float(v_scale[sc_idx]);
        acc = acc * corr + vv * w;
        m = mn;
    }

    float4 gv = *reinterpret_cast<device const float4*>(gate_attn + q_base + lane * 4u);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + q_base + lane * 4u) = (acc / l) * sig;
}

// =============================================================================
// Majorana-1 (inkling_packed_v1, 1.716 bpw) Native Apple Silicon Metal Kernels
//   1. majorana_fwht_f32     : Block Hadamard (2^k, radix-12, radix-20) + SU/SV signs
//   2. majorana_gemv_v4_f32  : 16x16 trellis v4cc (0.50..2.50 bpw) + SRAM t256 LUT + wave_gamma
//   3. majorana_gemv_v1_f32  : 16x16 trellis v1   (1..4 bpw)      + SRAM t_full LUT + wave_gamma
// =============================================================================

constant signed char MAJORANA_H12[144] = {
    1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
   -1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1,
    1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1, -1,
    1, 1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1,
    1, -1, 1, -1, -1, -1, 1, -1, -1, 1, -1, 1,
    1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1,
    1, -1, -1, 1, 1, -1, -1, -1, 1, -1, -1, 1,
    1, 1, -1, -1, -1, -1, 1, 1, 1, -1, 1, 1,
    1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, -1,
    1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, -1,
    1, -1, 1, -1, -1, 1, -1, 1, 1, -1, -1, -1
};

constant signed char MAJORANA_H20[400] = {
    1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
   -1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, 1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1,
    1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1,
    1, 1, 1, 1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1,
    1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1,
    1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1,
    1, -1, 1, -1, 1, -1, -1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1,
    1, 1, 1, 1, -1, -1, -1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1,
    1, -1, 1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1,
    1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1,
    1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1,
    1, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, 1,
    1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, 1, -1, 1, 1, -1,
    1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, -1, 1, 1, 1, 1,
    1, -1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1,
    1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, 1,
    1, -1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1, 1, -1,
    1, 1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, -1,
    1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1
};

inline float majorana_sign_bit(device const uchar* bits, uint idx) {
    return ((bits[idx >> 3u] >> (7u - (idx & 7u))) & 1u) ? 1.0f : -1.0f;
}

inline uint majorana_extract_u16_wrap(device const ushort* words, uint bit_off, uint stream_bits) {
    uint w_idx = bit_off >> 4u;
    uint shift = bit_off & 15u;
    if (bit_off + 16u <= stream_bits) {
        if (shift == 0u) return uint(words[w_idx]);
        uint hi = uint(words[w_idx]);
        uint lo = uint(words[w_idx + 1u]);
        return ((hi << shift) | (lo >> (16u - shift))) & 0xFFFFu;
    }
    uint rem = stream_bits - bit_off; // 1..15
    uint tail = 16u - rem;            // 1..15
    uint raw_end = uint(words[w_idx]) << shift;
    if (shift + rem > 16u) {
        raw_end |= uint(words[w_idx + 1u]) >> (16u - shift);
    }
    uint top = (raw_end & 0xFFFFu) >> (16u - rem);
    uint bot = uint(words[0]) >> (16u - tail);
    return (top << tail) | bot;
}

inline uint majorana_wave_idx(uint rb, uint cb, uint tr, uint tc) {
    uint w0 = (rb + cb - 2u) - (tr + tc);
    return (w0 >= rb - 1u) ? (w0 + 1u) : w0;
}

// =============================================================================
// 1. Block FWHT (supports power-of-2, radix-12 * 2^k, radix-20 * 2^k up to 1024)
//    Optional pre-sign (SU) and post-sign (SV) + scalar wscale.
//    Grid: (n_blocks_per_row, B) threadgroups x 256 threads.
// =============================================================================
struct MajoranaFwhtParams {
    uint D;
    uint block;       // e.g. 64, 128, 192, 256, 384, 512, 768, 1024
    uint B;
    uint flags;       // bit0 = pre_sign (SU), bit1 = post_sign (SV)
    float wscale;
};

kernel void majorana_fwht_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const uchar* sign_bits [[buffer(2)]],
    constant MajoranaFwhtParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint blk_idx = tgid.x;
    const uint row = tgid.y;
    if (row >= p.B) return;
    const uint N = p.block;
    const uint base_col = blk_idx * N;
    if (base_col >= p.D) return;

    threadgroup float sm[1024];
    threadgroup float sm_out[1024];

    device const float* xr = src + size_t(row) * p.D + base_col;
    device float* yr = dst + size_t(row) * p.D + base_col;

    const bool do_pre = (p.flags & 1u) != 0u;
    const bool do_post = (p.flags & 2u) != 0u;

    for (uint i = tid; i < N; i += 256u) {
        float v = xr[i];
        if (do_pre) v *= majorana_sign_bit(sign_bits, base_col + i);
        sm[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((N & (N - 1u)) == 0u) {
        // Pure power-of-2 FWHT
        for (uint h = 1u; h < N; h <<= 1u) {
            const uint half_n = N >> 1u;
            for (uint pair = tid; pair < half_n; pair += 256u) {
                uint grp = pair / h;
                uint off = pair - grp * h;
                uint i0 = grp * (2u * h) + off;
                uint i1 = i0 + h;
                float a = sm[i0];
                float b = sm[i1];
                sm[i0] = a + b;
                sm[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_s = rsqrt(float(N));
        for (uint i = tid; i < N; i += 256u) {
            float v = sm[i] * inv_s;
            if (do_post) v *= majorana_sign_bit(sign_bits, base_col + i) * p.wscale;
            yr[i] = v;
        }
    } else {
        // Radix-12 or Radix-20 composite: N = radix * M, M power of 2
        const uint radix = ((N % 12u == 0u) && (((N / 12u) & ((N / 12u) - 1u)) == 0u)) ? 12u : 20u;
        const uint M = N / radix;
        if (M > 1u) {
            const float inv_m = rsqrt(float(M));
            for (uint h = 1u; h < M; h <<= 1u) {
                const uint total_pairs = radix * (M >> 1u);
                for (uint idx = tid; idx < total_pairs; idx += 256u) {
                    uint r = idx / (M >> 1u);
                    uint pair = idx - r * (M >> 1u);
                    uint grp = pair / h;
                    uint off = pair - grp * h;
                    uint i0 = r * M + grp * (2u * h) + off;
                    uint i1 = i0 + h;
                    float a = sm[i0];
                    float b = sm[i1];
                    sm[i0] = a + b;
                    sm[i1] = a - b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = tid; i < N; i += 256u) sm[i] *= inv_m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_r = rsqrt(float(radix));
        for (uint i = tid; i < N; i += 256u) {
            uint a = i / M;
            uint j = i - a * M;
            float acc = 0.0f;
            if (radix == 12u) {
                for (uint c = 0u; c < 12u; ++c) {
                    acc = fma(float(MAJORANA_H12[a * 12u + c]), sm[c * M + j], acc);
                }
            } else {
                for (uint c = 0u; c < 20u; ++c) {
                    acc = fma(float(MAJORANA_H20[a * 20u + c]), sm[c * M + j], acc);
                }
            }
            sm_out[i] = acc * inv_r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < N; i += 256u) {
            float v = sm_out[i];
            if (do_post) v *= majorana_sign_bit(sign_bits, base_col + i) * p.wscale;
            yr[i] = v;
        }
    }
}

// =============================================================================
// 2. Majorana Trellis v4cc GEMV (0.50..2.50 bpw, vector_size=4, 16x16 tiles)
//    Computes z = R_hat @ x' (without SU/SV/FWHT, which are applied on 1D vectors).
//    Grid: (M / 16, B) threadgroups x 256 threads (16 rows x 16 col-tile lanes).
// =============================================================================
struct MajoranaGemvParams {
    uint M;
    uint N;
    uint B;
    uint tbits;          // v4: round(bpw * 4) in 2..10; v1: K in 1..4
    uint words_per_tile; // ceil(steps * tbits / 16)
    uint a0;             // v1 S1_COEFFS[K].0 (unused for v4)
    uint a1;             // v1 S1_COEFFS[K].1 (unused for v4)
};

inline uint2 majorana_load_win32x2(device const ushort* tw, uint w0, uint wpt) {
    if (w0 + 3u < wpt) {
        if ((w0 & 1u) == 0u) {
            // 4-byte aligned (wpt is always a multiple of 4): 2x 32-bit loads + 1-cycle rotate!
            device const uint* tw32 = reinterpret_cast<device const uint*>(tw + w0);
            return uint2(rotate(tw32[0], 16u), rotate(tw32[1], 16u));
        }
        uint hi = (uint(tw[w0 + 0u]) << 16u) | uint(tw[w0 + 1u]);
        uint lo = (uint(tw[w0 + 2u]) << 16u) | uint(tw[w0 + 3u]);
        return uint2(hi, lo);
    }
    uint i1 = (w0 + 1u < wpt) ? (w0 + 1u) : (w0 + 1u - wpt);
    uint i2 = (w0 + 2u < wpt) ? (w0 + 2u) : (w0 + 2u - wpt);
    uint i3 = (w0 + 3u < wpt) ? (w0 + 3u) : (w0 + 3u - wpt);
    uint hi = (uint(tw[w0]) << 16u) | uint(tw[i1]);
    uint lo = (uint(tw[i2]) << 16u) | uint(tw[i3]);
    return uint2(hi, lo);
}

inline uint2 majorana_shl_win(uint2 w, uint sh) {
    if (sh == 0u) return w;
    return uint2((w.x << sh) | (w.y >> (32u - sh)), w.y << sh);
}

inline uint2 majorana_shl_nz(uint2 w, uint sh) {
    return uint2((w.x << sh) | (w.y >> (32u - sh)), w.y << sh);
}

inline half4 majorana_v4_decode4_h(uint s, threadgroup const half* sm_t256) {
    const uint x1 = s * 0x9E3779B1u;
    const uint x2 = s * 0x85EBCA6Bu;
    return half4(
        sm_t256[(x1 >> 16u) & 255u],
        sm_t256[x1 >> 24u],
        sm_t256[(x2 >> 16u) & 255u],
        sm_t256[x2 >> 24u]
    );
}

inline float4 majorana_v4_decode4_cf(uint s, constant float* t256f) {
    const uint x1 = s * 0x9E3779B1u;
    const uint x2 = s * 0x85EBCA6Bu;
    return float4(
        t256f[(x1 >> 16u) & 255u],
        t256f[x1 >> 24u],
        t256f[(x2 >> 16u) & 255u],
        t256f[x2 >> 24u]
    );
}

inline float4 majorana_v4_decode4_c(uint s, constant half* t256) {
    const uint x1 = s * 0x9E3779B1u;
    const uint x2 = s * 0x85EBCA6Bu;
    return float4(
        float(t256[(x1 >> 16u) & 255u]),
        float(t256[x1 >> 24u]),
        float(t256[(x2 >> 16u) & 255u]),
        float(t256[x2 >> 24u])
    );
}

inline half4 majorana_v4_decode4_ch(uint s, constant half* t256) {
    const uint x1 = s * 0x9E3779B1u;
    const uint x2 = s * 0x85EBCA6Bu;
    return half4(
        t256[(x1 >> 16u) & 255u],
        t256[x1 >> 24u],
        t256[(x2 >> 16u) & 255u],
        t256[x2 >> 24u]
    );
}

inline float4 majorana_v4_decode4(uint s, threadgroup const float* sm_t256) {
    const uint x1 = s * 0x9E3779B1u;
    const uint x2 = s * 0x85EBCA6Bu;
    return float4(
        sm_t256[(x1 >> 16u) & 255u],
        sm_t256[x1 >> 24u],
        sm_t256[(x2 >> 16u) & 255u],
        sm_t256[x2 >> 24u]
    );
}

kernel void majorana_gemv_v4_f32(
    device const ushort* trellis [[buffer(0)]],
    device const half* wave_gamma [[buffer(1)]],
    device const half* t256 [[buffer(2)]],
    device const float* x_rot [[buffer(3)]],
    device float* z_out [[buffer(4)]],
    constant MajoranaGemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint row = tgid.y;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || row >= p.B) return;

    threadgroup float sm_t256[256];
    sm_t256[tid] = float(t256[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced tile mapping: 16 consecutive threads (r_local = 0..15) share ONE tile tc!
    const uint r_local = tid & 15u;  // 0..15
    const uint c_lane  = tid >> 4u;  // 0..15
    const uint tbits = p.tbits;
    const uint wpt = p.words_per_tile;
    const uint bit0 = (r_local * 4u) * tbits;
    const uint w0 = bit0 >> 4u;
    const uint sh0 = bit0 & 15u;
    device const float* xr = x_rot + size_t(row) * p.N;

    float row_acc = 0.0f;
    for (uint tc = c_lane; tc < cb; tc += 16u) {
        device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
        const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
        uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);

        device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
        float tile_acc = dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp[0]); win = majorana_shl_nz(win, tbits);
        tile_acc      += dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp[1]); win = majorana_shl_nz(win, tbits);
        tile_acc      += dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp[2]); win = majorana_shl_nz(win, tbits);
        tile_acc      += dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp[3]);
        row_acc = fma(tile_acc, gamma, row_acc);
    }

    threadgroup float red[16][17];
    red[r_local][c_lane] = row_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = red[tid >> 4u][tid & 15u];
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if ((tid & 15u) == 0u) {
        z_out[size_t(row) * p.M + tr * 16u + (tid >> 4u)] = v;
    }
}

// =============================================================================
// 3. Majorana Trellis v1 GEMV (1..4 bpw, vector_size=1, 16x16 tiles)
//    Grid: (M / 16, B) threadgroups x 256 threads (16 rows x 16 col-tile lanes).
// =============================================================================
kernel void majorana_gemv_v1_f32(
    device const ushort* trellis [[buffer(0)]],
    device const half* wave_gamma [[buffer(1)]],
    device const float* t_full [[buffer(2)]],
    device const float* x_rot [[buffer(3)]],
    device float* z_out [[buffer(4)]],
    constant MajoranaGemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint row = tgid.y;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || row >= p.B) return;

    threadgroup float sm_tfull[128];
    if (tid < 127u) sm_tfull[tid] = t_full[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_local = tid >> 4u;  // 0..15
    const uint c_lane  = tid & 15u;  // 0..15
    const uint stream_bits = 256u * p.tbits;
    device const float* xr = x_rot + size_t(row) * p.N;

    float row_acc = 0.0f;
    for (uint tc = c_lane; tc < cb; tc += 16u) {
        const uint tile_idx = tr * cb + tc;
        device const ushort* tw = trellis + size_t(tile_idx) * p.words_per_tile;
        const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
        float tile_acc = 0.0f;
        const uint base_step = r_local * 16u;
        device const float* xc = xr + tc * 16u;
        for (uint c = 0u; c < 16u; ++c) {
            const uint s = majorana_extract_u16_wrap(tw, (base_step + c) * p.tbits, stream_bits);
            const uint x0 = ((s * p.a0) & 0xFFFFu) >> 10u;
            const uint x1 = ((s * p.a1) & 0xFFFFu) >> 10u;
            tile_acc = fma(sm_tfull[x0 + x1], xc[c], tile_acc);
        }
        row_acc = fma(tile_acc, gamma, row_acc);
    }

    row_acc += simd_shuffle_down(row_acc, 8);
    row_acc += simd_shuffle_down(row_acc, 4);
    row_acc += simd_shuffle_down(row_acc, 2);
    row_acc += simd_shuffle_down(row_acc, 1);

    if (c_lane == 0u) {
        z_out[size_t(row) * p.M + tr * 16u + r_local] = row_acc;
    }
}


// =============================================================================
// 4. Zero-CPU-Sync GPU-Driven Majorana MoE Top-K Kernels (B = 1..8, TOP_K = 8)
//    All 128 experts x 3 projs in a layer live in ONE contiguous layer_buf,
//    indexed by MajoranaExpertDesc[128 * 3] (proj: 0=gate, 1=up, 2=down).
// =============================================================================
struct MajoranaExpertDesc {
    ulong  trellis_off;    // byte offset in layer_buf (for q8_outlier: Q8_0 data offset)
    uint   wg_off;         // byte offset in layer_buf (half wave_gamma[])
    uint   su_off;         // byte offset in layer_buf (uchar su_bits[])
    uint   sv_off;         // byte offset in layer_buf (uchar sv_bits[])
    float  wscale;
    ushort kind;           // 0 = v4cc, 1 = v1, 2 = q8_0_outlier
    ushort tbits;          // v4: 2..10, v1: 1..4
    ushort words_per_tile; // ceil(steps * tbits / 16)
    ushort pad;
};

inline float majorana_fwht32_simd(float v, uint lane) {
    for (uint h = 1u; h < 32u; h <<= 1u) {
        float o = simd_shuffle_xor(v, h);
        v = ((lane & h) == 0u) ? (v + o) : (o - v);
    }
    return v;
}

// Helper: in-place block FWHT (N = 768 = 12*64 or N = 384 = 12*32) in threadgroup sm[N]
// Uses simd_shuffle_xor for the power-of-2 stages (1 barrier instead of 6!).
inline void majorana_fwht_radix12_tg(threadgroup float* sm, threadgroup float* sm_out, uint N, uint tid) {
    const uint M = N / 12u; // 64 (for 768) or 32 (for 384)
    const uint simd_id = tid >> 5u; // 0..7
    const uint lane = tid & 31u;    // 0..31
    if (M == 32u) {
        for (uint r = simd_id; r < 12u; r += 8u) {
            float v = sm[r * 32u + lane];
            sm[r * 32u + lane] = majorana_fwht32_simd(v, lane);
        }
    } else {
        // M == 64: two 32-point SIMD FWHTs + final h=32 butterfly in registers!
        for (uint r = simd_id; r < 12u; r += 8u) {
            float a = majorana_fwht32_simd(sm[r * 64u + lane], lane);
            float b = majorana_fwht32_simd(sm[r * 64u + 32u + lane], lane);
            sm[r * 64u + lane] = a + b;
            sm[r * 64u + 32u + lane] = a - b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_s = rsqrt(float(N));
    for (uint i = tid; i < N; i += 256u) {
        uint a = i / M;
        uint j = i - a * M;
        float acc = 0.0f;
        for (uint c = 0u; c < 12u; ++c) {
            acc = fma(float(MAJORANA_H12[a * 12u + c]), sm[c * M + j], acc);
        }
        sm_out[i] = acc * inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stage 1: For each (blk_idx in 0..2, k in 0..TOP_K-1, b in 0..B-1),
//   compute x_rot_g[b,k] = H_768(SU_gate * x[b]) and x_rot_u[b,k] = H_768(SU_up * x[b]).
//   If expert is q8_outlier (kind == 2), copy x[b] unmodified.
// Grid: (3, TOP_K, B) x 256 threads (for D=2304, block=768 -> 3 blocks).
struct MajoranaMoeInParams {
    uint D;
    uint block;
    uint top_k;
    uint B;
    uint use_grouped;
};

kernel void majorana_moe_fwht_in_b_f32(
    device const float* x [[buffer(0)]],
    device const uchar* layer_buf [[buffer(1)]],
    device const MajoranaExpertDesc* descs [[buffer(2)]],
    device const uint* router_ids [[buffer(3)]],
    device float* x_rot_g [[buffer(4)]],
    device float* x_rot_u [[buffer(5)]],
    constant MajoranaMoeInParams& p [[buffer(6)]],
    device const MoeGroupMeta* meta [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint blk = tgid.x;
    const uint k = tgid.y;
    const uint b = tgid.z;
    if (k >= p.top_k || b >= p.B) return;
    const uint N = p.block;
    const uint base_col = blk * N;
    if (base_col >= p.D) return;

    const uint slot = b * p.top_k + k;
    const uint eid = router_ids[slot];
    const uint p_idx = (p.use_grouped != 0u) ? meta->row_slot_pair[slot] : slot;
    const size_t slot_off = size_t(p_idx) * p.D + base_col;
    device const float* xr = x + size_t(b) * p.D + base_col;

    threadgroup float sm[768];
    threadgroup float sm_out[768];

    // Gate (proj = 0)
    {
        const MajoranaExpertDesc dg = descs[eid * 3u + 0u];
        device float* dst_g = x_rot_g + slot_off;
        if (dg.kind == 2u) {
            for (uint i = tid; i < N; i += 256u) dst_g[i] = xr[i];
        } else {
            device const uchar* su = layer_buf + dg.su_off;
            for (uint i = tid; i < N; i += 256u) sm[i] = xr[i] * majorana_sign_bit(su, base_col + i);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            majorana_fwht_radix12_tg(sm, sm_out, N, tid);
            for (uint i = tid; i < N; i += 256u) dst_g[i] = sm_out[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Up (proj = 1)
    {
        const MajoranaExpertDesc du = descs[eid * 3u + 1u];
        device float* dst_u = x_rot_u + slot_off;
        if (du.kind == 2u) {
            for (uint i = tid; i < N; i += 256u) dst_u[i] = xr[i];
        } else {
            device const uchar* su = layer_buf + du.su_off;
            for (uint i = tid; i < N; i += 256u) sm[i] = xr[i] * majorana_sign_bit(su, base_col + i);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            majorana_fwht_radix12_tg(sm, sm_out, N, tid);
            for (uint i = tid; i < N; i += 256u) dst_u[i] = sm_out[i];
        }
    }
}

// Stage 2 & Stage 4: GPU-driven MoE Trellis/Q8 GEMV for ONE projection (proj = 0, 1, or 2)
//   Grid: (M / 16, TOP_K, B) x 256 threads (16 rows x 16 col-tile lanes).
struct MajoranaMoeGemvParams {
    uint M;
    uint N;
    uint top_k;
    uint B;
    uint proj; // 0=gate, 1=up, 2=down
};

// Stage 2 / 4 (B=1 fast path, 128 threads = 16 r_local x 8 c_lane):
//   - Zero TG copies for t256/tfull_e (direct Apple GPU constant cache, zero bank conflicts!)
//   - Zero tail idle on cb=72 (down: 72/8=9 exact) and cb=144 (gate/up: 144/8=18 exact)
//   - Only 576B TG SRAM (red[16][9]) and 1 barrier total -> max occupancy!
//   - 16-bit ushort multiply in v1 + float4 x loads
inline float majorana_moe_tile_accum_f32(
    device const uchar* layer_buf,
    MajoranaExpertDesc desc,
    constant half* t256,
    constant float* tfull_e,
    device const float* xr,
    uint tr, uint rb, uint cb,
    uint r_local, uint c_lane
) {
    float row_acc = 0.0f;
    const uint base_w = rb + cb - 2u - tr;
    const uint rb_m1 = rb - 1u;
    if (desc.kind == 0u) {
        constant float* t256f = reinterpret_cast<constant float*>(t256 + 256u);
        device const ushort* trellis_row = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off) + size_t(tr * cb) * desc.words_per_tile;
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const uint tbits = desc.tbits;
        const uint wpt = desc.words_per_tile;
        const uint bit0 = (r_local * 4u) * tbits;
        const uint w0 = bit0 >> 4u;
        const uint sh0 = bit0 & 15u;
        const size_t tw_step = size_t(wpt) * 8u;
        device const ushort* tw = trellis_row + size_t(c_lane) * wpt;

        for (uint tc = c_lane; tc < cb; tc += 8u, tw += tw_step) {
            const uint widx0 = base_w - tc;
            const float gamma = float(wave_gamma[(widx0 >= rb_m1) ? (widx0 + 1u) : widx0]);
            uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);

            device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
            float tile_acc = dot(majorana_v4_decode4_cf(win.x >> 16u, t256f), xp[0]); win = majorana_shl_nz(win, tbits);
            tile_acc      += dot(majorana_v4_decode4_cf(win.x >> 16u, t256f), xp[1]); win = majorana_shl_nz(win, tbits);
            tile_acc      += dot(majorana_v4_decode4_cf(win.x >> 16u, t256f), xp[2]); win = majorana_shl_nz(win, tbits);
            tile_acc      += dot(majorana_v4_decode4_cf(win.x >> 16u, t256f), xp[3]);
            row_acc = fma(tile_acc, gamma, row_acc);
        }
    } else if (desc.kind == 1u) {
        const uint K = desc.tbits;
        const ushort a0 = (K == 1u) ? 0x9097u : ((K == 2u) ? 0x7AE6u : ((K == 3u) ? 0x7474u : 0x6A78u));
        const ushort a1 = (K == 1u) ? 0x97AEu : ((K == 2u) ? 0xC8B3u : ((K == 3u) ? 0xAB1Du : 0x85CFu));
        constant float* tf = tfull_e + (K - 1u) * 128u;

        device const ushort* trellis = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off);
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const uint wpt = desc.words_per_tile;
        const uint w0 = r_local * K;

        if (K <= 3u) {
            for (uint tc = c_lane; tc < cb; tc += 8u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win = majorana_load_win32x2(tw, w0, wpt);
                device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
                float tile_acc = 0.0f;
                for (uint g = 0u; g < 4u; ++g) {
                    ushort s0 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                    ushort s1 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                    ushort s2 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                    ushort s3 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                    float4 w = float4(
                        tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)],
                        tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)],
                        tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)],
                        tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)]
                    );
                    tile_acc += dot(w, xp[g]);
                }
                row_acc = fma(tile_acc, gamma, row_acc);
            }
        } else {
            for (uint tc = c_lane; tc < cb; tc += 8u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win0 = majorana_load_win32x2(tw, w0, wpt);
                uint2 win1 = majorana_load_win32x2(tw, w0 + 2u, wpt);
                device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
                float tile_acc = 0.0f;
                for (uint g = 0u; g < 2u; ++g) {
                    ushort s0 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                    ushort s1 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                    ushort s2 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                    ushort s3 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                    float4 w = float4(
                        tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)],
                        tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)],
                        tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)],
                        tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)]
                    );
                    tile_acc += dot(w, xp[g]);
                }
                for (uint g = 2u; g < 4u; ++g) {
                    ushort s0 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                    ushort s1 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                    ushort s2 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                    ushort s3 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                    float4 w = float4(
                        tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)],
                        tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)],
                        tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)],
                        tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)]
                    );
                    tile_acc += dot(w, xp[g]);
                }
                row_acc = fma(tile_acc, gamma, row_acc);
            }
        }
    } else {
        const uint row_idx = tr * 16u + r_local;
        const uint n_blocks = cb >> 1u;
        device const uchar* row_ptr = layer_buf + desc.trellis_off + size_t(row_idx) * n_blocks * 34u;
        for (uint blk = c_lane; blk < n_blocks; blk += 8u) {
            device const uchar* bp = row_ptr + blk * 34u;
            const float d = float(*reinterpret_cast<device const half*>(bp));
            device const char* qs = reinterpret_cast<device const char*>(bp + 2u);
            device const float* xb = xr + blk * 32u;
            float bacc = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                bacc = fma(float(qs[j]), xb[j], bacc);
            }
            row_acc = fma(bacc, d, row_acc);
        }
    }
    return row_acc;
}

kernel void majorana_moe_gemv_top8_b_f32(
    device const uchar* layer_buf [[buffer(0)]],
    device const MajoranaExpertDesc* descs [[buffer(1)]],
    constant half* t256 [[buffer(2)]],
    constant float* tfull_e [[buffer(3)]], // 4 * 128 floats (index (K-1)*128 + idx)
    device const uint* router_ids [[buffer(4)]],
    device const float* x_rot [[buffer(5)]],   // [B * TOP_K, N]
    device float* z_out [[buffer(6)]],         // [B * TOP_K, M]
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint k = tgid.y;
    const uint b = tgid.z;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || k >= p.top_k || b >= p.B) return;

    const uint slot = b * p.top_k + k;
    const uint eid = router_ids[slot];
    const MajoranaExpertDesc desc = descs[eid * 3u + p.proj];

    const uint r_local = tid & 15u; // 0..15
    const uint c_lane  = tid >> 4u; // 0..7 (128 threads!)
    device const float* xr = x_rot + size_t(slot) * p.N;

    float row_acc = majorana_moe_tile_accum_f32(layer_buf, desc, t256, tfull_e, xr, tr, rb, cb, r_local, c_lane);

    threadgroup float red[16][9];
    red[r_local][c_lane] = row_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = red[tid >> 3u][tid & 7u];
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if ((tid & 7u) == 0u) {
        z_out[size_t(slot) * p.M + tr * 16u + (tid >> 3u)] = v;
    }
}

// Parallel Gate+Up in ONE dispatch (tgid.y in 0..2*top_k-1): eliminates 48 GPU barriers!
kernel void majorana_moe_gemv_gu_top8_b_f32(
    device const uchar* layer_buf [[buffer(0)]],
    device const MajoranaExpertDesc* descs [[buffer(1)]],
    constant half* t256 [[buffer(2)]],
    constant float* tfull_e [[buffer(3)]],
    device const uint* router_ids [[buffer(4)]],
    device const float* x_rot_g [[buffer(5)]],
    device const float* x_rot_u [[buffer(6)]],
    device float* z_g [[buffer(7)]],
    device float* z_u [[buffer(8)]],
    constant MajoranaMoeGemvParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint proj = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k = tgid.y - proj * p.top_k;
    const uint b = tgid.z;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || k >= p.top_k || b >= p.B) return;

    const uint slot = b * p.top_k + k;
    const uint eid = router_ids[slot];
    const MajoranaExpertDesc desc = descs[eid * 3u + proj];

    const uint r_local = tid & 15u; // 0..15
    const uint c_lane  = tid >> 4u; // 0..7 (128 threads!)
    device const float* xr = ((proj == 0u) ? x_rot_g : x_rot_u) + size_t(slot) * p.N;
    device float* zo = (proj == 0u) ? z_g : z_u;

    float row_acc = majorana_moe_tile_accum_f32(layer_buf, desc, t256, tfull_e, xr, tr, rb, cb, r_local, c_lane);

    threadgroup float red[16][9];
    red[r_local][c_lane] = row_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = red[tid >> 3u][tid & 7u];
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if ((tid & 7u) == 0u) {
        zo[size_t(slot) * p.M + tr * 16u + (tid >> 3u)] = v;
    }
}

// Opt-in INKLING_FP16_MOE=1 fast path: half4 FMA inside 16x16 tile (+25% -> 15.04 tok/s on M1 Pro!)
kernel void majorana_moe_gemv_top8_b_fp16(
    device const uchar* layer_buf [[buffer(0)]],
    device const MajoranaExpertDesc* descs [[buffer(1)]],
    device const half* t256 [[buffer(2)]],
    device const float* tfull_e [[buffer(3)]], // 4 * 128 floats (index (K-1)*128 + idx)
    device const uint* router_ids [[buffer(4)]],
    device const float* x_rot [[buffer(5)]],   // [B * TOP_K, N]
    device float* z_out [[buffer(6)]],         // [B * TOP_K, M]
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint k = tgid.y;
    const uint b = tgid.z;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || k >= p.top_k || b >= p.B) return;

    const uint slot = b * p.top_k + k;
    const uint eid = router_ids[slot];
    const MajoranaExpertDesc desc = descs[eid * 3u + p.proj];

    // Coalesced tile mapping: 16 consecutive threads (r_local=0..15) share ONE tile tc!
    // Uniform xr address across half-warp broadcasts from L1 with ZERO x_tg SRAM (2x occupancy!).
    const uint r_local = tid & 15u; // 0..15
    const uint c_lane  = tid >> 4u; // 0..15
    device const float* xr = x_rot + size_t(slot) * p.N;

    float row_acc = 0.0f;
    if (desc.kind == 0u) {
        // v4cc (0.50..2.50 bpw): half4 FMA inside 16x16 tile + FP32 tile accumulation!
        threadgroup half sm_t256[256];
        sm_t256[tid] = t256[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const ushort* trellis = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off);
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const uint tbits = desc.tbits;
        const uint wpt = desc.words_per_tile;
        const uint bit0 = (r_local * 4u) * tbits;
        const uint w0 = bit0 >> 4u;
        const uint sh0 = bit0 & 15u;

        for (uint tc = c_lane; tc < cb; tc += 16u) {
            device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
            const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
            uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);

            device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
            half4 tacc = majorana_v4_decode4_h(win.x >> 16u, sm_t256) * half4(xp[0]); win = majorana_shl_nz(win, tbits);
            tacc = fma(majorana_v4_decode4_h(win.x >> 16u, sm_t256), half4(xp[1]), tacc); win = majorana_shl_nz(win, tbits);
            tacc = fma(majorana_v4_decode4_h(win.x >> 16u, sm_t256), half4(xp[2]), tacc); win = majorana_shl_nz(win, tbits);
            tacc = fma(majorana_v4_decode4_h(win.x >> 16u, sm_t256), half4(xp[3]), tacc);
            float tile_acc = float(tacc.x + tacc.y) + float(tacc.z + tacc.w);
            row_acc = fma(tile_acc, gamma, row_acc);
        }
    } else if (desc.kind == 1u) {
        // v1 (K = 1..4 bpw): half4 FMA inside 16x16 tile + FP32 tile accumulation!
        const uint K = desc.tbits;
        const uint a0 = (K == 1u) ? 0x9097u : ((K == 2u) ? 0x7AE6u : ((K == 3u) ? 0x7474u : 0x6A78u));
        const uint a1 = (K == 1u) ? 0x97AEu : ((K == 2u) ? 0xC8B3u : ((K == 3u) ? 0xAB1Du : 0x85CFu));

        threadgroup half sm_tfull[128];
        if (tid < 127u) sm_tfull[tid] = half(tfull_e[(K - 1u) * 128u + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const ushort* trellis = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off);
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const uint wpt = desc.words_per_tile;
        const uint w0 = r_local * K;

        if (K <= 3u) {
            for (uint tc = c_lane; tc < cb; tc += 16u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win = majorana_load_win32x2(tw, w0, wpt);
                device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
                half4 tacc = half4(0.0h);
                for (uint g = 0u; g < 4u; ++g) {
                    uint s0 = win.x >> 16u; win = majorana_shl_nz(win, K);
                    uint s1 = win.x >> 16u; win = majorana_shl_nz(win, K);
                    uint s2 = win.x >> 16u; win = majorana_shl_nz(win, K);
                    uint s3 = win.x >> 16u; win = majorana_shl_nz(win, K);
                    half4 wh = half4(
                        sm_tfull[(((s0 * a0) & 0xFFFFu) >> 10u) + (((s0 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s1 * a0) & 0xFFFFu) >> 10u) + (((s1 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s2 * a0) & 0xFFFFu) >> 10u) + (((s2 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s3 * a0) & 0xFFFFu) >> 10u) + (((s3 * a1) & 0xFFFFu) >> 10u)]
                    );
                    tacc = fma(wh, half4(xp[g]), tacc);
                }
                float tile_acc = float(tacc.x + tacc.y) + float(tacc.z + tacc.w);
                row_acc = fma(tile_acc, gamma, row_acc);
            }
        } else {
            for (uint tc = c_lane; tc < cb; tc += 16u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win0 = majorana_load_win32x2(tw, w0, wpt);
                uint2 win1 = majorana_load_win32x2(tw, w0 + 2u, wpt);
                device const float4* xp = reinterpret_cast<device const float4*>(xr + tc * 16u);
                half4 tacc = half4(0.0h);
                for (uint g = 0u; g < 2u; ++g) {
                    uint s0 = win0.x >> 16u; win0 = majorana_shl_nz(win0, 4u);
                    uint s1 = win0.x >> 16u; win0 = majorana_shl_nz(win0, 4u);
                    uint s2 = win0.x >> 16u; win0 = majorana_shl_nz(win0, 4u);
                    uint s3 = win0.x >> 16u; win0 = majorana_shl_nz(win0, 4u);
                    half4 wh = half4(
                        sm_tfull[(((s0 * a0) & 0xFFFFu) >> 10u) + (((s0 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s1 * a0) & 0xFFFFu) >> 10u) + (((s1 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s2 * a0) & 0xFFFFu) >> 10u) + (((s2 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s3 * a0) & 0xFFFFu) >> 10u) + (((s3 * a1) & 0xFFFFu) >> 10u)]
                    );
                    tacc = fma(wh, half4(xp[g]), tacc);
                }
                for (uint g = 2u; g < 4u; ++g) {
                    uint s0 = win1.x >> 16u; win1 = majorana_shl_nz(win1, 4u);
                    uint s1 = win1.x >> 16u; win1 = majorana_shl_nz(win1, 4u);
                    uint s2 = win1.x >> 16u; win1 = majorana_shl_nz(win1, 4u);
                    uint s3 = win1.x >> 16u; win1 = majorana_shl_nz(win1, 4u);
                    half4 wh = half4(
                        sm_tfull[(((s0 * a0) & 0xFFFFu) >> 10u) + (((s0 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s1 * a0) & 0xFFFFu) >> 10u) + (((s1 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s2 * a0) & 0xFFFFu) >> 10u) + (((s2 * a1) & 0xFFFFu) >> 10u)],
                        sm_tfull[(((s3 * a0) & 0xFFFFu) >> 10u) + (((s3 * a1) & 0xFFFFu) >> 10u)]
                    );
                    tacc = fma(wh, half4(xp[g]), tacc);
                }
                float tile_acc = float(tacc.x + tacc.y) + float(tacc.z + tacc.w);
                row_acc = fma(tile_acc, gamma, row_acc);
            }
        }
    } else {
        // q8_0 outlier (34 bytes per 32-element block: f16 scale + 32 int8)
        const uint row_idx = tr * 16u + r_local;
        const uint n_blocks = p.N >> 5u;
        device const uchar* row_ptr = layer_buf + desc.trellis_off + size_t(row_idx) * n_blocks * 34u;
        for (uint blk = c_lane; blk < n_blocks; blk += 16u) {
            device const uchar* bp = row_ptr + blk * 34u;
            const float d = float(*reinterpret_cast<device const half*>(bp));
            device const char* qs = reinterpret_cast<device const char*>(bp + 2u);
            device const float* xb = xr + blk * 32u;
            float bacc = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                bacc = fma(float(qs[j]), xb[j], bacc);
            }
            row_acc = fma(bacc, d, row_acc);
        }
    }

    threadgroup float red[16][17];
    red[r_local][c_lane] = row_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = red[tid >> 4u][tid & 15u];
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if ((tid & 15u) == 0u) {
        z_out[size_t(slot) * p.M + tr * 16u + (tid >> 4u)] = v;
    }
}

// Stage 3: Fused H_384(z_g)*SV_g*ws_g + H_384(z_u)*SV_u*ws_u -> SwiGLU(softcap) -> H_384(SU_down * h)
//   Grid: (3, TOP_K, B) x 256 threads (for N_FF=1152, block=384 -> 3 blocks).
struct MajoranaMoeMidParams {
    uint N_FF;
    uint block;
    uint top_k;
    uint B;
    float gate_cap;
    float up_cap;
    uint use_grouped;
};

kernel void majorana_moe_swiglu_fwht_b_f32(
    device const float* z_g [[buffer(0)]],
    device const float* z_u [[buffer(1)]],
    device const uchar* layer_buf [[buffer(2)]],
    device const MajoranaExpertDesc* descs [[buffer(3)]],
    device const uint* router_ids [[buffer(4)]],
    device float* h_rot [[buffer(5)]],
    constant MajoranaMoeMidParams& p [[buffer(6)]],
    device const MoeGroupMeta* meta [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint blk = tgid.x;
    const uint k = tgid.y;
    const uint b = tgid.z;
    if (k >= p.top_k || b >= p.B) return;
    const uint N = p.block; // 384
    const uint base_col = blk * N;
    if (base_col >= p.N_FF) return;

    const uint slot = b * p.top_k + k;
    const uint eid = router_ids[slot];
    const uint p_idx = (p.use_grouped != 0u) ? meta->row_slot_pair[slot] : slot;
    const MajoranaExpertDesc dg = descs[eid * 3u + 0u];
    const MajoranaExpertDesc du = descs[eid * 3u + 1u];
    const MajoranaExpertDesc dd = descs[eid * 3u + 2u];
    const size_t off = size_t(p_idx) * p.N_FF + base_col;

    threadgroup float sm[384];
    threadgroup float sm_out[384];
    threadgroup float sm_g[384];

    // 1. Gate output y_g
    if (dg.kind == 2u) {
        for (uint i = tid; i < N; i += 256u) sm_g[i] = z_g[off + i];
    } else {
        for (uint i = tid; i < N; i += 256u) sm[i] = z_g[off + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        majorana_fwht_radix12_tg(sm, sm_out, N, tid);
        device const uchar* sv = layer_buf + dg.sv_off;
        for (uint i = tid; i < N; i += 256u) {
            sm_g[i] = sm_out[i] * majorana_sign_bit(sv, base_col + i) * dg.wscale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Up output y_u -> SwiGLU(softcap) -> sm[i] (notice sigmoid uses UNCAPPED g!)
    if (du.kind == 2u) {
        for (uint i = tid; i < N; i += 256u) sm_out[i] = z_u[off + i];
    } else {
        for (uint i = tid; i < N; i += 256u) sm[i] = z_u[off + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        majorana_fwht_radix12_tg(sm, sm_out, N, tid);
        device const uchar* sv = layer_buf + du.sv_off;
        for (uint i = tid; i < N; i += 256u) {
            sm_out[i] = sm_out[i] * majorana_sign_bit(sv, base_col + i) * du.wscale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < N; i += 256u) {
        float g = sm_g[i];
        float u = sm_out[i];
        float g_cap = (p.gate_cap > 0.0f) ? (p.gate_cap * tanh(g / p.gate_cap)) : g;
        float u_cap = (p.up_cap > 0.0f) ? (p.up_cap * tanh(u / p.up_cap)) : u;
        float sig = 1.0f / (1.0f + exp(-g));
        float h = (g_cap * sig) * u_cap;
        if (dd.kind != 2u) {
            device const uchar* su_d = layer_buf + dd.su_off;
            h *= majorana_sign_bit(su_d, base_col + i);
        }
        sm[i] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Down input rotation H_384(SU_down * h)
    if (dd.kind == 2u) {
        for (uint i = tid; i < N; i += 256u) h_rot[off + i] = sm[i];
    } else {
        majorana_fwht_radix12_tg(sm, sm_out, N, tid);
        for (uint i = tid; i < N; i += 256u) h_rot[off + i] = sm_out[i];
    }
}

// Stage 5: H_768(z_d[b,k]) * SV_down * wscale, then weighted-reduce across k=0..TOP_K-1 -> moe_out[b]
//   Grid: (3, B) x 256 threads (for D=2304, block=768 -> 3 blocks).
kernel void majorana_moe_fwht_out_reduce_b_f32(
    device const float* z_d [[buffer(0)]],
    device const uchar* layer_buf [[buffer(1)]],
    device const MajoranaExpertDesc* descs [[buffer(2)]],
    device const uint* router_ids [[buffer(3)]],
    device const float* router_w [[buffer(4)]],
    device float* moe_out [[buffer(5)]],
    constant MajoranaMoeInParams& p [[buffer(6)]],
    device const MoeGroupMeta* meta [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint blk = tgid.x;
    const uint b = tgid.y;
    if (b >= p.B) return;
    const uint N = p.block; // 768
    const uint base_col = blk * N;
    if (base_col >= p.D) return;

    threadgroup float sm[768];
    threadgroup float sm_out[768];
    threadgroup float acc[768];
    for (uint i = tid; i < N; i += 256u) acc[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = b * p.top_k + k;
        const uint eid = router_ids[slot];
        const uint p_idx = (p.use_grouped != 0u) ? meta->row_slot_pair[slot] : slot;
        const float rw = router_w[slot];
        const MajoranaExpertDesc dd = descs[eid * 3u + 2u];
        const size_t off = size_t(p_idx) * p.D + base_col;

        if (dd.kind == 2u) {
            for (uint i = tid; i < N; i += 256u) acc[i] = fma(z_d[off + i], rw, acc[i]);
        } else {
            for (uint i = tid; i < N; i += 256u) sm[i] = z_d[off + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            majorana_fwht_radix12_tg(sm, sm_out, N, tid);
            device const uchar* sv = layer_buf + dd.sv_off;
            const float sc = rw * dd.wscale;
            for (uint i = tid; i < N; i += 256u) {
                acc[i] = fma(sm_out[i] * majorana_sign_bit(sv, base_col + i), sc, acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* out_row = moe_out + size_t(b) * p.D + base_col;
    for (uint i = tid; i < N; i += 256u) out_row[i] = acc[i];
}

// =============================================================================
// 5. Grouped-Expert Majorana Trellis/Q8 GEMM (unpacks each unique expert ONCE
//    for up to 8 tokens sharing that expert in a tile! Exact bit-for-bit parity!)
//    Grid: (M / 16, max_u, 1) x 256 threads (16 rows x 16 col-tile lanes).
// =============================================================================
kernel void majorana_moe_gemm_grouped_f32(
    device const uchar* layer_buf [[buffer(0)]],
    device const MajoranaExpertDesc* descs [[buffer(1)]],
    device const half* t256 [[buffer(2)]],
    device const float* tfull_e [[buffer(3)]],
    device const MoeGroupMeta* meta [[buffer(4)]],
    device const float* x_rot [[buffer(5)]], // indexed by p_idx in [g_start .. g_start + g_cnt)
    device float* z_out [[buffer(6)]],       // indexed by p_idx in [g_start .. g_start + g_cnt)
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint u = tgid.y;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || u >= meta->n_unique) return;

    const uint eid = uint(meta->unique_id[u]);
    const uint g_start = meta->group_start[u];
    const uint g_cnt = min(meta->group_count[u], 8u);
    const MajoranaExpertDesc desc = descs[eid * 3u + p.proj];

    const uint r_local = tid & 15u; // 0..15 (coalesced within tile tc!)
    const uint c_lane  = tid >> 4u; // 0..15

    // Pure register accumulators (zero stack spill!)
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    device const float* xr0 = x_rot + size_t(g_start + 0u) * p.N;
    device const float* xr1 = x_rot + size_t(g_start + min(1u, g_cnt - 1u)) * p.N;
    device const float* xr2 = x_rot + size_t(g_start + min(2u, g_cnt - 1u)) * p.N;
    device const float* xr3 = x_rot + size_t(g_start + min(3u, g_cnt - 1u)) * p.N;
    device const float* xr4 = x_rot + size_t(g_start + min(4u, g_cnt - 1u)) * p.N;
    device const float* xr5 = x_rot + size_t(g_start + min(5u, g_cnt - 1u)) * p.N;
    device const float* xr6 = x_rot + size_t(g_start + min(6u, g_cnt - 1u)) * p.N;
    device const float* xr7 = x_rot + size_t(g_start + min(7u, g_cnt - 1u)) * p.N;

    if (desc.kind == 0u) {
        threadgroup float sm_t256[256];
        sm_t256[tid] = float(t256[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const ushort* trellis = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off);
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const uint tbits = desc.tbits;
        const uint wpt = desc.words_per_tile;
        const uint bit0 = (r_local * 4u) * tbits;
        const uint w0 = bit0 >> 4u;
        const uint sh0 = bit0 & 15u;

        if (g_cnt == 1u) {
            float a0 = 0.0f;
            for (uint tc = c_lane; tc < cb; tc += 16u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);
                device const float4* xp0 = reinterpret_cast<device const float4*>(xr0 + tc * 16u);
                float t0 = dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp0[0]); win = majorana_shl_nz(win, tbits);
                t0      += dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp0[1]); win = majorana_shl_nz(win, tbits);
                t0      += dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp0[2]); win = majorana_shl_nz(win, tbits);
                t0      += dot(majorana_v4_decode4(win.x >> 16u, sm_t256), xp0[3]);
                a0 = fma(t0, gamma, a0);
            }
            acc_lo.x = a0;
        } else if (g_cnt <= 4u) {
            for (uint tc = c_lane; tc < cb; tc += 16u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);
                float4 tlo = float4(0.0f);
                for (uint g = 0u; g < 4u; ++g) {
                    float4 w = majorana_v4_decode4(win.x >> 16u, sm_t256);
                    win = majorana_shl_nz(win, tbits);
                    const uint x_col = tc * 16u + g * 4u;
                    tlo.x += dot(w, *reinterpret_cast<device const float4*>(xr0 + x_col));
                    tlo.y += dot(w, *reinterpret_cast<device const float4*>(xr1 + x_col));
                    if (g_cnt > 2u) tlo.z += dot(w, *reinterpret_cast<device const float4*>(xr2 + x_col));
                    if (g_cnt > 3u) tlo.w += dot(w, *reinterpret_cast<device const float4*>(xr3 + x_col));
                }
                acc_lo = fma(tlo, float4(gamma), acc_lo);
            }
        } else {
            for (uint tc = c_lane; tc < cb; tc += 16u) {
                device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
                const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
                uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);
                float4 tlo = float4(0.0f);
                float4 thi = float4(0.0f);
                for (uint g = 0u; g < 4u; ++g) {
                    float4 w = majorana_v4_decode4(win.x >> 16u, sm_t256);
                    win = majorana_shl_nz(win, tbits);
                    const uint x_col = tc * 16u + g * 4u;
                    tlo.x += dot(w, *reinterpret_cast<device const float4*>(xr0 + x_col));
                    tlo.y += dot(w, *reinterpret_cast<device const float4*>(xr1 + x_col));
                    tlo.z += dot(w, *reinterpret_cast<device const float4*>(xr2 + x_col));
                    tlo.w += dot(w, *reinterpret_cast<device const float4*>(xr3 + x_col));
                    thi.x += dot(w, *reinterpret_cast<device const float4*>(xr4 + x_col));
                    if (g_cnt > 5u) thi.y += dot(w, *reinterpret_cast<device const float4*>(xr5 + x_col));
                    if (g_cnt > 6u) thi.z += dot(w, *reinterpret_cast<device const float4*>(xr6 + x_col));
                    if (g_cnt > 7u) thi.w += dot(w, *reinterpret_cast<device const float4*>(xr7 + x_col));
                }
                acc_lo = fma(tlo, float4(gamma), acc_lo);
                acc_hi = fma(thi, float4(gamma), acc_hi);
            }
        }
    } else if (desc.kind == 1u) {
        const uint K = desc.tbits;
        const uint a0 = (K == 1u) ? 0x9097u : ((K == 2u) ? 0x7AE6u : ((K == 3u) ? 0x7474u : 0x6A78u));
        const uint a1 = (K == 1u) ? 0x97AEu : ((K == 2u) ? 0xC8B3u : ((K == 3u) ? 0xAB1Du : 0x85CFu));

        threadgroup float sm_tfull[128];
        if (tid < 127u) sm_tfull[tid] = tfull_e[(K - 1u) * 128u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const ushort* trellis = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off);
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const uint wpt = desc.words_per_tile;
        const uint w0 = r_local * K;

        for (uint tc = c_lane; tc < cb; tc += 16u) {
            device const ushort* tw = trellis + size_t(tr * cb + tc) * wpt;
            const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
            float4 tlo = float4(0.0f);
            float4 thi = float4(0.0f);
            const uint x_col = tc * 16u;
            uint2 win0 = majorana_load_win32x2(tw, w0, wpt);
            uint2 win1 = (K == 4u) ? majorana_load_win32x2(tw, w0 + 2u, wpt) : uint2(0u);
            for (uint c = 0u; c < 16u; ++c) {
                uint s;
                if (K <= 3u) {
                    s = win0.x >> 16u; win0 = majorana_shl_nz(win0, K);
                } else if (c < 8u) {
                    s = win0.x >> 16u; win0 = majorana_shl_nz(win0, 4u);
                } else {
                    s = win1.x >> 16u; win1 = majorana_shl_nz(win1, 4u);
                }
                const float w = sm_tfull[(((s * a0) & 0xFFFFu) >> 10u) + (((s * a1) & 0xFFFFu) >> 10u)];
                const uint xc = x_col + c;
                tlo.x = fma(w, xr0[xc], tlo.x);
                if (g_cnt > 1u) tlo.y = fma(w, xr1[xc], tlo.y);
                if (g_cnt > 2u) tlo.z = fma(w, xr2[xc], tlo.z);
                if (g_cnt > 3u) tlo.w = fma(w, xr3[xc], tlo.w);
                if (g_cnt > 4u) thi.x = fma(w, xr4[xc], thi.x);
                if (g_cnt > 5u) thi.y = fma(w, xr5[xc], thi.y);
                if (g_cnt > 6u) thi.z = fma(w, xr6[xc], thi.z);
                if (g_cnt > 7u) thi.w = fma(w, xr7[xc], thi.w);
            }
            acc_lo = fma(tlo, float4(gamma), acc_lo);
            if (g_cnt > 4u) acc_hi = fma(thi, float4(gamma), acc_hi);
        }
    } else {
        const uint row_idx = tr * 16u + r_local;
        const uint n_blocks = p.N >> 5u;
        device const uchar* row_ptr = layer_buf + desc.trellis_off + size_t(row_idx) * n_blocks * 34u;
        for (uint blk = c_lane; blk < n_blocks; blk += 16u) {
            device const uchar* bp = row_ptr + blk * 34u;
            const float d = float(*reinterpret_cast<device const half*>(bp));
            device const char* qs = reinterpret_cast<device const char*>(bp + 2u);
            float4 tlo = float4(0.0f);
            float4 thi = float4(0.0f);
            const uint x_col = blk * 32u;
            for (uint c = 0u; c < 32u; ++c) {
                const float w = float(qs[c]);
                const uint xc = x_col + c;
                tlo.x = fma(w, xr0[xc], tlo.x);
                if (g_cnt > 1u) tlo.y = fma(w, xr1[xc], tlo.y);
                if (g_cnt > 2u) tlo.z = fma(w, xr2[xc], tlo.z);
                if (g_cnt > 3u) tlo.w = fma(w, xr3[xc], tlo.w);
                if (g_cnt > 4u) thi.x = fma(w, xr4[xc], thi.x);
                if (g_cnt > 5u) thi.y = fma(w, xr5[xc], thi.y);
                if (g_cnt > 6u) thi.z = fma(w, xr6[xc], thi.z);
                if (g_cnt > 7u) thi.w = fma(w, xr7[xc], thi.w);
            }
            acc_lo = fma(tlo, float4(d), acc_lo);
            if (g_cnt > 4u) acc_hi = fma(thi, float4(d), acc_hi);
        }
    }

    threadgroup float4 red_lo[16][17];
    threadgroup float4 red_hi[16][17];
    red_lo[r_local][c_lane] = acc_lo;
    if (g_cnt > 4u) red_hi[r_local][c_lane] = acc_hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_out = tid >> 4u;
    const uint c_out = tid & 15u;
    float4 vlo = red_lo[r_out][c_out];
    vlo += simd_shuffle_down(vlo, 8);
    vlo += simd_shuffle_down(vlo, 4);
    vlo += simd_shuffle_down(vlo, 2);
    vlo += simd_shuffle_down(vlo, 1);
    float4 vhi = float4(0.0f);
    if (g_cnt > 4u) {
        vhi = red_hi[r_out][c_out];
        vhi += simd_shuffle_down(vhi, 8);
        vhi += simd_shuffle_down(vhi, 4);
        vhi += simd_shuffle_down(vhi, 2);
        vhi += simd_shuffle_down(vhi, 1);
    }
    if (c_out == 0u) {
        const uint row_out = tr * 16u + r_out;
        z_out[size_t(g_start + 0u) * p.M + row_out] = vlo.x;
        if (g_cnt > 1u) z_out[size_t(g_start + 1u) * p.M + row_out] = vlo.y;
        if (g_cnt > 2u) z_out[size_t(g_start + 2u) * p.M + row_out] = vlo.z;
        if (g_cnt > 3u) z_out[size_t(g_start + 3u) * p.M + row_out] = vlo.w;
        if (g_cnt > 4u) z_out[size_t(g_start + 4u) * p.M + row_out] = vhi.x;
        if (g_cnt > 5u) z_out[size_t(g_start + 5u) * p.M + row_out] = vhi.y;
        if (g_cnt > 6u) z_out[size_t(g_start + 6u) * p.M + row_out] = vhi.z;
        if (g_cnt > 7u) z_out[size_t(g_start + 7u) * p.M + row_out] = vhi.w;
    }
}

// =============================================================================
// 6. Grouped-Expert Majorana 16x16 simdgroup_matrix MMA (128 threads = 4 simds)
//    - g_cnt == 1: exact 128-thread FP32 GEMV fast path (zero MMA waste)
//    - g_cnt >= 2: 2 tiles (tc0, tc0+1) unpacked in parallel into W_sm[2][16][16],
//                  multiplied against X_sm[2][8][16] via hardware simdgroup_half8x8
//                  -> simdgroup_float8x8 (FP32 accumulation)!
//    Grid: (M / 16, max_u, 1) x 128 threads.
// =============================================================================
kernel void majorana_moe_gemm_grouped_mma_f32(
    device const uchar* layer_buf [[buffer(0)]],
    device const MajoranaExpertDesc* descs [[buffer(1)]],
    constant half* t256 [[buffer(2)]],
    constant float* tfull_e [[buffer(3)]],
    device const MoeGroupMeta* meta [[buffer(4)]],
    device const float* x_rot [[buffer(5)]],
    device float* z_out [[buffer(6)]],
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tr = tgid.x;
    const uint u = tgid.y;
    const uint rb = p.M >> 4u;
    const uint cb = p.N >> 4u;
    if (tr >= rb || u >= meta->n_unique) return;

    const uint eid = uint(meta->unique_id[u]);
    const uint g_start = meta->group_start[u];
    const uint g_cnt = min(meta->group_count[u], 8u);
    const MajoranaExpertDesc desc = descs[eid * 3u + p.proj];

    // Fast path for singleton experts (common in small speculative batches):
    if (g_cnt == 1u) {
        const uint r_local = tid & 15u;
        const uint c_lane  = tid >> 4u;
        device const float* xr = x_rot + size_t(g_start) * p.N;
        float row_acc = majorana_moe_tile_accum_f32(layer_buf, desc, t256, tfull_e, xr, tr, rb, cb, r_local, c_lane);
        threadgroup float red[16][9];
        red[r_local][c_lane] = row_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v = red[tid >> 3u][tid & 7u];
        v += simd_shuffle_down(v, 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        if ((tid & 7u) == 0u) {
            z_out[size_t(g_start) * p.M + tr * 16u + (tid >> 3u)] = v;
        }
        return;
    }

    threadgroup half  W_sm[2][16][16];
    threadgroup half  X_sm[2][8][16];
    threadgroup float out_sm[2][16][8];

    const uint half_t  = tid >> 6u;     // 0 or 1 (tile tc0 vs tc0+1)
    const uint local64 = tid & 63u;     // 0..63 = r*4 + g
    const uint ur      = local64 >> 2u; // 0..15
    const uint ug      = local64 & 3u;  // 0..3
    const uint simd_id = tid >> 5u;     // 0..3
    const uint my_ht   = simd_id >> 1u; // 0 or 1
    const uint my_r0   = (simd_id & 1u) * 8u; // 0 or 8

    const uint base_w = rb + cb - 2u - tr;
    const uint rb_m1 = rb - 1u;
    const uint wpt = desc.words_per_tile;
    device const ushort* trellis_row = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off) + size_t(tr * cb) * wpt;
    device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (desc.kind == 0u) {
        const uint tbits = desc.tbits;
        const uint stream_bits = 64u * tbits;
        const uint bit_off = local64 * tbits;
        for (uint tc0 = 0u; tc0 < cb; tc0 += 2u) {
            const uint tc = tc0 + half_t;
            const uint widx0 = base_w - tc;
            const half gamma_h = wave_gamma[(widx0 >= rb_m1) ? (widx0 + 1u) : widx0];
            device const ushort* tw = trellis_row + size_t(tc) * wpt;
            const uint s = majorana_extract_u16_wrap(tw, bit_off, stream_bits);
            *reinterpret_cast<threadgroup half4*>(&W_sm[half_t][ur][ug * 4u]) = majorana_v4_decode4_ch(s, t256) * gamma_h;

            if (tid < 64u) {
                const uint xht  = tid >> 5u;
                const uint xtok = (tid >> 2u) & 7u;
                const uint xg4  = tid & 3u;
                half4 xv = (xtok < g_cnt)
                    ? half4(*reinterpret_cast<device const float4*>(x_rot + size_t(g_start + xtok) * p.N + (tc0 + xht) * 16u + xg4 * 4u))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&X_sm[xht][xtok][xg4 * 4u]) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &W_sm[my_ht][my_r0][0], 16u);
            simdgroup_load(mb0, &X_sm[my_ht][0][0], 16u, 0, true);
            simdgroup_multiply_accumulate(acc, ma0, mb0, acc);
            simdgroup_load(ma1, &W_sm[my_ht][my_r0][8], 16u);
            simdgroup_load(mb1, &X_sm[my_ht][0][8], 16u, 0, true);
            simdgroup_multiply_accumulate(acc, ma1, mb1, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (desc.kind == 1u) {
        const uint K = desc.tbits;
        const ushort a0 = (K == 1u) ? 0x9097u : ((K == 2u) ? 0x7AE6u : ((K == 3u) ? 0x7474u : 0x6A78u));
        const ushort a1 = (K == 1u) ? 0x97AEu : ((K == 2u) ? 0xC8B3u : ((K == 3u) ? 0xAB1Du : 0x85CFu));
        constant float* tf = tfull_e + (K - 1u) * 128u;
        const uint bit0 = (local64 * 4u) * K;
        const uint w0 = bit0 >> 4u;
        const uint sh0 = bit0 & 15u;

        for (uint tc0 = 0u; tc0 < cb; tc0 += 2u) {
            const uint tc = tc0 + half_t;
            const uint widx0 = base_w - tc;
            const half gamma_h = wave_gamma[(widx0 >= rb_m1) ? (widx0 + 1u) : widx0];
            device const ushort* tw = trellis_row + size_t(tc) * wpt;
            uint2 win = majorana_shl_win(majorana_load_win32x2(tw, w0, wpt), sh0);
            ushort s0 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
            ushort s1 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
            ushort s2 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
            ushort s3 = ushort(win.x >> 16u);
            half4 wh = half4(
                half(tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)]),
                half(tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)]),
                half(tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)]),
                half(tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)])
            ) * gamma_h;
            *reinterpret_cast<threadgroup half4*>(&W_sm[half_t][ur][ug * 4u]) = wh;

            if (tid < 64u) {
                const uint xht  = tid >> 5u;
                const uint xtok = (tid >> 2u) & 7u;
                const uint xg4  = tid & 3u;
                half4 xv = (xtok < g_cnt)
                    ? half4(*reinterpret_cast<device const float4*>(x_rot + size_t(g_start + xtok) * p.N + (tc0 + xht) * 16u + xg4 * 4u))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&X_sm[xht][xtok][xg4 * 4u]) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &W_sm[my_ht][my_r0][0], 16u);
            simdgroup_load(mb0, &X_sm[my_ht][0][0], 16u, 0, true);
            simdgroup_multiply_accumulate(acc, ma0, mb0, acc);
            simdgroup_load(ma1, &W_sm[my_ht][my_r0][8], 16u);
            simdgroup_load(mb1, &X_sm[my_ht][0][8], 16u, 0, true);
            simdgroup_multiply_accumulate(acc, ma1, mb1, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint n_blocks = cb >> 1u;
        device const uchar* row_ptr = layer_buf + desc.trellis_off + size_t(tr * 16u + ur) * n_blocks * 34u;
        for (uint tc0 = 0u; tc0 < cb; tc0 += 2u) {
            const uint blk = tc0 >> 1u;
            device const uchar* bp = row_ptr + blk * 34u;
            const half dh = *reinterpret_cast<device const half*>(bp);
            device const char* qs = reinterpret_cast<device const char*>(bp + 2u) + half_t * 16u + ug * 4u;
            half4 wh = half4(half(qs[0]), half(qs[1]), half(qs[2]), half(qs[3])) * dh;
            *reinterpret_cast<threadgroup half4*>(&W_sm[half_t][ur][ug * 4u]) = wh;

            if (tid < 64u) {
                const uint xht  = tid >> 5u;
                const uint xtok = (tid >> 2u) & 7u;
                const uint xg4  = tid & 3u;
                half4 xv = (xtok < g_cnt)
                    ? half4(*reinterpret_cast<device const float4*>(x_rot + size_t(g_start + xtok) * p.N + (tc0 + xht) * 16u + xg4 * 4u))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&X_sm[xht][xtok][xg4 * 4u]) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &W_sm[my_ht][my_r0][0], 16u);
            simdgroup_load(mb0, &X_sm[my_ht][0][0], 16u, 0, true);
            simdgroup_multiply_accumulate(acc, ma0, mb0, acc);
            simdgroup_load(ma1, &W_sm[my_ht][my_r0][8], 16u);
            simdgroup_load(mb1, &X_sm[my_ht][0][8], 16u, 0, true);
            simdgroup_multiply_accumulate(acc, ma1, mb1, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc, &out_sm[my_ht][my_r0][0], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_out = tid >> 3u; // 0..15
    const uint t_out = tid & 7u;  // 0..7
    if (t_out < g_cnt) {
        z_out[size_t(g_start + t_out) * p.M + tr * 16u + r_out] = out_sm[0][r_out][t_out] + out_sm[1][r_out][t_out];
    }
}

// =============================================================================
// 6. VQ4D-u8 (2.125 bpw, AoSoA16, 2 KB threadgroup SRAM LUT) — Experimental
//    Repacks Majorana-1 rotated weights on GPU into 4D vector-quantized u8 indices
//    + per-128 RMS half scales (with desc.wscale folded in).
//    On M1 Pro: ~9-10 ms for all 48 visits x 8 experts (vs 43.5 ms trellis)!
// =============================================================================
struct MajoranaVq4dRepackParams {
    uint M;
    uint K;
    uint proj; // 0=gate, 1=up, 2=down
    uint n_experts;
};

kernel void majorana_repack_vq4d_u8(
    device const uchar* layer_buf [[buffer(0)]],
    device const MajoranaExpertDesc* descs [[buffer(1)]],
    constant half* t256 [[buffer(2)]],
    constant float* tfull_e [[buffer(3)]],
    device const half4* lut_in [[buffer(4)]], // [256] universal 4D Gaussian codebook
    device uint32_t* w_out [[buffer(5)]],     // [E, M/16, K/16, 16] u32
    device half* s_out [[buffer(6)]],         // [E, M/16, K/128, 16] half
    constant MajoranaVq4dRepackParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], // (tr = M/16, blk128 = K/128, eid = 0..127)
    uint tid [[thread_index_in_threadgroup]]     // 128 threads = 16 r_local x 8 c_lane
) {
    threadgroup float4 sm_lut[256];
    threadgroup float  sm_c2[256];
    {
        float4 c0 = float4(lut_in[tid]);
        float4 c1 = float4(lut_in[tid + 128u]);
        sm_lut[tid]        = c0;
        sm_c2[tid]         = dot(c0, c0);
        sm_lut[tid + 128u] = c1;
        sm_c2[tid + 128u]  = dot(c1, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr      = tgid.x;
    const uint blk128  = tgid.y;
    const uint eid     = tgid.z;
    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint tc      = blk128 * 8u + c_lane;

    const uint rb = p.M >> 4u;
    const uint cb = p.K >> 4u;
    const uint k128 = p.K >> 7u;
    const MajoranaExpertDesc desc = descs[eid * 3u + p.proj];

    // 1. Dequantize 16 weights for (tr, tc, r_local) into 4 x float4
    float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f), v3 = float4(0.0f);
    if (desc.kind == 0u) {
        constant float* t256f = reinterpret_cast<constant float*>(t256 + 256u);
        device const ushort* tw = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off)
                                + size_t(tr * cb + tc) * desc.words_per_tile;
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
        const uint tbits = desc.tbits;
        const uint bit0 = (r_local * 4u) * tbits;
        uint2 win = majorana_shl_win(majorana_load_win32x2(tw, bit0 >> 4u, desc.words_per_tile), bit0 & 15u);
        v0 = majorana_v4_decode4_cf(win.x >> 16u, t256f) * gamma; win = majorana_shl_nz(win, tbits);
        v1 = majorana_v4_decode4_cf(win.x >> 16u, t256f) * gamma; win = majorana_shl_nz(win, tbits);
        v2 = majorana_v4_decode4_cf(win.x >> 16u, t256f) * gamma; win = majorana_shl_nz(win, tbits);
        v3 = majorana_v4_decode4_cf(win.x >> 16u, t256f) * gamma;
    } else if (desc.kind == 1u) {
        const uint K = desc.tbits;
        const ushort a0 = (K == 1u) ? 0x9097u : ((K == 2u) ? 0x7AE6u : ((K == 3u) ? 0x7474u : 0x6A78u));
        const ushort a1 = (K == 1u) ? 0x97AEu : ((K == 2u) ? 0xC8B3u : ((K == 3u) ? 0xAB1Du : 0x85CFu));
        constant float* tf = tfull_e + (K - 1u) * 128u;
        device const ushort* tw = reinterpret_cast<device const ushort*>(layer_buf + desc.trellis_off)
                                + size_t(tr * cb + tc) * desc.words_per_tile;
        device const half* wave_gamma = reinterpret_cast<device const half*>(layer_buf + desc.wg_off);
        const float gamma = float(wave_gamma[majorana_wave_idx(rb, cb, tr, tc)]);
        const uint w0 = r_local * K;
        float4 vs[4];
        if (K <= 3u) {
            uint2 win = majorana_load_win32x2(tw, w0, desc.words_per_tile);
            for (uint g = 0u; g < 4u; ++g) {
                ushort s0 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                ushort s1 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                ushort s2 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                ushort s3 = ushort(win.x >> 16u); win = majorana_shl_nz(win, K);
                vs[g] = float4(
                    tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)],
                    tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)],
                    tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)],
                    tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)]
                ) * gamma;
            }
        } else {
            uint2 win0 = majorana_load_win32x2(tw, w0, desc.words_per_tile);
            uint2 win1 = majorana_load_win32x2(tw, w0 + 2u, desc.words_per_tile);
            for (uint g = 0u; g < 2u; ++g) {
                ushort s0 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                ushort s1 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                ushort s2 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                ushort s3 = ushort(win0.x >> 16u); win0 = majorana_shl_nz(win0, 4u);
                vs[g] = float4(
                    tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)],
                    tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)],
                    tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)],
                    tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)]
                ) * gamma;
            }
            for (uint g = 2u; g < 4u; ++g) {
                ushort s0 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                ushort s1 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                ushort s2 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                ushort s3 = ushort(win1.x >> 16u); win1 = majorana_shl_nz(win1, 4u);
                vs[g] = float4(
                    tf[(ushort(s0 * a0) >> 10u) + (ushort(s0 * a1) >> 10u)],
                    tf[(ushort(s1 * a0) >> 10u) + (ushort(s1 * a1) >> 10u)],
                    tf[(ushort(s2 * a0) >> 10u) + (ushort(s2 * a1) >> 10u)],
                    tf[(ushort(s3 * a0) >> 10u) + (ushort(s3 * a1) >> 10u)]
                ) * gamma;
            }
        }
        v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3];
    } else {
        // Rare Q8_0 fallback (kind == 2)
        const uint row_idx = tr * 16u + r_local;
        const uint n_blocks = cb >> 1u;
        const uint blk = tc >> 1u;
        const uint half_off = (tc & 1u) * 16u;
        device const uchar* bp = layer_buf + desc.trellis_off + (size_t(row_idx) * n_blocks + blk) * 34u;
        const float d = float(*reinterpret_cast<device const half*>(bp));
        device const char* qs = reinterpret_cast<device const char*>(bp + 2u) + half_off;
        v0 = float4(qs[0],  qs[1],  qs[2],  qs[3])  * d;
        v1 = float4(qs[4],  qs[5],  qs[6],  qs[7])  * d;
        v2 = float4(qs[8],  qs[9],  qs[10], qs[11]) * d;
        v3 = float4(qs[12], qs[13], qs[14], qs[15]) * d;
    }

    // 2. Reduce sum-of-squares across 8 c_lanes (= 128 weights per row)
    threadgroup float red[16][9];
    red[r_local][c_lane] = dot(v0, v0) + dot(v1, v1) + dot(v2, v2) + dot(v3, v3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                 + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
    float rms = sqrt(tot_sq * (1.0f / 128.0f));
    float inv_rms = (rms > 1e-8f) ? (1.0f / rms) : 0.0f;

    const size_t tile_idx = size_t(eid) * rb + tr;
    if (c_lane == 0u) {
        s_out[tile_idx * k128 * 16u + blk128 * 16u + r_local] = half(rms);
    }

    // 3. Nearest-centroid search in 256-entry 4D Gaussian codebook (in SRAM)
    v0 *= inv_rms; v1 *= inv_rms; v2 *= inv_rms; v3 *= inv_rms;
    float best_d0 = 1e30f, best_d1 = 1e30f, best_d2 = 1e30f, best_d3 = 1e30f;
    uint  best_i0 = 0u,    best_i1 = 0u,    best_i2 = 0u,    best_i3 = 0u;
    for (uint k = 0u; k < 256u; ++k) {
        float4 c = sm_lut[k];
        float c2 = sm_c2[k];
        float d0 = c2 - 2.0f * dot(v0, c);
        if (d0 < best_d0) { best_d0 = d0; best_i0 = k; }
        float d1 = c2 - 2.0f * dot(v1, c);
        if (d1 < best_d1) { best_d1 = d1; best_i1 = k; }
        float d2 = c2 - 2.0f * dot(v2, c);
        if (d2 < best_d2) { best_d2 = d2; best_i2 = k; }
        float d3 = c2 - 2.0f * dot(v3, c);
        if (d3 < best_d3) { best_d3 = d3; best_i3 = k; }
    }
    uint32_t packed = best_i0 | (best_i1 << 8u) | (best_i2 << 16u) | (best_i3 << 24u);
    w_out[tile_idx * cb * 16u + tc * 16u + r_local] = packed;
}

// Stage 2 (VQ4D-u8): Parallel Gate + Up in ONE dispatch (AoSoA16, 2 KB SRAM LUT)
// Grid: (N_FF >> 4, top_k * 2, B), TG: 128 threads = 16 r_local x 8 c_lane
kernel void majorana_vq4d_gemv_gu_top8_b_f32(
    device const uint32_t* w_g [[buffer(0)]],
    device const half* s_g [[buffer(1)]],
    device const uint32_t* w_u [[buffer(2)]],
    device const half* s_u [[buffer(3)]],
    device const half4* lut_in [[buffer(4)]], // [256]
    device const uint* router_ids [[buffer(5)]],
    device const float* x_rot_g [[buffer(6)]],
    device const float* x_rot_u [[buffer(7)]],
    device float* z_g [[buffer(8)]],
    device float* z_u [[buffer(9)]],
    constant MajoranaMoeGemvParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[256];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint is_up = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k_slot = is_up ? (tgid.y - p.top_k) : tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k16 * 16u;
    device const half*     s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>((is_up ? x_rot_u : x_rot_g) + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half hsum = dot(half4(x_row[x_base + 0u]), sm_lut[(pack       ) & 0xFFu])
                  + dot(half4(x_row[x_base + 1u]), sm_lut[(pack >>  8u) & 0xFFu])
                  + dot(half4(x_row[x_base + 2u]), sm_lut[(pack >> 16u) & 0xFFu])
                  + dot(half4(x_row[x_base + 3u]), sm_lut[(pack >> 24u) & 0xFFu]);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        device float* z_dst = is_up ? z_u : z_g;
        z_dst[size_t(slot_idx) * p.M + row] = total;
    }
}

// Stage 4 (VQ4D-u8): Down projection (AoSoA16, 2 KB SRAM LUT)
// Grid: (D >> 4, top_k, B), TG: 128 threads = 16 r_local x 8 c_lane
kernel void majorana_vq4d_gemv_dn_top8_b_f32(
    device const uint32_t* w_d [[buffer(0)]],
    device const half* s_d [[buffer(1)]],
    device const half4* lut_in [[buffer(2)]], // [256]
    device const uint* router_ids [[buffer(3)]],
    device const float* h_rot [[buffer(4)]],
    device float* z_d [[buffer(5)]],
    constant MajoranaMoeGemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[256];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint k_slot = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_d + tile_idx * k16 * 16u;
    device const half*     s_tile = s_d + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>(h_rot + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half hsum = dot(half4(x_row[x_base + 0u]), sm_lut[(pack       ) & 0xFFu])
                  + dot(half4(x_row[x_base + 1u]), sm_lut[(pack >>  8u) & 0xFFu])
                  + dot(half4(x_row[x_base + 2u]), sm_lut[(pack >> 16u) & 0xFFu])
                  + dot(half4(x_row[x_base + 3u]), sm_lut[(pack >> 24u) & 0xFFu]);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        z_d[size_t(slot_idx) * p.M + row] = total;
    }
}

// Grouped VQ4D-u8 GEMM for B > 1 (reads W_aosoa16 & S_aosoa16 ONCE across g_cnt=1..8 tokens!)
// Grid: (M >> 4, max_u, 1), TG: 128 threads = 16 r_local x 8 c_lane
kernel void majorana_vq4d_gemm_grouped_f32(
    device const uint32_t* w_proj [[buffer(0)]],
    device const half* s_proj [[buffer(1)]],
    device const half4* lut_in [[buffer(2)]], // [256]
    device const MoeGroupMeta* meta [[buffer(3)]],
    device const float* x_rot [[buffer(4)]],
    device float* z_out [[buffer(5)]],
    constant MajoranaMoeGemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint g_idx = tgid.y;
    if (g_idx >= meta->n_unique) return;

    const uint eid     = uint(meta->unique_id[g_idx]);
    const uint g_start = meta->group_start[g_idx];
    const uint g_cnt   = min(meta->group_count[g_idx], 8u); // 1..8

    threadgroup half4 sm_lut[256];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr      = tgid.x;
    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_proj + tile_idx * k16 * 16u;
    device const half*     s_tile = s_proj + tile_idx * k128 * 16u;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const float sc      = float(s_tile[blk * 16u + r_local]);
        const uint x_base   = w_idx * 4u;

        const half4 w0 = sm_lut[(pack       ) & 0xFFu];
        const half4 w1 = sm_lut[(pack >>  8u) & 0xFFu];
        const half4 w2 = sm_lut[(pack >> 16u) & 0xFFu];
        const half4 w3 = sm_lut[(pack >> 24u) & 0xFFu];

        for (uint t = 0u; t < g_cnt; ++t) {
            device const float4* xr = reinterpret_cast<device const float4*>(x_rot + size_t(g_start + t) * p.N) + x_base;
            half hsum = dot(half4(xr[0]), w0)
                      + dot(half4(xr[1]), w1)
                      + dot(half4(xr[2]), w2)
                      + dot(half4(xr[3]), w3);
            acc[t] = fma(float(hsum), sc, acc[t]);
        }
    }

    threadgroup float red[16][9];
    for (uint t = 0u; t < g_cnt; ++t) {
        red[r_local][c_lane] = acc[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c_lane == 0u && row < p.M) {
            float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                        + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
            z_out[size_t(g_start + t) * p.M + row] = total;
        }
        if (t + 1u < g_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 32c. MLX Affine 4-bit (group_size=64) GEMV & Hardware MMA GEMM
//      Exact MLX packing: 8 unsigned 4-bit nibbles (LSB first) per uint32 + bf16 scale & bias.
// ============================================================================
kernel void gemv_mlx_q4_g64_f32(
    device const uint* W       [[buffer(0)]], // [M, K/8] uint32
    device const ushort* sc    [[buffer(1)]], // [M, K/64] bf16
    device const ushort* bi    [[buffer(2)]], // [M, K/64] bf16
    device const float* x      [[buffer(3)]], // [B, K]
    device float* y            [[buffer(4)]], // [B, M]
    constant GemvParams& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M) return;

    uint n_groups = p.K >> 6;
    device const uint*   w_row = W  + size_t(row) * size_t(p.K >> 3);
    device const ushort* s_row = sc + size_t(row) * size_t(n_groups);
    device const ushort* b_row = bi + size_t(row) * size_t(n_groups);
    device const float*  x_row = x  + size_t(b_idx) * size_t(p.K);

    uint grp_lane = lane >> 3; // 0..3
    uint sub      = lane & 7u; // 0..7 (8 uint32s/group = 1 uint32 per lane)
    uint x_off    = sub << 3;

    float acc = 0.0f;
    for (uint g = grp_lane; g < n_groups; g += 4u) {
        float s = as_type<float>(uint(s_row[g]) << 16);
        float z = as_type<float>(uint(b_row[g]) << 16);
        uint u = w_row[(g << 3) + sub];

        // FP32 magic-bias unpack: as_type<float>(0x4B400000 | q) - 12582912.0f == float(q) bit-exact!
        const float4 magic = float4(12582912.0f);
        float4 q0 = as_type<float4>(uint4(
            0x4B400000u | ( u         & 0xFu),
            0x4B400000u | ((u >>  4u) & 0xFu),
            0x4B400000u | ((u >>  8u) & 0xFu),
            0x4B400000u | ((u >> 12u) & 0xFu)
        )) - magic;
        float4 q1 = as_type<float4>(uint4(
            0x4B400000u | ((u >> 16u) & 0xFu),
            0x4B400000u | ((u >> 20u) & 0xFu),
            0x4B400000u | ((u >> 24u) & 0xFu),
            0x4B400000u | ((u >> 28u) & 0xFu)
        )) - magic;

        uint base = (g << 6) + x_off;
        float4 x0 = *reinterpret_cast<device const float4*>(x_row + base);
        float4 x1 = *reinterpret_cast<device const float4*>(x_row + base + 4u);

        float qdot = dot(q0, x0) + dot(q1, x1);
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        acc = fma(s, qdot, fma(z, xsum, acc));
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        y[size_t(b_idx) * size_t(p.M) + row] = sum;
    }
}

kernel void gemm_mlx_q4_g64_b_f32(
    device const uint* W       [[buffer(0)]], // [M, K/8] uint32
    device const ushort* sc    [[buffer(1)]], // [M, K/64] bf16
    device const ushort* bi    [[buffer(2)]], // [M, K/64] bf16
    device const float* x      [[buffer(3)]], // [B, K]
    device float* y            [[buffer(4)]], // [B, M]
    constant GemmQ8Params& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b0  = tgid.y * 8u;
    if (row >= p.M || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    uint n_groups = p.K >> 6;
    device const uint*   w_row = W  + size_t(row) * size_t(p.K >> 3);
    device const ushort* s_row = sc + size_t(row) * size_t(n_groups);
    device const ushort* b_row = bi + size_t(row) * size_t(n_groups);

    uint grp_lane = lane >> 3;
    uint sub      = lane & 7u;
    uint x_off    = sub << 3;

    if (nb == 4u) {
        device const float* xr0 = x + size_t(b0 + 0u) * size_t(p.K);
        device const float* xr1 = x + size_t(b0 + 1u) * size_t(p.K);
        device const float* xr2 = x + size_t(b0 + 2u) * size_t(p.K);
        device const float* xr3 = x + size_t(b0 + 3u) * size_t(p.K);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = grp_lane; g < n_groups; g += 4u) {
            float s = as_type<float>(uint(s_row[g]) << 16);
            float z = as_type<float>(uint(b_row[g]) << 16);
            uint u = w_row[(g << 3) + sub];

            float4 q0 = float4(
                float( u         & 0xFu),
                float((u >>  4u) & 0xFu),
                float((u >>  8u) & 0xFu),
                float((u >> 12u) & 0xFu)
            );
            float4 q1 = float4(
                float((u >> 16u) & 0xFu),
                float((u >> 20u) & 0xFu),
                float((u >> 24u) & 0xFu),
                float((u >> 28u) & 0xFu)
            );

            uint base = (g << 6) + x_off;
            {
                float4 x0 = *reinterpret_cast<device const float4*>(xr0 + base);
                float4 x1 = *reinterpret_cast<device const float4*>(xr0 + base + 4u);
                acc0 = fma(s, dot(q0, x0) + dot(q1, x1), fma(z, (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), acc0));
            }
            {
                float4 x0 = *reinterpret_cast<device const float4*>(xr1 + base);
                float4 x1 = *reinterpret_cast<device const float4*>(xr1 + base + 4u);
                acc1 = fma(s, dot(q0, x0) + dot(q1, x1), fma(z, (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), acc1));
            }
            {
                float4 x0 = *reinterpret_cast<device const float4*>(xr2 + base);
                float4 x1 = *reinterpret_cast<device const float4*>(xr2 + base + 4u);
                acc2 = fma(s, dot(q0, x0) + dot(q1, x1), fma(z, (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), acc2));
            }
            {
                float4 x0 = *reinterpret_cast<device const float4*>(xr3 + base);
                float4 x1 = *reinterpret_cast<device const float4*>(xr3 + base + 4u);
                acc3 = fma(s, dot(q0, x0) + dot(q1, x1), fma(z, (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), acc3));
            }
        }
        float s0 = simd_sum(acc0);
        float s1 = simd_sum(acc1);
        float s2 = simd_sum(acc2);
        float s3 = simd_sum(acc3);
        if (lane == 0u) {
            y[size_t(b0 + 0u) * size_t(p.M) + row] = s0;
            y[size_t(b0 + 1u) * size_t(p.M) + row] = s1;
            y[size_t(b0 + 2u) * size_t(p.M) + row] = s2;
            y[size_t(b0 + 3u) * size_t(p.M) + row] = s3;
        }
        return;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint g = grp_lane; g < n_groups; g += 4u) {
        float s = as_type<float>(uint(s_row[g]) << 16);
        float z = as_type<float>(uint(b_row[g]) << 16);
        uint u = w_row[(g << 3) + sub];

        // FP32 magic-bias unpack: as_type<float>(0x4B400000 | q) - 12582912.0f == float(q) bit-exact!
        const float4 magic = float4(12582912.0f);
        float4 q0 = as_type<float4>(uint4(
            0x4B400000u | ( u         & 0xFu),
            0x4B400000u | ((u >>  4u) & 0xFu),
            0x4B400000u | ((u >>  8u) & 0xFu),
            0x4B400000u | ((u >> 12u) & 0xFu)
        )) - magic;
        float4 q1 = as_type<float4>(uint4(
            0x4B400000u | ((u >> 16u) & 0xFu),
            0x4B400000u | ((u >> 20u) & 0xFu),
            0x4B400000u | ((u >> 24u) & 0xFu),
            0x4B400000u | ((u >> 28u) & 0xFu)
        )) - magic;

        uint base = (g << 6) + x_off;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            if (c < nb) {
                device const float* xr = x + size_t(b0 + c) * size_t(p.K) + base;
                float4 x0 = *reinterpret_cast<device const float4*>(xr);
                float4 x1 = *reinterpret_cast<device const float4*>(xr + 4u);
                float qdot = dot(q0, x0) + dot(q1, x1);
                float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
                acc[c] = fma(s, qdot, fma(z, xsum, acc[c]));
            }
        }
    }

    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        if (c < nb) {
            float sum = simd_sum(acc[c]);
            if (lane == 0u) {
                y[size_t(b0 + c) * size_t(p.M) + row] = sum;
            }
        }
    }
}

kernel void gemm_mlx_q4_g64_mma_f32(
    device const uint* W       [[buffer(0)]], // [M, K/8] uint32
    device const ushort* sc    [[buffer(1)]], // [M, K/64] bf16
    device const ushort* bi    [[buffer(2)]], // [M, K/64] bf16
    device const float* x      [[buffer(3)]], // [B, K]
    device float* y            [[buffer(4)]], // [B, M]
    constant GemmQ8Params& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 32u;
    uint b0 = tgid.y * 64u;
    if (m0 >= p.M || b0 >= p.B) return;

    uint n_blk32  = p.K >> 5;
    uint n_groups = p.K >> 6;

    threadgroup float sm_buf[2048];
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_buf);
    threadgroup half* sm_w = sm_x + 64u * 40u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr0 = tid >> 2;         // 0..31
    uint xr1 = xr0 + 32u;        // 32..63
    uint xq  = tid & 3u;         // 0..3
    uint xc  = xq << 3;          // 0, 8, 16, 24
    uint g_b0 = b0 + xr0;
    uint g_b1 = b0 + xr1;
    bool xv0 = (g_b0 < p.B);
    bool xv1 = (g_b1 < p.B);

    uint wr = xr0;
    uint wq = xq;
    uint wc = xc;
    uint g_m = m0 + wr;
    bool w_valid = (g_m < p.M);

    device const uint*   w_row_u32 = w_valid ? (W  + size_t(g_m) * size_t(p.K >> 3)) : nullptr;
    device const ushort* s_row     = w_valid ? (sc + size_t(g_m) * size_t(n_groups)) : nullptr;
    device const ushort* b_row     = w_valid ? (bi + size_t(g_m) * size_t(n_groups)) : nullptr;

    for (uint blk = 0u; blk < n_blk32; ++blk) {
        uint k_base = blk << 5;
        uint g = blk >> 1;

        threadgroup half* dst_x0 = sm_x + xr0 * 40u + xc;
        if (xv0) {
            device const float* xp0 = x + size_t(g_b0) * size_t(p.K) + k_base + xc;
            *reinterpret_cast<threadgroup half4*>(dst_x0)      = half4(*reinterpret_cast<device const float4*>(xp0));
            *reinterpret_cast<threadgroup half4*>(dst_x0 + 4u) = half4(*reinterpret_cast<device const float4*>(xp0 + 4u));
        } else {
            *reinterpret_cast<threadgroup half4*>(dst_x0)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(dst_x0 + 4u) = half4(0.0h);
        }

        threadgroup half* dst_x1 = sm_x + xr1 * 40u + xc;
        if (xv1) {
            device const float* xp1 = x + size_t(g_b1) * size_t(p.K) + k_base + xc;
            *reinterpret_cast<threadgroup half4*>(dst_x1)      = half4(*reinterpret_cast<device const float4*>(xp1));
            *reinterpret_cast<threadgroup half4*>(dst_x1 + 4u) = half4(*reinterpret_cast<device const float4*>(xp1 + 4u));
        } else {
            *reinterpret_cast<threadgroup half4*>(dst_x1)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(dst_x1 + 4u) = half4(0.0h);
        }

        threadgroup half* dst_w = sm_w + wr * 40u + wc;
        if (w_valid) {
            float s = as_type<float>(uint(s_row[g]) << 16);
            float z = as_type<float>(uint(b_row[g]) << 16);
            uint u = w_row_u32[(blk << 2) + wq];
            dst_w[0] = half(fma(s, float( u         & 0xFu), z));
            dst_w[1] = half(fma(s, float((u >>  4u) & 0xFu), z));
            dst_w[2] = half(fma(s, float((u >>  8u) & 0xFu), z));
            dst_w[3] = half(fma(s, float((u >> 12u) & 0xFu), z));
            dst_w[4] = half(fma(s, float((u >> 16u) & 0xFu), z));
            dst_w[5] = half(fma(s, float((u >> 20u) & 0xFu), z));
            dst_w[6] = half(fma(s, float((u >> 24u) & 0xFu), z));
            dst_w[7] = half(fma(s, float((u >> 28u) & 0xFu), z));
        } else {
            *reinterpret_cast<threadgroup half4*>(dst_w)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(dst_w + 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* sg_w = sm_w + simd_id * 8u * 40u;
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sg_w + kk, 40u);
            simdgroup_load(mb, sm_x + 0u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
            simdgroup_load(mb, sm_x + 1u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            simdgroup_load(mb, sm_x + 2u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc2, ma, mb, acc2);
            simdgroup_load(mb, sm_x + 3u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc3, ma, mb, acc3);
            simdgroup_load(mb, sm_x + 4u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc4, ma, mb, acc4);
            simdgroup_load(mb, sm_x + 5u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc5, ma, mb, acc5);
            simdgroup_load(mb, sm_x + 6u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc6, ma, mb, acc6);
            simdgroup_load(mb, sm_x + 7u * 8u * 40u + kk, 40u, 0, true);
            simdgroup_multiply_accumulate(acc7, ma, mb, acc7);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, sm_buf + (simd_id * 8u + 0u) * 64u, 8u);
    simdgroup_store(acc1, sm_buf + (simd_id * 8u + 1u) * 64u, 8u);
    simdgroup_store(acc2, sm_buf + (simd_id * 8u + 2u) * 64u, 8u);
    simdgroup_store(acc3, sm_buf + (simd_id * 8u + 3u) * 64u, 8u);
    simdgroup_store(acc4, sm_buf + (simd_id * 8u + 4u) * 64u, 8u);
    simdgroup_store(acc5, sm_buf + (simd_id * 8u + 5u) * 64u, 8u);
    simdgroup_store(acc6, sm_buf + (simd_id * 8u + 6u) * 64u, 8u);
    simdgroup_store(acc7, sm_buf + (simd_id * 8u + 7u) * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 16u; ++pass) {
        uint idx = tid + pass * 128u;
        uint blk64 = idx >> 6;
        uint sg = blk64 >> 3;
        uint jb = blk64 & 7u;
        uint rem = idx & 63u;
        uint lm = rem & 7u;
        uint lb = rem >> 3;
        uint gm = m0 + sg * 8u + lm;
        uint gb = b0 + jb * 8u + lb;
        if (gm < p.M && gb < p.B) {
            y[size_t(gb) * size_t(p.M) + gm] = sm_buf[blk64 * 64u + lm * 8u + lb];
        }
    }
}


// ============================================================================
// Lattice v0.2 Hybrid Codebook MoE Kernels (VQ4D-9b-sgn, VQ4D-10b-sgn, VQ8D-u8)
// ============================================================================

// Mode 1: VQ4D-9b-sgn Gate+Up (half4[256] = 2 KB SRAM, 2.375 bpw, SQNR 11.78 dB)
// Grid: (N_FF >> 4, top_k * 2, B), TG: 128 threads = 16 r_local x 8 c_lane
kernel void majorana_vq4d9b_gemv_gu_top8_b_f32(
    device const uint32_t* w_g [[buffer(0)]],
    device const uint32_t* h_g [[buffer(1)]],
    device const half* s_g [[buffer(2)]],
    device const uint32_t* w_u [[buffer(3)]],
    device const uint32_t* h_u [[buffer(4)]],
    device const half* s_u [[buffer(5)]],
    device const half4* lut_in [[buffer(6)]], // [256]
    device const uint* router_ids [[buffer(7)]],
    device const float* x_rot_g [[buffer(8)]],
    device const float* x_rot_u [[buffer(9)]],
    device float* z_g [[buffer(10)]],
    device float* z_u [[buffer(11)]],
    constant MajoranaMoeGemvParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[256];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint is_up = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k_slot = is_up ? (tgid.y - p.top_k) : tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k16 * 16u;
    device const uint32_t* h_tile = (is_up ? h_u : h_g) + tile_idx * k128 * 16u;
    device const half*     s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>((is_up ? x_rot_u : x_rot_g) + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t sgn  = h_tile[blk * 16u + r_local] >> (c_lane * 4u);
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[(pack       ) & 0xFFu]);
        half d1 = dot(half4(x_row[x_base + 1u]), sm_lut[(pack >>  8u) & 0xFFu]);
        half d2 = dot(half4(x_row[x_base + 2u]), sm_lut[(pack >> 16u) & 0xFFu]);
        half d3 = dot(half4(x_row[x_base + 3u]), sm_lut[(pack >> 24u) & 0xFFu]);
        half hsum = select(d0, -d0, (sgn & 1u) != 0u)
                  + select(d1, -d1, (sgn & 2u) != 0u)
                  + select(d2, -d2, (sgn & 4u) != 0u)
                  + select(d3, -d3, (sgn & 8u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        device float* z_dst = is_up ? z_u : z_g;
        z_dst[size_t(slot_idx) * p.M + row] = total;
    }
}

// Mode 1: VQ4D-9b-sgn Down
kernel void majorana_vq4d9b_gemv_dn_top8_b_f32(
    device const uint32_t* w_d [[buffer(0)]],
    device const uint32_t* h_d [[buffer(1)]],
    device const half* s_d [[buffer(2)]],
    device const half4* lut_in [[buffer(3)]], // [256]
    device const uint* router_ids [[buffer(4)]],
    device const float* h_rot [[buffer(5)]],
    device float* z_d [[buffer(6)]],
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[256];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint k_slot = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_d + tile_idx * k16 * 16u;
    device const uint32_t* h_tile = h_d + tile_idx * k128 * 16u;
    device const half*     s_tile = s_d + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>(h_rot + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t sgn  = h_tile[blk * 16u + r_local] >> (c_lane * 4u);
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[(pack       ) & 0xFFu]);
        half d1 = dot(half4(x_row[x_base + 1u]), sm_lut[(pack >>  8u) & 0xFFu]);
        half d2 = dot(half4(x_row[x_base + 2u]), sm_lut[(pack >> 16u) & 0xFFu]);
        half d3 = dot(half4(x_row[x_base + 3u]), sm_lut[(pack >> 24u) & 0xFFu]);
        half hsum = select(d0, -d0, (sgn & 1u) != 0u)
                  + select(d1, -d1, (sgn & 2u) != 0u)
                  + select(d2, -d2, (sgn & 4u) != 0u)
                  + select(d3, -d3, (sgn & 8u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        z_d[size_t(slot_idx) * p.M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                                          + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
    }
}

// Mode 2: VQ4D-10b-sgn Gate+Up (half4[512] = 4 KB SRAM, 2.625 bpw, SQNR 13.23 dB)
kernel void majorana_vq4d10b_gemv_gu_top8_b_f32(
    device const uint32_t* w_g [[buffer(0)]],
    device const uint32_t* h_g [[buffer(1)]],
    device const half* s_g [[buffer(2)]],
    device const uint32_t* w_u [[buffer(3)]],
    device const uint32_t* h_u [[buffer(4)]],
    device const half* s_u [[buffer(5)]],
    device const half4* lut_in [[buffer(6)]], // [512]
    device const uint* router_ids [[buffer(7)]],
    device const float* x_rot_g [[buffer(8)]],
    device const float* x_rot_u [[buffer(9)]],
    device float* z_g [[buffer(10)]],
    device float* z_u [[buffer(11)]],
    constant MajoranaMoeGemvParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[512];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    sm_lut[tid + 256u] = lut_in[tid + 256u];
    sm_lut[tid + 384u] = lut_in[tid + 384u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint is_up = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k_slot = is_up ? (tgid.y - p.top_k) : tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k16 * 16u;
    device const uint32_t* h_tile = (is_up ? h_u : h_g) + tile_idx * (k128 * 2u) * 16u;
    device const half*     s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>((is_up ? x_rot_u : x_rot_g) + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t hi32 = h_tile[(blk * 2u + (c_lane >> 2u)) * 16u + r_local];
        const uint32_t hi   = (hi32 >> ((c_lane & 3u) * 8u)) & 0xFFu;
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[((pack       ) & 0xFFu) | ((hi & 0x01u) << 8u)]);
        half d1 = dot(half4(x_row[x_base + 1u]), sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x04u) << 6u)]);
        half d2 = dot(half4(x_row[x_base + 2u]), sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x10u) << 4u)]);
        half d3 = dot(half4(x_row[x_base + 3u]), sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x40u) << 2u)]);
        half hsum = select(d0, -d0, (hi & 0x02u) != 0u)
                  + select(d1, -d1, (hi & 0x08u) != 0u)
                  + select(d2, -d2, (hi & 0x20u) != 0u)
                  + select(d3, -d3, (hi & 0x80u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        device float* z_dst = is_up ? z_u : z_g;
        z_dst[size_t(slot_idx) * p.M + row] = total;
    }
}

// Mode 2: VQ4D-10b-sgn Down
kernel void majorana_vq4d10b_gemv_dn_top8_b_f32(
    device const uint32_t* w_d [[buffer(0)]],
    device const uint32_t* h_d [[buffer(1)]],
    device const half* s_d [[buffer(2)]],
    device const half4* lut_in [[buffer(3)]], // [512]
    device const uint* router_ids [[buffer(4)]],
    device const float* h_rot [[buffer(5)]],
    device float* z_d [[buffer(6)]],
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[512];
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    sm_lut[tid + 256u] = lut_in[tid + 256u];
    sm_lut[tid + 384u] = lut_in[tid + 384u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint k_slot = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_d + tile_idx * k16 * 16u;
    device const uint32_t* h_tile = h_d + tile_idx * (k128 * 2u) * 16u;
    device const half*     s_tile = s_d + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>(h_rot + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t hi32 = h_tile[(blk * 2u + (c_lane >> 2u)) * 16u + r_local];
        const uint32_t hi   = (hi32 >> ((c_lane & 3u) * 8u)) & 0xFFu;
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[((pack       ) & 0xFFu) | ((hi & 0x01u) << 8u)]);
        half d1 = dot(half4(x_row[x_base + 1u]), sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x04u) << 6u)]);
        half d2 = dot(half4(x_row[x_base + 2u]), sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x10u) << 4u)]);
        half d3 = dot(half4(x_row[x_base + 3u]), sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x40u) << 2u)]);
        half hsum = select(d0, -d0, (hi & 0x02u) != 0u)
                  + select(d1, -d1, (hi & 0x08u) != 0u)
                  + select(d2, -d2, (hi & 0x20u) != 0u)
                  + select(d3, -d3, (hi & 0x80u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        z_d[size_t(slot_idx) * p.M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                                          + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
    }
}

// Mode 3: VQ8D-u8 Gate+Up (half4[512] = 256 x 8D = 4 KB SRAM, 1.125 bpw)
// Grid: (N_FF >> 4, top_k * 2, B), TG: 64 threads = 16 r_local x 4 c_lane (4 x 32w = 128w exact!)
kernel void majorana_vq8du8_gemv_gu_top8_b_f32(
    device const uint32_t* w_g [[buffer(0)]],
    device const half* s_g [[buffer(1)]],
    device const uint32_t* w_u [[buffer(2)]],
    device const half* s_u [[buffer(3)]],
    device const half4* lut_in [[buffer(4)]], // [512] = 256 * 2 half4
    device const uint* router_ids [[buffer(5)]],
    device const float* x_rot_g [[buffer(6)]],
    device const float* x_rot_u [[buffer(7)]],
    device float* z_g [[buffer(8)]],
    device float* z_u [[buffer(9)]],
    constant MajoranaMoeGemvParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[512];
    for (uint j = 0u; j < 8u; ++j) sm_lut[tid + j * 64u] = lut_in[tid + j * 64u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint is_up = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k_slot = is_up ? (tgid.y - p.top_k) : tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u; // 0..3 -> 4 lanes * 32w = 128w
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k32     = p.N >> 5u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k32 * 16u;
    device const half*     s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>((is_up ? x_rot_u : x_rot_g) + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 4u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 8u;

        const uint i0 = ((pack       ) & 0xFFu) * 2u;
        const uint i1 = ((pack >>  8u) & 0xFFu) * 2u;
        const uint i2 = ((pack >> 16u) & 0xFFu) * 2u;
        const uint i3 = ((pack >> 24u) & 0xFFu) * 2u;
        half hsum = dot(half4(x_row[x_base + 0u]), sm_lut[i0]) + dot(half4(x_row[x_base + 1u]), sm_lut[i0 + 1u])
                  + dot(half4(x_row[x_base + 2u]), sm_lut[i1]) + dot(half4(x_row[x_base + 3u]), sm_lut[i1 + 1u])
                  + dot(half4(x_row[x_base + 4u]), sm_lut[i2]) + dot(half4(x_row[x_base + 5u]), sm_lut[i2 + 1u])
                  + dot(half4(x_row[x_base + 6u]), sm_lut[i3]) + dot(half4(x_row[x_base + 7u]), sm_lut[i3 + 1u]);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][5];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
        device float* z_dst = is_up ? z_u : z_g;
        z_dst[size_t(slot_idx) * p.M + row] = total;
    }
}

// Mode 3: VQ8D-u8 Down (TG: 64 threads = 16 r_local x 4 c_lane)
kernel void majorana_vq8du8_gemv_dn_top8_b_f32(
    device const uint32_t* w_d [[buffer(0)]],
    device const half* s_d [[buffer(1)]],
    device const half4* lut_in [[buffer(2)]], // [512]
    device const uint* router_ids [[buffer(3)]],
    device const float* h_rot [[buffer(4)]],
    device float* z_d [[buffer(5)]],
    constant MajoranaMoeGemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[512];
    for (uint j = 0u; j < 8u; ++j) sm_lut[tid + j * 64u] = lut_in[tid + j * 64u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint k_slot = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k32     = p.N >> 5u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_d + tile_idx * k32 * 16u;
    device const half*     s_tile = s_d + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>(h_rot + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 4u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 8u;

        const uint i0 = ((pack       ) & 0xFFu) * 2u;
        const uint i1 = ((pack >>  8u) & 0xFFu) * 2u;
        const uint i2 = ((pack >> 16u) & 0xFFu) * 2u;
        const uint i3 = ((pack >> 24u) & 0xFFu) * 2u;
        half hsum = dot(half4(x_row[x_base + 0u]), sm_lut[i0]) + dot(half4(x_row[x_base + 1u]), sm_lut[i0 + 1u])
                  + dot(half4(x_row[x_base + 2u]), sm_lut[i1]) + dot(half4(x_row[x_base + 3u]), sm_lut[i1 + 1u])
                  + dot(half4(x_row[x_base + 4u]), sm_lut[i2]) + dot(half4(x_row[x_base + 5u]), sm_lut[i2 + 1u])
                  + dot(half4(x_row[x_base + 6u]), sm_lut[i3]) + dot(half4(x_row[x_base + 7u]), sm_lut[i3 + 1u]);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][5];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        z_d[size_t(slot_idx) * p.M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 4: VQ8D-11b-sgn Gate+Up (half4[2048] = 1024 x 8D = 16 KB SRAM, 1.500 bpw)
// Grid: (N_FF >> 4, top_k * 2, B), TG: 64 threads = 16 r_local x 4 c_lane (4 x 32w = 128w exact!)
kernel void majorana_vq8d11b_gemv_gu_top8_b_f32(
    device const uint32_t* w_g [[buffer(0)]],
    device const uint32_t* h_g [[buffer(1)]],
    device const half* s_g [[buffer(2)]],
    device const uint32_t* w_u [[buffer(3)]],
    device const uint32_t* h_u [[buffer(4)]],
    device const half* s_u [[buffer(5)]],
    device const half4* lut_in [[buffer(6)]], // [2048] = 1024 * 2 half4 (16 KB)
    device const uint* router_ids [[buffer(7)]],
    device const float* x_rot_g [[buffer(8)]],
    device const float* x_rot_u [[buffer(9)]],
    device float* z_g [[buffer(10)]],
    device float* z_u [[buffer(11)]],
    constant MajoranaMoeGemvParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[2048];
    for (uint j = 0u; j < 32u; ++j) sm_lut[tid + j * 64u] = lut_in[tid + j * 64u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint is_up = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k_slot = is_up ? (tgid.y - p.top_k) : tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u; // 0..3 -> 4 lanes * 32w = 128w
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k32     = p.N >> 5u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k32 * 16u;
    device const uint32_t* h_tile = (is_up ? h_u : h_g) + tile_idx * (k128 * 2u) * 16u;
    device const half*     s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>((is_up ? x_rot_u : x_rot_g) + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 4u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t hi32 = h_tile[(blk * 2u + (c_lane >> 1u)) * 16u + r_local];
        const uint32_t hi   = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 8u;

        const uint i0 = (((pack       ) & 0xFFu) | ((hi & 0x0003u) << 8u)) * 2u;
        const uint i1 = (((pack >>  8u) & 0xFFu) | ((hi & 0x0030u) << 4u)) * 2u;
        const uint i2 = (((pack >> 16u) & 0xFFu) | ((hi & 0x0300u)      )) * 2u;
        const uint i3 = (((pack >> 24u) & 0xFFu) | ((hi & 0x3000u) >> 4u)) * 2u;
        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[i0]) + dot(half4(x_row[x_base + 1u]), sm_lut[i0 + 1u]);
        half d1 = dot(half4(x_row[x_base + 2u]), sm_lut[i1]) + dot(half4(x_row[x_base + 3u]), sm_lut[i1 + 1u]);
        half d2 = dot(half4(x_row[x_base + 4u]), sm_lut[i2]) + dot(half4(x_row[x_base + 5u]), sm_lut[i2 + 1u]);
        half d3 = dot(half4(x_row[x_base + 6u]), sm_lut[i3]) + dot(half4(x_row[x_base + 7u]), sm_lut[i3 + 1u]);
        half hsum = select(d0, -d0, (hi & 0x0004u) != 0u)
                  + select(d1, -d1, (hi & 0x0040u) != 0u)
                  + select(d2, -d2, (hi & 0x0400u) != 0u)
                  + select(d3, -d3, (hi & 0x4000u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][5];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
        device float* z_dst = is_up ? z_u : z_g;
        z_dst[size_t(slot_idx) * p.M + row] = total;
    }
}

// Mode 4: VQ8D-11b-sgn Down (TG: 64 threads = 16 r_local x 4 c_lane)
kernel void majorana_vq8d11b_gemv_dn_top8_b_f32(
    device const uint32_t* w_d [[buffer(0)]],
    device const uint32_t* h_d [[buffer(1)]],
    device const half* s_d [[buffer(2)]],
    device const half4* lut_in [[buffer(3)]], // [2048]
    device const uint* router_ids [[buffer(4)]],
    device const float* h_rot [[buffer(5)]],
    device float* z_d [[buffer(6)]],
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[2048];
    for (uint j = 0u; j < 32u; ++j) sm_lut[tid + j * 64u] = lut_in[tid + j * 64u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint k_slot = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k32     = p.N >> 5u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_d + tile_idx * k32 * 16u;
    device const uint32_t* h_tile = h_d + tile_idx * (k128 * 2u) * 16u;
    device const half*     s_tile = s_d + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>(h_rot + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 4u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t hi32 = h_tile[(blk * 2u + (c_lane >> 1u)) * 16u + r_local];
        const uint32_t hi   = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 8u;

        const uint i0 = (((pack       ) & 0xFFu) | ((hi & 0x0003u) << 8u)) * 2u;
        const uint i1 = (((pack >>  8u) & 0xFFu) | ((hi & 0x0030u) << 4u)) * 2u;
        const uint i2 = (((pack >> 16u) & 0xFFu) | ((hi & 0x0300u)      )) * 2u;
        const uint i3 = (((pack >> 24u) & 0xFFu) | ((hi & 0x3000u) >> 4u)) * 2u;
        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[i0]) + dot(half4(x_row[x_base + 1u]), sm_lut[i0 + 1u]);
        half d1 = dot(half4(x_row[x_base + 2u]), sm_lut[i1]) + dot(half4(x_row[x_base + 3u]), sm_lut[i1 + 1u]);
        half d2 = dot(half4(x_row[x_base + 4u]), sm_lut[i2]) + dot(half4(x_row[x_base + 5u]), sm_lut[i2 + 1u]);
        half d3 = dot(half4(x_row[x_base + 6u]), sm_lut[i3]) + dot(half4(x_row[x_base + 7u]), sm_lut[i3 + 1u]);
        half hsum = select(d0, -d0, (hi & 0x0004u) != 0u)
                  + select(d1, -d1, (hi & 0x0040u) != 0u)
                  + select(d2, -d2, (hi & 0x0400u) != 0u)
                  + select(d3, -d3, (hi & 0x4000u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][5];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        z_d[size_t(slot_idx) * p.M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3];
    }
}

// Mode 5: VQ4D-12b-sgn Gate+Up (half4[2048] = 16 KB SRAM, 3.125 bpw, ~16.1 dB SQNR)
// Grid: (N_FF >> 4, top_k * 2, B), TG: 128 threads = 16 r_local x 8 c_lane
kernel void majorana_vq4d12b_gemv_gu_top8_b_f32(
    device const uint32_t* w_g [[buffer(0)]],
    device const uint32_t* h_g [[buffer(1)]],
    device const half* s_g [[buffer(2)]],
    device const uint32_t* w_u [[buffer(3)]],
    device const uint32_t* h_u [[buffer(4)]],
    device const half* s_u [[buffer(5)]],
    device const half4* lut_in [[buffer(6)]], // [2048] = 16 KB
    device const uint* router_ids [[buffer(7)]],
    device const float* x_rot_g [[buffer(8)]],
    device const float* x_rot_u [[buffer(9)]],
    device float* z_g [[buffer(10)]],
    device float* z_u [[buffer(11)]],
    constant MajoranaMoeGemvParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[2048];
    for (uint j = 0u; j < 16u; ++j) sm_lut[tid + j * 128u] = lut_in[tid + j * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint is_up = (tgid.y >= p.top_k) ? 1u : 0u;
    const uint k_slot = is_up ? (tgid.y - p.top_k) : tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k16 * 16u;
    device const uint32_t* h_tile = (is_up ? h_u : h_g) + tile_idx * (k128 * 4u) * 16u;
    device const half*     s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>((is_up ? x_rot_u : x_rot_g) + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t hi32 = h_tile[(blk * 4u + (c_lane >> 1u)) * 16u + r_local];
        const uint32_t hi   = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[((pack       ) & 0xFFu) | ((hi & 0x0007u) << 8u)]);
        half d1 = dot(half4(x_row[x_base + 1u]), sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x0070u) << 4u)]);
        half d2 = dot(half4(x_row[x_base + 2u]), sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x0700u)      )]);
        half d3 = dot(half4(x_row[x_base + 3u]), sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x7000u) >> 4u)]);
        half hsum = select(d0, -d0, (hi & 0x0008u) != 0u)
                  + select(d1, -d1, (hi & 0x0080u) != 0u)
                  + select(d2, -d2, (hi & 0x0800u) != 0u)
                  + select(d3, -d3, (hi & 0x8000u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        device float* z_dst = is_up ? z_u : z_g;
        z_dst[size_t(slot_idx) * p.M + row] = total;
    }
}

// Mode 5: VQ4D-12b-sgn Down
kernel void majorana_vq4d12b_gemv_dn_top8_b_f32(
    device const uint32_t* w_d [[buffer(0)]],
    device const uint32_t* h_d [[buffer(1)]],
    device const half* s_d [[buffer(2)]],
    device const half4* lut_in [[buffer(3)]], // [2048]
    device const uint* router_ids [[buffer(4)]],
    device const float* h_rot [[buffer(5)]],
    device float* z_d [[buffer(6)]],
    constant MajoranaMoeGemvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 sm_lut[2048];
    for (uint j = 0u; j < 16u; ++j) sm_lut[tid + j * 128u] = lut_in[tid + j * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tr = tgid.x;
    const uint k_slot = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || k_slot >= p.top_k) return;

    const uint r_local = tid & 15u;
    const uint c_lane  = tid >> 4u;
    const uint row     = tr * 16u + r_local;
    const uint slot_idx = b * p.top_k + k_slot;
    const uint eid     = router_ids[slot_idx];

    const uint n_tiles = p.M >> 4u;
    const uint k16     = p.N >> 4u;
    const uint k128    = p.N >> 7u;

    const size_t tile_idx = size_t(eid) * n_tiles + tr;
    device const uint32_t* w_tile = w_d + tile_idx * k16 * 16u;
    device const uint32_t* h_tile = h_d + tile_idx * (k128 * 4u) * 16u;
    device const half*     s_tile = s_d + tile_idx * k128 * 16u;
    device const float4*   x_row  = reinterpret_cast<device const float4*>(h_rot + size_t(slot_idx) * p.N);

    float acc = 0.0f;
    for (uint blk = 0u; blk < k128; ++blk) {
        const uint w_idx = blk * 8u + c_lane;
        const uint32_t pack = w_tile[w_idx * 16u + r_local];
        const uint32_t hi32 = h_tile[(blk * 4u + (c_lane >> 1u)) * 16u + r_local];
        const uint32_t hi   = (hi32 >> ((c_lane & 1u) * 16u)) & 0xFFFFu;
        const half sc       = s_tile[blk * 16u + r_local];
        const uint x_base   = w_idx * 4u;

        half d0 = dot(half4(x_row[x_base + 0u]), sm_lut[((pack       ) & 0xFFu) | ((hi & 0x0007u) << 8u)]);
        half d1 = dot(half4(x_row[x_base + 1u]), sm_lut[((pack >>  8u) & 0xFFu) | ((hi & 0x0070u) << 4u)]);
        half d2 = dot(half4(x_row[x_base + 2u]), sm_lut[((pack >> 16u) & 0xFFu) | ((hi & 0x0700u)      )]);
        half d3 = dot(half4(x_row[x_base + 3u]), sm_lut[((pack >> 24u) & 0xFFu) | ((hi & 0x7000u) >> 4u)]);
        half hsum = select(d0, -d0, (hi & 0x0008u) != 0u)
                  + select(d1, -d1, (hi & 0x0080u) != 0u)
                  + select(d2, -d2, (hi & 0x0800u) != 0u)
                  + select(d3, -d3, (hi & 0x8000u) != 0u);
        acc += float(hsum) * float(sc);
    }

    threadgroup float red[16][9];
    red[r_local][c_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_lane == 0u && row < p.M) {
        z_d[size_t(slot_idx) * p.M + row] = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                                          + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
    }
}
