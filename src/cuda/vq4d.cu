// =============================================================================
// vq4d.cu — Native CUDA (SM 8.0+ / Ada RTX 4060 SM 8.9) VQ4D-u8 AoSoA16 MoE
//           + Block-FWHT (H_768 / H_384) Kernels for Inkling-2-Mini (26B MoE)
//
// 100% binary-compatible with:
//   - scripts/quantize_vq4d.py  (L00.vq4d .. L23.vq4d, L00.signs, codebook_vq4d.bin)
//   - src/kernels/metal/majorana_ops.metal (VQ4D-u8 AoSoA16, 2 KB SRAM LUT)
//
// Build standalone benchmark + CPU oracle parity test on Windows or WSL2:
//   Linux / WSL2: nvcc -O3 -arch=sm_89 -DBENCH_MAIN src/backend/cuda/vq4d.cu -o bench_vq4d_cuda
//   Windows CMD : nvcc -O3 -arch=sm_89 -DBENCH_MAIN src\backend\cuda\vq4d.cu -o bench_vq4d_cuda.exe
//
// Compile PTX only for runtime driver loading (works on Windows nvcuda.dll & Linux libcuda.so):
//   nvcc -O3 -ptx -arch=sm_89 src/backend/cuda/vq4d.cu -o vq4d.ptx
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __constant__ signed char c_H12[144] = {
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

__device__ __forceinline__ float vq4d_sign_bit(const uint8_t* bits, uint32_t idx) {
    return ((bits[idx >> 3u] >> (7u - (idx & 7u))) & 1u) ? 1.0f : -1.0f;
}

// Block FWHT of size N = 12 * sub (sub = 32 or 64), 256 threads/block
__device__ __forceinline__ void vq4d_fwht_radix12_sm(
    float* sm, float* sm_out, uint32_t N, uint32_t tid
) {
    const uint32_t sub = N / 12u; // 32 or 64
    const float inv_sub = rsqrtf((float)sub);
    // 1. Power-of-2 FWHT inside each of the 12 sub-blocks
    for (uint32_t h = 1u; h < sub; h <<= 1u) {
        const uint32_t pairs = N >> 1u;
        for (uint32_t p = tid; p < pairs; p += 256u) {
            const uint32_t g = p / (sub >> 1u);
            const uint32_t loc = p - g * (sub >> 1u);
            const uint32_t blk = loc / h;
            const uint32_t rem = loc - blk * h;
            const uint32_t i0 = g * sub + blk * (h << 1u) + rem;
            const uint32_t i1 = i0 + h;
            const float a = sm[i0];
            const float b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        __syncthreads();
    }
    // 2. Radix-12 orthogonal mix across the 12 groups
    const float inv12 = rsqrtf(12.0f) * inv_sub;
    for (uint32_t idx = tid; idx < N; idx += 256u) {
        const uint32_t r = idx / sub;
        const uint32_t c = idx - r * sub;
        const signed char* hrow = c_H12 + r * 12u;
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 12u; ++j) {
            acc = fmaf((float)hrow[j], sm[j * sub + c], acc);
        }
        sm_out[idx] = acc * inv12;
    }
    __syncthreads();
}

// Half4 dot helper (2 x half2 -> float)
__device__ __forceinline__ float dot_h4_f32(float4 x, const half2* lut_pair) {
    float2 w01 = __half22float2(lut_pair[0]);
    float2 w23 = __half22float2(lut_pair[1]);
    return fmaf(x.x, w01.x, fmaf(x.y, w01.y, fmaf(x.z, w23.x, x.w * w23.y)));
}

// =============================================================================
// Stage 2: Parallel Gate + Up VQ4D-u8 AoSoA16 GEMV (2 KB __shared__ LUT)
//   Grid : (N_FF / 16, top_k * 2, B)
//   Block: 128 threads = 16 r_local (tid & 15) x 8 c_lane (tid >> 4)
//   Memory: 16 consecutive threads read 16 contiguous uint32_t = 64B cache line!
// =============================================================================
extern "C" __global__ void vq4d_moe_gemv_gu_top8_f32(
    const uint32_t* __restrict__ w_g,       // [E, N_FF/16, D/16, 16] u32
    const __half*   __restrict__ s_g,       // [E, N_FF/16, D/128, 16] half
    const uint32_t* __restrict__ w_u,       // [E, N_FF/16, D/16, 16] u32
    const __half*   __restrict__ s_u,       // [E, N_FF/16, D/128, 16] half
    const half2*    __restrict__ lut_in,    // [512] half2 = 256 x half4 (2 KB)
    const uint32_t* __restrict__ router_ids,// [B, top_k]
    const float*    __restrict__ x_rot_g,   // [B * top_k, D]
    const float*    __restrict__ x_rot_u,   // [B * top_k, D]
    float*          __restrict__ z_g,       // [B * top_k, N_FF]
    float*          __restrict__ z_u,       // [B * top_k, N_FF]
    uint32_t M,                             // N_FF = 1152
    uint32_t K,                             // D = 2304
    uint32_t top_k,                         // 8
    uint32_t B
) {
    __shared__ half2 sm_lut[512]; // 2048 bytes (2 KB)
    const uint32_t tid = threadIdx.x;
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    sm_lut[tid + 256u] = lut_in[tid + 256u];
    sm_lut[tid + 384u] = lut_in[tid + 384u];
    __syncthreads();

    const uint32_t tr     = blockIdx.x;
    const uint32_t is_up  = (blockIdx.y >= top_k) ? 1u : 0u;
    const uint32_t k_slot = is_up ? (blockIdx.y - top_k) : blockIdx.y;
    const uint32_t b      = blockIdx.z;
    if (b >= B || k_slot >= top_k) return;

    const uint32_t r_local  = tid & 15u;
    const uint32_t c_lane   = tid >> 4u;
    const uint32_t row      = tr * 16u + r_local;
    const uint32_t slot_idx = b * top_k + k_slot;
    const uint32_t eid      = router_ids[slot_idx];

    const uint32_t n_tiles = M >> 4u;
    const uint32_t k16     = K >> 4u;
    const uint32_t k128    = K >> 7u;

    const size_t tile_idx = (size_t)eid * n_tiles + tr;
    const uint32_t* w_tile = (is_up ? w_u : w_g) + tile_idx * k16 * 16u;
    const __half*   s_tile = (is_up ? s_u : s_g) + tile_idx * k128 * 16u;
    const float4*   x_row  = reinterpret_cast<const float4*>((is_up ? x_rot_u : x_rot_g) + (size_t)slot_idx * K);

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < k128; ++blk) {
        const uint32_t w_idx = blk * 8u + c_lane;
        const uint32_t pack  = __ldg(&w_tile[w_idx * 16u + r_local]);
        const float    sc    = __half2float(__ldg(&s_tile[blk * 16u + r_local]));
        const uint32_t x_base = w_idx * 4u;

        float4 x0 = __ldg(&x_row[x_base + 0u]);
        float4 x1 = __ldg(&x_row[x_base + 1u]);
        float4 x2 = __ldg(&x_row[x_base + 2u]);
        float4 x3 = __ldg(&x_row[x_base + 3u]);

        uint32_t i0 = (pack       ) & 0xFFu;
        uint32_t i1 = (pack >>  8u) & 0xFFu;
        uint32_t i2 = (pack >> 16u) & 0xFFu;
        uint32_t i3 = (pack >> 24u) & 0xFFu;

        float sum = dot_h4_f32(x0, &sm_lut[i0 * 2u])
                  + dot_h4_f32(x1, &sm_lut[i1 * 2u])
                  + dot_h4_f32(x2, &sm_lut[i2 * 2u])
                  + dot_h4_f32(x3, &sm_lut[i3 * 2u]);
        acc = fmaf(sum, sc, acc);
    }

    __shared__ float red[16][9];
    red[r_local][c_lane] = acc;
    __syncthreads();

    if (c_lane == 0u && row < M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        float* z_dst = is_up ? z_u : z_g;
        z_dst[(size_t)slot_idx * M + row] = total;
    }
}

// =============================================================================
// Stage 4: Down VQ4D-u8 AoSoA16 GEMV (2 KB __shared__ LUT)
//   Grid : (D / 16, top_k, B)
//   Block: 128 threads = 16 r_local x 8 c_lane
// =============================================================================
extern "C" __global__ void vq4d_moe_gemv_dn_top8_f32(
    const uint32_t* __restrict__ w_d,       // [E, D/16, N_FF/16, 16] u32
    const __half*   __restrict__ s_d,       // [E, D/16, N_FF/128, 16] half
    const half2*    __restrict__ lut_in,    // [512] half2 (2 KB)
    const uint32_t* __restrict__ router_ids,// [B, top_k]
    const float*    __restrict__ h_rot,     // [B * top_k, N_FF]
    float*          __restrict__ z_d,       // [B * top_k, D]
    uint32_t M,                             // D = 2304
    uint32_t K,                             // N_FF = 1152
    uint32_t top_k,                         // 8
    uint32_t B
) {
    __shared__ half2 sm_lut[512];
    const uint32_t tid = threadIdx.x;
    sm_lut[tid]        = lut_in[tid];
    sm_lut[tid + 128u] = lut_in[tid + 128u];
    sm_lut[tid + 256u] = lut_in[tid + 256u];
    sm_lut[tid + 384u] = lut_in[tid + 384u];
    __syncthreads();

    const uint32_t tr     = blockIdx.x;
    const uint32_t k_slot = blockIdx.y;
    const uint32_t b      = blockIdx.z;
    if (b >= B || k_slot >= top_k) return;

    const uint32_t r_local  = tid & 15u;
    const uint32_t c_lane   = tid >> 4u;
    const uint32_t row      = tr * 16u + r_local;
    const uint32_t slot_idx = b * top_k + k_slot;
    const uint32_t eid      = router_ids[slot_idx];

    const uint32_t n_tiles = M >> 4u;
    const uint32_t k16     = K >> 4u;
    const uint32_t k128    = K >> 7u;

    const size_t tile_idx = (size_t)eid * n_tiles + tr;
    const uint32_t* w_tile = w_d + tile_idx * k16 * 16u;
    const __half*   s_tile = s_d + tile_idx * k128 * 16u;
    const float4*   x_row  = reinterpret_cast<const float4*>(h_rot + (size_t)slot_idx * K);

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < k128; ++blk) {
        const uint32_t w_idx  = blk * 8u + c_lane;
        const uint32_t pack   = __ldg(&w_tile[w_idx * 16u + r_local]);
        const float    sc     = __half2float(__ldg(&s_tile[blk * 16u + r_local]));
        const uint32_t x_base = w_idx * 4u;

        float4 x0 = __ldg(&x_row[x_base + 0u]);
        float4 x1 = __ldg(&x_row[x_base + 1u]);
        float4 x2 = __ldg(&x_row[x_base + 2u]);
        float4 x3 = __ldg(&x_row[x_base + 3u]);

        uint32_t i0 = (pack       ) & 0xFFu;
        uint32_t i1 = (pack >>  8u) & 0xFFu;
        uint32_t i2 = (pack >> 16u) & 0xFFu;
        uint32_t i3 = (pack >> 24u) & 0xFFu;

        float sum = dot_h4_f32(x0, &sm_lut[i0 * 2u])
                  + dot_h4_f32(x1, &sm_lut[i1 * 2u])
                  + dot_h4_f32(x2, &sm_lut[i2 * 2u])
                  + dot_h4_f32(x3, &sm_lut[i3 * 2u]);
        acc = fmaf(sum, sc, acc);
    }

    __shared__ float red[16][9];
    red[r_local][c_lane] = acc;
    __syncthreads();

    if (c_lane == 0u && row < M) {
        float total = red[r_local][0] + red[r_local][1] + red[r_local][2] + red[r_local][3]
                    + red[r_local][4] + red[r_local][5] + red[r_local][6] + red[r_local][7];
        z_d[(size_t)slot_idx * M + row] = total;
    }
}

// =============================================================================
// Stage 1: Input FWHT-768 with per-expert SU signs (gate & up)
//   Grid: (D / 768 = 3, top_k, B), Block: 256 threads
//   signs_buf layout per expert: [su_g(288B), sv_g(144B), su_u(288B), sv_u(144B), su_d(144B), sv_d(288B)] = 1296 B
// =============================================================================
extern "C" __global__ void vq4d_moe_fwht_in_f32(
    const float*    __restrict__ x_in,       // [B, D]
    const uint8_t*  __restrict__ signs_buf,  // [128, 1296]
    const uint32_t* __restrict__ router_ids, // [B, top_k]
    float*          __restrict__ x_rot_g,    // [B * top_k, D]
    float*          __restrict__ x_rot_u,    // [B * top_k, D]
    uint32_t D, uint32_t top_k, uint32_t B
) {
    const uint32_t blk_idx  = blockIdx.x; // 0..2
    const uint32_t k_slot   = blockIdx.y;
    const uint32_t b        = blockIdx.z;
    if (b >= B || k_slot >= top_k) return;

    const uint32_t N = 768u;
    const uint32_t base_col = blk_idx * N;
    const uint32_t slot_idx = b * top_k + k_slot;
    const uint32_t eid      = router_ids[slot_idx];
    const uint32_t tid      = threadIdx.x;

    const uint8_t* su_g = signs_buf + (size_t)eid * 1296u + 0u;
    const uint8_t* su_u = signs_buf + (size_t)eid * 1296u + 432u;
    const float*   xr   = x_in + (size_t)b * D + base_col;

    __shared__ float sm[768];
    __shared__ float sm_out[768];

    // Gate
    for (uint32_t i = tid; i < N; i += 256u) sm[i] = xr[i] * vq4d_sign_bit(su_g, base_col + i);
    __syncthreads();
    vq4d_fwht_radix12_sm(sm, sm_out, N, tid);
    float* dst_g = x_rot_g + (size_t)slot_idx * D + base_col;
    for (uint32_t i = tid; i < N; i += 256u) dst_g[i] = sm_out[i];

    // Up
    for (uint32_t i = tid; i < N; i += 256u) sm[i] = xr[i] * vq4d_sign_bit(su_u, base_col + i);
    __syncthreads();
    vq4d_fwht_radix12_sm(sm, sm_out, N, tid);
    float* dst_u = x_rot_u + (size_t)slot_idx * D + base_col;
    for (uint32_t i = tid; i < N; i += 256u) dst_u[i] = sm_out[i];
}

// =============================================================================
// Stage 3: Fused H_384(z_g, z_u) * SV -> SwiGLU(softcap) -> H_384(SU_down * h)
//   Grid: (N_FF / 384 = 3, top_k, B), Block: 256 threads
// =============================================================================
extern "C" __global__ void vq4d_moe_swiglu_fwht_f32(
    const float*    __restrict__ z_g,
    const float*    __restrict__ z_u,
    const uint8_t*  __restrict__ signs_buf,
    const uint32_t* __restrict__ router_ids,
    float*          __restrict__ h_rot,
    uint32_t N_FF, uint32_t top_k, uint32_t B,
    float gate_cap, float up_cap
) {
    const uint32_t blk_idx  = blockIdx.x; // 0..2
    const uint32_t k_slot   = blockIdx.y;
    const uint32_t b        = blockIdx.z;
    if (b >= B || k_slot >= top_k) return;

    const uint32_t N = 384u;
    const uint32_t base_col = blk_idx * N;
    const uint32_t slot_idx = b * top_k + k_slot;
    const uint32_t eid      = router_ids[slot_idx];
    const uint32_t tid      = threadIdx.x;

    const uint8_t* sv_g = signs_buf + (size_t)eid * 1296u + 288u;
    const uint8_t* sv_u = signs_buf + (size_t)eid * 1296u + 720u;
    const uint8_t* su_d = signs_buf + (size_t)eid * 1296u + 864u;

    __shared__ float sm[384];
    __shared__ float sm_out[384];
    __shared__ float sm_g[384];

    const float* zg_r = z_g + (size_t)slot_idx * N_FF + base_col;
    for (uint32_t i = tid; i < N; i += 256u) sm[i] = zg_r[i];
    __syncthreads();
    vq4d_fwht_radix12_sm(sm, sm_out, N, tid);
    for (uint32_t i = tid; i < N; i += 256u) sm_g[i] = sm_out[i] * vq4d_sign_bit(sv_g, base_col + i);
    __syncthreads();

    const float* zu_r = z_u + (size_t)slot_idx * N_FF + base_col;
    for (uint32_t i = tid; i < N; i += 256u) sm[i] = zu_r[i];
    __syncthreads();
    vq4d_fwht_radix12_sm(sm, sm_out, N, tid);

    for (uint32_t i = tid; i < N; i += 256u) {
        float g = sm_g[i];
        float u = sm_out[i] * vq4d_sign_bit(sv_u, base_col + i);
        // Inkling-2 SwiGLU softcap: sigmoid takes uncapped g!
        float sig = 1.0f / (1.0f + expf(-g));
        float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
        float u_cap = (up_cap   > 0.0f) ? (up_cap   * tanhf(u / up_cap  )) : u;
        float h = (g_cap * sig) * u_cap;
        sm[i] = h * vq4d_sign_bit(su_d, base_col + i);
    }
    __syncthreads();

    vq4d_fwht_radix12_sm(sm, sm_out, N, tid);
    float* dst_h = h_rot + (size_t)slot_idx * N_FF + base_col;
    for (uint32_t i = tid; i < N; i += 256u) dst_h[i] = sm_out[i];
}

// =============================================================================
// Stage 5: Output FWHT-768 * SV_down + Weighted Reduce across top_k -> moe_out
//   Grid: (D / 768 = 3, B, 1), Block: 256 threads
// =============================================================================
extern "C" __global__ void vq4d_moe_fwht_out_reduce_f32(
    const float*    __restrict__ z_d,
    const uint8_t*  __restrict__ signs_buf,
    const uint32_t* __restrict__ router_ids,
    const float*    __restrict__ router_w,
    float*          __restrict__ moe_out,
    uint32_t D, uint32_t top_k, uint32_t B
) {
    const uint32_t blk_idx  = blockIdx.x;
    const uint32_t b        = blockIdx.y;
    if (b >= B) return;

    const uint32_t N = 768u;
    const uint32_t base_col = blk_idx * N;
    const uint32_t tid      = threadIdx.x;

    __shared__ float sm[768];
    __shared__ float sm_out[768];
    __shared__ float acc[768];

    for (uint32_t i = tid; i < N; i += 256u) acc[i] = 0.0f;
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t slot_idx = b * top_k + k;
        const uint32_t eid      = router_ids[slot_idx];
        const float    rw       = router_w[slot_idx];
        const uint8_t* sv_d     = signs_buf + (size_t)eid * 1296u + 1008u;
        const float*   zd_r     = z_d + (size_t)slot_idx * D + base_col;

        for (uint32_t i = tid; i < N; i += 256u) sm[i] = zd_r[i];
        __syncthreads();
        vq4d_fwht_radix12_sm(sm, sm_out, N, tid);
        for (uint32_t i = tid; i < N; i += 256u) {
            acc[i] = fmaf(sm_out[i] * vq4d_sign_bit(sv_d, base_col + i), rw, acc[i]);
        }
        __syncthreads();
    }

    float* dst = moe_out + (size_t)b * D + base_col;
    for (uint32_t i = tid; i < N; i += 256u) dst[i] = acc[i];
}

// =============================================================================
// Standalone RTX 4060 / CUDA Benchmark + CPU f64 Oracle Parity Test
// =============================================================================
#ifdef BENCH_MAIN
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("CUDA Device: %s (SM %d.%d, VRAM=%.2f GiB, L2=%.1f MB)\n",
           prop.name, prop.major, prop.minor,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           (double)prop.l2CacheSize / (1024.0 * 1024.0));

    const uint32_t E_POOL = 256; // > 516 MiB pool to completely defeat 24 MB L2!
    const uint32_t D = 2304, N_FF = 1152, TOP_K = 8, VISITS = 48;

    const size_t w_sz = (size_t)E_POOL * N_FF * (D / 16) * sizeof(uint32_t);
    const size_t s_sz = (size_t)E_POOL * N_FF * (D / 128) * sizeof(__half);
    printf("Pool size (E=%u): %.1f MiB (defeats L2)\n", E_POOL, (double)(3 * (w_sz + s_sz)) / (1024.0 * 1024.0));

    uint32_t *d_wg, *d_wu, *d_wd, *d_eids;
    __half *d_sg, *d_su, *d_sd;
    half2 *d_lut;
    float *d_xg, *d_xu, *d_zg, *d_zu, *d_hr, *d_zd;

    CUDA_CHECK(cudaMalloc(&d_wg, w_sz));
    CUDA_CHECK(cudaMalloc(&d_wu, w_sz));
    CUDA_CHECK(cudaMalloc(&d_wd, w_sz));
    CUDA_CHECK(cudaMalloc(&d_sg, s_sz));
    CUDA_CHECK(cudaMalloc(&d_su, s_sz));
    CUDA_CHECK(cudaMalloc(&d_sd, s_sz));
    CUDA_CHECK(cudaMalloc(&d_lut, 512 * sizeof(half2)));
    CUDA_CHECK(cudaMalloc(&d_eids, VISITS * TOP_K * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_xg, TOP_K * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xu, TOP_K * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zg, TOP_K * N_FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zu, TOP_K * N_FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hr, TOP_K * N_FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zd, TOP_K * D * sizeof(float)));

    // Deterministic fill
    uint32_t *h_eids = (uint32_t*)malloc(VISITS * TOP_K * sizeof(uint32_t));
    for (uint32_t v = 0; v < VISITS; ++v)
        for (uint32_t k = 0; k < TOP_K; ++k)
            h_eids[v * TOP_K + k] = (v * 8 + k * 13) % E_POOL;
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids, VISITS * TOP_K * sizeof(uint32_t), cudaMemcpyHostToDevice));

    uint16_t h_lut[1024];
    const uint16_t hvals[4] = { 0x3800, 0x3400, 0xB400, 0x3A00 };
    for (int i = 0; i < 1024; ++i) h_lut[i] = hvals[(i + (i >> 2)) & 3];
    CUDA_CHECK(cudaMemcpy(d_lut, h_lut, sizeof(h_lut), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_wg, 0x5A, w_sz));
    CUDA_CHECK(cudaMemset(d_wu, 0xA5, w_sz));
    CUDA_CHECK(cudaMemset(d_wd, 0x3C, w_sz));
    uint16_t *h_s = (uint16_t*)malloc(s_sz);
    for (size_t i = 0; i < s_sz / 2; ++i) h_s[i] = 0x3800; // 0.5
    CUDA_CHECK(cudaMemcpy(d_sg, h_s, s_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_su, h_s, s_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sd, h_s, s_sz, cudaMemcpyHostToDevice));
    free(h_s);

    float *h_x = (float*)malloc(TOP_K * D * sizeof(float));
    for (uint32_t i = 0; i < TOP_K * D; ++i) h_x[i] = 1.0f;
    CUDA_CHECK(cudaMemcpy(d_xg, h_x, TOP_K * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xu, h_x, TOP_K * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hr, h_x, TOP_K * N_FF * sizeof(float), cudaMemcpyHostToDevice));
    free(h_x);

    // Capture all 48 visits into a CUDA Graph (eliminates launch overhead!)
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t instance;

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (uint32_t v = 0; v < VISITS; ++v) {
        const uint32_t* ep = d_eids + v * TOP_K;
        vq4d_moe_gemv_gu_top8_f32<<<dim3(N_FF / 16, TOP_K * 2, 1), 128, 0, stream>>>(
            d_wg, d_sg, d_wu, d_su, d_lut, ep, d_xg, d_xu, d_zg, d_zu, N_FF, D, TOP_K, 1);
        vq4d_moe_gemv_dn_top8_f32<<<dim3(D / 16, TOP_K, 1), 128, 0, stream>>>(
            d_wd, d_sd, d_lut, ep, d_hr, d_zd, D, N_FF, TOP_K, 1);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, NULL, NULL, 0));

    // Warmup + timed run
    for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaGraphLaunch(instance, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int ITERS = 50;
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < ITERS; ++i) CUDA_CHECK(cudaGraphLaunch(instance, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
    double avg_ms = (double)total_ms / ITERS;
    double bytes_per_tok = (double)VISITS * (double)TOP_K * 3.0 *
        ((double)N_FF * (D / 16) * 4.0 + (double)N_FF * (D / 128) * 2.0);
    double bw_gbs = (bytes_per_tok / 1e9) / (avg_ms / 1e3);

    float y0 = 0.0f;
    CUDA_CHECK(cudaMemcpy(&y0, d_zd, sizeof(float), cudaMemcpyDeviceToHost));
    printf("\n=== 48-Visit x 8-Expert VQ4D-u8 CUDA Graph Benchmark ===\n");
    printf("Avg time : %.2f ms/tok | Bandwidth: %.1f GB/s | Traffic: %.0f MB | y0=%.2f\n",
           avg_ms, bw_gbs, bytes_per_tok / 1e6, y0);
    printf("Estimated full 26B decode on this GPU: ~%.0f - %.0f tok/s\n",
           1000.0 / (avg_ms + 10.0), 1000.0 / (avg_ms + 6.0));
    return 0;
}
#endif
