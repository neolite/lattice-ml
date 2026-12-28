// Device-only translation unit. Keep the router and projection kernels in one module.
#include "router.cu"

DEVICE float warp_sum(float v) {
    for (int mask = 16; mask; mask >>= 1) v += exchange(v, mask);
    return v;
}

DEVICE float activate(float gate, float up, float gc, float uc) {
    float ex;
    asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"(-1.44269504089f * gate));
    if (gc > 0) {
        float g, u;
        asm("tanh.approx.f32 %0, %1;" : "=f"(g) : "f"(gate / gc));
        asm("tanh.approx.f32 %0, %1;" : "=f"(u) : "f"(up / uc));
        gate = gc * g;
        up = uc * u;
    }
    return (gate / (1 + ex)) * up;
}

CUDA_ENTRY void swiglu(const float *gate, const float *up, float *out, unsigned n, float gc, float uc) {
    unsigned i = block() * 256 + tid();
    if (i < n) out[i] = activate(gate[i], up[i], gc, uc);
}

DEVICE float row_scale(const float *x, unsigned n, float eps, float *sums) {
    float ss = 0;
    for (unsigned i = tid(); i < n; i += 256) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if ((tid() & 31) == 0) sums[tid() >> 5] = ss;
    asm volatile("bar.sync 0;" ::: "memory");
    if (tid() < 32) {
        float total = warp_sum(tid() < 8 ? sums[tid()] : 0);
        if (tid() == 0) {
            float inv;
            asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(total / n + eps));
            sums[0] = inv;
        }
    }
    asm volatile("bar.sync 0;" ::: "memory");
    return sums[0];
}

// One CTA per row. All input reads for the reduction precede in-place writes.
KERNEL void rmsnorm(const float *x, const float *weights, float *out, unsigned n, unsigned stride, float eps) {
    __attribute__((shared)) float sums[8];
    x += (unsigned long long)block() * stride;
    out += block() * n;
    float inv = row_scale(x, n, eps, sums);
    for (unsigned i = tid(); i < n; i += 256)
        out[i] = x[i] * inv * (weights ? weights[i] : 1.0f);
}

typedef unsigned long long U64;
typedef signed char Byte;

// Each group of eight lanes decodes one 34-byte Q8_0 block.
// Uses 2-byte aligned uint16x2 weight loads + 16-byte aligned float4 activation loads.
typedef float cu_f4 __attribute__((ext_vector_type(4)));
DEVICE float q8_partial(const Byte *row, const float *x, unsigned k) {
    unsigned lane = tid() & 31, sub = (lane & 7) * 4;
    float sum = 0;
    for (unsigned b = lane / 8; b < k / 32; b += 4) {
        const Byte *p = row + b * 34;
        float scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(*reinterpret_cast<const unsigned short *>(p)));
        const unsigned short *p16 = reinterpret_cast<const unsigned short *>(p + 2 + sub);
        unsigned w01 = p16[0], w23 = p16[1];
        cu_f4 xv = *reinterpret_cast<const cu_f4 *>(x + b * 32 + sub);
        float v = (float)(Byte)(w01 & 0xFFu) * xv[0]
                + (float)(Byte)(w01 >> 8)    * xv[1]
                + (float)(Byte)(w23 & 0xFFu) * xv[2]
                + (float)(Byte)(w23 >> 8)    * xv[3];
        sum += scale * v;
    }
    return sum;
}

DEVICE float row_dot(const Byte *w, const float *x, unsigned r, unsigned k, unsigned bf16) {
    float v = 0;
    if (bf16) {
        const unsigned short *row = reinterpret_cast<const unsigned short *>(w) + (U64)r * k;
        for (unsigned j = tid() & 31; j < k; j += 32) {
            float f;
            asm("mov.b32 %0, %1;" : "=f"(f) : "r"(unsigned(row[j]) << 16));
            v += f * x[j];
        }
    } else {
        v = q8_partial(w + (U64)r * (k / 32) * 34, x, k);
    }
    return warp_sum(v);
}

// The CTA shares one normalized input across its eight output rows.
// All warps participate in the reductions, including the final partial tile.
KERNEL void rms_gemv(const Byte *w, const float *x, const float *gain, float *y,
                     unsigned m, unsigned k, unsigned bf16, float eps, const Byte *up) {
    __attribute__((shared)) float sums[8];
    __attribute__((shared)) float norm[2304];
    unsigned tiles = (m + 7) / 8;
    unsigned b = block() / tiles;
    unsigned r = (block() % tiles) * 8 + tid() / 32;
    x += b * k;
    float inv = row_scale(x, k, eps, sums);
    for (unsigned i = tid(); i < k; i += 256)
        norm[i] = (x[i] * inv) * (gain ? gain[i] : 1.0f);
    asm volatile("bar.sync 0;" ::: "memory");
    if (r >= m) return;
    float v = row_dot(w, norm, r, k, bf16);
    // DSpark gate and up use the same normalized input. Keep both
    // dot products in registers and emit only the SwiGLU result.
    if (up) {
        float u = row_dot(up, norm, r, k, 0);
        v = activate(v, u, 0, 0);
    }
    if (!(tid() & 31)) y[b * m + r] = v;
}

// Eight independent rows per CTA, one warp per output element.
KERNEL void gemv(const Byte *w, const float *x, float *y, unsigned m, unsigned k,
                 unsigned rows, unsigned bf16, unsigned add) {
    unsigned i = block() * 8 + tid() / 32;
    if (i >= rows) return;
    unsigned r = i % m;
    x += (i / m) * k;
    float v = row_dot(w, x, r, k, bf16);
    if (!(tid() & 31)) y[i] = add ? y[i] + v : v;
}

// Tiled 8-token Q8_0 GEMM for fast prefill: reads each Q8_0 weight block ONCE across 8 tokens in registers (8x less weight traffic!).
KERNEL void gemm_q8_tile8(const Byte *w, const float *x, float *y, unsigned m, unsigned k,
                          unsigned batch, unsigned add) {
    unsigned r_tiles = (m + 7u) >> 3u;
    unsigned blk = block();
    unsigned bt = blk / r_tiles;
    unsigned rt = blk - bt * r_tiles;
    unsigned r = rt * 8u + (tid() >> 5u);
    if (r >= m) return;
    unsigned b0 = bt * 8u;
    unsigned nb = (b0 + 8u <= batch) ? 8u : (batch - b0);
    unsigned lane = tid() & 31u, sub = (lane & 7u) * 4u;
    const Byte *row = w + (U64)r * (k / 32u) * 34u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned bi = lane >> 3u; bi < k / 32u; bi += 4u) {
        const Byte *p = row + bi * 34u;
        float scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(*reinterpret_cast<const unsigned short *>(p)));
        const unsigned short *p16 = reinterpret_cast<const unsigned short *>(p + 2u + sub);
        unsigned w01 = p16[0], w23 = p16[1];
        float fw0 = (float)(Byte)(w01 & 0xFFu) * scale;
        float fw1 = (float)(Byte)(w01 >> 8)    * scale;
        float fw2 = (float)(Byte)(w23 & 0xFFu) * scale;
        float fw3 = (float)(Byte)(w23 >> 8)    * scale;
        unsigned x_off = bi * 32u + sub;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            if (j < nb) {
                cu_f4 xv = *reinterpret_cast<const cu_f4 *>(x + (U64)(b0 + j) * k + x_off);
                acc[j] += fw0 * xv[0] + fw1 * xv[1] + fw2 * xv[2] + fw3 * xv[3];
            }
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        if (j < nb) {
            float v = warp_sum(acc[j]);
            if (lane == 0u) {
                U64 oi = (U64)(b0 + j) * m + r;
                y[oi] = add ? y[oi] + v : v;
            }
        }
    }
}

KERNEL void expert_gu(const Byte *base, const int *ids, const float *x, float *h,
                      unsigned d, unsigned ff, unsigned top, float gc, float uc, U64 blob, U64 count) {
    unsigned i = block() * 8 + tid() / 32;
    if (i >= top * ff) return;
    int e = ids[i / ff];
    if (e < 0 || (U64)e >= count) return;
    U64 row = d / 32 * 34;
    const Byte *g = base + (U64)e * blob + (i % ff) * row;
    float gate = warp_sum(q8_partial(g, x, d));
    float up = warp_sum(q8_partial(g + ff * row, x, d));
    if (!(tid() & 31)) h[i] = activate(gate, up, gc, uc);
}

KERNEL void expert_down(const Byte *base, const int *ids, const float *weights,
                        const float *h, float *out, unsigned d, unsigned ff,
                        unsigned top, U64 blob, U64 count) {
    unsigned r = block() * 8 + tid() / 32;
    if (r >= d) return;
    U64 row = ff / 32 * 34;
    float total = 0;
    for (unsigned s = 0; s < top; ++s) {
        int e = ids[s];
        if (e < 0 || (U64)e >= count) continue;
        const Byte *p = base + (U64)e * blob + (2ull * d + r) * row;
        total += weights[s] * q8_partial(p, h + s * ff, ff);
    }
    total = warp_sum(total);
    if (!(tid() & 31)) out[r] = total;
}
#include "rows.h"
#include "attention.cuh"
#include "gguf.cuh"
#include "loop.cuh"
#include "vq4d.cuh"
#undef KERNEL
#define KERNEL CUDA_ENTRY
#include "qwen4.cuh"
#include "qwen4_router.cuh"
#ifdef INK_Q4_FORWARD
#include "qwen4_forward.cuh"
#endif
