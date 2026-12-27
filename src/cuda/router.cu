// Two launches keep B=1 parallel across all experts. Compile as device-only
// PTX with Clang or nvcc. No libdevice dependency.
#ifdef __clang__
#define DEVICE __attribute__((device)) inline
#define CUDA_ENTRY extern "C" __attribute__((global))
#else
#define DEVICE __device__ __forceinline__
#define CUDA_ENTRY extern "C" __global__
#endif

// Compile only the entries the standalone forward module launches.
// Shared device helpers stay available for inlining.
#ifdef INK_Q4_FORWARD
#define KERNEL DEVICE
#else
#define KERNEL CUDA_ENTRY
#endif

DEVICE unsigned tid() {
    unsigned x;
    asm("mov.u32 %0, %%tid.x;" : "=r"(x));
    return x;
}
DEVICE unsigned block() {
    unsigned x;
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(x));
    return x;
}
DEVICE float exchange(float x, int mask) {
    float y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(y) : "f"(x), "r"(mask));
    return y;
}
DEVICE int exchange(int x, int mask) {
    int y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(y) : "r"(x), "r"(mask));
    return y;
}

// 128 threads per block. Each warp computes one expert's dot product.
KERNEL void router_scores(const float *w, const float *x, float *scores, unsigned k) {
    unsigned lane = tid() & 31;
    unsigned index = block() * 4 + tid() / 32;
    const float *row = w + (index % 128) * k;
    x += (index / 128) * k;
    float dot = 0;
    for (unsigned i = lane; i < k; i += 32) dot += row[i] * x[i];
    for (int mask = 16; mask; mask >>= 1) dot += exchange(dot, mask);
    if (!lane) {
        float exp_neg;
        asm("ex2.approx.f32 %0, %1;" : "=f"(exp_neg) : "f"(-1.44269504089f * dot));
        scores[index] = 1.0f / (1.0f + exp_neg);
    }
}

DEVICE bool wins(float a, int i, float b, int j) {
    return a > b || (a == b && i < j);
}

// One warp per row. Rank with bias, normalize unbiased sigmoid values.
KERNEL void router_top8(const float *scores, const float *bias, int *ids, float *weights, float scale) {
    unsigned lane = tid();
    scores += block() * 128;
    ids += block() * 8;
    weights += block() * 8;
    float local[4], selected[8], sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = lane + i * 32;
        local[i] = scores[e] + bias[e];
    }
    for (int r = 0; r < 8; ++r) {
        float best = -__builtin_inff();
        int id = 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int e = lane + i * 32;
            if (wins(local[i], e, best, id)) { best = local[i]; id = e; }
        }
        for (int mask = 16; mask; mask >>= 1) {
            float v = exchange(best, mask);
            int e = exchange(id, mask);
            if (wins(v, e, best, id)) { best = v; id = e; }
        }
        if (!lane) {
            ids[r] = id;
            selected[r] = id < 128 ? scores[id] : 0;
            sum += selected[r];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (lane + i * 32 == id) local[i] = -__builtin_inff();
    }
    if (!lane)
        for (int i = 0; i < 8; ++i) weights[i] = (selected[i] / (sum + 1e-20f)) * scale;
}
