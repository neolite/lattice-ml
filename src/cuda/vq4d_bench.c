// =============================================================================
// vq4d_bench.c — Zero-SDK standalone 48-visit VQ4D-u8 CUDA Graph benchmark
// Uses CUDA Driver API (nvcuda.dll on Windows, libcuda.so.1 on Linux/WSL2)
// with embedded SM 8.9 PTX (no nvcc, no CUDA Toolkit, only NVIDIA driver!).
// =============================================================================
#include "driver.h"
#include <stdlib.h>
#include <string.h>

extern const char *ink_router_ptx(void);

#define CU_CHECK(api, call) do { \
    int _rc = (api).call; \
    if (_rc != 0) { fprintf(stderr, "CUDA Driver error %d at %s:%d (%s)\n", _rc, __FILE__, __LINE__, #call); return 1; } \
} while (0)

int ink_vq4d_bench_main(void) {
    Driver api = {0};
    if (!load_driver(&api)) {
        fprintf(stderr, "Failed to load NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1).\n");
        return 1;
    }
    CU_CHECK(api, cuInit(0));
    int dev = 0;
    CU_CHECK(api, cuDeviceGet(&dev, 0));
    char name[128] = {0};
    size_t total_mem = 0;
    api.cuDeviceGetName(name, sizeof(name), dev);
    api.cuDeviceTotalMem_v2(&total_mem, dev);
    printf("CUDA Device: %s (VRAM=%.2f GiB, zero-SDK Driver API)\n",
           name, (double)total_mem / (1024.0 * 1024.0 * 1024.0));

    Context ctx = NULL;
    CU_CHECK(api, cuCtxCreate_v2(&ctx, 0, dev));

    Module mod = NULL;
    CU_CHECK(api, cuModuleLoadData(&mod, ink_router_ptx()));
    Kernel k_gu = NULL, k_dn = NULL;
    CU_CHECK(api, cuModuleGetFunction(&k_gu, mod, "vq4d_moe_gemv_gu_top8_f32"));
    CU_CHECK(api, cuModuleGetFunction(&k_dn, mod, "vq4d_moe_gemv_dn_top8_f32"));

    const uint32_t E_POOL = 256; // > 516 MiB pool to defeat 24 MB L2!
    const uint32_t D = 2304, N_FF = 1152, TOP_K = 8, VISITS = 48, B = 1;
    const size_t w_sz = (size_t)E_POOL * N_FF * (D / 16) * sizeof(uint32_t);
    const size_t s_sz = (size_t)E_POOL * N_FF * (D / 128) * sizeof(uint16_t);
    printf("Pool size (E=%u): %.1f MiB (defeats L2)\n", E_POOL, (double)(3 * (w_sz + s_sz)) / (1024.0 * 1024.0));

    DevPtr d_wg = 0, d_wu = 0, d_wd = 0, d_sg = 0, d_su = 0, d_sd = 0;
    DevPtr d_lut = 0, d_eids = 0, d_xg = 0, d_xu = 0, d_zg = 0, d_zu = 0, d_hr = 0, d_zd = 0;
    CU_CHECK(api, cuMemAlloc_v2(&d_wg, w_sz));
    CU_CHECK(api, cuMemAlloc_v2(&d_wu, w_sz));
    CU_CHECK(api, cuMemAlloc_v2(&d_wd, w_sz));
    CU_CHECK(api, cuMemAlloc_v2(&d_sg, s_sz));
    CU_CHECK(api, cuMemAlloc_v2(&d_su, s_sz));
    CU_CHECK(api, cuMemAlloc_v2(&d_sd, s_sz));
    CU_CHECK(api, cuMemAlloc_v2(&d_lut, 1024 * sizeof(uint16_t)));
    CU_CHECK(api, cuMemAlloc_v2(&d_eids, VISITS * TOP_K * sizeof(uint32_t)));
    CU_CHECK(api, cuMemAlloc_v2(&d_xg, TOP_K * D * sizeof(float)));
    CU_CHECK(api, cuMemAlloc_v2(&d_xu, TOP_K * D * sizeof(float)));
    CU_CHECK(api, cuMemAlloc_v2(&d_zg, TOP_K * N_FF * sizeof(float)));
    CU_CHECK(api, cuMemAlloc_v2(&d_zu, TOP_K * N_FF * sizeof(float)));
    CU_CHECK(api, cuMemAlloc_v2(&d_hr, TOP_K * N_FF * sizeof(float)));
    CU_CHECK(api, cuMemAlloc_v2(&d_zd, TOP_K * D * sizeof(float)));

    uint32_t *h_eids = (uint32_t *)malloc(VISITS * TOP_K * sizeof(uint32_t));
    for (uint32_t v = 0; v < VISITS; ++v)
        for (uint32_t k = 0; k < TOP_K; ++k)
            h_eids[v * TOP_K + k] = (v * 8 + k * 13) % E_POOL;
    CU_CHECK(api, cuMemcpyHtoD_v2(d_eids, h_eids, VISITS * TOP_K * sizeof(uint32_t)));
    free(h_eids);

    uint16_t h_lut[1024];
    const uint16_t hvals[4] = { 0x3800, 0x3400, 0xB400, 0x3A00 };
    for (int i = 0; i < 1024; ++i) h_lut[i] = hvals[(i + (i >> 2)) & 3];
    CU_CHECK(api, cuMemcpyHtoD_v2(d_lut, h_lut, sizeof(h_lut)));

    uint8_t *h_w = (uint8_t *)malloc(w_sz);
    memset(h_w, 0x5A, w_sz);
    CU_CHECK(api, cuMemcpyHtoD_v2(d_wg, h_w, w_sz));
    memset(h_w, 0xA5, w_sz);
    CU_CHECK(api, cuMemcpyHtoD_v2(d_wu, h_w, w_sz));
    memset(h_w, 0x3C, w_sz);
    CU_CHECK(api, cuMemcpyHtoD_v2(d_wd, h_w, w_sz));
    free(h_w);

    uint16_t *h_s = (uint16_t *)malloc(s_sz);
    for (size_t i = 0; i < s_sz / 2; ++i) h_s[i] = 0x3800; // 0.5
    CU_CHECK(api, cuMemcpyHtoD_v2(d_sg, h_s, s_sz));
    CU_CHECK(api, cuMemcpyHtoD_v2(d_su, h_s, s_sz));
    CU_CHECK(api, cuMemcpyHtoD_v2(d_sd, h_s, s_sz));
    free(h_s);

    float *h_x = (float *)malloc(TOP_K * D * sizeof(float));
    for (uint32_t i = 0; i < TOP_K * D; ++i) h_x[i] = 1.0f;
    CU_CHECK(api, cuMemcpyHtoD_v2(d_xg, h_x, TOP_K * D * sizeof(float)));
    CU_CHECK(api, cuMemcpyHtoD_v2(d_xu, h_x, TOP_K * D * sizeof(float)));
    CU_CHECK(api, cuMemcpyHtoD_v2(d_hr, h_x, TOP_K * N_FF * sizeof(float)));
    free(h_x);

    Stream stream = NULL;
    CU_CHECK(api, cuStreamCreate(&stream, 0));

    // Capture all 48 visits into a CUDA Graph
    Graph graph = NULL;
    GraphExec exec = NULL;
    CU_CHECK(api, cuStreamBeginCapture_v2(stream, 0));
    uint32_t m_gu = N_FF, k_gu_v = D, m_dn = D, k_dn_v = N_FF, tk = TOP_K, bv = B;
    for (uint32_t v = 0; v < VISITS; ++v) {
        DevPtr ep = d_eids + (size_t)v * TOP_K * sizeof(uint32_t);
        void *a_gu[] = { &d_wg, &d_sg, &d_wu, &d_su, &d_lut, &ep, &d_xg, &d_xu, &d_zg, &d_zu, &m_gu, &k_gu_v, &tk, &bv };
        CU_CHECK(api, cuLaunchKernel(k_gu, N_FF / 16, TOP_K * 2, 1, 128, 1, 1, 0, stream, a_gu, NULL));
        void *a_dn[] = { &d_wd, &d_sd, &d_lut, &ep, &d_hr, &d_zd, &m_dn, &k_dn_v, &tk, &bv };
        CU_CHECK(api, cuLaunchKernel(k_dn, D / 16, TOP_K, 1, 128, 1, 1, 0, stream, a_dn, NULL));
    }
    CU_CHECK(api, cuStreamEndCapture(stream, &graph));
    CU_CHECK(api, cuGraphInstantiateWithFlags(&exec, graph, 0));

    // Warmup + timed run
    for (int i = 0; i < 10; ++i) CU_CHECK(api, cuGraphLaunch(exec, stream));
    CU_CHECK(api, cuStreamSynchronize(stream));

    Event ev0 = NULL, ev1 = NULL;
    CU_CHECK(api, cuEventCreate(&ev0, 0));
    CU_CHECK(api, cuEventCreate(&ev1, 0));
    const int ITERS = 50;
    CU_CHECK(api, cuEventRecord(ev0, stream));
    for (int i = 0; i < ITERS; ++i) CU_CHECK(api, cuGraphLaunch(exec, stream));
    CU_CHECK(api, cuEventRecord(ev1, stream));
    CU_CHECK(api, cuStreamSynchronize(stream));

    float total_ms = 0.0f;
    CU_CHECK(api, cuEventElapsedTime(&total_ms, ev0, ev1));
    double avg_ms = (double)total_ms / ITERS;
    double bytes_per_tok = (double)VISITS * (double)TOP_K * 3.0 *
        ((double)N_FF * (D / 16) * 4.0 + (double)N_FF * (D / 128) * 2.0);
    double bw_gbs = (bytes_per_tok / 1e9) / (avg_ms / 1e3);

    float y0 = 0.0f;
    CU_CHECK(api, cuMemcpyDtoHAsync_v2(&y0, d_zd, sizeof(float), stream));
    CU_CHECK(api, cuStreamSynchronize(stream));

    printf("\n=== 48-Visit x 8-Expert VQ4D-u8 CUDA Graph Benchmark (SM 8.9) ===\n");
    printf("Avg MoE time : %.2f ms/tok | Bandwidth: %.1f GB/s | Traffic: %.0f MB | y0=%.2f\n",
           avg_ms, bw_gbs, bytes_per_tok / 1e6, y0);
    printf("Estimated full 26B decode on this GPU: ~%.0f - %.0f tok/s\n",
           1000.0 / (avg_ms + 10.0), 1000.0 / (avg_ms + 6.0));
    fflush(stdout);

    api.cuGraphExecDestroy(exec);
    api.cuGraphDestroy(graph);
    api.cuEventDestroy_v2(ev0);
    api.cuEventDestroy_v2(ev1);
    api.cuStreamDestroy_v2(stream);
    api.cuModuleUnload(mod);
    api.cuCtxDestroy_v2(ctx);
    return 0;
}
