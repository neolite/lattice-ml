#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include "metal_compute.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>

#define DEXTER_MPS_CACHE_CAP 512u

typedef struct {
    uint32_t B;
    uint32_t M;
    uint32_t K;
    uint32_t is_accum;
    uint32_t res_f16;
    MPSMatrixMultiplication* op;
} DexterMpsEntry;

struct MetalBuf {
    id<MTLBuffer> buf;
    void* ptr;
    size_t bytes;
    struct MetalBuf* prev;
    struct MetalBuf* next;
};

struct MetalCompute {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso_nvfp4;
    id<MTLComputePipelineState> pso_q8_0;
    id<MTLComputePipelineState> pso_q8_0_narrow;
    id<MTLComputePipelineState> pso_hc_down_q8;
    id<MTLComputePipelineState> pso_hc_up_mix_q8;
    id<MTLComputePipelineState> pso_hc_up_mix_q6;
    id<MTLComputePipelineState> pso_bf16;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_residual_rmsnorm;
    id<MTLComputePipelineState> pso_swiglu;
    id<MTLComputePipelineState> pso_attnres;
    id<MTLComputePipelineState> pso_ctrl_norm;
    id<MTLComputePipelineState> pso_ctrl_blend;
    id<MTLComputePipelineState> pso_post_conv;
    id<MTLComputePipelineState> pso_attn_prep;
    id<MTLComputePipelineState> pso_attn_dec;
    id<MTLComputePipelineState> pso_moe_route;
    id<MTLComputePipelineState> pso_moe_route_gemv;
    id<MTLComputePipelineState> pso_moe_route_select;
    id<MTLComputePipelineState> pso_moe_nvfp4_gu;
    id<MTLComputePipelineState> pso_moe_nvfp4_down;
    id<MTLComputePipelineState> pso_moe_q8_0_gu;
    id<MTLComputePipelineState> pso_moe_q8_0_down;
    id<MTLComputePipelineState> pso_logit_softcap;
    id<MTLComputePipelineState> pso_ds_mix;
    id<MTLComputePipelineState> pso_ds_rope;
    id<MTLComputePipelineState> pso_ds_attn;
    id<MTLComputePipelineState> pso_ds_markov;
    id<MTLComputePipelineState> pso_ds_markov_fb;
    id<MTLComputePipelineState> pso_vec_add;
    id<MTLComputePipelineState> pso_ablate_2dir;
    id<MTLComputePipelineState> pso_majorana_fwht;
    id<MTLComputePipelineState> pso_majorana_v4;
    id<MTLComputePipelineState> pso_majorana_v1;
    id<MTLComputePipelineState> pso_majorana_moe_in;
    id<MTLComputePipelineState> pso_majorana_moe_gemv;
    id<MTLComputePipelineState> pso_majorana_moe_gemv_gu;
    id<MTLComputePipelineState> pso_majorana_repack_vq4d;
    id<MTLComputePipelineState> pso_majorana_vq4d_gu;
    id<MTLComputePipelineState> pso_majorana_vq4d_dn;
    id<MTLComputePipelineState> pso_majorana_vq4d_grp;
    id<MTLComputePipelineState> pso_majorana_vq4d9b_gu;
    id<MTLComputePipelineState> pso_majorana_vq4d9b_dn;
    id<MTLComputePipelineState> pso_majorana_vq4d10b_gu;
    id<MTLComputePipelineState> pso_majorana_vq4d10b_dn;
    id<MTLComputePipelineState> pso_majorana_vq8du8_gu;
    id<MTLComputePipelineState> pso_majorana_vq8du8_dn;
    id<MTLComputePipelineState> pso_majorana_vq8d11b_gu;
    id<MTLComputePipelineState> pso_majorana_vq8d11b_dn;
    id<MTLComputePipelineState> pso_majorana_vq4d12b_gu;
    id<MTLComputePipelineState> pso_majorana_vq4d12b_dn;
    id<MTLComputePipelineState> pso_majorana_moe_gemv_fp16;
    id<MTLComputePipelineState> pso_majorana_moe_gemm_grp;
    id<MTLComputePipelineState> pso_majorana_moe_gemm_grp_mma;
    id<MTLComputePipelineState> pso_majorana_moe_mid;
    id<MTLComputePipelineState> pso_majorana_moe_out;
    id<MTLComputePipelineState> pso_copy_f32;
    id<MTLComputePipelineState> pso_loopcd;
    id<MTLComputePipelineState> pso_q8_0_b;
    id<MTLComputePipelineState> pso_q8_0_mma;
    id<MTLComputePipelineState> pso_bf16_mma;
    id<MTLComputePipelineState> pso_moe_group;
    id<MTLComputePipelineState> pso_moe_nvfp4_grp_gu;
    id<MTLComputePipelineState> pso_moe_nvfp4_grp_down;
    id<MTLComputePipelineState> pso_moe_q8_0_grp_gu;
    id<MTLComputePipelineState> pso_moe_q8_0_grp_down;
    id<MTLComputePipelineState> pso_moe_reduce;
    id<MTLComputePipelineState> pso_ctrl_norm_b;
    id<MTLComputePipelineState> pso_ctrl_blend_b;
    id<MTLComputePipelineState> pso_ctrl_fused_down_b;
    id<MTLComputePipelineState> pso_ctrl_fused_blend_norm_b;
    id<MTLComputePipelineState> pso_ctrl_fused_single_b;
    id<MTLComputePipelineState> pso_ctrl_fused_single_qkv_b;
    id<MTLComputePipelineState> pso_ctrl_down_par;
    id<MTLComputePipelineState> pso_ctrl_blend_par;
    id<MTLComputePipelineState> pso_ctrl_norm_par;
    id<MTLComputePipelineState> pso_attnres_mix_rmsnorm;
    id<MTLComputePipelineState> pso_mlx_q3_g64;
    id<MTLComputePipelineState> pso_mlx_q6_g64;
    id<MTLComputePipelineState> pso_mlx_q6_g64_b;
    id<MTLComputePipelineState> pso_mlx_q8_g64;
    id<MTLComputePipelineState> pso_mlx_q8_g64_b;
    id<MTLComputePipelineState> pso_mlx_q8_g64_mma;
    id<MTLComputePipelineState> pso_mlx_q4_g64;
    id<MTLComputePipelineState> pso_mlx_q4_g64_b;
    id<MTLComputePipelineState> pso_mlx_q4_g64_mma;
    id<MTLComputePipelineState> pso_qwen3_qk_rope;
    id<MTLComputePipelineState> pso_qwen3_attn;
    id<MTLComputePipelineState> pso_mlx_q8_g64_fused_proj;
    id<MTLComputePipelineState> pso_mlx_q8_g64_fused_proj_b;
    id<MTLComputePipelineState> pso_moe_mlx_q3_gu;
    id<MTLComputePipelineState> pso_moe_mlx_q3_down;
    id<MTLComputePipelineState> pso_moe_mlx_q3_gu_fp16;
    id<MTLComputePipelineState> pso_moe_mlx_q3_down_fp16;
    id<MTLComputePipelineState> pso_moe_mlx_q3_grp_gu;
    id<MTLComputePipelineState> pso_moe_mlx_q3_grp_down;
    id<MTLComputePipelineState> pso_moe_mlx_q3_grp_gu_mma;
    id<MTLComputePipelineState> pso_moe_mlx_q3_grp_down_mma;
    id<MTLComputePipelineState> pso_moe_mlx_q2_gu;
    id<MTLComputePipelineState> pso_moe_mlx_q2_gu_fp16;
    id<MTLComputePipelineState> pso_moe_mlx_q2_gu_lora;
    id<MTLComputePipelineState> pso_moe_lora_w2_a_reduce;
    id<MTLComputePipelineState> pso_moe_mlx_q2_grp_gu;
    id<MTLComputePipelineState> pso_moe_mlx_q2_grp_gu_mma;
    id<MTLComputePipelineState> pso_moe_mlx_q2_down;
    id<MTLComputePipelineState> pso_moe_mlx_q2_down_fp16;
    id<MTLComputePipelineState> pso_moe_mlx_q2_aosoa_gu_fp16;
    id<MTLComputePipelineState> pso_moe_mlx_q2_grp_down;
    id<MTLComputePipelineState> pso_moe_mlx_q2_grp_down_mma;
    id<MTLComputePipelineState> pso_attnres_dual;
    id<MTLComputePipelineState> pso_vit_ln;
    id<MTLComputePipelineState> pso_vit_add_bias;
    id<MTLComputePipelineState> pso_vit_rope2d;
    id<MTLComputePipelineState> pso_vit_attn;
    id<MTLComputePipelineState> pso_vit_gelu;
    id<MTLComputePipelineState> pso_vit_ls_resid;
    id<MTLComputePipelineState> pso_bf16_add;
    id<MTLComputePipelineState> pso_attn_prep_q8;
    id<MTLComputePipelineState> pso_attn_dec_q8;
    id<MTLComputePipelineState> pso_attn_prefill_q8;
    id<MTLComputePipelineState> pso_attn_prefill_f16;
    id<MTLComputePipelineState> pso_attn_splitk_f16_p1;
    id<MTLComputePipelineState> pso_attn_splitk_q8_p1;
    id<MTLComputePipelineState> pso_attn_splitk_reduce;
    id<MTLComputePipelineState> pso_attn_prep_q4;
    id<MTLComputePipelineState> pso_attn_dec_q4;
    id<MTLComputePipelineState> pso_attn_prep_k4v2;
    id<MTLComputePipelineState> pso_attn_dec_k4v2;
    id<MTLComputePipelineState> pso_post_conv_tree;
    id<MTLComputePipelineState> pso_attn_prep_q8_tree;
    id<MTLComputePipelineState> pso_attn_dec_q8_tree;
    id<MTLComputePipelineState> pso_attn_prefill_q4;
    id<MTLComputePipelineState> pso_attn_splitk_q4_p1;
    id<MTLComputePipelineState> pso_argmax_conf;
    id<MTLComputePipelineState> pso_argmax_pass1;
    id<MTLComputePipelineState> pso_min_p_mask;
    id<MTLComputePipelineState> pso_argmax_pass2;
    id<MTLComputePipelineState> pso_q4_k_b;
    id<MTLComputePipelineState> pso_q4_k_v4;
    id<MTLComputePipelineState> pso_q4_k_fast;
    id<MTLComputePipelineState> pso_q4_k_fast_b24;
    id<MTLComputePipelineState> pso_q4_k_mma;
    id<MTLComputePipelineState> pso_q6_k_b;
    id<MTLComputePipelineState> pso_q6_k_v4;
    id<MTLComputePipelineState> pso_q6_k_fast;
    id<MTLComputePipelineState> pso_q6_k_fast_b24;
    id<MTLComputePipelineState> pso_q6_k_mma;
    id<MTLComputePipelineState> pso_q5_k_b;
    id<MTLComputePipelineState> pso_q5_k_v4;
    id<MTLComputePipelineState> pso_q5_k_fast;
    id<MTLComputePipelineState> pso_q5_k_fast_b2;
    id<MTLComputePipelineState> pso_f32_b;
    id<MTLComputePipelineState> pso_vec_scale;
    id<MTLComputePipelineState> pso_vec_scale_sig_rows;
    id<MTLComputePipelineState> pso_swiglu_scale_sig;
    id<MTLComputePipelineState> pso_shexp_gu_q8;
    id<MTLComputePipelineState> pso_shexp_down_q8;
    id<MTLComputePipelineState> pso_shexp_gu_q8_b24;
    id<MTLComputePipelineState> pso_shexp_down_q8_b24;
    id<MTLComputePipelineState> pso_hc_norm;
    id<MTLComputePipelineState> pso_hc_lo_silu;
    id<MTLComputePipelineState> pso_hc_split_lo_silu;
    id<MTLComputePipelineState> pso_hc_mix;
    id<MTLComputePipelineState> pso_hc_combine;
    id<MTLComputePipelineState> pso_hc_combine_add2;
    id<MTLComputePipelineState> pso_ple_gather;
    id<MTLComputePipelineState> pso_route_softmax;
    id<MTLComputePipelineState> pso_route_softmax_gemv;
    id<MTLComputePipelineState> pso_route_softmax_select;
    id<MTLComputePipelineState> pso_route_softmax_bf16;
    id<MTLComputePipelineState> pso_route_softmax_gemv_bf16;
    id<MTLComputePipelineState> pso_route_softmax_gemv_bf16_shgate;
    id<MTLComputePipelineState> pso_moe_route_map_lut;
    id<MTLComputePipelineState> pso_gdn_conv;
    id<MTLComputePipelineState> pso_gdn_conv_prefill;
    id<MTLComputePipelineState> pso_gdn_decode;
    id<MTLComputePipelineState> pso_gdn_prefill;
    id<MTLComputePipelineState> pso_gdn_prefill_wy;
    id<MTLComputePipelineState> pso_qsa_prep;
    id<MTLComputePipelineState> pso_qsa_attn;
    id<MTLComputePipelineState> pso_qsa_idx_prep;
    id<MTLComputePipelineState> pso_qsa_idx_pool;
    id<MTLComputePipelineState> pso_qsa_idx_score;
    id<MTLComputePipelineState> pso_qsa_idx_topk;
    id<MTLComputePipelineState> pso_qsa_attn_sparse;
    id<MTLComputePipelineState> pso_qsa_prep_q8;
    id<MTLComputePipelineState> pso_qsa_attn_q8;
    id<MTLComputePipelineState> pso_qsa_attn_q8_prefill;
    id<MTLComputePipelineState> pso_qsa_prep_q4;
    id<MTLComputePipelineState> pso_qsa_attn_q4;
    id<MTLComputePipelineState> pso_qsa_attn_q4_shared;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q4_sk1;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q4_shared_sk1;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q8;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q8_sk1;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q8_sk2;
    id<MTLComputePipelineState> pso_qsa_idx_pool_q8;
    id<MTLComputePipelineState> pso_qsa_idx_score_q8;
    id<MTLComputePipelineState> pso_qsa_idx_score_q8_gmulti;
    id<MTLComputePipelineState> pso_qsa_idx_topk_pass1;
    id<MTLComputePipelineState> pso_qsa_idx_topk_pass2;
    id<MTLComputePipelineState> pso_qsa_topk_hsort_chunk;
    id<MTLComputePipelineState> pso_qsa_topk_hsort_final;
    id<MTLComputePipelineState> pso_qsa_prep_q8_paged;
    id<MTLComputePipelineState> pso_qsa_kv_translate_paged;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q8_paged;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q8_paged_sk1;
    id<MTLComputePipelineState> pso_qsa_prep_q4_paged;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q4_paged_sk1;
    id<MTLComputePipelineState> pso_qsa_attn_sparse_q4_shared_paged_sk1;
    id<MTLComputePipelineState> pso_ple_gate;
    id<MTLComputePipelineState> pso_ple_conv;
    id<MTLComputePipelineState> pso_ple_conv_prefill;
    id<MTLComputePipelineState> pso_moe_gguf_gu;
    id<MTLComputePipelineState> pso_moe_gguf_down;
    id<MTLComputePipelineState> pso_moe_gguf_group_pinned;
    id<MTLComputePipelineState> pso_moe_gguf_grp_gu;
    id<MTLComputePipelineState> pso_moe_gguf_grp_down;
    id<MTLComputePipelineState> pso_moe_iq_grp_gu_mma[4];
    id<MTLComputePipelineState> pso_moe_iq_grp_dn_mma[4];
    id<MTLComputePipelineState> pso_moe_gguf_reduce;
    // Dedicated per-type MoE PSOs: [slot][0=gu,1=dn]; slots: 0=iq2_xxs,1=iq2_xs,2=iq3_xxs,3=iq2_s
    id<MTLComputePipelineState> pso_moe_iq_gu[4];
    id<MTLComputePipelineState> pso_moe_iq_dn[4];
    id<MTLComputePipelineState> pso_post_conv_par;
    id<MTLComputePipelineState> pso_post_conv_ring_write;
    id<MTLComputePipelineState> pso_attn_prep_par;
    id<MTLComputePipelineState> pso_attn_prep_q8_par;
    id<MTLComputePipelineState> pso_attn_prep_q4_par;
    id<MTLComputePipelineState> pso_attn_ring_write;
    id<MTLComputePipelineState> pso_dexter_vit_add_pos;
    id<MTLComputePipelineState> pso_dexter_vit_ln;
    id<MTLComputePipelineState> pso_dexter_add_bias;
    id<MTLComputePipelineState> pso_dexter_gelu;
    id<MTLComputePipelineState> pso_dexter_vit_qkv_rope;
    id<MTLComputePipelineState> pso_dexter_vit_qkv_rope_h;
    id<MTLComputePipelineState> pso_dexter_qk_mrope;
    id<MTLComputePipelineState> pso_dexter_gdn_conv_silu;
    id<MTLComputePipelineState> pso_dexter_zero;
    id<MTLComputePipelineState> pso_dexter_mul;
    id<MTLComputePipelineState> pso_dexter_ptr_queries;
    id<MTLComputePipelineState> pso_dexter_ptr_scores;
    id<MTLComputePipelineState> pso_dexter_gemv_f16_b;
    id<MTLComputePipelineState> pso_dexter_gemm_f16_mma;
    id<MTLComputePipelineState> pso_dexter_vit_attn_tiled;
    id<MTLComputePipelineState> pso_dexter_qsa_attn_tiled;
    id<MTLComputePipelineState> pso_dexter_ptr_prep_keys;
    id<MTLComputePipelineState> pso_dexter_ptr_lse;
    id<MTLComputePipelineState> pso_dexter_swiglu_split;
    id<MTLComputePipelineState> pso_dexter_gdn_prefill_wy;
    id<MTLComputePipelineState> pso_dexter_gdn_prefill_sram;
    id<MTLComputePipelineState> pso_dexter_gdn_norm_silu;
    id<MTLComputePipelineState> pso_dexter_gemv_f16_h_b;
    id<MTLComputePipelineState> pso_dexter_gemm_f16_h_mma;
    id<MTLComputePipelineState> pso_dexter_gemm_f16_h_mma_b32;
    id<MTLComputePipelineState> pso_dexter_vit_ln_h;
    id<MTLComputePipelineState> pso_dexter_rmsnorm_h;
    id<MTLComputePipelineState> pso_dexter_swiglu_split_h;
    id<MTLComputePipelineState> pso_dexter_gdn_norm_silu_h;
    id<MTLComputePipelineState> pso_dexter_gdn_wy_prep;
    id<MTLComputePipelineState> pso_dexter_gdn_state_scan;
    id<MTLComputePipelineState> pso_dexter_qk_mrope_h;
    id<MTLComputePipelineState> pso_dexter_qsa_attn_fast;
    id<MTLComputePipelineState> pso_dexter_mps_epilogue;
    int dexter_gemm_mode;
    int fp16_moe;
    DexterMpsEntry mps_cache[DEXTER_MPS_CACHE_CAP];
    uint32_t mps_cache_count;
    uint32_t mps_cache_next;
    id<MTLBuffer> router_scratch;
    id<MTLBuffer> argmax_scratch;
    id<MTLBuffer> attn_splitk_scratch;
    struct MetalBuf* buf_head;
    struct MetalCmd* cached_cmd;
    id<MTLResidencySet> residency API_AVAILABLE(macos(15.0), ios(18.0));
    BOOL residency_dirty;
    uint64_t max_budget_bytes;
    uint64_t wired_allocated_bytes;
    double last_cb_gpu_start_ms;
    double last_cb_gpu_end_ms;
    int last_cb_has_hw_ts;
    id<MTLComputePipelineState> pso_vit_attn_mma;
    id<MTLComputePipelineState> pso_gdn_conv_prefill_snap;
    id<MTLComputePipelineState> pso_gdn_prefill_snap;
    id<MTLComputePipelineState> pso_moe_gguf_gu_notg;
    id<MTLComputePipelineState> pso_moe_gguf_down_notg;
    id<MTLComputePipelineState> pso_moe_gguf_grp_gu_notg;
    id<MTLComputePipelineState> pso_moe_gguf_grp_down_notg;
    id<MTLComputePipelineState> pso_moe_iq_grp_gu_scalar[4];
    id<MTLComputePipelineState> pso_moe_iq_grp_dn_scalar[4];
};

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

double mc_now_ms(void) { return now_ms(); }

static uint64_t device_working_set_bytes(id<MTLDevice> dev) {
#if TARGET_OS_IPHONE
    (void)dev;
    size_t avail = os_proc_available_memory();
    return (avail > 0) ? (uint64_t)avail : (uint64_t)(5ULL * 1024ULL * 1024ULL * 1024ULL);
#else
    return dev ? (uint64_t)[dev recommendedMaxWorkingSetSize] : 0;
#endif
}

uint64_t mc_device_wired_max(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return device_working_set_bytes(dev);
    }
}

static uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static id<MTLComputePipelineState> build_pso_cached(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                    id<MTLBinaryArchive> archive,
                                                    NSString* name, NSUInteger max_tg) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.maxTotalThreadsPerThreadgroup = max_tg;
    if (archive) {
        desc.binaryArchives = @[archive];
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        fprintf(stderr, "[metal_compute] pipeline %s error: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

typedef struct {
    id<MTLComputePipelineState> __strong *slot;
    const char* name;
    NSUInteger max_tg;
} PsoSpec;

typedef struct {
    const char* name;
    NSUInteger max_tg;
} PsoSaveItem;

MetalCompute* mc_create(const char* metal_source_path, uint64_t max_budget_bytes, MetalComputeInfo* out_info) {
    @autoreleasepool {
        NSError* err = nil;
        NSString* path = [NSString stringWithUTF8String:metal_source_path];
        NSData* data = [NSData dataWithContentsOfFile:path options:0 error:&err];
        if (!data) {
            fprintf(stderr, "[metal_compute] failed to read %s: %s\n",
                    metal_source_path, [[err localizedDescription] UTF8String]);
            return NULL;
        }
        return mc_create_from_source((const char*)[data bytes], [data length], max_budget_bytes, out_info);
    }
}

MetalCompute* mc_create_from_source(const char* metal_source_utf8, size_t source_len, uint64_t max_budget_bytes, MetalComputeInfo* out_info) {
    @autoreleasepool {
        double t_init_start = now_ms();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;

        NSError* err = nil;
        NSString* src = [[NSString alloc] initWithBytes:metal_source_utf8 length:source_len encoding:NSUTF8StringEncoding];
        if (!src) {
            fprintf(stderr, "[metal_compute] invalid UTF-8 in embedded Metal source\n");
            return NULL;
        }

        double t_lib0 = now_ms();
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        double t_lib_ms = now_ms() - t_lib0;
        if (!lib) {
            fprintf(stderr, "[metal_compute] shader compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        MetalCompute* mc = (MetalCompute*)calloc(1, sizeof(MetalCompute));
        mc->device = dev;
        mc->queue = [dev newCommandQueue];
        if (@available(macOS 15.0, iOS 18.0, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 512;
            NSError* rerr = nil;
            mc->residency = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (mc->residency) {
                [mc->queue addResidencySet:mc->residency];
            }
        }
        mc->residency_dirty = NO;
        mc->lib = lib;
        mc->max_budget_bytes = (max_budget_bytes > 0)
            ? max_budget_bytes
            : (uint64_t)((double)device_working_set_bytes(dev) * 0.93);
        mc->wired_allocated_bytes = 0;
        const char* gm_env = getenv("DEXTER_GEMM_MODE");
        mc->dexter_gemm_mode = gm_env ? atoi(gm_env) : 0;
        const char* fm_env = getenv("INKLING_FP16_MOE");
        mc->fp16_moe = (fm_env && atoi(fm_env) != 0) ? 1 : 0;

        mc->router_scratch      = [dev newBufferWithLength:(512 * 256 * sizeof(float)) options:MTLResourceStorageModeShared];
        mc->argmax_scratch      = [dev newBufferWithLength:(512 * 32 * 16) options:MTLResourceStorageModeShared];
        mc->attn_splitk_scratch = [dev newBufferWithLength:(8 * 24 * 16 * 130 * sizeof(float)) options:MTLResourceStorageModeShared];
        if (@available(macOS 15.0, *)) {
            if (mc->residency && mc->router_scratch && mc->argmax_scratch) {
                [mc->residency addAllocation:mc->router_scratch];
                [mc->residency addAllocation:mc->argmax_scratch];
                mc->residency_dirty = YES;
            }
        }

        // Right-sized maxTotalThreadsPerThreadgroup per kernel for higher GPU occupancy on M1-M5
        PsoSpec pso_specs[320];
        size_t n_pso = 0;
        #define ADD_PSO(field, fn_name, max_tg_val) do { \
            pso_specs[n_pso].slot = &(mc->field); \
            pso_specs[n_pso].name = (fn_name); \
            pso_specs[n_pso].max_tg = (max_tg_val); \
            n_pso++; \
        } while (0)

        ADD_PSO(pso_nvfp4,                  "gemv_nvfp4_f32", 256);
        ADD_PSO(pso_q8_0,                   "gemv_q8_0_f32", 256);
        ADD_PSO(pso_q8_0_narrow,            "gemv_q8_0_narrow_f32", 128);
        ADD_PSO(pso_hc_down_q8,             "hc_down_inject_q8_f32", 128);
        ADD_PSO(pso_hc_up_mix_q8,           "hc_up_mix_q8_f32", 256);
        ADD_PSO(pso_hc_up_mix_q6,           "hc_up_mix_q6_f32", 256);
        ADD_PSO(pso_bf16,                   "gemv_bf16_f32", 256);
        ADD_PSO(pso_residual_rmsnorm,       "residual_rmsnorm_f32", 256);
        ADD_PSO(pso_rmsnorm,                "rmsnorm_f32", 256);
        ADD_PSO(pso_swiglu,                 "swiglu_softcap_f32", 256);
        ADD_PSO(pso_attnres,                "attnres_mix_f32", 256);
        ADD_PSO(pso_ctrl_norm,              "ctrl_pair_norm_f32", 256);
        ADD_PSO(pso_ctrl_blend,             "ctrl_blend_f32", 256);
        ADD_PSO(pso_post_conv,              "post_conv_f32", 256);
        ADD_PSO(pso_attn_prep,              "attn_prepare_f32", 256);
        ADD_PSO(pso_attn_dec,               "attn_decode_f32", 32);
        ADD_PSO(pso_moe_route,              "moe_route_top8_f32", 256);
        ADD_PSO(pso_moe_route_gemv,         "moe_route_gemv_f32", 128);
        ADD_PSO(pso_moe_route_select,       "moe_route_select_f32", 128);
        ADD_PSO(pso_moe_nvfp4_gu,           "moe_nvfp4_gate_up_swiglu_f32", 256);
        ADD_PSO(pso_moe_nvfp4_down,         "moe_nvfp4_down_combine_f32", 256);
        ADD_PSO(pso_moe_q8_0_gu,            "moe_q8_0_gate_up_swiglu_f32", 256);
        ADD_PSO(pso_moe_q8_0_down,          "moe_q8_0_down_combine_f32", 256);
        ADD_PSO(pso_logit_softcap,          "logit_softcap_f32", 256);
        ADD_PSO(pso_ds_mix,                 "dspark_mix_f32", 256);
        ADD_PSO(pso_ds_rope,                "dspark_qk_rope_f32", 128);
        ADD_PSO(pso_ds_attn,                "dspark_attn_f32", 32);
        ADD_PSO(pso_ds_markov,              "dspark_markov_step_f32", 256);
        ADD_PSO(pso_ds_markov_fb,           "dspark_markov_step_fb_f32", 256);
        ADD_PSO(pso_vec_add,                "vec_add_f32", 256);
        ADD_PSO(pso_ablate_2dir,            "ablate_project_out_2dir_f32", 256);
        ADD_PSO(pso_majorana_fwht,          "majorana_fwht_f32", 256);
        ADD_PSO(pso_majorana_v4,            "majorana_gemv_v4_f32", 256);
        ADD_PSO(pso_majorana_v1,            "majorana_gemv_v1_f32", 256);
        ADD_PSO(pso_majorana_moe_in,        "majorana_moe_fwht_in_b_f32", 256);
        ADD_PSO(pso_majorana_moe_gemv,      "majorana_moe_gemv_top8_b_f32", 128);
        ADD_PSO(pso_majorana_moe_gemv_gu,   "majorana_moe_gemv_gu_top8_b_f32", 128);
        ADD_PSO(pso_majorana_repack_vq4d,   "majorana_repack_vq4d_u8", 128);
        ADD_PSO(pso_majorana_vq4d_gu,       "majorana_vq4d_gemv_gu_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq4d_dn,       "majorana_vq4d_gemv_dn_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq4d_grp,      "majorana_vq4d_gemm_grouped_f32", 128);
        ADD_PSO(pso_majorana_vq4d9b_gu,     "majorana_vq4d9b_gemv_gu_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq4d9b_dn,     "majorana_vq4d9b_gemv_dn_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq4d10b_gu,    "majorana_vq4d10b_gemv_gu_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq4d10b_dn,    "majorana_vq4d10b_gemv_dn_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq8du8_gu,     "majorana_vq8du8_gemv_gu_top8_b_f32", 64);
        ADD_PSO(pso_majorana_vq8du8_dn,     "majorana_vq8du8_gemv_dn_top8_b_f32", 64);
        ADD_PSO(pso_majorana_vq8d11b_gu,    "majorana_vq8d11b_gemv_gu_top8_b_f32", 64);
        ADD_PSO(pso_majorana_vq8d11b_dn,    "majorana_vq8d11b_gemv_dn_top8_b_f32", 64);
        ADD_PSO(pso_majorana_vq4d12b_gu,    "majorana_vq4d12b_gemv_gu_top8_b_f32", 128);
        ADD_PSO(pso_majorana_vq4d12b_dn,    "majorana_vq4d12b_gemv_dn_top8_b_f32", 128);
        ADD_PSO(pso_majorana_moe_gemv_fp16, "majorana_moe_gemv_top8_b_fp16", 256);
        ADD_PSO(pso_majorana_moe_gemm_grp,  "majorana_moe_gemm_grouped_f32", 256);
        ADD_PSO(pso_majorana_moe_gemm_grp_mma, "majorana_moe_gemm_grouped_mma_f32", 128);
        ADD_PSO(pso_majorana_moe_mid,       "majorana_moe_swiglu_fwht_b_f32", 256);
        ADD_PSO(pso_majorana_moe_out,       "majorana_moe_fwht_out_reduce_b_f32", 256);
        ADD_PSO(pso_copy_f32,               "copy_f32", 256);
        ADD_PSO(pso_loopcd,                 "loopcd_extrap_b", 256);
        ADD_PSO(pso_q8_0_b,                 "gemm_q8_0_b_f32", 256);
        ADD_PSO(pso_q8_0_mma,               "gemm_q8_0_mma_f32", 128);
        ADD_PSO(pso_bf16_mma,               "gemm_bf16_mma_f32", 128);
        ADD_PSO(pso_moe_group,              "moe_group_batch_f32", 128);
        ADD_PSO(pso_moe_nvfp4_grp_gu,       "moe_nvfp4_grouped_gu_f32", 256);
        ADD_PSO(pso_moe_nvfp4_grp_down,     "moe_nvfp4_grouped_down_f32", 256);
        ADD_PSO(pso_moe_q8_0_grp_gu,        "moe_q8_0_grouped_gu_f32", 256);
        ADD_PSO(pso_moe_q8_0_grp_down,      "moe_q8_0_grouped_down_f32", 256);
        ADD_PSO(pso_moe_reduce,             "moe_reduce_rows_f32", 256);
        ADD_PSO(pso_ctrl_norm_b,            "ctrl_pair_norm_b_f32", 256);
        ADD_PSO(pso_ctrl_blend_b,           "ctrl_blend_b_f32", 256);
        ADD_PSO(pso_ctrl_fused_down_b,      "ctrl_fused_down_b_f32", 256);
        ADD_PSO(pso_ctrl_fused_blend_norm_b,"ctrl_fused_blend_norm_b_f32", 256);
        ADD_PSO(pso_ctrl_fused_single_b,    "ctrl_fused_single_b_f32", 256);
        ADD_PSO(pso_ctrl_fused_single_qkv_b,"ctrl_fused_single_qkv_b_f32", 256);
        ADD_PSO(pso_ctrl_down_par,          "ctrl_down_par_b_f32", 256);
        ADD_PSO(pso_ctrl_blend_par,         "ctrl_blend_par_b_f32", 128);
        ADD_PSO(pso_ctrl_norm_par,          "ctrl_norm_par_b_f32", 256);
        ADD_PSO(pso_attnres_mix_rmsnorm,    "attnres_mix_rmsnorm_f32", 256);
        ADD_PSO(pso_mlx_q3_g64,             "gemv_mlx_q3_g64_f32", 256);
        ADD_PSO(pso_mlx_q6_g64,             "gemv_mlx_q6_g64_f32", 256);
        ADD_PSO(pso_mlx_q6_g64_b,           "gemm_mlx_q6_g64_b_f32", 256);
        ADD_PSO(pso_mlx_q8_g64,             "gemv_mlx_q8_g64_f32", 256);
        ADD_PSO(pso_mlx_q8_g64_b,           "gemm_mlx_q8_g64_b_f32", 256);
        ADD_PSO(pso_mlx_q8_g64_mma,         "gemm_mlx_q8_g64_mma_f32", 128);
        ADD_PSO(pso_mlx_q4_g64,             "gemv_mlx_q4_g64_f32", 256);
        ADD_PSO(pso_mlx_q4_g64_b,           "gemm_mlx_q4_g64_b_f32", 256);
        ADD_PSO(pso_mlx_q4_g64_mma,         "gemm_mlx_q4_g64_mma_f32", 128);
        ADD_PSO(pso_qwen3_qk_rope,          "qwen3_qk_rope_f32", 256);
        ADD_PSO(pso_qwen3_attn,             "qwen3_attn_f32", 256);
        ADD_PSO(pso_mlx_q8_g64_fused_proj,  "gemv_mlx_q8_g64_fused_proj_f32", 256);
        ADD_PSO(pso_mlx_q8_g64_fused_proj_b,"gemm_mlx_q8_g64_fused_proj_b_f32", 256);
        ADD_PSO(pso_moe_mlx_q3_gu,          "moe_mlx_q3_g64_gate_up_swiglu_b_f32", 256);
        ADD_PSO(pso_moe_mlx_q3_down,        "moe_mlx_q3_g64_down_combine_b_f32", 256);
        ADD_PSO(pso_moe_mlx_q3_gu_fp16,     "moe_mlx_q3_g64_gate_up_swiglu_b_fp16", 256);
        ADD_PSO(pso_moe_mlx_q3_down_fp16,   "moe_mlx_q3_g64_down_combine_b_fp16", 256);
        ADD_PSO(pso_moe_mlx_q3_grp_gu,      "moe_mlx_q3_grouped_gu_f32", 256);
        ADD_PSO(pso_moe_mlx_q3_grp_down,    "moe_mlx_q3_grouped_down_f32", 256);
        ADD_PSO(pso_moe_mlx_q3_grp_gu_mma,  "moe_mlx_q3_grouped_gu_mma_f32", 128);
        ADD_PSO(pso_moe_mlx_q3_grp_down_mma,"moe_mlx_q3_grouped_down_mma_f32", 128);
        ADD_PSO(pso_moe_mlx_q2_gu,          "moe_mlx_q2_g64_gate_up_swiglu_b_f32", 256);
        ADD_PSO(pso_moe_mlx_q2_gu_fp16,     "moe_mlx_q2_g64_gate_up_swiglu_b_fp16", 256);
        ADD_PSO(pso_moe_mlx_q2_gu_lora,     "moe_mlx_q2_g64_gate_up_swiglu_lora_b_f32", 256);
        ADD_PSO(pso_moe_lora_w2_a_reduce,   "moe_lora_w2_a_reduce_b_f32", 32);
        ADD_PSO(pso_moe_mlx_q2_grp_gu,      "moe_mlx_q2_grouped_gu_f32", 256);
        ADD_PSO(pso_moe_mlx_q2_grp_gu_mma,  "moe_mlx_q2_grouped_gu_mma_f32", 128);
        ADD_PSO(pso_moe_mlx_q2_down,        "moe_mlx_q2_g64_down_combine_b_f32", 256);
        ADD_PSO(pso_moe_mlx_q2_down_fp16,   "moe_mlx_q2_g64_down_combine_b_fp16", 256);
        ADD_PSO(pso_moe_mlx_q2_aosoa_gu_fp16, "moe_mlx_q2_aosoa_gu_fp16", 256);
        ADD_PSO(pso_moe_mlx_q2_grp_down,    "moe_mlx_q2_grouped_down_f32", 256);
        ADD_PSO(pso_moe_mlx_q2_grp_down_mma,"moe_mlx_q2_grouped_down_mma_f32", 128);
        ADD_PSO(pso_attnres_dual,           "attnres_mix_dual_f32", 256);
        ADD_PSO(pso_vit_ln,                 "vit_layernorm_f32", 256);
        ADD_PSO(pso_vit_add_bias,           "vit_add_bias_bf16_f32", 256);
        ADD_PSO(pso_vit_rope2d,             "vit_rope_2d_f32", 32);
        ADD_PSO(pso_vit_attn,               "vit_attn_f32", 32);
        ADD_PSO(pso_vit_gelu,               "vit_gelu_f32", 256);
        ADD_PSO(pso_vit_ls_resid,           "vit_layerscale_resid_f32", 256);
        ADD_PSO(pso_bf16_add,               "gemv_bf16_add_b_f32", 256);
        ADD_PSO(pso_attn_prep_q8,           "attn_prepare_q8_f32", 256);
        ADD_PSO(pso_attn_dec_q8,            "attn_decode_q8_f32", 32);
        ADD_PSO(pso_attn_prefill_q8,        "attn_prefill_q8_f32", 256);
        ADD_PSO(pso_attn_prefill_f16,       "attn_prefill_f16_f32", 256);
        ADD_PSO(pso_attn_splitk_f16_p1,     "attn_splitk_f16_pass1", 128);
        ADD_PSO(pso_attn_splitk_q8_p1,      "attn_splitk_q8_pass1", 128);
        ADD_PSO(pso_attn_splitk_reduce,     "attn_splitk_reduce", 32);
        ADD_PSO(pso_attn_prep_q4,           "attn_prepare_q4_f32", 256);
        ADD_PSO(pso_attn_dec_q4,            "attn_decode_q4_f32", 32);
        ADD_PSO(pso_attn_prep_k4v2,         "attn_prepare_k4v2_f32", 256);
        ADD_PSO(pso_attn_dec_k4v2,          "attn_decode_k4v2_f32", 32);
        ADD_PSO(pso_post_conv_tree,         "post_conv_tree_f32", 256);
        ADD_PSO(pso_attn_prep_q8_tree,      "attn_prepare_q8_tree_f32", 256);
        ADD_PSO(pso_attn_dec_q8_tree,       "attn_decode_q8_tree_f32", 32);
        ADD_PSO(pso_attn_prefill_q4,        "attn_prefill_q4_f32", 256);
        ADD_PSO(pso_attn_splitk_q4_p1,      "attn_splitk_q4_pass1", 128);
        ADD_PSO(pso_argmax_conf,            "argmax_conf_f32", 256);
        ADD_PSO(pso_argmax_pass1,           "argmax_conf_pass1_f32", 256);
        ADD_PSO(pso_min_p_mask,             "min_p_mask_f32", 256);
        ADD_PSO(pso_argmax_pass2,           "argmax_conf_pass2_f32", 32);
        ADD_PSO(pso_q4_k_b,                 "gemv_q4_k_b_f32", 128);
        ADD_PSO(pso_q4_k_v4,                "gemv_q4_k_v4_f32", 128);
        ADD_PSO(pso_q4_k_fast,              "gemv_q4_k_fast_f32", 128);
        ADD_PSO(pso_q4_k_fast_b24,          "gemv_q4_k_fast_b24_f32", 128);
        ADD_PSO(pso_q4_k_mma,               "gemm_q4_k_mma_f32", 128);
        ADD_PSO(pso_q6_k_b,                 "gemv_q6_k_b_f32", 128);
        ADD_PSO(pso_q6_k_v4,                "gemv_q6_k_v4_f32", 128);
        ADD_PSO(pso_q6_k_fast,              "gemv_q6_k_fast_f32", 128);
        ADD_PSO(pso_q6_k_fast_b24,          "gemv_q6_k_fast_b24_f32", 128);
        ADD_PSO(pso_q6_k_mma,               "gemm_q6_k_mma_f32", 128);
        ADD_PSO(pso_q5_k_b,                 "gemv_q5_k_b_f32", 128);
        ADD_PSO(pso_q5_k_v4,                "gemv_q5_k_v4_f32", 128);
        ADD_PSO(pso_q5_k_fast,              "gemv_q5_k_fast_f32", 128);
        ADD_PSO(pso_q5_k_fast_b2,           "gemv_q5_k_fast_b2_f32", 128);
        ADD_PSO(pso_f32_b,                  "gemv_f32_b_f32", 256);
        ADD_PSO(pso_vec_scale,              "vec_scale_f32", 256);
        ADD_PSO(pso_vec_scale_sig_rows,     "vec_scale_sigmoid_rows_f32", 256);
        ADD_PSO(pso_swiglu_scale_sig,       "swiglu_scale_sigmoid_f32", 256);
        ADD_PSO(pso_shexp_gu_q8,            "shexp_gu_swiglu_q8_f32", 256);
        ADD_PSO(pso_shexp_down_q8,          "shexp_down_hc_q8_f32", 256);
        ADD_PSO(pso_shexp_gu_q8_b24,        "shexp_gu_swiglu_q8_b24_f32", 256);
        ADD_PSO(pso_shexp_down_q8_b24,      "shexp_down_hc_q8_b24_f32", 256);
        ADD_PSO(pso_hc_norm,                "hc_norm_f32", 256);
        ADD_PSO(pso_hc_lo_silu,             "hc_lo_silu_f32", 256);
        ADD_PSO(pso_hc_split_lo_silu,       "hc_split_lo_silu_f32", 256);
        ADD_PSO(pso_hc_mix,                 "hc_mix_f32", 256);
        ADD_PSO(pso_hc_combine,             "hc_combine_f32", 256);
        ADD_PSO(pso_hc_combine_add2,        "hc_combine_add2_f32", 256);
        ADD_PSO(pso_ple_gather,             "ple_gather_q8_0_f32", 128);
        ADD_PSO(pso_route_softmax,          "moe_route_softmax_top8_f32", 256);
        ADD_PSO(pso_route_softmax_gemv,     "moe_route_softmax_gemv_f32", 128);
        ADD_PSO(pso_route_softmax_select,   "moe_route_softmax_select_f32", 256);
        ADD_PSO(pso_route_softmax_bf16,     "moe_route_softmax_top8_bf16", 256);
        ADD_PSO(pso_route_softmax_gemv_bf16,"moe_route_softmax_gemv_bf16", 128);
        ADD_PSO(pso_route_softmax_gemv_bf16_shgate, "moe_route_softmax_gemv_bf16_shgate", 128);
        ADD_PSO(pso_moe_route_map_lut,      "moe_route_map_lut_f32", 64);
        ADD_PSO(pso_gdn_conv,               "gdn_conv_silu_f32", 256);
        ADD_PSO(pso_gdn_conv_prefill,       "gdn_conv_silu_prefill_f32", 256);
        ADD_PSO(pso_gdn_decode,             "gdn_decode_f32", 128);
        ADD_PSO(pso_gdn_prefill,            "gdn_prefill_f32", 128);
        ADD_PSO(pso_gdn_prefill_wy,         "gdn_prefill_wy_f32", 128);
        ADD_PSO(pso_qsa_prep,               "qsa_prep_f32", 256);
        ADD_PSO(pso_qsa_attn,               "qsa_attn_f32", 256);
        ADD_PSO(pso_qsa_idx_prep,           "qsa_idx_prep_f32", 256);
        ADD_PSO(pso_qsa_idx_pool,           "qsa_idx_pool_f32", 256);
        ADD_PSO(pso_qsa_idx_score,          "qsa_idx_score_f32", 128);
        ADD_PSO(pso_qsa_idx_topk,           "qsa_idx_topk_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse,        "qsa_attn_sparse_f32", 256);
        ADD_PSO(pso_qsa_prep_q8,            "qsa_prep_q8_f32", 256);
        ADD_PSO(pso_qsa_attn_q8,            "qsa_attn_q8_f32", 256);
        ADD_PSO(pso_qsa_attn_q8_prefill,    "qsa_attn_q8_prefill_f32", 128);
        ADD_PSO(pso_qsa_prep_q4,            "qsa_prep_q4_f32", 256);
        ADD_PSO(pso_qsa_attn_q4,            "qsa_attn_q4_f32", 256);
        ADD_PSO(pso_qsa_attn_q4_shared,     "qsa_attn_q4_shared_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q4_sk1, "qsa_attn_sparse_q4_splitk_p1_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q4_shared_sk1, "qsa_attn_sparse_q4_shared_splitk_p1_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q8,     "qsa_attn_sparse_q8_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q8_sk1, "qsa_attn_sparse_q8_splitk_p1_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q8_sk2, "qsa_attn_sparse_q8_splitk_p2_f32", 256);
        ADD_PSO(pso_qsa_idx_pool_q8,        "qsa_idx_pool_q8_f32", 256);
        ADD_PSO(pso_qsa_idx_score_q8,       "qsa_idx_score_q8_f32", 128);
        ADD_PSO(pso_qsa_idx_score_q8_gmulti,"qsa_idx_score_q8_gmulti_f32", 128);
        ADD_PSO(pso_qsa_idx_topk_pass1,     "qsa_idx_topk_pass1_f32", 256);
        ADD_PSO(pso_qsa_idx_topk_pass2,     "qsa_idx_topk_pass2_f32", 256);
        ADD_PSO(pso_qsa_topk_hsort_chunk,   "qsa_topk_hsort_chunk_f32", 256);
        ADD_PSO(pso_qsa_topk_hsort_final,   "qsa_topk_hsort_final_f32", 256);
        ADD_PSO(pso_qsa_prep_q8_paged,      "qsa_prep_q8_paged_f32", 256);
        ADD_PSO(pso_qsa_kv_translate_paged, "qsa_kv_translate_paged_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q8_paged, "qsa_attn_sparse_q8_paged_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q8_paged_sk1, "qsa_attn_sparse_q8_paged_splitk_p1_f32", 256);
        ADD_PSO(pso_qsa_prep_q4_paged,      "qsa_prep_q4_paged_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q4_paged_sk1, "qsa_attn_sparse_q4_paged_splitk_p1_f32", 256);
        ADD_PSO(pso_qsa_attn_sparse_q4_shared_paged_sk1, "qsa_attn_sparse_q4_shared_paged_splitk_p1_f32", 256);
        ADD_PSO(pso_ple_gate,               "ple_gate_f32", 256);
        ADD_PSO(pso_ple_conv,               "ple_conv_f32", 256);
        ADD_PSO(pso_ple_conv_prefill,       "ple_conv_prefill_f32", 256);
        ADD_PSO(pso_moe_gguf_gu,            "moe_gguf_gate_up_b_f32", 128);
        ADD_PSO(pso_moe_gguf_down,          "moe_gguf_down_b_f32", 128);
        ADD_PSO(pso_moe_gguf_group_pinned,  "moe_gguf_group_pinned_f32", 256);
        ADD_PSO(pso_moe_gguf_grp_gu,        "moe_gguf_grouped_gu_f32", 128);
        ADD_PSO(pso_moe_gguf_grp_down,      "moe_gguf_grouped_down_f32", 128);
        ADD_PSO(pso_vit_attn_mma,           "vit_attn_mma_f32", 128);
        ADD_PSO(pso_gdn_conv_prefill_snap,  "gdn_conv_silu_prefill_snap_f32", 256);
        ADD_PSO(pso_gdn_prefill_snap,       "gdn_prefill_snap_f32", 128);
        ADD_PSO(pso_moe_gguf_gu_notg,       "moe_gguf_gate_up_notg_b_f32", 128);
        ADD_PSO(pso_moe_gguf_down_notg,     "moe_gguf_down_notg_b_f32", 128);
        ADD_PSO(pso_moe_gguf_grp_gu_notg,   "moe_gguf_grouped_gu_notg_f32", 128);
        ADD_PSO(pso_moe_gguf_grp_down_notg, "moe_gguf_grouped_down_notg_f32", 128);
        ADD_PSO(pso_moe_iq_grp_gu_scalar[0],"moe_iq2xxs_grp_gu_f32", 128);
        ADD_PSO(pso_moe_iq_grp_dn_scalar[0],"moe_iq2xxs_grp_dn_f32", 128);
        ADD_PSO(pso_moe_iq_grp_gu_scalar[1],"moe_iq2xs_grp_gu_f32", 128);
        ADD_PSO(pso_moe_iq_grp_dn_scalar[1],"moe_iq2xs_grp_dn_f32", 128);
        ADD_PSO(pso_moe_iq_grp_gu_scalar[2],"moe_iq3xxs_grp_gu_f32", 128);
        ADD_PSO(pso_moe_iq_grp_dn_scalar[2],"moe_iq3xxs_grp_dn_f32", 128);
        ADD_PSO(pso_moe_iq_grp_gu_scalar[3],"moe_iq2s_grp_gu_f32", 128);
        ADD_PSO(pso_moe_iq_grp_dn_scalar[3],"moe_iq2s_grp_dn_f32", 128);
        ADD_PSO(pso_moe_iq_grp_gu_mma[0],   "moe_iq2xxs_grp_gu_mma", 128);
        ADD_PSO(pso_moe_iq_grp_dn_mma[0],   "moe_iq2xxs_grp_dn_mma", 128);
        ADD_PSO(pso_moe_iq_grp_gu_mma[1],   "moe_iq2xs_grp_gu_mma", 128);
        ADD_PSO(pso_moe_iq_grp_dn_mma[1],   "moe_iq2xs_grp_dn_mma", 128);
        ADD_PSO(pso_moe_iq_grp_gu_mma[2],   "moe_iq3xxs_grp_gu_mma", 128);
        ADD_PSO(pso_moe_iq_grp_dn_mma[2],   "moe_iq3xxs_grp_dn_mma", 128);
        ADD_PSO(pso_moe_iq_grp_gu_mma[3],   "moe_iq2s_grp_gu_mma", 128);
        ADD_PSO(pso_moe_iq_grp_dn_mma[3],   "moe_iq2s_grp_dn_mma", 128);
        ADD_PSO(pso_moe_gguf_reduce,        "moe_gguf_reduce_f32", 256);
        ADD_PSO(pso_moe_iq_gu[0],           "moe_iq2xxs_gu_f32", 128);
        ADD_PSO(pso_moe_iq_dn[0],           "moe_iq2xxs_dn_f32", 128);
        ADD_PSO(pso_moe_iq_gu[1],           "moe_iq2xs_gu_f32", 128);
        ADD_PSO(pso_moe_iq_dn[1],           "moe_iq2xs_dn_f32", 128);
        ADD_PSO(pso_moe_iq_gu[2],           "moe_iq3xxs_gu_f32", 128);
        ADD_PSO(pso_moe_iq_dn[2],           "moe_iq3xxs_dn_f32", 128);
        ADD_PSO(pso_moe_iq_gu[3],           "moe_iq2s_gu_f32", 128);
        ADD_PSO(pso_moe_iq_dn[3],           "moe_iq2s_dn_f32", 128);
        ADD_PSO(pso_post_conv_par,          "post_conv_par_f32", 256);
        ADD_PSO(pso_post_conv_ring_write,   "post_conv_ring_write_f32", 256);
        ADD_PSO(pso_attn_prep_par,          "attn_prepare_par_f32", 256);
        ADD_PSO(pso_attn_prep_q8_par,       "attn_prepare_q8_par_f32", 256);
        ADD_PSO(pso_attn_prep_q4_par,       "attn_prepare_q4_par_f32", 256);
        ADD_PSO(pso_attn_ring_write,        "attn_ring_write_f32", 256);
        ADD_PSO(pso_dexter_vit_add_pos,     "dexter_vit_add_pos_f32", 256);
        ADD_PSO(pso_dexter_vit_ln,          "dexter_vit_layernorm_f32", 256);
        ADD_PSO(pso_dexter_add_bias,        "dexter_add_bias_f32", 256);
        ADD_PSO(pso_dexter_gelu,            "dexter_gelu_f32", 256);
        ADD_PSO(pso_dexter_vit_qkv_rope,    "dexter_vit_qkv_rope_f32", 256);
        ADD_PSO(pso_dexter_vit_qkv_rope_h,  "dexter_vit_qkv_rope_f16", 256);
        ADD_PSO(pso_dexter_qk_mrope,        "dexter_qk_mrope_f32", 256);
        ADD_PSO(pso_dexter_gdn_conv_silu,   "dexter_gdn_conv_silu_f32", 256);
        ADD_PSO(pso_dexter_zero,            "dexter_zero_f32", 256);
        ADD_PSO(pso_dexter_mul,             "dexter_mul_f32", 256);
        ADD_PSO(pso_dexter_ptr_queries,     "dexter_pointer_queries_f32", 256);
        ADD_PSO(pso_dexter_ptr_scores,      "dexter_pointer_scores_f32", 256);
        ADD_PSO(pso_dexter_gemv_f16_b,      "dexter_gemv_f16_b_f32", 256);
        ADD_PSO(pso_dexter_gemm_f16_mma,    "dexter_gemm_f16_mma_f32", 128);
        ADD_PSO(pso_dexter_vit_attn_tiled,  "dexter_vit_attn_fast_f16", 128);
        ADD_PSO(pso_dexter_qsa_attn_tiled,  "dexter_qsa_attn_tiled_f32", 128);
        ADD_PSO(pso_dexter_ptr_prep_keys,   "dexter_pointer_prep_keys_f32", 256);
        ADD_PSO(pso_dexter_ptr_lse,         "dexter_pointer_lse_f32", 256);
        ADD_PSO(pso_dexter_swiglu_split,    "dexter_swiglu_split_f32", 256);
        ADD_PSO(pso_dexter_gdn_prefill_wy,  "dexter_gdn_prefill_wy_f32", 128);
        ADD_PSO(pso_dexter_gdn_prefill_sram,"dexter_gdn_prefill_sram_f32", 128);
        ADD_PSO(pso_dexter_gdn_norm_silu,   "dexter_gdn_norm_silu_f32", 32);
        ADD_PSO(pso_dexter_gemv_f16_h_b,    "dexter_gemv_f16_h_b_f32", 256);
        ADD_PSO(pso_dexter_gemm_f16_h_mma,  "dexter_gemm_f16_h_mma_f32", 128);
        ADD_PSO(pso_dexter_gemm_f16_h_mma_b32, "dexter_gemm_f16_h_mma_b32", 128);
        ADD_PSO(pso_dexter_vit_ln_h,        "dexter_vit_layernorm_f16out", 256);
        ADD_PSO(pso_dexter_rmsnorm_h,       "dexter_rmsnorm_f16out", 256);
        ADD_PSO(pso_dexter_swiglu_split_h,  "dexter_swiglu_split_f16out", 256);
        ADD_PSO(pso_dexter_gdn_norm_silu_h, "dexter_gdn_norm_silu_f16out", 32);
        ADD_PSO(pso_dexter_gdn_wy_prep,     "dexter_gdn_wy_prep_f32", 128);
        ADD_PSO(pso_dexter_gdn_state_scan,  "dexter_gdn_state_scan_f32", 128);
        ADD_PSO(pso_dexter_qk_mrope_h,      "dexter_qk_mrope_f16", 256);
        ADD_PSO(pso_dexter_qsa_attn_fast,   "dexter_qsa_attn_fast_f16", 128);
        ADD_PSO(pso_dexter_mps_epilogue,    "dexter_mps_epilogue_inplace", 256);
        #undef ADD_PSO

        // Compute content hash of MSL source + GPU name for opt-in MTLBinaryArchive caching (INKLING_PSO_CACHE=1)
        const char* cache_env = getenv("INKLING_PSO_CACHE");
        BOOL use_cache = (cache_env && atoi(cache_env) != 0);
        char cache_path[256] = {0};
        id<MTLBinaryArchive> archive = nil;
        double t_arch_open_ms = 0.0;
        if (use_cache) {
            const char* dev_name = [[dev name] UTF8String];
            uint64_t h = 14695981039346656037ULL;
            h = fnv1a_64_update(h, metal_source_utf8, source_len);
            if (dev_name) h = fnv1a_64_update(h, dev_name, strlen(dev_name));
            snprintf(cache_path, sizeof(cache_path), "/tmp/inkling_pso_%016llx.binarchive", (unsigned long long)h);
            if (access(cache_path, R_OK) == 0) {
                double ta0 = now_ms();
                MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                bdesc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path]];
                NSError* aerr = nil;
                archive = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
                t_arch_open_ms = now_ms() - ta0;
            }
        }

        double t_pso0 = now_ms();
        PsoSpec* specs_ptr = pso_specs;
        if (archive) {
            // Cache hit: sequential lookup from binary archive is ~0.9 ms for all ~250 PSOs
            for (size_t i = 0; i < n_pso; i++) {
                NSString* kname = [NSString stringWithUTF8String:specs_ptr[i].name];
                *(specs_ptr[i].slot) = build_pso_cached(dev, lib, archive, kname, specs_ptr[i].max_tg);
            }
        } else {
            // Cache miss: compile all PSOs in parallel across all CPU cores
            dispatch_apply(n_pso, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                @autoreleasepool {
                    NSString* kname = [NSString stringWithUTF8String:specs_ptr[i].name];
                    *(specs_ptr[i].slot) = build_pso_cached(dev, lib, nil, kname, specs_ptr[i].max_tg);
                }
            });
            // Persist MTLBinaryArchive atomically so subsequent runs hit cache (~16 ms)
            if (use_cache && cache_path[0] != '\0') {
                PsoSaveItem* items = (PsoSaveItem*)malloc(n_pso * sizeof(PsoSaveItem));
                if (items) {
                    for (size_t i = 0; i < n_pso; i++) {
                        items[i].name = specs_ptr[i].name;
                        items[i].max_tg = specs_ptr[i].max_tg;
                    }
                    NSString* finalPath = [NSString stringWithUTF8String:cache_path];
                    NSString* tmpPath = [NSString stringWithFormat:@"%s.tmp.%d", cache_path, (int)getpid()];
                    size_t save_count = n_pso;
                    void (^saveBlock)(void) = ^{
                        @autoreleasepool {
                            MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                            NSError* berr = nil;
                            id<MTLBinaryArchive> outArch = [dev newBinaryArchiveWithDescriptor:bdesc error:&berr];
                            if (outArch) {
                                for (size_t i = 0; i < save_count; i++) {
                                    NSString* kname = [NSString stringWithUTF8String:items[i].name];
                                    id<MTLFunction> fn = [lib newFunctionWithName:kname];
                                    if (!fn) continue;
                                    MTLComputePipelineDescriptor* d = [[MTLComputePipelineDescriptor alloc] init];
                                    d.computeFunction = fn;
                                    d.maxTotalThreadsPerThreadgroup = items[i].max_tg;
                                    [outArch addComputePipelineFunctionsWithDescriptor:d error:&berr];
                                }
                                NSURL* tmpURL = [NSURL fileURLWithPath:tmpPath];
                                if ([outArch serializeToURL:tmpURL error:&berr]) {
                                    rename([tmpPath UTF8String], [finalPath UTF8String]);
                                } else {
                                    unlink([tmpPath UTF8String]);
                                }
                            }
                            free(items);
                        }
                    };
                    const char* sync_env = getenv("INKLING_PSO_CACHE_SYNC");
                    if (sync_env && atoi(sync_env) != 0) {
                        saveBlock();
                    } else {
                        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), saveBlock);
                    }
                }
            }
        }
        double t_pso_ms = now_ms() - t_pso0;
        if (getenv("INKLING_PROFILE_INIT")) {
            fprintf(stderr, "[metal_compute] init: lib=%.2f ms, archive_open=%.2f ms (%s), pso(%zu)=%.2f ms, total=%.2f ms\n",
                    t_lib_ms, t_arch_open_ms, archive ? "HIT" : "MISS", n_pso, t_pso_ms, now_ms() - t_init_start);
        }

        if (!mc->pso_q8_0 || !mc->pso_bf16 || !mc->pso_rmsnorm || !mc->pso_swiglu ||
            !mc->pso_attnres || !mc->pso_attnres_dual || !mc->pso_attnres_mix_rmsnorm ||
            !mc->pso_ctrl_fused_single_b || !mc->pso_ctrl_fused_single_qkv_b ||
            !mc->pso_post_conv || !mc->pso_attn_prep || !mc->pso_attn_dec ||
            !mc->pso_attn_prep_q8 || !mc->pso_attn_dec_q8 || !mc->pso_attn_prep_k4v2 || !mc->pso_attn_dec_k4v2 ||
            !mc->pso_moe_route || !mc->pso_majorana_moe_in || !mc->pso_majorana_moe_mid || !mc->pso_majorana_moe_out ||
            !mc->pso_majorana_vq4d_gu || !mc->pso_majorana_vq4d_dn ||
            !mc->pso_majorana_vq4d9b_gu || !mc->pso_majorana_vq4d9b_dn ||
            !mc->pso_majorana_vq4d10b_gu || !mc->pso_majorana_vq4d10b_dn ||
            !mc->pso_majorana_vq8du8_gu || !mc->pso_majorana_vq8du8_dn ||
            !mc->pso_majorana_vq8d11b_gu || !mc->pso_majorana_vq8d11b_dn ||
            !mc->pso_majorana_vq4d12b_gu || !mc->pso_majorana_vq4d12b_dn ||
            !mc->pso_mlx_q4_g64 || !mc->pso_mlx_q4_g64_b || !mc->pso_mlx_q4_g64_mma ||
            !mc->pso_argmax_conf || !mc->router_scratch || !mc->argmax_scratch || !mc->attn_splitk_scratch) {
            mc_destroy(mc);
            return NULL;
        }

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->device_name, [[dev name] UTF8String], sizeof(out_info->device_name) - 1);
            out_info->wired_max_bytes = device_working_set_bytes(dev);
            out_info->wired_allocated_bytes = mc->wired_allocated_bytes;
            out_info->max_threads_nvfp4 = (uint32_t)mc->pso_nvfp4.maxTotalThreadsPerThreadgroup;
            out_info->max_threads_q8_0  = (uint32_t)mc->pso_q8_0.maxTotalThreadsPerThreadgroup;
            out_info->max_threads_bf16  = (uint32_t)mc->pso_bf16.maxTotalThreadsPerThreadgroup;
        }
        return mc;
    }
}

void mc_destroy(MetalCompute* mc) {
    if (!mc) return;
    @autoreleasepool {
        // Free all tracked MetalBuf allocations (zero wired-memory leaks on deinit/error!)
        while (mc->buf_head) {
            mc_free_buf(mc, mc->buf_head);
        }
        if (@available(macOS 15.0, *)) {
            if (mc->residency) {
                [mc->residency endResidency];
                [mc->queue removeResidencySet:mc->residency];
                mc->residency = nil;
            }
        }
        mc->pso_nvfp4 = nil;
        mc->pso_q8_0 = nil;
        mc->pso_q8_0_narrow = nil;
        mc->pso_hc_down_q8 = nil;
        mc->pso_hc_up_mix_q8 = nil;
        mc->pso_hc_up_mix_q6 = nil;
        mc->pso_bf16 = nil;
        mc->pso_rmsnorm = nil;
        mc->pso_residual_rmsnorm = nil;
        mc->pso_swiglu = nil;
        mc->pso_hc_norm = nil;
        mc->pso_hc_lo_silu = nil;
        mc->pso_hc_split_lo_silu = nil;
        mc->pso_hc_mix = nil;
        mc->pso_hc_combine = nil;
        mc->pso_ple_gather = nil;
        mc->pso_route_softmax = nil;
        mc->pso_route_softmax_gemv = nil;
        mc->pso_route_softmax_select = nil;
        mc->pso_route_softmax_bf16 = nil;
        mc->pso_route_softmax_gemv_bf16 = nil;
        mc->pso_route_softmax_gemv_bf16_shgate = nil;
        mc->pso_moe_route_map_lut = nil;
        mc->pso_gdn_conv = nil;
        mc->pso_gdn_conv_prefill = nil;
        mc->pso_gdn_decode = nil;
        mc->pso_gdn_prefill = nil;
        mc->pso_gdn_prefill_wy = nil;
        mc->pso_q5_k_v4 = nil;
        mc->pso_q5_k_fast = nil;
        mc->pso_q5_k_fast_b2 = nil;
        mc->pso_q4_k_fast_b24 = nil;
        mc->pso_q6_k_v4 = nil;
        mc->pso_q6_k_fast = nil;
        mc->pso_q6_k_fast_b24 = nil;
        mc->pso_qsa_prep = nil;
        mc->pso_qsa_attn = nil;
        mc->pso_qsa_idx_prep = nil;
        mc->pso_qsa_idx_pool = nil;
        mc->pso_qsa_idx_score = nil;
        mc->pso_qsa_idx_topk = nil;
        mc->pso_qsa_attn_sparse = nil;
        mc->pso_qsa_prep_q8 = nil;
        mc->pso_qsa_attn_q8 = nil;
        mc->pso_qsa_attn_q8_prefill = nil;
        mc->pso_qsa_prep_q4 = nil;
        mc->pso_qsa_attn_q4 = nil;
        mc->pso_qsa_attn_q4_shared = nil;
        mc->pso_qsa_attn_sparse_q4_sk1 = nil;
        mc->pso_qsa_attn_sparse_q4_shared_sk1 = nil;
        mc->pso_qsa_attn_sparse_q8 = nil;
        mc->pso_qsa_attn_sparse_q8_sk1 = nil;
        mc->pso_qsa_attn_sparse_q8_sk2 = nil;
        mc->pso_qsa_idx_pool_q8 = nil;
        mc->pso_qsa_idx_score_q8 = nil;
        mc->pso_qsa_idx_score_q8_gmulti = nil;
        mc->pso_qsa_idx_topk_pass1 = nil;
        mc->pso_qsa_idx_topk_pass2 = nil;
        mc->pso_qsa_topk_hsort_chunk = nil;
        mc->pso_qsa_topk_hsort_final = nil;
        mc->pso_qsa_prep_q8_paged = nil;
        mc->pso_qsa_kv_translate_paged = nil;
        mc->pso_qsa_attn_sparse_q8_paged = nil;
        mc->pso_qsa_attn_sparse_q8_paged_sk1 = nil;
        mc->pso_qsa_prep_q4_paged = nil;
        mc->pso_qsa_attn_sparse_q4_paged_sk1 = nil;
        mc->pso_qsa_attn_sparse_q4_shared_paged_sk1 = nil;
        mc->pso_ple_gate = nil;
        mc->pso_ple_conv = nil;
        mc->pso_ple_conv_prefill = nil;
        mc->pso_attnres = nil;
        mc->pso_ctrl_norm = nil;
        mc->pso_ctrl_blend = nil;
        mc->pso_post_conv = nil;
        mc->pso_attn_prep = nil;
        mc->pso_attn_dec = nil;
        mc->pso_moe_route = nil;
        mc->pso_moe_route_gemv = nil;
        mc->pso_moe_route_select = nil;
        mc->pso_moe_nvfp4_gu = nil;
        mc->pso_moe_nvfp4_down = nil;
        mc->pso_moe_q8_0_gu = nil;
        mc->pso_moe_q8_0_down = nil;
        mc->pso_moe_mlx_q3_gu_fp16 = nil;
        mc->pso_moe_mlx_q3_down_fp16 = nil;
        mc->pso_moe_mlx_q2_gu_fp16 = nil;
        mc->pso_moe_mlx_q2_down_fp16 = nil;
        mc->pso_moe_mlx_q2_aosoa_gu_fp16 = nil;
        mc->pso_logit_softcap = nil;
        mc->pso_ds_mix = nil;
        mc->pso_ds_rope = nil;
        mc->pso_ds_attn = nil;
        mc->pso_ds_markov = nil;
        mc->pso_ds_markov_fb = nil;
        mc->pso_vec_add = nil;
        mc->pso_ablate_2dir = nil;
        mc->pso_majorana_fwht = nil;
        mc->pso_majorana_v4 = nil;
        mc->pso_majorana_v1 = nil;
        mc->pso_majorana_moe_in = nil;
        mc->pso_majorana_moe_gemv = nil;
        mc->pso_majorana_moe_gemv_gu = nil;
        mc->pso_majorana_repack_vq4d = nil;
        mc->pso_majorana_vq4d_gu = nil;
        mc->pso_majorana_vq4d_dn = nil;
        mc->pso_majorana_vq4d_grp = nil;
        mc->pso_majorana_vq4d9b_gu = nil;
        mc->pso_majorana_vq4d9b_dn = nil;
        mc->pso_majorana_vq4d10b_gu = nil;
        mc->pso_majorana_vq4d10b_dn = nil;
        mc->pso_majorana_vq8du8_gu = nil;
        mc->pso_majorana_vq8du8_dn = nil;
        mc->pso_majorana_vq8d11b_gu = nil;
        mc->pso_majorana_vq8d11b_dn = nil;
        mc->pso_majorana_vq4d12b_gu = nil;
        mc->pso_majorana_vq4d12b_dn = nil;
        mc->pso_majorana_moe_gemv_fp16 = nil;
        mc->pso_majorana_moe_gemm_grp = nil;
        mc->pso_majorana_moe_gemm_grp_mma = nil;
        mc->pso_majorana_moe_mid = nil;
        mc->pso_majorana_moe_out = nil;
        mc->pso_copy_f32 = nil;
        mc->pso_loopcd = nil;
        mc->pso_q8_0_b = nil;
        mc->pso_q8_0_mma = nil;
        mc->pso_bf16_mma = nil;
        mc->pso_moe_group = nil;
        mc->pso_moe_nvfp4_grp_gu = nil;
        mc->pso_moe_nvfp4_grp_down = nil;
        mc->pso_moe_q8_0_grp_gu = nil;
        mc->pso_moe_q8_0_grp_down = nil;
        mc->pso_moe_reduce = nil;
        mc->pso_ctrl_norm_b = nil;
        mc->pso_ctrl_blend_b = nil;
        mc->pso_ctrl_fused_down_b = nil;
        mc->pso_ctrl_fused_blend_norm_b = nil;
        mc->pso_ctrl_fused_single_b = nil;
        mc->pso_ctrl_fused_single_qkv_b = nil;
        mc->pso_ctrl_down_par = nil;
        mc->pso_ctrl_blend_par = nil;
        mc->pso_ctrl_norm_par = nil;
        mc->pso_attnres_mix_rmsnorm = nil;
        mc->pso_mlx_q3_g64 = nil;
        mc->pso_mlx_q6_g64 = nil;
        mc->pso_mlx_q6_g64_b = nil;
        mc->pso_mlx_q8_g64 = nil;
        mc->pso_mlx_q8_g64_b = nil;
        mc->pso_mlx_q8_g64_mma = nil;
        mc->pso_mlx_q4_g64 = nil;
        mc->pso_mlx_q4_g64_b = nil;
        mc->pso_mlx_q4_g64_mma = nil;
        mc->pso_qwen3_qk_rope = nil;
        mc->pso_qwen3_attn = nil;
        mc->pso_mlx_q8_g64_fused_proj = nil;
        mc->pso_mlx_q8_g64_fused_proj_b = nil;
        mc->pso_moe_mlx_q3_gu = nil;
        mc->pso_moe_mlx_q3_down = nil;
        mc->pso_moe_mlx_q3_grp_gu = nil;
        mc->pso_moe_mlx_q3_grp_down = nil;
        mc->pso_moe_mlx_q3_grp_gu_mma = nil;
        mc->pso_moe_mlx_q3_grp_down_mma = nil;
        mc->pso_moe_mlx_q2_gu = nil;
        mc->pso_moe_mlx_q2_gu_lora = nil;
        mc->pso_moe_lora_w2_a_reduce = nil;
        mc->pso_moe_mlx_q2_grp_gu = nil;
        mc->pso_moe_mlx_q2_grp_gu_mma = nil;
        mc->pso_moe_mlx_q2_down = nil;
        mc->pso_moe_mlx_q2_grp_down = nil;
        mc->pso_moe_mlx_q2_grp_down_mma = nil;
        mc->pso_attnres_dual = nil;
        mc->pso_vit_ln = nil;
        mc->pso_vit_add_bias = nil;
        mc->pso_vit_rope2d = nil;
        mc->pso_vit_attn = nil;
        mc->pso_vit_gelu = nil;
        mc->pso_vit_ls_resid = nil;
        mc->pso_bf16_add = nil;
        mc->pso_attn_prep_q8 = nil;
        mc->pso_attn_dec_q8 = nil;
        mc->pso_attn_prefill_q8 = nil;
        mc->pso_attn_prefill_f16 = nil;
        mc->pso_attn_splitk_f16_p1 = nil;
        mc->pso_attn_splitk_q8_p1 = nil;
        mc->pso_attn_splitk_reduce = nil;
        mc->pso_attn_prep_q4 = nil;
        mc->pso_attn_dec_q4 = nil;
        mc->pso_attn_prep_k4v2 = nil;
        mc->pso_attn_dec_k4v2 = nil;
        mc->pso_post_conv_tree = nil;
        mc->pso_attn_prep_q8_tree = nil;
        mc->pso_attn_dec_q8_tree = nil;
        mc->pso_attn_prefill_q4 = nil;
        mc->pso_attn_splitk_q4_p1 = nil;
        mc->pso_argmax_conf = nil;
        mc->pso_argmax_pass1 = nil;
        mc->pso_argmax_pass2 = nil;
        mc->pso_min_p_mask = nil;
        mc->router_scratch = nil;
        mc->argmax_scratch = nil;
        mc->attn_splitk_scratch = nil;
        mc->pso_post_conv_par = nil;
        mc->pso_post_conv_ring_write = nil;
        mc->pso_attn_prep_par = nil;
        mc->pso_attn_prep_q8_par = nil;
        mc->pso_attn_prep_q4_par = nil;
        mc->pso_attn_ring_write = nil;
        mc->pso_vec_scale_sig_rows = nil;
        mc->pso_swiglu_scale_sig = nil;
        mc->pso_shexp_gu_q8 = nil;
        mc->pso_shexp_down_q8 = nil;
        mc->pso_shexp_gu_q8_b24 = nil;
        mc->pso_shexp_down_q8_b24 = nil;
        mc->pso_hc_combine_add2 = nil;
        mc->pso_q4_k_mma = nil;
        mc->pso_q6_k_mma = nil;
        mc->pso_moe_gguf_group_pinned = nil;
        mc->pso_moe_gguf_grp_gu = nil;
        mc->pso_moe_gguf_grp_down = nil;
        for (int i = 0; i < 4; i++) { mc->pso_moe_iq_grp_gu_mma[i] = nil; mc->pso_moe_iq_grp_dn_mma[i] = nil; }
        mc->pso_moe_gguf_reduce = nil;
        for (int i = 0; i < 4; i++) { mc->pso_moe_iq_gu[i] = nil; mc->pso_moe_iq_dn[i] = nil; }
        mc->pso_dexter_vit_add_pos = nil;
        mc->pso_dexter_vit_ln = nil;
        mc->pso_dexter_add_bias = nil;
        mc->pso_dexter_gelu = nil;
        mc->pso_dexter_vit_qkv_rope = nil;
        mc->pso_dexter_vit_qkv_rope_h = nil;
        mc->pso_dexter_qk_mrope = nil;
        mc->pso_dexter_gdn_conv_silu = nil;
        mc->pso_dexter_zero = nil;
        mc->pso_dexter_mul = nil;
        mc->pso_dexter_ptr_queries = nil;
        mc->pso_dexter_ptr_scores = nil;
        mc->pso_dexter_gemv_f16_b = nil;
        mc->pso_dexter_gemm_f16_mma = nil;
        mc->pso_dexter_vit_attn_tiled = nil;
        mc->pso_dexter_qsa_attn_tiled = nil;
        mc->pso_dexter_ptr_prep_keys = nil;
        mc->pso_dexter_ptr_lse = nil;
        mc->pso_dexter_swiglu_split = nil;
        mc->pso_dexter_gdn_prefill_wy = nil;
        mc->pso_dexter_gdn_prefill_sram = nil;
        mc->pso_dexter_gdn_norm_silu = nil;
        mc->pso_dexter_gemv_f16_h_b = nil;
        mc->pso_dexter_gemm_f16_h_mma = nil;
        mc->pso_dexter_gemm_f16_h_mma_b32 = nil;
        mc->pso_dexter_vit_ln_h = nil;
        mc->pso_dexter_rmsnorm_h = nil;
        mc->pso_dexter_swiglu_split_h = nil;
        mc->pso_dexter_gdn_norm_silu_h = nil;
        mc->pso_dexter_gdn_wy_prep = nil;
        mc->pso_dexter_gdn_state_scan = nil;
        mc->pso_dexter_qk_mrope_h = nil;
        mc->pso_dexter_qsa_attn_fast = nil;
        mc->pso_dexter_mps_epilogue = nil;
        for (uint32_t i = 0; i < DEXTER_MPS_CACHE_CAP; ++i) {
            mc->mps_cache[i].op = nil;
        }
        mc->mps_cache_count = 0;
        mc->mps_cache_next = 0;
        if (mc->cached_cmd) {
            free(mc->cached_cmd);
            mc->cached_cmd = NULL;
        }
        mc->lib = nil;
        mc->queue = nil;
        mc->device = nil;
        free(mc);
    }
}

MetalBuf* mc_alloc_buf(MetalCompute* mc, size_t bytes, const char* tag) {
    if (!mc || bytes == 0) return NULL;
    if (mc->wired_allocated_bytes + bytes > mc->max_budget_bytes) {
        fprintf(stderr, "[metal_compute] BUDGET EXCEEDED on '%s': requested=%zu, current=%llu, max=%llu\n",
                tag ? tag : "?", bytes,
                (unsigned long long)mc->wired_allocated_bytes,
                (unsigned long long)mc->max_budget_bytes);
        return NULL;
    }
    @autoreleasepool {
        id<MTLBuffer> b = [mc->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        MetalBuf* mb = (MetalBuf*)calloc(1, sizeof(MetalBuf));
        mb->buf = b;
        mb->ptr = [b contents];
        mb->bytes = bytes;
        mb->prev = NULL;
        mb->next = mc->buf_head;
        if (mc->buf_head) mc->buf_head->prev = mb;
        mc->buf_head = mb;
        mc->wired_allocated_bytes += bytes;
        if (@available(macOS 15.0, *)) {
            if (mc->residency) {
                [mc->residency addAllocation:b];
                mc->residency_dirty = YES;
            }
        }
        return mb;
    }
}

void mc_free_buf(MetalCompute* mc, MetalBuf* buf) {
    if (!buf) return;
    @autoreleasepool {
        if (mc) {
            if (buf->prev) buf->prev->next = buf->next;
            else if (mc->buf_head == buf) mc->buf_head = buf->next;
            if (buf->next) buf->next->prev = buf->prev;
            if (mc->wired_allocated_bytes >= buf->bytes) {
                mc->wired_allocated_bytes -= buf->bytes;
            }
            if (@available(macOS 15.0, *)) {
                if (mc->residency && buf->buf) {
                    [mc->residency removeAllocation:buf->buf];
                    mc->residency_dirty = YES;
                }
            }
        }
        buf->ptr = NULL;
        buf->buf = nil;
        free(buf);
    }
}

void* mc_buf_ptr(MetalBuf* buf) {
    return buf ? buf->ptr : NULL;
}

size_t mc_buf_len(MetalBuf* buf) {
    return buf ? buf->bytes : 0;
}

uint64_t mc_wired_allocated(MetalCompute* mc) {
    return mc ? mc->wired_allocated_bytes : 0;
}

typedef struct { uint32_t M; uint32_t K; float outer_scale; } GemvNvfp4Params;
typedef struct { uint32_t M; uint32_t K; } GemvParams;
typedef struct { uint32_t N; float eps; uint32_t has_weight; uint32_t in_stride; } RmsNormParams;
typedef struct { uint32_t N; float gate_softcap; float up_softcap; } SwiGluParams;

double mc_run_gemv_nvfp4(MetalCompute* mc, MetalBuf* W, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, float outer_scale, uint32_t iters) {
    @autoreleasepool {
        GemvNvfp4Params p = { M, K, outer_scale };
        const NSUInteger simds_per_tg = 8; // 256 threads per threadgroup
        const NSUInteger tg_threads = simds_per_tg * 32;
        const NSUInteger grid_tgs = (M + simds_per_tg - 1) / simds_per_tg;

        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_nvfp4];
        [enc setBuffer:W->buf offset:0 atIndex:0];
        [enc setBuffer:x->buf offset:0 atIndex:1];
        [enc setBuffer:y->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc dispatchThreadgroups:MTLSizeMake(grid_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = now_ms() - t0;
        return dt / (double)(iters > 0 ? iters : 1);
    }
}

double mc_run_gemv_q8_0(MetalCompute* mc, MetalBuf* W, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t iters) {
    @autoreleasepool {
        GemvParams p = { M, K };
        const NSUInteger simds_per_tg = 8;
        const NSUInteger tg_threads = simds_per_tg * 32;
        const NSUInteger grid_tgs = (M + simds_per_tg - 1) / simds_per_tg;

        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_q8_0];
        [enc setBuffer:W->buf offset:0 atIndex:0];
        [enc setBuffer:x->buf offset:0 atIndex:1];
        [enc setBuffer:y->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc dispatchThreadgroups:MTLSizeMake(grid_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = now_ms() - t0;
        return dt / (double)(iters > 0 ? iters : 1);
    }
}

double mc_run_gemv_bf16(MetalCompute* mc, MetalBuf* W, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t iters) {
    @autoreleasepool {
        GemvParams p = { M, K };
        const NSUInteger simds_per_tg = 8;
        const NSUInteger tg_threads = simds_per_tg * 32;
        const NSUInteger grid_tgs = (M + simds_per_tg - 1) / simds_per_tg;

        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_bf16];
        [enc setBuffer:W->buf offset:0 atIndex:0];
        [enc setBuffer:x->buf offset:0 atIndex:1];
        [enc setBuffer:y->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc dispatchThreadgroups:MTLSizeMake(grid_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = now_ms() - t0;
        return dt / (double)(iters > 0 ? iters : 1);
    }
}

double mc_run_rmsnorm(MetalCompute* mc, MetalBuf* x, MetalBuf* weight, MetalBuf* out, uint32_t N, float eps, uint32_t has_weight) {
    @autoreleasepool {
        RmsNormParams p = { N, eps, has_weight, N };
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_rmsnorm];
        [enc setBuffer:x->buf offset:0 atIndex:0];
        [enc setBuffer:(weight ? weight->buf : x->buf) offset:0 atIndex:1];
        [enc setBuffer:out->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_swiglu_softcap(MetalCompute* mc, MetalBuf* gate, MetalBuf* up, MetalBuf* out, uint32_t N, float gate_cap, float up_cap) {
    @autoreleasepool {
        SwiGluParams p = { N, gate_cap, up_cap };
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_swiglu];
        [enc setBuffer:gate->buf offset:0 atIndex:0];
        [enc setBuffer:up->buf offset:0 atIndex:1];
        [enc setBuffer:out->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tg = 256;
        const NSUInteger grid = (N + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

typedef struct {
    uint32_t D;
    uint32_t n_states;
    uint32_t n_q;
    float eps;
    uint32_t state_offsets[8];
} AttnResParams;

typedef struct {
    uint32_t D;
    uint32_t pos;
    uint32_t has_resid;
    uint32_t B;
} PostConvParams;

typedef struct {
    uint32_t pos;
    uint32_t cap;
    uint32_t full;
    float qk_clip;
    float rel_clip;
    float log_floor;
    float log_alpha;
    float eps;
    uint32_t B;
} AttnPrepParams;

typedef struct {
    uint32_t pos;
    uint32_t cap;
    uint32_t window;
} AttnDecodeParams;

typedef struct {
    uint32_t pos;
    uint32_t cap;
    uint32_t window;
    uint32_t B;
} AttnPrefillParams;

typedef struct {
    uint32_t K;
    uint32_t top_k;
    float scale;
} RouterParams;

typedef struct {
    uint32_t D;
    uint32_t N_ff;
    uint32_t top_k;
    float gate_cap;
    float up_cap;
    uint64_t blob_bytes;
} MoeFusedParams;

double mc_run_attnres_mix(MetalCompute* mc, MetalBuf* state_pool, MetalBuf* queries, MetalBuf* out,
                          uint32_t D, uint32_t n_states, uint32_t n_q, float eps, const uint32_t* state_offsets) {
    @autoreleasepool {
        AttnResParams p = {0};
        p.D = D; p.n_states = n_states; p.n_q = n_q; p.eps = eps;
        for (uint32_t i = 0; i < n_states && i < 8; ++i) p.state_offsets[i] = state_offsets[i];
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_attnres];
        [enc setBuffer:state_pool->buf offset:0 atIndex:0];
        [enc setBuffer:queries->buf offset:0 atIndex:1];
        [enc setBuffer:out->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_ctrl_pair_norm(MetalCompute* mc, MetalBuf* dest, MetalBuf* msg, MetalBuf* pair, uint32_t D) {
    @autoreleasepool {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_ctrl_norm];
        [enc setBuffer:dest->buf offset:0 atIndex:0];
        [enc setBuffer:msg->buf offset:0 atIndex:1];
        [enc setBuffer:pair->buf offset:0 atIndex:2];
        [enc setBytes:&D length:sizeof(D) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_ctrl_blend(MetalCompute* mc, MetalBuf* dest, MetalBuf* msg, MetalBuf* gain, MetalBuf* forget, MetalBuf* out, uint32_t D) {
    @autoreleasepool {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_ctrl_blend];
        [enc setBuffer:dest->buf offset:0 atIndex:0];
        [enc setBuffer:msg->buf offset:0 atIndex:1];
        [enc setBuffer:gain->buf offset:0 atIndex:2];
        [enc setBuffer:forget->buf offset:0 atIndex:3];
        [enc setBuffer:out->buf offset:0 atIndex:4];
        [enc setBytes:&D length:sizeof(D) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_post_conv(MetalCompute* mc, MetalBuf* x, MetalBuf* taps, MetalBuf* ring, MetalBuf* resid, MetalBuf* out,
                        uint32_t D, uint32_t pos, uint32_t has_resid) {
    @autoreleasepool {
        PostConvParams p = { D, pos, has_resid, 1 };
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_post_conv];
        [enc setBuffer:x->buf offset:0 atIndex:0];
        [enc setBuffer:taps->buf offset:0 atIndex:1];
        [enc setBuffer:ring->buf offset:0 atIndex:2];
        [enc setBuffer:(resid ? resid->buf : x->buf) offset:0 atIndex:3];
        [enc setBuffer:out->buf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_attn_prepare(MetalCompute* mc,
                           MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                           MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                           MetalBuf* q_scale, MetalBuf* r_scale,
                           MetalBuf* k_ring, MetalBuf* v_ring,
                           MetalBuf* k_cache, MetalBuf* v_cache,
                           MetalBuf* q_out, MetalBuf* r_out,
                           uint32_t pos, uint32_t cap, uint32_t full,
                           float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps) {
    @autoreleasepool {
        AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, 1 };
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_attn_prep];
        [enc setBuffer:yq->buf offset:0 atIndex:0];
        [enc setBuffer:yk->buf offset:0 atIndex:1];
        [enc setBuffer:yv->buf offset:0 atIndex:2];
        [enc setBuffer:yr->buf offset:0 atIndex:3];
        [enc setBuffer:k_taps->buf offset:0 atIndex:4];
        [enc setBuffer:v_taps->buf offset:0 atIndex:5];
        [enc setBuffer:(k_dt ? k_dt->buf : k_taps->buf) offset:0 atIndex:6];
        [enc setBuffer:(v_dt ? v_dt->buf : v_taps->buf) offset:0 atIndex:7];
        [enc setBuffer:q_scale->buf offset:0 atIndex:8];
        [enc setBuffer:r_scale->buf offset:0 atIndex:9];
        [enc setBuffer:k_ring->buf offset:0 atIndex:10];
        [enc setBuffer:v_ring->buf offset:0 atIndex:11];
        [enc setBuffer:k_cache->buf offset:0 atIndex:12];
        [enc setBuffer:v_cache->buf offset:0 atIndex:13];
        [enc setBuffer:q_out->buf offset:0 atIndex:14];
        [enc setBuffer:r_out->buf offset:0 atIndex:15];
        [enc setBytes:&p length:sizeof(p) atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_attn_decode(MetalCompute* mc,
                          MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                          MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* out,
                          uint32_t pos, uint32_t cap, uint32_t window) {
    @autoreleasepool {
        AttnDecodeParams p = { pos, cap, window };
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_attn_dec];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:r->buf offset:0 atIndex:1];
        [enc setBuffer:sink->buf offset:0 atIndex:2];
        [enc setBuffer:gate_attn->buf offset:0 atIndex:3];
        [enc setBuffer:rel_table->buf offset:0 atIndex:4];
        [enc setBuffer:k_cache->buf offset:0 atIndex:5];
        [enc setBuffer:v_cache->buf offset:0 atIndex:6];
        [enc setBuffer:out->buf offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

static void encode_moe_route_groups(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                                  MetalBuf* W_router, MetalBuf* bias, MetalBuf* x, size_t x_off,
                                  MetalBuf* out_ids, MetalBuf* out_weights,
                                  uint32_t K, uint32_t top_k, float scale, uint32_t B, uint32_t groups) {
    RouterParams p = { K, top_k, scale };
    if (B <= 128u) {
        [enc setComputePipelineState:mc->pso_moe_route_gemv];
        [enc setBuffer:W_router->buf offset:0 atIndex:0];
        [enc setBuffer:bias->buf offset:0 atIndex:1];
        [enc setBuffer:x->buf offset:x_off atIndex:2];
        [enc setBuffer:mc->router_scratch offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(groups, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:mc->pso_moe_route_select];
        [enc setBuffer:mc->router_scratch offset:0 atIndex:0];
        [enc setBuffer:out_ids->buf offset:0 atIndex:1];
        [enc setBuffer:out_weights->buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:mc->pso_moe_route];
        [enc setBuffer:W_router->buf offset:0 atIndex:0];
        [enc setBuffer:bias->buf offset:0 atIndex:1];
        [enc setBuffer:x->buf offset:x_off atIndex:2];
        [enc setBuffer:out_ids->buf offset:0 atIndex:3];
        [enc setBuffer:out_weights->buf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void encode_moe_route_top8(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                                  MetalBuf* W_router, MetalBuf* bias, MetalBuf* x, size_t x_off,
                                  MetalBuf* out_ids, MetalBuf* out_weights,
                                  uint32_t K, uint32_t top_k, float scale, uint32_t B) {
    // Small batches need more independent groups to cover all 128 experts.
    // Keep the original shape outside the profiled Inkling router.
    uint32_t groups = 4;
    if (K == 2304 && top_k == 8 && B <= 8) {
        groups = B <= 2 ? 32 : (B <= 4 ? 16 : 8);
    }
    encode_moe_route_groups(enc, mc, W_router, bias, x, x_off, out_ids, out_weights, K, top_k, scale, B, groups);
}

double mc_run_moe_route_top8(MetalCompute* mc, MetalBuf* W_router, MetalBuf* bias, MetalBuf* x,
                             MetalBuf* out_ids, MetalBuf* out_weights, uint32_t K, uint32_t top_k, float scale) {
    @autoreleasepool {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_moe_route_top8(enc, mc, W_router, bias, x, 0, out_ids, out_weights, K, top_k, scale, 1);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

double mc_run_moe_nvfp4_fused(MetalCompute* mc, MetalBuf* experts_base, MetalBuf* expert_ids, MetalBuf* expert_w,
                              MetalBuf* x, MetalBuf* h_mid, MetalBuf* y_out,
                              uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap,
                              uint64_t blob_bytes, uint32_t iters) {
    @autoreleasepool {
        MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
        const NSUInteger simds_per_tg = 8;
        const NSUInteger tg_threads = simds_per_tg * 32;
        const NSUInteger grid_gu_x = (N_ff + simds_per_tg - 1) / simds_per_tg;
        const NSUInteger grid_dn_x = (D + simds_per_tg - 1) / simds_per_tg;

        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc setComputePipelineState:mc->pso_moe_nvfp4_gu];
            [enc setBuffer:experts_base->buf offset:0 atIndex:0];
            [enc setBuffer:expert_ids->buf offset:0 atIndex:1];
            [enc setBuffer:x->buf offset:0 atIndex:2];
            [enc setBuffer:h_mid->buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid_gu_x, top_k, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

            [enc setComputePipelineState:mc->pso_moe_nvfp4_down];
            [enc setBuffer:experts_base->buf offset:0 atIndex:0];
            [enc setBuffer:expert_ids->buf offset:0 atIndex:1];
            [enc setBuffer:expert_w->buf offset:0 atIndex:2];
            [enc setBuffer:h_mid->buf offset:0 atIndex:3];
            [enc setBuffer:y_out->buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(grid_dn_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = now_ms() - t0;
        return dt / (double)(iters > 0 ? iters : 1);
    }
}

double mc_run_moe_q8_0_fused(MetalCompute* mc, MetalBuf* experts_base, MetalBuf* expert_ids, MetalBuf* expert_w,
                             MetalBuf* x, MetalBuf* h_mid, MetalBuf* y_out,
                             uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap,
                             uint64_t blob_bytes, uint32_t iters) {
    @autoreleasepool {
        MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
        const NSUInteger simds_per_tg = 8;
        const NSUInteger tg_threads = simds_per_tg * 32;
        const NSUInteger grid_gu_x = (N_ff + simds_per_tg - 1) / simds_per_tg;
        const NSUInteger grid_dn_x = (D + simds_per_tg - 1) / simds_per_tg;

        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc setComputePipelineState:mc->pso_moe_q8_0_gu];
            [enc setBuffer:experts_base->buf offset:0 atIndex:0];
            [enc setBuffer:expert_ids->buf offset:0 atIndex:1];
            [enc setBuffer:x->buf offset:0 atIndex:2];
            [enc setBuffer:h_mid->buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid_gu_x, top_k, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

            [enc setComputePipelineState:mc->pso_moe_q8_0_down];
            [enc setBuffer:experts_base->buf offset:0 atIndex:0];
            [enc setBuffer:expert_ids->buf offset:0 atIndex:1];
            [enc setBuffer:expert_w->buf offset:0 atIndex:2];
            [enc setBuffer:h_mid->buf offset:0 atIndex:3];
            [enc setBuffer:y_out->buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(grid_dn_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = now_ms() - t0;
        return dt / (double)(iters > 0 ? iters : 1);
    }
}

typedef struct { uint32_t N; float cap; } SoftcapParams;

double mc_run_logit_softcap(MetalCompute* mc, MetalBuf* x, uint32_t N, float cap) {
    @autoreleasepool {
        SoftcapParams p = { N, cap };
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mc->pso_logit_softcap];
        [enc setBuffer:x->buf offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    }
}

// ============================================================================
// Batched Command Buffer Encoder (Zero mid-loop CPU syncs!)
// ============================================================================
struct MetalCmd {
    MetalCompute* mc;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    double t0_ms;
};

void mc_commit_residency(MetalCompute* mc) {
    if (!mc) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            if (mc->residency && mc->residency_dirty) {
                [mc->residency commit];
                [mc->residency requestResidency];
                mc->residency_dirty = NO;
            }
        }
    }
}

MetalCmd* mc_cmd_begin(MetalCompute* mc) {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            if (mc->residency && mc->residency_dirty) {
                [mc->residency commit];
                [mc->residency requestResidency];
                mc->residency_dirty = NO;
            }
        }
        MetalCmd* cmd = mc->cached_cmd;
        if (cmd) {
            mc->cached_cmd = NULL;
        } else {
            cmd = (MetalCmd*)calloc(1, sizeof(MetalCmd));
        }
        cmd->mc = mc;
        cmd->t0_ms = now_ms();
        cmd->cb = (mc->dexter_gemm_mode == 1)
            ? [mc->queue commandBuffer]
            : [mc->queue commandBufferWithUnretainedReferences];
        cmd->enc = [cmd->cb computeCommandEncoder];
        return cmd;
    }
}

void mc_cmd_commit(MetalCmd* cmd) {
    if (!cmd) return;
    @autoreleasepool {
        [cmd->enc endEncoding];
        [cmd->cb commit];
        cmd->enc = nil;
    }
}

void mc_cmd_flush(MetalCmd* cmd) {
    if (!cmd || !cmd->mc) return;
    @autoreleasepool {
        if (cmd->enc) {
            [cmd->enc endEncoding];
            cmd->enc = nil;
        }
        if (cmd->cb) {
            [cmd->cb commit];
            cmd->cb = nil;
        }
        cmd->cb = (cmd->mc->dexter_gemm_mode == 1)
            ? [cmd->mc->queue commandBuffer]
            : [cmd->mc->queue commandBufferWithUnretainedReferences];
        cmd->enc = [cmd->cb computeCommandEncoder];
    }
}

double mc_cmd_wait(MetalCmd* cmd, int* out_err) {
    if (out_err) *out_err = 0;
    if (!cmd) return 0.0;
    double dt = 0.0;
    @autoreleasepool {
        [cmd->cb waitUntilCompleted];
        if ([cmd->cb status] != MTLCommandBufferStatusCompleted) {
            if (out_err) *out_err = -1;
            fprintf(stderr, "[metal_compute] GPU command buffer failed (status=%lu): %s\n",
                    (unsigned long)[cmd->cb status],
                    [[[cmd->cb error] localizedDescription] UTF8String]);
        }
        CFTimeInterval gs = [cmd->cb GPUStartTime];
        CFTimeInterval ge = [cmd->cb GPUEndTime];
        dt = (ge > gs) ? ((ge - gs) * 1000.0) : (now_ms() - cmd->t0_ms);
        MetalCompute* mc = cmd->mc;
        if (mc) {
            if (ge > gs && gs > 0.0) {
                mc->last_cb_gpu_start_ms = gs * 1000.0;
                mc->last_cb_gpu_end_ms = ge * 1000.0;
                mc->last_cb_has_hw_ts = 1;
            } else {
                mc->last_cb_has_hw_ts = 0;
            }
        }
        cmd->cb = nil;
        cmd->mc = NULL;
        if (mc && !mc->cached_cmd) {
            mc->cached_cmd = cmd;
        } else {
            free(cmd);
        }
    }
    return dt;
}

int mc_last_gpu_interval(MetalCompute* mc, double* out_start_ms, double* out_end_ms) {
    if (mc && mc->last_cb_has_hw_ts) {
        if (out_start_ms) *out_start_ms = mc->last_cb_gpu_start_ms;
        if (out_end_ms) *out_end_ms = mc->last_cb_gpu_end_ms;
        return 1;
    }
    return 0;
}

double mc_cmd_commit_and_wait(MetalCmd* cmd, int* out_err) {
    if (!cmd) {
        if (out_err) *out_err = 0;
        return 0.0;
    }
    mc_cmd_commit(cmd);
    return mc_cmd_wait(cmd, out_err);
}

typedef struct { uint32_t K; uint32_t rank; uint32_t hc; float inv_hc; } HcDownQ8Params;
typedef struct { uint32_t D; uint32_t hc; float inv_hc; uint32_t K; } HcUpMixQ8Params;

void mc_cmd_hc_down_inject_q8(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* lo, MetalBuf* inj, uint32_t rank, uint32_t hc, uint32_t K, uint32_t B) {
    HcDownQ8Params p = { K, rank, hc, 1.0f / (float)hc };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_down_q8];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:lo->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:inj->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(rank + hc, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_hc_up_mix_q8(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* xn, MetalBuf* mixed, uint32_t D, uint32_t hc, uint32_t K, uint32_t B) {
    HcUpMixQ8Params p = { D, hc, 1.0f / (float)hc, K };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_up_mix_q8];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:xn->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:mixed->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_hc_up_mix_q6(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* xn, MetalBuf* mixed, uint32_t D, uint32_t hc, uint32_t K, uint32_t B) {
    HcUpMixQ8Params p = { D, hc, 1.0f / (float)hc, K };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_up_mix_q6];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:xn->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:mixed->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_rmsnorm(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight) {
    RmsNormParams p = { N, eps, has_weight, N };
    [cmd->enc setComputePipelineState:cmd->mc->pso_rmsnorm];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:(w ? w->buf : x->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_gemv_q8_0(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K) {
    GemvParams p = { M, K };
    if (M <= 512u && K >= 2048u && (K & 31u) == 0u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_q8_0_narrow];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_q8_0];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

typedef struct { uint32_t M; uint32_t K; uint32_t B; } GemmQ8Params;

void mc_cmd_shexp_gu_swiglu_q8_b(MetalCmd* cmd, MetalBuf* W_g, MetalBuf* W_u, MetalBuf* x, size_t x_off, MetalBuf* shgate, MetalBuf* out, uint32_t M, uint32_t K, uint32_t B) {
    const NSUInteger simds = 8;
    if (B >= 2u && B <= 4u) {
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_shexp_gu_q8_b24];
        [cmd->enc setBuffer:W_g->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:W_u->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
        [cmd->enc setBuffer:shgate->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
        return;
    }
    GemvParams p = { M, K };
    [cmd->enc setComputePipelineState:cmd->mc->pso_shexp_gu_q8];
    [cmd->enc setBuffer:W_g->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:W_u->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:shgate->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_shexp_gu_swiglu_q8(MetalCmd* cmd, MetalBuf* W_g, MetalBuf* W_u, MetalBuf* x, size_t x_off, MetalBuf* shgate, MetalBuf* out, uint32_t M, uint32_t K) {
    mc_cmd_shexp_gu_swiglu_q8_b(cmd, W_g, W_u, x, x_off, shgate, out, M, K, 1u);
}

typedef struct { uint32_t M; uint32_t K; uint32_t D; uint32_t hc; float inv_hc; uint32_t _pad0; uint32_t _pad1; uint32_t _pad2; } ShexpDownHcParams;

void mc_cmd_shexp_down_hc_q8_b(MetalCmd* cmd, MetalBuf* W_d, MetalBuf* x, MetalBuf* moe, MetalBuf* streams, MetalBuf* inj, uint32_t M, uint32_t K, uint32_t D, uint32_t hc, uint32_t B) {
    const NSUInteger simds = 8;
    if (B >= 2u && B <= 4u) {
        ShexpDownHcParams p = { M, K, D, hc, 1.0f / (float)hc, B, 0, 0 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_shexp_down_q8_b24];
        [cmd->enc setBuffer:W_d->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:moe->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:streams->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:inj->buf offset:0 atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
        return;
    }
    ShexpDownHcParams p = { M, K, D, hc, 1.0f / (float)hc, 0, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_shexp_down_q8];
    [cmd->enc setBuffer:W_d->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:moe->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:streams->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:inj->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_shexp_down_hc_q8(MetalCmd* cmd, MetalBuf* W_d, MetalBuf* x, MetalBuf* moe, MetalBuf* streams, MetalBuf* inj, uint32_t M, uint32_t K, uint32_t D, uint32_t hc) {
    mc_cmd_shexp_down_hc_q8_b(cmd, W_d, x, moe, streams, inj, M, K, D, hc, 1u);
}

void mc_cmd_gemv_bf16(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K) {
    GemvParams p = { M, K };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_bf16];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_attnres_mix(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries, MetalBuf* out, size_t out_off,
                        uint32_t D, uint32_t n_states, uint32_t n_q, float eps, const uint32_t* state_offsets) {
    AttnResParams p = {0};
    p.D = D; p.n_states = n_states; p.n_q = n_q; p.eps = eps;
    for (uint32_t i = 0; i < n_states && i < 8; ++i) p.state_offsets[i] = state_offsets[i];
    [cmd->enc setComputePipelineState:cmd->mc->pso_attnres];
    [cmd->enc setBuffer:state_pool->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:queries->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_ctrl_pair_norm(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, MetalBuf* msg, size_t msg_off, MetalBuf* pair, uint32_t D) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_norm];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:pair->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&D length:sizeof(D) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_ctrl_blend(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, MetalBuf* msg, size_t msg_off,
                       MetalBuf* gain, MetalBuf* forget, MetalBuf* out, size_t out_off, uint32_t D) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_blend];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:gain->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:forget->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
    [cmd->enc setBytes:&D length:sizeof(D) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_post_conv(MetalCmd* cmd, MetalBuf* x, MetalBuf* taps, MetalBuf* ring, size_t ring_off,
                      MetalBuf* resid, size_t resid_off, MetalBuf* out, size_t out_off,
                      uint32_t D, uint32_t pos, uint32_t has_resid) {
    PostConvParams p = { D, pos, has_resid, 1 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_post_conv];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:taps->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ring->buf offset:ring_off atIndex:2];
    [cmd->enc setBuffer:(resid ? resid->buf : x->buf) offset:(resid ? resid_off : 0) atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_prepare(MetalCmd* cmd,
                         MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                         MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                         MetalBuf* q_scale, MetalBuf* r_scale,
                         MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                         MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                         MetalBuf* q_out, MetalBuf* r_out,
                         uint32_t pos, uint32_t cap, uint32_t full,
                         float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps) {
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, 1 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_prep];
    [cmd->enc setBuffer:yq->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : k_taps->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : v_taps->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:14];
    [cmd->enc setBuffer:r_out->buf offset:0 atIndex:15];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:16];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_decode(MetalCmd* cmd,
                        MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                        MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                        MetalBuf* v_cache, size_t v_cache_off, MetalBuf* out,
                        uint32_t pos, uint32_t cap, uint32_t window) {
    AttnDecodeParams p = { pos, cap, window };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_dec];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:r->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:sink->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:gate_attn->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:rel_table->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:7];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_moe_route_top8(MetalCmd* cmd, MetalBuf* W_router, MetalBuf* bias, MetalBuf* x, size_t x_off,
                           MetalBuf* out_ids, MetalBuf* out_weights, uint32_t K, uint32_t top_k, float scale) {
    encode_moe_route_top8(cmd->enc, cmd->mc, W_router, bias, x, x_off, out_ids, out_weights, K, top_k, scale, 1);
}

void mc_cmd_moe_nvfp4(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                      MetalBuf* expert_ids, MetalBuf* expert_w,
                      MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out,
                      uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_nvfp4_gu];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_nvfp4_down];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:expert_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_q8_0(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                     MetalBuf* expert_ids, MetalBuf* expert_w,
                     MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out,
                     uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_q8_0_gu];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_q8_0_down];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:expert_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_logit_softcap(MetalCmd* cmd, MetalBuf* x, uint32_t N, float cap) {
    SoftcapParams p = { N, cap };
    [cmd->enc setComputePipelineState:cmd->mc->pso_logit_softcap];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:1];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <unistd.h>
#include <dispatch/dispatch.h>

static int pread_full(int fd, uint8_t* dst, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0; // unexpected EOF
        done += (size_t)n;
    }
    return 1;
}

int mc_open_nocache(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        if (fcntl(fd, F_NOCACHE, 1) != 0) {
            fprintf(stderr, "[metal_compute] WARN: fcntl(F_NOCACHE) failed: errno=%d\n", errno);
        }
    }
    return fd;
}

void mc_close_fd(int fd) {
    if (fd >= 0) close(fd);
}

double mc_pread_raw_batch(int fd, uint8_t* dst_base, const uint64_t* file_offsets, const uint64_t* dst_offsets,
                          size_t blob_bytes, size_t count, int* out_ok) {
    if (out_ok) *out_ok = 1;
    if (count == 0 || !dst_base) return 0.0;
    double t0 = now_ms();
    __block _Atomic int all_ok = 1;
    const size_t n_workers = (count < 8) ? count : 8;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_workers, q, ^(size_t w) {
        size_t s = (w * count) / n_workers;
        size_t e = ((w + 1) * count) / n_workers;
        for (size_t i = s; i < e; ++i) {
            if (!pread_full(fd, dst_base + dst_offsets[i], blob_bytes, file_offsets[i])) {
                atomic_store(&all_ok, 0);
            }
        }
    });
    if (out_ok) *out_ok = atomic_load(&all_ok);
    return now_ms() - t0;
}

double mc_pread_batch(int fd, MetalBuf* dst_buf, const uint64_t* file_offsets, const uint64_t* dst_offsets,
                      size_t blob_bytes, size_t count, int* out_ok) {
    if (out_ok) *out_ok = 1;
    if (count == 0 || !dst_buf) return 0.0;
    return mc_pread_raw_batch(fd, (uint8_t*)dst_buf->ptr, file_offsets, dst_offsets, blob_bytes, count, out_ok);
}

struct MetalPrefetch {
    dispatch_group_t group;
    _Atomic int all_ok;
    double t0_ms;
};

MetalPrefetch* mc_prefetch_start(int fd, const PrefetchJob* jobs, size_t count) {
    if (count == 0 || !jobs) return NULL;
    MetalPrefetch* pf = (MetalPrefetch*)calloc(1, sizeof(MetalPrefetch));
    pf->group = dispatch_group_create();
    atomic_store(&pf->all_ok, 1);
    pf->t0_ms = now_ms();

    PrefetchJob* copy = (PrefetchJob*)malloc(count * sizeof(PrefetchJob));
    memcpy(copy, jobs, count * sizeof(PrefetchJob));

    const size_t n_workers = (count < 8) ? count : 8;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_async(pf->group, q, ^{
        dispatch_apply(n_workers, q, ^(size_t w) {
            size_t s = (w * count) / n_workers;
            size_t e = ((w + 1) * count) / n_workers;
            for (size_t i = s; i < e; ++i) {
                uint8_t* dst = (uint8_t*)copy[i].dst_buf->ptr + copy[i].dst_offset;
                if (!pread_full(fd, dst, copy[i].blob_bytes, copy[i].file_offset)) {
                    atomic_store(&pf->all_ok, 0);
                }
            }
        });
        free(copy);
    });
    return pf;
}

double mc_prefetch_wait(MetalPrefetch* pf, int* out_ok) {
    if (out_ok) *out_ok = 1;
    if (!pf) return 0.0;
    dispatch_group_wait(pf->group, DISPATCH_TIME_FOREVER);
    if (out_ok) *out_ok = atomic_load(&pf->all_ok);
    double dt = now_ms() - pf->t0_ms;
    pf->group = nil;
    free(pf);
    return dt;
}

// ============================================================================
// Batched (B = 1..8) Command Buffer Encoders (for Prefill & DSpark Verify!)
// ============================================================================
void mc_cmd_residual_rmsnorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* delta, MetalBuf* w, MetalBuf* out, uint32_t N, float eps, uint32_t B) {
    RmsNormParams p = { N, eps, 1, N };
    [cmd->enc setComputePipelineState:cmd->mc->pso_residual_rmsnorm];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc setBuffer:delta->buf offset:0 atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_rmsnorm_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight, uint32_t B) {
    RmsNormParams p = { N, eps, has_weight, N };
    [cmd->enc setComputePipelineState:cmd->mc->pso_rmsnorm];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:(w ? w->buf : x->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void mc_cmd_gemv_q8_0_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    if (B >= 16) {
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_q8_0_mma];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (B + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (B > 1) {
        const NSUInteger simds = 8;
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_q8_0_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, (B + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    } else {
        mc_cmd_gemv_q8_0(cmd, W, x, x_off, y, y_off, M, K);
    }
}

void mc_cmd_gemv_bf16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    if (B >= 16u && (K & 31u) == 0u) {
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_bf16_mma];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    GemvParams p = { M, K };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_bf16];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_route_top8_b(MetalCmd* cmd, MetalBuf* W_router, MetalBuf* bias, MetalBuf* x, size_t x_off,
                             MetalBuf* out_ids, MetalBuf* out_weights, uint32_t K, uint32_t top_k, float scale, uint32_t B) {
    encode_moe_route_top8(cmd->enc, cmd->mc, W_router, bias, x, x_off, out_ids, out_weights, K, top_k, scale, B);
}

void mc_cmd_moe_nvfp4_gu_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                             MetalBuf* expert_ids, size_t ids_off, MetalBuf* x, size_t x_off, MetalBuf* h_mid,
                             uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_nvfp4_gu];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:ids_off atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_nvfp4_down_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                               MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off,
                               MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_nvfp4_down];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:ids_off atIndex:1];
    [cmd->enc setBuffer:expert_w->buf offset:w_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_q8_0_gu_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                            MetalBuf* expert_ids, size_t ids_off, MetalBuf* x, size_t x_off, MetalBuf* h_mid,
                            uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_q8_0_gu];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:ids_off atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_q8_0_down_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                              MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off,
                              MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                              uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_q8_0_down];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:ids_off atIndex:1];
    [cmd->enc setBuffer:expert_w->buf offset:w_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, 1, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_nvfp4_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                          MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off,
                          MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    mc_cmd_moe_nvfp4_gu_off(cmd, experts_base, experts_off, expert_ids, ids_off, x, x_off, h_mid, D, N_ff, top_k, gate_cap, up_cap, blob_bytes);
    mc_cmd_moe_nvfp4_down_off(cmd, experts_base, experts_off, expert_ids, ids_off, expert_w, w_off, h_mid, y_out, y_off, D, N_ff, top_k, gate_cap, up_cap, blob_bytes);
}

void mc_cmd_moe_q8_0_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                         MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off,
                         MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                         uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes) {
    mc_cmd_moe_q8_0_gu_off(cmd, experts_base, experts_off, expert_ids, ids_off, x, x_off, h_mid, D, N_ff, top_k, gate_cap, up_cap, blob_bytes);
    mc_cmd_moe_q8_0_down_off(cmd, experts_base, experts_off, expert_ids, ids_off, expert_w, w_off, h_mid, y_out, y_off, D, N_ff, top_k, gate_cap, up_cap, blob_bytes);
}

void mc_cmd_post_conv_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* taps, MetalBuf* ring, size_t ring_off,
                          MetalBuf* resid, size_t resid_off, MetalBuf* out, size_t out_off,
                          uint32_t D, uint32_t pos, uint32_t has_resid) {
    PostConvParams p = { D, pos, has_resid, 1 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_post_conv];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:taps->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ring->buf offset:ring_off atIndex:2];
    [cmd->enc setBuffer:(resid ? resid->buf : x->buf) offset:(resid ? resid_off : 0) atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_prepare_off(MetalCmd* cmd,
                             MetalBuf* yq, size_t yq_off, MetalBuf* yk, size_t yk_off, MetalBuf* yv, size_t yv_off, MetalBuf* yr, size_t yr_off,
                             MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, size_t k_dt_off, MetalBuf* v_dt, size_t v_dt_off,
                             MetalBuf* q_scale, MetalBuf* r_scale,
                             MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                             MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                             MetalBuf* q_out, size_t q_out_off, MetalBuf* r_out, size_t r_out_off,
                             uint32_t pos, uint32_t cap, uint32_t full,
                             float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps) {
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, 1 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_prep];
    [cmd->enc setBuffer:yq->buf offset:yq_off atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:yk_off atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:yv_off atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:yr_off atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : k_taps->buf) offset:(k_dt ? k_dt_off : 0) atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : v_taps->buf) offset:(v_dt ? v_dt_off : 0) atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:q_out->buf offset:q_out_off atIndex:14];
    [cmd->enc setBuffer:r_out->buf offset:r_out_off atIndex:15];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:16];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_decode_off(MetalCmd* cmd,
                            MetalBuf* q, size_t q_off, MetalBuf* r, size_t r_off, MetalBuf* sink, size_t sink_off,
                            MetalBuf* gate_attn, size_t gate_off, MetalBuf* rel_table,
                            MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                            MetalBuf* out, size_t out_off, uint32_t pos, uint32_t cap, uint32_t window) {
    AttnDecodeParams p = { pos, cap, window };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_dec];
    [cmd->enc setBuffer:q->buf offset:q_off atIndex:0];
    [cmd->enc setBuffer:r->buf offset:r_off atIndex:1];
    [cmd->enc setBuffer:sink->buf offset:sink_off atIndex:2];
    [cmd->enc setBuffer:gate_attn->buf offset:gate_off atIndex:3];
    [cmd->enc setBuffer:rel_table->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:7];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void encode_attn_f16_kernel(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                                   MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn, MetalBuf* rel_table,
                                   MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                                   MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                   int mode /* 0=single, 1=prefill, 2=splitk */) {
    if (mode == 1) {
        AttnPrefillParams p = { pos0, cap, window, B };
        [enc setComputePipelineState:mc->pso_attn_prefill_f16];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:r->buf offset:0 atIndex:1];
        [enc setBuffer:sink->buf offset:0 atIndex:2];
        [enc setBuffer:gate_attn->buf offset:0 atIndex:3];
        [enc setBuffer:rel_table->buf offset:0 atIndex:4];
        [enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
        [enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
        [enc setBuffer:out->buf offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(8, (B + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
    } else if (mode == 2) {
        AttnDecodeParams p = { pos0, cap, window };
        [enc setComputePipelineState:mc->pso_attn_splitk_f16_p1];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:r->buf offset:0 atIndex:1];
        [enc setBuffer:sink->buf offset:0 atIndex:2];
        [enc setBuffer:rel_table->buf offset:0 atIndex:3];
        [enc setBuffer:k_cache->buf offset:k_cache_off atIndex:4];
        [enc setBuffer:v_cache->buf offset:v_cache_off atIndex:5];
        [enc setBuffer:mc->attn_splitk_scratch offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(8 * 16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:mc->pso_attn_splitk_reduce];
        [enc setBuffer:mc->attn_splitk_scratch offset:0 atIndex:0];
        [enc setBuffer:gate_attn->buf offset:0 atIndex:1];
        [enc setBuffer:out->buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        AttnDecodeParams p = { pos0, cap, window };
        [enc setComputePipelineState:mc->pso_attn_dec];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:r->buf offset:0 atIndex:1];
        [enc setBuffer:sink->buf offset:0 atIndex:2];
        [enc setBuffer:gate_attn->buf offset:0 atIndex:3];
        [enc setBuffer:rel_table->buf offset:0 atIndex:4];
        [enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
        [enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
        [enc setBuffer:out->buf offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void mc_cmd_attn_decode_b(MetalCmd* cmd,
                          MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn, MetalBuf* rel_table,
                          MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                          MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B) {
    int mode = (B >= 8u) ? 1 : (((window == 0u && pos0 >= 256u) || (window > 0u && pos0 >= 128u)) ? 2 : 0);
    encode_attn_f16_kernel(cmd->enc, cmd->mc, q, r, sink, gate_attn, rel_table,
                           k_cache, k_cache_off, v_cache, v_cache_off,
                           out, pos0, cap, window, B, mode);
}

int mc_run_attn_prefill_f16_compare(MetalCompute* mc, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                    MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache,
                                    MetalBuf* out_prefill, MetalBuf* out_decode,
                                    uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                    uint32_t iters, double* out_prefill_ms, double* out_decode_ms) {
    @autoreleasepool {
        if (!mc || iters == 0) return -1;
        for (int pass = 0; pass < 2; ++pass) {
            int mode = (pass == 0) ? 1 : 0;
            MetalBuf* out_buf = (pass == 0) ? out_prefill : out_decode;
            {
                id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_attn_f16_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                                       k_cache, 0, v_cache, 0, out_buf, pos0, cap, window, B, mode);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            }
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t it = 0; it < iters; ++it) {
                encode_attn_f16_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                                       k_cache, 0, v_cache, 0, out_buf, pos0, cap, window, B, mode);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt = (now_ms() - t0) / (double)iters;
            if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            if (pass == 0 && out_prefill_ms) *out_prefill_ms = dt;
            if (pass == 1 && out_decode_ms) *out_decode_ms = dt;
        }
        return 0;
    }
}

// ============================================================================
// DSpark Command Buffer Encoders
// ============================================================================
void mc_cmd_swiglu(MetalCmd* cmd, MetalBuf* gate, MetalBuf* up, MetalBuf* out, uint32_t N, float gate_cap, float up_cap) {
    SwiGluParams p = { N, gate_cap, up_cap };
    [cmd->enc setComputePipelineState:cmd->mc->pso_swiglu];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:up->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t N; uint32_t D; uint32_t has_bias; } VecAddParams;

void mc_cmd_vec_add(MetalCmd* cmd, MetalBuf* a, size_t a_off, MetalBuf* b, size_t b_off, MetalBuf* bias, MetalBuf* dst, size_t dst_off, uint32_t N, uint32_t D, uint32_t has_bias) {
    VecAddParams p = { N, D, has_bias };
    [cmd->enc setComputePipelineState:cmd->mc->pso_vec_add];
    [cmd->enc setBuffer:a->buf offset:a_off atIndex:0];
    [cmd->enc setBuffer:b->buf offset:b_off atIndex:1];
    [cmd->enc setBuffer:(bias ? bias->buf : a->buf) offset:0 atIndex:2];
    [cmd->enc setBuffer:dst->buf offset:dst_off atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t D; uint32_t B; float scale; } Ablate2DirParams;

void mc_cmd_ablate_2dir_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* dirs, size_t dirs_off, uint32_t D, uint32_t B, float scale) {
    if (B == 0 || D == 0 || scale == 0.0f) return;
    Ablate2DirParams p = { D, B, scale };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ablate_2dir];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:dirs->buf offset:dirs_off atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t D; uint32_t block; uint32_t B; uint32_t flags; float wscale; } MajoranaFwhtParams;
typedef struct { uint32_t M; uint32_t N; uint32_t B; uint32_t tbits; uint32_t words_per_tile; uint32_t a0; uint32_t a1; } MajoranaGemvParams;

void mc_cmd_majorana_fwht(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, MetalBuf* sign_bits, size_t sign_off, uint32_t D, uint32_t block, uint32_t B, uint32_t flags, float wscale) {
    if (B == 0 || D == 0 || block == 0) return;
    MajoranaFwhtParams p = { D, block, B, flags, wscale };
    uint32_t n_blks = D / block;
    [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_fwht];
    [cmd->enc setBuffer:src->buf offset:src_off atIndex:0];
    [cmd->enc setBuffer:dst->buf offset:dst_off atIndex:1];
    [cmd->enc setBuffer:(sign_bits ? sign_bits->buf : src->buf) offset:(sign_bits ? sign_off : 0) atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_blks, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_majorana_gemv_v4(MetalCmd* cmd, MetalBuf* trellis, size_t trellis_off, MetalBuf* wave_gamma, size_t wg_off, MetalBuf* t256, MetalBuf* x_rot, size_t x_off, MetalBuf* z_out, size_t z_off, uint32_t M, uint32_t N, uint32_t B, uint32_t tbits, uint32_t words_per_tile) {
    if (B == 0 || M == 0 || N == 0) return;
    MajoranaGemvParams p = { M, N, B, tbits, words_per_tile, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_v4];
    [cmd->enc setBuffer:trellis->buf offset:trellis_off atIndex:0];
    [cmd->enc setBuffer:wave_gamma->buf offset:wg_off atIndex:1];
    [cmd->enc setBuffer:t256->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:x_rot->buf offset:x_off atIndex:3];
    [cmd->enc setBuffer:z_out->buf offset:z_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(M >> 4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_majorana_gemv_v1(MetalCmd* cmd, MetalBuf* trellis, size_t trellis_off, MetalBuf* wave_gamma, size_t wg_off, MetalBuf* t_full, MetalBuf* x_rot, size_t x_off, MetalBuf* z_out, size_t z_off, uint32_t M, uint32_t N, uint32_t B, uint32_t K, uint32_t words_per_tile, uint32_t a0, uint32_t a1) {
    if (B == 0 || M == 0 || N == 0) return;
    MajoranaGemvParams p = { M, N, B, K, words_per_tile, a0, a1 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_v1];
    [cmd->enc setBuffer:trellis->buf offset:trellis_off atIndex:0];
    [cmd->enc setBuffer:wave_gamma->buf offset:wg_off atIndex:1];
    [cmd->enc setBuffer:t_full->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:x_rot->buf offset:x_off atIndex:3];
    [cmd->enc setBuffer:z_out->buf offset:z_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(M >> 4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t B; uint32_t top_k; uint32_t tile_cap; } MajoranaMoeGroupParams;
typedef struct { uint32_t D; uint32_t block; uint32_t top_k; uint32_t B; uint32_t use_grouped; } MajoranaMoeInParams;
typedef struct { uint32_t M; uint32_t N; uint32_t top_k; uint32_t B; uint32_t proj; } MajoranaMoeGemvParams;
typedef struct { uint32_t N_FF; uint32_t block; uint32_t top_k; uint32_t B; float gate_cap; float up_cap; uint32_t use_grouped; } MajoranaMoeMidParams;

void mc_cmd_majorana_moe_top8_b(
    MetalCmd* cmd, MetalBuf* layer_buf, MetalBuf* descs, MetalBuf* t256, MetalBuf* tfull_e,
    MetalBuf* router_ids, MetalBuf* router_w, MetalBuf* group_meta, MetalBuf* x_in,
    MetalBuf* x_rot_g, MetalBuf* x_rot_u, MetalBuf* z_g, MetalBuf* z_u,
    MetalBuf* h_rot, MetalBuf* z_d, MetalBuf* moe_out,
    uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap
) {
    if (B == 0) return;
    const uint32_t use_grouped = (B > 1 && group_meta != NULL) ? 1u : 0u;
    id<MTLBuffer> meta_buf = use_grouped ? group_meta->buf : router_ids->buf;
    const NSUInteger max_u = ((NSUInteger)B * (NSUInteger)top_k < 256u) ? ((NSUInteger)B * (NSUInteger)top_k) : 256u;

    // Stage 0: Build GPU expert groups (tile_cap = 8) when B > 1
    if (use_grouped) {
        MajoranaMoeGroupParams gp = { B, top_k, 8u };
        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_group];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:router_w->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:2];
        [cmd->enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    static int maj_prof = -1;
    if (maj_prof < 0) {
        const char* e = getenv("INKLING_PROFILE_MAJORANA");
        maj_prof = (e && e[0] == '1') ? 1 : 0;
    }
    static double maj_t[6] = {0, 0, 0, 0, 0, 0};
    static int maj_visits = 0;
    const int do_prof = (maj_prof && B == 1);
    #define MAJ_PROF_SPLIT(IDX) do { \
        if (do_prof) { \
            [cmd->enc endEncoding]; \
            [cmd->cb commit]; \
            [cmd->cb waitUntilCompleted]; \
            if (cmd->cb.GPUEndTime > cmd->cb.GPUStartTime) \
                maj_t[IDX] += (cmd->cb.GPUEndTime - cmd->cb.GPUStartTime) * 1000.0; \
            cmd->cb = [cmd->mc->queue commandBuffer]; \
            cmd->enc = [cmd->cb computeCommandEncoder]; \
        } \
    } while (0)

    // Stage 1: Input FWHT-768 for gate & up
    {
        MajoranaMoeInParams p = { D, 768, top_k, B, use_grouped };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_in];
        [cmd->enc setBuffer:x_in->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D / 768, top_k, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    MAJ_PROF_SPLIT(0);
    // Stage 2: Gate + Up GEMV/GEMM
    if (!use_grouped && !cmd->mc->fp16_moe && !do_prof) {
        // Parallel Gate+Up in ONE dispatch (128 threads, zero GPU barrier between gate & up!)
        MajoranaMoeGemvParams p = { N_FF, D, top_k, B, 0 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_gemv_gu];
        [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:t256->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:tfull_e->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:5];
        [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:6];
        [cmd->enc setBuffer:z_g->buf offset:0 atIndex:7];
        [cmd->enc setBuffer:z_u->buf offset:0 atIndex:8];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF >> 4, top_k * 2, B)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // Stage 2a: Gate GEMV/GEMM (proj = 0)
        {
            MajoranaMoeGemvParams p = { N_FF, D, top_k, B, 0 };
            const NSUInteger tg_sz = (!use_grouped && cmd->mc->fp16_moe) ? 256 : 128;
            [cmd->enc setComputePipelineState:(use_grouped ? cmd->mc->pso_majorana_moe_gemm_grp_mma : (cmd->mc->fp16_moe ? cmd->mc->pso_majorana_moe_gemv_fp16 : cmd->mc->pso_majorana_moe_gemv))];
            [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:descs->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:t256->buf offset:0 atIndex:2];
            [cmd->enc setBuffer:tfull_e->buf offset:0 atIndex:3];
            [cmd->enc setBuffer:(use_grouped ? group_meta->buf : router_ids->buf) offset:0 atIndex:4];
            [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:5];
            [cmd->enc setBuffer:z_g->buf offset:0 atIndex:6];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
            [cmd->enc dispatchThreadgroups:(use_grouped ? MTLSizeMake(N_FF >> 4, max_u, 1) : MTLSizeMake(N_FF >> 4, top_k, B))
                      threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        }
        MAJ_PROF_SPLIT(1);
        // Stage 2b: Up GEMV/GEMM (proj = 1)
        {
            MajoranaMoeGemvParams p = { N_FF, D, top_k, B, 1 };
            const NSUInteger tg_sz = (!use_grouped && cmd->mc->fp16_moe) ? 256 : 128;
            [cmd->enc setComputePipelineState:(use_grouped ? cmd->mc->pso_majorana_moe_gemm_grp_mma : (cmd->mc->fp16_moe ? cmd->mc->pso_majorana_moe_gemv_fp16 : cmd->mc->pso_majorana_moe_gemv))];
            [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:descs->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:t256->buf offset:0 atIndex:2];
            [cmd->enc setBuffer:tfull_e->buf offset:0 atIndex:3];
            [cmd->enc setBuffer:(use_grouped ? group_meta->buf : router_ids->buf) offset:0 atIndex:4];
            [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:5];
            [cmd->enc setBuffer:z_u->buf offset:0 atIndex:6];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
            [cmd->enc dispatchThreadgroups:(use_grouped ? MTLSizeMake(N_FF >> 4, max_u, 1) : MTLSizeMake(N_FF >> 4, top_k, B))
                      threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        }
        MAJ_PROF_SPLIT(2);
    }
    // Stage 3: Fused H_384(z_g, z_u) -> SwiGLU(softcap) -> H_384(SU_down * h)
    {
        MajoranaMoeMidParams p = { N_FF, 384, top_k, B, gate_cap, up_cap, use_grouped };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_mid];
        [cmd->enc setBuffer:z_g->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:z_u->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF / 384, top_k, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    MAJ_PROF_SPLIT(3);
    // Stage 4: Down GEMV/GEMM (proj = 2)
    {
        MajoranaMoeGemvParams p = { D, N_FF, top_k, B, 2 };
        const NSUInteger tg_sz = (!use_grouped && cmd->mc->fp16_moe) ? 256 : 128;
        [cmd->enc setComputePipelineState:(use_grouped ? cmd->mc->pso_majorana_moe_gemm_grp_mma : (cmd->mc->fp16_moe ? cmd->mc->pso_majorana_moe_gemv_fp16 : cmd->mc->pso_majorana_moe_gemv))];
        [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:t256->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:tfull_e->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:(use_grouped ? group_meta->buf : router_ids->buf) offset:0 atIndex:4];
        [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:5];
        [cmd->enc setBuffer:z_d->buf offset:0 atIndex:6];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
        [cmd->enc dispatchThreadgroups:(use_grouped ? MTLSizeMake(D >> 4, max_u, 1) : MTLSizeMake(D >> 4, top_k, B))
                  threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
    }
    MAJ_PROF_SPLIT(4);
    // Stage 5: Output FWHT-768 + Weighted Reduce -> moe_out
    {
        MajoranaMoeInParams p = { D, 768, top_k, B, use_grouped };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_out];
        [cmd->enc setBuffer:z_d->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_w->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:moe_out->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D / 768, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    MAJ_PROF_SPLIT(5);
    #undef MAJ_PROF_SPLIT
    if (do_prof) {
        maj_visits++;
        if (maj_visits == 48 * 10) {
            double s = (maj_t[0]+maj_t[1]+maj_t[2]+maj_t[3]+maj_t[4]+maj_t[5]) / 10.0;
            fprintf(stderr, "[MAJORANA_PROF 10-tok avg ms/tok] fwht_in=%.2f gate=%.2f up=%.2f mid=%.2f down=%.2f fwht_out=%.2f | MoE_sum=%.2f ms/tok\n",
                    maj_t[0]/10.0, maj_t[1]/10.0, maj_t[2]/10.0, maj_t[3]/10.0, maj_t[4]/10.0, maj_t[5]/10.0, s);
        }
    }
}

typedef struct {
    uint32_t M;
    uint32_t K;
    uint32_t proj;
    uint32_t n_experts;
} MajoranaVq4dRepackParams;

void mc_cmd_majorana_repack_vq4d(
    MetalCmd* cmd, MetalBuf* layer_buf, MetalBuf* descs, MetalBuf* t256, MetalBuf* tfull_e,
    MetalBuf* vq_lut, MetalBuf* vq_buf, uint32_t D, uint32_t N_FF, uint32_t n_experts
) {
    const size_t w_sz = (size_t)n_experts * (size_t)N_FF * ((size_t)D >> 4) * sizeof(uint32_t);
    const size_t s_sz = (size_t)n_experts * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint16_t);
    [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_repack_vq4d];
    [cmd->enc setBuffer:layer_buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:descs->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:t256->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:tfull_e->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:4];
    for (uint32_t proj = 0; proj < 3; ++proj) {
        const uint32_t M = (proj == 2) ? D : N_FF;
        const uint32_t K = (proj == 2) ? N_FF : D;
        MajoranaVq4dRepackParams p = { M, K, proj, n_experts };
        [cmd->enc setBuffer:vq_buf->buf offset:(size_t)proj * w_sz atIndex:5];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz + (size_t)proj * s_sz atIndex:6];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(M >> 4, K >> 7, n_experts)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void mc_cmd_majorana_vq2_moe_top8_b(
    MetalCmd* cmd, MetalBuf* vq_buf, MetalBuf* signs_buf, MetalBuf* descs, MetalBuf* vq_lut,
    MetalBuf* router_ids, MetalBuf* router_w, MetalBuf* group_meta, MetalBuf* x_in,
    MetalBuf* x_rot_g, MetalBuf* x_rot_u, MetalBuf* z_g, MetalBuf* z_u,
    MetalBuf* h_rot, MetalBuf* z_d, MetalBuf* moe_out,
    uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap,
    uint32_t vq_mode
) {
    if (B == 0) return;
    if (vq_mode == 0u) {
        mc_cmd_majorana_vq4d_moe_top8_b(cmd, vq_buf, signs_buf, descs, vq_lut, router_ids, router_w,
            group_meta, x_in, x_rot_g, x_rot_u, z_g, z_u, h_rot, z_d, moe_out,
            D, N_FF, top_k, B, gate_cap, up_cap);
        return;
    }
    const size_t n_experts = 128;
    const size_t s_sz = n_experts * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint16_t);
    const size_t w_sz = (vq_mode == 3u || vq_mode == 4u)
        ? (n_experts * (size_t)N_FF * ((size_t)D >> 5) * sizeof(uint32_t))
        : (n_experts * (size_t)N_FF * ((size_t)D >> 4) * sizeof(uint32_t));
    const size_t h_sz = (vq_mode == 1u)
        ? (n_experts * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint32_t))
        : ((vq_mode == 2u || vq_mode == 4u)
            ? (n_experts * (size_t)N_FF * ((size_t)D >> 7) * 2u * sizeof(uint32_t))
            : ((vq_mode == 5u) ? (n_experts * (size_t)N_FF * ((size_t)D >> 7) * 4u * sizeof(uint32_t)) : 0u));
    const size_t h_base = 3u * w_sz;
    const size_t s_base = 3u * (w_sz + h_sz);
    id<MTLBuffer> meta_buf = router_ids->buf;
    (void)group_meta;

    // Stage 1: Input FWHT-768
    {
        MajoranaMoeInParams p = { D, 768, top_k, B, 0u };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_in];
        [cmd->enc setBuffer:x_in->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:signs_buf->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D / 768, top_k, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Stage 2: Gate + Up (mode 1 = VQ4D-9b-sgn, mode 2 = VQ4D-10b-sgn, mode 3 = VQ8D-u8)
    {
        MajoranaMoeGemvParams p = { N_FF, D, top_k, B, 0 };
        if (vq_mode == 3u) {
            [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_vq8du8_gu];
            [cmd->enc setBuffer:vq_buf->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:vq_buf->buf offset:s_base atIndex:1];
            [cmd->enc setBuffer:vq_buf->buf offset:w_sz atIndex:2];
            [cmd->enc setBuffer:vq_buf->buf offset:s_base + s_sz atIndex:3];
            [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:4];
            [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:5];
            [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:6];
            [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:7];
            [cmd->enc setBuffer:z_g->buf offset:0 atIndex:8];
            [cmd->enc setBuffer:z_u->buf offset:0 atIndex:9];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:10];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF >> 4, top_k * 2, B)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso_gu = (vq_mode == 1u) ? cmd->mc->pso_majorana_vq4d9b_gu
                                               : ((vq_mode == 2u) ? cmd->mc->pso_majorana_vq4d10b_gu
                                               : ((vq_mode == 4u) ? cmd->mc->pso_majorana_vq8d11b_gu : cmd->mc->pso_majorana_vq4d12b_gu));
            NSUInteger tg_sz = (vq_mode == 4u) ? 64u : 128u;
            [cmd->enc setComputePipelineState:pso_gu];
            [cmd->enc setBuffer:vq_buf->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:vq_buf->buf offset:h_base atIndex:1];
            [cmd->enc setBuffer:vq_buf->buf offset:s_base atIndex:2];
            [cmd->enc setBuffer:vq_buf->buf offset:w_sz atIndex:3];
            [cmd->enc setBuffer:vq_buf->buf offset:h_base + h_sz atIndex:4];
            [cmd->enc setBuffer:vq_buf->buf offset:s_base + s_sz atIndex:5];
            [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:6];
            [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:7];
            [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:8];
            [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:9];
            [cmd->enc setBuffer:z_g->buf offset:0 atIndex:10];
            [cmd->enc setBuffer:z_u->buf offset:0 atIndex:11];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:12];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF >> 4, top_k * 2, B)
                      threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        }
    }
    // Stage 3: SwiGLU + FWHT-384
    {
        MajoranaMoeMidParams p = { N_FF, 384, top_k, B, gate_cap, up_cap, 0u };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_mid];
        [cmd->enc setBuffer:z_g->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:z_u->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:signs_buf->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF / 384, top_k, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Stage 4: Down
    {
        MajoranaMoeGemvParams p = { D, N_FF, top_k, B, 2 };
        if (vq_mode == 3u) {
            [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_vq8du8_dn];
            [cmd->enc setBuffer:vq_buf->buf offset:2u * w_sz atIndex:0];
            [cmd->enc setBuffer:vq_buf->buf offset:s_base + 2u * s_sz atIndex:1];
            [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:2];
            [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
            [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:4];
            [cmd->enc setBuffer:z_d->buf offset:0 atIndex:5];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(D >> 4, top_k, B)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso_dn = (vq_mode == 1u) ? cmd->mc->pso_majorana_vq4d9b_dn
                                               : ((vq_mode == 2u) ? cmd->mc->pso_majorana_vq4d10b_dn
                                               : ((vq_mode == 4u) ? cmd->mc->pso_majorana_vq8d11b_dn : cmd->mc->pso_majorana_vq4d12b_dn));
            NSUInteger tg_sz = (vq_mode == 4u) ? 64u : 128u;
            [cmd->enc setComputePipelineState:pso_dn];
            [cmd->enc setBuffer:vq_buf->buf offset:2u * w_sz atIndex:0];
            [cmd->enc setBuffer:vq_buf->buf offset:h_base + 2u * h_sz atIndex:1];
            [cmd->enc setBuffer:vq_buf->buf offset:s_base + 2u * s_sz atIndex:2];
            [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:3];
            [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:4];
            [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:5];
            [cmd->enc setBuffer:z_d->buf offset:0 atIndex:6];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(D >> 4, top_k, B)
                      threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        }
    }
    // Stage 5: Output FWHT-768 + Weighted Reduce
    {
        MajoranaMoeInParams p = { D, 768, top_k, B, 0u };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_out];
        [cmd->enc setBuffer:z_d->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:signs_buf->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_w->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:moe_out->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D / 768, 1, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void mc_cmd_majorana_vq4d_moe_top8_b(
    MetalCmd* cmd, MetalBuf* vq_buf, MetalBuf* signs_buf, MetalBuf* descs, MetalBuf* vq_lut,
    MetalBuf* router_ids, MetalBuf* router_w, MetalBuf* group_meta, MetalBuf* x_in,
    MetalBuf* x_rot_g, MetalBuf* x_rot_u, MetalBuf* z_g, MetalBuf* z_u,
    MetalBuf* h_rot, MetalBuf* z_d, MetalBuf* moe_out,
    uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap
) {
    if (B == 0) return;
    const size_t n_experts = 128;
    const size_t w_sz = n_experts * (size_t)N_FF * ((size_t)D >> 4) * sizeof(uint32_t);
    const size_t s_sz = n_experts * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint16_t);
    const uint32_t use_grouped = 0u;
    id<MTLBuffer> meta_buf = router_ids->buf;
    const NSUInteger max_u = ((NSUInteger)B * (NSUInteger)top_k < 256u) ? ((NSUInteger)B * (NSUInteger)top_k) : 256u;
    (void)group_meta;
    (void)max_u;

    if (use_grouped) {
        MajoranaMoeGroupParams gp = { B, top_k, 8u };
        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_group];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:router_w->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:2];
        [cmd->enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Stage 1: Input FWHT-768 for gate & up (reads SU from signs_buf)
    {
        MajoranaMoeInParams p = { D, 768, top_k, B, use_grouped };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_in];
        [cmd->enc setBuffer:x_in->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:signs_buf->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D / 768, top_k, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Stage 2: Gate + Up VQ4D-u8 AoSoA16 (grouped weight reuse for B > 1, fused parallel GU for B == 1)
    if (!use_grouped) {
        MajoranaMoeGemvParams p = { N_FF, D, top_k, B, 0 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_vq4d_gu];
        [cmd->enc setBuffer:vq_buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz atIndex:1];
        [cmd->enc setBuffer:vq_buf->buf offset:w_sz atIndex:2];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz + s_sz atIndex:3];
        [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:5];
        [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:6];
        [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:7];
        [cmd->enc setBuffer:z_g->buf offset:0 atIndex:8];
        [cmd->enc setBuffer:z_u->buf offset:0 atIndex:9];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:10];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF >> 4, top_k * 2, B)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        MajoranaMoeGemvParams p = { N_FF, D, top_k, B, 0 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_vq4d_grp];
        [cmd->enc setBuffer:vq_buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz atIndex:1];
        [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:x_rot_g->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:z_g->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF >> 4, max_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        p.proj = 1;
        [cmd->enc setBuffer:vq_buf->buf offset:w_sz atIndex:0];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz + s_sz atIndex:1];
        [cmd->enc setBuffer:x_rot_u->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:z_u->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF >> 4, max_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // Stage 3: Fused H_384(z_g, z_u) -> SwiGLU(softcap) -> H_384(SU_down * h)
    {
        MajoranaMoeMidParams p = { N_FF, 384, top_k, B, gate_cap, up_cap, use_grouped };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_mid];
        [cmd->enc setBuffer:z_g->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:z_u->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:signs_buf->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N_FF / 384, top_k, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Stage 4: Down VQ4D-u8 AoSoA16
    if (!use_grouped) {
        MajoranaMoeGemvParams p = { D, N_FF, top_k, B, 2 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_vq4d_dn];
        [cmd->enc setBuffer:vq_buf->buf offset:2 * w_sz atIndex:0];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz + 2 * s_sz atIndex:1];
        [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:z_d->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D >> 4, top_k, B)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        MajoranaMoeGemvParams p = { D, N_FF, top_k, B, 2 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_vq4d_grp];
        [cmd->enc setBuffer:vq_buf->buf offset:2 * w_sz atIndex:0];
        [cmd->enc setBuffer:vq_buf->buf offset:3 * w_sz + 2 * s_sz atIndex:1];
        [cmd->enc setBuffer:vq_lut->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:h_rot->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:z_d->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D >> 4, max_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // Stage 5: Output FWHT-768 + Weighted Reduce -> moe_out
    {
        MajoranaMoeInParams p = { D, 768, top_k, B, use_grouped };
        [cmd->enc setComputePipelineState:cmd->mc->pso_majorana_moe_out];
        [cmd->enc setBuffer:z_d->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:signs_buf->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:descs->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:router_ids->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:router_w->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:moe_out->buf offset:0 atIndex:5];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
        [cmd->enc setBuffer:meta_buf offset:0 atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(D / 768, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

typedef struct {
    uint32_t D;
    uint32_t B;
    uint32_t tap_stride;
    uint32_t pos0;
    float eps;
    float alpha[16];
} DsparkMixParams;

void mc_cmd_dspark_mix(MetalCmd* cmd, MetalBuf* tap, size_t tap_off, MetalBuf* n0, MetalBuf* n1, MetalBuf* n2, MetalBuf* n3,
                       MetalBuf* out_mix, MetalBuf* fr_ring, uint32_t D, uint32_t B, uint32_t tap_stride, uint32_t pos0, float eps, const float* alpha16) {
    DsparkMixParams p = {0};
    p.D = D; p.B = B; p.tap_stride = tap_stride; p.pos0 = pos0; p.eps = eps;
    memcpy(p.alpha, alpha16, 16 * sizeof(float));
    [cmd->enc setComputePipelineState:cmd->mc->pso_ds_mix];
    [cmd->enc setBuffer:tap->buf offset:tap_off atIndex:0];
    [cmd->enc setBuffer:n0->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:n1->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:n2->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:n3->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:out_mix->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:fr_ring->buf offset:0 atIndex:6];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct {
    uint32_t n_heads;
    uint32_t pos0;
    uint32_t cap;
    uint32_t write_kv;
    float eps;
    float rope_base;
} DsparkRopeParams;

void mc_cmd_dspark_qk_rope(MetalCmd* cmd, MetalBuf* x_in, MetalBuf* v_in, MetalBuf* h_norm,
                           MetalBuf* out_f32, MetalBuf* k_cache, MetalBuf* v_cache,
                           uint32_t n_heads, uint32_t B, uint32_t pos0, uint32_t cap, uint32_t write_kv, float eps, float rope_base) {
    DsparkRopeParams p = { n_heads, pos0, cap, write_kv, eps, rope_base };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ds_rope];
    [cmd->enc setBuffer:x_in->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:(v_in ? v_in->buf : x_in->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:h_norm->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:(out_f32 ? out_f32->buf : x_in->buf) offset:0 atIndex:3];
    [cmd->enc setBuffer:(k_cache ? k_cache->buf : x_in->buf) offset:0 atIndex:4];
    [cmd->enc setBuffer:(v_cache ? v_cache->buf : x_in->buf) offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_heads, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct {
    uint32_t pos0;
    uint32_t B;
    uint32_t cap;
    uint32_t window;
} DsparkAttnParams;

void mc_cmd_dspark_attn(MetalCmd* cmd, MetalBuf* q_blk, MetalBuf* k_blk, MetalBuf* v_blk,
                        MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* out,
                        uint32_t pos0, uint32_t B, uint32_t cap, uint32_t window) {
    DsparkAttnParams p = { pos0, B, cap, window };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ds_attn];
    [cmd->enc setBuffer:q_blk->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_blk->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_blk->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_dspark_markov_step(MetalCmd* cmd, MetalBuf* ctx_h, size_t ctx_h_off, MetalBuf* ctx_f, MetalBuf* rnn_b,
                               MetalBuf* w_sp, MetalBuf* w1_row, MetalBuf* state_in, size_t st_in_off,
                               MetalBuf* state_out, size_t st_out_off, MetalBuf* latent) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_ds_markov];
    [cmd->enc setBuffer:ctx_h->buf offset:ctx_h_off atIndex:0];
    [cmd->enc setBuffer:ctx_f->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:rnn_b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:w_sp->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:w1_row->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:state_in->buf offset:st_in_off atIndex:5];
    [cmd->enc setBuffer:state_out->buf offset:st_out_off atIndex:6];
    [cmd->enc setBuffer:latent->buf offset:0 atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct {
    uint32_t step;
    uint32_t w1_vocab;
} DsparkMarkovFbParams;

void mc_cmd_dspark_markov_step_fb(MetalCmd* cmd, MetalBuf* ctx_h, size_t ctx_h_off, MetalBuf* ctx_f, MetalBuf* rnn_b,
                                  MetalBuf* w_sp, MetalBuf* w1_full, MetalBuf* state_in, size_t st_in_off,
                                  MetalBuf* state_out, size_t st_out_off, MetalBuf* latent,
                                  MetalBuf* draft_ids, uint32_t step, uint32_t w1_vocab) {
    DsparkMarkovFbParams p = { step, w1_vocab };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ds_markov_fb];
    [cmd->enc setBuffer:ctx_h->buf offset:ctx_h_off atIndex:0];
    [cmd->enc setBuffer:ctx_f->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:rnn_b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:w_sp->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:w1_full->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:state_in->buf offset:st_in_off atIndex:5];
    [cmd->enc setBuffer:state_out->buf offset:st_out_off atIndex:6];
    [cmd->enc setBuffer:latent->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:draft_ids->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_barrier(MetalCmd* cmd) {
    [cmd->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void mc_cmd_copy_f32(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, uint32_t N) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_copy_f32];
    [cmd->enc setBuffer:src->buf offset:src_off atIndex:0];
    [cmd->enc setBuffer:dst->buf offset:dst_off atIndex:1];
    [cmd->enc setBytes:&N length:sizeof(N) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// LoopCD-Hidden (arXiv 2610.02185): extrapolate the final loop-core exit state
// toward the stronger pass before the coda, with global RMS matching.
// state + final_off holds B rows [B, D] (f); ref + ref_off holds B rows (r).
// Grid = (B,1,1); omega==0 callers never encode this command.
void mc_cmd_loopcd_extrap_b(MetalCmd* cmd, MetalBuf* state, size_t final_off,
                            MetalBuf* ref, size_t ref_off,
                            uint32_t D, uint32_t B, float omega, float eps) {
    struct { uint32_t D; float omega; float eps; } p = { D, omega, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_loopcd];
    [cmd->enc setBuffer:state->buf offset:final_off atIndex:0];
    [cmd->enc setBuffer:ref->buf offset:ref_off atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t B; uint32_t top_k; uint32_t tile_cap; } MoeGroupParams;
typedef struct { uint32_t D; uint32_t B; uint32_t top_k; } MoeReduceParams;

static void encode_moe_grouped(MetalCmd* cmd, id<MTLComputePipelineState> pso_gu, id<MTLComputePipelineState> pso_down,
                               MetalBuf* experts_base, size_t experts_off,
                               MetalBuf* expert_ids, MetalBuf* expert_w, MetalBuf* group_meta,
                               MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap, uint64_t blob_bytes) {
    MoeGroupParams gp = { B, top_k, 8u };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_group];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:expert_w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;
    const NSUInteger max_u = ((NSUInteger)B * (NSUInteger)top_k < 256u) ? ((NSUInteger)B * (NSUInteger)top_k) : 256u;

    [cmd->enc setComputePipelineState:pso_gu];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, max_u, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:pso_down];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, max_u, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    MoeReduceParams rp = { D, B, top_k };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_reduce];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:y_out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_moe_nvfp4_grouped(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                              MetalBuf* expert_ids, MetalBuf* expert_w, MetalBuf* group_meta,
                              MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                              uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                              float gate_cap, float up_cap, uint64_t blob_bytes) {
    encode_moe_grouped(cmd, cmd->mc->pso_moe_nvfp4_grp_gu, cmd->mc->pso_moe_nvfp4_grp_down,
                       experts_base, experts_off, expert_ids, expert_w, group_meta, x, h_mid, down_tmp, y_out,
                       D, N_ff, top_k, B, gate_cap, up_cap, blob_bytes);
}

void mc_cmd_moe_q8_0_grouped(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                             MetalBuf* expert_ids, MetalBuf* expert_w, MetalBuf* group_meta,
                             MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                             uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                             float gate_cap, float up_cap, uint64_t blob_bytes) {
    encode_moe_grouped(cmd, cmd->mc->pso_moe_q8_0_grp_gu, cmd->mc->pso_moe_q8_0_grp_down,
                       experts_base, experts_off, expert_ids, expert_w, group_meta, x, h_mid, down_tmp, y_out,
                       D, N_ff, top_k, B, gate_cap, up_cap, blob_bytes);
}

void mc_cmd_moe_wave(MetalCmd* cmd, int is_q8, MetalBuf* experts_base, size_t experts_off,
                     MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp,
                     uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t n_tiles,
                     float gate_cap, float up_cap, uint64_t blob_bytes) {
    if (n_tiles == 0) return;
    id<MTLComputePipelineState> pso_gu   = is_q8 ? cmd->mc->pso_moe_q8_0_grp_gu   : cmd->mc->pso_moe_nvfp4_grp_gu;
    id<MTLComputePipelineState> pso_down = is_q8 ? cmd->mc->pso_moe_q8_0_grp_down : cmd->mc->pso_moe_nvfp4_grp_down;
    MoeFusedParams p = { D, N_ff, top_k, gate_cap, up_cap, blob_bytes };
    const NSUInteger simds = 8;

    [cmd->enc setComputePipelineState:pso_gu];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:pso_down];
    [cmd->enc setBuffer:experts_base->buf offset:experts_off atIndex:0];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_reduce_rows(MetalCmd* cmd, MetalBuf* group_meta, MetalBuf* down_tmp, MetalBuf* y_out,
                            uint32_t D, uint32_t B, uint32_t top_k) {
    MoeReduceParams rp = { D, B, top_k };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_reduce];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:y_out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t D; uint32_t dest_stride; uint32_t msg_stride; uint32_t out_stride; } CtrlBatchParams;

void mc_cmd_ctrl_pair_norm_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                             MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                             MetalBuf* pair, uint32_t D, uint32_t B) {
    CtrlBatchParams p = { D, dest_stride, msg_stride, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_norm_b];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:pair->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void mc_cmd_ctrl_blend_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                         MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                         MetalBuf* gain, MetalBuf* forget, MetalBuf* out, size_t out_off, uint32_t out_stride,
                         uint32_t D, uint32_t B) {
    CtrlBatchParams p = { D, dest_stride, msg_stride, out_stride };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_blend_b];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:gain->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:forget->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct {
    uint32_t D;
    uint32_t dest_stride;
    uint32_t msg_stride;
    uint32_t out_stride;
    float eps;
} CtrlFusedParams;

typedef struct {
    uint32_t D;
    uint32_t dest_stride;
    uint32_t dest_is_full;
    uint32_t msg_stride;
    uint32_t out_slot_stride;
    uint32_t out_stride;
    float eps;
} CtrlFusedQkvParams;

static void encode_ctrl_par(MetalCmd* cmd, id<MTLBuffer> h64_buf,
                            MetalBuf* dest, size_t dest_off, uint32_t dest_stride, uint32_t dest_is_full,
                            MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                            MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                            MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                            MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                            MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                            MetalBuf* out, size_t out_off, uint32_t out_slot_stride, uint32_t out_stride,
                            uint32_t D, float eps, uint32_t B, uint32_t n_slots) {
    CtrlFusedQkvParams p = { D, dest_stride, dest_is_full, msg_stride, out_slot_stride, out_stride, eps };

    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_down_par];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:W_dn0->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:W_dn1->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:W_dn2->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:h64_buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(8, B, n_slots) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_blend_par];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:h64_buf offset:0 atIndex:2];
    [cmd->enc setBuffer:W_g0->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:W_g1->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:W_g2->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:W_f0->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:W_f1->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:W_f2->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:9];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:10];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, B, n_slots) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_norm_par];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:0];
    [cmd->enc setBuffer:norm0->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:norm1->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:norm2->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, n_slots) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_ctrl_fused_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                         MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                         MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                         MetalBuf* h64_scratch, MetalBuf* out, size_t out_off, uint32_t out_stride,
                         uint32_t D, float eps, uint32_t B) {
    id<MTLBuffer> h64_buf = h64_scratch ? h64_scratch->buf : cmd->mc->router_scratch;
    encode_ctrl_par(cmd, h64_buf,
                    dest, dest_off, dest_stride, 0u,
                    msg, msg_off, msg_stride,
                    W_dn, W_dn, W_dn,
                    W_g, W_g, W_g,
                    W_f, W_f, W_f,
                    norm_w, norm_w, norm_w,
                    out, out_off, 0u, out_stride,
                    D, eps, B, 1u);
}

void mc_cmd_ctrl_fused_legacy_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                                MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                                MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                                MetalBuf* h64_scratch, MetalBuf* out, size_t out_off, uint32_t out_stride,
                                uint32_t D, float eps, uint32_t B) {
    (void)h64_scratch;
    CtrlFusedParams p = { D, dest_stride, msg_stride, out_stride, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_fused_single_b];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:W_dn->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:W_g->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:W_f->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:norm_w->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:6];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

double mc_run_ctrl_fused_2pass_b(MetalCompute* mc, MetalBuf* dest, uint32_t dest_stride,
                                 MetalBuf* msg, uint32_t msg_stride,
                                 MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                                 MetalBuf* h64_scratch, MetalBuf* out, uint32_t out_stride,
                                 uint32_t D, float eps, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        CtrlFusedParams p = { D, dest_stride, msg_stride, out_stride, eps };
        [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_fused_down_b];
        [cmd->enc setBuffer:dest->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:msg->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:W_dn->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:h64_scratch->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_fused_blend_norm_b];
        [cmd->enc setBuffer:dest->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:msg->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:h64_scratch->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:W_g->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:W_f->buf offset:0 atIndex:4];
        [cmd->enc setBuffer:norm_w->buf offset:0 atIndex:5];
        [cmd->enc setBuffer:out->buf offset:0 atIndex:6];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

void mc_cmd_ctrl_fused_qkv_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride, uint32_t dest_is_full,
                             MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                             MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                             MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                             MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                             MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                             MetalBuf* out, size_t out_off, uint32_t out_slot_stride, uint32_t out_stride,
                             uint32_t D, float eps, uint32_t B) {
    encode_ctrl_par(cmd, cmd->mc->router_scratch,
                    dest, dest_off, dest_stride, dest_is_full,
                    msg, msg_off, msg_stride,
                    W_dn0, W_dn1, W_dn2,
                    W_g0, W_g1, W_g2,
                    W_f0, W_f1, W_f2,
                    norm0, norm1, norm2,
                    out, out_off, out_slot_stride, out_stride,
                    D, eps, B, 3u);
}

void mc_cmd_ctrl_fused_legacy_qkv_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride, uint32_t dest_is_full,
                                    MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                                    MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                                    MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                                    MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                                    MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                                    MetalBuf* out, size_t out_off, uint32_t out_slot_stride, uint32_t out_stride,
                                    uint32_t D, float eps, uint32_t B) {
    CtrlFusedQkvParams p = { D, dest_stride, dest_is_full, msg_stride, out_slot_stride, out_stride, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ctrl_fused_single_qkv_b];
    [cmd->enc setBuffer:dest->buf offset:dest_off atIndex:0];
    [cmd->enc setBuffer:msg->buf offset:msg_off atIndex:1];
    [cmd->enc setBuffer:W_dn0->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:W_dn1->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:W_dn2->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:W_g0->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:W_g1->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:W_g2->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:W_f0->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:W_f1->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:W_f2->buf offset:0 atIndex:10];
    [cmd->enc setBuffer:norm0->buf offset:0 atIndex:11];
    [cmd->enc setBuffer:norm1->buf offset:0 atIndex:12];
    [cmd->enc setBuffer:norm2->buf offset:0 atIndex:13];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:14];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:15];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(3, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

double mc_run_ctrl_fused_qkv_b(MetalCompute* mc, MetalBuf* dest, uint32_t dest_stride, uint32_t dest_is_full,
                               MetalBuf* msg, uint32_t msg_stride,
                               MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                               MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                               MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                               MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                               MetalBuf* out, uint32_t out_slot_stride, uint32_t out_stride,
                               uint32_t D, float eps, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_ctrl_fused_qkv_b(cmd, dest, 0, dest_stride, dest_is_full, msg, 0, msg_stride,
                                W_dn0, W_dn1, W_dn2, W_g0, W_g1, W_g2, W_f0, W_f1, W_f2,
                                norm0, norm1, norm2, out, 0, out_slot_stride, out_stride, D, eps, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

double mc_run_ctrl_fused_b(MetalCompute* mc, MetalBuf* dest, uint32_t dest_stride,
                           MetalBuf* msg, uint32_t msg_stride,
                           MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                           MetalBuf* h64_scratch, MetalBuf* out, uint32_t out_stride,
                           uint32_t D, float eps, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_ctrl_fused_b(cmd, dest, 0, dest_stride, msg, 0, msg_stride, W_dn, W_g, W_f, norm_w, h64_scratch, out, 0, out_stride, D, eps, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

static double run_gemv_mlx(MetalCompute* mc, id<MTLComputePipelineState> pso,
                           MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y,
                           uint32_t M, uint32_t K) {
    @autoreleasepool {
        GemvParams p = { M, K };
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:W->buf offset:0 atIndex:0];
        [enc setBuffer:sc->buf offset:0 atIndex:1];
        [enc setBuffer:bi->buf offset:0 atIndex:2];
        [enc setBuffer:x->buf offset:0 atIndex:3];
        [enc setBuffer:y->buf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        const NSUInteger simds = 8;
        [enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFTimeInterval gs = [cb GPUStartTime];
        CFTimeInterval ge = [cb GPUEndTime];
        return (ge > gs) ? ((ge - gs) * 1000.0) : 0.0;
    }
}

double mc_run_gemv_mlx_q3_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K) {
    return run_gemv_mlx(mc, mc->pso_mlx_q3_g64, W, sc, bi, x, y, M, K);
}

double mc_run_gemv_mlx_q6_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K) {
    return run_gemv_mlx(mc, mc->pso_mlx_q6_g64, W, sc, bi, x, y, M, K);
}

double mc_run_gemv_mlx_q8_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K) {
    return run_gemv_mlx(mc, mc->pso_mlx_q8_g64, W, sc, bi, x, y, M, K);
}

void mc_cmd_gemv_mlx_q6_g64_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    const NSUInteger simds = 8;
    if (B > 1) {
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q6_g64_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, (B + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    } else {
        GemvParams p = { M, K };
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q6_g64];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    }
}

void mc_cmd_gemv_mlx_q8_g64_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    const NSUInteger simds = 8;
    if (B >= 16) {
        mc_cmd_gemm_mlx_q8_g64_mma(cmd, W, sc, bi, x, x_off, y, y_off, M, K, B);
        return;
    } else if (B > 1) {
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q8_g64_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, (B + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    } else {
        GemvParams p = { M, K };
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q8_g64];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    }
}

static void encode_gemm_mlx_q8_g64_mma_off(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                                          MetalBuf* W, size_t w_off, MetalBuf* sc, size_t sc_off, MetalBuf* bi, size_t bi_off,
                                          MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off,
                                          uint32_t M, uint32_t K, uint32_t B) {
    if (M == 0 || B == 0) return;
    GemmQ8Params p = { M, K, B };
    [enc setComputePipelineState:mc->pso_mlx_q8_g64_mma];
    [enc setBuffer:W->buf offset:w_off atIndex:0];
    [enc setBuffer:sc->buf offset:sc_off atIndex:1];
    [enc setBuffer:bi->buf offset:bi_off atIndex:2];
    [enc setBuffer:x->buf offset:x_off atIndex:3];
    [enc setBuffer:y->buf offset:y_off atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct { uint32_t M; uint32_t K; uint32_t B; uint32_t mode; } FusedProjParams;

void mc_cmd_gemv_mlx_q8_g64_fused_proj_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi,
                                         MetalBuf* x_q, size_t xq_off, MetalBuf* x_k, size_t xk_off, MetalBuf* x_v, size_t xv_off,
                                         MetalBuf* y0, MetalBuf* y1, MetalBuf* y2, MetalBuf* y3, MetalBuf* y4, MetalBuf* y5,
                                         uint32_t M, uint32_t K, uint32_t B, uint32_t mode) {
    if (B >= 16) {
        const size_t row_w  = (size_t)K;
        const size_t row_sb = (size_t)(K >> 6) * sizeof(uint16_t);
        MetalBuf* xk_buf = x_k ? x_k : x_q;
        size_t xk_eff    = x_k ? xk_off : xq_off;
        MetalBuf* xv_buf = x_v ? x_v : x_q;
        size_t xv_eff    = x_v ? xv_off : xq_off;
        struct { uint32_t row0; uint32_t len; MetalBuf* x; size_t x_off; MetalBuf* y; } slices[6];
        int n_slices = 0;
        if (mode == 0) {
            slices[0] = (typeof(slices[0])){ 0,    3072,          x_q,    xq_off, y0 };
            slices[1] = (typeof(slices[0])){ 3072, 1024,          xk_buf, xk_eff, y1 };
            slices[2] = (typeof(slices[0])){ 4096, 1024,          xv_buf, xv_eff, y2 };
            slices[3] = (typeof(slices[0])){ 5120, 384,           x_q,    xq_off, y3 };
            slices[4] = (typeof(slices[0])){ 5504, 3072,          x_q,    xq_off, y4 };
            slices[5] = (typeof(slices[0])){ 8576, M - 8576u,     x_q,    xq_off, y5 };
            n_slices = 6;
        } else if (mode == 1) {
            slices[0] = (typeof(slices[0])){ 0,    3072,          x_q,    xq_off, y0 };
            slices[1] = (typeof(slices[0])){ 3072, 384,           x_q,    xq_off, y3 };
            slices[2] = (typeof(slices[0])){ 3456, 3072,          x_q,    xq_off, y4 };
            slices[3] = (typeof(slices[0])){ 6528, M - 6528u,     x_q,    xq_off, y5 };
            n_slices = 4;
        } else {
            slices[0] = (typeof(slices[0])){ 0,    1024,          x_q,    xq_off, y0 };
            slices[1] = (typeof(slices[0])){ 1024, M - 1024u,     x_q,    xq_off, y1 };
            n_slices = 2;
        }
        for (int i = 0; i < n_slices; ++i) {
            if (!slices[i].y || slices[i].len == 0) continue;
            size_t r0 = slices[i].row0;
            encode_gemm_mlx_q8_g64_mma_off(cmd->enc, cmd->mc,
                                           W, r0 * row_w, sc, r0 * row_sb, bi, r0 * row_sb,
                                           slices[i].x, slices[i].x_off, slices[i].y, 0,
                                           slices[i].len, K, B);
        }
        return;
    }
    const NSUInteger simds = 8;
    FusedProjParams p = { M, K, B, mode };
    if (B > 1) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q8_g64_fused_proj_b];
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q8_g64_fused_proj];
    }
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:x_q->buf offset:xq_off atIndex:3];
    [cmd->enc setBuffer:(x_k ? x_k->buf : x_q->buf) offset:(x_k ? xk_off : xq_off) atIndex:4];
    [cmd->enc setBuffer:(x_v ? x_v->buf : x_q->buf) offset:(x_v ? xv_off : xq_off) atIndex:5];
    [cmd->enc setBuffer:y0->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:(y1 ? y1->buf : y0->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:(y2 ? y2->buf : y0->buf) offset:0 atIndex:8];
    [cmd->enc setBuffer:(y3 ? y3->buf : y0->buf) offset:0 atIndex:9];
    [cmd->enc setBuffer:(y4 ? y4->buf : y0->buf) offset:0 atIndex:10];
    [cmd->enc setBuffer:(y5 ? y5->buf : y0->buf) offset:0 atIndex:11];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:12];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, (B > 1) ? ((B + 7) / 8) : 1, 1)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

typedef struct {
    uint32_t D;
    uint32_t N_ff;
    uint32_t top_k;
    uint32_t B;
    float gate_cap;
    float up_cap;
    uint32_t _pad0;
    uint32_t _pad1;
    uint64_t off_gate_w;
    uint64_t off_gate_s;
    uint64_t off_gate_b;
    uint64_t off_up_w;
    uint64_t off_up_s;
    uint64_t off_up_b;
    uint64_t off_down_w;
    uint64_t off_down_s;
    uint64_t off_down_b;
    uint64_t stride_w;
    uint64_t stride_sb;
} MoeMlxQ3Params;

double mc_run_moe_mlx_q3_fused(MetalCompute* mc, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* x, MetalBuf* h_mid, MetalBuf* y_out,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                               uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                               uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_w, uint64_t stride_sb) {
    @autoreleasepool {
        MoeMlxQ3Params p = {
            D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
            off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
            stride_w, stride_sb
        };
        const NSUInteger simds = 8;
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:mc->pso_moe_mlx_q3_gu];
        [enc setBuffer:buf->buf offset:0 atIndex:0];
        [enc setBuffer:slot_ids->buf offset:0 atIndex:1];
        [enc setBuffer:x->buf offset:0 atIndex:2];
        [enc setBuffer:h_mid->buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, B)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

        [enc setComputePipelineState:mc->pso_moe_mlx_q3_down];
        [enc setBuffer:buf->buf offset:0 atIndex:0];
        [enc setBuffer:slot_ids->buf offset:0 atIndex:1];
        [enc setBuffer:exp_w->buf offset:0 atIndex:2];
        [enc setBuffer:h_mid->buf offset:0 atIndex:3];
        [enc setBuffer:y_out->buf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, B, 1)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFTimeInterval gs = [cb GPUStartTime];
        CFTimeInterval ge = [cb GPUEndTime];
        return (ge > gs) ? ((ge - gs) * 1000.0) : 0.0;
    }
}

void mc_cmd_moe_mlx_q3_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                         MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                         uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                         float gate_cap, float up_cap,
                         uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                         uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                         uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                         uint64_t stride_w, uint64_t stride_sb) {
    MoeMlxQ3Params p = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w, stride_sb
    };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:(cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q3_gu_fp16 : cmd->mc->pso_moe_mlx_q3_gu)];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, B)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:(cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q3_down_fp16 : cmd->mc->pso_moe_mlx_q3_down)];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, B, 1)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_mlx_q3_grouped(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                               uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                               uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_w, uint64_t stride_sb) {
    MoeGroupParams gp = { B, top_k, (B >= 8u) ? 16u : 8u };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_group];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    MoeMlxQ3Params p = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w, stride_sb
    };
    const NSUInteger simds = 8;
    const NSUInteger max_u = ((NSUInteger)B * (NSUInteger)top_k < 256u) ? ((NSUInteger)B * (NSUInteger)top_k) : 256u;

    if (B >= 8) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q3_grp_gu_mma];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:x->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + 31) / 32, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q3_grp_down_mma];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 31) / 32, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q3_grp_gu];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:x->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q3_grp_down];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    }

    MoeReduceParams rp = { D, B, top_k };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_reduce];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:y_out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_moe_mlx_q2_aosoa_gu(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids,
                                MetalBuf* x, size_t x_off, MetalBuf* h_mid,
                                uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                                float gate_cap, float up_cap, uint64_t off_gu, uint64_t stride_gu) {
    MoeMlxQ3Params p = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gu, 0, 0, 0, 0, 0, 0, 0, 0,
        stride_gu, 0
    };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q2_aosoa_gu_fp16];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, B)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_mlx_q2_aosoa_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gu, uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2) {
    mc_cmd_moe_mlx_q2_aosoa_gu(cmd, buf, slot_ids, x, x_off, h_mid, D, N_ff, top_k, B, gate_cap, up_cap, off_gu, stride_gu);

    MoeMlxQ3Params p_dn = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        0, 0, 0, 0, 0, 0, off_dw, off_ds, off_db,
        stride_w_down, stride_sb
    };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:(w2_is_q2
        ? (cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q2_down_fp16 : cmd->mc->pso_moe_mlx_q2_down)
        : (cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q3_down_fp16 : cmd->mc->pso_moe_mlx_q3_down))];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, B, 1)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_mlx_q25_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                          MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                          float gate_cap, float up_cap,
                          uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                          uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                          uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                          uint64_t stride_w_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2) {
    MoeMlxQ3Params p_gu = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w_gu, stride_sb
    };
    MoeMlxQ3Params p_dn = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w_down, stride_sb
    };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:(cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q2_gu_fp16 : cmd->mc->pso_moe_mlx_q2_gu)];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p_gu length:sizeof(p_gu) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, B)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:(w2_is_q2
        ? (cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q2_down_fp16 : cmd->mc->pso_moe_mlx_q2_down)
        : (cmd->mc->fp16_moe ? cmd->mc->pso_moe_mlx_q3_down_fp16 : cmd->mc->pso_moe_mlx_q3_down))];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, B, 1)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_mlx_q25_lora_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                               uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                               uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_w_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2,
                               MetalBuf* expert_ids, MetalBuf* B1, MetalBuf* B3, MetalBuf* t1, MetalBuf* t3, uint32_t r) {
    MoeMlxQ3Params p_gu = {
        D, N_ff, top_k, B, gate_cap, up_cap, r, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w_gu, stride_sb
    };
    MoeMlxQ3Params p_dn = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w_down, stride_sb
    };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q2_gu_lora];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p_gu length:sizeof(p_gu) atIndex:4];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:B1->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:B3->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:t1->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:t3->buf offset:0 atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, top_k, B)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

    [cmd->enc setComputePipelineState:(w2_is_q2 ? cmd->mc->pso_moe_mlx_q2_down : cmd->mc->pso_moe_mlx_q3_down)];
    [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, B, 1)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

void mc_cmd_moe_lora_w2_a_reduce_b(MetalCmd* cmd, MetalBuf* A2, MetalBuf* expert_ids, MetalBuf* exp_w,
                                   MetalBuf* h_mid, MetalBuf* t2_out, uint32_t N_ff, uint32_t r, uint32_t top_k, uint32_t B) {
    uint32_t dims[4] = { N_ff, r, top_k, B };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_lora_w2_a_reduce];
    [cmd->enc setBuffer:A2->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:t2_out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:dims length:sizeof(dims) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(r, B, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_moe_mlx_q25_grouped(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                                MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                                uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                                float gate_cap, float up_cap,
                                uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                                uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                                uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                                uint64_t stride_w_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2) {
    MoeGroupParams gp = { B, top_k, (B >= 8u) ? 16u : 8u };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_group];
    [cmd->enc setBuffer:slot_ids->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:exp_w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    MoeMlxQ3Params p_gu = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w_gu, stride_sb
    };
    MoeMlxQ3Params p_dn = {
        D, N_ff, top_k, B, gate_cap, up_cap, 0, 0,
        off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
        stride_w_down, stride_sb
    };
    const NSUInteger simds = 8;
    const NSUInteger max_u = ((NSUInteger)B * (NSUInteger)top_k < 256u) ? ((NSUInteger)B * (NSUInteger)top_k) : 256u;

    if (B >= 8) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q2_grp_gu_mma];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:x->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p_gu length:sizeof(p_gu) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + 31) / 32, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [cmd->enc setComputePipelineState:(w2_is_q2 ? cmd->mc->pso_moe_mlx_q2_grp_down_mma : cmd->mc->pso_moe_mlx_q3_grp_down_mma)];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 31) / 32, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_moe_mlx_q2_grp_gu];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:x->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p_gu length:sizeof(p_gu) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + simds - 1) / simds, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];

        [cmd->enc setComputePipelineState:(w2_is_q2 ? cmd->mc->pso_moe_mlx_q2_grp_down : cmd->mc->pso_moe_mlx_q3_grp_down)];
        [cmd->enc setBuffer:buf->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((D + simds - 1) / simds, max_u, 1)
            threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
    }

    MoeReduceParams rp = { D, B, top_k };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_reduce];
    [cmd->enc setBuffer:group_meta->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:down_tmp->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:y_out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_gemv_bf16_add_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GemvParams p = { M, K };
    const NSUInteger simds = 8;
    [cmd->enc setComputePipelineState:cmd->mc->pso_bf16_add];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1)
        threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

double mc_run_gemm_mlx_q6_g64_b(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_gemv_mlx_q6_g64_b(cmd, W, sc, bi, x, 0, y, 0, M, K, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

double mc_run_gemm_mlx_q8_g64_b(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_gemv_mlx_q8_g64_b(cmd, W, sc, bi, x, 0, y, 0, M, K, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

void mc_cmd_attn_prepare_q8_off(MetalCmd* cmd, MetalBuf* yq, size_t yq_off, MetalBuf* yk, size_t yk_off,
                                MetalBuf* yv, size_t yv_off, MetalBuf* yr, size_t yr_off,
                                MetalBuf* k_taps, MetalBuf* v_taps,
                                MetalBuf* k_dt, size_t k_dt_off, MetalBuf* v_dt, size_t v_dt_off,
                                MetalBuf* q_scale, MetalBuf* r_scale,
                                MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                                MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                                MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                MetalBuf* q_out, size_t q_out_off, MetalBuf* r_out, size_t r_out_off,
                                uint32_t pos, uint32_t cap, uint32_t full,
                                float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps) {
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, 1 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_prep_q8];
    [cmd->enc setBuffer:yq->buf offset:yq_off atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:yk_off atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:yv_off atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:yr_off atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : yk->buf) offset:(k_dt ? k_dt_off : 0) atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : yv->buf) offset:(v_dt ? v_dt_off : 0) atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:14];
    [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:15];
    [cmd->enc setBuffer:q_out->buf offset:q_out_off atIndex:16];
    [cmd->enc setBuffer:r_out->buf offset:r_out_off atIndex:17];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:18];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_attn_quant_kernel(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                                     MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                     MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                                     MetalBuf* v_cache, size_t v_cache_off,
                                     MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                     MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                     BOOL use_prefill, BOOL is_q4) {
    if (use_prefill) {
        AttnPrefillParams p = { pos0, cap, window, B };
        [enc setComputePipelineState:(is_q4 ? mc->pso_attn_prefill_q4 : mc->pso_attn_prefill_q8)];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:r->buf offset:0 atIndex:1];
        [enc setBuffer:sink->buf offset:0 atIndex:2];
        [enc setBuffer:gate_attn->buf offset:0 atIndex:3];
        [enc setBuffer:rel_table->buf offset:0 atIndex:4];
        [enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
        [enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
        [enc setBuffer:k_scale->buf offset:k_scale_off atIndex:7];
        [enc setBuffer:v_scale->buf offset:v_scale_off atIndex:8];
        [enc setBuffer:out->buf offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(8, (B + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
    } else {
        AttnDecodeParams p = { pos0, cap, window };
        [enc setComputePipelineState:(is_q4 ? mc->pso_attn_dec_q4 : mc->pso_attn_dec_q8)];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:r->buf offset:0 atIndex:1];
        [enc setBuffer:sink->buf offset:0 atIndex:2];
        [enc setBuffer:gate_attn->buf offset:0 atIndex:3];
        [enc setBuffer:rel_table->buf offset:0 atIndex:4];
        [enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
        [enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
        [enc setBuffer:k_scale->buf offset:k_scale_off atIndex:7];
        [enc setBuffer:v_scale->buf offset:v_scale_off atIndex:8];
        [enc setBuffer:out->buf offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

static void encode_attn_q8_kernel(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                                  MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                  MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                                  MetalBuf* v_cache, size_t v_cache_off,
                                  MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                  MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                  BOOL use_prefill) {
    encode_attn_quant_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                             k_cache, k_cache_off, v_cache, v_cache_off,
                             k_scale, k_scale_off, v_scale, v_scale_off,
                             out, pos0, cap, window, B, use_prefill, NO);
}

static void cmd_attn_decode_quant_b(MetalCmd* cmd, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                    MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                                    MetalBuf* v_cache, size_t v_cache_off,
                                    MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                    MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                    BOOL is_q4) {
    if (B < 8u && ((window == 0u && pos0 >= 256u) || (window > 0u && pos0 >= 128u))) {
        AttnDecodeParams p = { pos0, cap, window };
        [cmd->enc setComputePipelineState:(is_q4 ? cmd->mc->pso_attn_splitk_q4_p1 : cmd->mc->pso_attn_splitk_q8_p1)];
        [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:r->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:sink->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:rel_table->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:4];
        [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:5];
        [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:6];
        [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:7];
        [cmd->enc setBuffer:cmd->mc->attn_splitk_scratch offset:0 atIndex:8];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(8 * 16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [cmd->enc setComputePipelineState:cmd->mc->pso_attn_splitk_reduce];
        [cmd->enc setBuffer:cmd->mc->attn_splitk_scratch offset:0 atIndex:0];
        [cmd->enc setBuffer:gate_attn->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    encode_attn_quant_kernel(cmd->enc, cmd->mc, q, r, sink, gate_attn, rel_table,
                             k_cache, k_cache_off, v_cache, v_cache_off,
                             k_scale, k_scale_off, v_scale, v_scale_off,
                             out, pos0, cap, window, B, B >= 8u, is_q4);
}

void mc_cmd_attn_decode_q8_b(MetalCmd* cmd, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                             MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                             MetalBuf* v_cache, size_t v_cache_off,
                             MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                             MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B) {
    cmd_attn_decode_quant_b(cmd, q, r, sink, gate_attn, rel_table,
                            k_cache, k_cache_off, v_cache, v_cache_off,
                            k_scale, k_scale_off, v_scale, v_scale_off,
                            out, pos0, cap, window, B, NO);
}

void mc_cmd_attn_decode_q4_b(MetalCmd* cmd, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                             MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                             MetalBuf* v_cache, size_t v_cache_off,
                             MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                             MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B) {
    cmd_attn_decode_quant_b(cmd, q, r, sink, gate_attn, rel_table,
                            k_cache, k_cache_off, v_cache, v_cache_off,
                            k_scale, k_scale_off, v_scale, v_scale_off,
                            out, pos0, cap, window, B, YES);
}

int mc_run_attn_splitk_compare(MetalCompute* mc, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                               MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache,
                               MetalBuf* k_scale, MetalBuf* v_scale,
                               MetalBuf* out_splitk, MetalBuf* out_single,
                               uint32_t pos0, uint32_t cap, uint32_t B, uint32_t is_q8,
                               uint32_t iters, double* out_splitk_ms, double* out_single_ms) {
    @autoreleasepool {
        if (!mc || iters == 0 || B > 8u) return -1;
        for (int pass = 0; pass < 2; ++pass) {
            BOOL use_sk = (pass == 0);
            MetalBuf* out_buf = use_sk ? out_splitk : out_single;
            for (uint32_t rep = 0; rep < 2; ++rep) {
                double t0 = now_ms();
                uint32_t n_it = (rep == 0) ? 1u : iters;
                id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t it = 0; it < n_it; ++it) {
                    if (is_q8) {
                        if (use_sk) {
                            AttnDecodeParams p = { pos0, cap, 0 };
                            [enc setComputePipelineState:mc->pso_attn_splitk_q8_p1];
                            [enc setBuffer:q->buf offset:0 atIndex:0];
                            [enc setBuffer:r->buf offset:0 atIndex:1];
                            [enc setBuffer:sink->buf offset:0 atIndex:2];
                            [enc setBuffer:rel_table->buf offset:0 atIndex:3];
                            [enc setBuffer:k_cache->buf offset:0 atIndex:4];
                            [enc setBuffer:v_cache->buf offset:0 atIndex:5];
                            [enc setBuffer:k_scale->buf offset:0 atIndex:6];
                            [enc setBuffer:v_scale->buf offset:0 atIndex:7];
                            [enc setBuffer:mc->attn_splitk_scratch offset:0 atIndex:8];
                            [enc setBytes:&p length:sizeof(p) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(8 * 16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc setComputePipelineState:mc->pso_attn_splitk_reduce];
                            [enc setBuffer:mc->attn_splitk_scratch offset:0 atIndex:0];
                            [enc setBuffer:gate_attn->buf offset:0 atIndex:1];
                            [enc setBuffer:out_buf->buf offset:0 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            encode_attn_q8_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                                                  k_cache, 0, v_cache, 0, k_scale, 0, v_scale, 0,
                                                  out_buf, pos0, cap, 0, B, NO);
                        }
                    } else {
                        encode_attn_f16_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                                               k_cache, 0, v_cache, 0, out_buf, pos0, cap, 0, B, use_sk ? 2 : 0);
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -1;
                if (rep == 1) {
                    double dt = (now_ms() - t0) / (double)iters;
                    if (use_sk && out_splitk_ms) *out_splitk_ms = dt;
                    if (!use_sk && out_single_ms) *out_single_ms = dt;
                }
            }
        }
        return 0;
    }
}

int mc_run_attn_prefill_q8_compare(MetalCompute* mc, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                   MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache,
                                   MetalBuf* k_scale, MetalBuf* v_scale,
                                   MetalBuf* out_prefill, MetalBuf* out_decode,
                                   uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                   uint32_t iters, double* out_prefill_ms, double* out_decode_ms) {
    @autoreleasepool {
        if (!mc || iters == 0) return -1;
        // Warmup
        for (int pass = 0; pass < 2; ++pass) {
            BOOL use_prefill = (pass == 0);
            MetalBuf* out_buf = use_prefill ? out_prefill : out_decode;
            {
                id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_attn_q8_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                                      k_cache, 0, v_cache, 0, k_scale, 0, v_scale, 0,
                                      out_buf, pos0, cap, window, B, use_prefill);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "[mc_run_attn_prefill_q8_compare] warmup err: %s\n", cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                    return -1;
                }
            }
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t it = 0; it < iters; ++it) {
                encode_attn_q8_kernel(enc, mc, q, r, sink, gate_attn, rel_table,
                                      k_cache, 0, v_cache, 0, k_scale, 0, v_scale, 0,
                                      out_buf, pos0, cap, window, B, use_prefill);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt = (now_ms() - t0) / (double)iters;
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "[mc_run_attn_prefill_q8_compare] run err: %s\n", cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return -1;
            }
            if (use_prefill && out_prefill_ms) *out_prefill_ms = dt;
            if (!use_prefill && out_decode_ms) *out_decode_ms = dt;
        }
        return 0;
    }
}

double mc_run_attn_q8(MetalCompute* mc, MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                      MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                      MetalBuf* q_scale, MetalBuf* r_scale, MetalBuf* k_ring, MetalBuf* v_ring,
                      MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* k_scale, MetalBuf* v_scale,
                      MetalBuf* q_out, MetalBuf* r_out, MetalBuf* sink, MetalBuf* gate_attn,
                      MetalBuf* rel_table, MetalBuf* out,
                      uint32_t pos, uint32_t cap, uint32_t full,
                      float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_attn_prepare_q8_off(cmd, yq, 0, yk, 0, yv, 0, yr, 0, k_taps, v_taps, k_dt, 0, v_dt, 0,
                                   q_scale, r_scale, k_ring, 0, v_ring, 0, k_cache, 0, v_cache, 0,
                                   k_scale, 0, v_scale, 0, q_out, 0, r_out, 0,
                                   pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps);
        mc_cmd_attn_decode_q8_b(cmd, q_out, r_out, sink, gate_attn, rel_table,
                                k_cache, 0, v_cache, 0, k_scale, 0, v_scale, 0,
                                out, pos, cap, full ? 0 : 1024, 1);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

double mc_run_moe_mlx_q3_grouped(MetalCompute* mc, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                                 MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                                 uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                                 float gate_cap, float up_cap,
                                 uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                                 uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                                 uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                                 uint64_t stride_w, uint64_t stride_sb) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_moe_mlx_q3_grouped(cmd, buf, slot_ids, exp_w, group_meta, x, h_mid, down_tmp, y_out,
                                  D, N_ff, top_k, B, gate_cap, up_cap,
                                  off_gw, off_gs, off_gb, off_uw, off_us, off_ub, off_dw, off_ds, off_db,
                                  stride_w, stride_sb);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

void mc_cmd_rmsnorm_strided_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off,
                              uint32_t N, uint32_t in_stride, float eps, uint32_t has_weight, uint32_t B) {
    RmsNormParams p = { N, eps, has_weight, in_stride };
    [cmd->enc setComputePipelineState:cmd->mc->pso_rmsnorm];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:(w ? w->buf : x->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void mc_cmd_attnres_mix_b(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries, MetalBuf* out, size_t out_off,
                          uint32_t D, uint32_t n_states, uint32_t n_q, float eps, const uint32_t* state_offsets, uint32_t B) {
    AttnResParams p = {0};
    p.D = D; p.n_states = n_states; p.n_q = n_q; p.eps = eps;
    for (uint32_t i = 0; i < n_states && i < 8; ++i) p.state_offsets[i] = state_offsets[i];
    [cmd->enc setComputePipelineState:cmd->mc->pso_attnres];
    [cmd->enc setBuffer:state_pool->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:queries->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_q, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct {
    uint32_t D;
    uint32_t n_states;
    uint32_t n_q;
    uint32_t out_q_stride;
    float eps;
    uint32_t state_offsets[8];
} AttnResNormParams;

void mc_cmd_attnres_mix_rmsnorm_b(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries,
                                  MetalBuf* w0, MetalBuf* w1, MetalBuf* w2,
                                  MetalBuf* out, size_t out_off, uint32_t out_q_stride,
                                  uint32_t D, uint32_t n_states, uint32_t n_q, float eps,
                                  const uint32_t* state_offsets, uint32_t B) {
    AttnResNormParams p = {0};
    p.D = D; p.n_states = n_states; p.n_q = n_q; p.out_q_stride = out_q_stride; p.eps = eps;
    for (uint32_t i = 0; i < n_states && i < 8; ++i) p.state_offsets[i] = state_offsets[i];
    [cmd->enc setComputePipelineState:cmd->mc->pso_attnres_mix_rmsnorm];
    [cmd->enc setBuffer:state_pool->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:queries->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:w0->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:w1->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:w2->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_q, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

double mc_run_attnres_mix_rmsnorm_b(MetalCompute* mc, MetalBuf* state_pool, MetalBuf* queries,
                                    MetalBuf* w0, MetalBuf* w1, MetalBuf* w2,
                                    MetalBuf* out, uint32_t out_q_stride,
                                    uint32_t D, uint32_t n_states, uint32_t n_q, float eps,
                                    const uint32_t* state_offsets, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_attnres_mix_rmsnorm_b(cmd, state_pool, queries, w0, w1, w2, out, 0, out_q_stride, D, n_states, n_q, eps, state_offsets, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

void mc_cmd_post_conv_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* taps, MetalBuf* ring, size_t ring_off,
                        MetalBuf* resid, size_t resid_off, MetalBuf* out, size_t out_off,
                        uint32_t D, uint32_t pos, uint32_t has_resid, uint32_t B) {
    if (B == 0) return;
    PostConvParams p = { D, pos, has_resid, B };
    if (B == 1) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_post_conv];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
        [cmd->enc setBuffer:taps->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:ring->buf offset:ring_off atIndex:2];
        [cmd->enc setBuffer:(resid ? resid->buf : x->buf) offset:(resid ? resid_off : 0) atIndex:3];
        [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:cmd->mc->pso_post_conv_par];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:taps->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ring->buf offset:ring_off atIndex:2];
    [cmd->enc setBuffer:(resid ? resid->buf : x->buf) offset:(resid ? resid_off : 0) atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t n_ring = (B > 16u) ? 16u : B;
    [cmd->enc setComputePipelineState:cmd->mc->pso_post_conv_ring_write];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:ring->buf offset:ring_off atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, n_ring, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_prepare_b(MetalCmd* cmd,
                           MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                           MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                           MetalBuf* q_scale, MetalBuf* r_scale,
                           MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                           MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                           MetalBuf* q_out, MetalBuf* r_out,
                           uint32_t pos, uint32_t cap, uint32_t full,
                           float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B) {
    if (B == 0) return;
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, B };
    [cmd->enc setComputePipelineState:(B == 1 ? cmd->mc->pso_attn_prep : cmd->mc->pso_attn_prep_par)];
    [cmd->enc setBuffer:yq->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : k_taps->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : v_taps->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:14];
    [cmd->enc setBuffer:r_out->buf offset:0 atIndex:15];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:16];
    if (B == 1) {
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t n_ring = (B > 16u) ? 16u : B;
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_ring_write];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:2];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, n_ring, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void cmd_attn_prepare_quant_b(MetalCmd* cmd,
                                     MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                                     MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                                     MetalBuf* q_scale, MetalBuf* r_scale,
                                     MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                                     MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                                     MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                     MetalBuf* q_out, MetalBuf* r_out,
                                     uint32_t pos, uint32_t cap, uint32_t full,
                                     float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps,
                                     uint32_t B, BOOL is_q4) {
    if (B == 0) return;
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, B };
    id<MTLComputePipelineState> pso_single = is_q4 ? cmd->mc->pso_attn_prep_q4 : cmd->mc->pso_attn_prep_q8;
    id<MTLComputePipelineState> pso_par    = is_q4 ? cmd->mc->pso_attn_prep_q4_par : cmd->mc->pso_attn_prep_q8_par;
    [cmd->enc setComputePipelineState:(B == 1 ? pso_single : pso_par)];
    [cmd->enc setBuffer:yq->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : yk->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : yv->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:14];
    [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:15];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:16];
    [cmd->enc setBuffer:r_out->buf offset:0 atIndex:17];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:18];
    if (B == 1) {
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t n_ring = (B > 16u) ? 16u : B;
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_ring_write];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:2];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, n_ring, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_prepare_k4v2_b(MetalCmd* cmd,
                                MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                                MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                                MetalBuf* q_scale, MetalBuf* r_scale,
                                MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                                MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                                MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                MetalBuf* q_out, MetalBuf* r_out,
                                uint32_t pos, uint32_t cap, uint32_t full,
                                float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B) {
    if (B == 0) return;
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, B };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_prep_k4v2];
    [cmd->enc setBuffer:yq->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : yk->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : yv->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:14];
    [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:15];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:16];
    [cmd->enc setBuffer:r_out->buf offset:0 atIndex:17];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:18];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_decode_k4v2_b(MetalCmd* cmd,
                               MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                               MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                               MetalBuf* v_cache, size_t v_cache_off, MetalBuf* k_scale, size_t k_scale_off,
                               MetalBuf* v_scale, size_t v_scale_off, MetalBuf* out,
                               uint32_t pos, uint32_t cap, uint32_t window, uint32_t B) {
    if (B == 0) return;
    AttnDecodeParams p = { pos, cap, window };
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_dec_k4v2];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:r->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:sink->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:gate_attn->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:rel_table->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:8];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:9];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:10];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

typedef struct {
    uint32_t B;
    int32_t  parent[8];
    uint32_t depth[8];
    uint32_t anc_mask[8];
} TreeSpecMetaC;

static TreeSpecMetaC make_tree_meta(uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8) {
    TreeSpecMetaC tr;
    tr.B = B;
    for (int i = 0; i < 8; ++i) {
        tr.parent[i] = parent8[i];
        tr.depth[i] = depth8[i];
        tr.anc_mask[i] = mask8[i];
    }
    return tr;
}

void mc_cmd_post_conv_tree(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* taps,
                           MetalBuf* ring, size_t ring_off, MetalBuf* resid, size_t resid_off,
                           MetalBuf* out, size_t out_off, MetalBuf* hist, size_t hist_off,
                           uint32_t D, uint32_t pos, uint32_t has_resid,
                           uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8) {
    if (B == 0) return;
    PostConvParams p = { D, pos, has_resid, B };
    TreeSpecMetaC tr = make_tree_meta(B, parent8, depth8, mask8);
    [cmd->enc setComputePipelineState:cmd->mc->pso_post_conv_tree];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:taps->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ring->buf offset:ring_off atIndex:2];
    [cmd->enc setBuffer:(resid ? resid->buf : x->buf) offset:(resid ? resid_off : x_off) atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:4];
    [cmd->enc setBuffer:hist->buf offset:hist_off atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc setBytes:&tr length:sizeof(tr) atIndex:7];
    [cmd->enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_prepare_q8_tree(MetalCmd* cmd,
                                 MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                                 MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                                 MetalBuf* q_scale, MetalBuf* r_scale,
                                 MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                                 MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                                 MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                 MetalBuf* q_out, MetalBuf* r_out,
                                 MetalBuf* k_hist, size_t k_hist_off, MetalBuf* v_hist, size_t v_hist_off,
                                 uint32_t pos, uint32_t cap, uint32_t full,
                                 float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps,
                                 uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8) {
    if (B == 0) return;
    AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, B };
    TreeSpecMetaC tr = make_tree_meta(B, parent8, depth8, mask8);
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_prep_q8_tree];
    [cmd->enc setBuffer:yq->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:yk->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:yv->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:yr->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_taps->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:v_taps->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:(k_dt ? k_dt->buf : yk->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:(v_dt ? v_dt->buf : yv->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:q_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:r_scale->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:k_ring->buf offset:k_ring_off atIndex:10];
    [cmd->enc setBuffer:v_ring->buf offset:v_ring_off atIndex:11];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:12];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:13];
    [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:14];
    [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:15];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:16];
    [cmd->enc setBuffer:r_out->buf offset:0 atIndex:17];
    [cmd->enc setBuffer:k_hist->buf offset:k_hist_off atIndex:18];
    [cmd->enc setBuffer:v_hist->buf offset:v_hist_off atIndex:19];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:20];
    [cmd->enc setBytes:&tr length:sizeof(tr) atIndex:21];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_attn_decode_q8_tree(MetalCmd* cmd,
                                MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                                MetalBuf* v_cache, size_t v_cache_off,
                                MetalBuf* k_scale, size_t k_scale_off,
                                MetalBuf* v_scale, size_t v_scale_off,
                                MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window,
                                uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8) {
    if (B == 0) return;
    AttnDecodeParams p = { pos0, cap, window };
    TreeSpecMetaC tr = make_tree_meta(B, parent8, depth8, mask8);
    [cmd->enc setComputePipelineState:cmd->mc->pso_attn_dec_q8_tree];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:r->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:sink->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:gate_attn->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:rel_table->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_cache->buf offset:k_cache_off atIndex:5];
    [cmd->enc setBuffer:v_cache->buf offset:v_cache_off atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:k_scale_off atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:v_scale_off atIndex:8];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:9];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:10];
    [cmd->enc setBytes:&tr length:sizeof(tr) atIndex:11];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(24, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_attn_prepare_q8_b(MetalCmd* cmd,
                              MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                              MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                              MetalBuf* q_scale, MetalBuf* r_scale,
                              MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                              MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                              MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                              MetalBuf* q_out, MetalBuf* r_out,
                              uint32_t pos, uint32_t cap, uint32_t full,
                              float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B) {
    cmd_attn_prepare_quant_b(cmd, yq, yk, yv, yr, k_taps, v_taps, k_dt, v_dt,
                             q_scale, r_scale, k_ring, k_ring_off, v_ring, v_ring_off,
                             k_cache, k_cache_off, v_cache, v_cache_off,
                             k_scale, k_scale_off, v_scale, v_scale_off,
                             q_out, r_out, pos, cap, full,
                             qk_clip, rel_clip, log_floor, log_alpha, eps, B, NO);
}

void mc_cmd_attn_prepare_q4_b(MetalCmd* cmd,
                              MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                              MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                              MetalBuf* q_scale, MetalBuf* r_scale,
                              MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                              MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                              MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                              MetalBuf* q_out, MetalBuf* r_out,
                              uint32_t pos, uint32_t cap, uint32_t full,
                              float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B) {
    cmd_attn_prepare_quant_b(cmd, yq, yk, yv, yr, k_taps, v_taps, k_dt, v_dt,
                             q_scale, r_scale, k_ring, k_ring_off, v_ring, v_ring_off,
                             k_cache, k_cache_off, v_cache, v_cache_off,
                             k_scale, k_scale_off, v_scale, v_scale_off,
                             q_out, r_out, pos, cap, full,
                             qk_clip, rel_clip, log_floor, log_alpha, eps, B, YES);
}

typedef struct { uint32_t V; uint32_t compute_conf; } ArgmaxParams;
typedef struct { uint32_t V; uint32_t compute_conf; uint32_t S; float softcap; } ArgmaxSplitParams;

static void encode_argmax_conf(id<MTLComputeCommandEncoder> enc, MetalCompute* mc,
                               MetalBuf* logits, MetalBuf* out_ids, size_t ids_off,
                               MetalBuf* out_confs, size_t confs_off,
                               uint32_t V, uint32_t B, uint32_t compute_conf, float softcap) {
    if (B <= 128u) {
        const uint32_t S = 32u;
        ArgmaxSplitParams p = { V, compute_conf, S, softcap };
        [enc setComputePipelineState:mc->pso_argmax_pass1];
        [enc setBuffer:logits->buf offset:0 atIndex:0];
        [enc setBuffer:mc->argmax_scratch offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(S, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:mc->pso_argmax_pass2];
        [enc setBuffer:mc->argmax_scratch offset:0 atIndex:0];
        [enc setBuffer:out_ids->buf offset:ids_off atIndex:1];
        [enc setBuffer:out_confs->buf offset:confs_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        if (softcap > 0.0f) {
            uint32_t N = V * B;
            struct { uint32_t N; float cap; } lp = { N, softcap };
            [enc setComputePipelineState:mc->pso_logit_softcap];
            [enc setBuffer:logits->buf offset:0 atIndex:0];
            [enc setBytes:&lp length:sizeof(lp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ArgmaxParams p = { V, compute_conf };
        [enc setComputePipelineState:mc->pso_argmax_conf];
        [enc setBuffer:logits->buf offset:0 atIndex:0];
        [enc setBuffer:out_ids->buf offset:ids_off atIndex:1];
        [enc setBuffer:out_confs->buf offset:confs_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void mc_cmd_argmax_conf(MetalCmd* cmd, MetalBuf* logits, MetalBuf* out_ids, size_t ids_off, MetalBuf* out_confs, size_t confs_off, uint32_t V, uint32_t B, uint32_t compute_conf) {
    encode_argmax_conf(cmd->enc, cmd->mc, logits, out_ids, ids_off, out_confs, confs_off, V, B, compute_conf, 0.0f);
}

void mc_cmd_argmax_conf_softcap(MetalCmd* cmd, MetalBuf* logits, MetalBuf* out_ids, size_t ids_off, MetalBuf* out_confs, size_t confs_off, uint32_t V, uint32_t B, uint32_t compute_conf, float softcap) {
    encode_argmax_conf(cmd->enc, cmd->mc, logits, out_ids, ids_off, out_confs, confs_off, V, B, compute_conf, softcap);
}

void mc_run_argmax_conf(MetalCompute* mc, MetalBuf* logits, MetalBuf* out_ids, MetalBuf* out_confs, uint32_t V, uint32_t B, uint32_t compute_conf) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_argmax_conf(enc, mc, logits, out_ids, 0, out_confs, 0, V, B, compute_conf, 0.0f);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

int mc_run_argmax_conf_bench(MetalCompute* mc, MetalBuf* logits, MetalBuf* out_ids, MetalBuf* out_confs,
                             uint32_t V, uint32_t B, uint32_t compute_conf, uint32_t iters,
                             double* out_split_ms, double* out_single_ms) {
    @autoreleasepool {
        // Warmup
        mc_run_argmax_conf(mc, logits, out_ids, out_confs, V, B, compute_conf);

        double t0 = now_ms();
        id<MTLCommandBuffer> cb1 = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
        for (uint32_t i = 0; i < iters; ++i) {
            encode_argmax_conf(enc1, mc, logits, out_ids, 0, out_confs, 0, V, B, compute_conf, 0.0f);
        }
        [enc1 endEncoding];
        [cb1 commit];
        [cb1 waitUntilCompleted];
        if ([cb1 status] != MTLCommandBufferStatusCompleted) return -1;
        if (out_split_ms) *out_split_ms = (now_ms() - t0) / (double)iters;

        ArgmaxParams p = { V, compute_conf };
        double t1 = now_ms();
        id<MTLCommandBuffer> cb2 = [mc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc2 setComputePipelineState:mc->pso_argmax_conf];
            [enc2 setBuffer:logits->buf offset:0 atIndex:0];
            [enc2 setBuffer:out_ids->buf offset:0 atIndex:1];
            [enc2 setBuffer:out_confs->buf offset:0 atIndex:2];
            [enc2 setBytes:&p length:sizeof(p) atIndex:3];
            [enc2 dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        if ([cb2 status] != MTLCommandBufferStatusCompleted) return -1;
        if (out_single_ms) *out_single_ms = (now_ms() - t1) / (double)iters;
        return 0;
    }
}

uint8_t* mc_decode_image_rgba(const uint8_t* data, size_t len, uint32_t* out_w, uint32_t* out_h) {
    (void)data; (void)len; (void)out_w; (void)out_h;
    return NULL;
}

void mc_free_rgba(uint8_t* ptr) {
    free(ptr);
}

typedef struct {
    uint32_t N;
    uint32_t D;
    uint32_t n_heads;
    uint32_t head_dim;
    float eps;
    float theta;
} VitParams;

void mc_cmd_vit_layernorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* w_bf16, MetalBuf* b_bf16, MetalBuf* out, uint32_t N, uint32_t D, float eps) {
    VitParams p = { N, D, 0, 0, eps, 0.0f };
    [cmd->enc setComputePipelineState:cmd->mc->pso_vit_ln];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w_bf16->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:b_bf16->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_vit_add_bias_bf16(MetalCmd* cmd, MetalBuf* y, MetalBuf* b_bf16, uint32_t N, uint32_t D) {
    VitParams p = { N, D, 0, 0, 0.0f, 0.0f };
    uint32_t total = N * D;
    [cmd->enc setComputePipelineState:cmd->mc->pso_vit_add_bias];
    [cmd->enc setBuffer:y->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:b_bf16->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_vit_rope_2d(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* pos_hw, uint32_t N, uint32_t n_heads, uint32_t head_dim, float theta) {
    VitParams p = { N, 0, n_heads, head_dim, 0.0f, theta };
    [cmd->enc setComputePipelineState:cmd->mc->pso_vit_rope2d];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos_hw->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_vit_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* v, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    VitParams p = { N, 0, n_heads, head_dim, 0.0f, 0.0f };
    BOOL use_mma = (head_dim == 64u && N >= 32u);
    [cmd->enc setComputePipelineState:(use_mma ? cmd->mc->pso_vit_attn_mma : cmd->mc->pso_vit_attn)];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    if (use_mma) {
        [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void mc_cmd_vit_gelu(MetalCmd* cmd, MetalBuf* x, uint32_t count) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_vit_gelu];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBytes:&count length:sizeof(count) atIndex:1];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((count + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_vit_layerscale_resid(MetalCmd* cmd, MetalBuf* resid, MetalBuf* x, MetalBuf* gamma_bf16, uint32_t N, uint32_t D) {
    VitParams p = { N, D, 0, 0, 0.0f, 0.0f };
    uint32_t total = N * D;
    [cmd->enc setComputePipelineState:cmd->mc->pso_vit_ls_resid];
    [cmd->enc setBuffer:resid->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:gamma_bf16->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct {
    uint32_t M;
    uint32_t K;
    uint32_t B;
    uint32_t _pad;
} GgufGemvParams;

typedef struct {
    uint32_t D;
    uint32_t N_ff;
    uint32_t top_k;
    uint32_t B;
    float gate_cap;
    float up_cap;
    uint32_t ggml_type;
    uint32_t has_scale;
    uint64_t row_bytes;
    uint64_t exp_bytes;
} GgufMoeParams;

void mc_cmd_gemv_q4_k_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    if (B >= 16u && (K & 255u) == 0u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_q4_k_mma];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:cmd->mc->pso_q4_k_b];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, (B + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q4_k_v4(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q4_k_v4];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q4_k_fast(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q4_k_fast];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q4_k_fast_b24(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q4_k_fast_b24];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q6_k_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    if (B >= 16u && (K & 255u) == 0u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_q6_k_mma];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:(B == 1u ? cmd->mc->pso_q6_k_v4 : cmd->mc->pso_q6_k_b)];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, B == 1u ? 1u : (B + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q6_k_fast(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q6_k_fast];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q6_k_fast_b24(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q6_k_fast_b24];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q5_k_fast_b2(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q5_k_fast_b2];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q5_k_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:(B == 1u ? cmd->mc->pso_q5_k_v4 : cmd->mc->pso_q5_k_b)];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, B == 1u ? 1u : (B + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_q5_k_fast(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_q5_k_fast];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_f32_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GgufGemvParams p = { M, K, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_f32_b];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(M, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t N; float scale; uint32_t _pad0; uint32_t _pad1; } VecScaleParams;

void mc_cmd_vec_scale(MetalCmd* cmd, MetalBuf* x, size_t x_off, float scale, uint32_t N) {
    VecScaleParams p = { N, scale, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_vec_scale];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:1];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t N; uint32_t B; uint32_t _pad0; uint32_t _pad1; } VecScaleSigParams;

void mc_cmd_vec_scale_sigmoid_rows(MetalCmd* cmd, MetalBuf* x, MetalBuf* gate, uint32_t N, uint32_t B) {
    VecScaleSigParams p = { N, B, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_vec_scale_sig_rows];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_swiglu_scale_sigmoid(MetalCmd* cmd, MetalBuf* gate, MetalBuf* up, MetalBuf* shgate, MetalBuf* out, uint32_t N, uint32_t B) {
    VecScaleSigParams p = { N, B, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_swiglu_scale_sig];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:up->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:shgate->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// --- qwen4exp primitives (docs/QWEN4_PORT_PLAN.md Appendix A) ---
typedef struct { uint32_t D; uint32_t hc; float inv_hc; float eps; } HcParams;
typedef struct { uint32_t n_heads; uint32_t row_dim; uint32_t row_bytes; uint32_t _pad; } PleGatherParams;

void mc_cmd_hc_norm(MetalCmd* cmd, MetalBuf* x, MetalBuf* gamma, MetalBuf* out, uint32_t D, uint32_t hc, float eps, uint32_t rows) {
    HcParams p = { D, hc, 1.0f / (float)hc, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_norm];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:gamma->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_hc_lo_silu(MetalCmd* cmd, MetalBuf* raw, MetalBuf* out, uint32_t N, uint32_t hc) {
    HcParams p = { N, hc, 1.0f / (float)hc, 0.0f }; // D field = element count for the bounds check
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_lo_silu];
    [cmd->enc setBuffer:raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t rank; uint32_t hc; uint32_t B; float inv_hc; } HcSplitParams;

void mc_cmd_hc_split_lo_silu(MetalCmd* cmd, MetalBuf* loinj, MetalBuf* lo, MetalBuf* inj, uint32_t rank, uint32_t hc, uint32_t B) {
    HcSplitParams p = { rank, hc, B, 1.0f / (float)hc };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_split_lo_silu];
    [cmd->enc setBuffer:loinj->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:lo->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:inj->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_hc_mix(MetalCmd* cmd, MetalBuf* xn, MetalBuf* gate, MetalBuf* mixed, uint32_t D, uint32_t hc, uint32_t B) {
    HcParams p = { D, hc, 1.0f / (float)hc, 0.0f };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_mix];
    [cmd->enc setBuffer:xn->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:mixed->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_hc_combine(MetalCmd* cmd, MetalBuf* streams, MetalBuf* out, MetalBuf* inj_raw, uint32_t D, uint32_t hc, uint32_t B) {
    HcParams p = { D, hc, 1.0f / (float)hc, 0.0f };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_combine];
    [cmd->enc setBuffer:streams->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:inj_raw->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_hc_combine_add2_off(MetalCmd* cmd, MetalBuf* streams, size_t streams_off, MetalBuf* a, MetalBuf* b_vec, MetalBuf* inj_raw, uint32_t D, uint32_t hc, uint32_t B) {
    HcParams p = { D, hc, 1.0f / (float)hc, 0.0f };
    [cmd->enc setComputePipelineState:cmd->mc->pso_hc_combine_add2];
    [cmd->enc setBuffer:streams->buf offset:streams_off atIndex:0];
    [cmd->enc setBuffer:a->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:b_vec->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:inj_raw->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_hc_combine_add2(MetalCmd* cmd, MetalBuf* streams, MetalBuf* a, MetalBuf* b_vec, MetalBuf* inj_raw, uint32_t D, uint32_t hc, uint32_t B) {
    mc_cmd_hc_combine_add2_off(cmd, streams, 0, a, b_vec, inj_raw, D, hc, B);
}

void mc_cmd_ple_gather(MetalCmd* cmd, MetalBuf* table, MetalBuf* row_ids, MetalBuf* out, uint32_t n_heads, uint32_t row_dim, uint32_t row_bytes) {
    PleGatherParams p = { n_heads, row_dim, row_bytes, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ple_gather];
    [cmd->enc setBuffer:table->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:row_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(row_dim, 1, 1)];
}

typedef struct { uint32_t K; uint32_t n_expert; uint32_t top_k; float scale; } RouterSoftmaxParams;

void mc_cmd_moe_route_softmax_top8(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* out_ids, MetalBuf* out_w, uint32_t K, uint32_t n_expert, uint32_t top_k, float scale, uint32_t B) {
    RouterSoftmaxParams p = { K, n_expert, top_k, scale };
    if (B <= 128u && n_expert <= 256u && (K & 3u) == 0u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_gemv];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((n_expert + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_select];
        [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:0];
        [cmd->enc setBuffer:out_ids->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:out_w->buf offset:0 atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out_ids->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_w->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// bf16 variant: W holds n_expert*K bf16 weights (2 B each). Same dispatch
// shape as mc_cmd_moe_route_softmax_top8; pass 2 (select) is dtype-agnostic.
void mc_cmd_moe_route_softmax_top8_bf16(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* out_ids, MetalBuf* out_w, uint32_t K, uint32_t n_expert, uint32_t top_k, float scale, uint32_t B) {
    RouterSoftmaxParams p = { K, n_expert, top_k, scale };
    if (B <= 128u && n_expert <= 256u && (K & 3u) == 0u) {
        if (B >= 16u && n_expert == 256u && (K & 31u) == 0u) {
            GemmQ8Params mp = { 256u, K, B };
            [cmd->enc setComputePipelineState:cmd->mc->pso_bf16_mma];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:2];
            [cmd->enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(8, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_gemv_bf16];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:2];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
            [cmd->enc dispatchThreadgroups:MTLSizeMake((n_expert + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_select];
        [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:0];
        [cmd->enc setBuffer:out_ids->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:out_w->buf offset:0 atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_bf16];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out_ids->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_w->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_moe_route_softmax_top8_bf16_shgate(MetalCmd* cmd, MetalBuf* W, MetalBuf* W_shgate, MetalBuf* x, MetalBuf* out_ids, MetalBuf* out_w, MetalBuf* out_shgate, uint32_t K, uint32_t n_expert, uint32_t top_k, float scale, uint32_t B) {
    RouterSoftmaxParams p = { K, n_expert, top_k, scale };
    if (B <= 128u && n_expert <= 256u && (K & 3u) == 0u) {
        if (B >= 16u && n_expert == 256u && (K & 31u) == 0u) {
            GemmQ8Params mp = { 256u, K, B };
            [cmd->enc setComputePipelineState:cmd->mc->pso_bf16_mma];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:2];
            [cmd->enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(8, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            mc_cmd_gemv_f32_b(cmd, W_shgate, x, 0, out_shgate, 0, 1u, K, B);
        } else {
            [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_gemv_bf16_shgate];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:2];
            [cmd->enc setBuffer:W_shgate->buf offset:0 atIndex:3];
            [cmd->enc setBuffer:out_shgate->buf offset:0 atIndex:4];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
            [cmd->enc dispatchThreadgroups:MTLSizeMake((n_expert + 1u + 3u) / 4u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [cmd->enc setComputePipelineState:cmd->mc->pso_route_softmax_select];
        [cmd->enc setBuffer:cmd->mc->router_scratch offset:0 atIndex:0];
        [cmd->enc setBuffer:out_ids->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:out_w->buf offset:0 atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    mc_cmd_moe_route_softmax_top8_bf16(cmd, W, x, out_ids, out_w, K, n_expert, top_k, scale, B);
    mc_cmd_gemv_f32_b(cmd, W_shgate, x, 0, out_shgate, 0, 1u, K, B);
}

typedef struct { uint32_t count; uint32_t layer_off; uint32_t _pad0; uint32_t _pad1; } MoeLutParams;

void mc_cmd_moe_route_map_lut(MetalCmd* cmd, MetalBuf* ids, MetalBuf* lut, MetalBuf* out_slots, uint32_t count, uint32_t layer_off) {
    MoeLutParams p = { count, layer_off, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_route_map_lut];
    [cmd->enc setBuffer:ids->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:lut->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out_slots->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((count + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

typedef struct { uint32_t C; uint32_t B; uint32_t _pad0; uint32_t _pad1; } GdnConvParams;

void mc_cmd_gdn_conv_silu(MetalCmd* cmd, MetalBuf* hist, MetalBuf* xnew, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B) {
    GdnConvParams p = { C, B, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_gdn_conv];
    [cmd->enc setBuffer:hist->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:xnew->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t C; uint32_t B; uint32_t qkvz_stride; uint32_t _pad; } GdnConvPrefillParams;

void mc_cmd_gdn_conv_silu_prefill(MetalCmd* cmd, MetalBuf* hist, MetalBuf* qkvz, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t qkvz_stride) {
    GdnConvPrefillParams p = { C, B, qkvz_stride, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_gdn_conv_prefill];
    [cmd->enc setBuffer:hist->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:qkvz->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_gdn_conv_silu_prefill_snap(MetalCmd* cmd, MetalBuf* hist, MetalBuf* qkvz, MetalBuf* w, MetalBuf* out, MetalBuf* hist_b0, uint32_t C, uint32_t B, uint32_t qkvz_stride) {
    GdnConvPrefillParams p = { C, B, qkvz_stride, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_gdn_conv_prefill_snap];
    [cmd->enc setBuffer:hist->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:qkvz->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc setBuffer:hist_b0->buf offset:0 atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct {
    uint32_t n_kheads; uint32_t n_vheads; uint32_t dim; uint32_t B;
    float eps; float qscale; uint32_t state_stride; uint32_t _pad;
} GdnParams;

void mc_cmd_gdn_decode(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale) {
    GdnParams p = { n_kheads, n_vheads, dim, B, eps, qscale, n_vheads * dim * dim, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_gdn_decode];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:state->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:7];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_kheads; uint32_t n_vheads; uint32_t dim; uint32_t B;
    float eps; float qscale; uint32_t z_stride; uint32_t z_offset;
} GdnPrefillParams;

void mc_cmd_gdn_prefill(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset) {
    GdnPrefillParams p = { n_kheads, n_vheads, dim, B, eps, qscale, z_stride, z_offset };
    bool use_wy = (dim == 128 && B >= 16);
    [cmd->enc setComputePipelineState:(use_wy ? cmd->mc->pso_gdn_prefill_wy : cmd->mc->pso_gdn_prefill)];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:state->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:7];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_gdn_prefill_snap(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, MetalBuf* state_b0, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset) {
    GdnPrefillParams p = { n_kheads, n_vheads, dim, B, eps, qscale, z_stride, z_offset };
    [cmd->enc setComputePipelineState:cmd->mc->pso_gdn_prefill_snap];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:state->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:7];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:8];
    [cmd->enc setBuffer:state_b0->buf offset:0 atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; uint32_t B;
    uint32_t rope_dims; uint32_t max_ctx; float eps; float theta;
    uint32_t q_stride; uint32_t has_gate;
} QsaPrepParams;

void mc_cmd_qsa_prep(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate) {
    QsaPrepParams p = { n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, q_stride, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_prep];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; uint32_t B;
    uint32_t max_ctx; float scale; uint32_t has_gate; uint32_t _pad1;
} QsaAttnParams;

void mc_cmd_qsa_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate) {
    QsaAttnParams p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, has_gate, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_heads; uint32_t dim; uint32_t B; uint32_t rope_dims;
    uint32_t max_ctx; float eps; float theta; uint32_t _pad;
} QsaIdxPrepParams;

void mc_cmd_qsa_idx_prep(MetalCmd* cmd, MetalBuf* idx_q_raw, MetalBuf* idx_k_in, MetalBuf* q_gamma, MetalBuf* pos, MetalBuf* idx_q_out, MetalBuf* idx_k_raw_cache, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta) {
    QsaIdxPrepParams p = { n_heads, dim, B, rope_dims, max_ctx, eps, theta, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_prep];
    [cmd->enc setBuffer:idx_q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:idx_k_in->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:idx_q_out->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:idx_k_raw_cache->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_heads + 1u, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t dim; uint32_t B; uint32_t rope_dims; uint32_t max_ctx;
    float eps; float theta; uint32_t _pad0; uint32_t _pad1;
} QsaIdxPoolParams;

void mc_cmd_qsa_idx_pool(MetalCmd* cmd, MetalBuf* idx_k_raw_cache, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* idx_k_pool_cache, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta) {
    QsaIdxPoolParams p = { dim, B, rope_dims, max_ctx, eps, theta, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_pool];
    [cmd->enc setBuffer:idx_k_raw_cache->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:idx_k_pool_cache->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_heads; uint32_t dim; uint32_t B; uint32_t n_pool_max;
    float scale; uint32_t _pad0; uint32_t _pad1; uint32_t _pad2;
} QsaIdxScoreParams;

void mc_cmd_qsa_idx_score(MetalCmd* cmd, MetalBuf* idx_q, MetalBuf* idx_k_pool, MetalBuf* pos, MetalBuf* scores, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t n_pool_max, float scale) {
    QsaIdxScoreParams p = { n_heads, dim, B, n_pool_max, scale, 0, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_score];
    [cmd->enc setBuffer:idx_q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:idx_k_pool->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:scores->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((n_pool_max + 3u) / 4u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

#define DEXTER_MPS_CACHE_CAP 512u

typedef struct {
    uint32_t B; uint32_t n_pool_max; uint32_t top_k_blocks; uint32_t _pad;
} QsaIdxTopkParams;

void mc_cmd_qsa_idx_score_q8_gmulti(MetalCmd* cmd, MetalBuf* idx_q, MetalBuf* idx_k_pool_q8, MetalBuf* idx_k_pool_sc, MetalBuf* pos, MetalBuf* scores, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t n_pool_max, float scale) {
    QsaIdxScoreParams p = { n_heads, dim, B, n_pool_max, scale };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_score_q8_gmulti];
    [cmd->enc setBuffer:idx_q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:idx_k_pool_q8->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:idx_k_pool_sc->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scores->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    uint32_t xgroups = (n_pool_max + 15u) / 16u;
    [cmd->enc dispatchThreadgroups:MTLSizeMake(xgroups, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_qsa_idx_topk(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* sel_blocks, uint32_t B, uint32_t n_pool_max, uint32_t top_k_blocks) {
    QsaIdxTopkParams p = { B, n_pool_max, top_k_blocks, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_topk];
    [cmd->enc setBuffer:scores->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_qsa_attn_sparse(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate, uint32_t top_k_blocks) {
    QsaAttnParams p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, has_gate, top_k_blocks };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_prep_q8(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate) {
    QsaPrepParams p = { n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, q_stride, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_prep_q8];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_cache_q8->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_cache_q8->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:11];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:12];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_q8(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate) {
    QsaAttnParams p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, has_gate, 0 };
    if (B >= 8u && n_qheads == 16u && n_kvheads == 2u && dim == 256u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_q8_prefill];
        [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:k_cache_q8->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:v_cache_q8->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
        [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
        [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(2, (B + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_q8];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache_q8->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache_q8->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_sparse_q8(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate, uint32_t top_k_blocks) {
    QsaAttnParams p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, has_gate, top_k_blocks };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache_q8->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache_q8->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct { uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; uint32_t B; uint32_t top_k_blocks; uint32_t n_splits; float scale; uint32_t has_gate; } QsaAttnSplitKParams;

void mc_cmd_qsa_attn_sparse_q8_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, float scale, uint32_t has_gate, uint32_t top_k_blocks, uint32_t n_splits) {
    QsaAttnSplitKParams p = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk1];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache_q8->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache_q8->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, n_splits) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk2];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_prep_q4(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate) {
    QsaPrepParams p = { n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, q_stride, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_prep_q4];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_cache_q4->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_cache_q4->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:11];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:12];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_q4(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate) {
    QsaAttnParams p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, has_gate, 0 };
    if (dim == 256 && n_qheads == n_kvheads * 8) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_q4_shared];
        [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:k_cache_q4->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:v_cache_q4->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
        [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
        [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
        [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_q4];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache_q4->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache_q4->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_sparse_q4_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, float scale, uint32_t has_gate, uint32_t top_k_blocks, uint32_t n_splits) {
    QsaAttnSplitKParams p = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q4_sk1];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache_q4->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache_q4->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, n_splits) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk2];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_sparse_q4_shared_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, float scale, uint32_t has_gate, uint32_t top_k_blocks, uint32_t n_splits) {
    QsaAttnSplitKParams p = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q4_shared_sk1];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache_q4->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache_q4->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_kvheads, B, n_splits) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk2];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_idx_pool_q8(MetalCmd* cmd, MetalBuf* idx_k_raw_cache, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* idx_k_pool_q8, MetalBuf* idx_k_pool_sc, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta) {
    QsaIdxPoolParams p = { dim, B, rope_dims, max_ctx, eps, theta, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_pool_q8];
    [cmd->enc setBuffer:idx_k_raw_cache->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:idx_k_pool_q8->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:idx_k_pool_sc->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_idx_score_q8(MetalCmd* cmd, MetalBuf* idx_q, MetalBuf* idx_k_pool_q8, MetalBuf* idx_k_pool_sc, MetalBuf* pos, MetalBuf* scores, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t n_pool_max, float scale) {
    QsaIdxScoreParams p = { n_heads, dim, B, n_pool_max, scale, 0, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_score_q8];
    [cmd->enc setBuffer:idx_q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:idx_k_pool_q8->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:idx_k_pool_sc->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scores->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    uint32_t xgroups = (B == 1u && dim == 128u) ? ((n_pool_max + 15u) / 16u) : ((n_pool_max + 3u) / 4u);
    [cmd->enc dispatchThreadgroups:MTLSizeMake(xgroups, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

#define DEXTER_MPS_CACHE_CAP 512u

typedef struct {
    uint32_t B; uint32_t n_pool_max; uint32_t top_k_blocks; uint32_t n_chunks;
} QsaIdxTopk2PassParams;


#define DEXTER_MPS_CACHE_CAP 512u

typedef struct {
    uint32_t B; uint32_t n_pool_max; uint32_t top_k_blocks; uint32_t n_input;
    uint32_t input_indexed; uint32_t _pad0; uint32_t _pad1; uint32_t _pad2;
} QsaTopkHsortParams;

void mc_cmd_qsa_idx_topk_2pass(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* tmp_scores, MetalBuf* tmp_ids, MetalBuf* sel_blocks, uint32_t B, uint32_t n_pool_max, uint32_t top_k_blocks, uint32_t n_chunks) {
    QsaIdxTopk2PassParams p = { B, n_pool_max, top_k_blocks, n_chunks };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_topk_pass1];
    [cmd->enc setBuffer:scores->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:tmp_scores->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:tmp_ids->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_chunks, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_idx_topk_pass2];
    [cmd->enc setBuffer:tmp_scores->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:tmp_ids->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:sel_blocks->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_qsa_idx_topk_hsort_b(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* tmp_scores, MetalBuf* tmp_ids, MetalBuf* tmp_scores2, MetalBuf* tmp_ids2, MetalBuf* sel_blocks, uint32_t B, uint32_t n_pool_max, uint32_t top_k_blocks) {
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t pos0 = ((uint32_t*)pos->ptr)[b];
        uint32_t n_complete = (pos0 + 1u) >> 2;
        uint32_t nchunks = (n_complete + 2047u) / 2048u;
        if (nchunks == 0u) nchunks = 1u;
        size_t score_off = (size_t)b * (size_t)n_pool_max * 4u;
        size_t sel_off = (size_t)b * (size_t)top_k_blocks * 4u;

        QsaTopkHsortParams p = { 1u, n_pool_max, top_k_blocks, n_complete, 0u, 0, 0, 0 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_topk_hsort_chunk];
        [cmd->enc setBuffer:scores->buf offset:score_off atIndex:0];
        [cmd->enc setBuffer:tmp_ids->buf offset:0 atIndex:1]; // dummy when input_indexed=0
        [cmd->enc setBuffer:tmp_scores->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:tmp_ids->buf offset:0 atIndex:3];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(nchunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MetalBuf* cur_s = tmp_scores;
        MetalBuf* cur_i = tmp_ids;
        MetalBuf* next_s = tmp_scores2;
        MetalBuf* next_i = tmp_ids2;
        uint32_t candidates = nchunks * 512u;
        while (candidates > 1024u) {
            uint32_t outchunks = (candidates + 2047u) / 2048u;
            QsaTopkHsortParams lp = { 1u, n_pool_max, top_k_blocks, candidates, 1u, 0, 0, 0 };
            [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_topk_hsort_chunk];
            [cmd->enc setBuffer:cur_s->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:cur_i->buf offset:0 atIndex:1];
            [cmd->enc setBuffer:next_s->buf offset:0 atIndex:2];
            [cmd->enc setBuffer:next_i->buf offset:0 atIndex:3];
            [cmd->enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [cmd->enc dispatchThreadgroups:MTLSizeMake(outchunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            candidates = outchunks * 512u;
            MetalBuf* ts = cur_s; cur_s = next_s; next_s = ts;
            MetalBuf* ti = cur_i; cur_i = next_i; next_i = ti;
        }

        QsaTopkHsortParams fp = { 1u, n_pool_max, top_k_blocks, candidates, 1u, 0, 0, 0 };
        [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_topk_hsort_final];
        [cmd->enc setBuffer:cur_s->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:cur_i->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:sel_blocks->buf offset:sel_off atIndex:2];
        [cmd->enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void mc_cmd_qsa_idx_topk_hsort(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* tmp_scores, MetalBuf* tmp_ids, MetalBuf* tmp_scores2, MetalBuf* tmp_ids2, MetalBuf* sel_blocks, uint32_t n_pool_max, uint32_t top_k_blocks) {
    mc_cmd_qsa_idx_topk_hsort_b(cmd, scores, pos, tmp_scores, tmp_ids, tmp_scores2, tmp_ids2, sel_blocks, 1u, n_pool_max, top_k_blocks);
}

void mc_cmd_qsa_kv_translate_paged(MetalCmd* cmd, MetalBuf* sel, MetalBuf* pos, MetalBuf* page_map, MetalBuf* block_table, uint32_t top_k_blocks, uint32_t use_sel, uint32_t B) {
    uint32_t vals[4] = { top_k_blocks, use_sel, B, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_kv_translate_paged];
    [cmd->enc setBuffer:sel->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:page_map->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:block_table->buf offset:0 atIndex:3];
    [cmd->enc setBytes:vals length:sizeof(vals) atIndex:4];
    uint32_t n = B * (top_k_blocks + 1);
    [cmd->enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_qsa_prep_q8_paged(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* kv_pool, MetalBuf* write_slots, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate) {
    QsaPrepParams p = { n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, q_stride, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_prep_q8_paged];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:kv_pool->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:write_slots->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:11];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:12];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; uint32_t B;
    uint32_t top_k_blocks; float scale; uint32_t has_gate; uint32_t use_sel;
} QsaAttnPagedParams;

void mc_cmd_qsa_attn_sparse_q8_paged(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel) {
    QsaAttnPagedParams p = { n_qheads, n_kvheads, dim, B, top_k_blocks, scale, has_gate, use_sel };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_paged];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:kv_pool->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:block_table->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:(sel_blocks ? sel_blocks->buf : block_table->buf) offset:0 atIndex:7];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; uint32_t B;
    uint32_t top_k_blocks; uint32_t n_splits; float scale; uint32_t use_sel;
} QsaAttnPagedSplitKParams;

void mc_cmd_qsa_attn_sparse_q8_paged_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel, uint32_t n_splits) {
    QsaAttnPagedSplitKParams p1 = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, use_sel };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_paged_sk1];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:kv_pool->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:block_table->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p1 length:sizeof(p1) atIndex:5];
    [cmd->enc setBuffer:(sel_blocks ? sel_blocks->buf : block_table->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, n_splits) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

    QsaAttnSplitKParams p2 = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk2];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p2 length:sizeof(p2) atIndex:2];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_prep_q4_paged(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* kv_pool, MetalBuf* write_slots, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate) {
    QsaPrepParams p = { n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, q_stride, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_prep_q4_paged];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:kv_pool->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:write_slots->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:11];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:12];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_sparse_q4_paged_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel, uint32_t n_splits) {
    QsaAttnPagedSplitKParams p1 = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, use_sel };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q4_paged_sk1];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:kv_pool->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:block_table->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p1 length:sizeof(p1) atIndex:5];
    [cmd->enc setBuffer:(sel_blocks ? sel_blocks->buf : block_table->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, n_splits) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

    QsaAttnSplitKParams p2 = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk2];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p2 length:sizeof(p2) atIndex:2];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qsa_attn_sparse_q4_shared_paged_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel, uint32_t n_splits) {
    QsaAttnPagedSplitKParams p1 = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, use_sel };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q4_shared_paged_sk1];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:kv_pool->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:block_table->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p1 length:sizeof(p1) atIndex:5];
    [cmd->enc setBuffer:(sel_blocks ? sel_blocks->buf : block_table->buf) offset:0 atIndex:6];
    [cmd->enc setBuffer:k_scale->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_scale->buf offset:0 atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_kvheads, B, n_splits) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

    QsaAttnSplitKParams p2 = { n_qheads, n_kvheads, dim, B, top_k_blocks, n_splits, scale, has_gate };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn_sparse_q8_sk2];
    [cmd->enc setBuffer:scratch->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p2 length:sizeof(p2) atIndex:2];
    [cmd->enc setBuffer:gate->buf offset:0 atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

typedef struct {
    uint32_t D; uint32_t hc; uint32_t B; float scale; float eps;
    uint32_t _pad0; uint32_t _pad1; uint32_t _pad2;
} PleGateParams;

void mc_cmd_ple_gate(MetalCmd* cmd, MetalBuf* key, MetalBuf* query, MetalBuf* value, MetalBuf* gv, MetalBuf* gate_out, uint32_t D, uint32_t hc, uint32_t B, float scale, float eps) {
    PleGateParams p = { D, hc, B, scale, eps, 0, 0, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ple_gate];
    [cmd->enc setBuffer:key->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:query->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:value->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:gv->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(hc, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t C; uint32_t B; uint32_t dilation; uint32_t add_to_streams; } PleConvParams;

void mc_cmd_ple_conv(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t dilation) {
    PleConvParams p = { C, B, dilation, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ple_conv];
    [cmd->enc setBuffer:gv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:gvn->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:hist->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_ple_conv_prefill(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t dilation, uint32_t add_to_streams) {
    PleConvParams p = { C, B, dilation, add_to_streams };
    [cmd->enc setComputePipelineState:cmd->mc->pso_ple_conv_prefill];
    [cmd->enc setBuffer:gv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:gvn->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:hist->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_ple_conv_prefill(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t dilation) {
    encode_ple_conv_prefill(cmd, gv, gvn, hist, w, out, C, B, dilation, 0);
}

void mc_cmd_ple_conv_add(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* streams, uint32_t C, uint32_t B, uint32_t dilation) {
    encode_ple_conv_prefill(cmd, gv, gvn, hist, w, streams, C, B, dilation, 1);
}

// Absolute offset of the f16 codebook inside iq_tables for the dedicated
// moe_iq* kernels; -1 for types that must use the legacy u8-table kernels.
// Layout must match IQ16_* in src/gguf.zig.
static int g_iq16_enabled = -1;
static int iq16_on(void) {
    if (g_iq16_enabled < 0) g_iq16_enabled = getenv("INKLING_NO_IQ16") ? 0 : 1;
    return g_iq16_enabled;
}
void mc_iq16_set_enabled(int en) { g_iq16_enabled = en; }

static int64_t iq16_offset(uint32_t ggml_type) {
    if (!iq16_on()) return -1;
    switch (ggml_type) {
        case 16: return 21632;                          // iq2_xxs
        case 17: return 21632 + 4480;                    // iq2_xs
        case 18: return 21632 + 4480 + 8576;             // iq3_xxs
        // iq2_s (22) stays on the legacy TG-staged kernels: its 16 KiB half
        // grid thrashes the cache (~0.56 ms vs 0.35 ms legacy on the parity
        // bench), while the legacy path stages the compact 8 KiB u64 grid in
        // threadgroup SRAM. Kernels/PSOs for it remain for future re-tuning.
        default: return -1;
    }
}

static int64_t iq16_mma_offset(uint32_t ggml_type) {
    switch (ggml_type) {
        case 16: return 21632;                          // iq2_xxs
        case 17: return 21632 + 4480;                    // iq2_xs
        case 18: return 21632 + 4480 + 8576;             // iq3_xxs
        case 22: return 21632 + 4480 + 8576 + 2432;      // iq2_s
        default: return -1;
    }
}

static int iq16_slot(uint32_t ggml_type) {
    switch (ggml_type) {
        case 16: return 0;
        case 17: return 1;
        case 18: return 2;
        case 22: return 3;
        default: return -1;
    }
}

void mc_cmd_moe_gguf_gu_b(MetalCmd* cmd,
                          MetalBuf* W_gu, MetalBuf* scale_gu, uint32_t gu_type, uint64_t gu_row_bytes, uint64_t gu_exp_bytes,
                          MetalBuf* iq_tables,
                          MetalBuf* expert_ids,
                          MetalBuf* x, size_t x_off, MetalBuf* h_mid,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                          float gate_cap, float up_cap) {
    GgufMoeParams p_gu = { D, N_ff, top_k, B, gate_cap, up_cap, gu_type, scale_gu ? 1u : 0u, gu_row_bytes, gu_exp_bytes };
    const int64_t gu16 = iq16_offset(gu_type);
    const int gu_slot = iq16_slot(gu_type);
    id<MTLComputePipelineState> pso = (gu16 >= 0) ? cmd->mc->pso_moe_iq_gu[gu_slot]
        : ((gu_slot >= 0) ? cmd->mc->pso_moe_gguf_gu : cmd->mc->pso_moe_gguf_gu_notg);
    [cmd->enc setComputePipelineState:pso];
    [cmd->enc setBuffer:W_gu->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:(scale_gu ? scale_gu->buf : W_gu->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:iq_tables->buf offset:(NSUInteger)(gu16 >= 0 ? gu16 : 0) atIndex:2];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:4];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p_gu length:sizeof(p_gu) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N_ff + 3) / 4, B * top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_moe_gguf_dn_b(MetalCmd* cmd,
                          MetalBuf* W_dn, MetalBuf* scale_dn, uint32_t dn_type, uint64_t dn_row_bytes, uint64_t dn_exp_bytes,
                          MetalBuf* iq_tables,
                          MetalBuf* expert_ids, MetalBuf* expert_w,
                          MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B) {
    GgufMoeParams p_dn = { D, N_ff, top_k, B, 0.0f, 0.0f, dn_type, scale_dn ? 1u : 0u, dn_row_bytes, dn_exp_bytes };
    const int64_t dn16 = iq16_offset(dn_type);
    const int dn_slot = iq16_slot(dn_type);
    id<MTLComputePipelineState> pso = (dn16 >= 0) ? cmd->mc->pso_moe_iq_dn[dn_slot]
        : ((dn_slot >= 0) ? cmd->mc->pso_moe_gguf_down : cmd->mc->pso_moe_gguf_down_notg);
    [cmd->enc setComputePipelineState:pso];
    [cmd->enc setBuffer:W_dn->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:(scale_dn ? scale_dn->buf : W_dn->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:iq_tables->buf offset:(NSUInteger)(dn16 >= 0 ? dn16 : 0) atIndex:2];
    [cmd->enc setBuffer:expert_ids->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:expert_w->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:6];
    [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_moe_gguf_b(MetalCmd* cmd,
                       MetalBuf* W_gu, MetalBuf* scale_gu, uint32_t gu_type, uint64_t gu_row_bytes, uint64_t gu_exp_bytes,
                       MetalBuf* W_dn, MetalBuf* scale_dn, uint32_t dn_type, uint64_t dn_row_bytes, uint64_t dn_exp_bytes,
                       MetalBuf* iq_tables,
                       MetalBuf* expert_ids, MetalBuf* expert_w,
                       MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                       uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                       float gate_cap, float up_cap) {
    mc_cmd_moe_gguf_gu_b(cmd, W_gu, scale_gu, gu_type, gu_row_bytes, gu_exp_bytes, iq_tables, expert_ids, x, x_off, h_mid, D, N_ff, top_k, B, gate_cap, up_cap);
    mc_cmd_moe_gguf_dn_b(cmd, W_dn, scale_dn, dn_type, dn_row_bytes, dn_exp_bytes, iq_tables, expert_ids, expert_w, h_mid, y_out, y_off, D, N_ff, top_k, B);
}

typedef struct { uint32_t B; uint32_t top_k; uint32_t tile_cap; uint32_t _pad1; } GgufGrpBuildParams;

void mc_cmd_moe_gguf_group_pinned(MetalCmd* cmd, MetalBuf* ids, MetalBuf* rw, MetalBuf* grp_meta, uint32_t B, uint32_t top_k, uint32_t tile_cap) {
    GgufGrpBuildParams p = { B, top_k, tile_cap, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_gguf_group_pinned];
    [cmd->enc setBuffer:ids->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:rw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:grp_meta->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_moe_gguf_grouped_b(MetalCmd* cmd,
                               MetalBuf* W_gu, MetalBuf* scale_gu, uint32_t gu_type, uint64_t gu_row_bytes, uint64_t gu_exp_bytes,
                               MetalBuf* W_dn, MetalBuf* scale_dn, uint32_t dn_type, uint64_t dn_row_bytes, uint64_t dn_exp_bytes,
                               MetalBuf* iq_tables,
                               MetalBuf* grp_meta,
                               MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* pair_out, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B, uint32_t n_tiles,
                               float gate_cap, float up_cap) {
    const int64_t gu16 = iq16_mma_offset(gu_type);
    const int64_t dn16 = iq16_mma_offset(dn_type);
    const BOOL use_mma = (B >= 16u && (D & 255u) == 0u && (N_ff & 255u) == 0u && gu16 >= 0 && dn16 >= 0);
    const int gu_slot = iq16_slot(gu_type);
    const int dn_slot = iq16_slot(dn_type);

    id<MTLComputePipelineState> pso_gu;
    if (use_mma) {
        pso_gu = cmd->mc->pso_moe_iq_grp_gu_mma[gu_slot];
    } else if (gu_slot >= 0) {
        pso_gu = cmd->mc->pso_moe_iq_grp_gu_scalar[gu_slot];
    } else {
        pso_gu = cmd->mc->pso_moe_gguf_grp_gu_notg;
    }

    id<MTLComputePipelineState> pso_dn;
    if (use_mma) {
        pso_dn = cmd->mc->pso_moe_iq_grp_dn_mma[dn_slot];
    } else if (dn_slot >= 0) {
        pso_dn = cmd->mc->pso_moe_iq_grp_dn_scalar[dn_slot];
    } else {
        pso_dn = cmd->mc->pso_moe_gguf_grp_down_notg;
    }

    GgufMoeParams p_gu = { D, N_ff, top_k, B, gate_cap, up_cap, gu_type, scale_gu ? 1u : 0u, gu_row_bytes, gu_exp_bytes };
    [cmd->enc setComputePipelineState:pso_gu];
    [cmd->enc setBuffer:W_gu->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:(scale_gu ? scale_gu->buf : W_gu->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:iq_tables->buf offset:(NSUInteger)(use_mma ? gu16 : 0) atIndex:2];
    [cmd->enc setBuffer:grp_meta->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:4];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p_gu length:sizeof(p_gu) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(use_mma ? ((N_ff + 31u) / 32u) : ((N_ff + 3u) / 4u), n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    GgufMoeParams p_dn = { D, N_ff, top_k, B, gate_cap, up_cap, dn_type, scale_dn ? 1u : 0u, dn_row_bytes, dn_exp_bytes };
    [cmd->enc setComputePipelineState:pso_dn];
    [cmd->enc setBuffer:W_dn->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:(scale_dn ? scale_dn->buf : W_dn->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:iq_tables->buf offset:(NSUInteger)(use_mma ? dn16 : 0) atIndex:2];
    [cmd->enc setBuffer:grp_meta->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:h_mid->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:pair_out->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(use_mma ? ((D + 31u) / 32u) : ((D + 3u) / 4u), n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_moe_gguf_reduce];
    [cmd->enc setBuffer:grp_meta->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:pair_out->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:y_out->buf offset:y_off atIndex:2];
    [cmd->enc setBytes:&p_dn length:sizeof(p_dn) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int mc_run_post_conv_bench(MetalCompute* mc, MetalBuf* x, MetalBuf* taps, MetalBuf* ring, MetalBuf* resid, MetalBuf* out,
                           uint32_t D, uint32_t pos, uint32_t has_resid, uint32_t B, uint32_t iters,
                           double* out_par_ms, double* out_ser_ms) {
    @autoreleasepool {
        if (!mc || iters == 0) return -1;
        PostConvParams p = { D, pos, has_resid, B };
        uint32_t n_ring = (B > 16u) ? 16u : B;
        for (int pass = 0; pass < 2; ++pass) {
            BOOL use_par = (pass == 0);
            for (int run = 0; run < 2; ++run) {
                uint32_t n_it = (run == 0) ? 1u : iters;
                double t0 = now_ms();
                id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t it = 0; it < n_it; ++it) {
                    if (use_par && B >= 2) {
                        [enc setComputePipelineState:mc->pso_post_conv_par];
                        [enc setBuffer:x->buf offset:0 atIndex:0];
                        [enc setBuffer:taps->buf offset:0 atIndex:1];
                        [enc setBuffer:ring->buf offset:0 atIndex:2];
                        [enc setBuffer:(resid ? resid->buf : x->buf) offset:0 atIndex:3];
                        [enc setBuffer:out->buf offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:mc->pso_post_conv_ring_write];
                        [enc setBuffer:x->buf offset:0 atIndex:0];
                        [enc setBuffer:ring->buf offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, n_ring, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:mc->pso_post_conv];
                        [enc setBuffer:x->buf offset:0 atIndex:0];
                        [enc setBuffer:taps->buf offset:0 atIndex:1];
                        [enc setBuffer:ring->buf offset:0 atIndex:2];
                        [enc setBuffer:(resid ? resid->buf : x->buf) offset:0 atIndex:3];
                        [enc setBuffer:out->buf offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = (now_ms() - t0) / (double)n_it;
                if (cb.status != MTLCommandBufferStatusCompleted) return -1;
                if (run == 1) {
                    if (use_par && out_par_ms) *out_par_ms = dt;
                    if (!use_par && out_ser_ms) *out_ser_ms = dt;
                }
            }
        }
        return 0;
    }
}

int mc_run_attn_prep_q8_bench(MetalCompute* mc,
                              MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                              MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                              MetalBuf* q_scale, MetalBuf* r_scale,
                              MetalBuf* k_ring, MetalBuf* v_ring,
                              MetalBuf* k_cache, MetalBuf* v_cache,
                              MetalBuf* k_scale, MetalBuf* v_scale,
                              MetalBuf* q_out, MetalBuf* r_out,
                              uint32_t pos, uint32_t cap, uint32_t full,
                              float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps,
                              uint32_t B, uint32_t iters, double* out_par_ms, double* out_ser_ms) {
    @autoreleasepool {
        if (!mc || iters == 0) return -1;
        AttnPrepParams p = { pos, cap, full, qk_clip, rel_clip, log_floor, log_alpha, eps, B };
        uint32_t n_ring = (B > 16u) ? 16u : B;
        for (int pass = 0; pass < 2; ++pass) {
            BOOL use_par = (pass == 0);
            for (int run = 0; run < 2; ++run) {
                uint32_t n_it = (run == 0) ? 1u : iters;
                double t0 = now_ms();
                id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t it = 0; it < n_it; ++it) {
                    [enc setComputePipelineState:(use_par && B >= 2) ? mc->pso_attn_prep_q8_par : mc->pso_attn_prep_q8];
                    [enc setBuffer:yq->buf offset:0 atIndex:0];
                    [enc setBuffer:yk->buf offset:0 atIndex:1];
                    [enc setBuffer:yv->buf offset:0 atIndex:2];
                    [enc setBuffer:yr->buf offset:0 atIndex:3];
                    [enc setBuffer:k_taps->buf offset:0 atIndex:4];
                    [enc setBuffer:v_taps->buf offset:0 atIndex:5];
                    [enc setBuffer:(k_dt ? k_dt->buf : yk->buf) offset:0 atIndex:6];
                    [enc setBuffer:(v_dt ? v_dt->buf : yv->buf) offset:0 atIndex:7];
                    [enc setBuffer:q_scale->buf offset:0 atIndex:8];
                    [enc setBuffer:r_scale->buf offset:0 atIndex:9];
                    [enc setBuffer:k_ring->buf offset:0 atIndex:10];
                    [enc setBuffer:v_ring->buf offset:0 atIndex:11];
                    [enc setBuffer:k_cache->buf offset:0 atIndex:12];
                    [enc setBuffer:v_cache->buf offset:0 atIndex:13];
                    [enc setBuffer:k_scale->buf offset:0 atIndex:14];
                    [enc setBuffer:v_scale->buf offset:0 atIndex:15];
                    [enc setBuffer:q_out->buf offset:0 atIndex:16];
                    [enc setBuffer:r_out->buf offset:0 atIndex:17];
                    [enc setBytes:&p length:sizeof(p) atIndex:18];
                    if (use_par && B >= 2) {
                        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:mc->pso_attn_ring_write];
                        [enc setBuffer:yk->buf offset:0 atIndex:0];
                        [enc setBuffer:yv->buf offset:0 atIndex:1];
                        [enc setBuffer:k_ring->buf offset:0 atIndex:2];
                        [enc setBuffer:v_ring->buf offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1, n_ring, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = (now_ms() - t0) / (double)n_it;
                if (cb.status != MTLCommandBufferStatusCompleted) return -1;
                if (run == 1) {
                    if (use_par && out_par_ms) *out_par_ms = dt;
                    if (!use_par && out_ser_ms) *out_ser_ms = dt;
                }
            }
        }
        return 0;
    }
}

typedef struct {
    uint32_t D;
    uint32_t n_states_a;
    uint32_t n_q_a;
    uint32_t n_states_b;
    uint32_t n_q_b;
    float eps;
    uint32_t state_offsets_a[8];
    uint32_t state_offsets_b[8];
} AttnResDualParams;

void mc_cmd_attnres_mix_dual_b(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries_a, MetalBuf* queries_b,
                               MetalBuf* out_a, size_t out_a_off, MetalBuf* out_b, size_t out_b_off,
                               uint32_t D, uint32_t n_states_a, uint32_t n_q_a, const uint32_t* st_offs_a,
                               uint32_t n_states_b, uint32_t n_q_b, const uint32_t* st_offs_b,
                               float eps, uint32_t B) {
    AttnResDualParams p = {0};
    p.D = D; p.n_states_a = n_states_a; p.n_q_a = n_q_a;
    p.n_states_b = n_states_b; p.n_q_b = n_q_b; p.eps = eps;
    for (uint32_t i = 0; i < n_states_a && i < 8; ++i) p.state_offsets_a[i] = st_offs_a[i];
    for (uint32_t i = 0; i < n_states_b && i < 8; ++i) p.state_offsets_b[i] = st_offs_b[i];
    [cmd->enc setComputePipelineState:cmd->mc->pso_attnres_dual];
    [cmd->enc setBuffer:state_pool->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:queries_a->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:queries_b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_a->buf offset:out_a_off atIndex:3];
    [cmd->enc setBuffer:out_b->buf offset:out_b_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_q_a + n_q_b, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

double mc_run_attnres_mix_dual_b(MetalCompute* mc, MetalBuf* state_pool, MetalBuf* queries_a, MetalBuf* queries_b,
                                 MetalBuf* out_a, MetalBuf* out_b,
                                 uint32_t D, uint32_t n_states_a, uint32_t n_q_a, const uint32_t* st_offs_a,
                                 uint32_t n_states_b, uint32_t n_q_b, const uint32_t* st_offs_b,
                                 float eps, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_attnres_mix_dual_b(cmd, state_pool, queries_a, queries_b, out_a, 0, out_b, 0,
                                  D, n_states_a, n_q_a, st_offs_a, n_states_b, n_q_b, st_offs_b, eps, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

void mc_cmd_gemm_mlx_q8_g64_mma(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    encode_gemm_mlx_q8_g64_mma_off(cmd->enc, cmd->mc, W, 0, sc, 0, bi, 0, x, x_off, y, y_off, M, K, B);
}

void mc_cmd_gemm_mlx_q4_g64_mma(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    GemmQ8Params p = { M, K, B };
    [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q4_g64_mma];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_gemv_mlx_q4_g64_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    const NSUInteger simds = 8;
    if (B >= 16) {
        mc_cmd_gemm_mlx_q4_g64_mma(cmd, W, sc, bi, x, x_off, y, y_off, M, K, B);
        return;
    } else if (B > 1) {
        GemmQ8Params p = { M, K, B };
        [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q4_g64_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
        [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, (B + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
        return;
    }
    GemvParams p = { M, K };
    [cmd->enc setComputePipelineState:cmd->mc->pso_mlx_q4_g64];
    [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:sc->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:bi->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:3];
    [cmd->enc setBuffer:y->buf offset:y_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((M + simds - 1) / simds, B, 1) threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
}

double mc_run_gemv_mlx_q4_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K) {
    return run_gemv_mlx(mc, mc->pso_mlx_q4_g64, W, sc, bi, x, y, M, K);
}

double mc_run_gemm_mlx_q4_g64_b(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_gemv_mlx_q4_g64_b(cmd, W, sc, bi, x, 0, y, 0, M, K, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

double mc_run_gemm_mlx_q4_g64_mma(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B) {
    @autoreleasepool {
        MetalCmd* cmd = mc_cmd_begin(mc);
        if (!cmd) return 0.0;
        mc_cmd_gemm_mlx_q4_g64_mma(cmd, W, sc, bi, x, 0, y, 0, M, K, B);
        int err = 0;
        return mc_cmd_commit_and_wait(cmd, &err);
    }
}

typedef struct {
    uint32_t n_qheads;
    uint32_t n_kvheads;
    uint32_t dim;
    uint32_t B;
    uint32_t rope_dims;
    uint32_t max_ctx;
    float eps;
    float theta;
    uint32_t has_qk_norm;
    uint32_t use_slots;
} Qwen3QkRopeParams;

static void encode_qwen3_qk_rope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* slot_ids, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t has_qk_norm, uint32_t use_slots) {
    Qwen3QkRopeParams p = { n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, has_qk_norm, use_slots };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qwen3_qk_rope];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:(q_gamma ? q_gamma->buf : q_raw->buf) offset:0 atIndex:3];
    [cmd->enc setBuffer:(k_gamma ? k_gamma->buf : q_raw->buf) offset:0 atIndex:4];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:9];
    [cmd->enc setBuffer:(slot_ids ? slot_ids->buf : pos->buf) offset:0 atIndex:10];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_qwen3_qk_rope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t has_qk_norm) {
    encode_qwen3_qk_rope(cmd, q_raw, k_raw, v_raw, q_gamma, k_gamma, pos, NULL, q_out, k_cache, v_cache, n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, has_qk_norm, 0);
}

void mc_cmd_qwen3_qk_rope_slotted(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* slot_ids, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t has_qk_norm) {
    encode_qwen3_qk_rope(cmd, q_raw, k_raw, v_raw, q_gamma, k_gamma, pos, slot_ids, q_out, k_cache, v_cache, n_qheads, n_kvheads, dim, B, rope_dims, max_ctx, eps, theta, has_qk_norm, 1);
}

typedef struct {
    uint32_t n_qheads;
    uint32_t n_kvheads;
    uint32_t dim;
    uint32_t B;
    uint32_t max_ctx;
    float scale;
    uint32_t use_slots;
    uint32_t _pad;
} Qwen3AttnParams;

static void encode_qwen3_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* slot_ids, MetalBuf* out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t use_slots) {
    Qwen3AttnParams p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, use_slots, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qwen3_attn];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:(slot_ids ? slot_ids->buf : pos->buf) offset:0 atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_qwen3_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale) {
    encode_qwen3_attn(cmd, q, k_cache, v_cache, pos, NULL, out, n_qheads, n_kvheads, dim, B, max_ctx, scale, 0);
}

void mc_cmd_qwen3_attn_slotted(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* slot_ids, MetalBuf* out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale) {
    encode_qwen3_attn(cmd, q, k_cache, v_cache, pos, slot_ids, out, n_qheads, n_kvheads, dim, B, max_ctx, scale, 1);
}

typedef struct { uint32_t N; uint32_t D; } DexterVitPosParams;
typedef struct { uint32_t N; uint32_t D; float eps; uint32_t _pad; } DexterLnParams;
typedef struct { uint32_t count; uint32_t approx; } DexterGeluParams;
typedef struct { uint32_t N; uint32_t n_heads; uint32_t head_dim; uint32_t _pad; } DexterVitQkvParams;
typedef struct { uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; uint32_t B; uint32_t rotary_dim; float eps; uint32_t has_gate; uint32_t kv_offset; } DexterQkMropeParams;
typedef struct { uint32_t C; uint32_t B; uint32_t in_stride; uint32_t state_flags; uint32_t save_mid_len; } DexterGdnConvParams;

void mc_cmd_dexter_vit_add_pos(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* bias, MetalBuf* pos_table, MetalBuf* indices, MetalBuf* weights, uint32_t N, uint32_t D) {
    DexterVitPosParams p = { N, D };
    uint32_t total = N * D;
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_add_pos];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:bias->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos_table->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:indices->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:weights->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_vit_layernorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out, uint32_t N, uint32_t D, float eps) {
    DexterLnParams p = { N, D, eps, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_ln];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_vit_layernorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out_h, uint32_t N, uint32_t D, float eps) {
    DexterLnParams p = { N, D, eps, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_ln_h];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_h->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t D; uint32_t B; float eps; uint32_t _pad; } DexterRmsHParams;

void mc_cmd_dexter_rmsnorm_h_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t D, float eps) {
    DexterRmsHParams p = { D, B, eps, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_rmsnorm_h];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out_h->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_rmsnorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* out_h, uint32_t B, uint32_t D, float eps) {
    mc_cmd_dexter_rmsnorm_h_off(cmd, x, 0, w, out_h, 0, B, D, eps);
}

void mc_cmd_dexter_add_bias(MetalCmd* cmd, MetalBuf* y, MetalBuf* b, uint32_t N, uint32_t D) {
    DexterVitPosParams p = { N, D };
    uint32_t total = N * D;
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_add_bias];
    [cmd->enc setBuffer:y->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:b->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_gelu(MetalCmd* cmd, MetalBuf* x, uint32_t count, uint32_t approx) {
    DexterGeluParams p = { count, approx };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gelu];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:1];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_vit_qkv_rope(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    DexterVitQkvParams p = { N, n_heads, head_dim, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_qkv_rope];
    [cmd->enc setBuffer:qkv_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:qkv_bias->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_out->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:v_out->buf offset:0 atIndex:6];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
}

void mc_cmd_dexter_vit_qkv_rope_h(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    DexterVitQkvParams p = { N, n_heads, head_dim, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_qkv_rope_h];
    [cmd->enc setBuffer:qkv_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:qkv_bias->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_out->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:v_out->buf offset:0 atIndex:6];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
}

void mc_cmd_dexter_qk_mrope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset) {
    DexterQkMropeParams p = { n_qheads, n_kvheads, dim, B, rotary_dim, eps, has_gate, kv_offset };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qk_mrope];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:11];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_dexter_gdn_conv_silu(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t in_stride, MetalBuf* conv_state, uint32_t state_flags, MetalBuf* conv_state_mid, uint32_t save_mid_len) {
    DexterGdnConvParams p = { C, B, in_stride, state_flags, save_mid_len };
    MetalBuf* cs_buf = conv_state ? conv_state : qkv;
    MetalBuf* mid_buf = conv_state_mid ? conv_state_mid : cs_buf;
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_conv_silu];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc setBuffer:cs_buf->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:mid_buf->buf offset:0 atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_zero(MetalCmd* cmd, MetalBuf* dst, uint32_t count) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_zero];
    [cmd->enc setBuffer:dst->buf offset:0 atIndex:0];
    [cmd->enc setBytes:&count length:sizeof(count) atIndex:1];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_mul(MetalCmd* cmd, MetalBuf* dst, MetalBuf* src, uint32_t count) {
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_mul];
    [cmd->enc setBuffer:dst->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:src->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&count length:sizeof(count) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t seq_len; uint32_t prompt_len; uint32_t D; uint32_t act_cnt; uint32_t H_p; float eps; } DexterPtrQueryParams;
typedef struct { uint32_t seq_len; uint32_t n_queries; uint32_t D; uint32_t H_p; float eps; float inv_sqrt_hp; } DexterPtrScoreParams;

void mc_cmd_dexter_pointer_queries(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* query_w, MetalBuf* query_b, MetalBuf* prompt_w, MetalBuf* prompt_b, MetalBuf* queries_out, uint32_t seq_len, uint32_t prompt_len, uint32_t D, uint32_t act_cnt, uint32_t H_p, float eps) {
    DexterPtrQueryParams p = { seq_len, prompt_len, D, act_cnt, H_p, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_queries];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:query_w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:query_b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:prompt_w->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:prompt_b->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:queries_out->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1u + prompt_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_pointer_scores(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* key_w, MetalBuf* key_b, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t D, uint32_t H_p, float eps, float inv_sqrt_hp) {
    DexterPtrScoreParams p = { seq_len, n_queries, D, H_p, eps, inv_sqrt_hp };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_scores];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:img_pos->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:key_w->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:key_b->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:queries->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:scores_out->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t M; uint32_t K; uint32_t B; uint32_t epilogue; } DexterGemmParams;

void mc_cmd_dexter_gemm_f16_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, MetalBuf* bias, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue) {
    DexterGemmParams p = { M, K, B, epilogue };
    id<MTLBuffer> b_buf = (bias ? bias->buf : y->buf);
    if (B >= 16u && (K & 31u) == 0u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemm_f16_mma];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemv_f16_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void mc_cmd_dexter_gemm_f16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    mc_cmd_dexter_gemm_f16_ex(cmd, W, x, x_off, y, y_off, NULL, M, K, B, 0u);
}

void mc_set_dexter_gemm_mode(MetalCompute* mc, int mode) {
    if (mc) mc->dexter_gemm_mode = mode;
}

int mc_get_dexter_gemm_mode(MetalCompute* mc) {
    return mc ? mc->dexter_gemm_mode : 0;
}

static MPSMatrixMultiplication* get_dexter_mps_matmul(MetalCompute* mc, uint32_t B, uint32_t M, uint32_t K, uint32_t is_accum, uint32_t res_f16) {
    for (uint32_t i = 0; i < mc->mps_cache_count; ++i) {
        DexterMpsEntry* e = &mc->mps_cache[i];
        if (e->B == B && e->M == M && e->K == K && e->is_accum == is_accum && e->res_f16 == res_f16 && e->op != nil) {
            return e->op;
        }
    }
    MPSMatrixMultiplication* op = [[MPSMatrixMultiplication alloc]
        initWithDevice:mc->device
         transposeLeft:NO
        transposeRight:YES
            resultRows:B
         resultColumns:M
       interiorColumns:K
                 alpha:1.0
                  beta:(is_accum ? 1.0 : 0.0)];
    uint32_t slot = (mc->mps_cache_count < DEXTER_MPS_CACHE_CAP) ? mc->mps_cache_count++ : ((mc->mps_cache_next++) % DEXTER_MPS_CACHE_CAP);
    mc->mps_cache[slot].B = B;
    mc->mps_cache[slot].M = M;
    mc->mps_cache[slot].K = K;
    mc->mps_cache[slot].is_accum = is_accum;
    mc->mps_cache[slot].res_f16 = res_f16;
    mc->mps_cache[slot].op = op;
    return op;
}

void mc_cmd_dexter_gemm_f16_h_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x_h, size_t x_off, MetalBuf* y_f32, size_t y_off, MetalBuf* bias, MetalBuf* y_f16, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue) {
    DexterGemmParams p = { M, K, B, epilogue };
    id<MTLBuffer> b_buf = (bias ? bias->buf : x_h->buf);
    id<MTLBuffer> yf_buf = (y_f32 ? y_f32->buf : y_f16->buf);
    id<MTLBuffer> yh_buf = (y_f16 ? y_f16->buf : y_f32->buf);
    if (B >= 16u && (K & 31u) == 0u) {
        int gm = cmd->mc->dexter_gemm_mode;
        if (gm == 1 && ((epilogue & 16u) ? (y_f16 != NULL) : (y_f32 != NULL))) {
            uint32_t res_f16 = (epilogue & 16u) ? 1u : 0u;
            uint32_t is_accum = (!res_f16 && (epilogue & 2u)) ? 1u : 0u;
            @autoreleasepool {
                MPSMatrixMultiplication* mpsOp = get_dexter_mps_matmul(cmd->mc, B, M, K, is_accum, res_f16);
                MPSMatrixDescriptor* dLeft = [MPSMatrixDescriptor matrixDescriptorWithRows:B columns:K rowBytes:(NSUInteger)K * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor* dRight = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(NSUInteger)K * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor* dRes = res_f16
                    ? [MPSMatrixDescriptor matrixDescriptorWithRows:B columns:M rowBytes:(NSUInteger)M * sizeof(uint16_t) dataType:MPSDataTypeFloat16]
                    : [MPSMatrixDescriptor matrixDescriptorWithRows:B columns:M rowBytes:(NSUInteger)M * sizeof(float) dataType:MPSDataTypeFloat32];
                MPSMatrix* mLeft = [[MPSMatrix alloc] initWithBuffer:x_h->buf offset:x_off descriptor:dLeft];
                MPSMatrix* mRight = [[MPSMatrix alloc] initWithBuffer:W->buf offset:0 descriptor:dRight];
                MPSMatrix* mRes = [[MPSMatrix alloc] initWithBuffer:(res_f16 ? y_f16->buf : y_f32->buf) offset:y_off descriptor:dRes];
                if (cmd->enc) {
                    [cmd->enc endEncoding];
                    cmd->enc = nil;
                }
                [mpsOp encodeToCommandBuffer:cmd->cb leftMatrix:mLeft rightMatrix:mRight resultMatrix:mRes];
                cmd->enc = [cmd->cb computeCommandEncoder];
            }
            if ((epilogue & (1u | 4u | 8u)) != 0u) {
                uint32_t total = B * M;
                [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_mps_epilogue];
                [cmd->enc setBuffer:yf_buf offset:y_off atIndex:0];
                [cmd->enc setBuffer:yh_buf offset:y_off atIndex:1];
                [cmd->enc setBuffer:b_buf offset:0 atIndex:2];
                [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
                [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
        if (B < 128u) {
            [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemm_f16_h_mma_b32];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x_h->buf offset:x_off atIndex:1];
            [cmd->enc setBuffer:yf_buf offset:y_off atIndex:2];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
            [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
            [cmd->enc setBuffer:yh_buf offset:y_off atIndex:5];
            [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemm_f16_h_mma];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x_h->buf offset:x_off atIndex:1];
            [cmd->enc setBuffer:yf_buf offset:y_off atIndex:2];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
            [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
            [cmd->enc setBuffer:yh_buf offset:y_off atIndex:5];
            [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemv_f16_h_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x_h->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:yf_buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
        [cmd->enc setBuffer:yh_buf offset:y_off atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

typedef struct { uint32_t N; uint32_t n_heads; uint32_t head_dim; float scale; } DexterVitAttnParams;
typedef struct { uint32_t B; uint32_t n_qheads; uint32_t n_kvheads; uint32_t dim; float scale; uint32_t has_gate; uint32_t q_offset; uint32_t _pad1; } DexterQsaAttnParams;

void mc_cmd_dexter_vit_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    DexterVitAttnParams p = { N, n_heads, head_dim, 1.0f / sqrtf((float)head_dim) };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_attn_tiled];
    [cmd->enc setBuffer:Q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:K->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:V->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_dexter_qsa_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    DexterQsaAttnParams p = { B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qsa_attn_tiled];
    [cmd->enc setBuffer:Q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:K->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:V->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:(gate ? gate->buf : Q->buf) offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, n_qheads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct { uint32_t seq_len; uint32_t D; uint32_t K_pad; float eps; } DexterPtrPrepParams;
typedef struct { uint32_t seq_len; uint32_t n_queries; uint32_t H_p; float inv_sqrt_hp; } DexterPtrLseParams;
typedef struct { uint32_t B; uint32_t inter; } DexterSwigluSplitParams;

void mc_cmd_dexter_pointer_prep_keys(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* out, uint32_t seq_len, uint32_t D, uint32_t K_pad, float eps) {
    DexterPtrPrepParams p = { seq_len, D, K_pad, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_prep_keys];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:img_pos->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_pointer_lse(MetalCmd* cmd, MetalBuf* keys, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t H_p, float inv_sqrt_hp) {
    DexterPtrLseParams p = { seq_len, n_queries, H_p, inv_sqrt_hp };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_lse];
    [cmd->enc setBuffer:keys->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:queries->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:scores_out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_swiglu_split(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out, uint32_t B, uint32_t inter) {
    DexterSwigluSplitParams p = { B, inter };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_swiglu_split];
    [cmd->enc setBuffer:gu->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((inter + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_swiglu_split_h_off(MetalCmd* cmd, MetalBuf* gu, size_t gu_off, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t inter) {
    DexterSwigluSplitParams p = { B, inter };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_swiglu_split_h];
    [cmd->enc setBuffer:gu->buf offset:gu_off atIndex:0];
    [cmd->enc setBuffer:out_h->buf offset:out_off atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((inter + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_swiglu_split_h(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out_h, uint32_t B, uint32_t inter) {
    mc_cmd_dexter_swiglu_split_h_off(cmd, gu, 0, out_h, 0, B, inter);
}

void mc_cmd_dexter_gdn_prefill(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset) {
    struct { uint32_t n_kheads, n_vheads, dim, B; float eps, qscale; uint32_t z_stride, z_offset; } p = { n_kheads, n_vheads, dim, B, eps, qscale, z_stride, z_offset };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_prefill_wy];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:state->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:7];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:8];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_dexter_gdn_prefill_sram(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags) {
    struct { uint32_t n_kheads, n_vheads, dim, B; float eps, qscale; uint32_t ba_stride, ba_offset, state_flags, _pad; } sp = { n_kheads, n_vheads, dim, B, eps, qscale, ba_stride, ba_offset, state_flags, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_prefill_sram];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out_f32->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [cmd->enc setBuffer:(s_state ? s_state->buf : out_f32->buf) offset:0 atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    struct { uint32_t n_vheads, B; float eps; uint32_t z_stride, z_offset, _pad; } np = { n_vheads, B, eps, z_stride, z_offset, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_norm_silu_h];
    [cmd->enc setBuffer:out_f32->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_h->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&np length:sizeof(np) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_dexter_qk_mrope_h(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset) {
    struct { uint32_t n_qheads, n_kvheads, dim, B, rotary_dim; float eps; uint32_t has_gate, kv_offset; } p = { n_qheads, n_kvheads, dim, B, rotary_dim, eps, has_gate, kv_offset };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qk_mrope_h];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:9];
    if (gate_out) {
        [cmd->enc setBuffer:gate_out->buf offset:0 atIndex:10];
    } else {
        [cmd->enc setBuffer:q_out->buf offset:0 atIndex:10];
    }
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:11];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_dexter_qsa_attn_fast_off(MetalCmd* cmd, MetalBuf* Q, size_t q_byte_off, MetalBuf* K, MetalBuf* V, MetalBuf* gate, size_t gate_byte_off, MetalBuf* out, size_t out_byte_off, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    struct { uint32_t B, n_qheads, n_kvheads, dim; float scale; uint32_t has_gate, q_offset, _pad; } p = { B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qsa_attn_fast];
    [cmd->enc setBuffer:Q->buf offset:q_byte_off atIndex:0];
    [cmd->enc setBuffer:K->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:V->buf offset:0 atIndex:2];
    if (gate) {
        [cmd->enc setBuffer:gate->buf offset:gate_byte_off atIndex:3];
    } else {
        [cmd->enc setBuffer:Q->buf offset:q_byte_off atIndex:3];
    }
    [cmd->enc setBuffer:out->buf offset:out_byte_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, n_qheads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_dexter_qsa_attn_fast(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    mc_cmd_dexter_qsa_attn_fast_off(cmd, Q, 0, K, V, gate, 0, out, 0, B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset);
}

void mc_cmd_dexter_gdn_prefill_fast(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, MetalBuf* wy_w, MetalBuf* wy_u0, MetalBuf* wy_qdec, MetalBuf* wy_kdec, MetalBuf* wy_m, MetalBuf* wy_decay, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags, MetalBuf* s_state_mid, uint32_t save_mid_chunks) {
    uint32_t n_chunks = (B + 15u) / 16u;
    struct { uint32_t n_kheads, n_vheads, dim, B; float eps, qscale; uint32_t ba_stride, ba_offset, state_flags, n_chunks, save_mid_chunks; } fp = { n_kheads, n_vheads, dim, B, eps, qscale, ba_stride, ba_offset, state_flags, n_chunks, save_mid_chunks };
    MetalBuf* st_buf = s_state ? s_state : out_f32;
    MetalBuf* st_mid_buf = s_state_mid ? s_state_mid : st_buf;

    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_wy_prep];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:wy_w->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:wy_u0->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:wy_qdec->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:wy_kdec->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:wy_m->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:wy_decay->buf offset:0 atIndex:9];
    [cmd->enc setBytes:&fp length:sizeof(fp) atIndex:10];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_state_scan];
    [cmd->enc setBuffer:wy_w->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:wy_u0->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:wy_qdec->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:wy_kdec->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:wy_m->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:wy_decay->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:out_f32->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:st_buf->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:st_mid_buf->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&fp length:sizeof(fp) atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    struct { uint32_t n_vheads, B; float eps; uint32_t z_stride, z_offset, _pad; } np = { n_vheads, B, eps, z_stride, z_offset, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_norm_silu_h];
    [cmd->enc setBuffer:out_f32->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_h->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&np length:sizeof(np) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// Snapshot for MLX expert placement after KV and shared weights are allocated.
// Inactive pages are only partly reclaimable. Keep 1 GiB for other processes.
#include <mach/mach.h>
uint64_t mc_expert_headroom(void) {
    vm_statistics64_data_t vm = {0};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t rc = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (rc != KERN_SUCCESS) return 0;
    uint64_t estimate = ((uint64_t)vm.free_count + vm.inactive_count / 2) * vm_page_size;
    const uint64_t reserve = 1ull << 30;
    return estimate > reserve ? estimate - reserve : 0;
}

int mc_cmd_min_p_mask(MetalCmd* cmd, MetalBuf* logits, MetalBuf* best, MetalBuf* mask, uint32_t vocab, float offset) {
    id<MTLComputePipelineState> pso = cmd->mc->pso_min_p_mask;
    if (!pso || pso.threadExecutionWidth != 32 || !vocab) return 0;
    [cmd->enc setComputePipelineState:pso];
    [cmd->enc setBuffer:logits->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:best->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:mask->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
    [cmd->enc setBytes:&offset length:sizeof(offset) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((vocab+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    return 1;
}

void mc_bench_route_groups(MetalCmd* cmd, MetalBuf* w, MetalBuf* bias, MetalBuf* x, MetalBuf* ids, MetalBuf* weights, uint32_t B, uint32_t groups) {
    if (groups != 4 && groups != 8 && groups != 16 && groups != 32) return;
    encode_moe_route_groups(cmd->enc, cmd->mc, w, bias, x, 0, ids, weights, 2304, 8, 8.0f, B, groups);
}
