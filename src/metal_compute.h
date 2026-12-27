#ifndef METAL_COMPUTE_H
#define METAL_COMPUTE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalCompute MetalCompute;
typedef struct MetalBuf MetalBuf;

typedef struct {
    char device_name[128];
    uint64_t wired_max_bytes;
    uint64_t wired_allocated_bytes;
    uint32_t max_threads_nvfp4;
    uint32_t max_threads_q8_0;
    uint32_t max_threads_bf16;
} MetalComputeInfo;

// Create compute context, compile metallib/source, enforce wired budget (< 11.0 GiB)
MetalCompute* mc_create(const char* metal_source_path, uint64_t max_budget_bytes, MetalComputeInfo* out_info);
MetalCompute* mc_create_from_source(const char* metal_source_utf8, size_t source_len, uint64_t max_budget_bytes, MetalComputeInfo* out_info);
void mc_destroy(MetalCompute* mc);

// Tracked StorageModeShared buffer allocation (asserts total <= max_budget_bytes)
MetalBuf* mc_alloc_buf(MetalCompute* mc, size_t bytes, const char* tag);
void mc_free_buf(MetalCompute* mc, MetalBuf* buf);
void* mc_buf_ptr(MetalBuf* buf);
size_t mc_buf_len(MetalBuf* buf);
uint64_t mc_wired_allocated(MetalCompute* mc);
double mc_now_ms(void);
uint64_t mc_device_wired_max(void);

// Synchronous single-op dispatchers (for parity tests and microbenchmarks; returns GPU ms)
double mc_run_gemv_nvfp4(MetalCompute* mc, MetalBuf* W, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, float outer_scale, uint32_t iters);
double mc_run_gemv_q8_0(MetalCompute* mc, MetalBuf* W, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t iters);
double mc_run_gemv_bf16(MetalCompute* mc, MetalBuf* W, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t iters);
double mc_run_rmsnorm(MetalCompute* mc, MetalBuf* x, MetalBuf* weight, MetalBuf* out, uint32_t N, float eps, uint32_t has_weight);
double mc_run_swiglu_softcap(MetalCompute* mc, MetalBuf* gate, MetalBuf* up, MetalBuf* out, uint32_t N, float gate_cap, float up_cap);

// Inkling 2 specific single-op dispatchers (for f64 parity oracle & microbenchmarks)
double mc_run_attnres_mix(MetalCompute* mc, MetalBuf* state_pool, MetalBuf* queries, MetalBuf* out,
                          uint32_t D, uint32_t n_states, uint32_t n_q, float eps, const uint32_t* state_offsets);
double mc_run_ctrl_pair_norm(MetalCompute* mc, MetalBuf* dest, MetalBuf* msg, MetalBuf* pair, uint32_t D);
double mc_run_ctrl_blend(MetalCompute* mc, MetalBuf* dest, MetalBuf* msg, MetalBuf* gain, MetalBuf* forget, MetalBuf* out, uint32_t D);
double mc_run_post_conv(MetalCompute* mc, MetalBuf* x, MetalBuf* taps, MetalBuf* ring, MetalBuf* resid, MetalBuf* out,
                        uint32_t D, uint32_t pos, uint32_t has_resid);
double mc_run_attn_prepare(MetalCompute* mc,
                           MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                           MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                           MetalBuf* q_scale, MetalBuf* r_scale,
                           MetalBuf* k_ring, MetalBuf* v_ring,
                           MetalBuf* k_cache, MetalBuf* v_cache,
                           MetalBuf* q_out, MetalBuf* r_out,
                           uint32_t pos, uint32_t cap, uint32_t full,
                           float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps);
double mc_run_attn_decode(MetalCompute* mc,
                          MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                          MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* out,
                          uint32_t pos, uint32_t cap, uint32_t window);
double mc_run_moe_route_top8(MetalCompute* mc, MetalBuf* W_router, MetalBuf* bias, MetalBuf* x,
                             MetalBuf* out_ids, MetalBuf* out_weights, uint32_t K, uint32_t top_k, float scale);
double mc_run_moe_nvfp4_fused(MetalCompute* mc, MetalBuf* experts_base, MetalBuf* expert_ids, MetalBuf* expert_w,
                              MetalBuf* x, MetalBuf* h_mid, MetalBuf* y_out,
                              uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap,
                              uint64_t blob_bytes, uint32_t iters);
double mc_run_moe_q8_0_fused(MetalCompute* mc, MetalBuf* experts_base, MetalBuf* expert_ids, MetalBuf* expert_w,
                             MetalBuf* x, MetalBuf* h_mid, MetalBuf* y_out,
                             uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap,
                             uint64_t blob_bytes, uint32_t iters);
double mc_run_logit_softcap(MetalCompute* mc, MetalBuf* x, uint32_t N, float cap);

// ============================================================================
// Batched Command Buffer Encoder (0 CPU syncs inside 36-visit Looped Core!)
// ============================================================================
typedef struct MetalCmd MetalCmd;

MetalCmd* mc_cmd_begin(MetalCompute* mc);
void mc_cmd_commit(MetalCmd* cmd);                                  // non-blocking GPU submit
void mc_cmd_flush(MetalCmd* cmd);                                   // non-blocking submit + open next CB in-place (zero leak)
void mc_commit_residency(MetalCompute* mc);                         // eagerly commit MTLResidencySet during load (avoids first-prefill stall)
double mc_cmd_wait(MetalCmd* cmd, int* out_err);                    // checks cb.status, returns GPU ms, frees cmd
double mc_cmd_commit_and_wait(MetalCmd* cmd, int* out_err);         // commit + wait convenience wrapper

void mc_cmd_rmsnorm(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight);
void mc_cmd_gemv_q8_0(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K);
void mc_cmd_hc_down_inject_q8(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* lo, MetalBuf* inj, uint32_t rank, uint32_t hc, uint32_t K, uint32_t B);
void mc_cmd_hc_up_mix_q8(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* xn, MetalBuf* mixed, uint32_t D, uint32_t hc, uint32_t K, uint32_t B);
void mc_cmd_hc_up_mix_q6(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* xn, MetalBuf* mixed, uint32_t D, uint32_t hc, uint32_t K, uint32_t B);
void mc_cmd_shexp_gu_swiglu_q8(MetalCmd* cmd, MetalBuf* W_g, MetalBuf* W_u, MetalBuf* x, size_t x_off, MetalBuf* shgate, MetalBuf* out, uint32_t M, uint32_t K);
void mc_cmd_shexp_down_hc_q8(MetalCmd* cmd, MetalBuf* W_d, MetalBuf* x, MetalBuf* moe, MetalBuf* streams, MetalBuf* inj, uint32_t M, uint32_t K, uint32_t D, uint32_t hc);
void mc_cmd_shexp_gu_swiglu_q8_b(MetalCmd* cmd, MetalBuf* W_g, MetalBuf* W_u, MetalBuf* x, size_t x_off, MetalBuf* shgate, MetalBuf* out, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_shexp_down_hc_q8_b(MetalCmd* cmd, MetalBuf* W_d, MetalBuf* x, MetalBuf* moe, MetalBuf* streams, MetalBuf* inj, uint32_t M, uint32_t K, uint32_t D, uint32_t hc, uint32_t B);
void mc_cmd_gemv_bf16(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K);
void mc_cmd_attnres_mix(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries, MetalBuf* out, size_t out_off,
                        uint32_t D, uint32_t n_states, uint32_t n_q, float eps, const uint32_t* state_offsets);
void mc_cmd_ctrl_pair_norm(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, MetalBuf* msg, size_t msg_off, MetalBuf* pair, uint32_t D);
void mc_cmd_ctrl_blend(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, MetalBuf* msg, size_t msg_off,
                       MetalBuf* gain, MetalBuf* forget, MetalBuf* out, size_t out_off, uint32_t D);
void mc_cmd_ctrl_pair_norm_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                             MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                             MetalBuf* pair, uint32_t D, uint32_t B);
void mc_cmd_ctrl_blend_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                         MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                         MetalBuf* gain, MetalBuf* forget, MetalBuf* out, size_t out_off, uint32_t out_stride,
                         uint32_t D, uint32_t B);
void mc_cmd_ctrl_fused_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                         MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                         MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                         MetalBuf* h64_scratch, MetalBuf* out, size_t out_off, uint32_t out_stride,
                         uint32_t D, float eps, uint32_t B);
void mc_cmd_ctrl_fused_legacy_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride,
                                MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                                MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                                MetalBuf* h64_scratch, MetalBuf* out, size_t out_off, uint32_t out_stride,
                                uint32_t D, float eps, uint32_t B);
double mc_run_ctrl_fused_b(MetalCompute* mc, MetalBuf* dest, uint32_t dest_stride,
                           MetalBuf* msg, uint32_t msg_stride,
                           MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                           MetalBuf* h64_scratch, MetalBuf* out, uint32_t out_stride,
                           uint32_t D, float eps, uint32_t B);
void mc_cmd_post_conv(MetalCmd* cmd, MetalBuf* x, MetalBuf* taps, MetalBuf* ring, size_t ring_off,
                      MetalBuf* resid, size_t resid_off, MetalBuf* out, size_t out_off,
                      uint32_t D, uint32_t pos, uint32_t has_resid);
void mc_cmd_attn_prepare(MetalCmd* cmd,
                         MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                         MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                         MetalBuf* q_scale, MetalBuf* r_scale,
                         MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                         MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                         MetalBuf* q_out, MetalBuf* r_out,
                         uint32_t pos, uint32_t cap, uint32_t full,
                         float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps);
void mc_cmd_attn_decode(MetalCmd* cmd,
                        MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                        MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                        MetalBuf* v_cache, size_t v_cache_off, MetalBuf* out,
                        uint32_t pos, uint32_t cap, uint32_t window);
void mc_cmd_moe_route_top8(MetalCmd* cmd, MetalBuf* W_router, MetalBuf* bias, MetalBuf* x, size_t x_off,
                           MetalBuf* out_ids, MetalBuf* out_weights, uint32_t K, uint32_t top_k, float scale);
void mc_cmd_moe_nvfp4(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                      MetalBuf* expert_ids, MetalBuf* expert_w,
                      MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out,
                      uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_q8_0(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                     MetalBuf* expert_ids, MetalBuf* expert_w,
                     MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out,
                     uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_residual_rmsnorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* delta, MetalBuf* w, MetalBuf* out, uint32_t N, float eps, uint32_t B);
void mc_cmd_rmsnorm_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight, uint32_t B);
void mc_cmd_gemv_q8_0_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_bf16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_moe_route_top8_b(MetalCmd* cmd, MetalBuf* W_router, MetalBuf* bias, MetalBuf* x, size_t x_off,
                             MetalBuf* out_ids, MetalBuf* out_weights, uint32_t K, uint32_t top_k, float scale, uint32_t B);
void mc_cmd_moe_nvfp4_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                          MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off,
                          MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_nvfp4_gu_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off, MetalBuf* expert_ids, size_t ids_off, MetalBuf* x, size_t x_off, MetalBuf* h_mid, uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_nvfp4_down_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off, MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off, uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_q8_0_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                         MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off,
                         MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                         uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_q8_0_gu_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off, MetalBuf* expert_ids, size_t ids_off, MetalBuf* x, size_t x_off, MetalBuf* h_mid, uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_q8_0_down_off(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off, MetalBuf* expert_ids, size_t ids_off, MetalBuf* expert_w, size_t w_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off, uint32_t D, uint32_t N_ff, uint32_t top_k, float gate_cap, float up_cap, uint64_t blob_bytes);
int mc_last_gpu_interval(MetalCompute* mc, double* out_start_ms, double* out_end_ms);
void mc_cmd_post_conv_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* taps, MetalBuf* ring, size_t ring_off,
                          MetalBuf* resid, size_t resid_off, MetalBuf* out, size_t out_off,
                          uint32_t D, uint32_t pos, uint32_t has_resid);
void mc_cmd_attn_prepare_off(MetalCmd* cmd,
                             MetalBuf* yq, size_t yq_off, MetalBuf* yk, size_t yk_off, MetalBuf* yv, size_t yv_off, MetalBuf* yr, size_t yr_off,
                             MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, size_t k_dt_off, MetalBuf* v_dt, size_t v_dt_off,
                             MetalBuf* q_scale, MetalBuf* r_scale,
                             MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                             MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                             MetalBuf* q_out, size_t q_out_off, MetalBuf* r_out, size_t r_out_off,
                             uint32_t pos, uint32_t cap, uint32_t full,
                             float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps);
void mc_cmd_attn_decode_off(MetalCmd* cmd,
                            MetalBuf* q, size_t q_off, MetalBuf* r, size_t r_off, MetalBuf* sink, size_t sink_off,
                            MetalBuf* gate_attn, size_t gate_off, MetalBuf* rel_table,
                            MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                            MetalBuf* out, size_t out_off, uint32_t pos, uint32_t cap, uint32_t window);
void mc_cmd_attn_decode_b(MetalCmd* cmd,
                          MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn, MetalBuf* rel_table,
                          MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                          MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B);
void mc_cmd_logit_softcap(MetalCmd* cmd, MetalBuf* x, uint32_t N, float cap);
void mc_cmd_swiglu(MetalCmd* cmd, MetalBuf* gate, MetalBuf* up, MetalBuf* out, uint32_t N, float gate_cap, float up_cap);
void mc_cmd_vec_add(MetalCmd* cmd, MetalBuf* a, size_t a_off, MetalBuf* b, size_t b_off, MetalBuf* bias, MetalBuf* dst, size_t dst_off, uint32_t N, uint32_t D, uint32_t has_bias);
void mc_cmd_ablate_2dir_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* dirs, size_t dirs_off, uint32_t D, uint32_t B, float scale);
void mc_cmd_majorana_fwht(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, MetalBuf* sign_bits, size_t sign_off, uint32_t D, uint32_t block, uint32_t B, uint32_t flags, float wscale);
void mc_cmd_majorana_gemv_v4(MetalCmd* cmd, MetalBuf* trellis, size_t trellis_off, MetalBuf* wave_gamma, size_t wg_off, MetalBuf* t256, MetalBuf* x_rot, size_t x_off, MetalBuf* z_out, size_t z_off, uint32_t M, uint32_t N, uint32_t B, uint32_t tbits, uint32_t words_per_tile);
void mc_cmd_majorana_gemv_v1(MetalCmd* cmd, MetalBuf* trellis, size_t trellis_off, MetalBuf* wave_gamma, size_t wg_off, MetalBuf* t_full, MetalBuf* x_rot, size_t x_off, MetalBuf* z_out, size_t z_off, uint32_t M, uint32_t N, uint32_t B, uint32_t K, uint32_t words_per_tile, uint32_t a0, uint32_t a1);
void mc_cmd_majorana_moe_top8_b(MetalCmd* cmd, MetalBuf* layer_buf, MetalBuf* descs, MetalBuf* t256, MetalBuf* tfull_e, MetalBuf* router_ids, MetalBuf* router_w, MetalBuf* group_meta, MetalBuf* x_in, MetalBuf* x_rot_g, MetalBuf* x_rot_u, MetalBuf* z_g, MetalBuf* z_u, MetalBuf* h_rot, MetalBuf* z_d, MetalBuf* moe_out, uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap);
void mc_cmd_majorana_repack_vq4d(MetalCmd* cmd, MetalBuf* layer_buf, MetalBuf* descs, MetalBuf* t256, MetalBuf* tfull_e, MetalBuf* vq_lut, MetalBuf* vq_buf, uint32_t D, uint32_t N_FF, uint32_t n_experts);
void mc_cmd_majorana_vq4d_moe_top8_b(MetalCmd* cmd, MetalBuf* vq_buf, MetalBuf* signs_buf, MetalBuf* descs, MetalBuf* vq_lut, MetalBuf* router_ids, MetalBuf* router_w, MetalBuf* group_meta, MetalBuf* x_in, MetalBuf* x_rot_g, MetalBuf* x_rot_u, MetalBuf* z_g, MetalBuf* z_u, MetalBuf* h_rot, MetalBuf* z_d, MetalBuf* moe_out, uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap);
void mc_cmd_majorana_vq2_moe_top8_b(MetalCmd* cmd, MetalBuf* vq_buf, MetalBuf* signs_buf, MetalBuf* descs, MetalBuf* vq_lut, MetalBuf* router_ids, MetalBuf* router_w, MetalBuf* group_meta, MetalBuf* x_in, MetalBuf* x_rot_g, MetalBuf* x_rot_u, MetalBuf* z_g, MetalBuf* z_u, MetalBuf* h_rot, MetalBuf* z_d, MetalBuf* moe_out, uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap, uint32_t vq_mode);
void mc_cmd_copy_f32(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, uint32_t N);
void mc_cmd_loopcd_extrap_b(MetalCmd* cmd, MetalBuf* state, size_t final_off, MetalBuf* ref, size_t ref_off, uint32_t D, uint32_t B, float omega, float eps);
void mc_cmd_dspark_mix(MetalCmd* cmd, MetalBuf* tap, size_t tap_off, MetalBuf* n0, MetalBuf* n1, MetalBuf* n2, MetalBuf* n3,
                       MetalBuf* out_mix, MetalBuf* fr_ring, uint32_t D, uint32_t B, uint32_t tap_stride, uint32_t pos0, float eps, const float* alpha16);
void mc_cmd_dspark_qk_rope(MetalCmd* cmd, MetalBuf* x_in, MetalBuf* v_in, MetalBuf* h_norm,
                           MetalBuf* out_f32, MetalBuf* k_cache, MetalBuf* v_cache,
                           uint32_t n_heads, uint32_t B, uint32_t pos0, uint32_t cap, uint32_t write_kv, float eps, float rope_base);
void mc_cmd_dspark_attn(MetalCmd* cmd, MetalBuf* q_blk, MetalBuf* k_blk, MetalBuf* v_blk,
                        MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* out,
                        uint32_t pos0, uint32_t B, uint32_t cap, uint32_t window);
void mc_cmd_dspark_markov_step(MetalCmd* cmd, MetalBuf* ctx_h, size_t ctx_h_off, MetalBuf* ctx_f, MetalBuf* rnn_b,
                               MetalBuf* w_sp, MetalBuf* w1_row, MetalBuf* state_in, size_t st_in_off,
                               MetalBuf* state_out, size_t st_out_off, MetalBuf* latent);
void mc_cmd_dspark_markov_step_fb(MetalCmd* cmd, MetalBuf* ctx_h, size_t ctx_h_off, MetalBuf* ctx_f, MetalBuf* rnn_b,
                                  MetalBuf* w_sp, MetalBuf* w1_full, MetalBuf* state_in, size_t st_in_off,
                                  MetalBuf* state_out, size_t st_out_off, MetalBuf* latent,
                                  MetalBuf* draft_ids, uint32_t step, uint32_t w1_vocab);
void mc_cmd_barrier(MetalCmd* cmd);

// 4-thread parallel F_NOCACHE pread directly into MetalBuf (StorageModeShared, zero-copy)
typedef struct MetalPrefetch MetalPrefetch;
typedef struct {
    MetalBuf* dst_buf;
    uint64_t file_offset;
    uint64_t dst_offset;
    size_t blob_bytes;
} PrefetchJob;

int mc_open_nocache(const char* path);
void mc_close_fd(int fd);
double mc_pread_batch(int fd, MetalBuf* dst_buf, const uint64_t* file_offsets, const uint64_t* dst_offsets,
                      size_t blob_bytes, size_t count, int* out_ok);
double mc_pread_raw_batch(int fd, uint8_t* dst_base, const uint64_t* file_offsets, const uint64_t* dst_offsets,
                          size_t blob_bytes, size_t count, int* out_ok);
MetalPrefetch* mc_prefetch_start(int fd, const PrefetchJob* jobs, size_t count);
double mc_prefetch_wait(MetalPrefetch* pf, int* out_ok); // returns wall ms, sets out_ok=1 iff all bytes read

void mc_cmd_moe_nvfp4_grouped(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                              MetalBuf* expert_ids, MetalBuf* expert_w, MetalBuf* group_meta,
                              MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                              uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                              float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_q8_0_grouped(MetalCmd* cmd, MetalBuf* experts_base, size_t experts_off,
                             MetalBuf* expert_ids, MetalBuf* expert_w, MetalBuf* group_meta,
                             MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                             uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                             float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_wave(MetalCmd* cmd, int is_q8, MetalBuf* experts_base, size_t experts_off,
                     MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp,
                     uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t n_tiles,
                     float gate_cap, float up_cap, uint64_t blob_bytes);
void mc_cmd_moe_reduce_rows(MetalCmd* cmd, MetalBuf* group_meta, MetalBuf* down_tmp, MetalBuf* y_out,
                            uint32_t D, uint32_t B, uint32_t top_k);
double mc_run_gemv_mlx_q3_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K);
double mc_run_gemv_mlx_q6_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K);
double mc_run_gemv_mlx_q8_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K);
void mc_cmd_gemv_mlx_q6_g64_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_mlx_q8_g64_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_mlx_q8_g64_fused_proj_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi,
                                         MetalBuf* x_q, size_t xq_off, MetalBuf* x_k, size_t xk_off, MetalBuf* x_v, size_t xv_off,
                                         MetalBuf* y0, MetalBuf* y1, MetalBuf* y2, MetalBuf* y3, MetalBuf* y4, MetalBuf* y5,
                                         uint32_t M, uint32_t K, uint32_t B, uint32_t mode);
double mc_run_moe_mlx_q3_fused(MetalCompute* mc, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* x, MetalBuf* h_mid, MetalBuf* y_out,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                               uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                               uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_w, uint64_t stride_sb);
void mc_cmd_moe_mlx_q3_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                         MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                         uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                         float gate_cap, float up_cap,
                         uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                         uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                         uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                         uint64_t stride_w, uint64_t stride_sb);
void mc_cmd_moe_mlx_q3_grouped(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                               uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                               uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_w, uint64_t stride_sb);
void mc_cmd_moe_mlx_q25_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                          MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                          float gate_cap, float up_cap,
                          uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                          uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                          uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                          uint64_t stride_w_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2);
void mc_cmd_moe_mlx_q25_lora_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                               uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                               uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_w_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2,
                               MetalBuf* expert_ids, MetalBuf* B1, MetalBuf* B3, MetalBuf* t1, MetalBuf* t3, uint32_t r);
void mc_cmd_moe_lora_w2_a_reduce_b(MetalCmd* cmd, MetalBuf* A2, MetalBuf* expert_ids, MetalBuf* exp_w,
                                   MetalBuf* h_mid, MetalBuf* t2_out, uint32_t N_ff, uint32_t r, uint32_t top_k, uint32_t B);
void mc_cmd_moe_mlx_q25_grouped(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                                MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                                uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                                float gate_cap, float up_cap,
                                uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                                uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                                uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                                uint64_t stride_w_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2);
void mc_cmd_gemv_bf16_add_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
double mc_run_gemm_mlx_q6_g64_b(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B);
double mc_run_gemm_mlx_q8_g64_b(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B);
double mc_run_moe_mlx_q3_grouped(MetalCompute* mc, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                                 MetalBuf* group_meta, MetalBuf* x, MetalBuf* h_mid, MetalBuf* down_tmp, MetalBuf* y_out,
                                 uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                                 float gate_cap, float up_cap,
                                 uint64_t off_gw, uint64_t off_gs, uint64_t off_gb,
                                 uint64_t off_uw, uint64_t off_us, uint64_t off_ub,
                                 uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                                 uint64_t stride_w, uint64_t stride_sb);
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
                                float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps);
void mc_cmd_attn_decode_q8_b(MetalCmd* cmd, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                             MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                             MetalBuf* v_cache, size_t v_cache_off,
                             MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                             MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B);
void mc_cmd_attn_decode_q4_b(MetalCmd* cmd, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                             MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                             MetalBuf* v_cache, size_t v_cache_off,
                             MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                             MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B);
int mc_run_attn_prefill_q8_compare(MetalCompute* mc, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                   MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache,
                                   MetalBuf* k_scale, MetalBuf* v_scale,
                                   MetalBuf* out_prefill, MetalBuf* out_decode,
                                   uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                   uint32_t iters, double* out_prefill_ms, double* out_decode_ms);
int mc_run_attn_prefill_f16_compare(MetalCompute* mc, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                    MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache,
                                    MetalBuf* out_prefill, MetalBuf* out_decode,
                                    uint32_t pos0, uint32_t cap, uint32_t window, uint32_t B,
                                    uint32_t iters, double* out_prefill_ms, double* out_decode_ms);
int mc_run_attn_splitk_compare(MetalCompute* mc, MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                               MetalBuf* rel_table, MetalBuf* k_cache, MetalBuf* v_cache,
                               MetalBuf* k_scale, MetalBuf* v_scale,
                               MetalBuf* out_splitk, MetalBuf* out_single,
                               uint32_t pos0, uint32_t cap, uint32_t B, uint32_t is_q8,
                               uint32_t iters, double* out_splitk_ms, double* out_single_ms);
double mc_run_attn_q8(MetalCompute* mc, MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                      MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                      MetalBuf* q_scale, MetalBuf* r_scale, MetalBuf* k_ring, MetalBuf* v_ring,
                      MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* k_scale, MetalBuf* v_scale,
                      MetalBuf* q_out, MetalBuf* r_out, MetalBuf* sink, MetalBuf* gate_attn,
                      MetalBuf* rel_table, MetalBuf* out,
                      uint32_t pos, uint32_t cap, uint32_t full,
                      float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps);
void mc_cmd_rmsnorm_strided_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off,
                              uint32_t N, uint32_t in_stride, float eps, uint32_t has_weight, uint32_t B);
void mc_cmd_attnres_mix_b(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries, MetalBuf* out, size_t out_off,
                          uint32_t D, uint32_t n_states, uint32_t n_q, float eps, const uint32_t* state_offsets, uint32_t B);
void mc_cmd_post_conv_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* taps, MetalBuf* ring, size_t ring_off,
                        MetalBuf* resid, size_t resid_off, MetalBuf* out, size_t out_off,
                        uint32_t D, uint32_t pos, uint32_t has_resid, uint32_t B);
void mc_cmd_attn_prepare_b(MetalCmd* cmd,
                           MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                           MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                           MetalBuf* q_scale, MetalBuf* r_scale,
                           MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                           MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                           MetalBuf* q_out, MetalBuf* r_out,
                           uint32_t pos, uint32_t cap, uint32_t full,
                           float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B);
void mc_cmd_attn_prepare_q8_b(MetalCmd* cmd,
                              MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                              MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                              MetalBuf* q_scale, MetalBuf* r_scale,
                              MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                              MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                              MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                              MetalBuf* q_out, MetalBuf* r_out,
                              uint32_t pos, uint32_t cap, uint32_t full,
                              float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B);
void mc_cmd_attn_prepare_q4_b(MetalCmd* cmd,
                              MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                              MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                              MetalBuf* q_scale, MetalBuf* r_scale,
                              MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                              MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                              MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                              MetalBuf* q_out, MetalBuf* r_out,
                              uint32_t pos, uint32_t cap, uint32_t full,
                              float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B);
void mc_cmd_argmax_conf(MetalCmd* cmd, MetalBuf* logits, MetalBuf* out_ids, size_t ids_off, MetalBuf* out_confs, size_t confs_off, uint32_t V, uint32_t B, uint32_t compute_conf);
int mc_cmd_min_p_mask(MetalCmd* cmd, MetalBuf* logits, MetalBuf* best, MetalBuf* mask, uint32_t vocab, float offset);
void mc_bench_route_groups(MetalCmd* cmd, MetalBuf* w, MetalBuf* bias, MetalBuf* x, MetalBuf* ids, MetalBuf* weights, uint32_t B, uint32_t groups);
void mc_cmd_argmax_conf_softcap(MetalCmd* cmd, MetalBuf* logits, MetalBuf* out_ids, size_t ids_off, MetalBuf* out_confs, size_t confs_off, uint32_t V, uint32_t B, uint32_t compute_conf, float softcap);
void mc_run_argmax_conf(MetalCompute* mc, MetalBuf* logits, MetalBuf* out_ids, MetalBuf* out_confs, uint32_t V, uint32_t B, uint32_t compute_conf);
int mc_run_argmax_conf_bench(MetalCompute* mc, MetalBuf* logits, MetalBuf* out_ids, MetalBuf* out_confs, uint32_t V, uint32_t B, uint32_t compute_conf, uint32_t iters, double* out_split_ms, double* out_single_ms);
uint8_t* mc_decode_image_rgba(const uint8_t* data, size_t len, uint32_t* out_w, uint32_t* out_h);
void mc_free_rgba(uint8_t* ptr);
void mc_cmd_vit_layernorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* w_bf16, MetalBuf* b_bf16, MetalBuf* out, uint32_t N, uint32_t D, float eps);
void mc_cmd_vit_add_bias_bf16(MetalCmd* cmd, MetalBuf* y, MetalBuf* b_bf16, uint32_t N, uint32_t D);
void mc_cmd_vit_rope_2d(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* pos_hw, uint32_t N, uint32_t n_heads, uint32_t head_dim, float theta);
void mc_cmd_vit_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* v, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_vit_gelu(MetalCmd* cmd, MetalBuf* x, uint32_t count);
void mc_cmd_vit_layerscale_resid(MetalCmd* cmd, MetalBuf* resid, MetalBuf* x, MetalBuf* gamma_bf16, uint32_t N, uint32_t D);
void mc_cmd_gemv_q4_k_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q4_k_v4(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q4_k_fast(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q4_k_fast_b24(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q6_k_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q6_k_fast(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q6_k_fast_b24(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q5_k_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q5_k_fast(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_q5_k_fast_b2(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemv_f32_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_vec_scale(MetalCmd* cmd, MetalBuf* x, size_t x_off, float scale, uint32_t N);
void mc_cmd_vec_scale_sigmoid_rows(MetalCmd* cmd, MetalBuf* x, MetalBuf* gate, uint32_t N, uint32_t B);
void mc_cmd_swiglu_scale_sigmoid(MetalCmd* cmd, MetalBuf* gate, MetalBuf* up, MetalBuf* shgate, MetalBuf* out, uint32_t N, uint32_t B);
void mc_cmd_hc_norm(MetalCmd* cmd, MetalBuf* x, MetalBuf* gamma, MetalBuf* out, uint32_t D, uint32_t hc, float eps, uint32_t rows);
void mc_cmd_hc_lo_silu(MetalCmd* cmd, MetalBuf* raw, MetalBuf* out, uint32_t N, uint32_t hc);
void mc_cmd_hc_split_lo_silu(MetalCmd* cmd, MetalBuf* loinj, MetalBuf* lo, MetalBuf* inj, uint32_t rank, uint32_t hc, uint32_t B);
void mc_cmd_hc_mix(MetalCmd* cmd, MetalBuf* xn, MetalBuf* gate, MetalBuf* mixed, uint32_t D, uint32_t hc, uint32_t B);
void mc_cmd_hc_combine(MetalCmd* cmd, MetalBuf* streams, MetalBuf* out, MetalBuf* inj_raw, uint32_t D, uint32_t hc, uint32_t B);
void mc_cmd_hc_combine_add2(MetalCmd* cmd, MetalBuf* streams, MetalBuf* a, MetalBuf* b_vec, MetalBuf* inj_raw, uint32_t D, uint32_t hc, uint32_t B);
void mc_cmd_hc_combine_add2_off(MetalCmd* cmd, MetalBuf* streams, size_t streams_off, MetalBuf* a, MetalBuf* b_vec, MetalBuf* inj_raw, uint32_t D, uint32_t hc, uint32_t B);
void mc_cmd_ple_gather(MetalCmd* cmd, MetalBuf* table, MetalBuf* row_ids, MetalBuf* out, uint32_t n_heads, uint32_t row_dim, uint32_t row_bytes);
void mc_cmd_moe_route_softmax_top8_bf16(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* out_ids, MetalBuf* out_w, uint32_t K, uint32_t n_expert, uint32_t top_k, float scale, uint32_t B);
void mc_cmd_moe_route_softmax_top8_bf16_shgate(MetalCmd* cmd, MetalBuf* W, MetalBuf* W_shgate, MetalBuf* x, MetalBuf* out_ids, MetalBuf* out_w, MetalBuf* out_shgate, uint32_t K, uint32_t n_expert, uint32_t top_k, float scale, uint32_t B);
void mc_cmd_moe_route_softmax_top8(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, MetalBuf* out_ids, MetalBuf* out_w, uint32_t K, uint32_t n_expert, uint32_t top_k, float scale, uint32_t B);
void mc_cmd_moe_route_map_lut(MetalCmd* cmd, MetalBuf* ids, MetalBuf* lut, MetalBuf* out_slots, uint32_t count, uint32_t layer_off);
void mc_cmd_gdn_conv_silu(MetalCmd* cmd, MetalBuf* hist, MetalBuf* xnew, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B);
void mc_cmd_gdn_conv_silu_prefill(MetalCmd* cmd, MetalBuf* hist, MetalBuf* qkvz, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t qkvz_stride);
void mc_cmd_gdn_conv_silu_prefill_snap(MetalCmd* cmd, MetalBuf* hist, MetalBuf* qkvz, MetalBuf* w, MetalBuf* out, MetalBuf* hist_b0, uint32_t C, uint32_t B, uint32_t qkvz_stride);
void mc_cmd_gdn_decode(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale);
void mc_cmd_gdn_prefill(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset);
void mc_cmd_gdn_prefill_snap(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, MetalBuf* state_b0, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset);
void mc_cmd_qsa_prep(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate);
void mc_cmd_qsa_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate);
void mc_cmd_qsa_idx_prep(MetalCmd* cmd, MetalBuf* idx_q_raw, MetalBuf* idx_k_in, MetalBuf* q_gamma, MetalBuf* pos, MetalBuf* idx_q_out, MetalBuf* idx_k_raw_cache, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta);
void mc_cmd_qsa_idx_pool(MetalCmd* cmd, MetalBuf* idx_k_raw_cache, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* idx_k_pool_cache, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta);
void mc_cmd_qsa_idx_score(MetalCmd* cmd, MetalBuf* idx_q, MetalBuf* idx_k_pool, MetalBuf* pos, MetalBuf* scores, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t n_pool_max, float scale);
void mc_cmd_qsa_idx_topk(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* sel_blocks, uint32_t B, uint32_t n_pool_max, uint32_t top_k_blocks);
void mc_cmd_qsa_attn_sparse(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate, uint32_t top_k_blocks);
void mc_cmd_qsa_prep_q8(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate);
void mc_cmd_qsa_attn_q8(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate);
void mc_cmd_qsa_attn_sparse_q8(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate, uint32_t top_k_blocks);
void mc_cmd_qsa_attn_sparse_q8_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q8, MetalBuf* v_cache_q8, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, float scale, uint32_t has_gate, uint32_t top_k_blocks, uint32_t n_splits);
void mc_cmd_qsa_prep_q4(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate);
void mc_cmd_qsa_attn_q4(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate);
void mc_cmd_qsa_attn_sparse_q4_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, float scale, uint32_t has_gate, uint32_t top_k_blocks, uint32_t n_splits);
void mc_cmd_qsa_attn_sparse_q4_shared_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache_q4, MetalBuf* v_cache_q4, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, float scale, uint32_t has_gate, uint32_t top_k_blocks, uint32_t n_splits);
void mc_cmd_qsa_idx_pool_q8(MetalCmd* cmd, MetalBuf* idx_k_raw_cache, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* idx_k_pool_q8, MetalBuf* idx_k_pool_sc, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta);
void mc_cmd_qsa_idx_score_q8(MetalCmd* cmd, MetalBuf* idx_q, MetalBuf* idx_k_pool_q8, MetalBuf* idx_k_pool_sc, MetalBuf* pos, MetalBuf* scores, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t n_pool_max, float scale);
void mc_cmd_qsa_idx_score_q8_gmulti(MetalCmd* cmd, MetalBuf* idx_q, MetalBuf* idx_k_pool_q8, MetalBuf* idx_k_pool_sc, MetalBuf* pos, MetalBuf* scores, uint32_t n_heads, uint32_t dim, uint32_t B, uint32_t n_pool_max, float scale);
void mc_cmd_qsa_idx_topk_2pass(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* tmp_scores, MetalBuf* tmp_ids, MetalBuf* sel_blocks, uint32_t B, uint32_t n_pool_max, uint32_t top_k_blocks, uint32_t n_chunks);
void mc_cmd_qsa_idx_topk_hsort(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* tmp_scores, MetalBuf* tmp_ids, MetalBuf* tmp_scores2, MetalBuf* tmp_ids2, MetalBuf* sel_blocks, uint32_t n_pool_max, uint32_t top_k_blocks);
void mc_cmd_qsa_idx_topk_hsort_b(MetalCmd* cmd, MetalBuf* scores, MetalBuf* pos, MetalBuf* tmp_scores, MetalBuf* tmp_ids, MetalBuf* tmp_scores2, MetalBuf* tmp_ids2, MetalBuf* sel_blocks, uint32_t B, uint32_t n_pool_max, uint32_t top_k_blocks);
void mc_cmd_qsa_kv_translate_paged(MetalCmd* cmd, MetalBuf* sel, MetalBuf* pos, MetalBuf* page_map, MetalBuf* block_table, uint32_t top_k_blocks, uint32_t use_sel, uint32_t B);
void mc_cmd_qsa_prep_q8_paged(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* kv_pool, MetalBuf* write_slots, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate);
void mc_cmd_qsa_attn_sparse_q8_paged(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel);
void mc_cmd_qsa_attn_sparse_q8_paged_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel, uint32_t n_splits);
void mc_cmd_qsa_prep_q4_paged(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* kv_pool, MetalBuf* write_slots, MetalBuf* gate_out, MetalBuf* k_scale, MetalBuf* v_scale, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t q_stride, uint32_t has_gate);
void mc_cmd_qsa_attn_sparse_q4_paged_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel, uint32_t n_splits);
void mc_cmd_qsa_attn_sparse_q4_shared_paged_splitk(MetalCmd* cmd, MetalBuf* q, MetalBuf* kv_pool, MetalBuf* block_table, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, MetalBuf* sel_blocks, MetalBuf* k_scale, MetalBuf* v_scale, MetalBuf* scratch, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t top_k_blocks, float scale, uint32_t has_gate, uint32_t use_sel, uint32_t n_splits);
void mc_cmd_ple_gate(MetalCmd* cmd, MetalBuf* key, MetalBuf* query, MetalBuf* value, MetalBuf* gv, MetalBuf* gate_out, uint32_t D, uint32_t hc, uint32_t B, float scale, float eps);
void mc_cmd_ple_conv(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t dilation);
void mc_cmd_ple_conv_prefill(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t dilation);
void mc_cmd_ple_conv_add(MetalCmd* cmd, MetalBuf* gv, MetalBuf* gvn, MetalBuf* hist, MetalBuf* w, MetalBuf* streams, uint32_t C, uint32_t B, uint32_t dilation);
void mc_iq16_set_enabled(int en);
void mc_cmd_moe_gguf_gu_b(MetalCmd* cmd,
                          MetalBuf* W_gu, MetalBuf* scale_gu, uint32_t gu_type, uint64_t gu_row_bytes, uint64_t gu_exp_bytes,
                          MetalBuf* iq_tables,
                          MetalBuf* expert_ids,
                          MetalBuf* x, size_t x_off, MetalBuf* h_mid,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                          float gate_cap, float up_cap);
void mc_cmd_moe_gguf_dn_b(MetalCmd* cmd,
                          MetalBuf* W_dn, MetalBuf* scale_dn, uint32_t dn_type, uint64_t dn_row_bytes, uint64_t dn_exp_bytes,
                          MetalBuf* iq_tables,
                          MetalBuf* expert_ids, MetalBuf* expert_w,
                          MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                          uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B);
void mc_cmd_moe_gguf_b(MetalCmd* cmd,
                       MetalBuf* W_gu, MetalBuf* scale_gu, uint32_t gu_type, uint64_t gu_row_bytes, uint64_t gu_exp_bytes,
                       MetalBuf* W_dn, MetalBuf* scale_dn, uint32_t dn_type, uint64_t dn_row_bytes, uint64_t dn_exp_bytes,
                       MetalBuf* iq_tables,
                       MetalBuf* expert_ids, MetalBuf* expert_w,
                       MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                       uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                       float gate_cap, float up_cap);
void mc_cmd_moe_gguf_group_pinned(MetalCmd* cmd, MetalBuf* ids, MetalBuf* rw, MetalBuf* grp_meta, uint32_t B, uint32_t top_k, uint32_t tile_cap);
void mc_cmd_moe_gguf_grouped_b(MetalCmd* cmd,
                               MetalBuf* W_gu, MetalBuf* scale_gu, uint32_t gu_type, uint64_t gu_row_bytes, uint64_t gu_exp_bytes,
                               MetalBuf* W_dn, MetalBuf* scale_dn, uint32_t dn_type, uint64_t dn_row_bytes, uint64_t dn_exp_bytes,
                               MetalBuf* iq_tables,
                               MetalBuf* grp_meta,
                               MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* pair_out, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B, uint32_t n_tiles,
                               float gate_cap, float up_cap);
void mc_cmd_ctrl_fused_qkv_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride, uint32_t dest_is_full,
                             MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                             MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                             MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                             MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                             MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                             MetalBuf* out, size_t out_off, uint32_t out_slot_stride, uint32_t out_stride,
                             uint32_t D, float eps, uint32_t B);
void mc_cmd_ctrl_fused_legacy_qkv_b(MetalCmd* cmd, MetalBuf* dest, size_t dest_off, uint32_t dest_stride, uint32_t dest_is_full,
                                    MetalBuf* msg, size_t msg_off, uint32_t msg_stride,
                                    MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                                    MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                                    MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                                    MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                                    MetalBuf* out, size_t out_off, uint32_t out_slot_stride, uint32_t out_stride,
                                    uint32_t D, float eps, uint32_t B);
void mc_cmd_attnres_mix_rmsnorm_b(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries,
                                  MetalBuf* w0, MetalBuf* w1, MetalBuf* w2,
                                  MetalBuf* out, size_t out_off, uint32_t out_q_stride,
                                  uint32_t D, uint32_t n_states, uint32_t n_q, float eps,
                                  const uint32_t* state_offsets, uint32_t B);
double mc_run_ctrl_fused_2pass_b(MetalCompute* mc, MetalBuf* dest, uint32_t dest_stride,
                                 MetalBuf* msg, uint32_t msg_stride,
                                 MetalBuf* W_dn, MetalBuf* W_g, MetalBuf* W_f, MetalBuf* norm_w,
                                 MetalBuf* h64_scratch, MetalBuf* out, uint32_t out_stride,
                                 uint32_t D, float eps, uint32_t B);
double mc_run_ctrl_fused_qkv_b(MetalCompute* mc, MetalBuf* dest, uint32_t dest_stride, uint32_t dest_is_full,
                               MetalBuf* msg, uint32_t msg_stride,
                               MetalBuf* W_dn0, MetalBuf* W_dn1, MetalBuf* W_dn2,
                               MetalBuf* W_g0, MetalBuf* W_g1, MetalBuf* W_g2,
                               MetalBuf* W_f0, MetalBuf* W_f1, MetalBuf* W_f2,
                               MetalBuf* norm0, MetalBuf* norm1, MetalBuf* norm2,
                               MetalBuf* out, uint32_t out_slot_stride, uint32_t out_stride,
                               uint32_t D, float eps, uint32_t B);
double mc_run_attnres_mix_rmsnorm_b(MetalCompute* mc, MetalBuf* state_pool, MetalBuf* queries,
                                    MetalBuf* w0, MetalBuf* w1, MetalBuf* w2,
                                    MetalBuf* out, uint32_t out_q_stride,
                                    uint32_t D, uint32_t n_states, uint32_t n_q, float eps,
                                    const uint32_t* state_offsets, uint32_t B);
void mc_cmd_attnres_mix_dual_b(MetalCmd* cmd, MetalBuf* state_pool, MetalBuf* queries_a, MetalBuf* queries_b,
                               MetalBuf* out_a, size_t out_a_off, MetalBuf* out_b, size_t out_b_off,
                               uint32_t D, uint32_t n_states_a, uint32_t n_q_a, const uint32_t* st_offs_a,
                               uint32_t n_states_b, uint32_t n_q_b, const uint32_t* st_offs_b,
                               float eps, uint32_t B);
double mc_run_attnres_mix_dual_b(MetalCompute* mc, MetalBuf* state_pool, MetalBuf* queries_a, MetalBuf* queries_b,
                                 MetalBuf* out_a, MetalBuf* out_b,
                                 uint32_t D, uint32_t n_states_a, uint32_t n_q_a, const uint32_t* st_offs_a,
                                 uint32_t n_states_b, uint32_t n_q_b, const uint32_t* st_offs_b,
                                 float eps, uint32_t B);
void mc_cmd_gemv_mlx_q4_g64_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
double mc_run_gemv_mlx_q4_g64(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K);
void mc_cmd_gemm_mlx_q4_g64_mma(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
double mc_run_gemm_mlx_q4_g64_b(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B);
double mc_run_gemm_mlx_q4_g64_mma(MetalCompute* mc, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, MetalBuf* y, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_gemm_mlx_q8_g64_mma(MetalCmd* cmd, MetalBuf* W, MetalBuf* sc, MetalBuf* bi, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_qwen3_qk_rope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t has_qk_norm);
void mc_cmd_qwen3_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale);
void mc_cmd_qwen3_qk_rope_slotted(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* pos, MetalBuf* slot_ids, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rope_dims, uint32_t max_ctx, float eps, float theta, uint32_t has_qk_norm);
void mc_cmd_qwen3_attn_slotted(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* slot_ids, MetalBuf* out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale);

// Dexter-1 / Qwen3.5-0.8B ops
void mc_cmd_dexter_vit_add_pos(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* bias, MetalBuf* pos_table, MetalBuf* indices, MetalBuf* weights, uint32_t N, uint32_t D);
void mc_cmd_dexter_vit_layernorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out, uint32_t N, uint32_t D, float eps);
void mc_cmd_dexter_vit_layernorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out_h, uint32_t N, uint32_t D, float eps);
void mc_cmd_dexter_rmsnorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* out_h, uint32_t B, uint32_t D, float eps);
void mc_cmd_dexter_add_bias(MetalCmd* cmd, MetalBuf* y, MetalBuf* b, uint32_t N, uint32_t D);
void mc_cmd_dexter_gelu(MetalCmd* cmd, MetalBuf* x, uint32_t count, uint32_t approx);
void mc_cmd_dexter_vit_qkv_rope(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_dexter_vit_qkv_rope_h(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_dexter_qk_mrope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset);
void mc_cmd_dexter_gdn_conv_silu(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t in_stride, MetalBuf* conv_state, uint32_t state_flags, MetalBuf* conv_state_mid, uint32_t save_mid_len);
void mc_cmd_dexter_zero(MetalCmd* cmd, MetalBuf* dst, uint32_t count);
void mc_cmd_dexter_mul(MetalCmd* cmd, MetalBuf* dst, MetalBuf* src, uint32_t count);
void mc_cmd_dexter_pointer_queries(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* query_w, MetalBuf* query_b, MetalBuf* prompt_w, MetalBuf* prompt_b, MetalBuf* queries_out, uint32_t seq_len, uint32_t prompt_len, uint32_t D, uint32_t act_cnt, uint32_t H_p, float eps);
void mc_cmd_dexter_pointer_scores(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* key_w, MetalBuf* key_b, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t D, uint32_t H_p, float eps, float inv_sqrt_hp);
void mc_cmd_dexter_gemm_f16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_dexter_gemm_f16_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, MetalBuf* bias, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue);
void mc_cmd_dexter_gemm_f16_h_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x_h, size_t x_off, MetalBuf* y_f32, size_t y_off, MetalBuf* bias, MetalBuf* y_f16, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue);
void mc_cmd_dexter_vit_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_dexter_qsa_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset);
void mc_cmd_dexter_pointer_prep_keys(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* out, uint32_t seq_len, uint32_t D, uint32_t K_pad, float eps);
void mc_cmd_dexter_pointer_lse(MetalCmd* cmd, MetalBuf* keys, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t H_p, float inv_sqrt_hp);
void mc_cmd_dexter_swiglu_split(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out, uint32_t B, uint32_t inter);
void mc_cmd_dexter_swiglu_split_h(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out_h, uint32_t B, uint32_t inter);
void mc_cmd_dexter_gdn_prefill(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset);
void mc_cmd_dexter_gdn_prefill_sram(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags);
void mc_cmd_dexter_gdn_prefill_fast(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, MetalBuf* wy_w, MetalBuf* wy_u0, MetalBuf* wy_qdec, MetalBuf* wy_kdec, MetalBuf* wy_m, MetalBuf* wy_decay, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags, MetalBuf* s_state_mid, uint32_t save_mid_chunks);
void mc_cmd_dexter_qk_mrope_h(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset);
void mc_cmd_dexter_qsa_attn_fast(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset);
void mc_set_dexter_gemm_mode(MetalCompute* mc, int mode);
int mc_get_dexter_gemm_mode(MetalCompute* mc);
void mc_cmd_dexter_rmsnorm_h_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t D, float eps);
void mc_cmd_dexter_swiglu_split_h_off(MetalCmd* cmd, MetalBuf* gu, size_t gu_off, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t inter);
void mc_cmd_dexter_qsa_attn_fast_off(MetalCmd* cmd, MetalBuf* Q, size_t q_byte_off, MetalBuf* K, MetalBuf* V, MetalBuf* gate, size_t gate_byte_off, MetalBuf* out, size_t out_byte_off, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset);
void mc_cmd_attn_prepare_k4v2_b(MetalCmd* cmd,
                                MetalBuf* yq, MetalBuf* yk, MetalBuf* yv, MetalBuf* yr,
                                MetalBuf* k_taps, MetalBuf* v_taps, MetalBuf* k_dt, MetalBuf* v_dt,
                                MetalBuf* q_scale, MetalBuf* r_scale,
                                MetalBuf* k_ring, size_t k_ring_off, MetalBuf* v_ring, size_t v_ring_off,
                                MetalBuf* k_cache, size_t k_cache_off, MetalBuf* v_cache, size_t v_cache_off,
                                MetalBuf* k_scale, size_t k_scale_off, MetalBuf* v_scale, size_t v_scale_off,
                                MetalBuf* q_out, MetalBuf* r_out,
                                uint32_t pos, uint32_t cap, uint32_t full,
                                float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint32_t B);
void mc_cmd_attn_decode_k4v2_b(MetalCmd* cmd,
                               MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                               MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                               MetalBuf* v_cache, size_t v_cache_off, MetalBuf* k_scale, size_t k_scale_off,
                               MetalBuf* v_scale, size_t v_scale_off, MetalBuf* out,
                               uint32_t pos, uint32_t cap, uint32_t window, uint32_t B);
void mc_cmd_moe_mlx_q2_aosoa_gu(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids,
                                MetalBuf* x, size_t x_off, MetalBuf* h_mid,
                                uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                                float gate_cap, float up_cap, uint64_t off_gu, uint64_t stride_gu);
void mc_cmd_moe_mlx_q2_aosoa_b(MetalCmd* cmd, MetalBuf* buf, MetalBuf* slot_ids, MetalBuf* exp_w,
                               MetalBuf* x, size_t x_off, MetalBuf* h_mid, MetalBuf* y_out, size_t y_off,
                               uint32_t D, uint32_t N_ff, uint32_t top_k, uint32_t B,
                               float gate_cap, float up_cap,
                               uint64_t off_gu, uint64_t off_dw, uint64_t off_ds, uint64_t off_db,
                               uint64_t stride_gu, uint64_t stride_w_down, uint64_t stride_sb, uint32_t w2_is_q2);
void mc_cmd_post_conv_tree(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* taps,
                           MetalBuf* ring, size_t ring_off, MetalBuf* resid, size_t resid_off,
                           MetalBuf* out, size_t out_off, MetalBuf* hist, size_t hist_off,
                           uint32_t D, uint32_t pos, uint32_t has_resid,
                           uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8);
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
                                 uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8);
void mc_cmd_attn_decode_q8_tree(MetalCmd* cmd,
                                MetalBuf* q, MetalBuf* r, MetalBuf* sink, MetalBuf* gate_attn,
                                MetalBuf* rel_table, MetalBuf* k_cache, size_t k_cache_off,
                                MetalBuf* v_cache, size_t v_cache_off,
                                MetalBuf* k_scale, size_t k_scale_off,
                                MetalBuf* v_scale, size_t v_scale_off,
                                MetalBuf* out, uint32_t pos0, uint32_t cap, uint32_t window,
                                uint32_t B, const int32_t* parent8, const uint32_t* depth8, const uint32_t* mask8);

#ifdef __cplusplus
}
#endif

#endif // METAL_COMPUTE_H
