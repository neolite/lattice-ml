//! Native Metal compute & async I/O backend implementation (`src/backend/metal.zig`).
//! Centralizes all C FFI declarations (`mc_*` from `metal_compute.h`/`.m`) and
//! provides zero-overhead Zig wrappers (`Device`, `Buf`, `Cmd`, `AsyncIo`).

const std = @import("std");

pub const METAL_KERNELS_SRC = @embedFile("../kernels/lattice.metal");

const abi = @import("compute.zig");
pub const ops = abi.Bindings("mc_");
pub const PrefetchJob = abi.PrefetchJob;
pub const MetalComputeInfo = abi.DeviceInfo;
pub const MetalCompute = abi.Context;
pub const MetalBuf = abi.Buffer;
pub const MetalCmd = abi.Command;
pub const MetalPrefetch = abi.Prefetch;

pub fn createContext(budget: u64, info: *abi.DeviceInfo) !*abi.Context {
    return mc_create_from_source(METAL_KERNELS_SRC.ptr, METAL_KERNELS_SRC.len, budget, info) orelse error.DeviceInitFailed;
}

pub const ComputeInfo = MetalComputeInfo;

// POSIX file I/O helpers (used by AsyncIo & CLI runners)
// Core device & buffer lifecycle
pub const mc_expert_headroom = ops.expert_headroom;
pub const mc_now_ms = ops.now_ms;
pub const mc_device_wired_max = ops.device_wired_max;
pub extern "c" fn mc_create(metal_source_path: [*:0]const u8, max_budget_bytes: u64, out_info: *MetalComputeInfo) ?*MetalCompute;
pub extern "c" fn mc_create_from_source(metal_source_utf8: [*]const u8, source_len: usize, max_budget_bytes: u64, out_info: *MetalComputeInfo) ?*MetalCompute;
pub const mc_destroy = ops.destroy;
pub const mc_alloc_buf = ops.alloc_buf;
pub const mc_free_buf = ops.free_buf;
pub const mc_buf_ptr = ops.buf_ptr;
pub const mc_buf_len = ops.buf_len;
pub const mc_wired_allocated = ops.wired_allocated;
pub extern "c" fn mc_last_gpu_interval(mc: *MetalCompute, out_start_ms: ?*f64, out_end_ms: ?*f64) c_int;

// Async F_NOCACHE disk I/O
pub const mc_open_nocache = ops.open_nocache;
pub const mc_close_fd = ops.close_fd;
pub const mc_pread_raw_batch = ops.pread_raw_batch;
pub const mc_pread_batch = ops.pread_batch;
pub const mc_prefetch_start = ops.prefetch_start;
pub const mc_prefetch_wait = ops.prefetch_wait;

// Image decoding (ImageIO / CoreGraphics)
pub const mc_decode_image_rgba = ops.decode_image_rgba;
pub const mc_free_rgba = ops.free_rgba;

// Command buffer lifecycle
pub const mc_cmd_begin = ops.cmd_begin;
pub const mc_cmd_commit = ops.cmd_commit;
pub const mc_cmd_flush = ops.cmd_flush;
pub const mc_commit_residency = ops.commit_residency;
pub const mc_cmd_wait = ops.cmd_wait;
pub const mc_cmd_commit_and_wait = ops.cmd_commit_and_wait;
pub const mc_cmd_barrier = ops.cmd_barrier;

// Shared primitives (argmax, norm, elementwise, GEMV/GEMM)
pub const mc_cmd_argmax_conf = ops.cmd_argmax_conf;
pub const mc_cmd_min_p_mask = ops.cmd_min_p_mask;
pub const mc_cmd_argmax_conf_softcap = ops.cmd_argmax_conf_softcap;
pub extern "c" fn mc_run_argmax_conf(mc: *MetalCompute, logits: *MetalBuf, out_ids: *MetalBuf, out_confs: *MetalBuf, V: u32, B: u32, compute_conf: u32) void;
pub extern "c" fn mc_run_argmax_conf_bench(mc: *MetalCompute, logits: *MetalBuf, out_ids: *MetalBuf, out_confs: *MetalBuf, V: u32, B: u32, compute_conf: u32, iters: u32, out_split_ms: *f64, out_single_ms: *f64) c_int;

pub const mc_cmd_rmsnorm = ops.cmd_rmsnorm;
pub extern "c" fn mc_cmd_residual_rmsnorm(cmd: *MetalCmd, x: *MetalBuf, delta: *MetalBuf, w: *MetalBuf, out: *MetalBuf, N: u32, eps: f32, B: u32) void;
pub const mc_cmd_rmsnorm_b = ops.cmd_rmsnorm_b;
pub const mc_cmd_rmsnorm_strided_b = ops.cmd_rmsnorm_strided_b;
pub const mc_cmd_swiglu = ops.cmd_swiglu;
pub const mc_cmd_logit_softcap = ops.cmd_logit_softcap;
pub const mc_cmd_vec_add = ops.cmd_vec_add;
pub const mc_cmd_ablate_2dir_b = ops.cmd_ablate_2dir_b;
pub extern "c" fn mc_cmd_majorana_fwht(cmd: *MetalCmd, src: *MetalBuf, src_off: usize, dst: *MetalBuf, dst_off: usize, sign_bits: ?*MetalBuf, sign_off: usize, D: u32, block: u32, B: u32, flags: u32, wscale: f32) void;
pub extern "c" fn mc_cmd_majorana_gemv_v4(cmd: *MetalCmd, trellis: *MetalBuf, trellis_off: usize, wave_gamma: *MetalBuf, wg_off: usize, t256: *MetalBuf, x_rot: *MetalBuf, x_off: usize, z_out: *MetalBuf, z_off: usize, M: u32, N: u32, B: u32, tbits: u32, words_per_tile: u32) void;
pub extern "c" fn mc_cmd_majorana_gemv_v1(cmd: *MetalCmd, trellis: *MetalBuf, trellis_off: usize, wave_gamma: *MetalBuf, wg_off: usize, t_full: *MetalBuf, x_rot: *MetalBuf, x_off: usize, z_out: *MetalBuf, z_off: usize, M: u32, N: u32, B: u32, K: u32, words_per_tile: u32, a0: u32, a1: u32) void;
pub const mc_cmd_majorana_moe_top8_b = ops.cmd_majorana_moe_top8_b;
pub const mc_cmd_majorana_repack_vq4d = ops.cmd_majorana_repack_vq4d;
pub const mc_cmd_majorana_vq4d_moe_top8_b = ops.cmd_majorana_vq4d_moe_top8_b;
pub const mc_cmd_majorana_vq2_moe_top8_b = ops.cmd_majorana_vq2_moe_top8_b;
pub extern "c" fn mc_cmd_vec_scale(cmd: *MetalCmd, x: *MetalBuf, x_off: usize, scale: f32, N: u32) void;
pub extern "c" fn mc_cmd_vec_scale_sigmoid_rows(cmd: *MetalCmd, x: *MetalBuf, gate: *MetalBuf, N: u32, B: u32) void;
pub extern "c" fn mc_cmd_swiglu_scale_sigmoid(cmd: *MetalCmd, gate: *MetalBuf, up: *MetalBuf, shgate: *MetalBuf, out: *MetalBuf, N: u32, B: u32) void;
pub const mc_cmd_copy_f32 = ops.cmd_copy_f32;

pub const mc_cmd_gemv_q8_0 = ops.cmd_gemv_q8_0;
pub extern "c" fn mc_cmd_hc_down_inject_q8(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, lo: *MetalBuf, inj: *MetalBuf, rank: u32, hc: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_hc_up_mix_q8(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, xn: *MetalBuf, mixed: *MetalBuf, D: u32, hc: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_hc_up_mix_q6(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, xn: *MetalBuf, mixed: *MetalBuf, D: u32, hc: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_shexp_gu_swiglu_q8(cmd: *MetalCmd, W_g: *MetalBuf, W_u: *MetalBuf, x: *MetalBuf, x_off: usize, shgate: *MetalBuf, out: *MetalBuf, M: u32, K: u32) void;
pub extern "c" fn mc_cmd_shexp_down_hc_q8(cmd: *MetalCmd, W_d: *MetalBuf, x: *MetalBuf, moe: *MetalBuf, streams: *MetalBuf, inj: *MetalBuf, M: u32, K: u32, D: u32, hc: u32) void;
pub extern "c" fn mc_cmd_shexp_gu_swiglu_q8_b(cmd: *MetalCmd, W_g: *MetalBuf, W_u: *MetalBuf, x: *MetalBuf, x_off: usize, shgate: *MetalBuf, out: *MetalBuf, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_shexp_down_hc_q8_b(cmd: *MetalCmd, W_d: *MetalBuf, x: *MetalBuf, moe: *MetalBuf, streams: *MetalBuf, inj: *MetalBuf, M: u32, K: u32, D: u32, hc: u32, B: u32) void;
pub const mc_cmd_gemv_q8_0_b = ops.cmd_gemv_q8_0_b;
pub const mc_cmd_gemv_bf16 = ops.cmd_gemv_bf16;
pub const mc_cmd_gemv_bf16_b = ops.cmd_gemv_bf16_b;
pub const mc_cmd_gemv_bf16_add_b = ops.cmd_gemv_bf16_add_b;
pub extern "c" fn mc_cmd_gemv_f32_b(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub const mc_cmd_gemv_q4_k_b = ops.cmd_gemv_q4_k_b;
pub extern "c" fn mc_cmd_gemv_q4_k_v4(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q4_k_fast(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q4_k_fast_b24(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q5_k_b(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q5_k_fast(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q5_k_fast_b2(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q6_k_b(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q6_k_fast(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemv_q6_k_fast_b24(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;

// MLX quant GEMV / GEMM / MoE
pub extern "c" fn mc_cmd_gemv_mlx_q4_g64_b(cmd: *MetalCmd, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub const mc_cmd_gemv_mlx_q6_g64_b = ops.cmd_gemv_mlx_q6_g64_b;
pub const mc_cmd_gemv_mlx_q8_g64_b = ops.cmd_gemv_mlx_q8_g64_b;
pub const mc_cmd_gemv_mlx_q8_g64_fused_proj_b = ops.cmd_gemv_mlx_q8_g64_fused_proj_b;
pub extern "c" fn mc_cmd_gemm_mlx_q4_g64_mma(cmd: *MetalCmd, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_gemm_mlx_q8_g64_mma(cmd: *MetalCmd, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub const mc_cmd_moe_mlx_q3_b = ops.cmd_moe_mlx_q3_b;
pub const mc_cmd_moe_mlx_q3_grouped = ops.cmd_moe_mlx_q3_grouped;
pub const mc_cmd_moe_mlx_q25_b = ops.cmd_moe_mlx_q25_b;
pub const mc_cmd_moe_mlx_q25_lora_b = ops.cmd_moe_mlx_q25_lora_b;
pub const mc_cmd_moe_lora_w2_a_reduce_b = ops.cmd_moe_lora_w2_a_reduce_b;
pub const mc_cmd_moe_mlx_q25_grouped = ops.cmd_moe_mlx_q25_grouped;
pub const mc_cmd_moe_mlx_q2_aosoa_gu = ops.cmd_moe_mlx_q2_aosoa_gu;
pub const mc_cmd_moe_mlx_q2_aosoa_b = ops.cmd_moe_mlx_q2_aosoa_b;

// MoE routing & NVFP4 / Q8_0 / GGUF kernels
pub const mc_cmd_moe_route_top8 = ops.cmd_moe_route_top8;
pub const mc_cmd_moe_route_top8_b = ops.cmd_moe_route_top8_b;
pub extern "c" fn mc_cmd_moe_route_softmax_top8(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, out_ids: *MetalBuf, out_w: *MetalBuf, K: u32, n_expert: u32, top_k: u32, scale: f32, B: u32) void;
pub extern "c" fn mc_cmd_moe_route_softmax_top8_bf16(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, out_ids: *MetalBuf, out_w: *MetalBuf, K: u32, n_expert: u32, top_k: u32, scale: f32, B: u32) void;
pub extern "c" fn mc_cmd_moe_route_softmax_top8_bf16_shgate(cmd: *MetalCmd, W: *MetalBuf, W_shgate: *MetalBuf, x: *MetalBuf, out_ids: *MetalBuf, out_w: *MetalBuf, out_shgate: *MetalBuf, K: u32, n_expert: u32, top_k: u32, scale: f32, B: u32) void;
pub extern "c" fn mc_cmd_moe_route_map_lut(cmd: *MetalCmd, ids: *MetalBuf, lut: *MetalBuf, out_slots: *MetalBuf, count: u32, layer_off: u32) void;
pub extern "c" fn mc_cmd_moe_nvfp4(cmd: *MetalCmd, experts_base: *MetalBuf, experts_off: usize, expert_ids: *MetalBuf, expert_w: *MetalBuf, x: *MetalBuf, x_off: usize, h_mid: *MetalBuf, y_out: *MetalBuf, D: u32, N_ff: u32, top_k: u32, gate_cap: f32, up_cap: f32, blob_bytes: u64) void;
pub const mc_cmd_moe_nvfp4_off = ops.cmd_moe_nvfp4_off;
pub const mc_cmd_moe_nvfp4_gu_off = ops.cmd_moe_nvfp4_gu_off;
pub const mc_cmd_moe_nvfp4_down_off = ops.cmd_moe_nvfp4_down_off;
pub const mc_cmd_moe_nvfp4_grouped = ops.cmd_moe_nvfp4_grouped;
pub extern "c" fn mc_cmd_moe_q8_0(cmd: *MetalCmd, experts_base: *MetalBuf, experts_off: usize, expert_ids: *MetalBuf, expert_w: *MetalBuf, x: *MetalBuf, x_off: usize, h_mid: *MetalBuf, y_out: *MetalBuf, D: u32, N_ff: u32, top_k: u32, gate_cap: f32, up_cap: f32, blob_bytes: u64) void;
pub const mc_cmd_moe_q8_0_off = ops.cmd_moe_q8_0_off;
pub const mc_cmd_moe_q8_0_gu_off = ops.cmd_moe_q8_0_gu_off;
pub const mc_cmd_moe_q8_0_down_off = ops.cmd_moe_q8_0_down_off;
pub const mc_cmd_moe_q8_0_grouped = ops.cmd_moe_q8_0_grouped;
pub const mc_cmd_moe_wave = ops.cmd_moe_wave;
pub const mc_cmd_moe_reduce_rows = ops.cmd_moe_reduce_rows;
pub extern "c" fn mc_iq16_set_enabled(en: c_int) void;
pub extern "c" fn mc_cmd_moe_gguf_gu_b(cmd: *MetalCmd, W_gu: *MetalBuf, scale_gu: ?*MetalBuf, gu_type: u32, gu_row_bytes: u64, gu_exp_bytes: u64, iq_tables: *MetalBuf, expert_ids: *MetalBuf, x: *MetalBuf, x_off: usize, h_mid: *MetalBuf, D: u32, N_ff: u32, top_k: u32, B: u32, gate_cap: f32, up_cap: f32) void;
pub extern "c" fn mc_cmd_moe_gguf_dn_b(cmd: *MetalCmd, W_dn: *MetalBuf, scale_dn: ?*MetalBuf, dn_type: u32, dn_row_bytes: u64, dn_exp_bytes: u64, iq_tables: *MetalBuf, expert_ids: *MetalBuf, expert_w: *MetalBuf, h_mid: *MetalBuf, y_out: *MetalBuf, y_off: usize, D: u32, N_ff: u32, top_k: u32, B: u32) void;
pub const mc_cmd_moe_gguf_b = ops.cmd_moe_gguf_b;
pub extern "c" fn mc_cmd_moe_gguf_group_pinned(cmd: *MetalCmd, ids: *MetalBuf, rw: *MetalBuf, grp_meta: *MetalBuf, B: u32, top_k: u32, tile_cap: u32) void;
pub extern "c" fn mc_cmd_moe_gguf_grouped_b(cmd: *MetalCmd, W_gu: *MetalBuf, scale_gu: ?*MetalBuf, gu_type: u32, gu_row_bytes: u64, gu_exp_bytes: u64, W_dn: *MetalBuf, scale_dn: ?*MetalBuf, dn_type: u32, dn_row_bytes: u64, dn_exp_bytes: u64, iq_tables: *MetalBuf, grp_meta: *MetalBuf, x: *MetalBuf, x_off: usize, h_mid: *MetalBuf, pair_out: *MetalBuf, y_out: *MetalBuf, y_off: usize, D: u32, N_ff: u32, top_k: u32, B: u32, n_tiles: u32, gate_cap: f32, up_cap: f32) void;

// Inkling 2 Mini ops & DSpark & ViT
pub const mc_cmd_attnres_mix = ops.cmd_attnres_mix;
pub const mc_cmd_attnres_mix_b = ops.cmd_attnres_mix_b;
pub const mc_cmd_attnres_mix_rmsnorm_b = ops.cmd_attnres_mix_rmsnorm_b;
pub const mc_cmd_attnres_mix_dual_b = ops.cmd_attnres_mix_dual_b;
pub const mc_cmd_ctrl_pair_norm = ops.cmd_ctrl_pair_norm;
pub const mc_cmd_ctrl_blend = ops.cmd_ctrl_blend;
pub const mc_cmd_ctrl_pair_norm_b = ops.cmd_ctrl_pair_norm_b;
pub const mc_cmd_ctrl_blend_b = ops.cmd_ctrl_blend_b;
pub const mc_cmd_ctrl_fused_b = ops.cmd_ctrl_fused_b;
pub const mc_cmd_ctrl_fused_qkv_b = ops.cmd_ctrl_fused_qkv_b;
pub const mc_cmd_post_conv = ops.cmd_post_conv;
pub const mc_cmd_post_conv_off = ops.cmd_post_conv_off;
pub const mc_cmd_post_conv_b = ops.cmd_post_conv_b;
pub const mc_cmd_attn_prepare = ops.cmd_attn_prepare;
pub const mc_cmd_attn_prepare_off = ops.cmd_attn_prepare_off;
pub const mc_cmd_attn_prepare_b = ops.cmd_attn_prepare_b;
pub const mc_cmd_attn_prepare_q8_off = ops.cmd_attn_prepare_q8_off;
pub const mc_cmd_attn_prepare_q8_b = ops.cmd_attn_prepare_q8_b;
pub const mc_cmd_attn_prepare_q4_b = ops.cmd_attn_prepare_q4_b;
pub const mc_cmd_attn_prepare_k4v2_b = ops.cmd_attn_prepare_k4v2_b;
pub const mc_cmd_attn_decode = ops.cmd_attn_decode;
pub const mc_cmd_attn_decode_off = ops.cmd_attn_decode_off;
pub const mc_cmd_attn_decode_b = ops.cmd_attn_decode_b;
pub const mc_cmd_attn_decode_q8_b = ops.cmd_attn_decode_q8_b;
pub const mc_cmd_attn_decode_q4_b = ops.cmd_attn_decode_q4_b;
pub const mc_cmd_attn_decode_k4v2_b = ops.cmd_attn_decode_k4v2_b;
pub const mc_cmd_post_conv_tree = ops.cmd_post_conv_tree;
pub const mc_cmd_attn_prepare_q8_tree = ops.cmd_attn_prepare_q8_tree;
pub const mc_cmd_attn_decode_q8_tree = ops.cmd_attn_decode_q8_tree;
pub const mc_cmd_loopcd_extrap_b = ops.cmd_loopcd_extrap_b;

pub const mc_cmd_dspark_mix = ops.cmd_dspark_mix;
pub const mc_cmd_dspark_qk_rope = ops.cmd_dspark_qk_rope;
pub const mc_cmd_dspark_attn = ops.cmd_dspark_attn;
pub const mc_cmd_dspark_markov_step = ops.cmd_dspark_markov_step;
pub const mc_cmd_dspark_markov_step_fb = ops.cmd_dspark_markov_step_fb;

pub const mc_cmd_vit_layernorm = ops.cmd_vit_layernorm;
pub const mc_cmd_vit_add_bias_bf16 = ops.cmd_vit_add_bias_bf16;
pub const mc_cmd_vit_rope_2d = ops.cmd_vit_rope_2d;
pub const mc_cmd_vit_attn = ops.cmd_vit_attn;
pub const mc_cmd_vit_gelu = ops.cmd_vit_gelu;
pub const mc_cmd_vit_layerscale_resid = ops.cmd_vit_layerscale_resid;

// Qwen4 hybrid ops
pub extern "c" fn mc_cmd_hc_norm(cmd: *MetalCmd, x: *MetalBuf, gamma: *MetalBuf, out: *MetalBuf, D: u32, hc: u32, eps: f32, rows: u32) void;
pub extern "c" fn mc_cmd_hc_lo_silu(cmd: *MetalCmd, raw: *MetalBuf, out: *MetalBuf, N: u32, hc: u32) void;
pub extern "c" fn mc_cmd_hc_split_lo_silu(cmd: *MetalCmd, loinj: *MetalBuf, lo: *MetalBuf, inj: *MetalBuf, rank: u32, hc: u32, B: u32) void;
pub extern "c" fn mc_cmd_hc_mix(cmd: *MetalCmd, xn: *MetalBuf, gate: *MetalBuf, mixed: *MetalBuf, D: u32, hc: u32, B: u32) void;
pub extern "c" fn mc_cmd_hc_combine(cmd: *MetalCmd, streams: *MetalBuf, out: *MetalBuf, inj_raw: *MetalBuf, D: u32, hc: u32, B: u32) void;
pub extern "c" fn mc_cmd_hc_combine_add2(cmd: *MetalCmd, streams: *MetalBuf, a: *MetalBuf, b_vec: *MetalBuf, inj_raw: *MetalBuf, D: u32, hc: u32, B: u32) void;
pub extern "c" fn mc_cmd_hc_combine_add2_off(cmd: *MetalCmd, streams: *MetalBuf, streams_off: usize, a: *MetalBuf, b_vec: *MetalBuf, inj_raw: *MetalBuf, D: u32, hc: u32, B: u32) void;
pub extern "c" fn mc_cmd_ple_gather(cmd: *MetalCmd, table: *MetalBuf, row_ids: *MetalBuf, out: *MetalBuf, n_heads: u32, row_dim: u32, row_bytes: u32) void;
pub extern "c" fn mc_cmd_ple_gate(cmd: *MetalCmd, key: *MetalBuf, query: *MetalBuf, value: *MetalBuf, gv: *MetalBuf, gate_out: *MetalBuf, D: u32, hc: u32, B: u32, scale: f32, eps: f32) void;
pub extern "c" fn mc_cmd_ple_conv(cmd: *MetalCmd, gv: *MetalBuf, gvn: *MetalBuf, hist: *MetalBuf, w: *MetalBuf, out: *MetalBuf, C: u32, B: u32, dilation: u32) void;
pub extern "c" fn mc_cmd_ple_conv_prefill(cmd: *MetalCmd, gv: *MetalBuf, gvn: *MetalBuf, hist: *MetalBuf, w: *MetalBuf, out: *MetalBuf, C: u32, B: u32, dilation: u32) void;
pub extern "c" fn mc_cmd_ple_conv_add(cmd: *MetalCmd, gv: *MetalBuf, gvn: *MetalBuf, hist: *MetalBuf, w: *MetalBuf, streams: *MetalBuf, C: u32, B: u32, dilation: u32) void;
pub extern "c" fn mc_cmd_gdn_conv_silu(cmd: *MetalCmd, hist: *MetalBuf, xnew: *MetalBuf, w: *MetalBuf, out: *MetalBuf, C: u32, B: u32) void;
pub extern "c" fn mc_cmd_gdn_conv_silu_prefill(cmd: *MetalCmd, hist: *MetalBuf, qkvz: *MetalBuf, w: *MetalBuf, out: *MetalBuf, C: u32, B: u32, qkvz_stride: u32) void;
pub extern "c" fn mc_cmd_gdn_conv_silu_prefill_snap(cmd: *MetalCmd, hist: *MetalBuf, qkvz: *MetalBuf, w: *MetalBuf, out: *MetalBuf, hist_b0: *MetalBuf, C: u32, B: u32, qkvz_stride: u32) void;
pub extern "c" fn mc_cmd_gdn_decode(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, state: *MetalBuf, ssm_norm: *MetalBuf, out: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32) void;
pub extern "c" fn mc_cmd_gdn_prefill(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, state: *MetalBuf, ssm_norm: *MetalBuf, out: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32, z_stride: u32, z_offset: u32) void;
pub extern "c" fn mc_cmd_gdn_prefill_snap(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, state: *MetalBuf, ssm_norm: *MetalBuf, out: *MetalBuf, state_b0: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32, z_stride: u32, z_offset: u32) void;
pub extern "c" fn mc_cmd_qsa_prep(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, gate_out: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, q_stride: u32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn(cmd: *MetalCmd, q: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_idx_prep(cmd: *MetalCmd, idx_q_raw: *MetalBuf, idx_k_in: *MetalBuf, q_gamma: *MetalBuf, pos: *MetalBuf, idx_q_out: *MetalBuf, idx_k_raw_cache: *MetalBuf, n_heads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32) void;
pub extern "c" fn mc_cmd_qsa_idx_pool(cmd: *MetalCmd, idx_k_raw_cache: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, idx_k_pool_cache: *MetalBuf, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32) void;
pub extern "c" fn mc_cmd_qsa_idx_score(cmd: *MetalCmd, idx_q: *MetalBuf, idx_k_pool: *MetalBuf, pos: *MetalBuf, scores: *MetalBuf, n_heads: u32, dim: u32, B: u32, n_pool_max: u32, scale: f32) void;
pub extern "c" fn mc_cmd_qsa_idx_topk(cmd: *MetalCmd, scores: *MetalBuf, pos: *MetalBuf, sel_blocks: *MetalBuf, B: u32, n_pool_max: u32, top_k_blocks: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse(cmd: *MetalCmd, q: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32, has_gate: u32, top_k_blocks: u32) void;
pub extern "c" fn mc_cmd_qsa_prep_q8(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, q_out: *MetalBuf, k_cache_q8: *MetalBuf, v_cache_q8: *MetalBuf, gate_out: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, q_stride: u32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_q8(cmd: *MetalCmd, q: *MetalBuf, k_cache_q8: *MetalBuf, v_cache_q8: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q8(cmd: *MetalCmd, q: *MetalBuf, k_cache_q8: *MetalBuf, v_cache_q8: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32, has_gate: u32, top_k_blocks: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q8_splitk(cmd: *MetalCmd, q: *MetalBuf, k_cache_q8: *MetalBuf, v_cache_q8: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, scratch: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, scale: f32, has_gate: u32, top_k_blocks: u32, n_splits: u32) void;
pub extern "c" fn mc_cmd_qsa_prep_q4(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, q_out: *MetalBuf, k_cache_q4: *MetalBuf, v_cache_q4: *MetalBuf, gate_out: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, q_stride: u32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_q4(cmd: *MetalCmd, q: *MetalBuf, k_cache_q4: *MetalBuf, v_cache_q4: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q4_splitk(cmd: *MetalCmd, q: *MetalBuf, k_cache_q4: *MetalBuf, v_cache_q4: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, scratch: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, scale: f32, has_gate: u32, top_k_blocks: u32, n_splits: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q4_shared_splitk(cmd: *MetalCmd, q: *MetalBuf, k_cache_q4: *MetalBuf, v_cache_q4: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, scratch: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, scale: f32, has_gate: u32, top_k_blocks: u32, n_splits: u32) void;
pub extern "c" fn mc_cmd_qsa_idx_pool_q8(cmd: *MetalCmd, idx_k_raw_cache: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, idx_k_pool_q8: *MetalBuf, idx_k_pool_sc: *MetalBuf, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32) void;
pub extern "c" fn mc_cmd_qsa_idx_score_q8(cmd: *MetalCmd, idx_q: *MetalBuf, idx_k_pool_q8: *MetalBuf, idx_k_pool_sc: *MetalBuf, pos: *MetalBuf, scores: *MetalBuf, n_heads: u32, dim: u32, B: u32, n_pool_max: u32, scale: f32) void;
pub extern "c" fn mc_cmd_qsa_idx_score_q8_gmulti(cmd: *MetalCmd, idx_q: *MetalBuf, idx_k_pool_q8: *MetalBuf, idx_k_pool_sc: *MetalBuf, pos: *MetalBuf, scores: *MetalBuf, n_heads: u32, dim: u32, B: u32, n_pool_max: u32, scale: f32) void;
pub extern "c" fn mc_cmd_qsa_idx_topk_2pass(cmd: *MetalCmd, scores: *MetalBuf, pos: *MetalBuf, tmp_scores: *MetalBuf, tmp_ids: *MetalBuf, sel_blocks: *MetalBuf, B: u32, n_pool_max: u32, top_k_blocks: u32, n_chunks: u32) void;
pub extern "c" fn mc_cmd_qsa_idx_topk_hsort(cmd: *MetalCmd, scores: *MetalBuf, pos: *MetalBuf, tmp_scores: *MetalBuf, tmp_ids: *MetalBuf, tmp_scores2: *MetalBuf, tmp_ids2: *MetalBuf, sel_blocks: *MetalBuf, n_pool_max: u32, top_k_blocks: u32) void;
pub extern "c" fn mc_cmd_qsa_idx_topk_hsort_b(cmd: *MetalCmd, scores: *MetalBuf, pos: *MetalBuf, tmp_scores: *MetalBuf, tmp_ids: *MetalBuf, tmp_scores2: *MetalBuf, tmp_ids2: *MetalBuf, sel_blocks: *MetalBuf, B: u32, n_pool_max: u32, top_k_blocks: u32) void;
pub extern "c" fn mc_cmd_qsa_kv_translate_paged(cmd: *MetalCmd, sel: *MetalBuf, pos: *MetalBuf, page_map: *MetalBuf, block_table: *MetalBuf, top_k_blocks: u32, use_sel: u32, B: u32) void;
pub extern "c" fn mc_cmd_qsa_prep_q8_paged(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, q_out: *MetalBuf, kv_pool: *MetalBuf, write_slots: *MetalBuf, gate_out: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, q_stride: u32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q8_paged(cmd: *MetalCmd, q: *MetalBuf, kv_pool: *MetalBuf, block_table: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: ?*MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, top_k_blocks: u32, scale: f32, has_gate: u32, use_sel: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q8_paged_splitk(cmd: *MetalCmd, q: *MetalBuf, kv_pool: *MetalBuf, block_table: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: ?*MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, scratch: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, top_k_blocks: u32, scale: f32, has_gate: u32, use_sel: u32, n_splits: u32) void;
pub extern "c" fn mc_cmd_qsa_prep_q4_paged(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, pos: *MetalBuf, q_out: *MetalBuf, kv_pool: *MetalBuf, write_slots: *MetalBuf, gate_out: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, q_stride: u32, has_gate: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q4_paged_splitk(cmd: *MetalCmd, q: *MetalBuf, kv_pool: *MetalBuf, block_table: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: ?*MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, scratch: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, top_k_blocks: u32, scale: f32, has_gate: u32, use_sel: u32, n_splits: u32) void;
pub extern "c" fn mc_cmd_qsa_attn_sparse_q4_shared_paged_splitk(cmd: *MetalCmd, q: *MetalBuf, kv_pool: *MetalBuf, block_table: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: *MetalBuf, sel_blocks: ?*MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, scratch: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, top_k_blocks: u32, scale: f32, has_gate: u32, use_sel: u32, n_splits: u32) void;

// Qwen3 dense ops
pub extern "c" fn mc_cmd_qwen3_qk_rope(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: ?*MetalBuf, k_gamma: ?*MetalBuf, pos: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, has_qk_norm: u32) void;
pub extern "c" fn mc_cmd_qwen3_attn(cmd: *MetalCmd, q: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32) void;
pub extern "c" fn mc_cmd_qwen3_qk_rope_slotted(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: ?*MetalBuf, k_gamma: ?*MetalBuf, pos: *MetalBuf, slot_ids: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rope_dims: u32, max_ctx: u32, eps: f32, theta: f32, has_qk_norm: u32) void;
pub extern "c" fn mc_cmd_qwen3_attn_slotted(cmd: *MetalCmd, q: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, pos: *MetalBuf, slot_ids: *MetalBuf, out: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32) void;

// Dexter-1 / Qwen3.5-0.8B ops
pub extern "c" fn mc_cmd_dexter_vit_add_pos(cmd: *MetalCmd, hidden: *MetalBuf, bias: *MetalBuf, pos_table: *MetalBuf, indices: *MetalBuf, weights: *MetalBuf, N: u32, D: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_layernorm(cmd: *MetalCmd, x: *MetalBuf, w: *MetalBuf, b: *MetalBuf, out: *MetalBuf, N: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_vit_layernorm_h(cmd: *MetalCmd, x: *MetalBuf, w: *MetalBuf, b: *MetalBuf, out_h: *MetalBuf, N: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_rmsnorm_h(cmd: *MetalCmd, x: *MetalBuf, w: *MetalBuf, out_h: *MetalBuf, B: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_add_bias(cmd: *MetalCmd, y: *MetalBuf, b: *MetalBuf, N: u32, D: u32) void;
pub extern "c" fn mc_cmd_dexter_gelu(cmd: *MetalCmd, x: *MetalBuf, count: u32, approx: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_qkv_rope(cmd: *MetalCmd, qkv_raw: *MetalBuf, qkv_bias: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_out: *MetalBuf, v_out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_qkv_rope_h(cmd: *MetalCmd, qkv_raw: *MetalBuf, qkv_bias: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_out: *MetalBuf, v_out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_dexter_qk_mrope(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, gate_out: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rotary_dim: u32, eps: f32, has_gate: u32, kv_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_gdn_conv_silu(cmd: *MetalCmd, qkv: *MetalBuf, w: *MetalBuf, out: *MetalBuf, C: u32, B: u32, in_stride: u32, conv_state: ?*MetalBuf, state_flags: u32, conv_state_mid: ?*MetalBuf, save_mid_len: u32) void;
pub extern "c" fn mc_cmd_dexter_zero(cmd: *MetalCmd, dst: *MetalBuf, count: u32) void;
pub extern "c" fn mc_cmd_dexter_mul(cmd: *MetalCmd, dst: *MetalBuf, src: *MetalBuf, count: u32) void;
pub extern "c" fn mc_cmd_dexter_pointer_queries(cmd: *MetalCmd, hidden: *MetalBuf, query_w: *MetalBuf, query_b: *MetalBuf, prompt_w: *MetalBuf, prompt_b: *MetalBuf, queries_out: *MetalBuf, seq_len: u32, prompt_len: u32, D: u32, act_cnt: u32, H_p: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_pointer_scores(cmd: *MetalCmd, hidden: *MetalBuf, img_pos: *MetalBuf, key_w: *MetalBuf, key_b: *MetalBuf, queries: *MetalBuf, scores_out: *MetalBuf, seq_len: u32, n_queries: u32, D: u32, H_p: u32, eps: f32, inv_sqrt_hp: f32) void;
pub extern "c" fn mc_cmd_dexter_gemm_f16_b(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_dexter_gemm_f16_ex(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, bias: ?*MetalBuf, M: u32, K: u32, B: u32, epilogue: u32) void;
pub extern "c" fn mc_cmd_dexter_gemm_f16_h_ex(cmd: *MetalCmd, W: *MetalBuf, x_h: *MetalBuf, x_off: usize, y_f32: ?*MetalBuf, y_off: usize, bias: ?*MetalBuf, y_f16: ?*MetalBuf, M: u32, K: u32, B: u32, epilogue: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_attn(cmd: *MetalCmd, Q: *MetalBuf, K: *MetalBuf, V: *MetalBuf, out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_dexter_qsa_attn(cmd: *MetalCmd, Q: *MetalBuf, K: *MetalBuf, V: *MetalBuf, gate: ?*MetalBuf, out: *MetalBuf, B: u32, n_qheads: u32, n_kvheads: u32, dim: u32, scale: f32, has_gate: u32, q_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_pointer_prep_keys(cmd: *MetalCmd, hidden: *MetalBuf, img_pos: *MetalBuf, out: *MetalBuf, seq_len: u32, D: u32, K_pad: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_pointer_lse(cmd: *MetalCmd, keys: *MetalBuf, queries: *MetalBuf, scores_out: *MetalBuf, seq_len: u32, n_queries: u32, H_p: u32, inv_sqrt_hp: f32) void;
pub extern "c" fn mc_cmd_dexter_swiglu_split(cmd: *MetalCmd, gu: *MetalBuf, out: *MetalBuf, B: u32, inter: u32) void;
pub extern "c" fn mc_cmd_dexter_swiglu_split_h(cmd: *MetalCmd, gu: *MetalBuf, out_h: *MetalBuf, B: u32, inter: u32) void;
pub extern "c" fn mc_cmd_dexter_gdn_prefill(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, state: *MetalBuf, ssm_norm: *MetalBuf, out: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32, z_stride: u32, z_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_gdn_prefill_sram(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, ssm_norm: *MetalBuf, out_f32: *MetalBuf, out_h: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32, z_stride: u32, z_offset: u32, ba_stride: u32, ba_offset: u32, s_state: ?*MetalBuf, state_flags: u32) void;
pub extern "c" fn mc_cmd_dexter_gdn_prefill_fast(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, ssm_norm: *MetalBuf, out_f32: *MetalBuf, out_h: *MetalBuf, wy_w: *MetalBuf, wy_u0: *MetalBuf, wy_qdec: *MetalBuf, wy_kdec: *MetalBuf, wy_m: *MetalBuf, wy_decay: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32, z_stride: u32, z_offset: u32, ba_stride: u32, ba_offset: u32, s_state: ?*MetalBuf, state_flags: u32, s_state_mid: ?*MetalBuf, save_mid_chunks: u32) void;
pub extern "c" fn mc_cmd_dexter_qk_mrope_h(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, gate_out: *MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rotary_dim: u32, eps: f32, has_gate: u32, kv_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_qsa_attn_fast(cmd: *MetalCmd, Q: *MetalBuf, K: *MetalBuf, V: *MetalBuf, gate: ?*MetalBuf, out: *MetalBuf, B: u32, n_qheads: u32, n_kvheads: u32, dim: u32, scale: f32, has_gate: u32, q_offset: u32) void;
pub extern "c" fn mc_set_dexter_gemm_mode(mc: *MetalCompute, mode: c_int) void;
pub extern "c" fn mc_get_dexter_gemm_mode(mc: *MetalCompute) c_int;
pub extern "c" fn mc_cmd_dexter_rmsnorm_h_off(cmd: *MetalCmd, x: *MetalBuf, x_off: usize, w: *MetalBuf, out_h: *MetalBuf, out_off: usize, B: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_swiglu_split_h_off(cmd: *MetalCmd, gu: *MetalBuf, gu_off: usize, out_h: *MetalBuf, out_off: usize, B: u32, inter: u32) void;
pub extern "c" fn mc_cmd_dexter_qsa_attn_fast_off(cmd: *MetalCmd, Q: *MetalBuf, q_byte_off: usize, K: *MetalBuf, V: *MetalBuf, gate: ?*MetalBuf, gate_byte_off: usize, out: *MetalBuf, out_byte_off: usize, B: u32, n_qheads: u32, n_kvheads: u32, dim: u32, scale: f32, has_gate: u32, q_offset: u32) void;

// Synchronous single-op runners & benchmarks (used by kernel_parity)
pub extern "c" fn mc_run_gemv_nvfp4(mc: *MetalCompute, W: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, outer_scale: f32, iters: u32) f64;
pub extern "c" fn mc_run_gemv_q8_0(mc: *MetalCompute, W: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, iters: u32) f64;
pub extern "c" fn mc_run_gemv_bf16(mc: *MetalCompute, W: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, iters: u32) f64;
pub extern "c" fn mc_run_rmsnorm(mc: *MetalCompute, x: *MetalBuf, weight: ?*MetalBuf, out: *MetalBuf, N: u32, eps: f32, has_weight: u32) f64;
pub extern "c" fn mc_run_swiglu_softcap(mc: *MetalCompute, gate: *MetalBuf, up: *MetalBuf, out: *MetalBuf, N: u32, gate_cap: f32, up_cap: f32) f64;
pub extern "c" fn mc_run_attnres_mix(mc: *MetalCompute, state_pool: *MetalBuf, queries: *MetalBuf, out: *MetalBuf, D: u32, n_states: u32, n_q: u32, eps: f32, state_offsets: [*]const u32) f64;
pub extern "c" fn mc_run_ctrl_pair_norm(mc: *MetalCompute, dest: *MetalBuf, msg: *MetalBuf, pair: *MetalBuf, D: u32) f64;
pub extern "c" fn mc_run_ctrl_blend(mc: *MetalCompute, dest: *MetalBuf, msg: *MetalBuf, gain: *MetalBuf, forget: *MetalBuf, out: *MetalBuf, D: u32) f64;
pub extern "c" fn mc_run_post_conv(mc: *MetalCompute, x: *MetalBuf, taps: *MetalBuf, ring: *MetalBuf, resid: ?*MetalBuf, out: *MetalBuf, D: u32, pos: u32, has_resid: u32) f64;
pub extern "c" fn mc_run_attn_prepare(mc: *MetalCompute, yq: *MetalBuf, yk: *MetalBuf, yv: *MetalBuf, yr: *MetalBuf, k_taps: *MetalBuf, v_taps: *MetalBuf, k_dt: ?*MetalBuf, v_dt: ?*MetalBuf, q_scale: *MetalBuf, r_scale: *MetalBuf, k_ring: *MetalBuf, v_ring: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, q_out: *MetalBuf, r_out: *MetalBuf, pos: u32, cap: u32, full: u32, qk_clip: f32, rel_clip: f32, log_floor: f32, log_alpha: f32, eps: f32) f64;
pub extern "c" fn mc_run_attn_decode(mc: *MetalCompute, q: *MetalBuf, r: *MetalBuf, sink: *MetalBuf, gate_attn: *MetalBuf, rel_table: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, out: *MetalBuf, pos: u32, cap: u32, window: u32) f64;
pub extern "c" fn mc_run_moe_route_top8(mc: *MetalCompute, W_router: *MetalBuf, bias: *MetalBuf, x: *MetalBuf, out_ids: *MetalBuf, out_weights: *MetalBuf, K: u32, top_k: u32, scale: f32) f64;
pub extern "c" fn mc_run_moe_nvfp4_fused(mc: *MetalCompute, experts_base: *MetalBuf, expert_ids: *MetalBuf, expert_w: *MetalBuf, x: *MetalBuf, h_mid: *MetalBuf, y_out: *MetalBuf, D: u32, N_ff: u32, top_k: u32, gate_cap: f32, up_cap: f32, blob_bytes: u64, iters: u32) f64;
pub extern "c" fn mc_run_moe_q8_0_fused(mc: *MetalCompute, experts_base: *MetalBuf, expert_ids: *MetalBuf, expert_w: *MetalBuf, x: *MetalBuf, h_mid: *MetalBuf, y_out: *MetalBuf, D: u32, N_ff: u32, top_k: u32, gate_cap: f32, up_cap: f32, blob_bytes: u64, iters: u32) f64;
pub extern "c" fn mc_run_logit_softcap(mc: *MetalCompute, x: *MetalBuf, N: u32, cap: f32) f64;
pub extern "c" fn mc_run_gemv_mlx_q3_g64(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32) f64;
pub extern "c" fn mc_run_gemv_mlx_q4_g64(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32) f64;
pub extern "c" fn mc_run_gemv_mlx_q6_g64(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32) f64;
pub extern "c" fn mc_run_gemv_mlx_q8_g64(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32) f64;
pub extern "c" fn mc_run_gemm_mlx_q4_g64_b(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, B: u32) f64;
pub extern "c" fn mc_run_gemm_mlx_q4_g64_mma(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, B: u32) f64;
pub extern "c" fn mc_run_gemm_mlx_q6_g64_b(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, B: u32) f64;
pub extern "c" fn mc_run_gemm_mlx_q8_g64_b(mc: *MetalCompute, W: *MetalBuf, sc: *MetalBuf, bi: *MetalBuf, x: *MetalBuf, y: *MetalBuf, M: u32, K: u32, B: u32) f64;
pub extern "c" fn mc_run_moe_mlx_q3_fused(mc: *MetalCompute, buf: *MetalBuf, slot_ids: *MetalBuf, exp_w: *MetalBuf, x: *MetalBuf, h_mid: *MetalBuf, y_out: *MetalBuf, D: u32, N_ff: u32, top_k: u32, B: u32, gate_cap: f32, up_cap: f32, off_gw: u64, off_gs: u64, off_gb: u64, off_uw: u64, off_us: u64, off_ub: u64, off_dw: u64, off_ds: u64, off_db: u64, stride_w: u64, stride_sb: u64) f64;
pub extern "c" fn mc_run_moe_mlx_q3_grouped(mc: *MetalCompute, buf: *MetalBuf, slot_ids: *MetalBuf, exp_w: *MetalBuf, group_meta: *MetalBuf, x: *MetalBuf, h_mid: *MetalBuf, down_tmp: *MetalBuf, y_out: *MetalBuf, D: u32, N_ff: u32, top_k: u32, B: u32, gate_cap: f32, up_cap: f32, off_gw: u64, off_gs: u64, off_gb: u64, off_uw: u64, off_us: u64, off_ub: u64, off_dw: u64, off_ds: u64, off_db: u64, stride_w: u64, stride_sb: u64) f64;
pub extern "c" fn mc_run_attn_prefill_q8_compare(mc: *MetalCompute, q: *MetalBuf, r: *MetalBuf, sink: *MetalBuf, gate_attn: *MetalBuf, rel_table: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, out_prefill: *MetalBuf, out_decode: *MetalBuf, pos0: u32, cap: u32, window: u32, B: u32, iters: u32, out_prefill_ms: *f64, out_decode_ms: *f64) c_int;
pub extern "c" fn mc_run_attn_prefill_f16_compare(mc: *MetalCompute, q: *MetalBuf, r: *MetalBuf, sink: *MetalBuf, gate_attn: *MetalBuf, rel_table: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, out_prefill: *MetalBuf, out_decode: *MetalBuf, pos0: u32, cap: u32, window: u32, B: u32, iters: u32, out_prefill_ms: *f64, out_decode_ms: *f64) c_int;
pub extern "c" fn mc_run_attn_splitk_compare(mc: *MetalCompute, q: *MetalBuf, r: *MetalBuf, sink: *MetalBuf, gate_attn: *MetalBuf, rel_table: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, k_scale: ?*MetalBuf, v_scale: ?*MetalBuf, out_splitk: *MetalBuf, out_single: *MetalBuf, pos0: u32, cap: u32, B: u32, is_q8: u32, iters: u32, out_splitk_ms: *f64, out_single_ms: *f64) c_int;
pub extern "c" fn mc_run_attn_q8(mc: *MetalCompute, yq: *MetalBuf, yk: *MetalBuf, yv: *MetalBuf, yr: *MetalBuf, k_taps: *MetalBuf, v_taps: *MetalBuf, k_dt: ?*MetalBuf, v_dt: ?*MetalBuf, q_scale: *MetalBuf, r_scale: *MetalBuf, k_ring: *MetalBuf, v_ring: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, q_out: *MetalBuf, r_out: *MetalBuf, sink: *MetalBuf, gate_attn: *MetalBuf, rel_table: *MetalBuf, out: *MetalBuf, pos: u32, cap: u32, full: u32, qk_clip: f32, rel_clip: f32, log_floor: f32, log_alpha: f32, eps: f32) f64;
pub extern "c" fn mc_run_ctrl_fused_b(mc: *MetalCompute, dest: *MetalBuf, dest_stride: u32, msg: *MetalBuf, msg_stride: u32, W_dn: *MetalBuf, W_g: *MetalBuf, W_f: *MetalBuf, norm_w: *MetalBuf, h64_scratch: *MetalBuf, out: *MetalBuf, out_stride: u32, D: u32, eps: f32, B: u32) f64;
pub extern "c" fn mc_run_ctrl_fused_2pass_b(mc: *MetalCompute, dest: *MetalBuf, dest_stride: u32, msg: *MetalBuf, msg_stride: u32, W_dn: *MetalBuf, W_g: *MetalBuf, W_f: *MetalBuf, norm_w: *MetalBuf, h64_scratch: *MetalBuf, out: *MetalBuf, out_stride: u32, D: u32, eps: f32, B: u32) f64;
pub extern "c" fn mc_run_ctrl_fused_qkv_b(mc: *MetalCompute, dest: *MetalBuf, dest_stride: u32, dest_is_full: u32, msg: *MetalBuf, msg_stride: u32, W_dn0: *MetalBuf, W_dn1: *MetalBuf, W_dn2: *MetalBuf, W_g0: *MetalBuf, W_g1: *MetalBuf, W_g2: *MetalBuf, W_f0: *MetalBuf, W_f1: *MetalBuf, W_f2: *MetalBuf, norm0: *MetalBuf, norm1: *MetalBuf, norm2: *MetalBuf, out: *MetalBuf, out_slot_stride: u32, out_stride: u32, D: u32, eps: f32, B: u32) f64;
pub extern "c" fn mc_run_attnres_mix_rmsnorm_b(mc: *MetalCompute, state_pool: *MetalBuf, queries: *MetalBuf, w0: *MetalBuf, w1: *MetalBuf, w2: *MetalBuf, out: *MetalBuf, out_q_stride: u32, D: u32, n_states: u32, n_q: u32, eps: f32, state_offsets: [*]const u32, B: u32) f64;
pub extern "c" fn mc_run_attnres_mix_dual_b(mc: *MetalCompute, state_pool: *MetalBuf, queries_a: *MetalBuf, queries_b: *MetalBuf, out_a: *MetalBuf, out_b: *MetalBuf, D: u32, n_states_a: u32, n_q_a: u32, st_offs_a: [*]const u32, n_states_b: u32, n_q_b: u32, st_offs_b: [*]const u32, eps: f32, B: u32) f64;
pub extern "c" fn mc_run_post_conv_bench(mc: *MetalCompute, x: *MetalBuf, taps: *MetalBuf, ring: *MetalBuf, resid: ?*MetalBuf, out: *MetalBuf, D: u32, pos: u32, has_resid: u32, B: u32, iters: u32, out_par_ms: *f64, out_ser_ms: *f64) c_int;
pub extern "c" fn mc_run_attn_prep_q8_bench(mc: *MetalCompute, yq: *MetalBuf, yk: *MetalBuf, yv: *MetalBuf, yr: *MetalBuf, k_taps: *MetalBuf, v_taps: *MetalBuf, k_dt: ?*MetalBuf, v_dt: ?*MetalBuf, q_scale: *MetalBuf, r_scale: *MetalBuf, k_ring: *MetalBuf, v_ring: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, k_scale: *MetalBuf, v_scale: *MetalBuf, q_out: *MetalBuf, r_out: *MetalBuf, pos: u32, cap: u32, full: u32, qk_clip: f32, rel_clip: f32, log_floor: f32, log_alpha: f32, eps: f32, B: u32, iters: u32, out_par_ms: *f64, out_ser_ms: *f64) c_int;

pub fn createFromSource(src: []const u8, budget: u64, info: *ComputeInfo) !*abi.Context {
    return mc_create_from_source(src.ptr, src.len, budget, info) orelse error.DeviceInitFailed;
}

pub inline fn nowMs() f64 {
    return mc_now_ms();
}
