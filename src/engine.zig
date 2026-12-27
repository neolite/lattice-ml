//! Minimal VQ4D-u8 Inference Engine for lattice-ml (Inkling-2-Mini 26.4B Looped MoE).
//! Zero external dependencies: resident VQ4D-u8 AoSoA16 experts + K4V2/Q8 KV cache + zero-overhead LoRA Q8 merge.

const std = @import("std");
const sched = @import("schedule.zig");
const safetensors = @import("safetensors.zig");
const backend = @import("backend/backend.zig");
const vq4d = @import("weights/majorana_packed.zig");

const ops = backend.ops;
const Context = backend.abi.Context;
const Buffer = backend.abi.Buffer;
const Command = backend.abi.Command;
const DeviceInfo = backend.ComputeInfo;
const DenseMat = vq4d.DenseMat;

extern "c" fn pread(fd: c_int, buf: [*]u8, nbyte: usize, offset: i64) isize;

pub const D_MODEL: usize = 2304;
pub const N_HEADS: usize = 24;
pub const N_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const D_REL: usize = 16;
pub const N_LAYERS: usize = 24;
pub const N_EXPERTS: usize = 128;
pub const TOP_K: usize = 8;
pub const D_FF: usize = 1152;
pub const GATE_RANK: usize = 64;
pub const SWA_CAP: u32 = 1025;
pub const RING_CAP: usize = 4;
pub const MAX_BATCH: usize = 128;

pub const LayerWeights = struct {
    full: bool = false,
    looped: bool = false,
    attn_res_query: ?*Buffer = null,
    ffn_res_query: *Buffer = undefined,
    attn_norm: ?*Buffer = null,
    q_inp_norm: ?*Buffer = null,
    k_inp_norm: ?*Buffer = null,
    v_inp_norm: ?*Buffer = null,
    attn_q: DenseMat = undefined,
    attn_k: DenseMat = undefined,
    attn_v: DenseMat = undefined,
    attn_rel: DenseMat = undefined,
    attn_gate: DenseMat = undefined,
    attn_sink: DenseMat = undefined,
    attn_output: DenseMat = undefined,
    attn_k_conv: *Buffer = undefined,
    attn_v_conv: *Buffer = undefined,
    attn_k_conv_proj: ?DenseMat = null,
    attn_v_conv_proj: ?DenseMat = null,
    attn_q_clip: *Buffer = undefined,
    attn_rel_clip: *Buffer = undefined,
    attn_rel_bias: *Buffer = undefined,
    attn_post_conv: *Buffer = undefined,
    ffn_norm: *Buffer = undefined,
    ffn_gate_inp: *Buffer = undefined,
    exp_probs_b: *Buffer = undefined,
    ffn_post_conv: *Buffer = undefined,
    loop_msg_query: ?*Buffer = null,
    ctrl_down: [4]?*Buffer = @splat(null),
    ctrl_gain: [4]?*Buffer = @splat(null),
    ctrl_forget: [4]?*Buffer = @splat(null),
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    mc: *Context,
    geo: sched.Geometry = .{},
    walk: sched.Walk = .{},
    n_vocab: u32 = vq4d.VOCAB_ACTIVE,
    max_ctx: u32 = 4096,
    kv_q8: bool = true,
    kv_k4v2: bool = true,
    wired_bytes: u64 = 0,

    weights: *vq4d.MajoranaState,
    token_embd_norm: *Buffer = undefined,
    output_res_query: *Buffer = undefined,
    output_norm: *Buffer = undefined,
    output_weight: DenseMat = undefined,
    layers: [N_LAYERS]LayerWeights = @splat(.{}),

    visit_kv_index: [48]u32 = @splat(0),
    visit_kv_is_global: [48]bool = @splat(false),
    n_visits_alloc: usize = 0,

    // KV caches & causal conv rings
    swa_k_cache: *Buffer = undefined,
    swa_v_cache: *Buffer = undefined,
    glb_k_cache: *Buffer = undefined,
    glb_v_cache: *Buffer = undefined,
    swa_k_scale: ?*Buffer = null,
    swa_v_scale: ?*Buffer = null,
    glb_k_scale: ?*Buffer = null,
    glb_v_scale: ?*Buffer = null,
    k_rings: *Buffer = undefined,
    v_rings: *Buffer = undefined,
    a_rings: *Buffer = undefined,
    m_rings: *Buffer = undefined,

    // Activation scratch
    state_pool: *Buffer = undefined,
    mix_buf: *Buffer = undefined,
    msgs_buf: *Buffer = undefined,
    ctrl_h64: *Buffer = undefined,
    norm_qkv: *Buffer = undefined,
    yq: *Buffer = undefined,
    yk: *Buffer = undefined,
    yv: *Buffer = undefined,
    yr: *Buffer = undefined,
    ygate: *Buffer = undefined,
    ysink: *Buffer = undefined,
    k_dt: *Buffer = undefined,
    v_dt: *Buffer = undefined,
    q_prep: *Buffer = undefined,
    r_prep: *Buffer = undefined,
    attn_out: *Buffer = undefined,
    o_proj: *Buffer = undefined,
    ffn_mix: *Buffer = undefined,
    ffn_normed: *Buffer = undefined,
    router_ids: *Buffer = undefined,
    router_w: *Buffer = undefined,
    moe_out: *Buffer = undefined,
    logits: *Buffer = undefined,
    argmax_ids: *Buffer = undefined,
    argmax_confs: *Buffer = undefined,

    pub fn init(alloc: std.mem.Allocator, dir_path: []const u8, max_ctx: u32, kv_k4v2: bool, loop_passes: u32) !*Engine {
        const trimmed = std.mem.trimEnd(u8, dir_path, "/\\");
        const t0 = ops.now_ms();

        var info: DeviceInfo = undefined;
        const mc = try backend.createContext(0, &info);
        errdefer ops.destroy(mc);
        std.debug.print(
            "[lattice] GPU: {s} | wired_max={d:.2} GiB\n",
            .{ std.mem.sliceTo(&info.device_name, 0), @as(f64, @floatFromInt(info.wired_max_bytes)) / (1024.0 * 1024.0 * 1024.0) },
        );

        const self = try alloc.create(Engine);
        errdefer alloc.destroy(self);
        self.* = .{
            .alloc = alloc,
            .mc = mc,
            .max_ctx = max_ctx,
            .kv_q8 = true,
            .kv_k4v2 = kv_k4v2,
            .weights = undefined,
        };
        self.geo.loop_passes = @max(1, @min(3, loop_passes));
        for (0..N_LAYERS) |l| try self.geo.swa.append(alloc, (l % 6) != 5);
        self.geo.visits = try sched.buildLoopVisits(alloc, 24, 6, 18, self.geo.loop_passes);
        self.walk = try sched.buildWalk(alloc, &self.geo);

        // 1. Codebook + on-demand embed + VQ4D scratch
        self.weights = try vq4d.MajoranaState.loadCodebookAndEmbed(alloc, mc, trimmed);

        // 2. Load extras.safetensors (norms, AttnRes queries, convs, router gates/biases, sink_proj)
        {
            const ep = try std.fmt.allocPrintSentinel(alloc, "{s}/extras.safetensors", .{trimmed}, 0);
            defer alloc.free(ep);
            var st = try safetensors.SafetensorsBundle.openFile(alloc, ep, false, null);
            defer st.deinit();

            self.token_embd_norm = try vq4d.loadStF32(alloc, mc, &st, "model.llm.embed_norm.weight");
            self.output_res_query = try vq4d.loadStF32(alloc, mc, &st, "model.llm.attn_res.output_query");
            self.output_norm = try vq4d.loadStF32(alloc, mc, &st, "model.llm.norm.weight");

            const cp_q_raw = try st.readAlloc(alloc, st.get("model.llm.middle_cycle_cross_pass_queries") orelse return error.MissingTensor);
            defer alloc.free(cp_q_raw);
            const cp_kv_raw = try st.readAlloc(alloc, st.get("model.llm.middle_cycle_cross_pass_kv_queries") orelse return error.MissingTensor);
            defer alloc.free(cp_kv_raw);
            const cp_q: [*]const f32 = @ptrCast(@alignCast(cp_q_raw.ptr));
            const cp_kv: [*]const f32 = @ptrCast(@alignCast(cp_kv_raw.ptr));

            for (0..N_LAYERS) |l| {
                var lw = &self.layers[l];
                lw.full = (l % 6 == 5);
                lw.looped = (l >= 6 and l < 18);
                var nb: [128]u8 = undefined;

                if (l > 0) lw.attn_res_query = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.attn_res.attn_queries.{d}", .{l - 1}));
                lw.ffn_res_query = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.attn_res.mlp_queries.{d}", .{l}));

                if (lw.full) {
                    lw.q_inp_norm = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.q_input_norm.weight", .{l}));
                    lw.k_inp_norm = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.k_input_norm.weight", .{l}));
                    lw.v_inp_norm = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.v_input_norm.weight", .{l}));
                    lw.attn_k_conv = try vq4d.loadStStaticConvF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.static_w", .{l}));
                    lw.attn_v_conv = try vq4d.loadStStaticConvF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.static_w", .{l}));
                } else {
                    lw.attn_norm = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn_norm.weight", .{l}));
                    lw.attn_k_conv = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.weight", .{l}));
                    lw.attn_v_conv = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.weight", .{l}));
                }

                lw.attn_sink = .{ .w = try vq4d.loadStRaw(mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{l})), .is_bf16 = true };
                lw.attn_q_clip = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{l}));
                lw.attn_rel_clip = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{l}));
                lw.attn_rel_bias = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{l}));
                lw.attn_post_conv = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn_sconv.weight", .{l}));
                lw.ffn_norm = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp_norm.weight", .{l}));
                lw.ffn_gate_inp = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.gate.weight", .{l}));
                lw.exp_probs_b = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.gate.bias", .{l}));
                lw.ffn_post_conv = try vq4d.loadStF32(alloc, mc, &st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp_sconv.weight", .{l}));

                if (lw.looped) {
                    const ci = l - 6;
                    const mq_buf = ops.alloc_buf(mc, 4 * D_MODEL * 4, "lat_mq") orelse return error.OutOfWiredBudget;
                    const mq_dst: [*]f32 = @ptrCast(@alignCast(ops.buf_ptr(mq_buf)));
                    @memcpy(mq_dst[0 * D_MODEL .. 1 * D_MODEL], cp_q[(2 * ci + 0) * D_MODEL .. (2 * ci + 1) * D_MODEL]);
                    @memcpy(mq_dst[1 * D_MODEL .. 2 * D_MODEL], cp_kv[(2 * ci + 0) * D_MODEL .. (2 * ci + 1) * D_MODEL]);
                    @memcpy(mq_dst[2 * D_MODEL .. 3 * D_MODEL], cp_kv[(2 * ci + 1) * D_MODEL .. (2 * ci + 2) * D_MODEL]);
                    @memcpy(mq_dst[3 * D_MODEL .. 4 * D_MODEL], cp_q[(2 * ci + 1) * D_MODEL .. (2 * ci + 2) * D_MODEL]);
                    lw.loop_msg_query = mq_buf;
                }
            }
        }

        // 3. Load spine.safetensors (controllers + sconv.weight_proj)
        {
            const sp = try std.fmt.allocPrintSentinel(alloc, "{s}/packed/ne/spine.safetensors", .{trimmed}, 0);
            defer alloc.free(sp);
            var st = try safetensors.SafetensorsBundle.openFile(alloc, sp, false, null);
            defer st.deinit();
            const hdr_json = try vq4d.readStMetadataJson(alloc, sp);
            defer alloc.free(hdr_json);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, hdr_json, .{});
            defer parsed.deinit();
            const meta = parsed.value.object.get("__metadata__").?.object;

            const mx_parsed = try std.json.parseFromSlice(std.json.Value, alloc, meta.get("mxfp8").?.string, .{});
            defer mx_parsed.deinit();
            for (mx_parsed.value.array.items) |ev| {
                const key = ev.object.get("key").?.string;
                const pfx = ev.object.get("pfx").?.string;
                var nb: [64]u8 = undefined;
                const v_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.v", .{pfx})) orelse return error.MissingTensor);
                defer alloc.free(v_raw);
                const s_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.s", .{pfx})) orelse return error.MissingTensor);
                defer alloc.free(s_raw);
                const f32_tmp = try alloc.alloc(f32, v_raw.len);
                defer alloc.free(f32_tmp);
                for (0..v_raw.len) |i| {
                    f32_tmp[i] = vq4d.f8e4m3ToF32(v_raw[i]) * std.math.ldexp(@as(f32, 1.0), @as(i32, s_raw[i >> 5]) - 127);
                }
                const bf16_buf = try vq4d.f32ToDeviceBf16(mc, f32_tmp, "lat_ctrl");
                const rest = key["model.llm.layers.".len..];
                const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return error.InvalidTensorName;
                const layer = try std.fmt.parseInt(usize, rest[0..dot1], 10);
                const after_ctrl = rest[dot1 + ".controllers.".len ..];
                const dot2 = std.mem.indexOfScalar(u8, after_ctrl, '.') orelse return error.InvalidTensorName;
                const cname = after_ctrl[0..dot2];
                const wname = after_ctrl[dot2 + 1 ..];
                const si: usize = if (std.mem.eql(u8, cname, "attn")) 0 else if (std.mem.eql(u8, cname, "k")) 1 else if (std.mem.eql(u8, cname, "v")) 2 else 3;
                if (std.mem.eql(u8, wname, "down_weight")) self.layers[layer].ctrl_down[si] = bf16_buf
                else if (std.mem.eql(u8, wname, "gain_weight")) self.layers[layer].ctrl_gain[si] = bf16_buf
                else if (std.mem.eql(u8, wname, "forget_weight")) self.layers[layer].ctrl_forget[si] = bf16_buf;
            }

            const tr_parsed = try std.json.parseFromSlice(std.json.Value, alloc, meta.get("trellis").?.string, .{});
            defer tr_parsed.deinit();
            for (tr_parsed.value.array.items) |ev| {
                const key = ev.object.get("key").?.string;
                const pfx = ev.object.get("pfx").?.string;
                const m: usize = @intCast(ev.object.get("m").?.integer);
                const n: usize = @intCast(ev.object.get("n").?.integer);
                const rot_in: usize = @intCast(ev.object.get("rot_in").?.integer);
                const rot_out: usize = @intCast(ev.object.get("rot_out").?.integer);
                const mat_f32 = try alloc.alloc(f32, m * n);
                defer alloc.free(mat_f32);
                try vq4d.dequantV1MatrixF32(alloc, &st, pfx, m, n, rot_in, rot_out, &self.weights.v1_s_luts[3], false, mat_f32);
                const bf16_buf = try vq4d.f32ToDeviceBf16(mc, mat_f32, "lat_sconv_wp");
                const rest = key["model.llm.layers.".len..];
                const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return error.InvalidTensorName;
                const layer = try std.fmt.parseInt(usize, rest[0..dot1], 10);
                if (std.mem.indexOf(u8, key, "k_sconv.weight_proj") != null) self.layers[layer].attn_k_conv_proj = .{ .w = bf16_buf, .is_bf16 = true }
                else if (std.mem.indexOf(u8, key, "v_sconv.weight_proj") != null) self.layers[layer].attn_v_conv_proj = .{ .w = bf16_buf, .is_bf16 = true };
            }
        }

        // 4. Load attn.safetensors -> Q4_g64 (default) or Q8_0
        {
            const ap = try std.fmt.allocPrintSentinel(alloc, "{s}/packed/ne/attn.safetensors", .{trimmed}, 0);
            defer alloc.free(ap);
            var st = try safetensors.SafetensorsBundle.openFile(alloc, ap, false, null);
            defer st.deinit();
            const hdr_json = try vq4d.readStMetadataJson(alloc, ap);
            defer alloc.free(hdr_json);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, hdr_json, .{});
            defer parsed.deinit();
            const entries_str = parsed.value.object.get("__metadata__").?.object.get("entries").?.string;
            const e_parsed = try std.json.parseFromSlice(std.json.Value, alloc, entries_str, .{});
            defer e_parsed.deinit();
            const items = e_parsed.value.array.items;
            const tasks = try alloc.alloc(vq4d.AttnLoadTask, items.len);
            defer alloc.free(tasks);

            for (items, 0..) |ev, ti| {
                const key = ev.object.get("key").?.string;
                const pfx = ev.object.get("pfx").?.string;
                const m: usize = @intCast(ev.object.get("m").?.integer);
                const n: usize = @intCast(ev.object.get("n").?.integer);
                const rot_in: usize = @intCast(ev.object.get("rot_in").?.integer);
                const rot_out: usize = @intCast(ev.object.get("rot_out").?.integer);
                const has_rc = if (ev.object.get("has_rc")) |v| v.bool else false;

                var attn_mat: DenseMat = undefined;
                if ((n % 64) == 0) {
                    const qw = ops.alloc_buf(mc, m * (n / 2), "lat_attn_q4_w") orelse return error.OutOfWiredBudget;
                    const qsc = ops.alloc_buf(mc, m * (n / 64) * 2, "lat_attn_q4_sc") orelse return error.OutOfWiredBudget;
                    const qbi = ops.alloc_buf(mc, m * (n / 64) * 2, "lat_attn_q4_bi") orelse return error.OutOfWiredBudget;
                    attn_mat = .{ .w = qw, .sc = qsc, .bi = qbi, .is_mlx_q4 = true };
                    tasks[ti] = .{ .pfx = pfx, .m = m, .n = n, .rot_in = rot_in, .rot_out = rot_out, .has_rc = has_rc, .q4_w_dst = @ptrCast(@alignCast(ops.buf_ptr(qw))), .q4_sc_dst = @ptrCast(@alignCast(ops.buf_ptr(qsc))), .q4_bi_dst = @ptrCast(@alignCast(ops.buf_ptr(qbi))) };
                } else {
                    const q8 = ops.alloc_buf(mc, m * (n / 32) * 34, "lat_attn_q8") orelse return error.OutOfWiredBudget;
                    attn_mat = .{ .w = q8 };
                    tasks[ti] = .{ .pfx = pfx, .m = m, .n = n, .rot_in = rot_in, .rot_out = rot_out, .has_rc = has_rc, .q8_dst = ops.buf_ptr(q8) };
                }
                const rest = key["model.llm.layers.".len..];
                const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return error.InvalidTensorName;
                const layer = try std.fmt.parseInt(usize, rest[0..dot1], 10);
                if (std.mem.indexOf(u8, key, ".wq_du.") != null) self.layers[layer].attn_q = attn_mat
                else if (std.mem.indexOf(u8, key, ".wk_dv.") != null) self.layers[layer].attn_k = attn_mat
                else if (std.mem.indexOf(u8, key, ".wv_dv.") != null) self.layers[layer].attn_v = attn_mat
                else if (std.mem.indexOf(u8, key, ".wr_du.") != null) self.layers[layer].attn_rel = attn_mat
                else if (std.mem.indexOf(u8, key, ".gate_attn.") != null) self.layers[layer].attn_gate = attn_mat
                else if (std.mem.indexOf(u8, key, ".wo_ud.") != null) self.layers[layer].attn_output = attn_mat;
            }
            try vq4d.dequantAttnTasksParallel(&st, tasks, &self.weights.v1_s_luts[3]);
        }

        // 5. Unembed (lm_head)
        self.output_weight = try vq4d.loadUnembedQ8(alloc, mc, trimmed, &self.weights.v1_s_luts);

        // 6. KV caches & scratch
        try self.allocKvAndScratch(max_ctx);

        // 7. Pin all 24 VQ4D-u8 expert layers
        try self.weights.loadAllExpertLayers(trimmed);

        self.wired_bytes = ops.wired_allocated(self.mc);
        self.reset();
        ops.commit_residency(self.mc);
        std.debug.print("[lattice] ready in {d:.2}s | wired={d:.2} GiB\n", .{
            (ops.now_ms() - t0) / 1000.0,
            @as(f64, @floatFromInt(self.wired_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        return self;
    }

    fn allocKvAndScratch(self: *Engine, max_ctx: u32) !void {
        self.n_visits_alloc = self.geo.visits.items.len;
        var swa_cnt: u32 = 0;
        var glb_cnt: u32 = 0;
        for (self.geo.visits.items) |v| {
            const is_swa = self.geo.swa.items[v.layer];
            self.visit_kv_is_global[v.slot] = !is_swa;
            if (is_swa) {
                self.visit_kv_index[v.slot] = swa_cnt;
                swa_cnt += 1;
            } else {
                self.visit_kv_index[v.slot] = glb_cnt;
                glb_cnt += 1;
            }
        }
        const swa_bytes: usize = @as(usize, swa_cnt) * @as(usize, SWA_CAP) * N_KV_HEADS * HEAD_DIM;
        const glb_k_row: usize = if (self.kv_k4v2) (N_KV_HEADS * (HEAD_DIM / 2)) else (N_KV_HEADS * HEAD_DIM);
        const glb_v_row: usize = if (self.kv_k4v2) (N_KV_HEADS * (HEAD_DIM / 4)) else (N_KV_HEADS * HEAD_DIM);
        self.swa_k_cache = ops.alloc_buf(self.mc, swa_bytes, "swa_k") orelse return error.OutOfWiredBudget;
        self.swa_v_cache = ops.alloc_buf(self.mc, swa_bytes, "swa_v") orelse return error.OutOfWiredBudget;
        self.glb_k_cache = ops.alloc_buf(self.mc, @as(usize, glb_cnt) * max_ctx * glb_k_row, "glb_k") orelse return error.OutOfWiredBudget;
        self.glb_v_cache = ops.alloc_buf(self.mc, @as(usize, glb_cnt) * max_ctx * glb_v_row, "glb_v") orelse return error.OutOfWiredBudget;
        self.swa_k_scale = ops.alloc_buf(self.mc, @as(usize, swa_cnt) * SWA_CAP * N_KV_HEADS * 2, "swa_ks") orelse return error.OutOfWiredBudget;
        self.swa_v_scale = ops.alloc_buf(self.mc, @as(usize, swa_cnt) * SWA_CAP * N_KV_HEADS * 2, "swa_vs") orelse return error.OutOfWiredBudget;
        self.glb_k_scale = ops.alloc_buf(self.mc, @as(usize, glb_cnt) * max_ctx * N_KV_HEADS * 2, "glb_ks") orelse return error.OutOfWiredBudget;
        const glb_vs_elem: usize = if (self.kv_k4v2) 4 else 2;
        self.glb_v_scale = ops.alloc_buf(self.mc, @as(usize, glb_cnt) * max_ctx * N_KV_HEADS * glb_vs_elem, "glb_vs") orelse return error.OutOfWiredBudget;

        self.k_rings = ops.alloc_buf(self.mc, self.n_visits_alloc * RING_CAP * 1024 * 4, "k_rings") orelse return error.OutOfWiredBudget;
        self.v_rings = ops.alloc_buf(self.mc, self.n_visits_alloc * RING_CAP * 1024 * 4, "v_rings") orelse return error.OutOfWiredBudget;
        self.a_rings = ops.alloc_buf(self.mc, self.n_visits_alloc * RING_CAP * D_MODEL * 4, "a_rings") orelse return error.OutOfWiredBudget;
        self.m_rings = ops.alloc_buf(self.mc, self.n_visits_alloc * RING_CAP * D_MODEL * 4, "m_rings") orelse return error.OutOfWiredBudget;

        self.state_pool = ops.alloc_buf(self.mc, 9 * MAX_BATCH * D_MODEL * 4, "state_pool") orelse return error.OutOfWiredBudget;
        self.mix_buf = ops.alloc_buf(self.mc, 4 * MAX_BATCH * D_MODEL * 4, "mix_buf") orelse return error.OutOfWiredBudget;
        self.msgs_buf = ops.alloc_buf(self.mc, 4 * MAX_BATCH * D_MODEL * 4, "msgs_buf") orelse return error.OutOfWiredBudget;
        self.ctrl_h64 = ops.alloc_buf(self.mc, MAX_BATCH * GATE_RANK * 4, "ctrl_h64") orelse return error.OutOfWiredBudget;
        self.norm_qkv = ops.alloc_buf(self.mc, 3 * MAX_BATCH * D_MODEL * 4, "norm_qkv") orelse return error.OutOfWiredBudget;
        self.yq = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * HEAD_DIM * 4, "yq") orelse return error.OutOfWiredBudget;
        self.yk = ops.alloc_buf(self.mc, MAX_BATCH * N_KV_HEADS * HEAD_DIM * 4, "yk") orelse return error.OutOfWiredBudget;
        self.yv = ops.alloc_buf(self.mc, MAX_BATCH * N_KV_HEADS * HEAD_DIM * 4, "yv") orelse return error.OutOfWiredBudget;
        self.yr = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * D_REL * 4, "yr") orelse return error.OutOfWiredBudget;
        self.ygate = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * HEAD_DIM * 4, "ygate") orelse return error.OutOfWiredBudget;
        self.ysink = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * 4, "ysink") orelse return error.OutOfWiredBudget;
        self.k_dt = ops.alloc_buf(self.mc, MAX_BATCH * N_KV_HEADS * 4 * 4, "k_dt") orelse return error.OutOfWiredBudget;
        self.v_dt = ops.alloc_buf(self.mc, MAX_BATCH * N_KV_HEADS * 4 * 4, "v_dt") orelse return error.OutOfWiredBudget;
        self.q_prep = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * HEAD_DIM * 4, "q_prep") orelse return error.OutOfWiredBudget;
        self.r_prep = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * D_REL * 4, "r_prep") orelse return error.OutOfWiredBudget;
        self.attn_out = ops.alloc_buf(self.mc, MAX_BATCH * N_HEADS * HEAD_DIM * 4, "attn_out") orelse return error.OutOfWiredBudget;
        self.o_proj = ops.alloc_buf(self.mc, MAX_BATCH * D_MODEL * 4, "o_proj") orelse return error.OutOfWiredBudget;
        self.ffn_mix = ops.alloc_buf(self.mc, MAX_BATCH * D_MODEL * 4, "ffn_mix") orelse return error.OutOfWiredBudget;
        self.ffn_normed = ops.alloc_buf(self.mc, MAX_BATCH * D_MODEL * 4, "ffn_normed") orelse return error.OutOfWiredBudget;
        self.router_ids = ops.alloc_buf(self.mc, MAX_BATCH * TOP_K * 4, "router_ids") orelse return error.OutOfWiredBudget;
        self.router_w = ops.alloc_buf(self.mc, MAX_BATCH * TOP_K * 4, "router_w") orelse return error.OutOfWiredBudget;
        self.moe_out = ops.alloc_buf(self.mc, MAX_BATCH * D_MODEL * 4, "moe_out") orelse return error.OutOfWiredBudget;
        self.logits = ops.alloc_buf(self.mc, self.n_vocab * 4, "logits") orelse return error.OutOfWiredBudget;
        self.argmax_ids = ops.alloc_buf(self.mc, MAX_BATCH * 4, "argmax_ids") orelse return error.OutOfWiredBudget;
        self.argmax_confs = ops.alloc_buf(self.mc, MAX_BATCH * 4, "argmax_confs") orelse return error.OutOfWiredBudget;
    }

    fn readLoraTensorF32(alloc: std.mem.Allocator, st: *const safetensors.SafetensorsBundle, e: safetensors.TensorEntry, dst: []f32) !void {
        const n = dst.len;
        if (e.dtype == .f32) {
            try st.readInto(e, std.mem.sliceAsBytes(dst));
        } else if (e.dtype == .bf16) {
            const raw = try alloc.alloc(u16, n);
            defer alloc.free(raw);
            try st.readInto(e, std.mem.sliceAsBytes(raw));
            for (0..n) |i| dst[i] = @bitCast(@as(u32, raw[i]) << 16);
        } else if (e.dtype == .f16) {
            const raw = try alloc.alloc(f16, n);
            defer alloc.free(raw);
            try st.readInto(e, std.mem.sliceAsBytes(raw));
            for (0..n) |i| dst[i] = @floatCast(raw[i]);
        } else return error.UnsupportedDType;
    }

    /// Zero-overhead LoRA merge: merges PEFT attention LoRA adapters directly into Q8_0 weights on load.
    pub fn loadLora(self: *Engine, dir_path: []const u8) !usize {
        const trimmed = std.mem.trimEnd(u8, dir_path, "/\\");
        var rank_cfg: f32 = 32.0;
        var alpha_cfg: f32 = 32.0;
        var use_rslora = false;
        {
            const cfg_path = try std.fmt.allocPrintSentinel(self.alloc, "{s}/adapter_config.json", .{trimmed}, 0);
            defer self.alloc.free(cfg_path);
            const fd = ops.open_nocache(cfg_path.ptr);
            if (fd >= 0) {
                defer ops.close_fd(fd);
                var buf: [65536]u8 = undefined;
                const n = pread(fd, &buf, buf.len, 0);
                if (n > 0) {
                    var parsed = try std.json.parseFromSlice(std.json.Value, self.alloc, buf[0..@intCast(n)], .{});
                    defer parsed.deinit();
                    if (parsed.value == .object) {
                        if (parsed.value.object.get("r")) |rv| rank_cfg = if (rv == .integer) @floatFromInt(rv.integer) else @floatCast(rv.float);
                        if (parsed.value.object.get("lora_alpha")) |av| alpha_cfg = if (av == .integer) @floatFromInt(av.integer) else @floatCast(av.float);
                        if (parsed.value.object.get("use_rslora")) |rs| use_rslora = (rs == .bool and rs.bool);
                    }
                }
            }
        }
        const scale: f32 = if (use_rslora) (alpha_cfg / @sqrt(rank_cfg)) else (alpha_cfg / rank_cfg);

        const st_path = try std.fmt.allocPrintSentinel(self.alloc, "{s}/adapter_model.safetensors", .{trimmed}, 0);
        defer self.alloc.free(st_path);
        var st = try safetensors.SafetensorsBundle.openFile(self.alloc, st_path, false, null);
        defer st.deinit();

        const prefixes = [_][]const u8{
            "base_model.model.model.language_model.layers",
            "base_model.model.language_model.model.layers",
            "base_model.model.model.layers",
            "model.language_model.layers",
            "language_model.model.layers",
            "language_model.layers",
            "model.layers",
            "layers",
        };
        const attn_mods = [_][]const u8{ "self_attn", "attn" };
        const sub_suffixes = [_][]const u8{ "", ".linear" };
        const ProjSpec = struct { name: []const u8, idx: u8 };
        const projs = [_]ProjSpec{
            .{ .name = "q_proj", .idx = 0 }, .{ .name = "k_proj", .idx = 1 },
            .{ .name = "v_proj", .idx = 2 }, .{ .name = "o_proj", .idx = 5 },
            .{ .name = "wq_du", .idx = 0 },  .{ .name = "wk_dv", .idx = 1 },
            .{ .name = "wv_dv", .idx = 2 },  .{ .name = "wo_ud", .idx = 5 },
        };

        var merged: usize = 0;
        var ka: [256]u8 = undefined;
        var kb: [256]u8 = undefined;
        var row_tmp = try self.alloc.alloc(f32, 4096);
        defer self.alloc.free(row_tmp);

        for (0..N_LAYERS) |l| {
            const lw = &self.layers[l];
            for (projs) |pr| {
                const mat_ptr: *DenseMat = switch (pr.idx) {
                    0 => &lw.attn_q,
                    1 => &lw.attn_k,
                    2 => &lw.attn_v,
                    5 => &lw.attn_output,
                    else => continue,
                };
                if (!mat_ptr.is_mlx_q4) continue;
                var ea_opt: ?safetensors.TensorEntry = null;
                var eb_opt: ?safetensors.TensorEntry = null;
                outer: for (prefixes) |pfx| {
                    for (attn_mods) |am| {
                        for (sub_suffixes) |suf| {
                            const s_a = std.fmt.bufPrint(&ka, "{s}.{d}.{s}.{s}{s}.lora_A.weight", .{ pfx, l, am, pr.name, suf }) catch continue;
                            const s_b = std.fmt.bufPrint(&kb, "{s}.{d}.{s}.{s}{s}.lora_B.weight", .{ pfx, l, am, pr.name, suf }) catch continue;
                            if (st.get(s_a)) |ea| {
                                if (st.get(s_b)) |eb| {
                                    ea_opt = ea;
                                    eb_opt = eb;
                                    break :outer;
                                }
                            }
                        }
                    }
                }
                if (ea_opt == null or eb_opt == null) continue;
                const ea = ea_opt.?;
                const eb = eb_opt.?;
                const r: usize = @intCast(ea.shape[0]);
                const k_dim: usize = @intCast(ea.shape[1]);
                const m_dim: usize = @intCast(eb.shape[0]);
                const a_f32 = try self.alloc.alloc(f32, r * k_dim);
                defer self.alloc.free(a_f32);
                const b_f32 = try self.alloc.alloc(f32, m_dim * r);
                defer self.alloc.free(b_f32);
                try readLoraTensorF32(self.alloc, &st, ea, a_f32);
                try readLoraTensorF32(self.alloc, &st, eb, b_f32);

                const row_bytes = (k_dim / 32) * 34;
                const q8_buf = ops.alloc_buf(self.mc, m_dim * row_bytes, "lat_lora_q8") orelse return error.OutOfWiredBudget;
                const q8_dst = ops.buf_ptr(q8_buf);
                const w_ptr: [*]const u32 = @ptrCast(@alignCast(ops.buf_ptr(mat_ptr.w)));
                const sc_ptr: [*]const u16 = @ptrCast(@alignCast(ops.buf_ptr(mat_ptr.sc.?)));
                const bi_ptr: [*]const u16 = @ptrCast(@alignCast(ops.buf_ptr(mat_ptr.bi.?)));
                const u_row = k_dim / 8;
                const g_row = k_dim / 64;

                for (0..m_dim) |row| {
                    for (0..g_row) |g| {
                        const s_f: f32 = @bitCast(@as(u32, sc_ptr[row * g_row + g]) << 16);
                        const b_f: f32 = @bitCast(@as(u32, bi_ptr[row * g_row + g]) << 16);
                        for (0..8) |u| {
                            const pack = w_ptr[row * u_row + g * 8 + u];
                            for (0..8) |nib| {
                                const qv: f32 = @floatFromInt((pack >> @intCast(nib * 4)) & 0xF);
                                row_tmp[g * 64 + u * 8 + nib] = qv * s_f + b_f;
                            }
                        }
                    }
                    const b_row = b_f32[row * r ..][0..r];
                    for (0..r) |ri| {
                        const bv = b_row[ri] * scale;
                        if (bv == 0.0) continue;
                        const a_row = a_f32[ri * k_dim ..][0..k_dim];
                        for (0..k_dim) |c| row_tmp[c] += bv * a_row[c];
                    }
                    vq4d.quantizeF32RowToQ8_0(row_tmp.ptr, q8_dst + row * row_bytes, k_dim);
                }
                ops.free_buf(self.mc, mat_ptr.w);
                ops.free_buf(self.mc, mat_ptr.sc.?);
                ops.free_buf(self.mc, mat_ptr.bi.?);
                mat_ptr.* = .{ .w = q8_buf };
                merged += 1;
            }
        }
        self.wired_bytes = ops.wired_allocated(self.mc);
        ops.commit_residency(self.mc);
        std.debug.print("[lora] Merged {d} attention LoRA projections into Q8_0 (0% runtime overhead!)\n", .{merged});
        return merged;
    }

    pub fn reset(self: *Engine) void {
        @memset(ops.buf_ptr(self.k_rings)[0..ops.buf_len(self.k_rings)], 0);
        @memset(ops.buf_ptr(self.v_rings)[0..ops.buf_len(self.v_rings)], 0);
        @memset(ops.buf_ptr(self.a_rings)[0..ops.buf_len(self.a_rings)], 0);
        @memset(ops.buf_ptr(self.m_rings)[0..ops.buf_len(self.m_rings)], 0);
    }

    inline fn stateByteOff(slot: usize, r: usize) usize {
        return (slot * MAX_BATCH + r) * D_MODEL * 4;
    }
    inline fn stateFloatOff(slot: usize, r: usize) u32 {
        return @intCast((slot * MAX_BATCH + r) * D_MODEL);
    }

    fn cmdGemvDenseB(cmd: *Command, mat: DenseMat, x: *Buffer, x_off: usize, y: *Buffer, y_off: usize, m: u32, k: u32, B: u32) void {
        if (mat.is_bf16) {
            ops.cmd_gemv_bf16_b(cmd, mat.w, x, x_off, y, y_off, m, k, B);
        } else if (mat.is_mlx_q4) {
            ops.cmd_gemv_mlx_q4_g64_b(cmd, mat.w, mat.sc.?, mat.bi.?, x, x_off, y, y_off, m, k, B);
        } else {
            ops.cmd_gemv_q8_0_b(cmd, mat.w, x, x_off, y, y_off, m, k, B);
        }
    }

    fn encodeVisit(self: *Engine, cmd: *Command, step: sched.WalkStep, pos0: u32, B: usize) void {
        const g = &self.geo;
        const v = g.visits.items[step.visit];
        const l = v.layer;
        const lw = &self.layers[l];
        const hid_slot: usize = @intFromEnum(step.hid);
        const out_slot: usize = @intFromEnum(step.out);
        const mid_slot: usize = 8;
        const n_states: u32 = @as(u32, step.n_blocks) + 1;
        const B32: u32 = @intCast(B);

        var st_offs: [8]u32 = @splat(0);
        for (0..step.n_blocks) |bi| st_offs[bi] = stateFloatOff(@intFromEnum(step.blocks[bi]), 0);
        st_offs[step.n_blocks] = stateFloatOff(hid_slot, 0);

        if (step.msgs) {
            var bank_offs: [8]u32 = @splat(0);
            bank_offs[0] = stateFloatOff(@intFromEnum(step.bank[0]), 0);
            bank_offs[1] = stateFloatOff(@intFromEnum(step.bank[1]), 0);
            if (lw.attn_res_query) |arq| {
                ops.cmd_attnres_mix_dual_b(cmd, self.state_pool, arq, lw.loop_msg_query.?, self.mix_buf, 0, self.msgs_buf, 0, D_MODEL, n_states, if (lw.full) 3 else 1, &st_offs, 2, 4, &bank_offs, g.rms_eps, B32);
            } else {
                ops.cmd_attnres_mix_b(cmd, self.state_pool, lw.loop_msg_query.?, self.msgs_buf, 0, D_MODEL, 2, 4, g.rms_eps, &bank_offs, B32);
            }
            const dest_buf = if (lw.attn_res_query != null) self.mix_buf else self.state_pool;
            const dest_base = if (lw.attn_res_query != null) 0 else stateByteOff(hid_slot, 0);
            const dest_stride: u32 = if (lw.attn_res_query != null and lw.full) 3 * D_MODEL else D_MODEL;
            ops.cmd_ctrl_fused_qkv_b(
                cmd, dest_buf, dest_base, dest_stride, if (lw.full) 1 else 0,
                self.msgs_buf, 0, 4 * D_MODEL,
                lw.ctrl_down[0].?, lw.ctrl_down[1].?, lw.ctrl_down[2].?,
                lw.ctrl_gain[0].?, lw.ctrl_gain[1].?, lw.ctrl_gain[2].?,
                lw.ctrl_forget[0].?, lw.ctrl_forget[1].?, lw.ctrl_forget[2].?,
                if (lw.full) lw.q_inp_norm.? else lw.attn_norm.?,
                if (lw.full) lw.k_inp_norm.? else lw.attn_norm.?,
                if (lw.full) lw.v_inp_norm.? else lw.attn_norm.?,
                self.norm_qkv, 0, MAX_BATCH * D_MODEL, D_MODEL, D_MODEL, g.rms_eps, B32,
            );
        } else if (lw.attn_res_query) |arq| {
            if (lw.full) {
                ops.cmd_attnres_mix_rmsnorm_b(cmd, self.state_pool, arq, lw.q_inp_norm.?, lw.k_inp_norm.?, lw.v_inp_norm.?, self.norm_qkv, 0, MAX_BATCH * D_MODEL, D_MODEL, n_states, 3, g.rms_eps, &st_offs, B32);
            } else {
                ops.cmd_attnres_mix_rmsnorm_b(cmd, self.state_pool, arq, lw.attn_norm.?, lw.attn_norm.?, lw.attn_norm.?, self.norm_qkv, 0, D_MODEL, D_MODEL, n_states, 1, g.rms_eps, &st_offs, B32);
            }
        } else {
            ops.cmd_rmsnorm_b(cmd, self.state_pool, stateByteOff(hid_slot, 0), lw.attn_norm.?, self.norm_qkv, 0, D_MODEL, g.rms_eps, 1, B32);
        }

        const k_in_off: usize = if (lw.full or step.msgs) (1 * MAX_BATCH) * D_MODEL * 4 else 0;
        const v_in_off: usize = if (lw.full or step.msgs) (2 * MAX_BATCH) * D_MODEL * 4 else 0;
        cmdGemvDenseB(cmd, lw.attn_q, self.norm_qkv, 0, self.yq, 0, N_HEADS * HEAD_DIM, D_MODEL, B32);
        cmdGemvDenseB(cmd, lw.attn_rel, self.norm_qkv, 0, self.yr, 0, N_HEADS * D_REL, D_MODEL, B32);
        cmdGemvDenseB(cmd, lw.attn_gate, self.norm_qkv, 0, self.ygate, 0, N_HEADS * HEAD_DIM, D_MODEL, B32);
        cmdGemvDenseB(cmd, lw.attn_sink, self.norm_qkv, 0, self.ysink, 0, N_HEADS, D_MODEL, B32);
        cmdGemvDenseB(cmd, lw.attn_k, self.norm_qkv, k_in_off, self.yk, 0, N_KV_HEADS * HEAD_DIM, D_MODEL, B32);
        cmdGemvDenseB(cmd, lw.attn_v, self.norm_qkv, v_in_off, self.yv, 0, N_KV_HEADS * HEAD_DIM, D_MODEL, B32);
        if (lw.full) {
            cmdGemvDenseB(cmd, lw.attn_k_conv_proj.?, self.norm_qkv, k_in_off, self.k_dt, 0, N_KV_HEADS * 4, D_MODEL, B32);
            cmdGemvDenseB(cmd, lw.attn_v_conv_proj.?, self.norm_qkv, v_in_off, self.v_dt, 0, N_KV_HEADS * 4, D_MODEL, B32);
        }

        const kv_idx = self.visit_kv_index[v.slot];
        const is_glb = self.visit_kv_is_global[v.slot];
        const cap: u32 = if (is_glb) self.max_ctx else SWA_CAP;
        const kc_buf = if (is_glb) self.glb_k_cache else self.swa_k_cache;
        const vc_buf = if (is_glb) self.glb_v_cache else self.swa_v_cache;
        const is_k4v2_glb = is_glb and self.kv_k4v2;
        const k_slot_bytes: usize = @as(usize, cap) * (if (is_k4v2_glb) (N_KV_HEADS * (HEAD_DIM / 2)) else (N_KV_HEADS * HEAD_DIM));
        const v_slot_bytes: usize = @as(usize, cap) * (if (is_k4v2_glb) (N_KV_HEADS * (HEAD_DIM / 4)) else (N_KV_HEADS * HEAD_DIM));
        const ks_buf = if (is_glb) self.glb_k_scale.? else self.swa_k_scale.?;
        const vs_buf = if (is_glb) self.glb_v_scale.? else self.swa_v_scale.?;
        const ks_slot_bytes: usize = @as(usize, cap) * N_KV_HEADS * 2;
        const vs_slot_bytes: usize = @as(usize, cap) * N_KV_HEADS * (if (is_k4v2_glb) @as(usize, 4) else @as(usize, 2));
        const ring_kv_off = @as(usize, v.slot) * RING_CAP * 1024 * 4;
        const prep_fn = if (is_k4v2_glb) ops.cmd_attn_prepare_k4v2_b else ops.cmd_attn_prepare_q8_b;
        const dec_fn = if (is_k4v2_glb) ops.cmd_attn_decode_k4v2_b else ops.cmd_attn_decode_q8_b;
        prep_fn(
            cmd, self.yq, self.yk, self.yv, self.yr, lw.attn_k_conv, lw.attn_v_conv,
            if (lw.full) self.k_dt else null, if (lw.full) self.v_dt else null,
            lw.attn_q_clip, lw.attn_rel_clip,
            self.k_rings, ring_kv_off, self.v_rings, ring_kv_off,
            kc_buf, @as(usize, kv_idx) * k_slot_bytes, vc_buf, @as(usize, kv_idx) * v_slot_bytes,
            ks_buf, @as(usize, kv_idx) * ks_slot_bytes, vs_buf, @as(usize, kv_idx) * vs_slot_bytes,
            self.q_prep, self.r_prep, pos0, cap, if (lw.full) 1 else 0,
            g.qk_clip, g.rel_clip, g.log_floor, g.log_alpha, g.rms_eps, B32,
        );
        dec_fn(
            cmd, self.q_prep, self.r_prep, self.ysink, self.ygate, lw.attn_rel_bias,
            kc_buf, @as(usize, kv_idx) * k_slot_bytes, vc_buf, @as(usize, kv_idx) * v_slot_bytes,
            ks_buf, @as(usize, kv_idx) * ks_slot_bytes, vs_buf, @as(usize, kv_idx) * vs_slot_bytes,
            self.attn_out, pos0, cap, if (is_glb) 0 else g.window, B32,
        );

        cmdGemvDenseB(cmd, lw.attn_output, self.attn_out, 0, self.o_proj, 0, D_MODEL, N_HEADS * HEAD_DIM, B32);
        const is_boundary = g.boundary(l);
        const ring_d_off = @as(usize, v.slot) * RING_CAP * D_MODEL * 4;
        ops.cmd_post_conv_b(cmd, self.o_proj, 0, lw.attn_post_conv, self.a_rings, ring_d_off, self.state_pool, stateByteOff(hid_slot, 0), self.state_pool, stateByteOff(mid_slot, 0), D_MODEL, pos0, if (is_boundary) 0 else 1, B32);

        var ffn_offs: [8]u32 = @splat(0);
        for (0..step.n_blocks) |bi| ffn_offs[bi] = stateFloatOff(@intFromEnum(step.blocks[bi]), 0);
        var ffn_n: u32 = step.n_blocks;
        if (is_boundary) {
            ffn_offs[ffn_n] = stateFloatOff(hid_slot, 0);
            ffn_n += 1;
        }
        ffn_offs[ffn_n] = stateFloatOff(mid_slot, 0);
        ffn_n += 1;
        if (step.msgs) {
            ops.cmd_attnres_mix_b(cmd, self.state_pool, lw.ffn_res_query, self.ffn_mix, 0, D_MODEL, ffn_n, 1, g.rms_eps, &ffn_offs, B32);
            ops.cmd_ctrl_fused_b(cmd, self.ffn_mix, 0, D_MODEL, self.msgs_buf, 3 * D_MODEL * 4, 4 * D_MODEL, lw.ctrl_down[3].?, lw.ctrl_gain[3].?, lw.ctrl_forget[3].?, lw.ffn_norm, self.ctrl_h64, self.ffn_normed, 0, D_MODEL, D_MODEL, g.rms_eps, B32);
        } else {
            ops.cmd_attnres_mix_rmsnorm_b(cmd, self.state_pool, lw.ffn_res_query, lw.ffn_norm, lw.ffn_norm, lw.ffn_norm, self.ffn_normed, 0, D_MODEL, D_MODEL, ffn_n, 1, g.rms_eps, &ffn_offs, B32);
        }

        ops.cmd_moe_route_top8_b(cmd, lw.ffn_gate_inp, lw.exp_probs_b, self.ffn_normed, 0, self.router_ids, self.router_w, D_MODEL, TOP_K, g.expert_scale, B32);
        self.weights.encodeMoe(cmd, l, B, self.router_ids, self.router_w, null, self.ffn_normed, self.moe_out, g.gate_softcap, g.up_softcap);
        ops.cmd_post_conv_b(cmd, self.moe_out, 0, lw.ffn_post_conv, self.m_rings, ring_d_off, self.state_pool, stateByteOff(mid_slot, 0), self.state_pool, stateByteOff(out_slot, 0), D_MODEL, pos0, 1, B32);
    }

    pub fn forwardBatch(self: *Engine, token_ids: []const u32, pos0: u32, compute_last_logits: bool) !u32 {
        const B = token_ids.len;
        if (B == 0 or B > MAX_BATCH) return error.InvalidBatchSize;
        const x0: [*]f32 = @ptrCast(@alignCast(ops.buf_ptr(self.state_pool)));
        for (token_ids, 0..) |tid, r| {
            self.weights.embed.lookupRow(tid, x0[r * D_MODEL .. (r + 1) * D_MODEL]);
        }

        const cmd = ops.cmd_begin(self.mc) orelse return error.CmdFailed;
        ops.cmd_rmsnorm_b(cmd, self.state_pool, 0, self.token_embd_norm, self.state_pool, 0, D_MODEL, self.geo.rms_eps, 1, @intCast(B));
        for (self.walk.steps.items) |step| {
            self.encodeVisit(cmd, step, pos0, B);
        }
        if (compute_last_logits) {
            const w = &self.walk;
            var offs: [8]u32 = @splat(0);
            for (0..w.n_blocks) |i| offs[i] = stateFloatOff(@intFromEnum(w.blocks[i]), B - 1);
            offs[w.n_blocks] = stateFloatOff(@intFromEnum(w.final_hid), B - 1);
            ops.cmd_attnres_mix_rmsnorm_b(cmd, self.state_pool, self.output_res_query, self.output_norm, self.output_norm, self.output_norm, self.ffn_normed, 0, D_MODEL, D_MODEL, @as(u32, w.n_blocks) + 1, 1, self.geo.rms_eps, &offs, 1);
            cmdGemvDenseB(cmd, self.output_weight, self.ffn_normed, 0, self.logits, 0, self.n_vocab, D_MODEL, 1);
            ops.cmd_argmax_conf_softcap(cmd, self.logits, self.argmax_ids, 0, self.argmax_confs, 0, self.n_vocab, 1, 0, self.geo.logit_softcap);
        }
        var err: c_int = 0;
        _ = ops.cmd_commit_and_wait(cmd, &err);
        if (err != 0) return error.MetalCommandFailed;
        if (!compute_last_logits) return 0;
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(ops.buf_ptr(self.argmax_ids)));
        return ids_ptr[0];
    }

    pub fn forwardToken(self: *Engine, token_id: u32, pos: u32) !u32 {
        return self.forwardBatch(&.{token_id}, pos, true);
    }

    pub fn lastLogits(self: *const Engine) []const f32 {
        const ptr: [*]const f32 = @ptrCast(@alignCast(ops.buf_ptr(self.logits)));
        return ptr[0..self.n_vocab];
    }

    pub fn deinit(self: *Engine) void {
        self.weights.deinit();
        self.walk.deinit(self.alloc);
        self.geo.deinit(self.alloc);
        ops.destroy(self.mc);
        self.alloc.destroy(self);
    }
};
