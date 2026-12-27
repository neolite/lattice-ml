//! CUDA driver adapter for the memory and router component.
const abi = @import("compute.zig");
pub const ComputeInfo = abi.DeviceInfo;
pub const ops = abi.Bindings("ink_cuda_");

extern "c" fn ink_cuda_create(budget: u64, info: *ComputeInfo) ?*abi.Context;
pub fn createContext(budget: u64, info: *ComputeInfo) !*abi.Context {
    return ink_cuda_create(budget, info) orelse error.DeviceInitFailed;
}

pub fn createFromSource(_: []const u8, _: u64, _: *ComputeInfo) !*abi.Context {
    return error.BackendUnavailable;
}

pub inline fn nowMs() f64 {
    return ops.now_ms();
}

extern "c" fn ink_cuda_freeze(buffer: *abi.Buffer) c_int;
extern "c" fn ink_cuda_pinned_bytes(device: *abi.Context) u64;

/// Preserve the contents on device until the next writable mapping.
pub fn freeze(buffer: *abi.Buffer) !void {
    if (ink_cuda_freeze(buffer) != 0) return error.UploadFailed;
}

pub const pinnedBytes = ink_cuda_pinned_bytes;

extern "c" fn ink_cuda_alloc_scratch(d: *abi.Context, n: usize) ?*abi.Buffer;
extern "c" fn ink_cuda_readback_bytes(d: *abi.Context) usize;
extern "c" fn ink_cuda_cmd_rms_gemv(cmd: *abi.Command, w: *abi.Buffer, x: *abi.Buffer, xo: usize, gain: ?*abi.Buffer, y: *abi.Buffer, yo: usize, m: u32, k: u32, batch: u32, bf16: u32, eps: f32, up: ?*abi.Buffer) void;

pub const readbackBytes = ink_cuda_readback_bytes;
pub const Projection = enum { q8_0, bf16 };

/// GPU-only storage. No host mapping, including after cmd_wait.
pub fn allocScratch(d: *abi.Context, n: usize, _: [*:0]const u8) ?*abi.Buffer {
    return ink_cuda_alloc_scratch(d, n);
}

/// Single-consumer path for contiguous inputs up to 2304 elements wide.
pub fn rmsGemv(cmd: *abi.Command, format: Projection, w: *abi.Buffer, x: *abi.Buffer, xo: usize, gain: ?*abi.Buffer, y: *abi.Buffer, yo: usize, m: u32, k: u32, batch: u32, eps: f32) void {
    ink_cuda_cmd_rms_gemv(cmd, w, x, xo, gain, y, yo, m, k, batch, @intFromBool(format == .bf16), eps, null);
}

pub fn rmsGateUp(cmd: *abi.Command, gate: *abi.Buffer, up: *abi.Buffer, x: *abi.Buffer, gain: *abi.Buffer, y: *abi.Buffer, m: u32, k: u32, batch: u32, eps: f32) void {
    ink_cuda_cmd_rms_gemv(cmd, gate, x, 0, gain, y, 0, m, k, batch, 0, eps, up);
}

extern "c" fn ink_cuda_write_device(b: *abi.Buffer, offset: usize, src: [*]const u8, len: usize) c_int;
pub fn writeDevice(b: *abi.Buffer, offset: usize, src: []const u8) !void {
    if (ink_cuda_write_device(b, offset, src.ptr, src.len) != 0) return error.UploadFailed;
}
extern "c" fn ink_cuda_gguf_projection(cmd: *abi.Command, w: *abi.Buffer, x: *abi.Buffer, xo: usize, y: *abi.Buffer, yo: usize, m: u32, k: u32, batch: u32, format: u32, iq: ?*abi.Buffer) void;
pub const ggufProjection = ink_cuda_gguf_projection;

extern "c" fn ink_cuda_greedy(cmd: *abi.Command, logits: *abi.Buffer, vocab: u32, ids: *abi.Buffer, b: u32, cap: f32) void;
extern "c" fn ink_cuda_moe_finish(cmd: *abi.Command, taps: *abi.Buffer, ring: *abi.Buffer, ro: usize, res: *abi.Buffer, so: usize, out: *abi.Buffer, oo: usize, width: u32, pos: u32, b: u32) c_int;
pub const moeFinish = ink_cuda_moe_finish;
pub const greedy = ink_cuda_greedy;

// One flattened bank of twelve history buffers per independent row.
extern "c" fn ink_cuda_decode_rows(cmd: *abi.Command, banks: [*]const *abi.Buffer, positions: [*]const u32, count: u32) void;
pub const decodeRows = ink_cuda_decode_rows;
pub const Decode = struct {
    positions: []const u32,
    banks: []const *abi.Buffer,
    tokens: []u32,
};

extern "c" fn ink_cuda_graph_begin(cmd: *abi.Command) c_int;
extern "c" fn ink_cuda_graph_replays(d: *abi.Context, n: u32) u64;
pub const graphReplays = ink_cuda_graph_replays;
pub fn graphReplay(cmd: *abi.Command) bool {
    return ink_cuda_graph_begin(cmd) != 0;
}
pub const retry_uncaptured = -1002;

extern "c" fn ink_cuda_profile_step(d: *abi.Context, batch: u32) void;
pub const profileStep = ink_cuda_profile_step;
