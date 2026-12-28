//! C FFI library entrypoint for iOS / macOS embedding (`liblattice_ios.a`).
const std = @import("std");
const engine_mod = @import("engine.zig");
const tok_mod = @import("tokenizer.zig");
const backend = @import("backend/backend.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub const LatticeHandle = struct {
    alloc: std.mem.Allocator,
    eng: *engine_mod.Engine,
    tok: tok_mod.Tokenizer,
    max_ctx: u32,
};

pub const TokenCallback = *const fn ([*:0]const u8, ?*anyopaque) callconv(.c) void;

export fn lattice_init(
    model_dir_c: [*:0]const u8,
    lora_dir_c: ?[*:0]const u8,
    max_ctx: u32,
    kv_k4v2: c_int,
) callconv(.c) ?*LatticeHandle {
    _ = setenv("INKLING_VQ4D", "1", 0);
    const alloc = std.heap.c_allocator;
    const model_dir = std.mem.span(model_dir_c);
    const trimmed = std.mem.trimEnd(u8, model_dir, "/\\");

    const tp = std.fmt.allocPrintSentinel(alloc, "{s}/tokenizer.json", .{trimmed}, 0) catch return null;
    defer alloc.free(tp);
    const json_bytes = backend.readEntireFile(alloc, tp) catch return null;
    defer alloc.free(json_bytes);

    var tok = tok_mod.Tokenizer.loadFromTokenizerJson(alloc, json_bytes) catch return null;
    errdefer tok.deinit();

    const ctx_len: u32 = if (max_ctx > 0) max_ctx else 2048;
    const eng = engine_mod.Engine.init(alloc, model_dir, ctx_len, kv_k4v2 != 0, 3) catch return null;
    errdefer eng.deinit();

    if (lora_dir_c) |lc| {
        const ldir = std.mem.span(lc);
        if (ldir.len > 0) {
            _ = eng.loadLora(ldir) catch 0;
        }
    }

    const h = alloc.create(LatticeHandle) catch return null;
    h.* = .{
        .alloc = alloc,
        .eng = eng,
        .tok = tok,
        .max_ctx = ctx_len,
    };
    return h;
}

export fn lattice_free(h: ?*LatticeHandle) callconv(.c) void {
    const handle = h orelse return;
    handle.eng.deinit();
    handle.tok.deinit();
    handle.alloc.destroy(handle);
}

export fn lattice_reset(h: ?*LatticeHandle) callconv(.c) void {
    const handle = h orelse return;
    handle.eng.reset();
}

export fn lattice_wired_mb(h: ?*LatticeHandle) callconv(.c) f64 {
    const handle = h orelse return 0.0;
    return @as(f64, @floatFromInt(backend.ops.wired_allocated(handle.eng.mc))) / (1024.0 * 1024.0);
}

export fn lattice_generate_stream(
    h: ?*LatticeHandle,
    prompt_c: [*:0]const u8,
    max_tokens: u32,
    effort: c_int,
    cb: ?TokenCallback,
    ctx: ?*anyopaque,
    out_tok_s: ?*f64,
    out_wired_mb: ?*f64,
) callconv(.c) i32 {
    const handle = h orelse return -1;
    const alloc = handle.alloc;
    const prompt = std.mem.span(prompt_c);

    var eff_buf: [16]u8 = undefined;
    const eff_str = std.fmt.bufPrint(&eff_buf, "{d}", .{effort}) catch "0";
    const formatted = tok_mod.Tokenizer.formatChatPrompt(alloc, prompt, eff_str) catch return -2;
    defer alloc.free(formatted);
    const ids = handle.tok.encode(alloc, formatted) catch return -3;
    defer alloc.free(ids);

    handle.eng.reset();
    var pos: u32 = 0;
    var next_tok: u32 = 0;
    while (pos < ids.len) {
        const end = @min(ids.len, pos + engine_mod.MAX_BATCH);
        next_tok = handle.eng.forwardBatch(ids[pos..end], pos, end == ids.len) catch return -4;
        pos = @intCast(end);
    }

    const t_dec0 = backend.ops.now_ms();
    var emitted: u32 = 0;
    const limit: u32 = if (max_tokens > 0) max_tokens else 256;
    while (emitted < limit and pos < handle.max_ctx) {
        if (next_tok == tok_mod.EOS_TOKEN_ID or next_tok == tok_mod.END_MESSAGE_ID or next_tok == tok_mod.ENDOFTEXT_ID) break;
        const piece = handle.tok.decodeToken(alloc, next_tok) catch break;
        defer alloc.free(piece);
        if (cb) |f| {
            const piece_z = alloc.dupeSentinel(u8, piece, 0) catch break;
            defer alloc.free(piece_z);
            f(piece_z.ptr, ctx);
        }
        emitted += 1;
        if (emitted >= limit) break;
        next_tok = handle.eng.forwardToken(next_tok, pos) catch break;
        pos += 1;
    }
    const dec_ms = backend.ops.now_ms() - t_dec0;
    if (out_tok_s) |p| {
        p.* = if (emitted > 1 and dec_ms > 0.0)
            (@as(f64, @floatFromInt(emitted - 1)) * 1000.0) / dec_ms
        else
            0.0;
    }
    if (out_wired_mb) |p| {
        p.* = lattice_wired_mb(handle);
    }
    return @intCast(emitted);
}
