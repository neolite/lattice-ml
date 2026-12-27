//! lattice — Minimal standalone CLI & OpenAI HTTP server for lattice-ml (VQ4D-u8).
const std = @import("std");
const is_windows = @import("builtin").os.tag == .windows;
const is_cuda_target = @import("builtin").os.tag == .windows or @import("builtin").os.tag == .linux;
pub const resident_gguf = is_cuda_target;
const engine_mod = @import("engine.zig");
const tok_mod = @import("tokenizer.zig");
const sampler_mod = @import("sampler.zig");
const http = @import("http_server.zig");
const backend = @import("backend/backend.zig");

const c_posix = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn close(fd: c_int) c_int;
};

comptime {
    if (is_cuda_target) {
        @export(&inkRouterPtxImpl, .{ .name = "ink_router_ptx" });
    }
}

fn inkRouterPtxImpl() callconv(.c) [*:0]const u8 {
    return @embedFile("router_ptx");
}

fn printUsage() void {
    std.debug.print(
        \\lattice-ml — Zero-Dependency Lattice Vector Quantization (VQ4D-u8) Engine
        \\
        \\Usage:
        \\  lattice run   <model_dir> --prompt "..." [--lora <dir>] [--tokens 128] [--ctx 4096] [--kv-k4v2] [--effort 0] [--loop-passes 3]
        \\  lattice serve <model_dir> [--lora <dir>] [--port 8089] [--ctx 65536] [--kv-k4v2] [--loop-passes 3]
        \\
    , .{});
}

fn loadTokenizer(alloc: std.mem.Allocator, model_dir: []const u8) !tok_mod.Tokenizer {
    const trimmed = std.mem.trimEnd(u8, model_dir, "/\\");
    const tp = try std.fmt.allocPrintSentinel(alloc, "{s}/tokenizer.json", .{trimmed}, 0);
    defer alloc.free(tp);
    const json_bytes = try backend.readEntireFile(alloc, tp);
    defer alloc.free(json_bytes);
    return tok_mod.Tokenizer.loadFromTokenizerJson(alloc, json_bytes);
}

fn writeStdout(s: []const u8) void {
    backend.writeStdout(s);
}

fn cmdRun(alloc: std.mem.Allocator, args: *std.process.Args.Iterator) !void {
    const model_dir = args.next() orelse {
        printUsage();
        return error.InvalidArguments;
    };
    var prompt: []const u8 = "Hi! Explain Apple Silicon Unified Memory in 2 sentences.";
    var lora_dir: ?[]const u8 = null;
    var effort: []const u8 = "0";
    var max_tokens: u32 = 128;
    var max_ctx: u32 = 4096;
    var kv_k4v2: bool = true;
    var loop_passes: u32 = 3;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--prompt")) {
            prompt = args.next() orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--lora")) {
            lora_dir = args.next() orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--effort")) {
            effort = args.next() orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--tokens")) {
            max_tokens = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidArguments, 10);
        } else if (std.mem.eql(u8, arg, "--ctx")) {
            max_ctx = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidArguments, 10);
        } else if (std.mem.eql(u8, arg, "--loop-passes")) {
            loop_passes = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidArguments, 10);
        } else if (std.mem.eql(u8, arg, "--kv-k4v2")) {
            kv_k4v2 = true;
        } else if (std.mem.eql(u8, arg, "--kv-q8")) {
            kv_k4v2 = false;
        } else if (std.mem.eql(u8, arg, "--spec")) {
            _ = args.next();
        }
    }

    var eng = try engine_mod.Engine.init(alloc, model_dir, max_ctx, kv_k4v2, loop_passes);
    defer eng.deinit();
    if (lora_dir) |ld| _ = try eng.loadLora(ld);

    var tok = try loadTokenizer(alloc, model_dir);
    defer tok.deinit();

    const formatted = try tok_mod.Tokenizer.formatChatPrompt(alloc, prompt, effort);
    defer alloc.free(formatted);
    const ids = try tok.encode(alloc, formatted);
    defer alloc.free(ids);

    std.debug.print("Prompt ({d} tokens): {s}\n---\n", .{ ids.len, prompt });
    const t_pre0 = backend.ops.now_ms();
    var pos: u32 = 0;
    var next_tok: u32 = 0;
    while (pos < ids.len) {
        const end = @min(ids.len, pos + engine_mod.MAX_BATCH);
        next_tok = try eng.forwardBatch(ids[pos..end], pos, end == ids.len);
        pos = @intCast(end);
    }
    const prefill_ms = backend.ops.now_ms() - t_pre0;

    const t_dec0 = backend.ops.now_ms();
    var emitted: u32 = 0;
    while (emitted < max_tokens and pos < max_ctx) {
        if (next_tok == tok_mod.EOS_TOKEN_ID or next_tok == tok_mod.END_MESSAGE_ID or next_tok == tok_mod.ENDOFTEXT_ID) break;
        const piece = try tok.decodeToken(alloc, next_tok);
        defer alloc.free(piece);
        writeStdout(piece);
        emitted += 1;
        if (emitted >= max_tokens) break;
        next_tok = try eng.forwardToken(next_tok, pos);
        pos += 1;
    }
    const decode_ms = backend.ops.now_ms() - t_dec0;
    writeStdout("\n---\n");
    const dec_steps = if (emitted > 1) emitted - 1 else 1;
    const ms_per_tok = decode_ms / @as(f64, @floatFromInt(dec_steps));
    std.debug.print(
        "=== LATTICE_STATS (prefill={d}, decode={d} tokens) ===\n  wired_MB    : {d:.1} MiB\n  wall_decode : {d:.1} ms/tok ({d:.2} tok/s)  [wall_prefill: {d:.1} ms]\n",
        .{ ids.len, dec_steps, @as(f64, @floatFromInt(eng.wired_bytes)) / (1024.0 * 1024.0), ms_per_tok, 1000.0 / @max(ms_per_tok, 0.001), prefill_ms },
    );
}

fn splitThinking(text: []const u8) struct { thinking: []const u8, content: []const u8 } {
    const start_tag = "<|content_thinking|>";
    const end_tag = "<|content_model|>";
    if (std.mem.indexOf(u8, text, start_tag)) |s0| {
        const after_s = text[s0 + start_tag.len ..];
        if (std.mem.indexOf(u8, after_s, end_tag)) |e0| {
            return .{ .thinking = std.mem.trim(u8, after_s[0..e0], " \n\r\t"), .content = std.mem.trim(u8, after_s[e0 + end_tag.len ..], " \n\r\t") };
        }
        return .{ .thinking = std.mem.trim(u8, after_s, " \n\r\t"), .content = "" };
    }
    return .{ .thinking = "", .content = std.mem.trim(u8, text, " \n\r\t") };
}

fn cmdServe(alloc: std.mem.Allocator, args: *std.process.Args.Iterator) !void {
    const model_dir = args.next() orelse {
        printUsage();
        return error.InvalidArguments;
    };
    var lora_dir: ?[]const u8 = null;
    var port: u16 = 8089;
    var max_ctx: u32 = 65536;
    var kv_k4v2: bool = true;
    var loop_passes: u32 = 3;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--lora")) {
            lora_dir = args.next() orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--port")) {
            port = try std.fmt.parseInt(u16, args.next() orelse return error.InvalidArguments, 10);
        } else if (std.mem.eql(u8, arg, "--ctx")) {
            max_ctx = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidArguments, 10);
        } else if (std.mem.eql(u8, arg, "--loop-passes")) {
            loop_passes = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidArguments, 10);
        } else if (std.mem.eql(u8, arg, "--kv-k4v2")) {
            kv_k4v2 = true;
        } else if (std.mem.eql(u8, arg, "--kv-q8")) {
            kv_k4v2 = false;
        } else if (std.mem.eql(u8, arg, "--spec")) {
            _ = args.next();
        }
    }

    var eng = try engine_mod.Engine.init(alloc, model_dir, max_ctx, kv_k4v2, loop_passes);
    defer eng.deinit();
    if (lora_dir) |ld| _ = try eng.loadLora(ld);

    var tok = try loadTokenizer(alloc, model_dir);
    defer tok.deinit();

    http.installSignalHandlers();
    const srv_fd = try http.createListenSocket(.{ 127, 0, 0, 1 }, port, 16);
    defer _ = c_posix.close(srv_fd);
    std.debug.print("[lattice] OpenAI HTTP server listening on http://127.0.0.1:{d} (ctx={d}, kv={s})\n", .{
        port, max_ctx, if (kv_k4v2) "K4V2" else "Q8",
    });

    while (!http.isShuttingDown()) {
        const cfd = http.acceptClient(srv_fd, 500) orelse continue;
        defer _ = c_posix.close(cfd);
        const req = http.readHttpRequest(alloc, cfd) catch continue;
        defer alloc.free(req.raw);
        const hdr_end = req.hdr_end orelse continue;
        const header_block = req.raw[0..hdr_end];
        const body = req.raw[hdr_end..];
        const first_line_end = std.mem.indexOf(u8, header_block, "\r\n") orelse header_block.len;
        const req_line = header_block[0..first_line_end];
        var it = std.mem.splitScalar(u8, req_line, ' ');
        const method = it.next() orelse continue;
        const path = it.next() orelse continue;

        if (std.mem.eql(u8, method, "OPTIONS")) {
            http.sendOptionsCors(cfd, "*");
            continue;
        }
        if (std.mem.eql(u8, path, "/health")) {
            http.sendHttpJson(cfd, "200 OK", "{\"status\":\"ok\"}", "*");
            continue;
        }
        if (std.mem.eql(u8, path, "/v1/models")) {
            http.sendHttpJson(cfd, "200 OK", "{\"object\":\"list\",\"data\":[{\"id\":\"Inkling-2-Mini-VQ4D-u8\",\"object\":\"model\"}]}", "*");
            continue;
        }
        if (!std.mem.eql(u8, path, "/v1/chat/completions")) {
            http.sendHttpJson(cfd, "404 Not Found", "{\"error\":{\"message\":\"Not found\"}}", "*");
            continue;
        }

        var parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
            http.sendHttpJson(cfd, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}", "*");
            continue;
        };
        defer parsed.deinit();
        if (parsed.value != .object) continue;

        var max_tokens: u32 = 256;
        if (parsed.value.object.get("max_tokens")) |mt| {
            if (mt == .integer and mt.integer > 0) max_tokens = @intCast(mt.integer);
        }
        var temperature: f32 = 0.0;
        if (parsed.value.object.get("temperature")) |tv| {
            temperature = if (tv == .float) @floatCast(tv.float) else if (tv == .integer) @floatFromInt(tv.integer) else 0.0;
        }

        // Format prompt from last user message (or full conversation)
        var user_msg: []const u8 = "Hi";
        if (parsed.value.object.get("messages")) |msgs| {
            if (msgs == .array) {
                for (msgs.array.items) |m| {
                    if (m == .object) {
                        if (m.object.get("content")) |c| {
                            if (c == .string) user_msg = c.string;
                        }
                    }
                }
            }
        }

        const formatted = try tok_mod.Tokenizer.formatChatPrompt(alloc, user_msg, "0");
        defer alloc.free(formatted);
        const ids = try tok.encode(alloc, formatted);
        defer alloc.free(ids);

        eng.reset();
        var pos: u32 = 0;
        var next_tok: u32 = 0;
        while (pos < ids.len) {
            const end = @min(ids.len, pos + engine_mod.MAX_BATCH);
            next_tok = try eng.forwardBatch(ids[pos..end], pos, end == ids.len);
            pos = @intCast(end);
        }

        var raw_out: std.ArrayListUnmanaged(u8) = .empty;
        defer raw_out.deinit(alloc);
        var rng_state: u64 = @intFromFloat(@max(1.0, backend.ops.now_ms()));
        var samp_scratch: sampler_mod.Scratch = .{};
        defer samp_scratch.deinit(alloc);
        const samp_cfg = sampler_mod.SamplerConfig{ .temperature = temperature };

        var emitted: u32 = 0;
        while (emitted < max_tokens and pos < max_ctx) {
            if (temperature > 0.0) {
                next_tok = try samp_scratch.sample(alloc, eng.lastLogits(), &.{}, samp_cfg, &rng_state);
            }
            if (next_tok == tok_mod.EOS_TOKEN_ID or next_tok == tok_mod.END_MESSAGE_ID or next_tok == tok_mod.ENDOFTEXT_ID) break;
            const piece = try tok.decodeToken(alloc, next_tok);
            defer alloc.free(piece);
            try raw_out.appendSlice(alloc, piece);
            emitted += 1;
            if (emitted >= max_tokens) break;
            next_tok = try eng.forwardToken(next_tok, pos);
            pos += 1;
        }

        const split = splitThinking(raw_out.items);
        var resp: std.ArrayListUnmanaged(u8) = .empty;
        defer resp.deinit(alloc);
        try resp.appendSlice(alloc, "{\"id\":\"chatcmpl-lattice\",\"object\":\"chat.completion\",\"model\":\"Inkling-2-Mini-VQ4D-u8\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try http.appendJsonValue(alloc, &resp, .{ .string = split.content });
        try resp.appendSlice(alloc, ",\"reasoning_content\":");
        try http.appendJsonValue(alloc, &resp, .{ .string = split.thinking });
        try resp.appendSlice(alloc, "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":");
        var nb: [32]u8 = undefined;
        try resp.appendSlice(alloc, try std.fmt.bufPrint(&nb, "{d}", .{ids.len}));
        try resp.appendSlice(alloc, ",\"completion_tokens\":");
        try resp.appendSlice(alloc, try std.fmt.bufPrint(&nb, "{d}", .{emitted}));
        try resp.appendSlice(alloc, ",\"total_tokens\":");
        try resp.appendSlice(alloc, try std.fmt.bufPrint(&nb, "{d}", .{ids.len + emitted}));
        try resp.appendSlice(alloc, "}}");
        http.sendHttpJson(cfd, "200 OK", resp.items, "*");
    }
}

pub fn main(init: std.process.Init) !void {
    if (!is_windows) _ = c_posix.setenv("INKLING_VQ4D", "1", 0);
    const alloc = std.heap.c_allocator;
    var args_it = if (is_windows)
        try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc)
    else
        std.process.Args.Iterator.init(init.minimal.args);
    defer if (is_windows) args_it.deinit();
    _ = args_it.next();
    const sub = args_it.next() orelse {
        printUsage();
        return;
    };
    if (std.mem.eql(u8, sub, "run")) {
        return cmdRun(alloc, &args_it);
    } else if (std.mem.eql(u8, sub, "serve")) {
        if (is_windows) {
            std.debug.print("lattice serve is not yet supported on Windows; use 'lattice run'\n", .{});
            return error.UnsupportedOnWindows;
        }
        return cmdServe(alloc, &args_it);
    } else {
        printUsage();
        return error.InvalidArguments;
    }
}
