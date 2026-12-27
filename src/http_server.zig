//! Unified OpenAI + Anthropic HTTP/SSE Server Runtime (`src/http_server.zig`).
//!
//! Consolidates shared POSIX TCP/poll socket management, HTTP request parsing,
//! bearer auth, CORS, JSON escaping, UTF-8 / multi-token stop-sequence holdback,
//! `<think>...</think>` reasoning splitter, OpenAI/Anthropic SSE & JSON response
//! formatters, and a comptime-generic Continuous Batching + Cross-Slot KV Prefix
//! Cache scheduler (with optional `KvFlash` session generation lifecycle).

const std = @import("std");
const sampler_mod = @import("sampler.zig");
const tok_mod = @import("tokenizer.zig");
const backend = @import("backend/backend.zig");

pub const SIGINT: c_int = 2;
pub const SIGTERM: c_int = 15;
pub const SIGPIPE: c_int = 13;
pub const SIG_IGN: usize = 1;

const linux = @import("builtin").os.tag == .linux;
pub const AF_INET: c_int = 2;
pub const SOCK_STREAM: c_int = 1;
pub const IPPROTO_TCP: c_int = 6;
pub const TCP_NODELAY: c_int = 1;
pub const SOL_SOCKET: c_int = if (linux) 1 else 0xffff;
pub const SO_REUSEADDR: c_int = if (linux) 2 else 0x0004;
pub const SO_SNDTIMEO: c_int = if (linux) 21 else 0x1005;
pub const SO_RCVTIMEO: c_int = if (linux) 20 else 0x1006;
pub const POLLIN: i16 = 0x0001;
pub const POLLERR: i16 = 0x0008;
pub const POLLHUP: i16 = 0x0010;
pub const POLLNVAL: i16 = 0x0020;
const MSG_PEEK: c_int = 0x2;
const MSG_DONTWAIT: c_int = if (linux) 64 else 0x80;

pub const PollFd = extern struct {
    fd: c_int,
    events: i16,
    revents: i16,
};

pub const TimeVal = if (linux) extern struct {
    tv_sec: i64,
    tv_usec: i64,
} else extern struct {
    tv_sec: i64,
    tv_usec: i32,
    _pad: i32 = 0,
};

pub const SockAddrIn = if (linux) extern struct {
    sin_family: u16 = AF_INET,
    sin_port: u16,
    sin_addr: [4]u8,
    sin_zero: [8]u8 = @splat(0),
} else extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = @intCast(AF_INET),
    sin_port: u16,
    sin_addr: [4]u8,
    sin_zero: [8]u8 = @splat(0),
};

pub extern "c" fn close(fd: c_int) c_int;
pub extern "c" fn read(fd: c_int, buf: *anyopaque, count: usize) isize;
pub extern "c" fn recv(fd: c_int, buf: [*]u8, count: usize, flags: c_int) isize;
pub extern "c" fn write(fd: c_int, buf: *const anyopaque, count: usize) isize;
pub extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
pub extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
pub extern "c" fn bind(fd: c_int, addr: *const anyopaque, addrlen: u32) c_int;
pub extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
pub extern "c" fn accept(fd: c_int, addr: ?*anyopaque, addrlen: ?*u32) c_int;
pub extern "c" fn poll(fds: [*]PollFd, nfds: if (linux) usize else u32, timeout: c_int) c_int;
pub extern "c" fn signal(sig: c_int, handler: usize) usize;

pub var g_shutdown: std.atomic.Value(bool) = .init(false);

pub fn handleShutdown(_: c_int) callconv(.c) void {
    g_shutdown.store(true, .release);
}

pub fn installSignalHandlers() void {
    g_shutdown.store(false, .release);
    _ = signal(SIGPIPE, SIG_IGN);
    _ = signal(SIGINT, @intFromPtr(&handleShutdown));
    _ = signal(SIGTERM, @intFromPtr(&handleShutdown));
}

pub inline fn isShuttingDown() bool {
    return g_shutdown.load(.acquire);
}

pub fn parseIpv4(s: []const u8) ?[4]u8 {
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, s, '.');
    for (0..4) |i| {
        const part = it.next() orelse return null;
        out[i] = std.fmt.parseInt(u8, part, 10) catch return null;
    }
    if (it.next() != null) return null;
    return out;
}

pub fn createListenSocket(host: [4]u8, port: u16, backlog: c_int) !c_int {
    const srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) return error.SocketFailed;
    errdefer _ = close(srv_fd);
    const one: c_int = 1;
    _ = setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, @sizeOf(c_int));
    const acc_tv = TimeVal{ .tv_sec = 1, .tv_usec = 0 };
    _ = setsockopt(srv_fd, SOL_SOCKET, SO_RCVTIMEO, &acc_tv, @sizeOf(TimeVal));

    const addr = SockAddrIn{
        .sin_port = std.mem.nativeToBig(u16, port),
        .sin_addr = host,
    };
    if (bind(srv_fd, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
    if (listen(srv_fd, backlog) < 0) return error.ListenFailed;
    return srv_fd;
}

pub fn acceptClient(srv_fd: c_int, timeout_ms: c_int) ?c_int {
    var pfd = [1]PollFd{.{ .fd = srv_fd, .events = POLLIN, .revents = 0 }};
    if (poll(&pfd, 1, timeout_ms) <= 0) return null;
    const cfd = accept(srv_fd, null, null);
    if (cfd < 0) return null;
    var nodelay: c_int = 1;
    _ = setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, @sizeOf(c_int));
    const rcv_tv = TimeVal{ .tv_sec = 15, .tv_usec = 0 };
    const snd_tv = TimeVal{ .tv_sec = 30, .tv_usec = 0 };
    _ = setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, @sizeOf(TimeVal));
    _ = setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, @sizeOf(TimeVal));
    return cfd;
}

pub fn writeAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

pub const HttpRequest = struct {
    raw: []u8,
    hdr_end: ?usize,
};

pub fn isClientDisconnected(fd: c_int) bool {
    var pfd = [1]PollFd{.{ .fd = fd, .events = POLLIN, .revents = 0 }};
    const rc = poll(&pfd, 1, 0);
    if (rc < 0) return true;
    if ((pfd[0].revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) return true;
    if ((pfd[0].revents & POLLIN) != 0) {
        var b: [1]u8 = undefined;
        const n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub fn decodeChunkedBody(alloc: std.mem.Allocator, raw: []const u8) !?[]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);

    var pos: usize = 0;
    while (true) {
        const line_end_rel = std.mem.indexOf(u8, raw[pos..], "\r\n") orelse {
            out.deinit(alloc);
            return null;
        };
        const size_line = raw[pos .. pos + line_end_rel];
        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
        const hex_str = std.mem.trim(u8, size_line[0..semi], " \t");
        if (hex_str.len == 0) return error.InvalidChunkedEncoding;
        const chunk_sz = std.fmt.parseInt(usize, hex_str, 16) catch return error.InvalidChunkedEncoding;
        pos += line_end_rel + 2;

        if (chunk_sz == 0) {
            // Check for terminating CRLF (no trailers) or CRLFCRLF (end of trailers).
            if (pos + 2 <= raw.len and std.mem.eql(u8, raw[pos .. pos + 2], "\r\n")) {
                return try out.toOwnedSlice(alloc);
            }
            if (std.mem.indexOf(u8, raw[pos..], "\r\n\r\n") != null) {
                return try out.toOwnedSlice(alloc);
            }
            out.deinit(alloc);
            return null;
        }
        if (pos + chunk_sz + 2 > raw.len) {
            out.deinit(alloc);
            return null;
        }
        try out.appendSlice(alloc, raw[pos .. pos + chunk_sz]);
        pos += chunk_sz;
        if (!std.mem.eql(u8, raw[pos .. pos + 2], "\r\n")) return error.InvalidChunkedEncoding;
        pos += 2;
    }
}

pub fn readHttpRequest(alloc: std.mem.Allocator, fd: c_int) !HttpRequest {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(alloc);
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var hdr_sep_idx: ?usize = null;
    var content_len: usize = 0;
    var is_chunked: bool = false;

    while (buf.items.len < 16 * 1024 * 1024) {
        if (header_end) |he| {
            if (is_chunked) {
                if (try decodeChunkedBody(alloc, buf.items[he..])) |decoded| {
                    defer alloc.free(decoded);
                    buf.items.len = he;
                    try buf.appendSlice(alloc, decoded);
                    break;
                }
            } else if (buf.items.len >= he + content_len) {
                break;
            }
        }
        const n = read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        const prev_len = buf.items.len;
        try buf.appendSlice(alloc, tmp[0..@intCast(n)]);
        if (header_end == null) {
            const scan_from: usize = if (prev_len >= 3) prev_len - 3 else 0;
            if (std.mem.indexOf(u8, buf.items[scan_from..], "\r\n\r\n")) |rel| {
                const idx = scan_from + rel;
                hdr_sep_idx = idx;
                header_end = idx + 4;
                var lines = std.mem.splitSequence(u8, buf.items[0..idx], "\r\n");
                while (lines.next()) |line| {
                    if (line.len > 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
                        const v = std.mem.trim(u8, line[15..], " \t");
                        content_len = std.fmt.parseInt(usize, v, 10) catch 0;
                    } else if (line.len > 18 and std.ascii.eqlIgnoreCase(line[0..18], "transfer-encoding:")) {
                        if (containsIgnoreCase(line[18..], "chunked")) {
                            is_chunked = true;
                        }
                    }
                }
            }
        }
        if (header_end) |he| {
            if (is_chunked) {
                if (try decodeChunkedBody(alloc, buf.items[he..])) |decoded| {
                    defer alloc.free(decoded);
                    buf.items.len = he;
                    try buf.appendSlice(alloc, decoded);
                    break;
                }
            } else if (buf.items.len >= he + content_len) {
                break;
            }
        }
    }
    return .{ .raw = try buf.toOwnedSlice(alloc), .hdr_end = hdr_sep_idx };
}

pub fn checkBearerAuth(headers: []const u8, expected_key: ?[]const u8) bool {
    const key = expected_key orelse return true;
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    while (lines.next()) |line| {
        if (line.len > 14 and std.ascii.eqlIgnoreCase(line[0..14], "authorization:")) {
            const v = std.mem.trim(u8, line[14..], " \t");
            if (v.len > 7 and std.ascii.eqlIgnoreCase(v[0..7], "bearer ")) {
                const tok = std.mem.trim(u8, v[7..], " \t");
                return std.mem.eql(u8, tok, key);
            }
        } else if (line.len > 10 and std.ascii.eqlIgnoreCase(line[0..10], "x-api-key:")) {
            const tok = std.mem.trim(u8, line[10..], " \t");
            return std.mem.eql(u8, tok, key);
        }
    }
    return false;
}

pub fn sendOptionsCors(fd: c_int, cors_origin: ?[]const u8) void {
    const orig = cors_origin orelse "*";
    var hdr: [512]u8 = undefined;
    const h = std.fmt.bufPrint(
        &hdr,
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: {s}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        .{orig},
    ) catch return;
    writeAll(fd, h) catch {};
}

pub fn sendHttpJson(fd: c_int, status: []const u8, body: []const u8, cors_origin: ?[]const u8) void {
    sendHttpJsonChecked(fd, status, body, cors_origin) catch {};
}

pub fn sendHttpJsonChecked(fd: c_int, status: []const u8, body: []const u8, cors_origin: ?[]const u8) !void {
    var hdr: [512]u8 = undefined;
    const h = if (cors_origin) |orig|
        try std.fmt.bufPrint(
            &hdr,
            "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: {s}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, orig, body.len },
        )
    else
        try std.fmt.bufPrint(
            &hdr,
            "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, body.len },
        );
    try writeAll(fd, h);
    try writeAll(fd, body);
}

pub fn formatOpenAiErrorJson(
    alloc: std.mem.Allocator,
    err_type: []const u8,
    code: []const u8,
    message: []const u8,
) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, "{\"error\":{\"message\":\"");
    try writeJsonEscaped(alloc, &out, message);
    try out.appendSlice(alloc, "\",\"type\":\"");
    try writeJsonEscaped(alloc, &out, err_type);
    try out.appendSlice(alloc, "\",\"param\":null,\"code\":\"");
    try writeJsonEscaped(alloc, &out, code);
    try out.appendSlice(alloc, "\"}}");
    return out.toOwnedSlice(alloc);
}

pub fn sendOpenAiError(
    alloc: std.mem.Allocator,
    fd: c_int,
    status: []const u8,
    err_type: []const u8,
    code: []const u8,
    message: []const u8,
    cors_origin: ?[]const u8,
) void {
    const body = formatOpenAiErrorJson(alloc, err_type, code, message) catch {
        sendHttpJson(fd, status, "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\",\"param\":null,\"code\":\"internal_error\"}}", cors_origin);
        return;
    };
    defer alloc.free(body);
    sendHttpJson(fd, status, body, cors_origin);
}

pub fn sendSseHeaders(fd: c_int, cors_origin: ?[]const u8) !void {
    if (cors_origin) |orig| {
        var hdr: [512]u8 = undefined;
        const h = try std.fmt.bufPrint(
            &hdr,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: {s}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
            .{orig},
        );
        try writeAll(fd, h);
    } else {
        try writeAll(
            fd,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        );
    }
}

pub fn writeJsonEscaped(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var ub: [6]u8 = undefined;
                const esc = try std.fmt.bufPrint(&ub, "\\u{x:0>4}", .{c});
                try out.appendSlice(alloc, esc);
            },
            else => try out.append(alloc, c),
        }
    }
}

pub fn appendJsonValue(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(alloc, "null"),
        .bool => |b| try out.appendSlice(alloc, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            try out.appendSlice(alloc, try std.fmt.bufPrint(&buf, "{d}", .{i}));
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(alloc, try std.fmt.bufPrint(&buf, "{d}", .{f}));
        },
        .number_string => |ns| try out.appendSlice(alloc, ns),
        .string => |s| {
            try out.append(alloc, '"');
            try writeJsonEscaped(alloc, out, s);
            try out.append(alloc, '"');
        },
        .array => |arr| {
            try out.append(alloc, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(alloc, ',');
                try appendJsonValue(alloc, out, item);
            }
            try out.append(alloc, ']');
        },
        .object => |obj| {
            try out.append(alloc, '{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |e| {
                if (!first) try out.append(alloc, ',');
                first = false;
                try out.append(alloc, '"');
                try writeJsonEscaped(alloc, out, e.key_ptr.*);
                try out.appendSlice(alloc, "\":");
                try appendJsonValue(alloc, out, e.value_ptr.*);
            }
            try out.append(alloc, '}');
        },
    }
}

pub fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, def: f32) f32 {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => def,
    };
}

pub fn appendMessageContentText(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), val: std.json.Value) !void {
    switch (val) {
        .string => |s| try out.appendSlice(alloc, s),
        .array => |arr| {
            for (arr.items) |part| {
                if (part == .object) {
                    if (part.object.get("type")) |tv| {
                        if (tv == .string and std.mem.eql(u8, tv.string, "text")) {
                            if (part.object.get("text")) |tx| {
                                if (tx == .string) try out.appendSlice(alloc, tx.string);
                            }
                        }
                    }
                }
            }
        },
        else => {},
    }
}

pub fn formatChatML(
    alloc: std.mem.Allocator,
    messages: []const std.json.Value,
    think_enabled: bool,
    empty_think_suffix: []const u8,
) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);

    for (messages) |msg| {
        if (msg != .object) continue;
        const role = if (msg.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        try out.appendSlice(alloc, "<|im_start|>");
        try out.appendSlice(alloc, role);
        try out.append(alloc, '\n');
        if (msg.object.get("content")) |cv| {
            try appendMessageContentText(alloc, &out, cv);
        }
        try out.appendSlice(alloc, "<|im_end|>\n");
    }
    try out.appendSlice(alloc, "<|im_start|>assistant\n");
    if (think_enabled) {
        try out.appendSlice(alloc, "<think>\n");
    } else {
        try out.appendSlice(alloc, empty_think_suffix);
    }
    return out.toOwnedSlice(alloc);
}

pub const StopMatchResult = struct {
    hit: bool = false,
    safe_end: usize = 0,
};

pub fn evalStopHoldback(buf: []const u8, sent_len: usize, stops: []const []const u8) StopMatchResult {
    if (stops.len == 0) return .{ .hit = false, .safe_end = buf.len };
    const tail = buf[sent_len..];

    var best_match: ?usize = null;
    for (stops) |st| {
        if (st.len == 0 or tail.len < st.len) continue;
        if (std.mem.indexOf(u8, tail, st)) |rel| {
            if (best_match == null or rel < best_match.?) best_match = rel;
        }
    }
    if (best_match) |rel| return .{ .hit = true, .safe_end = sent_len + rel };

    var hold: usize = 0;
    for (stops) |st| {
        if (st.len <= 1) continue;
        const max_p = @min(tail.len, st.len - 1);
        var p: usize = max_p;
        while (p > hold) : (p -= 1) {
            if (std.mem.eql(u8, tail[tail.len - p ..], st[0..p])) {
                hold = p;
                break;
            }
        }
    }
    return .{ .hit = false, .safe_end = buf.len - hold };
}

pub fn utf8SafeEnd(s: []const u8) usize {
    if (s.len == 0) return 0;
    var i: usize = s.len - 1;
    var back: usize = 0;
    while (back < 3 and i > 0 and (s[i] & 0xC0) == 0x80) {
        i -= 1;
        back += 1;
    }
    const b = s[i];
    const expected: usize = if (b < 0x80)
        1
    else if ((b & 0xE0) == 0xC0)
        2
    else if ((b & 0xF0) == 0xE0)
        3
    else if ((b & 0xF8) == 0xF0)
        4
    else
        return s.len;
    const avail = s.len - i;
    return if (avail < expected) i else s.len;
}

pub fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

pub const THINK_CLOSE = "</think>";
pub const TOOL_CALL_OPEN = "<tool_call>";

pub const ThinkState = enum {
    thinking,
    after_close_nl,
    content,
};

pub const ThinkSplitter = struct {
    alloc: std.mem.Allocator,
    state: ThinkState,
    raw_reasoning: std.ArrayListUnmanaged(u8) = .empty,
    reasoning_sent: usize = 0,
    content_buf: std.ArrayListUnmanaged(u8) = .empty,
    content_sent: usize = 0,
    tool_call_mode: bool = false,
    in_tool_call: bool = false,

    pub fn init(alloc: std.mem.Allocator, think_enabled: bool) ThinkSplitter {
        return .{
            .alloc = alloc,
            .state = if (think_enabled) .thinking else .content,
        };
    }

    pub fn deinit(self: *ThinkSplitter) void {
        self.raw_reasoning.deinit(self.alloc);
        self.content_buf.deinit(self.alloc);
    }

    pub fn reasoningSlice(self: *const ThinkSplitter) []const u8 {
        return self.raw_reasoning.items;
    }

    pub fn contentSlice(self: *const ThinkSplitter) []const u8 {
        return self.content_buf.items;
    }

    fn appendContent(
        self: *ThinkSplitter,
        bytes: []const u8,
        stops: []const []const u8,
        stream_mode: bool,
        sink: anytype,
    ) !bool {
        if (bytes.len == 0) return false;
        try self.content_buf.appendSlice(self.alloc, bytes);
        if (self.tool_call_mode) {
            if (self.in_tool_call) {
                const sr = evalStopHoldback(self.content_buf.items, self.content_sent, stops);
                if (sr.hit) {
                    self.content_buf.items.len = sr.safe_end;
                    return true;
                }
                return false;
            }
            const tail = self.content_buf.items[self.content_sent..];
            if (std.mem.indexOf(u8, tail, TOOL_CALL_OPEN)) |rel| {
                const tc_pos = self.content_sent + rel;
                const sr = evalStopHoldback(self.content_buf.items[0..tc_pos], self.content_sent, stops);
                if (sr.hit) {
                    if (sr.safe_end > self.content_sent and stream_mode) {
                        try sink.emit(false, self.content_buf.items[self.content_sent..sr.safe_end]);
                    }
                    self.content_sent = sr.safe_end;
                    self.content_buf.items.len = sr.safe_end;
                    return true;
                }
                if (tc_pos > self.content_sent and stream_mode) {
                    try sink.emit(false, self.content_buf.items[self.content_sent..tc_pos]);
                }
                self.content_sent = tc_pos;
                self.in_tool_call = true;
                return false;
            }
            const sr = evalStopHoldback(self.content_buf.items, self.content_sent, stops);
            if (sr.hit) {
                if (sr.safe_end > self.content_sent) {
                    if (stream_mode) try sink.emit(false, self.content_buf.items[self.content_sent..sr.safe_end]);
                    self.content_sent = sr.safe_end;
                }
                self.content_buf.items.len = sr.safe_end;
                return true;
            }
            var tc_hold: usize = 0;
            const max_p = @min(tail.len, TOOL_CALL_OPEN.len - 1);
            var p: usize = max_p;
            while (p > 0) : (p -= 1) {
                if (std.mem.eql(u8, tail[tail.len - p ..], TOOL_CALL_OPEN[0..p])) {
                    tc_hold = p;
                    break;
                }
            }
            const safe_end = @min(sr.safe_end, self.content_buf.items.len - tc_hold);
            if (stream_mode and safe_end > self.content_sent) {
                const flush_end = self.content_sent + utf8SafeEnd(self.content_buf.items[self.content_sent..safe_end]);
                if (flush_end > self.content_sent) {
                    try sink.emit(false, self.content_buf.items[self.content_sent..flush_end]);
                    self.content_sent = flush_end;
                }
            }
            return false;
        }
        const sr = evalStopHoldback(self.content_buf.items, self.content_sent, stops);
        if (sr.hit) {
            if (sr.safe_end > self.content_sent) {
                if (stream_mode) try sink.emit(false, self.content_buf.items[self.content_sent..sr.safe_end]);
                self.content_sent = sr.safe_end;
            }
            self.content_buf.items.len = sr.safe_end;
            return true;
        }
        if (stream_mode) {
            const flush_end = self.content_sent + utf8SafeEnd(self.content_buf.items[self.content_sent..sr.safe_end]);
            if (flush_end > self.content_sent) {
                try sink.emit(false, self.content_buf.items[self.content_sent..flush_end]);
                self.content_sent = flush_end;
            }
        }
        return false;
    }

    pub fn feed(
        self: *ThinkSplitter,
        piece: []const u8,
        stops: []const []const u8,
        stream_mode: bool,
        sink: anytype,
    ) !bool {
        switch (self.state) {
            .thinking => {
                const start_len = self.raw_reasoning.items.len;
                try self.raw_reasoning.appendSlice(self.alloc, piece);
                const tail = self.raw_reasoning.items[self.reasoning_sent..];
                if (std.mem.indexOf(u8, tail, THINK_CLOSE)) |rel| {
                    const close_pos = self.reasoning_sent + rel;
                    if (close_pos > self.reasoning_sent and stream_mode) {
                        try sink.emit(true, self.raw_reasoning.items[self.reasoning_sent..close_pos]);
                    }
                    const after_close = close_pos + THINK_CLOSE.len;
                    const rest = try self.alloc.dupe(u8, self.raw_reasoning.items[after_close..]);
                    defer self.alloc.free(rest);
                    self.raw_reasoning.items.len = close_pos;
                    self.reasoning_sent = close_pos;
                    self.state = .after_close_nl;
                    return try self.feed(rest, stops, stream_mode, sink);
                }
                const hold: usize = if (tail.len >= THINK_CLOSE.len - 1) THINK_CLOSE.len - 1 else tail.len;
                const cand_end = self.raw_reasoning.items.len - hold;
                if (cand_end > self.reasoning_sent) {
                    const safe_end = self.reasoning_sent + utf8SafeEnd(self.raw_reasoning.items[self.reasoning_sent..cand_end]);
                    if (safe_end > self.reasoning_sent and stream_mode) {
                        try sink.emit(true, self.raw_reasoning.items[self.reasoning_sent..safe_end]);
                        self.reasoning_sent = safe_end;
                    }
                }
                _ = start_len;
                return false;
            },
            .after_close_nl => {
                var i: usize = 0;
                while (i < piece.len and piece[i] == '\n') : (i += 1) {}
                if (i == piece.len) return false;
                self.state = .content;
                return try self.appendContent(piece[i..], stops, stream_mode, sink);
            },
            .content => return try self.appendContent(piece, stops, stream_mode, sink),
        }
    }

    pub fn flush(self: *ThinkSplitter, stops: []const []const u8, stream_mode: bool, sink: anytype) !void {
        switch (self.state) {
            .thinking => {
                if (self.raw_reasoning.items.len > self.reasoning_sent and stream_mode) {
                    try sink.emit(true, self.raw_reasoning.items[self.reasoning_sent..]);
                    self.reasoning_sent = self.raw_reasoning.items.len;
                }
            },
            .after_close_nl => {},
            .content => {
                if (self.in_tool_call) return;
                if (self.content_buf.items.len > self.content_sent) {
                    const sr = evalStopHoldback(self.content_buf.items, self.content_sent, stops);
                    if (sr.safe_end > self.content_sent and stream_mode) {
                        try sink.emit(false, self.content_buf.items[self.content_sent..sr.safe_end]);
                    }
                    if (sr.hit) {
                        self.content_buf.items.len = sr.safe_end;
                    }
                    self.content_sent = self.content_buf.items.len;
                }
            },
        }
    }
};

pub fn sendSseDelta(alloc: std.mem.Allocator, fd: c_int, req_id: u64, model_name: []const u8, field: []const u8, text: []const u8) !void {
    if (text.len == 0) return;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(alloc);
    var pfx: [192]u8 = undefined;
    try buf.appendSlice(alloc, try std.fmt.bufPrint(
        &pfx,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":\"",
        .{ req_id, model_name, field },
    ));
    try writeJsonEscaped(alloc, &buf, text);
    try buf.appendSlice(alloc, "\"},\"finish_reason\":null}]}\n\n");
    try writeAll(fd, buf.items);
}

pub fn sendOpenAiSseDelta(
    alloc: std.mem.Allocator,
    fd: c_int,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    is_reasoning: bool,
    text: []const u8,
) !void {
    if (text.len == 0) return;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(alloc);
    var pfx: [256]u8 = undefined;
    if (is_chat) {
        const field = if (is_reasoning) "reasoning_content" else "content";
        try buf.appendSlice(alloc, try std.fmt.bufPrint(
            &pfx,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":\"",
            .{ req_id, model_name, field },
        ));
        try writeJsonEscaped(alloc, &buf, text);
        try buf.appendSlice(alloc, "\"},\"finish_reason\":null}]}\n\n");
    } else {
        try buf.appendSlice(alloc, try std.fmt.bufPrint(
            &pfx,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"",
            .{ req_id, model_name },
        ));
        try writeJsonEscaped(alloc, &buf, text);
        try buf.appendSlice(alloc, "\",\"finish_reason\":null}]}\n\n");
    }
    try writeAll(fd, buf.items);
}

pub fn sendOpenAiSseDone(
    fd: c_int,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
) !void {
    return sendOpenAiSseDoneEx(fd, is_chat, req_id, model_name, finish_reason, prompt_toks, gen_toks, 0);
}

pub fn formatOpenAiSseDoneEx(
    buf: []u8,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cached_toks: usize,
) ![]const u8 {
    return if (is_chat)
        try std.fmt.bufPrint(
            buf,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, model_name, finish_reason, prompt_toks, gen_toks, prompt_toks + gen_toks, cached_toks },
        )
    else
        try std.fmt.bufPrint(
            buf,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, model_name, finish_reason, prompt_toks, gen_toks, prompt_toks + gen_toks, cached_toks },
        );
}

pub fn sendOpenAiSseDoneEx(
    fd: c_int,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cached_toks: usize,
) !void {
    var done_buf: [640]u8 = undefined;
    const msg = try formatOpenAiSseDoneEx(&done_buf, is_chat, req_id, model_name, finish_reason, prompt_toks, gen_toks, cached_toks);
    try writeAll(fd, msg);
}

pub fn sendOpenAiChatJson(
    alloc: std.mem.Allocator,
    fd: c_int,
    req_id: u64,
    model_name: []const u8,
    content: []const u8,
    reasoning: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cors_origin: ?[]const u8,
) void {
    sendOpenAiChatJsonEx(alloc, fd, req_id, model_name, content, reasoning, finish_reason, prompt_toks, gen_toks, 0, cors_origin);
}

pub fn sendOpenAiChatJsonEx(
    alloc: std.mem.Allocator,
    fd: c_int,
    req_id: u64,
    model_name: []const u8,
    content: []const u8,
    reasoning: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cached_toks: usize,
    cors_origin: ?[]const u8,
) void {
    sendOpenAiChatJsonExChecked(alloc, fd, req_id, model_name, content, reasoning, finish_reason, prompt_toks, gen_toks, cached_toks, cors_origin) catch {};
}

pub fn sendOpenAiChatJsonExChecked(
    alloc: std.mem.Allocator,
    fd: c_int,
    req_id: u64,
    model_name: []const u8,
    content: []const u8,
    reasoning: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cached_toks: usize,
    cors_origin: ?[]const u8,
) !void {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);
    var pfx: [256]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(
        &pfx,
        "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"",
        .{ req_id, model_name },
    ));
    try writeJsonEscaped(alloc, &out, content);
    try out.appendSlice(alloc, "\"");
    if (reasoning.len > 0) {
        try out.appendSlice(alloc, ",\"reasoning_content\":\"");
        try writeJsonEscaped(alloc, &out, reasoning);
        try out.appendSlice(alloc, "\"");
    }
    var sfx: [320]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(
        &sfx,
        "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
        .{ finish_reason, prompt_toks, gen_toks, prompt_toks + gen_toks, cached_toks },
    ));
    try sendHttpJsonChecked(fd, "200 OK", out.items, cors_origin);
}

pub const OpenAiToolCall = struct {
    name: []const u8,
    arguments: []const u8,
};

pub fn formatOpenAiSseToolCall(
    alloc: std.mem.Allocator,
    buf: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    model_name: []const u8,
    idx: usize,
    tc: OpenAiToolCall,
) !void {
    var pfx: [320]u8 = undefined;
    try buf.appendSlice(alloc, try std.fmt.bufPrint(
        &pfx,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"",
        .{ req_id, model_name, idx, req_id, idx },
    ));
    try writeJsonEscaped(alloc, buf, tc.name);
    try buf.appendSlice(alloc, "\",\"arguments\":\"");
    try writeJsonEscaped(alloc, buf, tc.arguments);
    try buf.appendSlice(alloc, "\"}}]},\"finish_reason\":null}]}\n\n");
}

pub fn sendOpenAiSseToolCalls(
    alloc: std.mem.Allocator,
    fd: c_int,
    req_id: u64,
    model_name: []const u8,
    calls: []const OpenAiToolCall,
) !void {
    for (calls, 0..) |tc, idx| {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(alloc);
        try formatOpenAiSseToolCall(alloc, &buf, req_id, model_name, idx, tc);
        try writeAll(fd, buf.items);
    }
}

pub fn sendOpenAiChatJsonWithTools(
    alloc: std.mem.Allocator,
    fd: c_int,
    req_id: u64,
    model_name: []const u8,
    content: []const u8,
    reasoning: []const u8,
    calls: []const OpenAiToolCall,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cached_toks: usize,
    cors_origin: ?[]const u8,
) void {
    if (calls.len == 0) {
        sendOpenAiChatJsonEx(alloc, fd, req_id, model_name, content, reasoning, finish_reason, prompt_toks, gen_toks, cached_toks, cors_origin);
        return;
    }
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);
    var pfx: [256]u8 = undefined;
    out.appendSlice(alloc, std.fmt.bufPrint(
        &pfx,
        "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
        .{ req_id, model_name },
    ) catch return) catch return;
    if (content.len == 0) {
        out.appendSlice(alloc, "null") catch return;
    } else {
        out.append(alloc, '"') catch return;
        writeJsonEscaped(alloc, &out, content) catch return;
        out.append(alloc, '"') catch return;
    }
    if (reasoning.len > 0) {
        out.appendSlice(alloc, ",\"reasoning_content\":\"") catch return;
        writeJsonEscaped(alloc, &out, reasoning) catch return;
        out.append(alloc, '"') catch return;
    }
    out.appendSlice(alloc, ",\"tool_calls\":[") catch return;
    for (calls, 0..) |tc, idx| {
        if (idx > 0) out.append(alloc, ',') catch return;
        var cp: [160]u8 = undefined;
        out.appendSlice(alloc, std.fmt.bufPrint(
            &cp,
            "{{\"id\":\"call_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"",
            .{ req_id, idx },
        ) catch return) catch return;
        writeJsonEscaped(alloc, &out, tc.name) catch return;
        out.appendSlice(alloc, "\",\"arguments\":\"") catch return;
        writeJsonEscaped(alloc, &out, tc.arguments) catch return;
        out.appendSlice(alloc, "\"}}") catch return;
    }
    var sfx: [320]u8 = undefined;
    out.appendSlice(alloc, std.fmt.bufPrint(
        &sfx,
        "]}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
        .{ finish_reason, prompt_toks, gen_toks, prompt_toks + gen_toks, cached_toks },
    ) catch return) catch return;
    sendHttpJson(fd, "200 OK", out.items, cors_origin);
}

pub fn sendOpenAiTextJson(
    alloc: std.mem.Allocator,
    fd: c_int,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    finish_reason: []const u8,
    prompt_toks: usize,
    gen_toks: usize,
    cors_origin: ?[]const u8,
) void {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);
    var pfx: [256]u8 = undefined;
    out.appendSlice(alloc, std.fmt.bufPrint(
        &pfx,
        "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"",
        .{ req_id, model_name },
    ) catch return) catch return;
    writeJsonEscaped(alloc, &out, text) catch return;
    var sfx: [256]u8 = undefined;
    out.appendSlice(alloc, std.fmt.bufPrint(
        &sfx,
        "\",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
        .{ finish_reason, prompt_toks, gen_toks, prompt_toks + gen_toks },
    ) catch return) catch return;
    sendHttpJson(fd, "200 OK", out.items, cors_origin);
}

pub fn sendAnthropicSseDelta(alloc: std.mem.Allocator, fd: c_int, blk_idx: u32, is_thinking: bool, text: []const u8) !void {
    if (text.len == 0) return;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(alloc);
    var pfx: [192]u8 = undefined;
    const dtype = if (is_thinking) "thinking_delta" else "text_delta";
    const field = if (is_thinking) "thinking" else "text";
    try buf.appendSlice(alloc, try std.fmt.bufPrint(
        &pfx,
        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"{s}\",\"{s}\":\"",
        .{ blk_idx, dtype, field },
    ));
    try writeJsonEscaped(alloc, &buf, text);
    try buf.appendSlice(alloc, "\"}}\n\n");
    try writeAll(fd, buf.items);
}

pub fn formatAnthropicToolUseSse(
    alloc: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    blk_idx: u32,
    req_id: u64,
    tc_name: []const u8,
    tc_args_json: []const u8,
) !void {
    var pb: [256]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(
        &pb,
        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}_0\",\"name\":\"",
        .{ blk_idx, req_id },
    ));
    try writeJsonEscaped(alloc, out, tc_name);
    try out.appendSlice(alloc, "\",\"input\":{}}}\n\n");

    var db: [192]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(
        &db,
        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"",
        .{blk_idx},
    ));
    try writeJsonEscaped(alloc, out, if (tc_args_json.len > 0) tc_args_json else "{}");
    try out.appendSlice(alloc, "\"}}\n\n");

    var sb: [96]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(
        &sb,
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
        .{blk_idx},
    ));
}

pub fn formatOpenAiToolCallSse(
    alloc: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    model_name: []const u8,
    tc_name: []const u8,
    tc_args_json: []const u8,
) !void {
    var pfx: [256]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(
        &pfx,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_{d}_0\",\"type\":\"function\",\"function\":{{\"name\":\"",
        .{ req_id, model_name, req_id },
    ));
    try writeJsonEscaped(alloc, out, tc_name);
    try out.appendSlice(alloc, "\",\"arguments\":\"");
    try writeJsonEscaped(alloc, out, if (tc_args_json.len > 0) tc_args_json else "{}");
    try out.appendSlice(alloc, "\"}}]},\"finish_reason\":null}]}\n\n");
}

pub const SseSink = struct {
    alloc: std.mem.Allocator,
    fd: c_int,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    aborted: *bool,

    pub fn emit(self: SseSink, is_reasoning: bool, text: []const u8) !void {
        if (self.aborted.*) return;
        sendOpenAiSseDelta(self.alloc, self.fd, self.is_chat, self.req_id, self.model_name, is_reasoning, text) catch {
            self.aborted.* = true;
        };
    }
};

pub const BatchServerConfig = struct {
    max_slots: usize,
    max_ctx: u32,
    prefill_batch: u32,
    model_name: []const u8,
    def_temp: f32,
    def_top_p: f32,
    def_min_p: f32,
    def_pres_pen: f32,
    def_rep_pen: f32,
    def_max_tokens: usize,
    no_think: bool,
    empty_think_suffix: []const u8 = "<think>\n\n</think>\n\n",
};

/// Generic Continuous Batching + Cross-Slot KV Prefix Cache server loop.
/// `Adapter` must provide:
///   - `maxActiveSlots(self) u32`
///   - `resetSlot(self, slot: u32) void`
///   - `copySlotKvPrefix(self, dst_slot: u32, src_slot: u32, n_tokens: u32) void`
///   - `prefillSlotChunk(self, slot: u32, toks: []const u32, compute_logits: bool) !u32`
///   - `decodeSlots(self, slot_ids: []const u32, toks: []const u32) !void`
///   - `argmaxSlot(self, batch_idx: usize) u32`
///   - `logitsSlot(self, batch_idx: usize) []const f32`
///   - `slotPos(self, slot: u32) u32`
///   - `maxBatchPrefill(self) u32`
///   - `encode(self, alloc, text) ![]u32`
///   - `decodeToken(self, alloc, tid: u32) ![]const u8`
///   - `isStopToken(self, tid: u32) bool`
///   - `formatHealthJson(self, buf: []u8, active_slots: u32) []const u8`
pub fn runSlottedBatchServer(
    comptime MAX_SLOTS: usize,
    alloc: std.mem.Allocator,
    srv_fd: c_int,
    cfg: BatchServerConfig,
    adapter: anytype,
) !void {
    const SlotState = struct {
        active: bool = false,
        cfd: c_int = -1,
        req_id: u64 = 0,
        is_chat: bool = true,
        stream: bool = false,
        aborted: bool = false,
        prompt_ids: []u32 = &.{},
        prefill_off: usize = 0,
        max_tokens: usize = 0,
        gen_tokens: usize = 0,
        next_tok: u32 = 0,
        samp_cfg: sampler_mod.SamplerConfig = .{},
        rng_state: u64 = 0,
        recent: std.ArrayListUnmanaged(u32) = .empty,
        stops_owned: std.ArrayListUnmanaged([]u8) = .empty,
        stops_view: std.ArrayListUnmanaged([]const u8) = .empty,
        splitter: ?ThinkSplitter = null,
        t_start_ms: f64 = 0,
        t_prefill_done_ms: f64 = 0,

        fn freeResources(self: *@This(), a: std.mem.Allocator) void {
            if (self.cfd >= 0) {
                _ = close(self.cfd);
                self.cfd = -1;
            }
            if (self.prompt_ids.len > 0) {
                a.free(self.prompt_ids);
                self.prompt_ids = &.{};
            }
            self.recent.deinit(a);
            self.recent = .empty;
            for (self.stops_owned.items) |st| a.free(st);
            self.stops_owned.deinit(a);
            self.stops_owned = .empty;
            self.stops_view.deinit(a);
            self.stops_view = .empty;
            if (self.splitter) |*sp| {
                sp.deinit();
                self.splitter = null;
            }
            self.active = false;
        }

        fn pushToken(
            self: *@This(),
            a: std.mem.Allocator,
            ad: anytype,
            model_name: []const u8,
            tok_id: u32,
            cur_slot_pos: u32,
            max_ctx: u32,
        ) void {
            var finish_reason: ?[]const u8 = null;
            if (ad.isStopToken(tok_id)) {
                finish_reason = "stop";
            } else {
                const piece = ad.decodeToken(a, tok_id) catch {
                    self.aborted = true;
                    finish_reason = "stop";
                    return;
                };
                self.gen_tokens += 1;
                self.recent.append(a, tok_id) catch {};
                const sink = SseSink{
                    .alloc = a,
                    .fd = self.cfd,
                    .is_chat = self.is_chat,
                    .req_id = self.req_id,
                    .model_name = model_name,
                    .aborted = &self.aborted,
                };
                if (self.splitter.?.feed(piece, self.stops_view.items, self.stream, sink) catch true) {
                    finish_reason = "stop";
                } else if (self.aborted) {
                    finish_reason = "stop";
                } else if (self.gen_tokens >= self.max_tokens or cur_slot_pos >= max_ctx) {
                    finish_reason = "length";
                }
            }
            if (finish_reason) |fr| {
                const sink = SseSink{
                    .alloc = a,
                    .fd = self.cfd,
                    .is_chat = self.is_chat,
                    .req_id = self.req_id,
                    .model_name = model_name,
                    .aborted = &self.aborted,
                };
                self.splitter.?.flush(self.stops_view.items, self.stream, sink) catch {};
                if (!self.aborted) {
                    if (self.stream) {
                        sendOpenAiSseDone(self.cfd, self.is_chat, self.req_id, model_name, fr, self.prompt_ids.len, self.gen_tokens) catch {};
                    } else if (self.is_chat) {
                        sendOpenAiChatJson(a, self.cfd, self.req_id, model_name, self.splitter.?.contentSlice(), self.splitter.?.reasoningSlice(), fr, self.prompt_ids.len, self.gen_tokens, "*");
                    } else {
                        sendOpenAiTextJson(a, self.cfd, self.req_id, model_name, self.splitter.?.contentSlice(), fr, self.prompt_ids.len, self.gen_tokens, "*");
                    }
                }
                const now = backend.ops.now_ms();
                const dec_ms = @max(0.01, now - self.t_prefill_done_ms);
                const pre_ms = @max(0.0, self.t_prefill_done_ms - self.t_start_ms);
                const tps = @as(f64, @floatFromInt(self.gen_tokens)) / (dec_ms / 1000.0);
                std.debug.print("[req #{d}] prompt={d} gen={d} prefill={d:.0}ms decode={d:.2} tok/s ({s})\n", .{
                    self.req_id, self.prompt_ids.len, self.gen_tokens, pre_ms, tps, fr,
                });
                self.freeResources(a);
            }
        }
    };

    const max_slots = adapter.maxActiveSlots();
    var slots: [MAX_SLOTS]SlotState = @splat(.{});
    defer for (0..max_slots) |i| slots[i].freeResources(alloc);
    var kv_cached_ids: [MAX_SLOTS][]u32 = @splat(&.{});
    defer for (&kv_cached_ids) |*c| {
        if (c.len > 0) alloc.free(c.*);
    };
    var req_counter: u64 = 0;

    while (!isShuttingDown()) {
        while (true) {
            var n_active: u32 = 0;
            for (0..max_slots) |i| {
                if (slots[i].active) n_active += 1;
            }
            if (n_active >= max_slots or isShuttingDown()) break;
            const timeout_ms: c_int = if (n_active > 0) 0 else 250;
            const cfd = acceptClient(srv_fd, timeout_ms) orelse break;
            var close_cfd = true;
            defer if (close_cfd) {
                _ = close(cfd);
            };

            const http_req = readHttpRequest(alloc, cfd) catch continue;
            defer alloc.free(http_req.raw);
            if (http_req.raw.len == 0) continue;

            const line_end = std.mem.indexOf(u8, http_req.raw, "\r\n") orelse continue;
            const req_line = http_req.raw[0..line_end];
            const hdr_end = http_req.hdr_end orelse continue;

            if (std.mem.startsWith(u8, req_line, "OPTIONS ")) {
                sendOptionsCors(cfd, "*");
                continue;
            }
            if (std.mem.startsWith(u8, req_line, "GET /health")) {
                var b: [384]u8 = undefined;
                const body = adapter.formatHealthJson(&b, n_active);
                sendHttpJson(cfd, "200 OK", body, "*");
                continue;
            }
            if (std.mem.startsWith(u8, req_line, "GET /v1/models")) {
                var b: [320]u8 = undefined;
                const body = std.fmt.bufPrint(
                    &b,
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"inkling-metal\"}}]}}",
                    .{cfg.model_name},
                ) catch continue;
                sendHttpJson(cfd, "200 OK", body, "*");
                continue;
            }

            const is_chat = std.mem.startsWith(u8, req_line, "POST /v1/chat/completions");
            const is_cmpl = std.mem.startsWith(u8, req_line, "POST /v1/completions");
            if (!is_chat and !is_cmpl) {
                sendHttpJson(cfd, "404 Not Found", "{\"error\":\"not found\"}", "*");
                continue;
            }

            const body_bytes = http_req.raw[hdr_end + 4 ..];
            var parsed = std.json.parseFromSlice(std.json.Value, alloc, body_bytes, .{}) catch {
                sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"invalid json\"}", "*");
                continue;
            };
            defer parsed.deinit();
            if (parsed.value != .object) {
                sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"expected json object\"}", "*");
                continue;
            }
            const root = parsed.value.object;

            var think_enabled = !cfg.no_think;
            if (root.get("enable_thinking")) |ev| {
                if (ev == .bool) think_enabled = ev.bool;
            }
            if (root.get("reasoning_effort")) |rv| {
                if (rv == .string and (std.mem.eql(u8, rv.string, "off") or std.mem.eql(u8, rv.string, "none"))) {
                    think_enabled = false;
                }
            }

            var prompt_owned: ?[]u8 = null;
            defer if (prompt_owned) |p| alloc.free(p);
            const prompt_text: []const u8 = if (is_chat) blk: {
                const mv = root.get("messages") orelse {
                    sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"missing messages\"}", "*");
                    continue;
                };
                if (mv != .array) {
                    sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"messages must be array\"}", "*");
                    continue;
                }
                prompt_owned = formatChatML(alloc, mv.array.items, think_enabled, cfg.empty_think_suffix) catch {
                    sendHttpJson(cfd, "500 Internal Server Error", "{\"error\":\"oom\"}", "*");
                    continue;
                };
                break :blk prompt_owned.?;
            } else blk: {
                const pv = root.get("prompt") orelse {
                    sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"missing prompt\"}", "*");
                    continue;
                };
                if (pv != .string) {
                    sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"prompt must be string\"}", "*");
                    continue;
                }
                break :blk pv.string;
            };

            const prompt_ids = adapter.encode(alloc, prompt_text) catch {
                sendHttpJson(cfd, "500 Internal Server Error", "{\"error\":\"tokenize failed\"}", "*");
                continue;
            };
            if (prompt_ids.len == 0 or prompt_ids.len + 1 >= cfg.max_ctx) {
                alloc.free(prompt_ids);
                sendHttpJson(cfd, "400 Bad Request", "{\"error\":\"prompt empty or exceeds ctx\"}", "*");
                continue;
            }

            var free_idx: ?usize = null;
            for (0..max_slots) |si| {
                if (!slots[si].active) {
                    free_idx = si;
                    break;
                }
            }
            const si = free_idx orelse {
                alloc.free(prompt_ids);
                sendHttpJson(cfd, "503 Service Unavailable", "{\"error\":\"no free slots\"}", "*");
                continue;
            };

            req_counter += 1;
            const stream = if (root.get("stream")) |sv| (sv == .bool and sv.bool) else false;
            if (stream) {
                sendSseHeaders(cfd, "*") catch {
                    alloc.free(prompt_ids);
                    continue;
                };
            }

            const max_cap: i64 = @intCast(cfg.max_ctx);
            const def_max_i64: i64 = @intCast(@min(cfg.def_max_tokens, cfg.max_ctx));
            const raw_max: i64 = if (root.get("max_tokens")) |mv|
                (if (mv == .integer and mv.integer > 0) mv.integer else def_max_i64)
            else if (root.get("max_completion_tokens")) |mv|
                (if (mv == .integer and mv.integer > 0) mv.integer else def_max_i64)
            else
                def_max_i64;

            const seed: u64 = if (root.get("seed")) |sv|
                (if (sv == .integer and sv.integer >= 0) @intCast(sv.integer) else 0x9E3779B97F4A7C15)
            else
                (@as(u64, @intFromFloat(backend.ops.now_ms() * 1000.0)) ^ (req_counter *% 0x9E3779B97F4A7C15));

            var s = &slots[si];
            s.* = .{
                .active = true,
                .cfd = cfd,
                .req_id = req_counter,
                .is_chat = is_chat,
                .stream = stream,
                .prompt_ids = prompt_ids,
                .max_tokens = @intCast(std.math.clamp(raw_max, 1, max_cap)),
                .samp_cfg = .{
                    .temperature = getJsonF32(root, "temperature", cfg.def_temp),
                    .top_p = getJsonF32(root, "top_p", cfg.def_top_p),
                    .min_p = getJsonF32(root, "min_p", cfg.def_min_p),
                    .repeat_penalty = getJsonF32(root, "repeat_penalty", cfg.def_rep_pen),
                    .presence_penalty = getJsonF32(root, "presence_penalty", cfg.def_pres_pen),
                    .seed = seed,
                },
                .rng_state = seed,
                .splitter = ThinkSplitter.init(alloc, is_chat and think_enabled),
                .t_start_ms = backend.ops.now_ms(),
            };

            if (root.get("stop")) |stv| {
                if (stv == .string and stv.string.len > 0) {
                    if (alloc.dupe(u8, stv.string)) |dup| {
                        s.stops_owned.append(alloc, dup) catch alloc.free(dup);
                        s.stops_view.append(alloc, dup) catch {};
                    } else |_| {}
                } else if (stv == .array) {
                    for (stv.array.items) |it| {
                        if (s.stops_owned.items.len >= 8) break;
                        if (it == .string and it.string.len > 0) {
                            if (alloc.dupe(u8, it.string)) |dup| {
                                s.stops_owned.append(alloc, dup) catch alloc.free(dup);
                                s.stops_view.append(alloc, dup) catch {};
                            } else |_| {}
                        }
                    }
                }
            }
            adapter.resetSlot(@intCast(si));
            close_cfd = false;
        }

        // Step A: advance prefill with cross-slot KV prefix cache
        for (0..max_slots) |si| {
            var s = &slots[si];
            if (!s.active or s.prefill_off >= s.prompt_ids.len) continue;
            if (s.prefill_off == 0) {
                var best_j: usize = si;
                var best_lcp: usize = 0;
                if (s.prompt_ids.len >= 2) {
                    for (0..max_slots) |j| {
                        const cand: []const u32 = if (slots[j].active and slots[j].prefill_off > 0)
                            slots[j].prompt_ids[0..slots[j].prefill_off]
                        else
                            kv_cached_ids[j];
                        const lcp = @min(longestCommonPrefix(s.prompt_ids, cand), s.prompt_ids.len - 1);
                        if (lcp > best_lcp or (lcp == best_lcp and lcp > 0 and j == si)) {
                            best_lcp = lcp;
                            best_j = j;
                        }
                    }
                }
                if (best_lcp >= 4) {
                    adapter.copySlotKvPrefix(@intCast(si), @intCast(best_j), @intCast(best_lcp));
                    s.prefill_off = best_lcp;
                }
                if (kv_cached_ids[si].len > 0) {
                    alloc.free(kv_cached_ids[si]);
                    kv_cached_ids[si] = &.{};
                }
            }
            const bs = @min(@max(cfg.prefill_batch, 1), adapter.maxBatchPrefill());
            const end = @min(s.prompt_ids.len, s.prefill_off + bs);
            const chunk_len = end - s.prefill_off;
            const is_last = (end == s.prompt_ids.len);
            const greedy = adapter.prefillSlotChunk(@intCast(si), s.prompt_ids[s.prefill_off..end], is_last) catch {
                s.freeResources(alloc);
                break;
            };
            s.prefill_off = end;
            if (is_last) {
                if (kv_cached_ids[si].len > 0) alloc.free(kv_cached_ids[si]);
                kv_cached_ids[si] = alloc.dupe(u32, s.prompt_ids) catch &.{};
                s.t_prefill_done_ms = backend.ops.now_ms();
                const use_samp = (s.samp_cfg.temperature > 0.0 or s.samp_cfg.repeat_penalty != 1.0 or s.samp_cfg.presence_penalty != 0.0);
                const first_tok = if (use_samp)
                    sampler_mod.sampleLogits(alloc, adapter.logitsSlot(0), &.{}, s.samp_cfg, &s.rng_state) catch greedy
                else
                    greedy;
                s.next_tok = first_tok;
                s.pushToken(alloc, adapter, cfg.model_name, first_tok, adapter.slotPos(@intCast(si)), cfg.max_ctx);
            }
            if (chunk_len > 1) break;
        }

        // Step B: batch 1 decode step across all active decoding slots
        var act_slots: [MAX_SLOTS]u32 = undefined;
        var act_toks: [MAX_SLOTS]u32 = undefined;
        var n_act: usize = 0;
        for (0..max_slots) |si| {
            const s = &slots[si];
            if (s.active and s.prefill_off == s.prompt_ids.len) {
                act_slots[n_act] = @intCast(si);
                act_toks[n_act] = s.next_tok;
                n_act += 1;
            }
        }
        if (n_act > 0) {
            adapter.decodeSlots(act_slots[0..n_act], act_toks[0..n_act]) catch {
                for (0..n_act) |bi| slots[act_slots[bi]].freeResources(alloc);
                continue;
            };
            for (0..n_act) |bi| {
                const si = act_slots[bi];
                var s = &slots[si];
                const is_greedy = (s.samp_cfg.temperature <= 0.0 and s.samp_cfg.repeat_penalty == 1.0 and s.samp_cfg.presence_penalty == 0.0);
                const tok_out = if (is_greedy)
                    adapter.argmaxSlot(bi)
                else blk: {
                    const win_start = if (s.recent.items.len > 256) s.recent.items.len - 256 else 0;
                    break :blk sampler_mod.sampleLogits(
                        alloc,
                        adapter.logitsSlot(bi),
                        s.recent.items[win_start..],
                        s.samp_cfg,
                        &s.rng_state,
                    ) catch {
                        s.freeResources(alloc);
                        continue;
                    };
                };
                s.next_tok = tok_out;
                s.pushToken(alloc, adapter, cfg.model_name, tok_out, adapter.slotPos(@intCast(si)), cfg.max_ctx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "http_server evalStopHoldback and utf8SafeEnd" {
    const stops = [_][]const u8{ "\nUser:", "STOP" };
    var r = evalStopHoldback("Hello\nUs", 0, &stops);
    try std.testing.expect(!r.hit);
    try std.testing.expectEqual(@as(usize, 5), r.safe_end);

    r = evalStopHoldback("Hello\nUser: hi", 5, &stops);
    try std.testing.expect(r.hit);
    try std.testing.expectEqual(@as(usize, 5), r.safe_end);

    try std.testing.expectEqual(@as(usize, 5), utf8SafeEnd("Hello"));
    const cyr_split = [_]u8{ 'a', 'b', 0xD0 };
    try std.testing.expectEqual(@as(usize, 2), utf8SafeEnd(&cyr_split));
    const emo_4 = [_]u8{ 'x', 0xF0, 0x9F, 0x9A, 0x80 };
    try std.testing.expectEqual(@as(usize, 5), utf8SafeEnd(&emo_4));
}

test "http_server ThinkSplitter and formatChatML" {
    const a = std.testing.allocator;
    const json_str = "[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi\"}]";
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json_str, .{});
    defer parsed.deinit();

    const p1 = try formatChatML(a, parsed.value.array.items, true, "<think>\n\n</think>\n\n");
    defer a.free(p1);
    try std.testing.expect(std.mem.endsWith(u8, p1, "<|im_start|>assistant\n<think>\n"));

    var rec_r: std.ArrayListUnmanaged(u8) = .empty;
    defer rec_r.deinit(a);
    var rec_c: std.ArrayListUnmanaged(u8) = .empty;
    defer rec_c.deinit(a);
    const TestSink = struct {
        a: std.mem.Allocator,
        rr: *std.ArrayListUnmanaged(u8),
        rc: *std.ArrayListUnmanaged(u8),
        pub fn emit(self: @This(), is_r: bool, txt: []const u8) !void {
            if (is_r) try self.rr.appendSlice(self.a, txt) else try self.rc.appendSlice(self.a, txt);
        }
    };
    const sink = TestSink{ .a = a, .rr = &rec_r, .rc = &rec_c };

    var sp = ThinkSplitter.init(a, true);
    defer sp.deinit();
    _ = try sp.feed("plan</th", &.{}, true, sink);
    _ = try sp.feed("ink>\nAnswer", &.{}, true, sink);
    try sp.flush(&.{}, true, sink);
    try std.testing.expectEqualStrings("plan", sp.reasoningSlice());
    try std.testing.expectEqualStrings("Answer", sp.contentSlice());
    try std.testing.expectEqualStrings("plan", rec_r.items);
    try std.testing.expectEqualStrings("Answer", rec_c.items);
}

test "http_server longestCommonPrefix and tool SSE formatters" {
    const a = std.testing.allocator;
    const x = [_]u32{ 1, 2, 3, 4 };
    const y = [_]u32{ 1, 2, 9, 4 };
    try std.testing.expectEqual(@as(usize, 2), longestCommonPrefix(&x, &y));

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(a);
    try formatOpenAiToolCallSse(a, &buf, 3, "m", "fn", "{}");
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"tool_calls\"") != null);

    buf.clearRetainingCapacity();
    try formatAnthropicToolUseSse(a, &buf, 1, 2, "read", "{}");
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"tool_use\"") != null);

    buf.clearRetainingCapacity();
    try formatOpenAiSseToolCall(a, &buf, 2, "qwen4-35b-a3b", 0, .{
        .name = "read",
        .arguments = "{\"path\":\"AGENTS.md\"}",
    });
    try std.testing.expect(std.mem.startsWith(u8, buf.items, "data: "));
    try std.testing.expect(std.mem.endsWith(u8, buf.items, "\n\n"));
    const json_slice = std.mem.trim(u8, buf.items["data: ".len..], "\r\n");
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json_slice, .{});
    defer parsed.deinit();
    const tc_fn = parsed.value.object
        .get("choices").?.array.items[0].object
        .get("delta").?.object
        .get("tool_calls").?.array.items[0].object
        .get("function").?.object;
    try std.testing.expectEqualStrings("read", tc_fn.get("name").?.string);
    try std.testing.expectEqualStrings("{\"path\":\"AGENTS.md\"}", tc_fn.get("arguments").?.string);

    // Test decodeChunkedBody (incomplete, multi-chunk with extension, trailers)
    try std.testing.expect((try decodeChunkedBody(a, "5;ext=1\r\nhello\r\n6\r\n world")) == null);
    const dec = (try decodeChunkedBody(a, "5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n")).?;
    defer a.free(dec);
    try std.testing.expectEqualStrings("hello world", dec);

    // Test formatOpenAiSseDoneEx cached_tokens + formatOpenAiErrorJson
    var dbuf: [640]u8 = undefined;
    const dline = try formatOpenAiSseDoneEx(&dbuf, true, 7, "m", "stop", 100, 10, 80);
    const djson = std.mem.trim(u8, dline["data: ".len .. std.mem.indexOf(u8, dline, "\n\ndata: [DONE]").?], "\r\n");
    var dp = try std.json.parseFromSlice(std.json.Value, a, djson, .{});
    defer dp.deinit();
    const cached_val = dp.value.object.get("usage").?.object.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer;
    try std.testing.expectEqual(@as(i64, 80), cached_val);

    const err_json = try formatOpenAiErrorJson(a, "invalid_request_error", "bad_json", "oops \"bad\"");
    defer a.free(err_json);
    var ep = try std.json.parseFromSlice(std.json.Value, a, err_json, .{});
    defer ep.deinit();
    try std.testing.expectEqualStrings("bad_json", ep.value.object.get("error").?.object.get("code").?.string);
}
