//! Native Apple Silicon Metal & CUDA loader & MoE runtime for Lattice VQ4D-u8 (2.125 bpw).

const std = @import("std");
const ops = backend.ops;
const backend = @import("../backend/backend.zig");
const safetensors = @import("../safetensors.zig");

const Context = backend.abi.Context;
const Buffer = backend.abi.Buffer;
const Command = backend.abi.Command;

pub const DenseMat = struct {
    w: *Buffer,
    sc: ?*Buffer = null,
    bi: ?*Buffer = null,
    is_bf16: bool = false,
    is_mlx_q4: bool = false,
};

pub fn quantizeF32RowToQ8_0(src: [*]const f32, q8_dst: [*]u8, k: usize) void {
    const nb = k / 32;
    for (0..nb) |b| {
        var amax: f32 = 0.0;
        for (0..32) |j| {
            const a = @abs(src[b * 32 + j]);
            if (a > amax) amax = a;
        }
        const d: f32 = amax / 127.0;
        const id: f32 = if (d > 0.0) 1.0 / d else 0.0;
        const dh: f16 = @floatCast(d);
        const dh_bits: u16 = @bitCast(dh);
        const out = q8_dst + b * 34;
        out[0] = @truncate(dh_bits);
        out[1] = @truncate(dh_bits >> 8);
        for (0..32) |j| {
            const q_f = @round(src[b * 32 + j] * id);
            const q_i: i32 = @intFromFloat(std.math.clamp(q_f, -127.0, 127.0));
            const q8: i8 = @intCast(q_i);
            out[2 + j] = @bitCast(q8);
        }
    }
}

pub fn loadStF32(alloc: std.mem.Allocator, mc: *Context, st: *const safetensors.SafetensorsBundle, name: []const u8) !*Buffer {
    const e = st.get(name) orelse return error.MissingTensor;
    const n: usize = @intCast(e.numel());
    const buf = ops.alloc_buf(mc, n * 4, "lat_f32") orelse return error.OutOfWiredBudget;
    if (e.dtype == .f32) {
        try st.readInto(e, ops.buf_ptr(buf)[0 .. n * 4]);
    } else if (e.dtype == .bf16) {
        const raw = try alloc.alloc(u16, n);
        defer alloc.free(raw);
        try st.readInto(e, @as([*]u8, @ptrCast(raw.ptr))[0 .. n * 2]);
        const dst: [*]f32 = @ptrCast(@alignCast(ops.buf_ptr(buf)));
        for (0..n) |i| dst[i] = @bitCast(@as(u32, raw[i]) << 16);
    } else return error.UnsupportedDtype;
    return buf;
}

pub fn loadStRaw(mc: *Context, st: *const safetensors.SafetensorsBundle, name: []const u8) !*Buffer {
    const e = st.get(name) orelse return error.MissingTensor;
    const buf = ops.alloc_buf(mc, @intCast(e.nbytes), "lat_raw") orelse return error.OutOfWiredBudget;
    try st.readInto(e, ops.buf_ptr(buf)[0..@intCast(e.nbytes)]);
    return buf;
}

pub fn loadStStaticConvF32(alloc: std.mem.Allocator, mc: *Context, st: *const safetensors.SafetensorsBundle, name: []const u8) !*Buffer {
    const e = st.get(name) orelse return error.MissingTensor;
    const C: usize = 1024;
    const buf = ops.alloc_buf(mc, C * 4 * 4, "lat_sconv") orelse return error.OutOfWiredBudget;
    const dst: [*]f32 = @ptrCast(@alignCast(ops.buf_ptr(buf)));
    const raw = try alloc.alloc(u16, 4 * C);
    defer alloc.free(raw);
    try st.readInto(e, @as([*]u8, @ptrCast(raw.ptr))[0 .. 4 * C * 2]);
    for (0..4) |lag| {
        for (0..C) |c| dst[c * 4 + (3 - lag)] = @bitCast(@as(u32, raw[lag * C + c]) << 16);
    }
    return buf;
}

pub const N_LAYERS: usize = 24;
pub const N_EXP: usize = 128;
pub const HIDDEN: usize = 2304;
pub const INTER: usize = 1152;
pub const VOCAB_SIZE: usize = 201024;
pub const VOCAB_ACTIVE: usize = 200058;
pub const CHAT_START: usize = 200000;
pub const TILE: usize = 16;

pub const S1_COEFFS = [4][2]u32{
    .{ 0x9097, 0x97AE }, // K=1
    .{ 0x7AE6, 0xC8B3 }, // K=2
    .{ 0x7474, 0xAB1D }, // K=3
    .{ 0x6A78, 0x85CF }, // K=4
};

const H12 = [144]i8{
    1, -1, 1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    -1, -1, 1, -1, 1, -1,  1, -1,  1, -1,  1, -1,
    1,  1, 1, -1,  1,  1, -1, -1, -1, -1,  1,  1,
    1, -1, -1, -1, 1, -1, -1,  1, -1,  1,  1, -1,
    1,  1, 1,  1,  1, -1,  1,  1, -1, -1, -1, -1,
    1, -1, 1, -1, -1, -1,  1, -1, -1,  1, -1,  1,
    1,  1, -1, -1, 1,  1,  1, -1,  1,  1, -1, -1,
    1, -1, -1, 1,  1, -1, -1, -1,  1, -1, -1,  1,
    1,  1, -1, -1, -1, -1, 1,  1,  1, -1,  1,  1,
    1, -1, -1, 1, -1,  1,  1, -1, -1, -1,  1, -1,
    1,  1, 1,  1, -1, -1, -1, -1,  1,  1,  1, -1,
    1, -1, 1, -1, -1,  1, -1,  1,  1, -1, -1, -1,
};

const H20 = [400]i8{
    1, -1, 1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    -1, -1, 1, -1, 1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,
    1,  1, 1, -1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,
    1, -1, -1, -1, 1, -1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1,
    1,  1, 1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
    1, -1, 1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1,
    1,  1, 1,  1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1,
    1, -1, 1, -1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,
    1,  1, 1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1,
    1, -1, 1, -1, -1,  1, -1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  1, -1,  1,
    1,  1, -1, -1, 1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,
    1, -1, -1, 1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1,
    1,  1, -1, -1, -1, -1, 1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,
    1, -1, -1, 1, -1,  1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,
    1,  1, 1,  1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,  1,
    1, -1, 1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1,  1, -1,
    1,  1, -1, -1, 1,  1, -1, -1, -1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,
    1, -1, -1, 1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1,
    1,  1, -1, -1, -1, -1, 1,  1, -1, -1, -1, -1,  1,  1,  1,  1,  1,  1,  1, -1,
    1, -1, -1, 1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1, -1,
};

pub const MajoranaExpertDesc = extern struct {
    trellis_off: u64 = 0,
    wg_off: u32 = 0,
    su_off: u32 = 0,
    sv_off: u32 = 0,
    wscale: f32 = 1.0,
    kind: u16 = 0, // 0=v4cc, 1=v1, 2=q8_0_outlier
    tbits: u16 = 0,
    words_per_tile: u16 = 0,
    pad: u16 = 0,
};

pub fn e2m5ToF32(code: u8) f32 {
    const neg = (code & 0x80) != 0;
    const mag: u32 = code & 0x7F;
    const e: i32 = @intCast(mag >> 5);
    const m: f64 = @floatFromInt(mag & 31);
    var v: f64 = if (e == 0)
        m / 32.0
    else
        (1.0 + m / 32.0) * std.math.pow(f64, 2.0, @floatFromInt(e - 1));
    if (neg) v = -v;
    return @floatCast(v / 2.0);
}

pub fn buildV1FullLut(tlo_u8: [64]u8) [128]f32 {
    var out: [128]f32 = @splat(0.0);
    for (0..64) |i| out[i] = e2m5ToF32(tlo_u8[i]);
    for (0..63) |i| out[64 + i] = -out[62 - i];
    return out;
}

pub fn f8e4m3ToF32(bits: u8) f32 {
    const sign: f32 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (bits >> 3) & 0x0F;
    const man: u32 = bits & 0x07;
    if (exp == 0) {
        return sign * @as(f32, @floatFromInt(man)) * @as(f32, 0.001953125); // 2^-9
    }
    if (exp == 15 and man == 7) return 0.0; // NaN -> 0
    const val = (1.0 + @as(f32, @floatFromInt(man)) / 8.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, @intCast(exp)) - 7);
    return sign * val;
}

inline fn bf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const rnd = bits +% 0x7FFF +% ((bits >> 16) & 1);
    return @truncate(rnd >> 16);
}

inline fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn signBit(bits: []const u8, idx: usize) f32 {
    return if (((bits[idx >> 3] >> @intCast(7 - (idx & 7))) & 1) != 0) 1.0 else -1.0;
}

inline fn unpackStateWrap(words: [*]const u16, bit_off: u32, stream_bits: u32) u32 {
    const wi = bit_off >> 4;
    const sh: u5 = @intCast(bit_off & 15);
    if (bit_off + 16 <= stream_bits) {
        if (sh == 0) return words[wi];
        const hi: u32 = words[wi];
        const lo: u32 = words[wi + 1];
        return ((hi << sh) | (lo >> @intCast(16 - @as(u32, sh)))) & 0xFFFF;
    }
    const rem = stream_bits - bit_off;
    const tail = 16 - rem;
    var raw_end: u32 = @as(u32, words[wi]) << sh;
    if (@as(u32, sh) + rem > 16) {
        raw_end |= @as(u32, words[wi + 1]) >> @intCast(16 - @as(u32, sh));
    }
    const top = (raw_end & 0xFFFF) >> @intCast(16 - rem);
    const bot = @as(u32, words[0]) >> @intCast(16 - tail);
    return (top << @intCast(tail)) | bot;
}

inline fn waveIdx(rb: usize, cb: usize, tr: usize, tc: usize) usize {
    const w0 = (rb + cb - 2) - (tr + tc);
    return if (w0 >= rb - 1) w0 + 1 else w0;
}

pub fn fwht1dInPlace(buf: []f32, scratch: []f32) void {
    const N = buf.len;
    if (N <= 1) return;
    if ((N & (N - 1)) == 0) {
        var h: usize = 1;
        while (h < N) : (h <<= 1) {
            var i: usize = 0;
            while (i < N) : (i += 2 * h) {
                for (0..h) |j| {
                    const a = buf[i + j];
                    const b = buf[i + j + h];
                    buf[i + j] = a + b;
                    buf[i + j + h] = a - b;
                }
            }
        }
        const inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(N)));
        for (buf) |*v| v.* *= inv;
        return;
    }
    const radix: usize = if (N % 12 == 0 and ((N / 12) & ((N / 12) - 1)) == 0) 12 else 20;
    const M = N / radix;
    if (M > 1) {
        for (0..radix) |r| {
            fwht1dInPlace(buf[r * M .. (r + 1) * M], scratch);
        }
    }
    const inv_r: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(radix)));
    for (0..radix) |a| {
        for (0..M) |j| {
            var acc: f32 = 0.0;
            if (radix == 12) {
                for (0..12) |c| acc += @as(f32, @floatFromInt(H12[a * 12 + c])) * buf[c * M + j];
            } else {
                for (0..20) |c| acc += @as(f32, @floatFromInt(H20[a * 20 + c])) * buf[c * M + j];
            }
            scratch[a * M + j] = acc * inv_r;
        }
    }
    @memcpy(buf, scratch[0..N]);
}

pub fn rotInvRows(mat: []f32, rows: usize, cols: usize, block: usize, scratch: []f32) void {
    const blk = if (block == 0 or block >= cols) cols else block;
    const n_blks = cols / blk;
    for (0..rows) |r| {
        const row = mat[r * cols .. (r + 1) * cols];
        for (0..n_blks) |b| {
            fwht1dInPlace(row[b * blk .. (b + 1) * blk], scratch);
        }
    }
}

/// On-demand token embedding decoder from `packed/ne/embed.safetensors` (~110.6 MB CPU RAM, 0 B Metal RAM!).
pub const MajoranaEmbed = struct {
    alloc: std.mem.Allocator,
    signs_bits: [288]u8 = @splat(0),
    row_format: []u8 = &.{},
    row_scale: []f16 = &.{},
    row_k_idx: []u32 = &.{}, // index within pk.k{K} for each token id 0..VOCAB_SIZE-1
    pk: [4][]u16 = .{ &.{}, &.{}, &.{}, &.{} }, // K=1..4
    v1_s_luts: [4][128]f32 = undefined,
    dct9: [9][9]f32 = undefined,

    pub fn load(alloc: std.mem.Allocator, dir_path: []const u8, v1_s_luts: [4][128]f32) !MajoranaEmbed {
        var self = MajoranaEmbed{ .alloc = alloc, .v1_s_luts = v1_s_luts };
        // Precompute DCT-9 matrix
        for (0..9) |k| {
            const scale: f64 = if (k == 0) @sqrt(1.0 / 9.0) else @sqrt(2.0 / 9.0);
            for (0..9) |n| {
                const angle = std.math.pi * @as(f64, @floatFromInt(k)) * (@as(f64, @floatFromInt(n)) + 0.5) / 9.0;
                self.dct9[k][n] = @floatCast(@cos(angle) * scale);
            }
        }

        const p = try std.fmt.allocPrintSentinel(alloc, "{s}/packed/ne/embed.safetensors", .{dir_path}, 0);
        defer alloc.free(p);
        var st = try safetensors.SafetensorsBundle.openFile(alloc, p, false, null);
        defer st.deinit();

        const sb_e = st.get("signs_bits") orelse return error.MissingTensor;
        try st.readInto(sb_e, &self.signs_bits);

        const rf_e = st.get("row_format") orelse return error.MissingTensor;
        self.row_format = try alloc.alloc(u8, VOCAB_SIZE);
        try st.readInto(rf_e, self.row_format);

        const rs_e = st.get("row_scale") orelse return error.MissingTensor;
        self.row_scale = try alloc.alloc(f16, VOCAB_SIZE);
        try st.readInto(rs_e, std.mem.sliceAsBytes(self.row_scale));

        self.row_k_idx = try alloc.alloc(u32, VOCAB_SIZE);
        var counts = [4]u32{ 0, 0, 0, 0 };
        for (0..VOCAB_SIZE) |r| {
            const k = self.row_format[r];
            if (k >= 1 and k <= 4) {
                self.row_k_idx[r] = counts[k - 1];
                counts[k - 1] += 1;
            } else {
                self.row_k_idx[r] = 0;
            }
        }

        for (1..5) |K| {
            var nb: [16]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "pk.k{d}", .{K});
            if (st.get(name)) |e| {
                const n_u16: usize = @intCast(e.nbytes / 2);
                self.pk[K - 1] = try alloc.alloc(u16, n_u16);
                try st.readInto(e, std.mem.sliceAsBytes(self.pk[K - 1]));
            }
        }
        return self;
    }

    pub fn deinit(self: *MajoranaEmbed) void {
        if (self.row_format.len > 0) self.alloc.free(self.row_format);
        if (self.row_scale.len > 0) self.alloc.free(self.row_scale);
        if (self.row_k_idx.len > 0) self.alloc.free(self.row_k_idx);
        for (0..4) |i| {
            if (self.pk[i].len > 0) self.alloc.free(self.pk[i]);
        }
    }

    pub fn lookupRow(self: *const MajoranaEmbed, tok_id: u32, out_f32: []f32) void {
        if (tok_id >= VOCAB_SIZE) {
            @memset(out_f32[0..HIDDEN], 0.0);
            return;
        }
        const K = self.row_format[tok_id];
        if (K < 1 or K > 4 or self.pk[K - 1].len == 0) {
            @memset(out_f32[0..HIDDEN], 0.0);
            return;
        }
        const row_i = self.row_k_idx[tok_id];
        const wpt: usize = 16 * @as(usize, K); // 256 * K / 16
        const stream_bits: u32 = 256 * @as(u32, K);
        const a0 = S1_COEFFS[K - 1][0];
        const a1 = S1_COEFFS[K - 1][1];
        const lut = &self.v1_s_luts[K - 1];
        const rsc: f32 = @floatCast(self.row_scale[tok_id]);

        var hat_rot: [9 * 256]f32 = undefined;
        for (0..9) |blk| {
            const words = self.pk[K - 1].ptr + (@as(usize, row_i) * 9 + blk) * wpt;
            for (0..256) |j| {
                const s = unpackStateWrap(words, @as(u32, @intCast(j)) * @as(u32, K), stream_bits);
                const x0 = ((s * a0) & 0xFFFF) >> 10;
                const x1 = ((s * a1) & 0xFFFF) >> 10;
                hat_rot[blk * 256 + j] = lut[x0 + x1] * rsc;
            }
        }

        // y[j, d] = sum_i dct9[i, j] * hat_rot[i, d]
        var y: [9 * 256]f32 = undefined;
        for (0..9) |j| {
            for (0..256) |d| {
                var acc: f32 = 0.0;
                for (0..9) |i| acc += self.dct9[i][j] * hat_rot[i * 256 + d];
                y[j * 256 + d] = acc;
            }
        }

        var scratch: [256]f32 = undefined;
        for (0..9) |j| {
            fwht1dInPlace(y[j * 256 .. (j + 1) * 256], &scratch);
        }

        for (0..HIDDEN) |i| {
            // Match BF16 round-trip in decode.py
            const v = y[i] * signBit(&self.signs_bits, i);
            out_f32[i] = f32FromBf16(bf16Bits(v));
        }
    }
};

fn preadAll(fd: c_int, dst: []u8, off: i64) !void {
    try backend.preadExact(fd, dst.ptr, dst.len, @intCast(off));
}

pub fn readStMetadataJson(alloc: std.mem.Allocator, path_z: [:0]const u8) ![]u8 {
    const fd = backend.openRead(path_z.ptr);
    if (fd < 0) return error.FileOpenFailed;
    defer backend.closeFd(fd);
    var hdr_len_bytes: [8]u8 = undefined;
    try preadAll(fd, &hdr_len_bytes, 0);
    const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
    const buf = try alloc.alloc(u8, hdr_len);
    errdefer alloc.free(buf);
    try preadAll(fd, buf, 8);
    return buf;
}

fn parseV4Tbits(code: []const u8) ?u16 {
    if (std.mem.eql(u8, code, "v4_050")) return 2;
    if (std.mem.eql(u8, code, "v4_075")) return 3;
    if (std.mem.eql(u8, code, "v4_100")) return 4;
    if (std.mem.eql(u8, code, "v4_125")) return 5;
    if (std.mem.eql(u8, code, "v4_150")) return 6;
    if (std.mem.eql(u8, code, "v4_175")) return 7;
    if (std.mem.eql(u8, code, "v4_200")) return 8;
    if (std.mem.eql(u8, code, "v4_225")) return 9;
    if (std.mem.eql(u8, code, "v4_250")) return 10;
    return null;
}

fn parseV1K(code: []const u8) ?u16 {
    if (std.mem.eql(u8, code, "v1_100")) return 1;
    if (std.mem.eql(u8, code, "v1_200")) return 2;
    if (std.mem.eql(u8, code, "v1_300")) return 3;
    if (std.mem.eql(u8, code, "v1_400")) return 4;
    return null;
}

fn projIndex(proj: []const u8) !usize {
    if (std.mem.eql(u8, proj, "gate")) return 0;
    if (std.mem.eql(u8, proj, "up")) return 1;
    if (std.mem.eql(u8, proj, "down")) return 2;
    return error.InvalidProj;
}

/// Dequantize a single `v1` trellis matrix (`K=4`) into `out_f32[m * n]` (exact `decode.py` `_decode_batch`).
pub fn dequantV1MatrixF32(
    alloc: std.mem.Allocator,
    st: *const safetensors.SafetensorsBundle,
    pfx: []const u8,
    m: usize,
    n: usize,
    rot_in: usize,
    rot_out: usize,
    lut_k4: *const [128]f32,
    has_rc: bool,
    out_f32: []f32,
) !void {
    const rb = m / TILE;
    const cb = n / TILE;
    const n_tiles = rb * cb;
    const K: u32 = 4;
    const wpt: usize = 64; // 256 * 4 / 16
    const stream_bits: u32 = 256 * K;
    const a0 = S1_COEFFS[3][0];
    const a1 = S1_COEFFS[3][1];

    var nb: [96]u8 = undefined;
    const tr_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.trellis", .{pfx})) orelse return error.MissingTensor);
    defer alloc.free(tr_raw);
    const wg_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.wave_gamma", .{pfx})) orelse return error.MissingTensor);
    defer alloc.free(wg_raw);
    const ws_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.wscale", .{pfx})) orelse return error.MissingTensor);
    defer alloc.free(ws_raw);
    const su_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.su_bits", .{pfx})) orelse return error.MissingTensor);
    defer alloc.free(su_raw);
    const sv_raw = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.sv_bits", .{pfx})) orelse return error.MissingTensor);
    defer alloc.free(sv_raw);

    const tr_u16: [*]const u16 = @ptrCast(@alignCast(tr_raw.ptr));
    const wg_f16: [*]const f16 = @ptrCast(@alignCast(wg_raw.ptr));
    const wscale: f32 = @as(*const f32, @ptrCast(@alignCast(ws_raw.ptr))).*;
    _ = n_tiles;

    // 1. Unpack tiles * wave_gamma -> out_f32[m, n]
    for (0..rb) |tr| {
        for (0..cb) |tc| {
            const words = tr_u16 + (tr * cb + tc) * wpt;
            const gamma: f32 = @floatCast(wg_f16[waveIdx(rb, cb, tr, tc)]);
            for (0..TILE) |rl| {
                const row_off = (tr * TILE + rl) * n + tc * TILE;
                for (0..TILE) |cl| {
                    const step_k: u32 = @intCast(rl * TILE + cl);
                    const s = unpackStateWrap(words, step_k * K, stream_bits);
                    const x0 = ((s * a0) & 0xFFFF) >> 10;
                    const x1 = ((s * a1) & 0xFFFF) >> 10;
                    out_f32[row_off + cl] = lut_k4[x0 + x1] * gamma;
                }
            }
        }
    }

    // 2. Row-wise rot_inv(rot_in) * SU
    const scratch = try alloc.alloc(f32, @max(m, n));
    defer alloc.free(scratch);
    rotInvRows(out_f32, m, n, rot_in, scratch);
    for (0..m) |r| {
        const row = out_f32[r * n .. (r + 1) * n];
        for (0..n) |c| row[c] *= signBit(su_raw, c);
    }

    // 3. Column-wise rot_inv(rot_out) * (SV * wscale)
    const trans = try alloc.alloc(f32, m * n);
    defer alloc.free(trans);
    for (0..m) |r| {
        for (0..n) |c| trans[c * m + r] = out_f32[r * n + c];
    }
    rotInvRows(trans, n, m, rot_out, scratch);
    for (0..m) |r| {
        const out_sc: f32 = @floatCast(@as(f16, @floatCast(signBit(sv_raw, r) * wscale)));
        for (0..n) |c| out_f32[r * n + c] = trans[c * m + r] * out_sc;
    }

    // 4. Optional row/col u8 scales (has_rc in attn.safetensors)
    if (has_rc) {
        const r_u8 = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.r_u8", .{pfx})) orelse return error.MissingTensor);
        defer alloc.free(r_u8);
        const r_lo = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.r_lo", .{pfx})) orelse return error.MissingTensor);
        defer alloc.free(r_lo);
        const r_hi = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.r_hi", .{pfx})) orelse return error.MissingTensor);
        defer alloc.free(r_hi);
        const c_u8 = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.c_u8", .{pfx})) orelse return error.MissingTensor);
        defer alloc.free(c_u8);
        const c_lo = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.c_lo", .{pfx})) orelse return error.MissingTensor);
        defer alloc.free(c_lo);
        const c_hi = try st.readAlloc(alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.c_hi", .{pfx})) orelse return error.MissingTensor);
        defer alloc.free(c_hi);

        const rlo: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(r_lo.ptr))).*);
        const rhi: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(r_hi.ptr))).*);
        const rspan = rhi - rlo;
        const clo: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(c_lo.ptr))).*);
        const chi: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(c_hi.ptr))).*);
        const cspan = chi - clo;

        const cq = try alloc.alloc(f32, n);
        defer alloc.free(cq);
        for (0..n) |c| {
            const g = c / 16;
            cq[c] = if (cspan < 1e-12) clo else clo + (@as(f32, @floatFromInt(c_u8[g])) / 255.0) * cspan;
        }
        for (0..m) |r| {
            const rq = if (rspan < 1e-12) rlo else rlo + (@as(f32, @floatFromInt(r_u8[r])) / 255.0) * rspan;
            const row = out_f32[r * n .. (r + 1) * n];
            for (0..n) |c| row[c] = f32FromBf16(bf16Bits(row[c])) * rq * cq[c];
        }
    }
}

pub fn quantizeF32ToDeviceQ8(mc: *Context, src: []const f32, rows: usize, cols: usize, tag: [*:0]const u8) !DenseMat {
    const row_bytes = (cols / 32) * 34;
    const buf = ops.alloc_buf(mc, rows * row_bytes, tag) orelse return error.OutOfWiredBudget;
    const dst = ops.buf_ptr(buf);
    for (0..rows) |r| {
        quantizeF32RowToQ8_0(src.ptr + r * cols, dst + r * row_bytes, cols);
    }
    return DenseMat{ .w = buf };
}

pub fn f32ToDeviceBf16(mc: *Context, src: []const f32, tag: [*:0]const u8) !*Buffer {
    if (backend.cudaGguf) {
        const tmp = try std.heap.c_allocator.alloc(u16, src.len);
        defer std.heap.c_allocator.free(tmp);
        for (src, 0..) |v, i| tmp[i] = bf16Bits(v);
        const buf = backend.allocScratch(mc, src.len * 2, tag) orelse return error.OutOfWiredBudget;
        try backend.cuda.writeDevice(buf, 0, std.mem.sliceAsBytes(tmp));
        return buf;
    }
    const buf = ops.alloc_buf(mc, src.len * 2, tag) orelse return error.OutOfWiredBudget;
    const dst: [*]u16 = @ptrCast(@alignCast(ops.buf_ptr(buf)));
    for (src, 0..) |v, i| dst[i] = bf16Bits(v);
    return buf;
}

/// Dequantize `packed/head/unembed.safetensors` directly into Q8_0 Metal buffer (`200058 x 2304`, ~489 MB).
pub const AttnLoadTask = struct {
    pfx: []const u8,
    m: usize,
    n: usize,
    rot_in: usize,
    rot_out: usize,
    has_rc: bool,
    q8_dst: ?[*]u8 = null,
    q4_w_dst: ?[*]u32 = null,
    q4_sc_dst: ?[*]u16 = null,
    q4_bi_dst: ?[*]u16 = null,
};

pub fn quantizeF32RowToMlxQ4G64(src: [*]const f32, w_dst: [*]u32, sc_dst: [*]u16, bi_dst: [*]u16, n: usize) void {
    const n_groups = n / 64;
    for (0..n_groups) |g| {
        const gp = src + g * 64;
        var mn: f32 = gp[0];
        var mx: f32 = gp[0];
        for (1..64) |i| {
            const v = gp[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        const scale_raw: f32 = if (mx > mn) (mx - mn) / 15.0 else 0.0;
        const s_bf16 = bf16Bits(scale_raw);
        const b_bf16 = bf16Bits(mn);
        sc_dst[g] = s_bf16;
        bi_dst[g] = b_bf16;
        const s_q = f32FromBf16(s_bf16);
        const b_q = f32FromBf16(b_bf16);
        const inv_s: f32 = if (s_q > 0.0) 1.0 / s_q else 0.0;
        for (0..8) |u| {
            var packed_u: u32 = 0;
            for (0..8) |nib| {
                const v = gp[u * 8 + nib];
                const qf = @round((v - b_q) * inv_s);
                const qi: u32 = if (qf <= 0.0) 0 else if (qf >= 15.0) 15 else @intFromFloat(qf);
                packed_u |= qi << @intCast(nib * 4);
            }
            w_dst[g * 8 + u] = packed_u;
        }
    }
}

pub fn dequantAttnTasksParallel(
    st: *const safetensors.SafetensorsBundle,
    tasks: []const AttnLoadTask,
    lut_k4: *const [128]f32,
) !void {
    if (tasks.len == 0) return;
    const n_cpu = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = @min(@max(@as(usize, 1), @min(n_cpu, 8)), tasks.len);

    const WorkerCtx = struct {
        st: *const safetensors.SafetensorsBundle,
        tasks: []const AttnLoadTask,
        lut_k4: *const [128]f32,
        next_idx: std.atomic.Value(usize),
        failed: std.atomic.Value(u32),

        fn run(ctx: *@This()) void {
            const talloc = std.heap.c_allocator;
            while (true) {
                const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                if (idx >= ctx.tasks.len) break;
                const t = ctx.tasks[idx];
                const mat_f32 = talloc.alloc(f32, t.m * t.n) catch {
                    ctx.failed.store(1, .release);
                    return;
                };
                defer talloc.free(mat_f32);
                dequantV1MatrixF32(talloc, ctx.st, t.pfx, t.m, t.n, t.rot_in, t.rot_out, ctx.lut_k4, t.has_rc, mat_f32) catch {
                    ctx.failed.store(1, .release);
                    return;
                };
                if (t.q4_w_dst) |qw| {
                    const qsc = t.q4_sc_dst.?;
                    const qbi = t.q4_bi_dst.?;
                    const u_row = t.n / 8;
                    const g_row = t.n / 64;
                    for (0..t.m) |r| {
                        quantizeF32RowToMlxQ4G64(mat_f32.ptr + r * t.n, qw + r * u_row, qsc + r * g_row, qbi + r * g_row, t.n);
                    }
                } else {
                    const row_bytes = (t.n / 32) * 34;
                    const dst = t.q8_dst.?;
                    for (0..t.m) |r| {
                        quantizeF32RowToQ8_0(mat_f32.ptr + r * t.n, dst + r * row_bytes, t.n);
                    }
                }
            }
        }
    };

    var ctx = WorkerCtx{
        .st = st,
        .tasks = tasks,
        .lut_k4 = lut_k4,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(u32).init(0),
    };

    if (n_threads <= 1) {
        ctx.run();
    } else {
        var threads: [8]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch null;
        }
        ctx.run();
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |th| th.join();
        }
    }
    if (ctx.failed.load(.acquire) != 0) return error.MajoranaAttnLoadFailed;
}

pub fn loadUnembedQ8(
    alloc: std.mem.Allocator,
    mc: *Context,
    dir_path: []const u8,
    v1_s_luts: *const [4][128]f32,
) !DenseMat {
    const p = try std.fmt.allocPrintSentinel(alloc, "{s}/packed/head/unembed.safetensors", .{dir_path}, 0);
    defer alloc.free(p);
    var st = try safetensors.SafetensorsBundle.openFile(alloc, p, false, null);
    defer st.deinit();

    const signs_raw = try st.readAlloc(alloc, st.get("signs_bits") orelse return error.MissingTensor);
    defer alloc.free(signs_raw);
    const active_raw = try st.readAlloc(alloc, st.get("active_order") orelse return error.MissingTensor);
    defer alloc.free(active_raw);
    const kgrp_raw = try st.readAlloc(alloc, st.get("k_grp") orelse return error.MissingTensor);
    defer alloc.free(kgrp_raw);
    const sv_raw = try st.readAlloc(alloc, st.get("sv_f16") orelse return error.MissingTensor);
    defer alloc.free(sv_raw);

    const active_order: [*]const i32 = @ptrCast(@alignCast(active_raw.ptr));
    const sv_f16: [*]const f16 = @ptrCast(@alignCast(sv_raw.ptr));
    const n_groups = kgrp_raw.len;

    const has_hgs = st.get("hgs_u8") != null;
    const hgs_u8 = if (has_hgs) try st.readAlloc(alloc, st.get("hgs_u8").?) else &[_]u8{};
    defer if (has_hgs) alloc.free(hgs_u8);
    const hgs_lo_raw = if (has_hgs) try st.readAlloc(alloc, st.get("hgs_lo").?) else &[_]u8{};
    defer if (has_hgs) alloc.free(hgs_lo_raw);
    const hgs_hi_raw = if (has_hgs) try st.readAlloc(alloc, st.get("hgs_hi").?) else &[_]u8{};
    defer if (has_hgs) alloc.free(hgs_hi_raw);
    const hgs_lo: [*]const f16 = if (has_hgs) @ptrCast(@alignCast(hgs_lo_raw.ptr)) else undefined;
    const hgs_hi: [*]const f16 = if (has_hgs) @ptrCast(@alignCast(hgs_hi_raw.ptr)) else undefined;

    // Default: quantize unembed -> MLX Q4_g64 (4.5 bpw, ~247 MiB vs 467 MiB Q8_0: -220 MiB RAM, 1.9x less lm_head traffic!).
    // Opt-out via INKLING_HEAD_Q8=1 to keep Q8_0 (8.5 bpw).
    const use_q8 = blk: {
        if (backend.cudaGguf) break :blk true;
        const c_getenv = struct {
            extern "c" fn getenv([*:0]const u8) ?[*:0]const u8;
        }.getenv;
        if (c_getenv("INKLING_HEAD_Q8")) |v| break :blk (v[0] == '1');
        break :blk false;
    };

    const row_bytes = (HIDDEN / 32) * 34; // 2448 bytes/row (Q8_0)
    const u_row = HIDDEN / 8; // 288 u32/row (Q4_g64)
    const g_row = HIDDEN / 64; // 36 groups/row (Q4_g64)

    var q8_buf: ?*Buffer = null;
    var q8_host: ?[]u8 = null;
    defer if (q8_host) |h| alloc.free(h);
    var qw_buf: ?*Buffer = null;
    var qsc_buf: ?*Buffer = null;
    var qbi_buf: ?*Buffer = null;
    var q8_dst: ?[*]u8 = null;
    var qw_dst: ?[*]u32 = null;
    var qsc_dst: ?[*]u16 = null;
    var qbi_dst: ?[*]u16 = null;

    if (use_q8) {
        if (backend.cudaGguf) {
            q8_buf = backend.allocScratch(mc, VOCAB_ACTIVE * row_bytes, "maj_unembed_q8") orelse return error.OutOfWiredBudget;
            q8_host = try alloc.alloc(u8, VOCAB_ACTIVE * row_bytes);
            q8_dst = q8_host.?.ptr;
        } else {
            q8_buf = ops.alloc_buf(mc, VOCAB_ACTIVE * row_bytes, "maj_unembed_q8") orelse return error.OutOfWiredBudget;
            q8_dst = ops.buf_ptr(q8_buf.?);
        }
    } else {
        qw_buf = ops.alloc_buf(mc, VOCAB_ACTIVE * u_row * 4, "maj_unembed_q4_w") orelse return error.OutOfWiredBudget;
        qsc_buf = ops.alloc_buf(mc, VOCAB_ACTIVE * g_row * 2, "maj_unembed_q4_s") orelse return error.OutOfWiredBudget;
        qbi_buf = ops.alloc_buf(mc, VOCAB_ACTIVE * g_row * 2, "maj_unembed_q4_b") orelse return error.OutOfWiredBudget;
        qw_dst = @ptrCast(@alignCast(ops.buf_ptr(qw_buf.?)));
        qsc_dst = @ptrCast(@alignCast(ops.buf_ptr(qsc_buf.?)));
        qbi_dst = @ptrCast(@alignCast(ops.buf_ptr(qbi_buf.?)));
    }
    errdefer {
        if (q8_buf) |b| ops.free_buf(mc, b);
        if (qw_buf) |b| ops.free_buf(mc, b);
        if (qsc_buf) |b| ops.free_buf(mc, b);
        if (qbi_buf) |b| ops.free_buf(mc, b);
    }

    const nb = HIDDEN / TILE; // 144
    const n_cpu = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = @max(@as(usize, 1), @min(n_cpu, 8));

    const GroupPair = struct { g: u32, local_g: u32 };
    const pairs = try alloc.alloc(GroupPair, n_groups);
    defer alloc.free(pairs);

    for (1..5) |K| {
        var name_buf: [32]u8 = undefined;
        const pk_e = st.get(try std.fmt.bufPrint(&name_buf, "pk.k{d}", .{K})) orelse continue;
        const gam_e = st.get(try std.fmt.bufPrint(&name_buf, "col_gammas.k{d}", .{K})) orelse return error.MissingTensor;
        const pk_raw = try st.readAlloc(alloc, pk_e);
        defer alloc.free(pk_raw);
        const gam_raw = try st.readAlloc(alloc, gam_e);
        defer alloc.free(gam_raw);

        const pk_u16: [*]const u16 = @ptrCast(@alignCast(pk_raw.ptr));
        const gam_f16: [*]const f16 = @ptrCast(@alignCast(gam_raw.ptr));
        const wpt: usize = 16 * K;
        const stream_bits: u32 = @intCast(256 * K);
        const a0 = S1_COEFFS[K - 1][0];
        const a1 = S1_COEFFS[K - 1][1];
        const lut = &v1_s_luts[K - 1];

        var gam_f32: [144]f32 = undefined;
        for (0..nb) |b| gam_f32[b] = @max(@as(f32, 1e-7), @as(f32, @floatCast(gam_f16[b])));

        var n_pairs: usize = 0;
        for (0..n_groups) |g| {
            if (kgrp_raw[g] != @as(u8, @intCast(K))) continue;
            pairs[n_pairs] = .{ .g = @intCast(g), .local_g = @intCast(n_pairs) };
            n_pairs += 1;
        }
        if (n_pairs == 0) continue;

        const UnembedCtx = struct {
            pairs: []const GroupPair,
            pk_u16: [*]const u16,
            gam_f32: *const [144]f32,
            lut: *const [128]f32,
            active_order: [*]const i32,
            sv_f16: [*]const f16,
            signs_raw: []const u8,
            has_hgs: bool,
            hgs_u8: []const u8,
            hgs_lo: [*]const f16,
            hgs_hi: [*]const f16,
            q8_dst: ?[*]u8,
            qw_dst: ?[*]u32,
            qsc_dst: ?[*]u16,
            qbi_dst: ?[*]u16,
            K: usize,
            wpt: usize,
            stream_bits: u32,
            a0: u32,
            a1: u32,

            fn worker(ctx: *const @This(), start: usize, end: usize) void {
                var row_tmp: [HIDDEN]f32 = undefined;
                var scratch: [256]f32 = undefined;
                for (ctx.pairs[start..end]) |pr| {
                    const g: usize = pr.g;
                    const grp_base = ctx.pk_u16 + @as(usize, pr.local_g) * nb * ctx.wpt;
                    for (0..TILE) |rl| {
                        const sorted_row = g * TILE + rl;
                        if (sorted_row >= CHAT_START) continue;
                        const dst_row: usize = @intCast(ctx.active_order[sorted_row]);
                        if (dst_row >= VOCAB_ACTIVE) continue;

                        for (0..nb) |b| {
                            const words = grp_base + b * ctx.wpt;
                            const gv = ctx.gam_f32[b];
                            for (0..TILE) |cl| {
                                const s = unpackStateWrap(words, @as(u32, @intCast(rl * TILE + cl)) * @as(u32, @intCast(ctx.K)), ctx.stream_bits);
                                const x0 = ((s * ctx.a0) & 0xFFFF) >> 10;
                                const x1 = ((s * ctx.a1) & 0xFFFF) >> 10;
                                row_tmp[b * TILE + cl] = ctx.lut[x0 + x1] * gv;
                            }
                        }
                        for (0..9) |blk| {
                            fwht1dInPlace(row_tmp[blk * 256 .. (blk + 1) * 256], &scratch);
                        }
                        const sc: f32 = @floatCast(ctx.sv_f16[sorted_row]);
                        for (0..HIDDEN) |c| {
                            row_tmp[c] = f32FromBf16(bf16Bits(row_tmp[c] * signBit(ctx.signs_raw, c) * sc));
                        }
                        if (ctx.has_hgs) {
                            const lo: f32 = @floatCast(ctx.hgs_lo[dst_row]);
                            const hi: f32 = @floatCast(ctx.hgs_hi[dst_row]);
                            const span = hi - lo;
                            for (0..9) |hg| {
                                const gq = if (span < 1e-12) lo else lo + (@as(f32, @floatFromInt(ctx.hgs_u8[dst_row * 9 + hg])) / 255.0) * span;
                                for (0..256) |j| row_tmp[hg * 256 + j] *= gq;
                            }
                        }
                        if (ctx.qw_dst) |qw| {
                            quantizeF32RowToMlxQ4G64(&row_tmp, qw + dst_row * u_row, ctx.qsc_dst.? + dst_row * g_row, ctx.qbi_dst.? + dst_row * g_row, HIDDEN);
                        } else {
                            quantizeF32RowToQ8_0(&row_tmp, ctx.q8_dst.? + dst_row * row_bytes, HIDDEN);
                        }
                    }
                }
            }
        };

        const uctx = UnembedCtx{
            .pairs = pairs[0..n_pairs],
            .pk_u16 = pk_u16,
            .gam_f32 = &gam_f32,
            .lut = lut,
            .active_order = active_order,
            .sv_f16 = sv_f16,
            .signs_raw = signs_raw,
            .has_hgs = has_hgs,
            .hgs_u8 = hgs_u8,
            .hgs_lo = hgs_lo,
            .hgs_hi = hgs_hi,
            .q8_dst = q8_dst,
            .qw_dst = qw_dst,
            .qsc_dst = qsc_dst,
            .qbi_dst = qbi_dst,
            .K = K,
            .wpt = wpt,
            .stream_bits = stream_bits,
            .a0 = a0,
            .a1 = a1,
        };

        const nt = @min(n_threads, n_pairs);
        if (nt <= 1) {
            uctx.worker(0, n_pairs);
        } else {
            var threads: [8]?std.Thread = @splat(null);
            const chunk = (n_pairs + nt - 1) / nt;
            for (0..nt - 1) |ti| {
                const s0 = ti * chunk;
                const s1 = @min(s0 + chunk, n_pairs);
                if (s0 < s1) {
                    threads[ti] = std.Thread.spawn(.{}, UnembedCtx.worker, .{ &uctx, s0, s1 }) catch null;
                }
            }
            const last_s0 = (nt - 1) * chunk;
            if (last_s0 < n_pairs) uctx.worker(last_s0, n_pairs);
            for (0..nt - 1) |ti| {
                if (threads[ti]) |th| th.join();
            }
        }
    }

    // Overwrite chat tokens [200000..200058) from chat_bf16
    if (st.get("chat_bf16")) |ce| {
        const c_raw = try st.readAlloc(alloc, ce);
        defer alloc.free(c_raw);
        const c_u16: [*]const u16 = @ptrCast(@alignCast(c_raw.ptr));
        var row_tmp: [HIDDEN]f32 = undefined;
        for (0..(VOCAB_ACTIVE - CHAT_START)) |i| {
            for (0..HIDDEN) |c| row_tmp[c] = f32FromBf16(c_u16[i * HIDDEN + c]);
            if (qw_dst) |qw| {
                quantizeF32RowToMlxQ4G64(&row_tmp, qw + (CHAT_START + i) * u_row, qsc_dst.? + (CHAT_START + i) * g_row, qbi_dst.? + (CHAT_START + i) * g_row, HIDDEN);
            } else {
                quantizeF32RowToQ8_0(&row_tmp, q8_dst.? + (CHAT_START + i) * row_bytes, HIDDEN);
            }
        }
    }

    if (use_q8) {
        if (backend.cudaGguf) {
            try backend.cuda.writeDevice(q8_buf.?, 0, q8_host.?);
        }
        return DenseMat{ .w = q8_buf.? };
    }
    return DenseMat{ .w = qw_buf.?, .sc = qsc_buf.?, .bi = qbi_buf.?, .is_mlx_q4 = true };
}

/// Universal 4D standard Gaussian 256-centroid FP16 codebook (SQNR = 10.150 dB, 2 KB SRAM LUT).
const VQ4D_LUT256_F16 = [1024]u16{
    0x3598, 0x36B6, 0x33E4, 0x397D, 0x3C62, 0xB62E, 0xB9E1, 0x3CD8,
    0xBEF9, 0xAE9B, 0xB9FE, 0x0E11, 0x2F65, 0x3822, 0xC07B, 0xBDBC,
    0x3E15, 0xBF8A, 0x3C0C, 0x3A15, 0xB682, 0x3C77, 0xBD7D, 0x38A2,
    0x394B, 0x3D56, 0xBC5F, 0x3922, 0xBBCA, 0xB9C2, 0xBD35, 0xB76A,
    0x3EE3, 0xB760, 0x3FC9, 0x34DC, 0xBBFF, 0x33C7, 0x33BD, 0xBDEB,
    0x4108, 0xB84C, 0x39F3, 0x36E2, 0xB456, 0xBBD6, 0xA8AB, 0x3E4D,
    0xBB8D, 0xBFD7, 0x3EAF, 0x30E3, 0xB7FF, 0x4068, 0x3876, 0x3D67,
    0x304B, 0x3B5B, 0xB6A6, 0x38E2, 0x3FAB, 0xBE48, 0x33AD, 0xB888,
    0xBC91, 0xBA42, 0xB7DA, 0x3664, 0x2DB4, 0xA2C4, 0xB893, 0xB86E,
    0xB6D9, 0xBAD0, 0xBC1C, 0x39EE, 0x3F60, 0xBD84, 0xBC1B, 0xB87C,
    0x36F1, 0xC02F, 0xB860, 0xBB09, 0xBAA9, 0xC086, 0x36D4, 0xB9E9,
    0xBADE, 0xBBAC, 0xBF0D, 0x3DE6, 0xB72C, 0xC04E, 0xBE59, 0xB6B1,
    0xBCF3, 0x3DD5, 0xBA43, 0x3D18, 0xBFF6, 0xB98D, 0x330D, 0x39E5,
    0x3ECA, 0xBCF2, 0xB4FD, 0x38C8, 0x34D3, 0xB098, 0x3552, 0x3119,
    0xBFF2, 0x3896, 0xB718, 0x3A27, 0xB897, 0xB402, 0x275C, 0xB99C,
    0x3A21, 0xB92F, 0xBF4B, 0x3FAD, 0xBD8E, 0x3B20, 0x2B64, 0x2EFC,
    0x31BE, 0x336C, 0xB537, 0x3D15, 0xBAC3, 0xBEB3, 0xB866, 0xBC2B,
    0x35D8, 0x3F1F, 0x2C3E, 0x3A71, 0xBD93, 0xBC44, 0x36BD, 0xB313,
    0x3B27, 0xB906, 0x3D6D, 0x3D05, 0x3EA1, 0x373D, 0x3177, 0xAB51,
    0x3C09, 0x2D05, 0x373A, 0x3638, 0x3842, 0xBC0C, 0xB5D2, 0x3A08,
    0x38D8, 0xB999, 0x3E7B, 0x2F6F, 0xB618, 0x3B63, 0x3D92, 0xAF85,
    0xB2D7, 0x3BFC, 0x3430, 0x3D72, 0xB928, 0x39E0, 0x3C02, 0xBCB2,
    0xB54B, 0xB4C4, 0x3A8F, 0xBCC4, 0xB838, 0xB661, 0x37BA, 0xC0FB,
    0x3597, 0x36CC, 0x3DD3, 0xBA03, 0xBA81, 0xBC3E, 0x3DD1, 0xBEF3,
    0xBBC8, 0x3C95, 0x3938, 0xB862, 0x3BDC, 0xB527, 0xB91E, 0xBBC3,
    0xBED9, 0x3CA5, 0xBF4B, 0x39FA, 0xB39E, 0xBCC5, 0xC033, 0x35BA,
    0xB965, 0x3FF1, 0x3562, 0xA713, 0x3809, 0xBF36, 0x3533, 0x3CD8,
    0xB866, 0x3CD3, 0xBC19, 0xBEC8, 0x3EA6, 0xBBBD, 0xC016, 0x30F9,
    0xB985, 0x3DD2, 0x3EDE, 0x3C6A, 0xB748, 0x3B56, 0x2BC3, 0xAF63,
    0xB4DD, 0x343C, 0xBC0E, 0x39BA, 0xB8F4, 0xBC51, 0x35B4, 0xBCDB,
    0x365D, 0xB95C, 0xB80F, 0xB345, 0x2A9A, 0xBB3A, 0xB453, 0xBBCD,
    0xBFE6, 0xB8AA, 0x3EA7, 0xB09B, 0xBADF, 0xBFE6, 0x3844, 0x3EBF,
    0xBC77, 0xAFB7, 0x1F47, 0x34E9, 0x3E36, 0x3B25, 0xBDB7, 0x3DF2,
    0xBDB0, 0x3984, 0xB54E, 0x3FED, 0x3B8B, 0xB926, 0xBE6A, 0xBE74,
    0x3BAB, 0x3ACA, 0x39F7, 0xB29E, 0xBCC3, 0x3B00, 0xBC19, 0x20DF,
    0xB57F, 0x2D5E, 0x34F1, 0x3C22, 0x3636, 0x392B, 0xABC2, 0xB401,
    0xB9EC, 0x2C8F, 0xC070, 0x370D, 0x3CCB, 0x406C, 0x3B8F, 0x3B1A,
    0x39B6, 0xBDA2, 0xBEB6, 0xB830, 0x38AC, 0x37D4, 0xBC84, 0x3CC7,
    0x34F8, 0x3117, 0x403D, 0x3C9F, 0x3B58, 0x3269, 0xB803, 0xB460,
    0x2084, 0x4008, 0xBB7D, 0x3E1A, 0x3CC8, 0xB001, 0xBEA5, 0x391A,
    0x3F1E, 0x3C3E, 0xBA79, 0xB85D, 0x408A, 0xB6F2, 0xBC06, 0x3CB0,
    0x3EE4, 0xB6A3, 0xB061, 0xB856, 0xAA67, 0xBD40, 0x3CEE, 0x3D1E,
    0x3945, 0x38C5, 0xBC7C, 0xBBE6, 0x3B9C, 0xBC57, 0x3972, 0xB860,
    0x3A45, 0xC09C, 0x38E4, 0xB90B, 0xA793, 0xBD8A, 0x36A2, 0xB6BF,
    0xBFD4, 0xBD4A, 0x39DE, 0xBC80, 0xAD2C, 0x3EFC, 0x3C77, 0x3258,
    0xBDAF, 0x3876, 0x3D36, 0x297E, 0xBA58, 0xBC1D, 0x3CC8, 0xB776,
    0xBC9A, 0x381F, 0x4030, 0xBC34, 0x395C, 0xB70B, 0x3E66, 0xBE73,
    0x2E2B, 0x301F, 0x3824, 0xBEDF, 0xB6A0, 0x32CA, 0xB5ED, 0xBE40,
    0xB2B5, 0x3EDA, 0x3E22, 0xBC87, 0x345B, 0x3B7A, 0x3CF3, 0x3B12,
    0xB0FC, 0x3793, 0x32C6, 0xBB47, 0x3D48, 0x3726, 0xB992, 0xBF79,
    0x3EC5, 0xA705, 0xBD71, 0xBA56, 0xB99F, 0x3069, 0x3D93, 0x3A03,
    0xBA51, 0xB956, 0x3811, 0x3BDD, 0x3E35, 0x3071, 0xBAB1, 0x3514,
    0xB0B5, 0x39EF, 0xB8BC, 0xBA85, 0x38D9, 0x3471, 0x3985, 0x3D7D,
    0x32B0, 0xB426, 0xBECE, 0x3A73, 0xA8BF, 0xBBB2, 0xBC7D, 0xBA90,
    0x3A1F, 0x2276, 0x40D8, 0xB8DE, 0x3BEE, 0x3B56, 0xB5D5, 0x341F,
    0xA89E, 0xACBF, 0xBC9B, 0xBD28, 0x3605, 0x3B9A, 0xB553, 0xBE76,
    0xC096, 0x3CDB, 0xB657, 0xB772, 0xBB35, 0xBE76, 0x37B6, 0x36F9,
    0x3EA8, 0xBB4D, 0xB164, 0xBF6A, 0xA851, 0xBDE4, 0xBC63, 0xBF8B,
    0x3A5B, 0x303A, 0x360A, 0xB8AB, 0x372E, 0xB9C6, 0x3A3C, 0x40CE,
    0xB8E4, 0xB5DB, 0xB96D, 0xB44F, 0xB829, 0xB985, 0xC072, 0xBB19,
    0x36E6, 0x3362, 0x3C90, 0x33D4, 0x4046, 0x3B5C, 0x3C33, 0xA99C,
    0x3E80, 0x3F3C, 0x313B, 0xB7F7, 0xBA80, 0x3C32, 0x3987, 0x38D8,
    0xB918, 0xB9C6, 0xB94C, 0x4102, 0x3987, 0xBE2D, 0xAB99, 0x2912,
    0xBB58, 0xB090, 0xB72F, 0x3D9C, 0xBC8C, 0x2AFF, 0xBCBE, 0x3903,
    0xB2BC, 0xBFE1, 0xBBB3, 0x3CD8, 0x2EB5, 0x35B1, 0xBACF, 0xC117,
    0xB978, 0xB8D6, 0xB892, 0xBD3F, 0xB29E, 0xB5CA, 0xBD21, 0x2964,
    0xB452, 0x3DB5, 0xB944, 0xB2AF, 0xBE86, 0x35BC, 0xAF82, 0xBAA4,
    0x31F1, 0x407C, 0xB9B0, 0xBC60, 0xB465, 0xBD0A, 0x24B6, 0x3946,
    0xB558, 0xB591, 0xB4C1, 0x39DB, 0xBDCB, 0xB6C6, 0x37EB, 0x4007,
    0xC161, 0xB72D, 0xB46B, 0xB60F, 0xBE00, 0xBAC2, 0xB04F, 0xBFB0,
    0xBA54, 0x357C, 0xB831, 0xB171, 0x4042, 0x3CB6, 0xB4B5, 0x3A3F,
    0x31A8, 0x3C6C, 0x3999, 0xB8EC, 0x3396, 0xB886, 0x3C8C, 0xB8B2,
    0xB72D, 0x3853, 0x40E1, 0x2E94, 0x373B, 0xBF4B, 0x3CD7, 0x343C,
    0xB80E, 0xB78E, 0x3E47, 0x3FC6, 0xB370, 0x3AD4, 0xB9AA, 0x3EEE,
    0x393F, 0x3843, 0xBDA0, 0x2CF2, 0xB283, 0x3232, 0xB0AB, 0x2FDB,
    0x3C02, 0x3A15, 0x3F40, 0x3133, 0xB8EB, 0x3DC5, 0xB4AB, 0x3918,
    0x3DBD, 0xBD9D, 0x3DFB, 0xBC86, 0x3E5C, 0x3B0B, 0xC006, 0xAF19,
    0xC005, 0xBF68, 0xB21A, 0x30EE, 0x3C2A, 0xB8B0, 0xA1C1, 0xACB3,
    0xB1B6, 0xC0D3, 0x2CAA, 0x3509, 0x4153, 0x2A51, 0xB818, 0xB3E3,
    0xB87A, 0x37C4, 0x3C3B, 0x3E3C, 0x3818, 0xB36E, 0xBDF7, 0xB72D,
    0xBECF, 0x3E27, 0x37C9, 0x3C48, 0x3DF6, 0x3967, 0x3DA6, 0xBCFA,
    0xB42B, 0xBC64, 0x3C1F, 0x3541, 0x3589, 0x3BCE, 0xC075, 0x3C23,
    0xBE6E, 0xBBF7, 0xBE77, 0x357A, 0x37F8, 0x25BC, 0xADCE, 0xBCDD,
    0xAE89, 0x3E4D, 0x2EC8, 0xBC05, 0x3FB7, 0x3A23, 0x3D75, 0x3DAD,
    0x34FF, 0x3D9F, 0xBEA1, 0xB67F, 0x3BF1, 0x2DF3, 0x3854, 0xC0E3,
    0x3C67, 0x3C9A, 0x38B3, 0x3983, 0xA950, 0x33D1, 0x39AD, 0xB5CD,
    0x3C33, 0x3E6E, 0xBDEF, 0xBE33, 0x3B53, 0x3DBA, 0xAD00, 0x3F0F,
    0xB8FC, 0xBC79, 0xB2BC, 0xB481, 0xBF7A, 0xBD0C, 0xBCE4, 0xBC0C,
    0xC0F6, 0x363F, 0x3A9D, 0x3A45, 0xBD53, 0xBD6A, 0xB711, 0x3D1C,
    0x3BE5, 0x3F2D, 0x36CF, 0xBF3F, 0x355A, 0xB898, 0xB672, 0xBF9F,
    0x3652, 0xB015, 0xBA50, 0x373C, 0xBB63, 0x3354, 0x3767, 0xB67D,
    0x3B3B, 0xBCCC, 0xB573, 0xBBAB, 0xBEF6, 0x3E77, 0x3D20, 0xB48A,
    0x3F3F, 0xAAD1, 0x2DB4, 0x3B02, 0xB65A, 0x3CF0, 0xC106, 0xB1C2,
    0xBC1F, 0x3433, 0xBBB4, 0xBB77, 0x3D49, 0x3233, 0x3C60, 0x3A37,
    0x252D, 0xB4F6, 0x3B80, 0x3ADD, 0xBBC0, 0x3C1F, 0xB4CF, 0xBAD4,
    0x3C42, 0x3B0C, 0x9FF3, 0xBB68, 0xBA9A, 0xB938, 0x4039, 0x37E3,
    0x384C, 0xB87A, 0x33D1, 0x3CE8, 0x3EBA, 0xBA5E, 0x37D8, 0x3E9B,
    0xBD3F, 0x34F7, 0x375D, 0x3C3B, 0xB221, 0xB289, 0x3DF4, 0x30DF,
    0x3C0A, 0x3EA0, 0x3D55, 0xB878, 0x3C46, 0xC0B5, 0xBA68, 0x36BD,
    0x3AA0, 0xB10F, 0xB323, 0x3881, 0x2C3B, 0xB7AB, 0xBB0D, 0x3DFB,
    0xBF43, 0x3880, 0xB97E, 0xBF55, 0x385A, 0x32B1, 0xB9BD, 0x40E7,
    0xB696, 0xB963, 0x40A0, 0xBA41, 0x39CF, 0xBD63, 0xBD83, 0x3AD3,
    0x3697, 0xBD00, 0x40CB, 0x3966, 0x29F3, 0xBD82, 0xBAAB, 0x2B72,
    0x17B5, 0x38A5, 0xBB08, 0xAA34, 0xBD8A, 0xB499, 0x3ABF, 0xBBFA,
    0x313B, 0xBF67, 0x34D4, 0xC002, 0xBE64, 0x3728, 0x3F50, 0x3C93,
    0xB88A, 0x3BC8, 0x3772, 0x4127, 0xB77E, 0xB835, 0x3804, 0xA981,
    0x2EC4, 0xBE56, 0x3E10, 0xBAD5, 0x3C07, 0xBA47, 0xBBCF, 0x1DAB,
    0x401B, 0x3816, 0x31C3, 0xBD31, 0x376B, 0xBAD7, 0x38CA, 0x35BD,
    0x3155, 0x4176, 0x37D7, 0xB504, 0xBDA3, 0x4026, 0xB6CA, 0xABBE,
    0xC029, 0xB589, 0xBBED, 0x3DC3, 0xBA43, 0x38AB, 0xB501, 0x3A0D,
    0xBBA9, 0xB51E, 0xBDF5, 0xBF8A, 0x3C7F, 0xB483, 0x38CF, 0xBCFD,
    0xBB61, 0xBEEE, 0xBA4B, 0x31EB, 0xBC49, 0x3E09, 0xBDC4, 0xBA7F,
    0xBFE0, 0x3182, 0x380E, 0xB1B1, 0xB6B5, 0x36D4, 0xBE60, 0xB7C1,
    0x38E8, 0x3A72, 0x3A22, 0xBDAF, 0x4031, 0xB5F2, 0x3C34, 0xBA12,
    0xB7F2, 0x3C7B, 0x355A, 0xC087, 0xB8EB, 0x3505, 0xBE5E, 0x3EB2,
    0x3840, 0xB14C, 0xC10D, 0xAE7A, 0xAE1B, 0xB8FF, 0xB0D6, 0x30FB,
    0x38EA, 0x3C0E, 0x3D01, 0x400E, 0xBCB4, 0xB691, 0x3B57, 0x3422,
    0x3C4D, 0x38E8, 0xB3A1, 0x3C41, 0x3D24, 0x4053, 0xBAC5, 0x34DB,
    0x3686, 0xBBC9, 0x390C, 0xBDFA, 0x3B33, 0xBD50, 0xB776, 0x3FBE,
    0x3835, 0x3E9A, 0x2E87, 0xAF6E, 0xB941, 0xA15C, 0x3D98, 0xB834,
    0xBFBF, 0x389B, 0x3BA5, 0xBE32, 0x3435, 0xB785, 0x33F1, 0xB89A,
    0xB413, 0x40A0, 0xBC49, 0x31E4, 0x3CA8, 0xB0DB, 0x3C55, 0xB476,
    0xB7C4, 0x349A, 0x390E, 0x3578, 0x3D71, 0xBAF1, 0x3932, 0x371A,
    0x2C19, 0x3C00, 0x3809, 0x34C7, 0xB02C, 0xA483, 0x332E, 0x3FE9,
    0xBDB0, 0xB8BC, 0xB47D, 0xB953, 0xBE56, 0xBBCB, 0x3D2B, 0x3C4D,
    0x3D69, 0x33F8, 0x2D7B, 0x4004, 0xBCB0, 0x3FB0, 0x3487, 0xBD88,
    0x3553, 0x3EB8, 0x406F, 0x3492, 0x3950, 0x3D52, 0xB98D, 0xB7FA,
    0xBF20, 0x3477, 0xBF22, 0xB85B, 0xAFC4, 0x372E, 0x3F01, 0xBF75,
};

/// Complete Majorana-1 runtime state: compressed 24-layer experts in Metal RAM + on-demand embed.
pub const MajoranaState = struct {
    alloc: std.mem.Allocator,
    mc: *Context,
    t256_buf: *Buffer = undefined,
    tfull_e_buf: *Buffer = undefined,
    v1_s_luts: [4][128]f32 = undefined,
    layer_buf: [N_LAYERS]?*Buffer = @splat(null),
    layer_descs: [N_LAYERS]?*Buffer = @splat(null),
    // Experimental INKLING_VQ4D=1 (v0.1 VQ4D-u8 + v0.2 VQ2H hybrid modes 1/2/3)
    use_vq4d: bool = false,
    vq4d_lut: ?*Buffer = null,
    vq4d_buf: [N_LAYERS]?*Buffer = @splat(null),
    vq4d_signs: [N_LAYERS]?*Buffer = @splat(null),
    vq2_mode: [N_LAYERS]u32 = @splat(0),
    vq2_lut: [N_LAYERS]?*Buffer = @splat(null),
    // MoE scratch buffers (2.65 MB total for MAX_BATCH=8, TOP_K=8)
    x_rot_g: *Buffer = undefined,
    x_rot_u: *Buffer = undefined,
    z_g: *Buffer = undefined,
    z_u: *Buffer = undefined,
    h_rot: *Buffer = undefined,
    z_d: *Buffer = undefined,
    embed: MajoranaEmbed = undefined,

    pub fn loadCodebookAndEmbed(alloc: std.mem.Allocator, mc: *Context, dir_path: []const u8) !*MajoranaState {
        const self = try alloc.create(MajoranaState);
        errdefer alloc.destroy(self);
        self.* = .{ .alloc = alloc, .mc = mc };

        const cb_path = try std.fmt.allocPrintSentinel(alloc, "{s}/packed/experts/codebook.safetensors", .{dir_path}, 0);
        defer alloc.free(cb_path);
        var cb_st = try safetensors.SafetensorsBundle.openFile(alloc, cb_path, false, null);
        defer cb_st.deinit();

        // 1. v4cc.t256 + v1.e.k1..k4 (GPU buffers only needed on Metal trellis path)
        if (!backend.cudaGguf) {
            const t256_e = cb_st.get("v4cc.t256") orelse return error.MissingTensor;
            self.t256_buf = ops.alloc_buf(mc, 512 + 1024, "maj_t256") orelse return error.OutOfWiredBudget;
            const t256_ptr = ops.buf_ptr(self.t256_buf);
            try cb_st.readInto(t256_e, t256_ptr[0..512]);
            const t256_f16: [*]const f16 = @ptrCast(@alignCast(t256_ptr));
            const t256_f32: [*]f32 = @ptrCast(@alignCast(t256_ptr + 512));
            for (0..256) |i| t256_f32[i] = @floatCast(t256_f16[i]);

            self.tfull_e_buf = ops.alloc_buf(mc, 4 * 128 * 4, "maj_tfull_e") orelse return error.OutOfWiredBudget;
            const te_dst: [*]f32 = @ptrCast(@alignCast(ops.buf_ptr(self.tfull_e_buf)));
            for (1..5) |K| {
                var nb: [16]u8 = undefined;
                var tlo: [64]u8 = undefined;
                try cb_st.readInto(cb_st.get(try std.fmt.bufPrint(&nb, "v1.e.k{d}", .{K})) orelse return error.MissingTensor, &tlo);
                const full = buildV1FullLut(tlo);
                @memcpy(te_dst[(K - 1) * 128 .. K * 128], &full);

                try cb_st.readInto(cb_st.get(try std.fmt.bufPrint(&nb, "v1.s.k{d}", .{K})) orelse return error.MissingTensor, &tlo);
                self.v1_s_luts[K - 1] = buildV1FullLut(tlo);
            }
        } else {
            for (1..5) |K| {
                var nb: [16]u8 = undefined;
                var tlo: [64]u8 = undefined;
                try cb_st.readInto(cb_st.get(try std.fmt.bufPrint(&nb, "v1.s.k{d}", .{K})) orelse return error.MissingTensor, &tlo);
                self.v1_s_luts[K - 1] = buildV1FullLut(tlo);
            }
        }

        // 3. On-demand embed (~110.6 MB CPU)
        self.embed = try MajoranaEmbed.load(alloc, dir_path, self.v1_s_luts);

        // 4. MoE scratch (MAX_BATCH=128 on Metal, 8 on CUDA 8 GB VRAM)
        const moe_batch: usize = if (backend.cudaGguf) 8 else 128;
        self.x_rot_g = backend.allocScratch(mc, moe_batch * 8 * HIDDEN * 4, "maj_xrot_g") orelse return error.OutOfWiredBudget;
        self.x_rot_u = backend.allocScratch(mc, moe_batch * 8 * HIDDEN * 4, "maj_xrot_u") orelse return error.OutOfWiredBudget;
        self.z_g = backend.allocScratch(mc, moe_batch * 8 * INTER * 4, "maj_zg") orelse return error.OutOfWiredBudget;
        self.z_u = backend.allocScratch(mc, moe_batch * 8 * INTER * 4, "maj_zu") orelse return error.OutOfWiredBudget;
        self.h_rot = backend.allocScratch(mc, moe_batch * 8 * INTER * 4, "maj_hrot") orelse return error.OutOfWiredBudget;
        self.z_d = backend.allocScratch(mc, moe_batch * 8 * HIDDEN * 4, "maj_zd") orelse return error.OutOfWiredBudget;

        const c_getenv = struct {
            extern "c" fn getenv([*:0]const u8) ?[*:0]const u8;
        }.getenv;
        const env_vq4d = if (c_getenv("INKLING_VQ4D")) |v| (v[0] == '1') else false;
        if (backend.cudaGguf or env_vq4d) {
            self.use_vq4d = true;
            if (backend.cudaGguf) {
                self.vq4d_lut = backend.allocScratch(mc, 2048, "maj_vq4d_lut") orelse return error.OutOfWiredBudget;
                try backend.cuda.writeDevice(self.vq4d_lut.?, 0, std.mem.sliceAsBytes(&VQ4D_LUT256_F16));
            } else {
                self.vq4d_lut = ops.alloc_buf(mc, 2048, "maj_vq4d_lut") orelse return error.OutOfWiredBudget;
                @memcpy(ops.buf_ptr(self.vq4d_lut.?)[0..2048], std.mem.sliceAsBytes(&VQ4D_LUT256_F16));
            }
        }

        return self;
    }

    pub fn loadAllExpertLayers(self: *MajoranaState, dir_path: []const u8) !void {
        const FP4_LUT = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
        var total_bytes: usize = 0;
        var vq4d_disk_hits: usize = 0;
        const save_vq4d = blk_sv: {
            const c_getenv = struct {
                extern "c" fn getenv([*:0]const u8) ?[*:0]const u8;
            }.getenv;
            if (c_getenv("INKLING_VQ4D_SAVE")) |v| break :blk_sv (v[0] == '1');
            break :blk_sv false;
        };

        for (0..N_LAYERS) |L| {
            // Fast path: if pre-quantized `vq4d/L{L:02}.vq4d` + `L{L:02}.signs` exist on disk
            // (e.g. from scripts/quantize_vq4d.py or INKLING_VQ4D_SAVE=1), load directly in ~1.5s!
            if (self.use_vq4d) {
                const vqp = try std.fmt.allocPrintSentinel(self.alloc, "{s}/vq4d/L{d:0>2}.vq4d", .{ dir_path, L }, 0);
                defer self.alloc.free(vqp);
                const sgp = try std.fmt.allocPrintSentinel(self.alloc, "{s}/vq4d/L{d:0>2}.signs", .{ dir_path, L }, 0);
                defer self.alloc.free(sgp);
                const fd_vq = backend.openRead(vqp.ptr);
                if (fd_vq >= 0) {
                    defer backend.closeFd(fd_vq);
                    const fd_sg = backend.openRead(sgp.ptr);
                    if (fd_sg >= 0) {
                        defer backend.closeFd(fd_sg);
                        const n_exp: usize = 128;
                        const s_sz: usize = n_exp * INTER * (HIDDEN / 128) * 2;
                        var hdr: [16]u8 = undefined;
                        try backend.preadExact(fd_vq, &hdr, 16, 0);
                        const is_vq2h = std.mem.eql(u8, hdr[0..4], "VQ2H");
                        const mode: u32 = if (is_vq2h) std.mem.readInt(u32, hdr[4..8], .little) else 0;
                        const lut_bytes: usize = if (is_vq2h) std.mem.readInt(u32, hdr[8..12], .little) else 0;
                        const data_off: usize = if (is_vq2h) (16 + lut_bytes) else 0;
                        const w_sz: usize = if (mode == 3 or mode == 4)
                            (n_exp * INTER * (HIDDEN / 32) * 4)
                        else
                            (n_exp * INTER * (HIDDEN / 16) * 4);
                        const h_sz: usize = if (mode == 1)
                            (n_exp * INTER * (HIDDEN / 128) * 4)
                        else if (mode == 2 or mode == 4)
                            (n_exp * INTER * (HIDDEN / 128) * 8)
                        else if (mode == 5)
                            (n_exp * INTER * (HIDDEN / 128) * 16)
                        else
                            0;
                        const vq_bytes: usize = 3 * (w_sz + h_sz + s_sz);
                        const signs_bytes: usize = n_exp * 3 * (288 + 144);
                        if (backend.cudaGguf) {
                            const vq_buf = backend.allocScratch(self.mc, vq_bytes, "maj_vq4d_layer") orelse return error.OutOfWiredBudget;
                            const sbuf = backend.allocScratch(self.mc, signs_bytes, "maj_vq4d_signs") orelse return error.OutOfWiredBudget;
                            if (is_vq2h and lut_bytes > 0) {
                                const lbuf = backend.allocScratch(self.mc, lut_bytes, "maj_vq2_lut") orelse return error.OutOfWiredBudget;
                                const ltmp = try self.alloc.alloc(u8, lut_bytes);
                                defer self.alloc.free(ltmp);
                                try backend.preadExact(fd_vq, ltmp.ptr, lut_bytes, 16);
                                try backend.cuda.writeDevice(lbuf, 0, ltmp);
                                self.vq2_lut[L] = lbuf;
                            }
                            const chunk_sz: usize = 16 * 1024 * 1024;
                            const tmp = try self.alloc.alloc(u8, chunk_sz);
                            defer self.alloc.free(tmp);
                            var off: usize = 0;
                            while (off < vq_bytes) {
                                const take = @min(chunk_sz, vq_bytes - off);
                                try backend.preadExact(fd_vq, tmp.ptr, take, data_off + off);
                                try backend.cuda.writeDevice(vq_buf, off, tmp[0..take]);
                                off += take;
                            }
                            try backend.preadExact(fd_sg, tmp.ptr, signs_bytes, 0);
                            try backend.cuda.writeDevice(sbuf, 0, tmp[0..signs_bytes]);
                            self.layer_descs[L] = sbuf; // unused by CUDA VQ4D kernels
                            self.vq4d_buf[L] = vq_buf;
                            self.vq4d_signs[L] = sbuf;
                            self.vq2_mode[L] = mode;
                            total_bytes += vq_bytes + signs_bytes + lut_bytes;
                            vq4d_disk_hits += 1;
                            continue;
                        }
                        const vq_buf = ops.alloc_buf(self.mc, vq_bytes, "maj_vq4d_layer") orelse return error.OutOfWiredBudget;
                        const sbuf = ops.alloc_buf(self.mc, signs_bytes, "maj_vq4d_signs") orelse return error.OutOfWiredBudget;
                        const dbuf = ops.alloc_buf(self.mc, n_exp * 3 * @sizeOf(MajoranaExpertDesc), "maj_vq4d_desc") orelse return error.OutOfWiredBudget;
                        if (is_vq2h and lut_bytes > 0) {
                            const lbuf = ops.alloc_buf(self.mc, lut_bytes, "maj_vq2_lut") orelse return error.OutOfWiredBudget;
                            try backend.preadExact(fd_vq, ops.buf_ptr(lbuf), lut_bytes, 16);
                            self.vq2_lut[L] = lbuf;
                        }
                        try backend.preadExact(fd_vq, ops.buf_ptr(vq_buf), vq_bytes, data_off);
                        try backend.preadExact(fd_sg, ops.buf_ptr(sbuf), signs_bytes, 0);
                        const descs: [*]MajoranaExpertDesc = @ptrCast(@alignCast(ops.buf_ptr(dbuf)));
                        var wscales: [n_exp * 3]f32 = @splat(1.0);
                        _ = backend.preadSome(fd_sg, @ptrCast(&wscales), wscales.len * 4, signs_bytes);
                        var scurs: usize = 0;
                        for (0..n_exp) |eid| {
                            for (0..3) |p_idx| {
                                const su_len: usize = if (p_idx == 2) (INTER / 8) else (HIDDEN / 8);
                                const sv_len: usize = if (p_idx == 2) (HIDDEN / 8) else (INTER / 8);
                                descs[eid * 3 + p_idx] = .{
                                    .trellis_off = 0,
                                    .wg_off = 0,
                                    .su_off = @intCast(scurs),
                                    .sv_off = @intCast(scurs + su_len),
                                    .wscale = wscales[eid * 3 + p_idx],
                                    .kind = 0,
                                    .tbits = 0,
                                    .words_per_tile = 0,
                                };
                                scurs += su_len + sv_len;
                            }
                        }
                        self.layer_descs[L] = dbuf;
                        self.vq4d_buf[L] = vq_buf;
                        self.vq4d_signs[L] = sbuf;
                        self.vq2_mode[L] = mode;
                        total_bytes += vq_bytes + signs_bytes + lut_bytes;
                        vq4d_disk_hits += 1;
                        continue;
                    }
                }
            }
            if (backend.cudaGguf) return error.MissingVq4dLayer;
            const lp = try std.fmt.allocPrintSentinel(self.alloc, "{s}/packed/experts/L{d:0>2}.safetensors", .{ dir_path, L }, 0);
            defer self.alloc.free(lp);
            var st = try safetensors.SafetensorsBundle.openFile(self.alloc, lp, false, null);
            defer st.deinit();

            const hdr_json = try readStMetadataJson(self.alloc, lp);
            defer self.alloc.free(hdr_json);
            const parsed = try std.json.parseFromSlice(std.json.Value, self.alloc, hdr_json, .{});
            defer parsed.deinit();
            const meta = parsed.value.object.get("__metadata__").?.object;
            const groups_str = meta.get("groups").?.string;
            const fp4_str = if (meta.get("fp4")) |v| v.string else "[]";

            const g_parsed = try std.json.parseFromSlice(std.json.Value, self.alloc, groups_str, .{});
            defer g_parsed.deinit();
            const fp4_parsed = try std.json.parseFromSlice(std.json.Value, self.alloc, fp4_str, .{});
            defer fp4_parsed.deinit();

            // Pass 1: compute total aligned byte size for this layer's unified Metal buffer
            var layer_bytes: usize = 0;
            for (g_parsed.value.array.items) |gval| {
                const proj = gval.object.get("proj").?.string;
                const code = gval.object.get("code").?.string;
                var nb: [64]u8 = undefined;
                const eids_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.e_ids", .{ proj, code })) orelse return error.MissingTensor;
                const tr_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.trellis", .{ proj, code })) orelse return error.MissingTensor;
                const wg_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.wave_gamma", .{ proj, code })) orelse return error.MissingTensor;
                const su_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.su_bits", .{ proj, code })) orelse return error.MissingTensor;
                const sv_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.sv_bits", .{ proj, code })) orelse return error.MissingTensor;
                _ = eids_e;
                layer_bytes = std.mem.alignForward(usize, layer_bytes, 64) + @as(usize, @intCast(tr_e.nbytes));
                layer_bytes = std.mem.alignForward(usize, layer_bytes, 64) + @as(usize, @intCast(wg_e.nbytes));
                layer_bytes = std.mem.alignForward(usize, layer_bytes, 64) + @as(usize, @intCast(su_e.nbytes));
                layer_bytes = std.mem.alignForward(usize, layer_bytes, 64) + @as(usize, @intCast(sv_e.nbytes));
            }
            for (fp4_parsed.value.array.items) |fval| {
                const proj = fval.object.get("proj").?.string;
                const m_r: usize = if (std.mem.eql(u8, proj, "down")) HIDDEN else INTER;
                const n_c: usize = if (std.mem.eql(u8, proj, "down")) INTER else HIDDEN;
                layer_bytes = std.mem.alignForward(usize, layer_bytes, 64) + m_r * (n_c / 32) * 34;
            }

            const lbuf = ops.alloc_buf(self.mc, layer_bytes, "maj_layer") orelse return error.OutOfWiredBudget;
            self.layer_buf[L] = lbuf;
            const lptr = ops.buf_ptr(lbuf);
            total_bytes += layer_bytes;

            const dbuf = ops.alloc_buf(self.mc, N_EXP * 3 * @sizeOf(MajoranaExpertDesc), "maj_descs") orelse return error.OutOfWiredBudget;
            self.layer_descs[L] = dbuf;
            const descs: [*]MajoranaExpertDesc = @ptrCast(@alignCast(ops.buf_ptr(dbuf)));
            @memset(descs[0 .. N_EXP * 3], MajoranaExpertDesc{});

            // Pass 2: read tensors directly into lbuf and populate descs
            var cursor: usize = 0;
            for (g_parsed.value.array.items) |gval| {
                const proj = gval.object.get("proj").?.string;
                const code = gval.object.get("code").?.string;
                const p_idx = try projIndex(proj);
                const is_v4 = parseV4Tbits(code) != null;
                const tbits: u16 = if (is_v4) parseV4Tbits(code).? else parseV1K(code).?;
                const steps: u32 = if (is_v4) 64 else 256;
                const wpt: u16 = @intCast((steps * @as(u32, tbits) + 15) / 16);

                var nb: [64]u8 = undefined;
                const eids_raw = try st.readAlloc(self.alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.e_ids", .{ proj, code })) orelse return error.MissingTensor);
                defer self.alloc.free(eids_raw);
                const ws_raw = try st.readAlloc(self.alloc, st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.wscale", .{ proj, code })) orelse return error.MissingTensor);
                defer self.alloc.free(ws_raw);

                const tr_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.trellis", .{ proj, code })) orelse return error.MissingTensor;
                const wg_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.wave_gamma", .{ proj, code })) orelse return error.MissingTensor;
                const su_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.su_bits", .{ proj, code })) orelse return error.MissingTensor;
                const sv_e = st.get(try std.fmt.bufPrint(&nb, "{s}.{s}.sv_bits", .{ proj, code })) orelse return error.MissingTensor;

                cursor = std.mem.alignForward(usize, cursor, 64);
                const tr_base = cursor;
                try st.readInto(tr_e, lptr[cursor .. cursor + @as(usize, @intCast(tr_e.nbytes))]);
                cursor += @intCast(tr_e.nbytes);

                cursor = std.mem.alignForward(usize, cursor, 64);
                const wg_base = cursor;
                try st.readInto(wg_e, lptr[cursor .. cursor + @as(usize, @intCast(wg_e.nbytes))]);
                cursor += @intCast(wg_e.nbytes);

                cursor = std.mem.alignForward(usize, cursor, 64);
                const su_base = cursor;
                try st.readInto(su_e, lptr[cursor .. cursor + @as(usize, @intCast(su_e.nbytes))]);
                cursor += @intCast(su_e.nbytes);

                cursor = std.mem.alignForward(usize, cursor, 64);
                const sv_base = cursor;
                try st.readInto(sv_e, lptr[cursor .. cursor + @as(usize, @intCast(sv_e.nbytes))]);
                cursor += @intCast(sv_e.nbytes);

                const n_e = ws_raw.len / 4;
                const ws_f32: [*]const f32 = @ptrCast(@alignCast(ws_raw.ptr));
                const tr_stride = @as(usize, @intCast(tr_e.nbytes)) / n_e;
                const wg_stride = @as(usize, @intCast(wg_e.nbytes)) / n_e;
                const su_stride = @as(usize, @intCast(su_e.nbytes)) / n_e;
                const sv_stride = @as(usize, @intCast(sv_e.nbytes)) / n_e;

                for (0..n_e) |i| {
                    const eid: usize = if (eids_raw.len == n_e)
                        eids_raw[i]
                    else if (eids_raw.len == n_e * 2)
                        @as([*]const u16, @ptrCast(@alignCast(eids_raw.ptr)))[i]
                    else if (eids_raw.len == n_e * 4)
                        @intCast(@as([*]const i32, @ptrCast(@alignCast(eids_raw.ptr)))[i])
                    else
                        @intCast(@as([*]const i64, @ptrCast(@alignCast(eids_raw.ptr)))[i]);

                    descs[eid * 3 + p_idx] = .{
                        .trellis_off = @intCast(tr_base + i * tr_stride),
                        .wg_off = @intCast(wg_base + i * wg_stride),
                        .su_off = @intCast(su_base + i * su_stride),
                        .sv_off = @intCast(sv_base + i * sv_stride),
                        .wscale = ws_f32[i],
                        .kind = if (is_v4) 0 else 1,
                        .tbits = tbits,
                        .words_per_tile = wpt,
                    };
                }
            }

            // Dequantize the rare FP4 outlier projections (only 8 across all 24 layers!) into Q8_0 inside lbuf
            for (fp4_parsed.value.array.items) |fval| {
                const proj = fval.object.get("proj").?.string;
                const eid: usize = @intCast(fval.object.get("e").?.integer);
                const p_idx = try projIndex(proj);
                const m_r: usize = if (p_idx == 2) HIDDEN else INTER;
                const n_c: usize = if (p_idx == 2) INTER else HIDDEN;

                var nb: [64]u8 = undefined;
                const codes = try st.readAlloc(self.alloc, st.get(try std.fmt.bufPrint(&nb, "fp4.{s}.{d}.codes", .{ proj, eid })) orelse return error.MissingTensor);
                defer self.alloc.free(codes);
                const scales = try st.readAlloc(self.alloc, st.get(try std.fmt.bufPrint(&nb, "fp4.{s}.{d}.scales", .{ proj, eid })) orelse return error.MissingTensor);
                defer self.alloc.free(scales);
                const amax_raw = try st.readAlloc(self.alloc, st.get(try std.fmt.bufPrint(&nb, "fp4.{s}.{d}.amax", .{ proj, eid })) orelse return error.MissingTensor);
                defer self.alloc.free(amax_raw);
                const amax_p: [*]const f32 = @ptrCast(@alignCast(amax_raw.ptr));
                const mult_e = st.get(try std.fmt.bufPrint(&nb, "fp4.{s}.{d}.mult", .{ proj, eid }));
                const mult_raw = if (mult_e) |me| try st.readAlloc(self.alloc, me) else &[_]u8{};
                defer if (mult_e != null) self.alloc.free(mult_raw);
                const mult_p: [*]const f32 = if (mult_e != null) @ptrCast(@alignCast(mult_raw.ptr)) else undefined;

                cursor = std.mem.alignForward(usize, cursor, 64);
                const q8_off = cursor;
                const row_bytes = (n_c / 32) * 34;
                const row_f32 = try self.alloc.alloc(f32, n_c);
                defer self.alloc.free(row_f32);
                const half_n = n_c / 2;
                const sc_cols = n_c / 16;

                const amax_is_scalar = (amax_raw.len == 4);
                const mult_is_scalar = (mult_e != null and mult_raw.len == 4);
                const mult_scalar: f32 = if (mult_is_scalar) mult_p[0] else 1.0;

                for (0..m_r) |r| {
                    const row_am = (if (amax_is_scalar) amax_p[0] else amax_p[r]) / 2688.0;
                    for (0..half_n) |c2| {
                        const byte = codes[r * half_n + c2];
                        const lo = byte & 0x0F;
                        const hi = (byte >> 4) & 0x0F;
                        const sc0 = f8e4m3ToF32(scales[r * sc_cols + (c2 * 2) / 16]) * row_am;
                        const sc1 = f8e4m3ToF32(scales[r * sc_cols + (c2 * 2 + 1) / 16]) * row_am;
                        const v0 = (if ((lo & 8) != 0) -FP4_LUT[lo & 7] else FP4_LUT[lo & 7]) * sc0;
                        const v1 = (if ((hi & 8) != 0) -FP4_LUT[hi & 7] else FP4_LUT[hi & 7]) * sc1;
                        row_f32[c2 * 2] = if (mult_e != null) (if (mult_is_scalar) v0 * mult_scalar else v0 * mult_p[r * n_c + c2 * 2]) else v0;
                        row_f32[c2 * 2 + 1] = if (mult_e != null) (if (mult_is_scalar) v1 * mult_scalar else v1 * mult_p[r * n_c + c2 * 2 + 1]) else v1;
                    }
                    quantizeF32RowToQ8_0(row_f32.ptr, lptr + cursor + r * row_bytes, n_c);
                }
                cursor += m_r * row_bytes;

                descs[eid * 3 + p_idx] = .{
                    .trellis_off = @intCast(q8_off),
                    .wscale = 1.0,
                    .kind = 2,
                };
            }

            if (self.use_vq4d) {
                const n_exp: usize = 128;
                const w_sz: usize = n_exp * INTER * (HIDDEN / 16) * 4;
                const s_sz: usize = n_exp * INTER * (HIDDEN / 128) * 2;
                const vq_bytes: usize = 3 * (w_sz + s_sz);
                const vq_buf = ops.alloc_buf(self.mc, vq_bytes, "maj_vq4d_layer") orelse return error.OutOfWiredBudget;

                // GPU repack trellis -> VQ4D-u8 AoSoA16
                const cmd = ops.cmd_begin(self.mc) orelse return error.MetalCmdFailed;
                ops.cmd_majorana_repack_vq4d(cmd, lbuf, dbuf, self.t256_buf, self.tfull_e_buf, self.vq4d_lut.?, vq_buf, HIDDEN, INTER, @intCast(n_exp));
                var cerr: c_int = 0;
                _ = ops.cmd_commit_and_wait(cmd, &cerr);
                if (cerr != 0) return error.MetalCmdFailed;

                // Compact su/sv sign bits into tiny ~166 KB buffer so we can free the 195 MiB trellis lbuf!
                const signs_bytes: usize = n_exp * 3 * (288 + 144);
                const sbuf = ops.alloc_buf(self.mc, signs_bytes, "maj_vq4d_signs") orelse return error.OutOfWiredBudget;
                const sptr = ops.buf_ptr(sbuf);
                @memset(sptr[0..signs_bytes], 0xFF);
                var scurs: usize = 0;
                for (0..n_exp) |eid| {
                    for (0..3) |p_idx| {
                        const d = &descs[eid * 3 + p_idx];
                        const su_len: usize = if (p_idx == 2) (INTER / 8) else (HIDDEN / 8);
                        const sv_len: usize = if (p_idx == 2) (HIDDEN / 8) else (INTER / 8);
                        if (d.kind != 2) {
                            @memcpy(sptr[scurs .. scurs + su_len], lptr[d.su_off .. d.su_off + su_len]);
                            d.su_off = @intCast(scurs);
                            scurs += su_len;
                            @memcpy(sptr[scurs .. scurs + sv_len], lptr[d.sv_off .. d.sv_off + sv_len]);
                            d.sv_off = @intCast(scurs);
                            scurs += sv_len;
                        } else {
                            d.su_off = @intCast(scurs);
                            scurs += su_len;
                            d.sv_off = @intCast(scurs);
                            scurs += sv_len;
                        }
                    }
                }
                ops.free_buf(self.mc, lbuf);
                self.layer_buf[L] = null;
                self.vq4d_buf[L] = vq_buf;
                self.vq4d_signs[L] = sbuf;
                total_bytes = total_bytes - layer_bytes + vq_bytes + signs_bytes;
                if (comptime @import("builtin").os.tag != .windows) {
                    if (save_vq4d) {
                    const vq_dir = try std.fmt.allocPrintSentinel(self.alloc, "{s}/vq4d", .{dir_path}, 0);
                    defer self.alloc.free(vq_dir);
                    _ = std.c.mkdir(vq_dir.ptr, 0o755);
                    const vqp = try std.fmt.allocPrintSentinel(self.alloc, "{s}/vq4d/L{d:0>2}.vq4d", .{ dir_path, L }, 0);
                    defer self.alloc.free(vqp);
                    const sgp = try std.fmt.allocPrintSentinel(self.alloc, "{s}/vq4d/L{d:0>2}.signs", .{ dir_path, L }, 0);
                    defer self.alloc.free(sgp);
                    const fw = std.c.open(vqp.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
                    if (fw >= 0) {
                        defer _ = std.c.close(fw);
                        var off: usize = 0;
                        const p = ops.buf_ptr(vq_buf);
                        while (off < vq_bytes) {
                            const n = std.c.write(fw, p + off, @min(vq_bytes - off, 64 * 1024 * 1024));
                            if (n <= 0) break;
                            off += @intCast(n);
                        }
                    }
                    const fs = std.c.open(sgp.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
                    if (fs >= 0) {
                        defer _ = std.c.close(fs);
                        _ = std.c.write(fs, sptr, signs_bytes);
                        var wscales: [n_exp * 3]f32 = undefined;
                        for (0..n_exp * 3) |i| wscales[i] = descs[i].wscale;
                        _ = std.c.write(fs, @ptrCast(&wscales), wscales.len * 4);
                    }
                }
                }
            }
        }
        std.debug.print("[majorana] pinned 24/24 {s} expert layers ({d:.2} GiB wired, vq4d_disk={d}/24)\n", .{
            if (self.use_vq4d) "VQ4D-u8 AoSoA16" else "packed",
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0),
            vq4d_disk_hits,
        });
    }

    pub fn encodeMoe(
        self: *const MajoranaState,
        cmd: *Command,
        layer: usize,
        B: usize,
        router_ids: *Buffer,
        router_w: *Buffer,
        group_meta: ?*Buffer,
        ffn_normed: *Buffer,
        moe_out: *Buffer,
        gate_cap: f32,
        up_cap: f32,
    ) void {
        if (self.use_vq4d) {
            const vq_mode = self.vq2_mode[layer];
            const lut_buf = self.vq2_lut[layer] orelse self.vq4d_lut.?;
            if (vq_mode == 0) {
                ops.cmd_majorana_vq4d_moe_top8_b(
                    cmd,
                    self.vq4d_buf[layer].?,
                    self.vq4d_signs[layer].?,
                    self.layer_descs[layer].?,
                    lut_buf,
                    router_ids,
                    router_w,
                    group_meta,
                    ffn_normed,
                    self.x_rot_g,
                    self.x_rot_u,
                    self.z_g,
                    self.z_u,
                    self.h_rot,
                    self.z_d,
                    moe_out,
                    HIDDEN,
                    INTER,
                    8,
                    @intCast(B),
                    gate_cap,
                    up_cap,
                );
            } else {
                ops.cmd_majorana_vq2_moe_top8_b(
                    cmd,
                    self.vq4d_buf[layer].?,
                    self.vq4d_signs[layer].?,
                    self.layer_descs[layer].?,
                    lut_buf,
                    router_ids,
                    router_w,
                    group_meta,
                    ffn_normed,
                    self.x_rot_g,
                    self.x_rot_u,
                    self.z_g,
                    self.z_u,
                    self.h_rot,
                    self.z_d,
                    moe_out,
                    HIDDEN,
                    INTER,
                    8,
                    @intCast(B),
                    gate_cap,
                    up_cap,
                    vq_mode,
                );
            }
            return;
        }
        if (backend.cudaGguf) return;
        ops.cmd_majorana_moe_top8_b(
            cmd,
            self.layer_buf[layer].?,
            self.layer_descs[layer].?,
            self.t256_buf,
            self.tfull_e_buf,
            router_ids,
            router_w,
            group_meta,
            ffn_normed,
            self.x_rot_g,
            self.x_rot_u,
            self.z_g,
            self.z_u,
            self.h_rot,
            self.z_d,
            moe_out,
            HIDDEN,
            INTER,
            8,
            @intCast(B),
            gate_cap,
            up_cap,
        );
    }

    pub fn deinit(self: *MajoranaState) void {
        self.embed.deinit();
        self.alloc.destroy(self);
    }
};
