const std = @import("std");

pub const SamplerConfig = struct {
    temperature: f32 = 0.0, // <= 0.0 -> exact greedy argmax
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    seed: u64 = 0x9E3779B97F4A7C15,
};

pub fn maskOffset(cfg: SamplerConfig) ?f32 {
    if (!(cfg.temperature > 0 and cfg.min_p > 0) or cfg.repeat_penalty != 1 or cfg.presence_penalty != 0) return null;
    const offset = @max(cfg.temperature, 1e-4) * @log(@min(cfg.min_p, 1));
    return if (std.math.isFinite(offset)) offset else null;
}

pub const CandidateMask = struct { words: []const u32, best: u32 };

const MaskIter = struct {
    word: usize = 0,
    bits: u32 = 0,
    fn next(it: *MaskIter, words: []const u32) ?usize {
        while (it.bits == 0) {
            if (it.word >= words.len) return null;
            it.bits = words[it.word];
            it.word += 1;
        }
        const bit = @ctz(it.bits);
        it.bits &= it.bits - 1;
        return (it.word - 1) * 32 + bit;
    }
};

const Cand = struct {
    id: u32,
    prob: f32,
};

fn nextUniformF32(state: *u64) f32 {
    var x = state.*;
    if (x == 0) x = 0x9E3779B97F4A7C15;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state.* = x;
    const u = (x *% 0x2545F4914F6CDD1D) >> 40; // 24-bit mantissa
    return @as(f32, @floatFromInt(u)) / @as(f32, 1 << 24);
}

const BITSET_WORDS: usize = 262144 / 64; // 32 KiB stack bitset covering vocab up to 262,144

inline fn applyRepPenalty(val: f32, rep_pen: f32) f32 {
    return if (val > 0.0) (val / rep_pen) else (val * rep_pen);
}

inline fn applyPenalties(val: f32, rep_pen: f32, pres_pen: f32) f32 {
    var v = if (pres_pen != 0.0) (val - pres_pen) else val;
    if (rep_pen != 1.0) v = applyRepPenalty(v, rep_pen);
    return v;
}

inline fn isInBitset(bits: *const [BITSET_WORDS]u64, tid: usize) bool {
    const w = tid >> 6;
    if (w >= BITSET_WORDS) return false;
    return ((bits[w] >> @as(u6, @truncate(tid))) & 1) != 0;
}

/// O(V + R + K log K) for K surviving candidates, nucleus (`top_p`) + `min_p` + `repeat_penalty` sampler over 200K vocab.
/// Uses O(1) bitset lookup for `repeat_penalty` and a 256-entry stack buffer (zero heap allocs in common case).
pub fn sampleLogits(
    alloc: std.mem.Allocator,
    logits: []const f32,
    recent_tokens: []const u32,
    cfg: SamplerConfig,
    rng_state: *u64,
) !u32 {
    var scratch: Scratch = .{};
    defer scratch.deinit(alloc);
    return scratch.sample(alloc, logits, recent_tokens, cfg, rng_state);
}

pub const Scratch = struct {
    candidates: std.ArrayListUnmanaged(Cand) = .empty,

    pub fn deinit(self: *Scratch, alloc: std.mem.Allocator) void {
        self.candidates.deinit(alloc);
        self.* = .{};
    }

    pub fn sample(
        self: *Scratch,
        alloc: std.mem.Allocator,
        logits: []const f32,
        recent_tokens: []const u32,
        cfg: SamplerConfig,
        rng_state: *u64,
    ) !u32 {
        return self.sampleWithMask(alloc, logits, recent_tokens, cfg, rng_state, null);
    }

    pub fn sampleWithMask(
        self: *Scratch,
        alloc: std.mem.Allocator,
        logits: []const f32,
        recent_tokens: []const u32,
        cfg: SamplerConfig,
        rng_state: *u64,
        candidate: ?CandidateMask,
    ) !u32 {
        if (logits.len == 0) return 0;

        const has_pen = (cfg.repeat_penalty != 1.0 or cfg.presence_penalty != 0.0) and recent_tokens.len > 0;
        var rep_bits: [BITSET_WORDS]u64 = undefined;
        if (has_pen) {
            @memset(&rep_bits, 0);
            for (recent_tokens) |rt| {
                const w: usize = @as(usize, rt) >> 6;
                if (w < BITSET_WORDS) {
                    rep_bits[w] |= (@as(u64, 1) << @as(u6, @truncate(rt)));
                }
            }
        }

        // 1. Find max logit (O(V + R))
        var best_id: u32 = 0;
        var max_val: f32 = -std.math.inf(f32);
        const mask = if (candidate) |m| blk: {
            if (m.best >= logits.len or m.words.len != (logits.len + 31) / 32 or maskOffset(cfg) == null) break :blk null;
            if (m.words[m.best / 32] & (@as(u32, 1) << @as(u5, @truncate(m.best))) == 0) break :blk null;
            break :blk candidate;
        } else null;
        if (mask) |m| {
            best_id = m.best;
            max_val = logits[best_id];
        } else if (has_pen) {
            for (logits, 0..) |raw, i| {
                const v = if (isInBitset(&rep_bits, i)) applyPenalties(raw, cfg.repeat_penalty, cfg.presence_penalty) else raw;
                if (v > max_val) {
                    max_val = v;
                    best_id = @intCast(i);
                }
            }
        } else {
            // Most blocks cannot beat the running maximum. Revisit only winning
            // blocks in token order to preserve the first ID on ties.
            var base: usize = 0;
            while (base + 16 <= logits.len) : (base += 16) {
                const block: @Vector(16, f32) = logits[base..][0..16].*;
                if (!@reduce(.Or, block > @as(@Vector(16, f32), @splat(max_val)))) continue;
                for (logits[base..][0..16], base..) |v, i| {
                    if (v > max_val) {
                        max_val = v;
                        best_id = @intCast(i);
                    }
                }
            }
            for (logits[base..], base..) |v, i| {
                if (v > max_val) {
                    max_val = v;
                    best_id = @intCast(i);
                }
            }
        }
        if (cfg.temperature <= 0.0) return best_id;

        // 2. Collect candidates above min_p threshold into stack buffer (spill to heap only if > 256)
        const temp = @max(cfg.temperature, 1e-4);
        const inv_t = 1.0 / temp;
        const eff_min_p = std.math.clamp(cfg.min_p, 0.0, 1.0);
        const logit_floor = if (eff_min_p == 0) -std.math.inf(f32) else max_val + temp * @log(eff_min_p);
        var stack_cands: [256]Cand = undefined;
        var n_stack: usize = 0;
        const heap_cands = &self.candidates;
        heap_cands.clearRetainingCapacity();
        var use_heap = false;

        var mass: f64 = 0;
        var it: MaskIter = .{};
        var index: usize = 0;
        const sparse = mask == null and eff_min_p > 0;
        inline for (.{ false, true }) |skip_blocks| {
            if (skip_blocks == sparse) {
                while (index < logits.len) {
                    // Reject a whole block only when no penalty can promote a token.
                    // Keep the scalar path for dense distributions and the partial tail.
                    if (skip_blocks and index % 16 == 0) {
                        while (index + 16 <= logits.len) : (index += 16) {
                            if (has_pen and index / 64 < BITSET_WORDS and rep_bits[index / 64] != 0) break;
                            const block: @Vector(16, f32) = logits[index..][0..16].*;
                            if (@reduce(.Or, block >= @as(@Vector(16, f32), @splat(logit_floor)))) break;
                        }
                        if (index == logits.len) break;
                    }
                    const i = if (skip_blocks) index else if (mask) |m| it.next(m.words) orelse break else index;
                    if (i >= logits.len) break;
                    index = i + 1;
                    const raw = logits[i];
                    const v = if (has_pen and isInBitset(&rep_bits, i)) applyPenalties(raw, cfg.repeat_penalty, cfg.presence_penalty) else raw;
                    if (v >= logit_floor) {
                        const x = (v - max_val) * inv_t;
                        if (x <= -104) continue; // exp(-104) rounds to zero in f32
                        const c = Cand{
                            .id = @intCast(i),
                            .prob = @exp(x),
                        };
                        if (eff_min_p == 0) mass += c.prob;
                        if (!use_heap) {
                            if (n_stack < stack_cands.len) {
                                stack_cands[n_stack] = c;
                                n_stack += 1;
                            } else {
                                try heap_cands.ensureTotalCapacity(alloc, 512);
                                heap_cands.appendSliceAssumeCapacity(stack_cands[0..n_stack]);
                                try heap_cands.append(alloc, c);
                                use_heap = true;
                            }
                        } else {
                            try heap_cands.append(alloc, c);
                        }
                    }
                }
            }
        }
        var cands = if (use_heap) heap_cands.items else stack_cands[0..n_stack];
        if (cands.len <= 1) return best_id;

        // When min_p is disabled, include the full tail in the denominator.
        // Partitioning only reduces sort work when the head provably covers top_p.
        if (eff_min_p == 0) {
            if (cfg.top_p >= 1) {
                var draw = nextUniformF32(rng_state) * mass;
                for (cands) |c| {
                    draw -= c.prob;
                    if (draw < 0) return c.id;
                }
                return best_id;
            }
            var n: usize = 0;
            var head: f64 = 0;
            for (cands, 0..) |c, j| {
                if (c.prob < 0.01) continue;
                head += c.prob;
                std.mem.swap(Cand, &cands[n], &cands[j]);
                n += 1;
            }
            if (head > mass * std.math.clamp(cfg.top_p, 1e-4, 1.0)) cands = cands[0..n];
        }

        // 3. Sort descending by probability (tie-break lower token id for determinism)
        std.mem.sort(Cand, cands, {}, struct {
            fn gt(_: void, a: Cand, b: Cand) bool {
                if (a.prob != b.prob) return a.prob > b.prob;
                return a.id < b.id;
            }
        }.gt);

        if (eff_min_p == 0) {
            const target = mass * std.math.clamp(cfg.top_p, 1e-4, 1.0);
            var kept: f64 = 0;
            for (cands) |c| {
                kept += c.prob;
                if (kept >= target) break;
            }
            var draw = nextUniformF32(rng_state) * kept;
            for (cands) |c| {
                draw -= c.prob;
                if (draw < 0) return c.id;
            }
            return best_id;
        }

        // 4. Normalize & apply top_p nucleus cutoff in one pass
        var total: f32 = 0.0;
        for (cands) |c| total += c.prob;
        if (total <= 0.0) return best_id;

        const top_p = std.math.clamp(cfg.top_p, 1e-4, 1.0);
        const cutoff = top_p * total;
        var keep_sum: f32 = 0.0;
        var keep: usize = 0;
        for (cands) |c| {
            keep_sum += c.prob;
            keep += 1;
            if (keep_sum >= cutoff) break;
        }

        // 5. Draw from categorical distribution
        const r = nextUniformF32(rng_state) * keep_sum;
        var acc: f32 = 0.0;
        for (cands[0..keep]) |c| {
            acc += c.prob;
            if (r <= acc) return c.id;
        }
        return cands[keep - 1].id;
    }
};

test "sampler greedy, repeat_penalty, min_p, top_p, and seed determinism" {
    const alloc = std.testing.allocator;
    const logits = [_]f32{ 1.0, 5.0, 4.8, 0.2, -2.0 };

    // Greedy
    var s1: u64 = 42;
    try std.testing.expectEqual(@as(u32, 1), try sampleLogits(alloc, &logits, &.{}, .{ .temperature = 0.0 }, &s1));

    // Repeat penalty suppresses token 1 -> picks token 2
    try std.testing.expectEqual(@as(u32, 2), try sampleLogits(alloc, &logits, &.{1}, .{ .temperature = 0.0, .repeat_penalty = 1.2 }, &s1));

    // Presence penalty suppresses token 1 at temperature=0.0 and temperature>0.0
    try std.testing.expectEqual(@as(u32, 2), try sampleLogits(alloc, &logits, &.{1}, .{ .temperature = 0.0, .presence_penalty = 1.5 }, &s1));
    try std.testing.expectEqual(@as(u32, 1), try sampleLogits(alloc, &logits, &.{1}, .{ .temperature = 0.0, .presence_penalty = 0.0 }, &s1));
    var sp: u64 = 777;
    for (0..16) |_| {
        const tok = try sampleLogits(alloc, &logits, &.{1}, .{ .temperature = 0.8, .top_p = 0.95, .min_p = 0.05, .presence_penalty = 3.0 }, &sp);
        try std.testing.expectEqual(@as(u32, 2), tok); // token 1 drops to 2.0 < floor 2.403 against 4.8
    }

    // Seed determinism at temperature > 0
    var ra: u64 = 12345;
    var rb: u64 = 12345;
    for (0..16) |_| {
        const a = try sampleLogits(alloc, &logits, &.{}, .{ .temperature = 0.8, .top_p = 0.9, .min_p = 0.05 }, &ra);
        const b = try sampleLogits(alloc, &logits, &.{}, .{ .temperature = 0.8, .top_p = 0.9, .min_p = 0.05 }, &rb);
        try std.testing.expectEqual(a, b);
        try std.testing.expect(a == 1 or a == 2); // min_p filters out 0, 3, 4
    }
}

test "zero min_p preserves tail below one millionth of peak" {
    var logits: [200000]f32 = @splat(-14);
    logits[0] = 0;
    var seed: u64 = 1;
    for (0..64) |_| {
        if (try sampleLogits(std.testing.allocator, &logits, &.{}, .{ .temperature = 1, .top_p = 1, .min_p = 0 }, &seed) != 0) return;
    }
    return error.TailDropped;
}

test "sampling scratch reuses capacity without carrying old candidates" {
    var scratch: Scratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var seed: u64 = 1;
    var logits: [512]f32 = @splat(1);
    _ = try scratch.sample(std.testing.allocator, &logits, &.{}, .{ .temperature = 1 }, &seed);
    const cap = scratch.candidates.capacity;
    try std.testing.expect(cap >= logits.len);
    logits[7] = 100;
    try std.testing.expectEqual(7, try scratch.sample(std.testing.allocator, &logits, &.{}, .{ .temperature = 1 }, &seed));
    try std.testing.expectEqual(cap, scratch.candidates.capacity);
}

test "vector argmax keeps first tie across blocks and handles scalar tail" {
    var logits: [35]f32 = @splat(-1);
    var seed: u64 = 1;
    logits[15] = 2;
    logits[16] = 2;
    logits[34] = 2;
    try std.testing.expectEqual(15, try sampleLogits(std.testing.allocator, &logits, &.{}, .{}, &seed));
    logits[34] = 3;
    try std.testing.expectEqual(34, try sampleLogits(std.testing.allocator, &logits, &.{}, .{}, &seed));
}

test "zero min_p nucleus matches full sort with and without enough head mass" {
    const logits = [_]f32{ -5, 0, -6, -2, -1, -7, -8, -5 };
    const order = [_]u32{ 1, 4, 3, 0, 7, 2, 5, 6 };
    var total: f64 = 0;
    for (logits) |x| total += @exp(x);
    for ([_]f32{ 0.9, 0.9999 }) |top| {
        var cdf: [logits.len]f64 = undefined;
        var mass: f64 = 0;
        var n: usize = 0;
        for (order) |id| {
            mass += @exp(logits[id]);
            cdf[n] = mass;
            n += 1;
            if (mass >= total * top) break;
        }
        var ref_seed: u64 = 42;
        var seed = ref_seed;
        for (0..512) |_| {
            const draw = nextUniformF32(&ref_seed) * mass;
            var i: usize = 0;
            while (i + 1 < n and draw >= cdf[i]) i += 1;
            try std.testing.expectEqual(order[i], try sampleLogits(std.testing.allocator, &logits, &.{}, .{ .min_p = 0, .top_p = top, .temperature = 1 }, &seed));
        }
    }
}

test "GPU mask handles cutoff, ties and partial words without changing seeded draws" {
    const alloc = std.testing.allocator;
    var scratch: Scratch = .{};
    defer scratch.deinit(alloc);
    var logits: [67]f32 = @splat(-30);
    const cfg = SamplerConfig{ .temperature = 0.8, .min_p = 0.05, .top_p = 0.99 };
    logits[31] = maskOffset(cfg).?;
    logits[32] = 0;
    logits[66] = 0;
    const words = [_]u32{ 0x80000001, 1, 0xfffffff4 };
    var ref: u64 = 17;
    var rng = ref;
    for (0..256) |_| {
        const expected = try sampleLogits(alloc, &logits, &.{}, cfg, &ref);
        const actual = try scratch.sampleWithMask(alloc, &logits, &.{}, cfg, &rng, .{ .words = &words, .best = 32 });
        try std.testing.expectEqual(expected, actual);
        try std.testing.expectEqual(ref, rng);
    }
}

test "unsupported sampling modes and invalid masks fall back to CPU" {
    const alloc = std.testing.allocator;
    var scratch: Scratch = .{};
    defer scratch.deinit(alloc);
    const scores = [_]f32{ 1, 3, 2 };
    for ([_]SamplerConfig{
        .{},
        .{ .temperature = 1, .min_p = 0 },
        .{ .temperature = 1, .presence_penalty = 2 },
        .{ .temperature = 1, .repeat_penalty = 1.2 },
    }) |cfg| {
        try std.testing.expect(maskOffset(cfg) == null);
        var ref: u64 = 16;
        var rng = ref;
        const expected = try sampleLogits(alloc, &scores, &.{1}, cfg, &ref);
        const actual = try scratch.sampleWithMask(alloc, &scores, &.{1}, cfg, &rng, .{ .words = &.{1}, .best = 0 });
        try std.testing.expectEqual(expected, actual);
        try std.testing.expectEqual(ref, rng);
    }
    var seed: u64 = 3;
    try std.testing.expectEqual(1, try scratch.sampleWithMask(alloc, &scores, &.{}, .{ .temperature = 0.01 }, &seed, .{ .words = &.{}, .best = 9 }));
}

test "min-p block pruning matches full candidate mask across tails and promoted tokens" {
    const alloc = std.testing.allocator;
    var scratch: Scratch = .{};
    defer scratch.deinit(alloc);
    var logits: [161]f32 = @splat(-50);
    logits[0] = 1;
    logits[79] = -3;
    logits[159] = 1;
    logits[160] = 0.5;
    const words: [6]u32 = @splat(0xffffffff);
    for ([_]usize{ 128, 159, 160, 161 }) |len| {
        for ([_]f32{ 0, -4 }) |pen| {
            var adjusted = logits;
            adjusted[79] -= pen;
            var rng: u64 = 42;
            var reference = rng;
            for (0..64) |_| {
                const expected = try scratch.sampleWithMask(alloc, adjusted[0..len], &.{}, .{ .temperature = 1, .min_p = 0.05 }, &reference, .{ .best = 0, .words = words[0 .. (len + 31) / 32] });
                const got = try scratch.sample(alloc, logits[0..len], &.{79}, .{ .temperature = 1, .min_p = 0.05, .presence_penalty = pen }, &rng);
                try std.testing.expectEqual(expected, got);
                try std.testing.expectEqual(reference, rng);
            }
        }
    }
}
