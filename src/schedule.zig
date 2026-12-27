//! 48-visit looped transformer schedule for Inkling-2-Mini (24 layers, core 6..17 x 3).
const std = @import("std");

pub const MAX_MIX: usize = 8;

pub const Buf = enum(u8) {
    x0 = 0,
    pre = 1,
    i12a = 2,
    i12b = 3,
    i18 = 4,
    bank_out = 5,
    h0 = 6,
    h1 = 7,
};

pub const Visit = struct {
    layer: u32,
    pass: u32,
    slot: u32,
};

pub const WalkStep = struct {
    visit: u32,
    hid: Buf,
    out: Buf = .h0,
    blocks: [MAX_MIX]Buf = @splat(.x0),
    n_blocks: u8 = 0,
    msgs: bool = false,
    bank: [2]Buf = .{ .x0, .x0 },
};

pub const Walk = struct {
    steps: std.ArrayListUnmanaged(WalkStep) = .empty,
    blocks: [MAX_MIX]Buf = @splat(.x0),
    n_blocks: u8 = 0,
    final_hid: Buf = .h0,

    pub fn deinit(self: *Walk, alloc: std.mem.Allocator) void {
        self.steps.deinit(alloc);
    }
};

pub const Geometry = struct {
    n_layers: u32 = 24,
    n_embd: u32 = 2304,
    n_vocab: u32 = 200058,
    n_head: u32 = 24,
    n_head_kv: u32 = 8,
    head_dim: u32 = 128,
    window: u32 = 1024,
    rel: u32 = 16,
    extent: u32 = 1024,
    conv: u32 = 4,
    block: u32 = 6,
    qk_clip: f32 = 22.627416997969522,
    rel_clip: f32 = 8.0,
    log_floor: f32 = 8192.0,
    log_alpha: f32 = 0.1,
    rms_eps: f32 = 1e-6,
    n_expert: u32 = 128,
    n_used: u32 = 8,
    n_ff_exp: u32 = 1152,
    expert_scale: f32 = 8.0,
    gate_softcap: f32 = 4.0,
    up_softcap: f32 = 25.0,
    logit_softcap: f32 = 30.0,
    loop_start: u32 = 6,
    loop_end: u32 = 18,
    loop_passes: u32 = 3,
    gate_rank: u32 = 64,
    context_length: u64 = 1048576,
    swa: std.ArrayListUnmanaged(bool) = .empty,
    visits: std.ArrayListUnmanaged(Visit) = .empty,

    pub fn deinit(self: *Geometry, alloc: std.mem.Allocator) void {
        self.swa.deinit(alloc);
        self.visits.deinit(alloc);
    }

    pub fn boundary(self: *const Geometry, layer: u32) bool {
        return layer % self.block == 0;
    }

    pub fn looped(self: *const Geometry, layer: u32) bool {
        return layer >= self.loop_start and layer < self.loop_end;
    }
};

pub fn buildLoopVisits(alloc: std.mem.Allocator, layers: u32, start: u32, end: u32, passes: u32) !std.ArrayListUnmanaged(Visit) {
    var visits: std.ArrayListUnmanaged(Visit) = .empty;
    errdefer visits.deinit(alloc);
    for (0..start) |l| {
        try visits.append(alloc, .{ .layer = @intCast(l), .pass = 0, .slot = @intCast(l) });
    }
    for (0..passes) |p| {
        for (start..end) |l| {
            const slot: u32 = if (p == 0)
                @intCast(l)
            else
                layers + @as(u32, @intCast(p - 1)) * (end - start) + @as(u32, @intCast(l - start));
            try visits.append(alloc, .{ .layer = @intCast(l), .pass = @intCast(p), .slot = slot });
        }
    }
    for (end..layers) |l| {
        try visits.append(alloc, .{ .layer = @intCast(l), .pass = 0, .slot = @intCast(l) });
    }
    return visits;
}

pub fn buildWalk(alloc: std.mem.Allocator, g: *const Geometry) !Walk {
    if (g.block == 0 or g.loop_start != g.block or g.loop_end - g.loop_start != 2 * g.block or
        g.n_layers - g.loop_end != g.block or g.loop_passes < 1)
    {
        return error.UnsupportedLoopGeometry;
    }
    var w: Walk = .{};
    errdefer w.deinit(alloc);

    var blocks: [MAX_MIX]Buf = @splat(.x0);
    var n_blocks: usize = 0;
    var pre_blocks: [MAX_MIX]Buf = @splat(.x0);
    var n_pre_blocks: usize = 0;

    var hid: Buf = .x0;
    const visits = g.visits.items;
    for (visits, 0..) |v, i| {
        const l = v.layer;
        if (l == g.loop_start) {
            if (v.pass == 0) {
                pre_blocks = blocks;
                n_pre_blocks = n_blocks;
            } else {
                blocks = pre_blocks;
                n_blocks = n_pre_blocks;
            }
        }
        var s: WalkStep = .{
            .visit = @intCast(i),
            .hid = hid,
            .n_blocks = @intCast(n_blocks),
        };
        for (0..n_blocks) |bi| s.blocks[bi] = blocks[bi];
        if (v.pass > 0) {
            s.msgs = true;
            s.bank[0] = if ((v.pass - 1) % 2 == 1) .i12b else .i12a;
            s.bank[1] = .bank_out;
        }
        const nx: ?Visit = if (i + 1 < visits.len) visits[i + 1] else null;
        if (nx != null and nx.?.layer == g.loop_start) {
            s.out = if (nx.?.pass == 0) .pre else .bank_out;
        } else if (nx != null and nx.?.layer == g.loop_start + g.block) {
            s.out = if (nx.?.pass % 2 == 1) .i12b else .i12a;
        } else if (nx != null and nx.?.layer == g.loop_end) {
            s.out = .i18;
        } else {
            s.out = if (hid == .h0) .h1 else .h0;
        }
        try w.steps.append(alloc, s);

        if (g.boundary(l)) {
            if (n_blocks >= MAX_MIX) return error.TooManyBlocks;
            blocks[n_blocks] = hid;
            n_blocks += 1;
        }
        hid = if (nx != null and nx.?.layer == g.loop_start) .pre else s.out;
    }
    if (n_blocks + 1 > MAX_MIX) return error.TooManyBlocks;
    w.final_hid = hid;
    w.n_blocks = @intCast(n_blocks);
    for (0..n_blocks) |bi| w.blocks[bi] = blocks[bi];
    return w;
}
