//! Host work that does not depend on the accelerator.
const std = @import("std");
const Worker = *const fn (*anyopaque, usize) callconv(.c) void;
extern "c" fn dispatch_apply_f(count: usize, queue: ?*anyopaque, ctx: *anyopaque, func: Worker) void;

pub fn parallelFor(count: usize, ctx: *anyopaque, worker: Worker) void {
    if (@import("builtin").os.tag == .macos) return dispatch_apply_f(count, null, ctx, worker);
    // Synchronous fallback preserves the stack lifetime of the job descriptor.
    for (0..count) |i| worker(ctx, i);
}

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, nbyte: usize, offset: i64) isize;

pub fn preadExact(fd: c_int, dst: [*]u8, len: usize, offset: u64) !void {
    var done: usize = 0;
    while (done < len) {
        const n = pread(fd, dst + done, len - done, @intCast(offset + done));
        if (n <= 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

pub fn readEntireFile(alloc: std.mem.Allocator, path_z: [:0]const u8) ![]u8 {
    const fd = open(path_z.ptr, 0);
    if (fd < 0) return error.FileOpenFailed;
    defer _ = close(fd);
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);
    var tmp: [65536]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = pread(fd, &tmp, tmp.len, @intCast(off));
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const nu: usize = @intCast(n);
        try out.appendSlice(alloc, tmp[0..nu]);
        off += nu;
    }
    return out.toOwnedSlice(alloc);
}
