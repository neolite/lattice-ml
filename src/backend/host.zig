//! Host work that does not depend on the accelerator (macOS, Linux, Windows).
const std = @import("std");
const is_windows = @import("builtin").os.tag == .windows;
const Worker = *const fn (*anyopaque, usize) callconv(.c) void;
extern "c" fn dispatch_apply_f(count: usize, queue: ?*anyopaque, ctx: *anyopaque, func: Worker) void;

pub fn parallelFor(count: usize, ctx: *anyopaque, worker: Worker) void {
    if (@import("builtin").os.tag == .macos) return dispatch_apply_f(count, null, ctx, worker);
    for (0..count) |i| worker(ctx, i);
}

const c_posix = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn pread(fd: c_int, buf: *anyopaque, nbyte: usize, offset: i64) isize;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
};

const c_win = struct {
    extern "c" fn _open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn _close(fd: c_int) c_int;
    extern "c" fn _lseeki64(fd: c_int, offset: i64, origin: c_int) i64;
    extern "c" fn _read(fd: c_int, buf: *anyopaque, count: c_uint) c_int;
    extern "c" fn _write(fd: c_int, buf: [*]const u8, count: c_uint) c_int;
};

pub fn openRead(path: [*:0]const u8) c_int {
    if (is_windows) {
        return c_win._open(path, 0x8000); // _O_RDONLY | _O_BINARY
    } else {
        return c_posix.open(path, 0);
    }
}

pub fn closeFd(fd: c_int) void {
    if (fd < 0) return;
    if (is_windows) {
        _ = c_win._close(fd);
    } else {
        _ = c_posix.close(fd);
    }
}

pub fn preadSome(fd: c_int, dst: [*]u8, len: usize, offset: u64) isize {
    if (is_windows) {
        if (c_win._lseeki64(fd, @intCast(offset), 0) < 0) return -1;
        const take: c_uint = @intCast(@min(len, 16 * 1024 * 1024));
        return @intCast(c_win._read(fd, dst, take));
    } else {
        return c_posix.pread(fd, dst, len, @intCast(offset));
    }
}

pub fn preadExact(fd: c_int, dst: [*]u8, len: usize, offset: u64) !void {
    var done: usize = 0;
    while (done < len) {
        const n = preadSome(fd, dst + done, len - done, offset + done);
        if (n <= 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

pub fn writeStdout(s: []const u8) void {
    var rest = s;
    while (rest.len > 0) {
        const n: isize = if (is_windows)
            @intCast(c_win._write(1, rest.ptr, @intCast(@min(rest.len, 65536))))
        else
            c_posix.write(1, rest.ptr, rest.len);
        if (n <= 0) break;
        rest = rest[@intCast(n)..];
    }
}

pub fn readEntireFile(alloc: std.mem.Allocator, path_z: [:0]const u8) ![]u8 {
    const fd = openRead(path_z.ptr);
    if (fd < 0) return error.FileOpenFailed;
    defer closeFd(fd);
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);
    var tmp: [65536]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = preadSome(fd, &tmp, tmp.len, off);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const nu: usize = @intCast(n);
        try out.appendSlice(alloc, tmp[0..nu]);
        off += nu;
    }
    return out.toOwnedSlice(alloc);
}
