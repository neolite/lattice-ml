//! Minimal Backend Interface for lattice-ml (Apple Silicon Metal + NVIDIA CUDA).
const std = @import("std");

pub const Kind = enum { metal, cuda };
const target = @import("builtin").os.tag;
const root = @import("root");
pub const kind: Kind = if (@hasDecl(root, "inkling_backend")) root.inkling_backend else if (target == .linux or target == .windows) .cuda else .metal;
pub const abi = @import("compute.zig");
pub const ops = impl.ops;
pub const allocScratch = if (kind == .cuda) cuda.allocScratch else ops.alloc_buf;
pub const createContext = impl.createContext;
pub const host = @import("host.zig");
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");
pub const impl = switch (kind) {
    .metal => metal,
    .cuda => cuda,
};
pub const ComputeInfo = impl.ComputeInfo;
pub const nowMs = impl.nowMs;
pub const openRead = host.openRead;
pub const closeFd = host.closeFd;
pub const preadSome = host.preadSome;
pub const preadExact = host.preadExact;
pub const writeStdout = host.writeStdout;
pub const readEntireFile = host.readEntireFile;
pub const cudaGguf = kind == .cuda and @hasDecl(root, "resident_gguf") and root.resident_gguf;

test "backend abi sizes" {
    try std.testing.expect(@sizeOf(abi.DeviceInfo) > 0);
}
