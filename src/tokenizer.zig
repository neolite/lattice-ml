const std = @import("std");

pub const EOS_TOKEN_ID: u32 = 200006; // <|content_model_end_sampling|>
pub const END_MESSAGE_ID: u32 = 200010; // <|end_message|>
pub const ENDOFTEXT_ID: u32 = 199999; // <|endoftext|>

/// Exact GPT-2 byte <-> Unicode codepoint table
fn buildByteToUnicode() [256]u21 {
    var table: [256]u21 = @splat(0);
    var used: [256]bool = @splat(false);
    for (0..256) |b| {
        if ((b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF)) {
            table[b] = @intCast(b);
            used[b] = true;
        }
    }
    var next_cp: u21 = 256;
    for (0..256) |b| {
        if (!used[b]) {
            table[b] = next_cp;
            next_cp += 1;
        }
    }
    return table;
}

const BYTE_TO_CP: [256]u21 = buildByteToUnicode();

fn buildCpToByte() [324]i16 {
    var table: [324]i16 = @splat(-1);
    for (0..256) |b| {
        table[BYTE_TO_CP[b]] = @intCast(b);
    }
    return table;
}

const CP_TO_BYTE: [324]i16 = buildCpToByte();

const MergeInfo = struct {
    rank: u32,
    merged_id: u32,
};

const BpeNode = struct {
    id: u32,
    prev: i32,
    next: i32,
    alive: bool,
};

const HeapItem = struct {
    rank: u32,
    left_idx: u32,
    left_id: u32,
    right_id: u32,
    merged_id: u32,

    inline fn lessThan(a: HeapItem, b: HeapItem) bool {
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.left_idx < b.left_idx;
    }
};

fn heapPush(alloc: std.mem.Allocator, h: *std.ArrayListUnmanaged(HeapItem), item: HeapItem) !void {
    try h.append(alloc, item);
    var idx = h.items.len - 1;
    while (idx > 0) {
        const parent = (idx - 1) >> 1;
        if (!item.lessThan(h.items[parent])) break;
        h.items[idx] = h.items[parent];
        idx = parent;
    }
    h.items[idx] = item;
}

fn heapPop(h: *std.ArrayListUnmanaged(HeapItem)) HeapItem {
    const top = h.items[0];
    const last = h.pop().?;
    if (h.items.len > 0) {
        var idx: usize = 0;
        const n = h.items.len;
        while (true) {
            const l = (idx << 1) + 1;
            if (l >= n) break;
            const r = l + 1;
            const smallest = if (r < n and h.items[r].lessThan(h.items[l])) r else l;
            if (!h.items[smallest].lessThan(last)) break;
            h.items[idx] = h.items[smallest];
            idx = smallest;
        }
        h.items[idx] = last;
    }
    return top;
}

// ============================================================================
// qwen35/qwen4 pre-tokenizer (LLAMA_VOCAB_PRE_TYPE_QWEN35, llama-vocab.cpp):
// "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//  |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//  |\s*[\r\n]+|\s+(?!\S)|\s+"
// Key differences vs o200k: ONE optional leading non-letter/non-digit char
// attaches to a word ("-line" is one chunk), and digits split ONE per chunk.
// ASCII/UTF-8 approximation consistent with the o200k splitter (>=0x80 = word).
// ============================================================================

fn q35IsWord(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or c >= 0x80;
}
fn q35IsDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}
fn q35IsNl(c: u8) bool {
    return c == '\n' or c == '\r';
}
fn q35IsSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
}
fn q35Lower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

/// End index of the qwen35 pre-token starting at `start` (start < text.len).
fn qwen35ChunkEnd(text: []const u8, start: usize) usize {
    var i = start;
    const c = text[i];
    if (q35IsNl(c)) {
        while (i < text.len and q35IsNl(text[i])) i += 1;
        return i;
    }
    if (q35IsDigit(c)) return i + 1; // \p{N}: single digit per chunk
    if (c == ' ' or c == '\t') {
        var j = i;
        while (j < text.len and (text[j] == ' ' or text[j] == '\t')) j += 1;
        if (j < text.len and q35IsNl(text[j])) {
            while (j < text.len and q35IsNl(text[j])) j += 1;
            return j; // \s*[\r\n]+
        }
        if (j > i + 1) {
            if (j < text.len) return j - 1; // \s+(?!\S): leave last space
            return j;
        }
        if (j < text.len) {
            const n = text[j];
            if (q35IsDigit(n)) return i + 1; // space separate before digit
            if (q35IsWord(n)) {
                i = j + 1;
                while (i < text.len and q35IsWord(text[i])) i += 1;
                return i; // space = optional leading char of the word
            }
            i = j; // " " + punct run + trailing newlines
            while (i < text.len and !q35IsSpace(text[i]) and !q35IsWord(text[i]) and !q35IsDigit(text[i])) i += 1;
            while (i < text.len and q35IsNl(text[i])) i += 1;
            return i;
        }
        return i + 1;
    }
    if (c == '\'' and i + 1 < text.len) {
        const n = q35Lower(text[i + 1]);
        if (n == 's' or n == 't' or n == 'm' or n == 'd') return i + 2;
        if (i + 2 < text.len) {
            const n2 = q35Lower(text[i + 2]);
            if ((n == 'r' and n2 == 'e') or (n == 'v' and n2 == 'e') or (n == 'l' and n2 == 'l')) return i + 3;
        }
    }
    if (q35IsWord(c)) {
        i += 1;
        while (i < text.len and q35IsWord(text[i])) i += 1;
        return i;
    }
    // non-word: optional leading char of a word ("−line", "(word")
    if (i + 1 < text.len and q35IsWord(text[i + 1])) {
        i += 2;
        while (i < text.len and q35IsWord(text[i])) i += 1;
        return i;
    }
    while (i < text.len and !q35IsSpace(text[i]) and !q35IsWord(text[i]) and !q35IsDigit(text[i])) i += 1;
    while (i < text.len and q35IsNl(text[i])) i += 1;
    return i;
}

pub const Tokenizer = struct {
    alloc: std.mem.Allocator,
    id_to_piece: [][]u8, // [vocab_size] GPT-2 encoded piece strings
    piece_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    merge_map: std.AutoHashMapUnmanaged(u64, MergeInfo) = .empty, // (left_id << 32 | right_id) -> {rank, merged_id}
    byte_to_id: [256]u32 = @splat(0),
    special_pieces: std.ArrayListUnmanaged(struct { text: []const u8, id: u32 }) = .empty,
    ignore_merges: bool = true,
    pre_qwen35: bool = false,

    fn initByteTable(self: *Tokenizer) void {
        for (0..256) |b| {
            var ubuf: [4]u8 = undefined;
            const len = std.unicode.utf8Encode(BYTE_TO_CP[b], &ubuf) catch unreachable;
            self.byte_to_id[b] = self.piece_to_id.get(ubuf[0..len]) orelse 0;
        }
    }

    fn insertMergeLine(self: *Tokenizer, alloc: std.mem.Allocator, left: []const u8, right: []const u8, rank: u32) !void {
        const lid = self.piece_to_id.get(left) orelse return;
        const rid = self.piece_to_id.get(right) orelse return;
        var comb: [512]u8 = undefined;
        if (left.len + right.len > comb.len) return;
        @memcpy(comb[0..left.len], left);
        @memcpy(comb[left.len .. left.len + right.len], right);
        const mid = self.piece_to_id.get(comb[0 .. left.len + right.len]) orelse return;
        const key: u64 = (@as(u64, lid) << 32) | @as(u64, rid);
        try self.merge_map.put(alloc, key, .{ .rank = rank, .merged_id = mid });
    }

    pub fn loadFromTokenizerJson(alloc: std.mem.Allocator, json_bytes: []const u8) !Tokenizer {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_bytes, .{});
        defer parsed.deinit();

        const root = parsed.value.object;
        const model = (root.get("model") orelse return error.InvalidTokenizerJson).object;
        const vocab_obj = (model.get("vocab") orelse return error.InvalidTokenizerJson).object;
        const merges_arr = (model.get("merges") orelse return error.InvalidTokenizerJson).array;

        // Compute max token id across vocab + added_tokens
        var max_id: usize = vocab_obj.count();
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    if (item == .object) {
                        if (item.object.get("id")) |idv| {
                            const id: usize = @intCast(idv.integer);
                            if (id + 1 > max_id) max_id = id + 1;
                        }
                    }
                }
            }
        }

        const id_to_piece = try alloc.alloc([]u8, max_id);
        @memset(id_to_piece, &.{});

        var tok = Tokenizer{
            .alloc = alloc,
            .id_to_piece = id_to_piece,
            .ignore_merges = if (model.get("ignore_merges")) |im| (im == .bool and im.bool) else true,
        };
        errdefer tok.deinit();

        try tok.piece_to_id.ensureTotalCapacity(alloc, @intCast(max_id));
        var it = vocab_obj.iterator();
        while (it.next()) |e| {
            const id: u32 = @intCast(e.value_ptr.integer);
            if (id >= max_id) continue;
            const dup = try alloc.dupe(u8, e.key_ptr.*);
            tok.id_to_piece[id] = dup;
            tok.piece_to_id.putAssumeCapacity(dup, id);
        }

        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    if (item != .object) continue;
                    const idv = item.object.get("id") orelse continue;
                    const cv = item.object.get("content") orelse continue;
                    const id: u32 = @intCast(idv.integer);
                    if (id >= max_id) continue;
                    if (tok.id_to_piece[id].len > 0) alloc.free(tok.id_to_piece[id]);
                    const dup = try alloc.dupe(u8, cv.string);
                    tok.id_to_piece[id] = dup;
                    try tok.piece_to_id.put(alloc, dup, id);
                    const is_sp = if (item.object.get("special")) |sv| (sv == .bool and sv.bool) else false;
                    if (is_sp or
                        (id >= 199998 and std.mem.startsWith(u8, dup, "<|") and std.mem.endsWith(u8, dup, "|>")) or
                        std.mem.eql(u8, dup, "<think>") or std.mem.eql(u8, dup, "</think>"))
                    {
                        try tok.special_pieces.append(alloc, .{ .text = dup, .id = id });
                    }
                }
            }
        }

        tok.initByteTable();
        try tok.merge_map.ensureTotalCapacity(alloc, @intCast(merges_arr.items.len));
        var rank: u32 = 0;
        for (merges_arr.items) |m| {
            if (m == .string) {
                const line = std.mem.trimEnd(u8, m.string, "\r");
                if (std.mem.indexOfScalar(u8, line, ' ')) |sp| {
                    try tok.insertMergeLine(alloc, line[0..sp], line[sp + 1 ..], rank);
                }
                rank += 1;
            } else if (m == .array and m.array.items.len == 2) {
                try tok.insertMergeLine(alloc, m.array.items[0].string, m.array.items[1].string, rank);
                rank += 1;
            }
        }
        return tok;
    }

    pub fn loadFromSlices(alloc: std.mem.Allocator, vocab_json: []const u8, merges_txt: []const u8) !Tokenizer {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, vocab_json, .{});
        defer parsed.deinit();

        const obj = parsed.value.object;
        const n_vocab = obj.count();
        const id_to_piece = try alloc.alloc([]u8, n_vocab);
        @memset(id_to_piece, &.{});

        var tok = Tokenizer{
            .alloc = alloc,
            .id_to_piece = id_to_piece,
        };
        errdefer tok.deinit();

        try tok.piece_to_id.ensureTotalCapacity(alloc, @intCast(n_vocab));
        var it = obj.iterator();
        while (it.next()) |e| {
            const id: u32 = @intCast(e.value_ptr.integer);
            if (id >= n_vocab) continue;
            const dup = try alloc.dupe(u8, e.key_ptr.*);
            tok.id_to_piece[id] = dup;
            tok.piece_to_id.putAssumeCapacity(dup, id);
            if ((id >= 199998 and std.mem.startsWith(u8, dup, "<|") and std.mem.endsWith(u8, dup, "|>")) or
                std.mem.eql(u8, dup, "<think>") or std.mem.eql(u8, dup, "</think>"))
            {
                try tok.special_pieces.append(alloc, .{ .text = dup, .id = id });
            }
        }

        tok.initByteTable();
        // Parse merges.txt: each non-empty, non-comment line is "left right"
        try tok.merge_map.ensureTotalCapacity(alloc, @intCast(n_vocab));
        var rank: u32 = 0;
        var lines = std.mem.splitScalar(u8, merges_txt, '\n');
        while (lines.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r");
            if (line.len == 0) continue;
            if (rank == 0 and std.mem.startsWith(u8, line, "#version")) continue;
            if (std.mem.indexOfScalar(u8, line, ' ')) |sp| {
                try tok.insertMergeLine(alloc, line[0..sp], line[sp + 1 ..], rank);
            }
            rank += 1;
        }
        return tok;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.special_pieces.deinit(self.alloc);
        self.merge_map.deinit(self.alloc);
        self.piece_to_id.deinit(self.alloc);
        for (self.id_to_piece) |p| {
            if (p.len > 0) self.alloc.free(p);
        }
        self.alloc.free(self.id_to_piece);
    }

    /// Encode a single plain-text chunk (without special tokens) using O(L log L) byte-level BPE
    fn encodeBpeChunk(self: *const Tokenizer, alloc: std.mem.Allocator, chunk: []const u8, out: *std.ArrayListUnmanaged(u32)) !void {
        if (chunk.len == 0) return;

        // HuggingFace `ignore_merges: true` (llama.cpp PR #32799 / o200k Inkling 2 Mini):
        // if the entire GPT-2-encoded pre-token exists verbatim in vocab, emit it directly without BPE merges!
        if (self.ignore_merges and chunk.len <= 128) {
            var whole_buf: [512]u8 = undefined;
            var wlen: usize = 0;
            for (chunk) |b| {
                const n = std.unicode.utf8Encode(BYTE_TO_CP[b], whole_buf[wlen..]) catch unreachable;
                wlen += n;
            }
            if (self.piece_to_id.get(whole_buf[0..wlen])) |id| {
                try out.append(alloc, id);
                return;
            }
        }

        if (chunk.len == 1) {
            try out.append(alloc, self.byte_to_id[chunk[0]]);
            return;
        }

        // Intrusive doubly-linked node array (stack for chunks <= 256 bytes, single heap alloc otherwise)
        var stack_nodes: [256]BpeNode = undefined;
        var heap_nodes: []BpeNode = &.{};
        defer if (heap_nodes.len > 0) alloc.free(heap_nodes);
        const nodes: []BpeNode = if (chunk.len <= stack_nodes.len)
            stack_nodes[0..chunk.len]
        else blk: {
            heap_nodes = try alloc.alloc(BpeNode, chunk.len);
            break :blk heap_nodes;
        };

        for (chunk, 0..) |b, i| {
            nodes[i] = .{
                .id = self.byte_to_id[b],
                .prev = if (i == 0) -1 else @intCast(i - 1),
                .next = if (i + 1 < chunk.len) @intCast(i + 1) else -1,
                .alive = true,
            };
        }

        var heap: std.ArrayListUnmanaged(HeapItem) = .empty;
        defer heap.deinit(alloc);
        try heap.ensureTotalCapacity(alloc, chunk.len);

        for (0..chunk.len - 1) |i| {
            const key: u64 = (@as(u64, nodes[i].id) << 32) | @as(u64, nodes[i + 1].id);
            if (self.merge_map.get(key)) |mi| {
                try heapPush(alloc, &heap, .{
                    .rank = mi.rank,
                    .left_idx = @intCast(i),
                    .left_id = nodes[i].id,
                    .right_id = nodes[i + 1].id,
                    .merged_id = mi.merged_id,
                });
            }
        }

        while (heap.items.len > 0) {
            const top = heapPop(&heap);
            const li: usize = top.left_idx;
            if (!nodes[li].alive) continue;
            const ri_i32 = nodes[li].next;
            if (ri_i32 < 0) continue;
            const ri: usize = @intCast(ri_i32);
            if (!nodes[ri].alive or nodes[li].id != top.left_id or nodes[ri].id != top.right_id) continue;

            // Apply merge: li absorbs ri
            nodes[li].id = top.merged_id;
            nodes[ri].alive = false;
            const nxt = nodes[ri].next;
            nodes[li].next = nxt;
            if (nxt >= 0) nodes[@intCast(nxt)].prev = @intCast(li);

            // Check newly formed left & right pairs
            const prv = nodes[li].prev;
            if (prv >= 0) {
                const pi: usize = @intCast(prv);
                const key: u64 = (@as(u64, nodes[pi].id) << 32) | @as(u64, nodes[li].id);
                if (self.merge_map.get(key)) |mi| {
                    try heapPush(alloc, &heap, .{
                        .rank = mi.rank,
                        .left_idx = @intCast(pi),
                        .left_id = nodes[pi].id,
                        .right_id = nodes[li].id,
                        .merged_id = mi.merged_id,
                    });
                }
            }
            if (nxt >= 0) {
                const ni: usize = @intCast(nxt);
                const key: u64 = (@as(u64, nodes[li].id) << 32) | @as(u64, nodes[ni].id);
                if (self.merge_map.get(key)) |mi| {
                    try heapPush(alloc, &heap, .{
                        .rank = mi.rank,
                        .left_idx = @intCast(li),
                        .left_id = nodes[li].id,
                        .right_id = nodes[ni].id,
                        .merged_id = mi.merged_id,
                    });
                }
            }
        }

        var cur: i32 = 0;
        while (cur >= 0) {
            const ci: usize = @intCast(cur);
            try out.append(alloc, nodes[ci].id);
            cur = nodes[ci].next;
        }
    }

    /// Pre-tokenizer matching o200k / LLAMA_VOCAB_PRE_TYPE_GPT4O rules for common ASCII/UTF-8 text:
    /// - Consecutive newlines (`\n\n`, `\r\n\r\n`) stay in one chunk (so `\n\n` -> token 68014!)
    /// - Numbers split in groups of 1..3 digits
    /// - Optional leading space attaches to a word or punctuation run
    fn encodePlainText(self: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8, out: *std.ArrayListUnmanaged(u32)) !void {
        if (self.pre_qwen35) {
            var i: usize = 0;
            while (i < text.len) {
                const end = qwen35ChunkEnd(text, i);
                try self.encodeBpeChunk(alloc, text[i..end], out);
                i = end;
            }
            return;
        }
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            if (text[i] == '\n' or text[i] == '\r') {
                while (i < text.len and (text[i] == '\n' or text[i] == '\r')) i += 1;
            } else if (text[i] >= '0' and text[i] <= '9') {
                var cnt: usize = 0;
                while (i < text.len and text[i] >= '0' and text[i] <= '9' and cnt < 3) : (cnt += 1) i += 1;
            } else if (text[i] == ' ') {
                if (i + 1 < text.len and text[i + 1] != ' ' and text[i + 1] != '\n' and text[i + 1] != '\r') {
                    i += 1; // attach leading space
                    if (text[i] >= '0' and text[i] <= '9') {
                        // space stays separate before digits in o200k
                    } else {
                        const is_word = (text[i] >= 'A' and text[i] <= 'Z') or (text[i] >= 'a' and text[i] <= 'z') or text[i] >= 0x80;
                        if (is_word) {
                            while (i < text.len and ((text[i] >= 'A' and text[i] <= 'Z') or (text[i] >= 'a' and text[i] <= 'z') or text[i] >= 0x80)) i += 1;
                        } else {
                            while (i < text.len and text[i] != ' ' and text[i] != '\n' and text[i] != '\r' and
                                !((text[i] >= 'A' and text[i] <= 'Z') or (text[i] >= 'a' and text[i] <= 'z') or (text[i] >= '0' and text[i] <= '9') or text[i] >= 0x80)) i += 1;
                        }
                    }
                } else {
                    while (i < text.len and text[i] == ' ') i += 1;
                    // o200k `\s*[\r\n]+`: trailing spaces before newline stay attached to newline!
                    if (i < text.len and (text[i] == '\n' or text[i] == '\r')) {
                        while (i < text.len and (text[i] == '\n' or text[i] == '\r')) i += 1;
                    } else if (i < text.len and i > start + 1) {
                        // o200k `\s+(?!\S)` lookahead: leave the final space to attach to the next word/punct!
                        i -= 1;
                    }
                }
            } else {
                const is_word = (text[i] >= 'A' and text[i] <= 'Z') or (text[i] >= 'a' and text[i] <= 'z') or text[i] >= 0x80;
                if (is_word) {
                    while (i < text.len and ((text[i] >= 'A' and text[i] <= 'Z') or (text[i] >= 'a' and text[i] <= 'z') or text[i] >= 0x80)) i += 1;
                } else {
                    while (i < text.len and text[i] != ' ' and text[i] != '\n' and text[i] != '\r' and
                        !((text[i] >= 'A' and text[i] <= 'Z') or (text[i] >= 'a' and text[i] <= 'z') or (text[i] >= '0' and text[i] <= '9') or text[i] >= 0x80)) i += 1;
                }
            }
            if (i == start) i += 1;
            try self.encodeBpeChunk(alloc, text[start..i], out);
        }
    }

    /// Encode text with special token matching (`<|message_user|>`, etc.)
    /// Fixed P1: literal `<|not_special|>` advances scan past `<|` instead of aborting special-token search!
    pub fn encode(self: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out.deinit(alloc);

        var pos: usize = 0;
        while (pos < text.len) {
            var search_from: usize = pos;
            var best_start: ?usize = null;
            var best_len: usize = 0;
            var best_id: u32 = 0;
            while (std.mem.indexOfScalarPos(u8, text, search_from, '<')) |cand| {
                var matched = false;
                for (self.special_pieces.items) |sp| {
                    if (std.mem.startsWith(u8, text[cand..], sp.text)) {
                        best_start = cand;
                        best_len = sp.text.len;
                        best_id = sp.id;
                        matched = true;
                        break;
                    }
                }
                if (matched) break;
                search_from = cand + 1;
            }
            if (best_start) |st| {
                if (st > pos) try self.encodePlainText(alloc, text[pos..st], &out);
                try out.append(alloc, best_id);
                pos = st + best_len;
            } else {
                try self.encodePlainText(alloc, text[pos..], &out);
                break;
            }
        }
        return out.toOwnedSlice(alloc);
    }

    /// Check whether a token ID is a registered special token
    pub fn isSpecialId(self: *const Tokenizer, id: u32) bool {
        for (self.special_pieces.items) |sp| {
            if (sp.id == id) return true;
        }
        return false;
    }

    /// Decode a single token ID back into raw UTF-8 bytes
    pub fn decodeToken(self: *const Tokenizer, alloc: std.mem.Allocator, id: u32) ![]u8 {
        if (id >= self.id_to_piece.len) return alloc.dupe(u8, "");
        const piece = self.id_to_piece[id];
        // Special tokens decode literally (do NOT use hardcoded id >= 199998,
        // since Qwen4 vocab_size=248320 has regular multilingual BPE tokens above 199998).
        if (self.isSpecialId(id)) return alloc.dupe(u8, piece);

        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(alloc);
        var view = std.unicode.Utf8View.initUnchecked(piece);
        var it = view.iterator();
        while (it.nextCodepoint()) |cp| {
            if (cp < CP_TO_BYTE.len and CP_TO_BYTE[cp] >= 0) {
                try out.append(alloc, @intCast(CP_TO_BYTE[cp]));
            }
        }
        return out.toOwnedSlice(alloc);
    }

    pub fn decode(self: *const Tokenizer, alloc: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(alloc);
        for (ids) |id| {
            const piece = try self.decodeToken(alloc, id);
            defer alloc.free(piece);
            try out.appendSlice(alloc, piece);
        }
        return out.toOwnedSlice(alloc);
    }

    /// Format a single-turn Inkling 2 chat prompt matching ref/chat_template.jinja
    pub fn lookupPieceId(self: *const Tokenizer, text: []const u8) ?u32 {
        return self.piece_to_id.get(text);
    }

    pub fn formatChatPrompt(alloc: std.mem.Allocator, user_prompt: []const u8, effort: []const u8) ![]u8 {
        return std.fmt.allocPrint(
            alloc,
            "<|message_system|><|content_text|>Thinking effort level: {s}<|end_message|><|message_user|><|content_text|>{s}<|end_message|><|message_model|>",
            .{ effort, user_prompt },
        );
    }
};

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn read(fd: c_int, buf: *anyopaque, nbyte: usize) isize;

fn readWholeFile(alloc: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    const fd = open(path, 0);
    if (fd < 0) return error.FileNotFound;
    defer _ = close(fd);
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);
    var tmp: [65536]u8 = undefined;
    while (true) {
        const n = read(fd, &tmp, tmp.len);
        if (n < 0) return error.ReadError;
        if (n == 0) break;
        try out.appendSlice(alloc, tmp[0..@intCast(n)]);
    }
    return out.toOwnedSlice(alloc);
}

test "Tokenizer round-trips English, Russian, and Inkling 2 chat tokens against real vocab/merges" {
    const alloc = std.testing.allocator;
    const vocab_raw = readWholeFile(alloc, "ref/vocab.json") catch return; // skip if ref not present
    defer alloc.free(vocab_raw);
    const merges_raw = readWholeFile(alloc, "ref/merges.txt") catch return;
    defer alloc.free(merges_raw);

    var tok = try Tokenizer.loadFromSlices(alloc, vocab_raw, merges_raw);
    defer tok.deinit();

    const prompt = try Tokenizer.formatChatPrompt(alloc, "Привет, мир! Explain Apple Silicon Metal in 2 sentences.", "0");
    defer alloc.free(prompt);

    const ids = try tok.encode(alloc, prompt);
    defer alloc.free(ids);

    // Check exact special token IDs at start and end
    try std.testing.expectEqual(@as(u32, 200002), ids[0]); // <|message_system|>
    try std.testing.expectEqual(@as(u32, 200004), ids[1]); // <|content_text|>
    try std.testing.expectEqual(@as(u32, 200001), ids[ids.len - 1]); // <|message_model|>

    const decoded = try tok.decode(alloc, ids);
    defer alloc.free(decoded);
    try std.testing.expectEqualStrings(prompt, decoded);

    // Verify P1 fixes: "\n\n" -> single token 68014, and unknown "<|foo|>" does NOT hide <|end_message|>!
    const nl_ids = try tok.encode(alloc, "\n\n");
    defer alloc.free(nl_ids);
    try std.testing.expectEqual(@as(usize, 1), nl_ids.len);
    try std.testing.expectEqual(@as(u32, 68014), nl_ids[0]);

    const trick_ids = try tok.encode(alloc, "a <|not_special|> b<|end_message|>");
    defer alloc.free(trick_ids);
    try std.testing.expectEqual(@as(u32, END_MESSAGE_ID), trick_ids[trick_ids.len - 1]);

    // Verify o200k `\s+(?!\S)` and `\s*[\r\n]+` exact parity with HuggingFace AutoTokenizer:
    const py_ids = try tok.encode(alloc, "\n    return");
    defer alloc.free(py_ids);
    try std.testing.expectEqualSlices(u32, &.{ 198, 149862, 150583 }, py_ids);

    const ms_ids = try tok.encode(alloc, "   multiple   spaces");
    defer alloc.free(ms_ids);
    try std.testing.expectEqualSlices(u32, &.{ 149859, 151389, 149859, 156465 }, ms_ids);

    const nl_sp_ids = try tok.encode(alloc, "   \n");
    defer alloc.free(nl_sp_ids);
    try std.testing.expectEqualSlices(u32, &.{149867}, nl_sp_ids);
}

test "qwen35 pre-tokenizer chunks (leading-char words, single digits)" {
    const alloc = std.testing.allocator;
    const Case = struct { text: []const u8, want: []const []const u8 };
    const cases = [_]Case{
        .{ .text = "5-line", .want = &.{ "5", "-line" } },
        .{ .text = "123", .want = &.{ "1", "2", "3" } },
        .{ .text = "don't", .want = &.{ "don", "'t" } },
        .{ .text = "Hello world", .want = &.{ "Hello", " world" } },
        .{ .text = "a  b", .want = &.{ "a", " ", " b" } },
        .{ .text = "x\n\ny", .want = &.{ "x", "\n\n", "y" } },
        .{ .text = "  \n", .want = &.{"  \n"} },
        .{ .text = "(word", .want = &.{"(word"} },
        .{ .text = "--", .want = &.{"--"} },
        .{ .text = "end.", .want = &.{ "end", "." } },
        .{ .text = "I'LL go", .want = &.{ "I", "'LL", " go" } },
    };
    for (cases) |tc| {
        var got = std.ArrayListUnmanaged([]const u8).empty;
        defer got.deinit(alloc);
        var i: usize = 0;
        while (i < tc.text.len) {
            const end = qwen35ChunkEnd(tc.text, i);
            try std.testing.expect(end > i);
            try got.append(alloc, tc.text[i..end]);
            i = end;
        }
        try std.testing.expectEqual(tc.want.len, got.items.len);
        for (tc.want, got.items) |w, g| try std.testing.expectEqualStrings(w, g);
    }
}

test "decodeToken decodes high-ID GPT-2 BPE bytes while keeping special tokens literal" {
    const alloc = std.testing.allocator;
    const id_to_piece = try alloc.alloc([]u8, 248047);
    @memset(id_to_piece, &.{});
    id_to_piece[210000] = try alloc.dupe(u8, "ĠÑĢÐ°Ð·ÑĢÐ°Ð±Ð¾ÑĤÐ°Ð½");
    id_to_piece[248046] = try alloc.dupe(u8, "<|im_end|>");

    var tok = Tokenizer{
        .alloc = alloc,
        .id_to_piece = id_to_piece,
    };
    defer tok.deinit();
    try tok.special_pieces.append(alloc, .{ .text = id_to_piece[248046], .id = 248046 });

    const decoded_ru = try tok.decodeToken(alloc, 210000);
    defer alloc.free(decoded_ru);
    try std.testing.expectEqualStrings(" разработан", decoded_ru);

    const decoded_sp = try tok.decodeToken(alloc, 248046);
    defer alloc.free(decoded_sp);
    try std.testing.expectEqualStrings("<|im_end|>", decoded_sp);
}
