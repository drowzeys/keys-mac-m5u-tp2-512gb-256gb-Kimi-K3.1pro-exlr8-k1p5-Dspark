//! EXLR8 v4 (pmul1x-f16 K1.5 routed + K2 shared) Kimi K3.1 model loader and TP=1/TP=2 Metal forward pass.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("kernels.zig");
const ek = @import("exlr8_kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const Ref = kernels.Ref;

pub const SliceInfo = struct {
    rank: u32 = 0,
    half_lo: u32 = 0,
    half_hi: u32 = 24,
    units: u32 = 24,

    pub fn owned(s: SliceInfo) u32 {
        return s.half_hi - s.half_lo;
    }
};

/// Minimal safetensors header entry for EXLR8 v4 files (BF16/F32/F16/I8/U8).
pub const StEntry = struct {
    offset: usize,
    bytes: usize,
};

const F_NOCACHE: c_int = 48;

const DenseBufSt = struct {
    buf: mtl.Buffer,
    bytes: []u8,
    entries: std.StringHashMapUnmanaged(StEntry),

    fn load(a: std.mem.Allocator, device: mtl.Device, path: [:0]const u8, scratch: *?mtl.Buffer) !DenseBufSt {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);
        _ = std.c.fcntl(fd, F_NOCACHE, @as(c_int, 1));

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileStatFailed;
        const size: usize = @intCast(st.size);
        if (size < 8) return error.BadSafetensors;

        if (scratch.* == null or scratch.*.?.length() < size) {
            if (scratch.*) |old| old.deinit();
            const cap = std.mem.alignForward(usize, size, 16384);
            scratch.* = try device.buffer(cap, mtl.ResourceOptions.shared);
        }
        const buf = scratch.*.?;
        const dst = buf.slice(u8, size);
        var off: usize = 0;
        while (off < size) {
            const chunk = @min(size - off, 64 << 20);
            const n = std.c.read(fd, dst.ptr + off, chunk);
            if (n <= 0) return error.FileReadFailed;
            off += @intCast(n);
        }

        const hlen = std.mem.readInt(u64, dst[0..8], .little);
        if (hlen > 64 << 20 or 8 + hlen > size) return error.BadSafetensors;
        const data_off: usize = @intCast(8 + hlen);
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, dst[8..data_off], .{});
        if (parsed != .object) return error.BadSafetensors;
        var entries: std.StringHashMapUnmanaged(StEntry) = .empty;
        var it = parsed.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            if (std.mem.startsWith(u8, kv.key_ptr.*, "__pad.")) continue;
            if (kv.value_ptr.* != .object) continue;
            const offs = kv.value_ptr.object.get("data_offsets") orelse continue;
            if (offs != .array or offs.array.items.len != 2) continue;
            const b: usize = @intCast(offs.array.items[0].integer);
            const e: usize = @intCast(offs.array.items[1].integer);
            if (e < b or data_off + e > size) return error.BadSafetensors;
            try entries.put(a, try a.dupe(u8, kv.key_ptr.*), .{ .offset = data_off + b, .bytes = e - b });
        }
        return .{ .buf = buf, .bytes = dst, .entries = entries };
    }

    fn getEntry(m: *const DenseBufSt, name: []const u8) !StEntry {
        return m.entries.get(name) orelse {
            std.log.err("exlr8_model: missing tensor {s}", .{name});
            return error.MissingExlr8Tensor;
        };
    }
};

const MappedSt = struct {
    map: mtl.MappedFile,
    buf: mtl.Buffer,
    entries: std.StringHashMapUnmanaged(StEntry),

    fn open(a: std.mem.Allocator, device: mtl.Device, path: [:0]const u8) !MappedSt {
        const map = try mtl.MappedFile.open(path);
        errdefer map.deinit();
        if (map.size < 8) return error.BadSafetensors;
        const hlen = std.mem.readInt(u64, map.bytes[0..8], .little);
        if (hlen > 64 << 20 or 8 + hlen > map.size) return error.BadSafetensors;
        const data_off: usize = @intCast(8 + hlen);
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, map.bytes[8..data_off], .{});
        if (parsed != .object) return error.BadSafetensors;
        var entries: std.StringHashMapUnmanaged(StEntry) = .empty;
        var it = parsed.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            if (std.mem.startsWith(u8, kv.key_ptr.*, "__pad.")) continue;
            if (kv.value_ptr.* != .object) continue;
            const offs = kv.value_ptr.object.get("data_offsets") orelse continue;
            if (offs != .array or offs.array.items.len != 2) continue;
            const b: usize = @intCast(offs.array.items[0].integer);
            const e: usize = @intCast(offs.array.items[1].integer);
            if (e < b or data_off + e > map.size) return error.BadSafetensors;
            try entries.put(a, try a.dupe(u8, kv.key_ptr.*), .{ .offset = data_off + b, .bytes = e - b });
        }
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        return .{ .map = map, .buf = buf, .entries = entries };
    }

    fn get(m: *const MappedSt, name: []const u8) !Ref {
        const en = m.entries.get(name) orelse {
            std.log.err("exlr8_model: missing tensor {s}", .{name});
            return error.MissingExlr8Tensor;
        };
        return .{ .buf = m.buf, .off = en.offset };
    }

    fn getEntry(m: *const MappedSt, name: []const u8) !StEntry {
        return m.entries.get(name) orelse {
            std.log.err("exlr8_model: missing tensor {s}", .{name});
            return error.MissingExlr8Tensor;
        };
    }

    fn deinit(m: *MappedSt) void {
        m.buf.deinit();
        m.map.deinit();
    }

    /// Release clean file-backed mmap pages back to macOS free/inactive pool (for transient dense BF16 shards).
    fn deinitDontNeed(m: *MappedSt) void {
        m.buf.deinit();
        _ = std.c.madvise(@ptrCast(@alignCast(m.map.bytes.ptr)), m.map.bytes.len, std.c.MADV.DONTNEED);
        m.map.deinit();
    }
};

pub const QuantPair = struct { q: mtl.Buffer, s: mtl.Buffer };

/// A dense projection matrix in slice-interleaved BF16, Q8_0 (group-32), or affine Q4 (group-32).
pub const DenseMat = union(enum) {
    bf16: mtl.Buffer,
    q8: QuantPair,
    q4: QuantPair,

    pub fn deinit(m: DenseMat) void {
        switch (m) {
            .bf16 => |b| b.deinit(),
            .q8, .q4 => |x| {
                x.q.deinit();
                x.s.deinit();
            },
        }
    }

    pub fn bytes(m: DenseMat) usize {
        return switch (m) {
            .bf16 => |b| b.length(),
            .q8, .q4 => |x| x.q.length() + x.s.length(),
        };
    }

    pub fn appendBuffers(m: DenseMat, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        switch (m) {
            .bf16 => |b| try out.append(gpa, b),
            .q8, .q4 => |x| {
                try out.append(gpa, x.q);
                try out.append(gpa, x.s);
            },
        }
    }
};

pub const KdaWeights = struct {
    q: DenseMat,
    k: DenseMat,
    v: DenseMat,
    g: DenseMat,
    o: DenseMat,
    fa: DenseMat,
    fb: mtl.Buffer, // BF16 interleaved [W_local, 128] (K=128 < 256, tiny!)
    b: DenseMat,
    conv_q: mtl.Buffer, // full F32 [W_full, 1, 4] (tiny, indexed by global head)
    conv_k: mtl.Buffer,
    conv_v: mtl.Buffer,
    A_log: mtl.Buffer,
    dt_bias: mtl.Buffer,
    o_norm: mtl.Buffer,
};

pub const DsaIndexer = struct {
    wq_b: DenseMat, // [32*128, 1536] Q8
    wk: DenseMat, // [128, 7168] Q8
    k_norm_w: mtl.Buffer, // BF16 [128]
    k_norm_b: mtl.Buffer, // BF16 [128]
    weights_proj: DenseMat, // [32, 7168] Q8
};

pub const MlaWeights = struct {
    qa: DenseMat,
    qa_norm: mtl.Buffer,
    qb: DenseMat,
    kva: DenseMat,
    kva_norm: mtl.Buffer,
    kvb: mtl.Buffer, // BF16 [heads_local * 256, 512]
    g: DenseMat,
    o: DenseMat,
    dsa: ?DsaIndexer = null,
};

pub const DenseMlp = struct {
    gate: DenseMat,
    up: DenseMat,
    down: DenseMat,
};

pub const Exlr8Moe = struct {
    router: DenseMat,
    bias: mtl.Buffer,
    down: DenseMat, // routed_expert_down_proj [3584, 7168]
    norm: mtl.Buffer, // routed_expert_norm [3584]
    up: DenseMat, // routed_expert_up_proj [7168, 3584]
    // Zero-copy mmap'd EXLR8 files for this layer:
    index_map: MappedSt,
    k15_map: MappedSt,
    k2_map: ?MappedSt, // mapped ONLY on the rank that computes shared experts!
    // Resolved Refs into index_map / k15_map / k2_map:
    signs_in: Ref,
    signs_out: Ref,
    gate_t: Ref,
    up_t: Ref,
    down_t: Ref,
    gate_su: Ref,
    gate_svh: Ref,
    up_su: Ref,
    up_svh: Ref,
    down_suh: Ref,
    down_sv: Ref,
    // Shared K=2.0 refs (valid when k2_map != null):
    sh_signs_in: Ref,
    sh_signs_out: Ref,
    sh_gate_t: Ref,
    sh_up_t: Ref,
    sh_down_t: Ref,
    sh_gate_su: Ref,
    sh_gate_svh: Ref,
    sh_up_su: Ref,
    sh_up_svh: Ref,
    sh_down_suh: Ref,
    sh_down_sv: Ref,
};

pub const Layer = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    sa_res_norm: mtl.Buffer,
    sa_res_proj: mtl.Buffer,
    mlp_res_norm: mtl.Buffer,
    mlp_res_proj: mtl.Buffer,
    attn: union(enum) { kda: KdaWeights, mla: MlaWeights },
    mlp: union(enum) { dense: DenseMlp, moe: Exlr8Moe },
};

pub const Head = struct {
    vocab_map: mtl.MappedFile, // POSIX mmap of exlr8-vocab.safetensors (0 wired GPU RAM!)
    embed_off: usize, // byte offset of embed_tokens.bf16 inside vocab_map
    lm_head_off: usize, // byte offset of lm_head.bf16 inside vocab_map
    lm_head: DenseMat, // [vocab_local, 7168]
    norm: mtl.Buffer,
    res_norm: mtl.Buffer,
    res_proj: mtl.Buffer,
};

/// Optional hidden-state tap output for Rank-0 local DSpark drafting.
pub const TapOut = struct {
    layers: []const u32,
    buf: mtl.Buffer, // [rows_max, layers.len * H] bf16
    pipeline: mtl.Pipeline, // k3_dspark_tap_add
};

/// Optional speculative tree topology for Tree-KDA + Tree-MLA / Tree-DSA verification.
pub const TreeOpts = struct {
    parents: []const i32, // topological parent index per row (-1 for root)
    tree_base: u32, // KV cache slot index of row 0 (rows write to tree_base + r)
};

/// Pair transport hooks (hybrid system-coherent spin for decode / MTLSharedEvent seam for prefill).
pub const PairHooks = struct {
    ptr: *anyopaque,
    rank: u32,
    wbuf: mtl.Buffer,
    partFn: *const fn (ptr: *anyopaque) Ref,
    relayFn: *const fn (ptr: *anyopaque, e: *mtl.ComputeEncoder, bytes: usize, use_spin: bool) QueueTicket,

    pub const QueueTicket = struct { x: u32, send_off: usize, recv_off: usize, sync_off: usize, flag_off: usize, spin: bool };

    pub fn part(p: PairHooks) Ref {
        return p.partFn(p.ptr);
    }

    pub fn relay(p: PairHooks, e: *mtl.ComputeEncoder, bytes: usize, use_spin: bool) QueueTicket {
        return p.relayFn(p.ptr, e, bytes, use_spin);
    }
};

/// Extra scratch buffers needed by EXLR8 routed/shared kernels and DSA sparse indexer.
pub const Exlr8Scratch = struct {
    x_rot_lat: mtl.Buffer, // [R, 3584] f32
    x_rot_sh: mtl.Buffer, // [R, 7168] f32
    act_rot: mtl.Buffer, // [R * topk, owned_halves * 128] f32
    z_out: mtl.Buffer, // [R * topk, 3584] f32
    sh_act_rot: mtl.Buffer, // [R, 6144] f32
    part: mtl.Buffer, // >= 2 MiB split-K partial scratch for r1 routed/shared kernels
    bias_sum: mtl.Buffer, // 4 KiB Hadamard bias sums (x_sum_lat[0..64], x_sum_sh[64..128], act_sum[128..640], sh_act_sum[640..768])
    local_logits: mtl.Buffer, // [R, vocab/tp] bf16 (when tp==2)
    idx_q: mtl.Buffer, // [R, 32*128] f32
    idx_k_raw: mtl.Buffer, // [R, 128] f32
    idx_w: mtl.Buffer, // [R, 32] f32
    idx_scores: mtl.Buffer, // [R, score_stride] f32
    idx_list: mtl.Buffer, // [R, 2048] u32
    idx_nkeys: mtl.Buffer, // [R] u32
    score_stride: u32,
    // Tree-KDA + Tree-MLA scratch (<= 16 rows, ~1.3 MiB total)
    tree_meta: mtl.Buffer,
    tree_mask: mtl.Buffer,
    tree_qn: mtl.Buffer,
    tree_kn: mtl.Buffer,
    tree_tv: mtl.Buffer,
    tree_ta: mtl.Buffer,
    tree_beta: mtl.Buffer,
    tree_o: mtl.Buffer,

    pub fn init(device: mtl.Device, c: *const Config, rows_max: u32, owned_halves: u32, tp: u32, max_ctx: u32) !Exlr8Scratch {
        const opts = mtl.ResourceOptions.shared;
        const R: usize = (rows_max + 31) / 32 * 32;
        const P: usize = R * c.topk;
        const part_bytes = @max(@as(usize, 16 << 20), @as(usize, c.topk) * owned_halves * 16 * 128 * 4 + (8 << 20));
        const ss: usize = @max(@as(usize, max_ctx), 2048);
        const kda_heads_local: usize = c.kda_heads / tp;
        const kda_w: usize = kda_heads_local * c.kda_dim;
        return .{
            .x_rot_lat = try device.buffer(R * c.latent * 4, opts),
            .x_rot_sh = try device.buffer(R * c.hidden * 4, opts),
            .act_rot = try device.buffer(P * owned_halves * 128 * 4, opts),
            .z_out = try device.buffer(P * c.latent * 4, opts),
            .sh_act_rot = try device.buffer(R * c.shared_inter * 4, opts),
            .part = try device.buffer(part_bytes, opts),
            .bias_sum = try device.buffer(65536, opts),
            .local_logits = try device.buffer(R * (c.vocab / tp) * 2, opts),
            .idx_q = try device.buffer(R * 32 * 128 * 4, opts),
            .idx_k_raw = try device.buffer(R * 128 * 4, opts),
            .idx_w = try device.buffer(R * 32 * 4, opts),
            .idx_scores = try device.buffer(R * ss * 4, opts),
            .idx_list = try device.buffer(R * 2048 * 4, opts),
            .idx_nkeys = try device.buffer(R * 4, opts),
            .score_stride = @intCast(ss),
            .tree_meta = try device.buffer(16 * @sizeOf(ek.KdaTreeMeta), opts),
            .tree_mask = try device.buffer(16 * @sizeOf(u32), opts),
            .tree_qn = try device.buffer(16 * kda_w * 4, opts),
            .tree_kn = try device.buffer(16 * kda_w * 4, opts),
            .tree_tv = try device.buffer(16 * kda_w * 4, opts),
            .tree_ta = try device.buffer(16 * kda_w * 4, opts),
            .tree_beta = try device.buffer(16 * kda_heads_local * 4, opts),
            .tree_o = try device.buffer(16 * kda_w * 4, opts),
        };
    }

    pub fn xSumLat(s: *const Exlr8Scratch) Ref {
        return .{ .buf = s.bias_sum, .off = 0 };
    }
    pub fn xSumSh(s: *const Exlr8Scratch) Ref {
        return .{ .buf = s.bias_sum, .off = 2048 };
    }
    pub fn actSum(s: *const Exlr8Scratch) Ref {
        return .{ .buf = s.bias_sum, .off = 6144 };
    }
    pub fn shActSum(s: *const Exlr8Scratch) Ref {
        return .{ .buf = s.bias_sum, .off = 32768 };
    }

    pub fn buffers(s: *const Exlr8Scratch, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        inline for (.{ s.x_rot_lat, s.x_rot_sh, s.act_rot, s.z_out, s.sh_act_rot, s.part, s.bias_sum, s.local_logits, s.idx_q, s.idx_k_raw, s.idx_w, s.idx_scores, s.idx_list, s.idx_nkeys, s.tree_meta, s.tree_mask, s.tree_qn, s.tree_kn, s.tree_tv, s.tree_ta, s.tree_beta, s.tree_o }) |b|
            try out.append(gpa, b);
    }

    pub fn deinit(s: *Exlr8Scratch) void {
        inline for (.{ s.x_rot_lat, s.x_rot_sh, s.act_rot, s.z_out, s.sh_act_rot, s.part, s.bias_sum, s.local_logits, s.idx_q, s.idx_k_raw, s.idx_w, s.idx_scores, s.idx_list, s.idx_nkeys, s.tree_meta, s.tree_mask, s.tree_qn, s.tree_kn, s.tree_tv, s.tree_ta, s.tree_beta, s.tree_o }) |b| b.deinit();
    }
};

pub const LoadOptions = struct {
    tp: u32 = 1,
    rank: u32 = 0,
    quant_q8: bool = true,
    /// When true (with quant_q8), quantizes huge dense matrices (q/k/v/g/o, q_b, routed_down/up, layer0 MLP) to affine group-32 Q4, keeping sensitive small matrices (router, q_a, kv_a, f_a, b, lm_head) in Q8!
    quant_q4: bool = false,
    layers_limit: ?u32 = null,
    /// When true (default in TP=2), rank 1 runs all 48 shared K2 halves to balance rank 0's 16/8 routed halves!
    shared_on_rank1: bool = true,
    /// Optional progress logging
    verbose: bool = true,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    c: Config,
    tp: u32,
    rank: u32,
    quant_q8: bool,
    runs_shared: bool,
    slice: SliceInfo,
    layers: []Layer,
    ready: usize = 0,
    head: ?Head = null,
    dense_bytes: u64 = 0,
    expert_bytes: u64 = 0,

    pub fn isExlr8Dir(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) bool {
        const p = std.fs.path.join(gpa, &.{ dir, "dense", "exlr8-vocab.safetensors" }) catch return false;
        defer gpa.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch return false;
        return true;
    }

    pub fn readSlice(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !SliceInfo {
        const p = try std.fs.path.join(gpa, &.{ dir, "SLICE.json" });
        defer gpa.free(p);
        const text = std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(64 << 10)) catch |e| switch (e) {
            error.FileNotFound => return .{},
            else => return e,
        };
        defer gpa.free(text);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadSliceJson;
        const o = parsed.value.object;
        const h = o.get("halves") orelse return error.BadSliceJson;
        if (h != .array or h.array.items.len != 2) return error.BadSliceJson;
        return .{
            .rank = if (o.get("rank")) |v| @intCast(v.integer) else 0,
            .half_lo = @intCast(h.array.items[0].integer),
            .half_hi = @intCast(h.array.items[1].integer),
            .units = if (o.get("units")) |v| @intCast(v.integer) else 24,
        };
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        dir: []const u8,
        opts: LoadOptions,
    ) !Model {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
        defer gpa.free(cfg_bytes);
        var c = try @import("config.zig").parse(gpa, cfg_bytes);
        const nlayers: u32 = opts.layers_limit orelse c.layers;
        if (nlayers > c.layers) return error.BadLayerCount;
        c.layers = nlayers;

        const slice = try readSlice(io, gpa, dir);
        const runs_shared = if (opts.tp == 1) true else if (opts.shared_on_rank1) (opts.rank == 1) else (opts.rank == 0);

        var m: Model = .{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .c = c,
            .tp = opts.tp,
            .rank = opts.rank,
            .quant_q8 = opts.quant_q8,
            .runs_shared = runs_shared,
            .slice = slice,
            .layers = try gpa.alloc(Layer, nlayers),
        };
        errdefer m.deinit();

        const H = c.hidden;
        const W_full = c.kdaWidth();
        const kda_heads_local = c.kda_heads / opts.tp;
        const W_local = kda_heads_local * c.kda_dim;
        const mla_heads_local = c.mla_heads / opts.tp;
        const dense_inter_local = c.dense_inter / opts.tp;

        var dense_scratch: ?mtl.Buffer = null;
        defer if (dense_scratch) |b| b.deinit();

        for (0..nlayers) |li| {
            const i: u32 = @intCast(li);
            var tmp_arena = std.heap.ArenaAllocator.init(gpa);
            defer tmp_arena.deinit();
            const ta = tmp_arena.allocator();

            const dpath = try std.fmt.allocPrintSentinel(ta, "{s}/dense/exlr8-dense-{d:0>3}.safetensors", .{ dir, i }, 0);
            const dmap = try DenseBufSt.load(ta, device, dpath, &dense_scratch);

            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);

            var l: Layer = undefined;
            l.in_norm = try copyTensor(device, &dmap, "input_layernorm.weight", 0, H * 2);
            l.post_norm = try copyTensor(device, &dmap, "post_attention_layernorm.weight", 0, H * 2);
            l.sa_res_norm = try copyTensor(device, &dmap, "self_attention_res_norm.weight", 0, H * 2);
            l.sa_res_proj = try copyTensor(device, &dmap, "self_attention_res_proj.bf16", 0, H * 2);
            l.mlp_res_norm = try copyTensor(device, &dmap, "mlp_res_norm.weight", 0, H * 2);
            l.mlp_res_proj = try copyTensor(device, &dmap, "mlp_res_proj.bf16", 0, H * 2);
            m.dense_bytes += 6 * H * 2;

            const big_mode: MatMode = if (!opts.quant_q8) .bf16 else if (opts.quant_q4) .q4 else .q8;
            const small_mode: MatMode = if (!opts.quant_q8) .bf16 else .q8;

            if (c.kind(i) == .kda) {
                const row0 = opts.rank * W_local;
                const h0 = opts.rank * kda_heads_local;
                var kw: KdaWeights = undefined;
                kw.q = try loadMat(device, enc, k, exk, &dmap, "self_attn.q_proj.bf16", W_local, H, row0, 0, H, big_mode);
                kw.k = try loadMat(device, enc, k, exk, &dmap, "self_attn.k_proj.bf16", W_local, H, row0, 0, H, big_mode);
                kw.v = try loadMat(device, enc, k, exk, &dmap, "self_attn.v_proj.bf16", W_local, H, row0, 0, H, big_mode);
                kw.g = try loadMat(device, enc, k, exk, &dmap, "self_attn.g_proj.bf16", W_local, H, row0, 0, H, big_mode);
                kw.o = try loadMat(device, enc, k, exk, &dmap, "self_attn.o_proj.bf16", H, W_local, 0, row0, W_full, big_mode);
                kw.fa = try loadMat(device, enc, k, exk, &dmap, "self_attn.f_a_proj.bf16", c.kda_dim, H, 0, 0, H, small_mode);
                kw.fb = try loadBf16Interleaved(device, enc, k, &dmap, "self_attn.f_b_proj.bf16", W_local, c.kda_dim, row0, 0, c.kda_dim);
                kw.b = try loadMat(device, enc, k, exk, &dmap, "self_attn.b_proj.bf16", kda_heads_local, H, h0, 0, H, small_mode);
                kw.conv_q = try copyWhole(device, &dmap, "self_attn.q_conv1d.weight");
                kw.conv_k = try copyWhole(device, &dmap, "self_attn.k_conv1d.weight");
                kw.conv_v = try copyWhole(device, &dmap, "self_attn.v_conv1d.weight");
                kw.A_log = try copyWhole(device, &dmap, "self_attn.A_log");
                kw.dt_bias = try copyWhole(device, &dmap, "self_attn.dt_bias");
                kw.o_norm = try copyWhole(device, &dmap, "self_attn.o_norm.weight");
                m.dense_bytes += kw.q.bytes() + kw.k.bytes() + kw.v.bytes() + kw.g.bytes() + kw.o.bytes() + kw.fa.bytes() + kw.fb.length() + kw.b.bytes();
                l.attn = .{ .kda = kw };
            } else {
                const q_row0 = opts.rank * mla_heads_local * c.qHead();
                const g_row0 = opts.rank * mla_heads_local * c.v_dim;
                const kvb_row0 = opts.rank * mla_heads_local * (c.nope + c.v_dim);
                const kvb_rows = mla_heads_local * (c.nope + c.v_dim);
                var mw: MlaWeights = undefined;
                mw.qa = try loadMat(device, enc, k, exk, &dmap, "self_attn.q_a_proj.bf16", c.q_lora, H, 0, 0, H, small_mode);
                mw.qa_norm = try copyWhole(device, &dmap, "self_attn.q_a_layernorm.weight");
                mw.qb = try loadMat(device, enc, k, exk, &dmap, "self_attn.q_b_proj.bf16", mla_heads_local * c.qHead(), c.q_lora, q_row0, 0, c.q_lora, big_mode);
                mw.kva = try loadMat(device, enc, k, exk, &dmap, "self_attn.kv_a_proj_with_mqa.bf16", c.kv_lora + c.rope, H, 0, 0, H, small_mode);
                mw.kva_norm = try copyWhole(device, &dmap, "self_attn.kv_a_layernorm.weight");
                mw.kvb = try copyTensor(device, &dmap, "self_attn.kv_b_proj.bf16", @as(usize, kvb_row0) * c.kv_lora * 2, @as(usize, kvb_rows) * c.kv_lora * 2);
                mw.g = try loadMat(device, enc, k, exk, &dmap, "self_attn.g_proj.bf16", mla_heads_local * c.v_dim, H, g_row0, 0, H, big_mode);
                mw.o = try loadMat(device, enc, k, exk, &dmap, "self_attn.o_proj.bf16", H, mla_heads_local * c.v_dim, 0, g_row0, c.mla_heads * c.v_dim, big_mode);
                mw.dsa = null;
                if (c.dsa) |dsa| {
                    const idx: DsaIndexer = .{
                        .wq_b = try loadMat(device, enc, k, exk, &dmap, "self_attn.indexer.wq_b.bf16", dsa.heads * dsa.dim, c.q_lora, 0, 0, c.q_lora, small_mode),
                        .wk = try loadMat(device, enc, k, exk, &dmap, "self_attn.indexer.wk.bf16", dsa.dim, H, 0, 0, H, small_mode),
                        .k_norm_w = try copyWhole(device, &dmap, "self_attn.indexer.k_norm.weight"),
                        .k_norm_b = try copyWhole(device, &dmap, "self_attn.indexer.k_norm.bias"),
                        .weights_proj = try loadMat(device, enc, k, exk, &dmap, "self_attn.indexer.weights_proj.bf16", dsa.heads, H, 0, 0, H, small_mode),
                    };
                    m.dense_bytes += idx.wq_b.bytes() + idx.wk.bytes() + idx.weights_proj.bytes() + idx.k_norm_w.length() + idx.k_norm_b.length();
                    mw.dsa = idx;
                }
                m.dense_bytes += mw.qa.bytes() + mw.qb.bytes() + mw.kva.bytes() + mw.kvb.length() + mw.g.bytes() + mw.o.bytes();
                l.attn = .{ .mla = mw };
            }

            if (!c.isMoe(i)) {
                const row0 = opts.rank * dense_inter_local;
                const dm: DenseMlp = .{
                    .gate = try loadMat(device, enc, k, exk, &dmap, "mlp.gate_proj.bf16", dense_inter_local, H, row0, 0, H, big_mode),
                    .up = try loadMat(device, enc, k, exk, &dmap, "mlp.up_proj.bf16", dense_inter_local, H, row0, 0, H, big_mode),
                    .down = try loadMat(device, enc, k, exk, &dmap, "mlp.down_proj.bf16", H, dense_inter_local, 0, row0, c.dense_inter, big_mode),
                };
                m.dense_bytes += dm.gate.bytes() + dm.up.bytes() + dm.down.bytes();
                l.mlp = .{ .dense = dm };
            } else {
                var moe: Exlr8Moe = undefined;
                moe.router = try loadMat(device, enc, k, exk, &dmap, "block_sparse_moe.gate.bf16", c.experts, H, 0, 0, H, small_mode);
                moe.bias = try copyWhole(device, &dmap, "block_sparse_moe.gate.e_score_correction_bias");
                moe.down = try loadMat(device, enc, k, exk, &dmap, "block_sparse_moe.routed_expert_down_proj.bf16", c.latent, H, 0, 0, H, big_mode);
                moe.norm = try copyWhole(device, &dmap, "block_sparse_moe.routed_expert_norm.weight");
                moe.up = try loadMat(device, enc, k, exk, &dmap, "block_sparse_moe.routed_expert_up_proj.bf16", H, c.latent, 0, 0, c.latent, big_mode);
                m.dense_bytes += moe.router.bytes() + moe.down.bytes() + moe.up.bytes();

                const ma = m.arena.allocator();
                const ipath = try std.fmt.allocPrintSentinel(ma, "{s}/experts/exlr8-layer-{d:0>3}.index.safetensors", .{ dir, i }, 0);
                const k15path = try std.fmt.allocPrintSentinel(ma, "{s}/experts/exlr8-layer-{d:0>3}.k1p5.safetensors", .{ dir, i }, 0);
                moe.index_map = try MappedSt.open(ma, device, ipath);
                moe.k15_map = try MappedSt.open(ma, device, k15path);
                m.expert_bytes += moe.index_map.map.size + moe.k15_map.map.size;

                moe.signs_in = try moe.index_map.get("signs.in");
                moe.signs_out = try moe.index_map.get("signs.out");
                moe.gate_t = try moe.k15_map.get("trellis.gate.pmul1x-f16");
                moe.up_t = try moe.k15_map.get("trellis.up.pmul1x-f16");
                moe.down_t = try moe.k15_map.get("trellis.down.pmul1x-f16");
                moe.gate_su = try moe.index_map.get("k1p5.gate.su_block");
                moe.gate_svh = try moe.index_map.get("k1p5.gate.svh");
                moe.up_su = try moe.index_map.get("k1p5.up.su_block");
                moe.up_svh = try moe.index_map.get("k1p5.up.svh");
                moe.down_suh = try moe.index_map.get("k1p5.down.suh");
                moe.down_sv = try moe.index_map.get("k1p5.down.sv_block");

                if (runs_shared) {
                    const k2path = try std.fmt.allocPrintSentinel(ma, "{s}/experts/exlr8-layer-{d:0>3}.k2.safetensors", .{ dir, i }, 0);
                    moe.k2_map = try MappedSt.open(ma, device, k2path);
                    m.expert_bytes += moe.k2_map.?.map.size;
                    moe.sh_signs_in = try moe.index_map.get("shared.signs.in");
                    moe.sh_signs_out = try moe.index_map.get("shared.signs.out");
                    moe.sh_gate_t = try moe.k2_map.?.get("shared.trellis.gate.pmul1x-f16");
                    moe.sh_up_t = try moe.k2_map.?.get("shared.trellis.up.pmul1x-f16");
                    moe.sh_down_t = try moe.k2_map.?.get("shared.trellis.down.pmul1x-f16");
                    moe.sh_gate_su = try moe.index_map.get("shared.k2.gate.su_block");
                    moe.sh_gate_svh = try moe.index_map.get("shared.k2.gate.svh");
                    moe.sh_up_su = try moe.index_map.get("shared.k2.up.su_block");
                    moe.sh_up_svh = try moe.index_map.get("shared.k2.up.svh");
                    moe.sh_down_suh = try moe.index_map.get("shared.k2.down.suh");
                    moe.sh_down_sv = try moe.index_map.get("shared.k2.down.sv_block");
                } else {
                    moe.k2_map = null;
                    moe.sh_signs_in = undefined;
                    moe.sh_signs_out = undefined;
                    moe.sh_gate_t = undefined;
                    moe.sh_up_t = undefined;
                    moe.sh_down_t = undefined;
                    moe.sh_gate_su = undefined;
                    moe.sh_gate_svh = undefined;
                    moe.sh_up_su = undefined;
                    moe.sh_up_svh = undefined;
                    moe.sh_down_suh = undefined;
                    moe.sh_down_sv = undefined;
                }
                l.mlp = .{ .moe = moe };
            }

            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("exlr8_model: GPU load/quantize failed on layer {d}: {s}", .{ i, msg });
                return error.GpuFailed;
            }
            m.layers[i] = l;
            m.ready += 1;
            if (opts.verbose and (i == 0 or (i + 1) % 16 == 0 or i + 1 == nlayers)) {
                std.log.info("kimi-exlr8 rank {d}/{d}: loaded layer {d}/{d} (dense {d:.1} GiB, experts {d:.1} GiB)", .{
                    opts.rank,
                    opts.tp,
                    i + 1,
                    nlayers,
                    @as(f64, @floatFromInt(m.dense_bytes)) / (1 << 30),
                    @as(f64, @floatFromInt(m.expert_bytes)) / (1 << 30),
                });
            }
        }

        // Load vocab (zero-copy POSIX mmap for embed_tokens: 0 wired GPU RAM!) & LM head (partial F_NOCACHE pread of local slice only!)
        {
            var tmp_arena = std.heap.ArenaAllocator.init(gpa);
            defer tmp_arena.deinit();
            const ta = tmp_arena.allocator();
            const vpath = try std.fmt.allocPrintSentinel(ta, "{s}/dense/exlr8-vocab.safetensors", .{dir}, 0);
            const vocab_map = try mtl.MappedFile.open(vpath);
            errdefer vocab_map.deinit();
            if (vocab_map.size < 8) return error.BadSafetensors;
            const hlen = std.mem.readInt(u64, vocab_map.bytes[0..8], .little);
            if (hlen > 64 << 20 or 8 + hlen > vocab_map.size) return error.BadSafetensors;
            const data_off: usize = @intCast(8 + hlen);
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, ta, vocab_map.bytes[8..data_off], .{});
            if (parsed != .object) return error.BadSafetensors;
            var entries: std.StringHashMapUnmanaged(StEntry) = .empty;
            var it = parsed.object.iterator();
            while (it.next()) |kv| {
                if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__") or std.mem.startsWith(u8, kv.key_ptr.*, "__pad.")) continue;
                if (kv.value_ptr.* != .object) continue;
                const offs = kv.value_ptr.object.get("data_offsets") orelse continue;
                if (offs != .array or offs.array.items.len != 2) continue;
                const b: usize = @intCast(offs.array.items[0].integer);
                const e: usize = @intCast(offs.array.items[1].integer);
                if (e < b or data_off + e > vocab_map.size) return error.BadSafetensors;
                try entries.put(ta, kv.key_ptr.*, .{ .offset = data_off + b, .bytes = e - b });
            }
            const embed_en = entries.get("embed_tokens.bf16") orelse return error.MissingExlr8Tensor;
            const lm_en = entries.get("lm_head.bf16") orelse return error.MissingExlr8Tensor;
            const norm_en = entries.get("norm.weight") orelse return error.MissingExlr8Tensor;
            const rn_en = entries.get("output_attn_res_norm.weight") orelse return error.MissingExlr8Tensor;
            const rp_en = entries.get("output_attn_res_proj.bf16") orelse return error.MissingExlr8Tensor;

            // Read ONLY local half of lm_head via F_NOCACHE pread into reusable dense_scratch (~1.1 GiB instead of 4.4 GiB!)
            const v_local = c.vocab / opts.tp;
            const v_row0 = opts.rank * v_local;
            const lm_bytes: usize = @as(usize, v_local) * H * 2;
            const lm_file_off: usize = lm_en.offset + @as(usize, v_row0) * H * 2;
            if (dense_scratch == null or dense_scratch.?.length() < lm_bytes) {
                if (dense_scratch) |old| old.deinit();
                dense_scratch = try device.buffer(std.mem.alignForward(usize, lm_bytes, 16384), mtl.ResourceOptions.shared);
            }
            {
                const fd = std.c.open(vpath.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
                if (fd < 0) return error.FileOpenFailed;
                defer _ = std.c.close(fd);
                _ = std.c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
                const dst = dense_scratch.?.slice(u8, lm_bytes);
                var off: usize = 0;
                while (off < lm_bytes) {
                    const chunk = @min(lm_bytes - off, 64 << 20);
                    const n = std.c.pread(fd, dst.ptr + off, chunk, @intCast(lm_file_off + off));
                    if (n <= 0) return error.FileReadFailed;
                    off += @intCast(n);
                }
            }

            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);

            const head_mode: MatMode = if (!opts.quant_q8) .bf16 else .q8;
            const lm_mat: DenseMat = blk: {
                if (head_mode == .bf16) {
                    const dst = try device.buffer(lm_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                    k.interleaved(enc, .{ .buf = dense_scratch.? }, .{ .buf = dst }, v_local, H);
                    break :blk .{ .bf16 = dst };
                }
                const mopts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
                const wq = try device.buffer(@as(usize, v_local) * H, mopts);
                errdefer wq.deinit();
                const ws = try device.buffer(@as(usize, v_local) * (H / 32) * 2, mopts);
                errdefer ws.deinit();
                exk.q8Quantize(enc, .{ .buf = dense_scratch.? }, .{ .buf = wq }, .{ .buf = ws }, .{
                    .K = H,
                    .N = v_local,
                    .src_stride = H,
                    .src_col0 = 0,
                });
                break :blk .{ .q8 = .{ .q = wq, .s = ws } };
            };
            const copySlice = struct {
                fn f(dev: mtl.Device, bytes: []const u8, en: StEntry) !mtl.Buffer {
                    const buf = try dev.buffer(en.bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                    @memcpy(buf.slice(u8, en.bytes), bytes[en.offset..][0..en.bytes]);
                    return buf;
                }
            }.f;
            const hd: Head = .{
                .vocab_map = vocab_map,
                .embed_off = embed_en.offset,
                .lm_head_off = lm_en.offset,
                .lm_head = lm_mat,
                .norm = try copySlice(device, vocab_map.bytes, norm_en),
                .res_norm = try copySlice(device, vocab_map.bytes, rn_en),
                .res_proj = try copySlice(device, vocab_map.bytes, rp_en),
            };
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("exlr8_model: vocab load failed: {s}", .{msg});
                return error.GpuFailed;
            }
            m.dense_bytes += hd.lm_head.bytes();
            m.head = hd;
        }
        return m;
    }

    pub fn buffers(m: *const Model, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, include_k15: bool) !void {
        for (m.layers[0..m.ready]) |l| {
            inline for (.{ l.in_norm, l.post_norm, l.sa_res_norm, l.sa_res_proj, l.mlp_res_norm, l.mlp_res_proj }) |b|
                try out.append(gpa, b);
            switch (l.attn) {
                .kda => |a| {
                    inline for (.{ a.q, a.k, a.v, a.g, a.o, a.fa, a.b }) |mat| try mat.appendBuffers(out, gpa);
                    inline for (.{ a.fb, a.conv_q, a.conv_k, a.conv_v, a.A_log, a.dt_bias, a.o_norm }) |b| try out.append(gpa, b);
                },
                .mla => |a| {
                    inline for (.{ a.qa, a.qb, a.kva, a.g, a.o }) |mat| try mat.appendBuffers(out, gpa);
                    inline for (.{ a.qa_norm, a.kva_norm, a.kvb }) |b| try out.append(gpa, b);
                    if (a.dsa) |idx| {
                        inline for (.{ idx.wq_b, idx.wk, idx.weights_proj }) |mat| try mat.appendBuffers(out, gpa);
                        try out.append(gpa, idx.k_norm_w);
                        try out.append(gpa, idx.k_norm_b);
                    }
                },
            }
            switch (l.mlp) {
                .dense => |d| {
                    try d.gate.appendBuffers(out, gpa);
                    try d.up.appendBuffers(out, gpa);
                    try d.down.appendBuffers(out, gpa);
                },
                .moe => |mo| {
                    try mo.router.appendBuffers(out, gpa);
                    try mo.down.appendBuffers(out, gpa);
                    try mo.up.appendBuffers(out, gpa);
                    try out.append(gpa, mo.bias);
                    try out.append(gpa, mo.norm);
                    try out.append(gpa, mo.index_map.buf);
                    if (include_k15) try out.append(gpa, mo.k15_map.buf);
                    if (mo.k2_map) |k2| try out.append(gpa, k2.buf);
                },
            }
        }
        if (m.head) |h| {
            try h.lm_head.appendBuffers(out, gpa);
            inline for (.{ h.norm, h.res_norm, h.res_proj }) |b| try out.append(gpa, b);
        }
    }

    pub fn deinit(m: *Model) void {
        for (m.layers[0..m.ready]) |*l| {
            inline for (.{ l.in_norm, l.post_norm, l.sa_res_norm, l.sa_res_proj, l.mlp_res_norm, l.mlp_res_proj }) |b| b.deinit();
            switch (l.attn) {
                .kda => |a| {
                    inline for (.{ a.q, a.k, a.v, a.g, a.o, a.fa, a.b }) |mat| mat.deinit();
                    inline for (.{ a.fb, a.conv_q, a.conv_k, a.conv_v, a.A_log, a.dt_bias, a.o_norm }) |b| b.deinit();
                },
                .mla => |a| {
                    inline for (.{ a.qa, a.qb, a.kva, a.g, a.o }) |mat| mat.deinit();
                    inline for (.{ a.qa_norm, a.kva_norm, a.kvb }) |b| b.deinit();
                    if (a.dsa) |idx| {
                        inline for (.{ idx.wq_b, idx.wk, idx.weights_proj }) |mat| mat.deinit();
                        idx.k_norm_w.deinit();
                        idx.k_norm_b.deinit();
                    }
                },
            }
            switch (l.mlp) {
                .dense => |d| {
                    d.gate.deinit();
                    d.up.deinit();
                    d.down.deinit();
                },
                .moe => |*mo| {
                    mo.router.deinit();
                    mo.down.deinit();
                    mo.up.deinit();
                    mo.bias.deinit();
                    mo.norm.deinit();
                    mo.index_map.deinit();
                    mo.k15_map.deinit();
                    if (mo.k2_map) |*k2| k2.deinit();
                },
            }
        }
        if (m.head) |h| {
            h.vocab_map.deinit();
            h.lm_head.deinit();
            inline for (.{ h.norm, h.res_norm, h.res_proj }) |b| b.deinit();
        }
        m.gpa.free(m.layers);
        m.arena.deinit();
    }

    /// CPU-side embedding lookup from zero-copy mmap'd embed_tokens.bf16 (0 wired GPU RAM, ~1 us/tok!).
    pub fn fillEmbed(m: *const Model, sc: *const round.Scratch) void {
        const h = m.head orelse return;
        const row_bytes: usize = @as(usize, m.c.hidden) * 2;
        const ids = sc.ids.slice(u32, sc.rows);
        const dst = sc.prefix.slice(u8, @as(usize, sc.rows) * row_bytes);
        for (ids, 0..) |id, r| {
            @memcpy(dst[r * row_bytes ..][0..row_bytes], h.vocab_map.bytes[h.embed_off + @as(usize, id) * row_bytes ..][0..row_bytes]);
        }
    }

    /// Run full forward pass across `chunk_layers`-sized command buffers so 256 GB Macs bound transient Metal wired memory!
    pub fn runForward(
        m: *const Model,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        sc: *round.Scratch,
        exsc: *const Exlr8Scratch,
        st: *const State,
        pair: ?PairHooks,
        chunk_layers: u32,
    ) !f64 {
        return m.runForwardWithTaps(queue, k, exk, sc, exsc, st, pair, chunk_layers, null);
    }

    pub fn runForwardWithTaps(
        m: *const Model,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        sc: *round.Scratch,
        exsc: *const Exlr8Scratch,
        st: *const State,
        pair: ?PairHooks,
        chunk_layers: u32,
        taps: ?TapOut,
    ) !f64 {
        return m.runForwardTree(queue, k, exk, sc, exsc, st, pair, chunk_layers, taps, null);
    }

    pub fn runForwardTree(
        m: *const Model,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        sc: *round.Scratch,
        exsc: *const Exlr8Scratch,
        st: *const State,
        pair: ?PairHooks,
        chunk_layers: u32,
        taps: ?TapOut,
        tree: ?TreeOpts,
    ) !f64 {
        const c = &m.c;
        const H = c.hidden;
        if (c.dsa != null and !st.limits.dsa_sparse) for (sc.mrows.slice(kernels.MlaRow, sc.rows)) |r| try c.checkEnd(r.pos, 1);
        const h = m.head orelse return error.MissingHead;
        m.fillEmbed(sc);

        // Prepare Tree-KDA metadata (if tree != null OR any segment has a non-contiguous kept_path to replay)
        var any_noncontig = false;
        var max_seg_rows: u32 = 0;
        const ksegs = sc.kseg.slice(kernels.KdaSeg, sc.nseg);
        for (ksegs) |seg| {
            if (st.streams[seg.slot].noncontig_kept) any_noncontig = true;
            max_seg_rows = @max(max_seg_rows, seg.rows);
        }
        const use_kda_tree = (tree != null) or (any_noncontig and max_seg_rows <= 16 and sc.nseg <= 16);
        if (use_kda_tree) {
            std.debug.assert(sc.nseg <= 16 and max_seg_rows <= 16);
            const metas = exsc.tree_meta.slice(ek.KdaTreeMeta, sc.nseg);
            for (ksegs, 0..) |seg, si| {
                metas[si].kept_path = st.streams[seg.slot].kept_path;
                if (tree) |tr| {
                    std.debug.assert(sc.nseg == 1 and tr.parents.len == seg.rows);
                    for (0..seg.rows) |r| metas[si].parents[r] = tr.parents[r];
                } else {
                    for (0..seg.rows) |r| metas[si].parents[r] = @as(i32, @intCast(r)) - 1;
                }
            }
        }
        if (tree) |tr| {
            std.debug.assert(tr.parents.len == sc.rows and sc.rows <= 16);
            const masks = exsc.tree_mask.slice(u32, sc.rows);
            for (0..sc.rows) |r| {
                var mask: u32 = @as(u32, 1) << @intCast(r);
                var p: i32 = tr.parents[r];
                while (p >= 0) {
                    mask |= @as(u32, 1) << @intCast(p);
                    p = tr.parents[@intCast(p)];
                }
                masks[r] = mask;
            }
        }

        const step: usize = if (chunk_layers == 0 or chunk_layers >= m.ready) m.ready else chunk_layers;
        var total_s: f64 = 0;

        var start: usize = 0;
        const conc = sc.rows <= 16;
        while (start < m.ready) {
            const end = @min(m.ready, start + step);
            const is_last = end == m.ready;

            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            var enc = cb.compute(if (conc) .concurrent else .serial);

            for (start..end) |li| {
                const tap_mode: u32 = blk: {
                    const raw = std.c.getenv("KIMI_TAP_MODE") orelse break :blk 2;
                    break :blk std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 2;
                };
                var pre_tap: ?struct { buf: mtl.Buffer, idx: u32, count: u32 } = null;
                if (taps) |t| {
                    if (tap_mode == 1) {
                        for (t.layers, 0..) |tl, j| if (tl + 1 == li) {
                            pre_tap = .{ .buf = t.buf, .idx = @intCast(j), .count = @intCast(t.layers.len) };
                        };
                    } else if (tap_mode == 2) {
                        for (t.layers, 0..) |tl, j| if (tl == li) {
                            pre_tap = .{ .buf = t.buf, .idx = @intCast(j), .count = @intCast(t.layers.len) };
                        };
                    }
                }
                m.encodeLayerTap(&enc, k, exk, sc, exsc, st, pair, @intCast(li), &m.layers[li], conc, if (pre_tap) |pt| .{ .buf = pt.buf, .idx = pt.idx, .count = pt.count } else null, use_kda_tree, max_seg_rows, tree) catch |err| {
                    enc.end();
                    return err;
                };
                if (taps) |t| if (tap_mode == 0) {
                    for (t.layers, 0..) |tl, j| if (tl == li) {
                        enc.setPipeline(t.pipeline);
                        enc.setBuffer(sc.prefix, 0, 0);
                        enc.setBuffer(sc.delta, 0, 1);
                        enc.setBuffer(t.buf, 0, 2);
                        enc.setValue([4]u32{ H, sc.rows, @intCast(j), @intCast(t.layers.len) }, 3);
                        enc.dispatchGroups(mtl.Size.of((H / 8 + 255) / 256, sc.rows, 1), mtl.Size.of(256, 1, 1));
                        if (conc) enc.barrier();
                    };
                };
            }
            if (is_last) {
                const tap_mode: u32 = blk: {
                    const raw = std.c.getenv("KIMI_TAP_MODE") orelse break :blk 2;
                    break :blk std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 2;
                };
                var final_tap: ?struct { buf: mtl.Buffer, idx: u32, count: u32 } = null;
                if (taps) |t| if (tap_mode == 1) {
                    for (t.layers, 0..) |tl, j| if (tl == m.ready - 1) {
                        final_tap = .{ .buf = t.buf, .idx = @intCast(j), .count = @intCast(t.layers.len) };
                    };
                };
                const res_args: kernels.ResArgs = .{
                    .D = H,
                    .rows = sc.rows,
                    .blocks = (@as(u32, @intCast(m.ready)) - 1) / c.block + 1,
                    .flags = kernels.res_delta | kernels.res_prefix,
                    .eps = c.eps,
                };
                if (final_tap) |ft| {
                    exk.resNormTap(enc, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), .{ .buf = h.res_norm }, .{ .buf = h.res_proj }, .{ .buf = h.norm }, sc.ref("xin"), .{ .buf = ft.buf }, res_args, ft.idx, ft.count);
                } else {
                    k.resNorm(enc, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), .{ .buf = h.res_norm }, .{ .buf = h.res_proj }, .{ .buf = h.norm }, sc.ref("xin"), res_args);
                }
                if (conc) enc.barrier();
                const v_local = c.vocab / m.tp;
                const last_only = sc.rows > 16;
                const head_rows: u32 = if (last_only) 1 else sc.rows;
                const xin_head = if (last_only) sc.ref("xin").at(@as(usize, sc.rows - 1) * H * 2) else sc.ref("xin");
                const logits_head = if (last_only) sc.ref("logits").at(@as(usize, sc.rows - 1) * c.vocab * 2) else sc.ref("logits");
                const tokens_head = if (last_only) sc.ref("tokens").at(@as(usize, sc.rows - 1) * 4) else sc.ref("tokens");
                if (pair) |p| {
                    const dst = p.part();
                    matRows(k, exk, enc, xin_head, h.lm_head, dst, sc.ref("part"), false, H, v_local, head_rows, H, v_local);
                    if (conc) enc.barrier();
                    const tkt = p.relay(&enc, @as(usize, head_rows) * v_local * 2, sc.rows <= 16);
                    exk.pairGatherBf16(
                        enc,
                        .{ .buf = p.wbuf, .off = tkt.sync_off },
                        .{ .buf = p.wbuf, .off = tkt.flag_off },
                        .{ .buf = p.wbuf, .off = tkt.send_off },
                        .{ .buf = p.wbuf, .off = tkt.recv_off },
                        logits_head,
                        head_rows,
                        v_local,
                        c.vocab,
                        p.rank,
                        if (tkt.spin) tkt.x else 0,
                    );
                    if (conc and !tkt.spin) enc.barrier();
                } else {
                    matRows(k, exk, enc, xin_head, h.lm_head, logits_head, sc.ref("part"), false, H, v_local, head_rows, H, c.vocab);
                    if (conc) enc.barrier();
                }
                k.greedy(enc, logits_head, tokens_head, head_rows, c.vocab);
            }
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("kimi-exlr8 GPU failed on layers {d}..{d}: {s}", .{ start, end, msg });
                return error.KimiGpuFailed;
            }
            total_s += cb.gpuSeconds();
            start = end;
        }
        return total_s;
    }

    /// In-place sequential compaction of winning tree path into contiguous MLA KV + DSA index slots.
    /// Runs in ~25 us total across all 23 MLA layers when `path` has any non-contiguous index (`path[i] != i`).
    pub fn compactMla(
        m: *const Model,
        queue: mtl.Queue,
        exk: *const ek.Exlr8Kernels,
        st: *const State,
        slot: u32,
        base_pos: u32,
        path: []const u32,
    ) !void {
        var needs = false;
        for (path, 0..) |p, i| {
            if (p != i) {
                needs = true;
                break;
            }
        }
        if (!needs) return;
        std.debug.assert(path.len <= 16);
        var path_arr: [16]u32 = @splat(0);
        @memcpy(path_arr[0..path.len], path);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        for (0..m.ready) |li| {
            const i: u32 = @intCast(li);
            if (m.c.kind(i) != .mla) continue;
            const has_idx = st.limits.dsa_sparse and st.mla_idx[i] != null;
            exk.mlaCompact(enc, .{
                .mla_cache = st.mlaCache(i),
                .idx_cache = if (has_idx) st.mlaIdxCache(i) else 0,
                .slot = slot,
                .slot_keys = st.limits.max_ctx,
                .base_pos = base_pos,
                .path_len = @intCast(path.len),
                .has_idx = @intFromBool(has_idx),
                .path = path_arr,
            });
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("kimi-exlr8 compactMla GPU failed: {s}", .{msg});
            return error.KimiGpuFailed;
        }
    }

    /// Encode full forward pass (embed -> all loaded layers -> final norm + lm_head) into `e`.
    pub fn encodeForward(
        m: *const Model,
        e: *mtl.ComputeEncoder,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        sc: *round.Scratch,
        exsc: *const Exlr8Scratch,
        st: *const State,
        pair: ?PairHooks,
    ) !void {
        const c = &m.c;
        const H = c.hidden;
        if (c.dsa != null and !st.limits.dsa_sparse) for (sc.mrows.slice(kernels.MlaRow, sc.rows)) |r| try c.checkEnd(r.pos, 1);

        const h = m.head orelse return error.MissingHead;
        m.fillEmbed(sc);

        for (0..m.ready) |li| {
            const i: u32 = @intCast(li);
            try m.encodeLayer(e, k, exk, sc, exsc, st, pair, i, &m.layers[i], false);
        }

        // Final AttnRes + RMSNorm + LM Head
        k.resNorm(e.*, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), .{ .buf = h.res_norm }, .{ .buf = h.res_proj }, .{ .buf = h.norm }, sc.ref("xin"), .{
            .D = H,
            .rows = sc.rows,
            .blocks = (@as(u32, @intCast(m.ready)) - 1) / c.block + 1,
            .flags = kernels.res_delta | kernels.res_prefix,
            .eps = c.eps,
        });

        const v_local = c.vocab / m.tp;
        if (pair) |p| {
            const dst = p.part();
            matRows(k, exk, e.*, sc.ref("xin"), h.lm_head, dst, sc.ref("part"), false, H, v_local, sc.rows, H, v_local);
            const tkt = p.relay(e, @as(usize, sc.rows) * v_local * 2, sc.rows <= 16);
            exk.pairGatherBf16(
                e.*,
                .{ .buf = p.wbuf, .off = tkt.sync_off },
                .{ .buf = p.wbuf, .off = tkt.flag_off },
                .{ .buf = p.wbuf, .off = tkt.send_off },
                .{ .buf = p.wbuf, .off = tkt.recv_off },
                sc.ref("logits"),
                sc.rows,
                v_local,
                c.vocab,
                p.rank,
                if (tkt.spin) tkt.x else 0,
            );
        } else {
            matRows(k, exk, e.*, sc.ref("xin"), h.lm_head, sc.ref("logits"), sc.ref("part"), false, H, c.vocab, sc.rows, H, c.vocab);
        }
        k.greedy(e.*, sc.ref("logits"), sc.ref("tokens"), sc.rows, c.vocab);
    }

    const PreTap = struct { buf: mtl.Buffer, idx: u32, count: u32 };

    pub fn encodeLayer(
        m: *const Model,
        e: *mtl.ComputeEncoder,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        sc: *round.Scratch,
        exsc: *const Exlr8Scratch,
        st: *const State,
        pair: ?PairHooks,
        i: u32,
        w: *const Layer,
        conc: bool,
    ) !void {
        return m.encodeLayerTap(e, k, exk, sc, exsc, st, pair, i, w, conc, null, false, 0, null);
    }

    fn encodeLayerTap(
        m: *const Model,
        e: *mtl.ComputeEncoder,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        sc: *round.Scratch,
        exsc: *const Exlr8Scratch,
        st: *const State,
        pair: ?PairHooks,
        i: u32,
        w: *const Layer,
        conc: bool,
        pre_tap: ?PreTap,
        use_kda_tree: bool,
        max_seg_rows: u32,
        tree: ?TreeOpts,
    ) !void {
        const c = &m.c;
        const H = c.hidden;

        // Pre-attention AttnRes + norm (with optional AttnRes hidden-state tap!)
        if (pre_tap) |pt| {
            encodeResidualTap(exk, c, sc, e.*, i, w, pt.buf, pt.idx, pt.count);
        } else {
            encodeResidual(k, c, sc, e.*, i, w, true);
        }
        if (conc) e.barrier();

        // Attention (KDA or MLA), TP-split by heads
        switch (w.attn) {
            .kda => |*a| {
                const heads_local = c.kda_heads / m.tp;
                const head0 = m.rank * heads_local;
                const W_local = heads_local * c.kda_dim;
                const xin = sc.ref("xin");
                // Wave 1 & 2 (concurrent decode/verify rows<=8): run tiny fa+b first so fb is 100% hidden behind qkvg!
                if (conc) {
                    matRows(k, exk, e.*, xin, a.fa, sc.ref("fa"), sc.ref("part"), false, H, c.kda_dim, sc.rows, H, c.kda_dim);
                    matRows(k, exk, e.*, xin, a.b, sc.ref("braw"), sc.ref("part"), false, H, heads_local, sc.rows, H, heads_local);
                    e.barrier();
                    if (W_local % 16 == 0 and a.q == .q4 and a.k == .q4 and a.v == .q4 and a.g == .q4) {
                        exk.q4Qkvg(e.*, xin, .{ .buf = a.q.q4.q }, .{ .buf = a.q.q4.s }, .{ .buf = a.k.q4.q }, .{ .buf = a.k.q4.s }, .{ .buf = a.v.q4.q }, .{ .buf = a.v.q4.s }, .{ .buf = a.g.q4.q }, .{ .buf = a.g.q4.s }, sc.ref("proj"), sc.ref("g2"), .{ .K = H, .N = W_local, .rows = sc.rows, .x_stride = H, .y_stride = 3 * W_local });
                    } else {
                        for ([_]DenseMat{ a.q, a.k, a.v }, 0..) |mat, j| {
                            matRows(k, exk, e.*, xin, mat, sc.ref("proj").at(j * W_local * 2), sc.ref("part"), false, H, W_local, sc.rows, H, 3 * W_local);
                        }
                        matRows(k, exk, e.*, xin, a.g, sc.ref("g2"), sc.ref("part"), false, H, W_local, sc.rows, H, W_local);
                    }
                    k.rows(e.*, sc.ref("fa"), .{ .buf = a.fb }, sc.ref("f"), sc.ref("part"), false, .{ .K = c.kda_dim, .N = W_local, .rows = sc.rows, .x_stride = c.kda_dim, .y_stride = W_local });
                    e.barrier();
                } else {
                    if (sc.rows < kernels.mma_rows and W_local % 16 == 0 and a.q == .q4 and a.k == .q4 and a.v == .q4 and a.g == .q4) {
                        exk.q4Qkvg(e.*, xin, .{ .buf = a.q.q4.q }, .{ .buf = a.q.q4.s }, .{ .buf = a.k.q4.q }, .{ .buf = a.k.q4.s }, .{ .buf = a.v.q4.q }, .{ .buf = a.v.q4.s }, .{ .buf = a.g.q4.q }, .{ .buf = a.g.q4.s }, sc.ref("proj"), sc.ref("g2"), .{ .K = H, .N = W_local, .rows = sc.rows, .x_stride = H, .y_stride = 3 * W_local });
                    } else {
                        for ([_]DenseMat{ a.q, a.k, a.v }, 0..) |mat, j| {
                            matRows(k, exk, e.*, xin, mat, sc.ref("proj").at(j * W_local * 2), sc.ref("part"), false, H, W_local, sc.rows, H, 3 * W_local);
                        }
                        matRows(k, exk, e.*, xin, a.g, sc.ref("g2"), sc.ref("part"), false, H, W_local, sc.rows, H, W_local);
                    }
                    matRows(k, exk, e.*, xin, a.fa, sc.ref("fa"), sc.ref("part"), false, H, c.kda_dim, sc.rows, H, c.kda_dim);
                    matRows(k, exk, e.*, xin, a.b, sc.ref("braw"), sc.ref("part"), false, H, heads_local, sc.rows, H, heads_local);
                    if (sc.rows >= kernels.mma_rows and c.kda_dim == 128) {
                        exk.bf16K128Mma(e.*, sc.ref("fa"), .{ .buf = a.fb }, sc.ref("f"), .{ .K = c.kda_dim, .N = W_local, .rows = sc.rows, .x_stride = c.kda_dim, .y_stride = W_local });
                    } else {
                        k.rows(e.*, sc.ref("fa"), .{ .buf = a.fb }, sc.ref("f"), sc.ref("part"), false, .{ .K = c.kda_dim, .N = W_local, .rows = sc.rows, .x_stride = c.kda_dim, .y_stride = W_local });
                    }
                }
                const kw = kernels.KdaWeights{
                    .conv_q = a.conv_q.gpuAddress(),
                    .conv_k = a.conv_k.gpuAddress(),
                    .conv_v = a.conv_v.gpuAddress(),
                    .A_log = a.A_log.gpuAddress(),
                    .dt_bias = a.dt_bias.gpuAddress(),
                    .o_norm = a.o_norm.gpuAddress(),
                };
                const kda_args = kernels.KdaArgs{
                    .heads = heads_local,
                    .head0 = head0,
                    .proj_stride = 3 * W_local,
                    .gate_stride = W_local,
                    .out_stride = W_local,
                    .log_rows = st.limits.log_rows,
                    .lower_bound = c.lower_bound,
                    .eps = c.eps,
                };
                if (use_kda_tree) {
                    exk.kdaTree(
                        e.*,
                        sc.ref("proj"),
                        sc.ref("f"),
                        sc.ref("braw"),
                        sc.ref("g2"),
                        sc.ref("y"),
                        sc.ref("kseg"),
                        .{ .buf = exsc.tree_meta },
                        .{ .buf = exsc.tree_qn },
                        .{ .buf = exsc.tree_kn },
                        .{ .buf = exsc.tree_tv },
                        .{ .buf = exsc.tree_ta },
                        .{ .buf = exsc.tree_beta },
                        .{ .buf = exsc.tree_o },
                        .{ .buf = a.o_norm },
                        st.kdaState(i),
                        kw,
                        kda_args,
                        sc.nseg,
                        max_seg_rows,
                    );
                } else {
                    k.kdaRound(e.*, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.nseg, st.kdaState(i), kw, kda_args);
                }
                if (conc) e.barrier();
                if (pair) |p| {
                    matRows(k, exk, e.*, sc.ref("y"), a.o, p.part(), sc.ref("part"), true, W_local, H, sc.rows, W_local, H);
                    if (conc) e.barrier();
                    const tkt = p.relay(e, @as(usize, sc.rows) * H * 4, sc.rows <= 16);
                    const boundary = i % c.block == 0;
                    exk.pairSumResNorm(e.*, .{ .buf = p.wbuf, .off = tkt.sync_off }, .{ .buf = p.wbuf, .off = tkt.flag_off }, .{ .buf = p.wbuf, .off = tkt.send_off }, .{ .buf = p.wbuf, .off = tkt.recv_off }, sc.ref("prefix"), sc.ref("blocks"), .{ .buf = w.mlp_res_norm }, .{ .buf = w.mlp_res_proj }, .{ .buf = w.post_norm }, sc.ref("xin"), .{
                        .D = H,
                        .rows = sc.rows,
                        .blocks = i / c.block + 1,
                        .flags = if (boundary) kernels.res_delta else (kernels.res_delta | kernels.res_prefix),
                        .eps = c.eps,
                        .rank = p.rank,
                        .spin_x = if (tkt.spin) tkt.x else 0,
                    });
                    if (conc and !tkt.spin) e.barrier();
                } else {
                    matRows(k, exk, e.*, sc.ref("y"), a.o, sc.ref("delta"), sc.ref("part"), false, W_local, H, sc.rows, W_local, H);
                    if (conc) e.barrier();
                }
            },
            .mla => |*a| {
                const heads_local = c.mla_heads / m.tp;
                const qw = heads_local * c.qHead();
                const ow = heads_local * c.v_dim;
                const xin = sc.ref("xin");
                const ma = kernels.MlaArgs{
                    .cache = st.mlaCache(i),
                    .slot_keys = st.limits.max_ctx,
                    .heads = heads_local,
                    .head0 = 0, // kvb is already sliced to local heads!
                    .rows = sc.rows,
                    .q_stride = qw,
                    .kv_stride = c.kv_lora + c.rope,
                    .gate_stride = ow,
                    .out_stride = ow,
                    .eps = c.eps,
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.qHead()))),
                };
                const use_dsa = st.limits.dsa_sparse and a.dsa != null;
                var max_pos: u32 = 0;
                if (use_dsa) for (sc.mrows.slice(kernels.MlaRow, sc.rows)) |r| {
                    max_pos = @max(max_pos, r.pos);
                };
                // For tree verify, only enable DSA sparse when tree_base >= topk so every row has >2048 finite ancestor keys.
                const sparse_on = use_dsa and (if (tree) |tr| tr.tree_base >= c.dsa.?.topk else max_pos >= c.dsa.?.topk);

                // Wave 1: qa, kva, g, idx_wk, (idx_wp if sparse) ALL read xin concurrently!
                matRows(k, exk, e.*, xin, a.qa, sc.ref("qa"), sc.ref("part"), false, H, c.q_lora, sc.rows, H, c.q_lora);
                matRows(k, exk, e.*, xin, a.kva, sc.ref("kv"), sc.ref("part"), false, H, c.kv_lora + c.rope, sc.rows, H, c.kv_lora + c.rope);
                matRows(k, exk, e.*, xin, a.g, sc.ref("g2"), sc.ref("part"), false, H, ow, sc.rows, H, ow);
                if (use_dsa) {
                    const idx = a.dsa.?;
                    const dsa = c.dsa.?;
                    matRows(k, exk, e.*, xin, idx.wk, .{ .buf = exsc.idx_k_raw }, sc.ref("part"), true, H, dsa.dim, sc.rows, H, dsa.dim);
                    if (sparse_on) matRows(k, exk, e.*, xin, idx.weights_proj, .{ .buf = exsc.idx_w }, sc.ref("part"), true, H, dsa.heads, sc.rows, H, dsa.heads);
                }
                if (conc) e.barrier();

                // Wave 2: rmsNorm(qa), mlaCache(kv), dsaKey(idx_k_raw) concurrently!
                k.rmsNorm(e.*, sc.ref("qa"), .{ .buf = a.qa_norm }, sc.ref("qan"), sc.rows, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
                k.mlaCache(e.*, sc.ref("kv"), .{ .buf = a.kva_norm }, sc.ref("mrows"), ma);
                var da: ek.DsaIndexArgs = undefined;
                if (use_dsa) {
                    const idx = a.dsa.?;
                    const dsa = c.dsa.?;
                    da = .{
                        .idx_cache = st.mlaIdxCache(i),
                        .rows = sc.rows,
                        .slot_keys = st.limits.max_ctx,
                        .score_stride = exsc.score_stride,
                        .eps = c.eps,
                        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dsa.dim))),
                        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dsa.heads))),
                    };
                    exk.dsaKey(e.*, .{ .buf = exsc.idx_k_raw }, .{ .buf = idx.k_norm_w }, .{ .buf = idx.k_norm_b }, sc.ref("mrows"), da);
                }
                if (conc) e.barrier();

                // Wave 3: qb (+ idx_wqb if sparse)
                matRows(k, exk, e.*, sc.ref("qan"), a.qb, sc.ref("q"), sc.ref("part"), false, c.q_lora, qw, sc.rows, c.q_lora, qw);
                if (sparse_on) {
                    const idx = a.dsa.?;
                    const dsa = c.dsa.?;
                    matRows(k, exk, e.*, sc.ref("qan"), idx.wq_b, .{ .buf = exsc.idx_q }, sc.ref("part"), true, c.q_lora, dsa.heads * dsa.dim, sc.rows, c.q_lora, dsa.heads * dsa.dim);
                }
                if (conc) e.barrier();

                // Wave 4: mlaQlat (+ dsaScores if sparse)
                if (sc.rows <= 8) {
                    exk.mlaQlatR1(e.*, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
                } else {
                    k.mlaQlat(e.*, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
                }
                if (sparse_on) {
                    if (tree) |tr| {
                        exk.dsaScoresTree(e.*, .{ .buf = exsc.idx_q }, .{ .buf = exsc.idx_w }, sc.ref("mrows"), .{ .buf = exsc.idx_scores }, .{ .buf = exsc.tree_mask }, tr.tree_base, max_pos + 1, da);
                    } else {
                        exk.dsaScores(e.*, .{ .buf = exsc.idx_q }, .{ .buf = exsc.idx_w }, sc.ref("mrows"), .{ .buf = exsc.idx_scores }, max_pos + 1, da);
                    }
                    if (conc) e.barrier();
                    exk.dsaTopk(e.*, .{ .buf = exsc.idx_scores }, sc.ref("mrows"), .{ .buf = exsc.idx_list }, .{ .buf = exsc.idx_nkeys }, da);
                    if (conc) e.barrier();
                    exk.mlaAttendSparse(e.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), .{ .buf = exsc.idx_list }, .{ .buf = exsc.idx_nkeys }, sc.ref("partial"), ma);
                    if (conc) e.barrier();
                    exk.mlaMergeSparse(e.*, sc.ref("partial"), .{ .buf = exsc.idx_nkeys }, sc.ref("olat"), ma);
                } else {
                    if (conc) e.barrier();
                    if (tree) |tr| {
                        exk.mlaAttendTree(e.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("partial"), .{ .buf = exsc.tree_mask }, tr.tree_base, ma);
                    } else {
                        k.mlaAttend(e.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("partial"), ma);
                    }
                    if (conc) e.barrier();
                    k.mlaMerge(e.*, sc.ref("partial"), sc.ref("mrows"), sc.ref("olat"), ma);
                }
                if (conc) e.barrier();

                if (sc.rows <= 8) {
                    exk.mlaUvR1(e.*, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
                } else {
                    k.mlaUv(e.*, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
                }
                if (conc) e.barrier();
                if (pair) |p| {
                    matRows(k, exk, e.*, sc.ref("y"), a.o, p.part(), sc.ref("part"), true, ow, H, sc.rows, ow, H);
                    if (conc) e.barrier();
                    const tkt = p.relay(e, @as(usize, sc.rows) * H * 4, sc.rows <= 16);
                    const boundary = i % c.block == 0;
                    exk.pairSumResNorm(e.*, .{ .buf = p.wbuf, .off = tkt.sync_off }, .{ .buf = p.wbuf, .off = tkt.flag_off }, .{ .buf = p.wbuf, .off = tkt.send_off }, .{ .buf = p.wbuf, .off = tkt.recv_off }, sc.ref("prefix"), sc.ref("blocks"), .{ .buf = w.mlp_res_norm }, .{ .buf = w.mlp_res_proj }, .{ .buf = w.post_norm }, sc.ref("xin"), .{
                        .D = H,
                        .rows = sc.rows,
                        .blocks = i / c.block + 1,
                        .flags = if (boundary) kernels.res_delta else (kernels.res_delta | kernels.res_prefix),
                        .eps = c.eps,
                        .rank = p.rank,
                        .spin_x = if (tkt.spin) tkt.x else 0,
                    });
                    if (conc and !tkt.spin) e.barrier();
                } else {
                    matRows(k, exk, e.*, sc.ref("y"), a.o, sc.ref("delta"), sc.ref("part"), false, ow, H, sc.rows, ow, H);
                    if (conc) e.barrier();
                }
            },
        }

        // Pre-MLP AttnRes + norm (already fused into pairSumResNorm when pair != null!)
        if (pair == null) {
            encodeResidual(k, c, sc, e.*, i, w, false);
            if (conc) e.barrier();
        }

        // MLP (Dense Layer 0 or EXLR8 MoE Layer 1..92)
        switch (w.mlp) {
            .dense => |*d| {
                const inter_local = c.dense_inter / m.tp;
                matGlu(k, exk, e.*, sc.ref("xin"), d.gate, d.up, sc.ref("dact"), sc.ref("part"), H, inter_local, sc.rows, c.situ_beta, c.situ_linear);
                if (conc) e.barrier();
                if (pair) |p| {
                    matRows(k, exk, e.*, sc.ref("dact"), d.down, p.part(), sc.ref("part"), true, inter_local, H, sc.rows, inter_local, H);
                    if (conc) e.barrier();
                    const tkt = p.relay(e, @as(usize, sc.rows) * H * 4, sc.rows <= 16);
                    exk.pairSumBf16(e.*, .{ .buf = p.wbuf, .off = tkt.sync_off }, .{ .buf = p.wbuf, .off = tkt.flag_off }, .{ .buf = p.wbuf, .off = tkt.send_off }, .{ .buf = p.wbuf, .off = tkt.recv_off }, sc.ref("delta"), sc.rows, H, H, p.rank, if (tkt.spin) tkt.x else 0);
                    if (conc and !tkt.spin) e.barrier();
                } else {
                    matRows(k, exk, e.*, sc.ref("dact"), d.down, sc.ref("delta"), sc.ref("part"), false, inter_local, H, sc.rows, inter_local, H);
                    if (conc) e.barrier();
                }
            },
            .moe => |*mo| {
                const xin = sc.ref("xin");
                const L = c.latent;
                const pairs = sc.rows * c.topk;
                const max_slots = @min(c.experts, pairs);
                const many = sc.rows > 1;
                const rargs: ek.Exlr8RoutedArgs = .{
                    .H = L,
                    .I_total = c.moe_inter,
                    .owned_halves = m.slice.owned(),
                    .half_offset = m.slice.half_lo,
                    .topk = c.topk,
                    .rows = sc.rows,
                    .beta = c.situ_beta,
                    .lin = c.situ_linear,
                };
                const part_r: Ref = .{ .buf = exsc.part, .off = 0 };
                const part_sh: Ref = .{ .buf = exsc.part, .off = 8 << 20 };

                if (conc) {
                    // Concurrent decode/verify (rows <= 8): fully overlap router + routed_down + routed + shared K2!
                    const pkt_stride = if (pair != null) L + H else H;
                    const sargs: ek.Exlr8SharedArgs = .{ .H = H, .I = c.shared_inter, .rows = sc.rows, .y_stride = pkt_stride, .beta = c.situ_beta, .lin = c.situ_linear };
                    const sh_dst = if (pair) |p| p.part().at(L * 4) else sc.ref("sh");
                    const sh_f32 = pair != null;

                    // Wave 1: router + routed_down_proj + shared preRotH (all read xin!)
                    matRows(k, exk, e.*, xin, mo.router, sc.ref("rlogits"), sc.ref("part"), true, H, c.experts, sc.rows, H, c.experts);
                    matRows(k, exk, e.*, xin, mo.down, sc.ref("lat"), sc.ref("part"), false, H, L, sc.rows, H, L);
                    if (m.runs_shared) exk.preRotH(e.*, xin, mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), sc.rows, H, H);
                    e.barrier();

                    if (!many) {
                        // Wave 2 (rows==1): routerPlanR1 + routed preRotH (half2) + sharedGuPart!
                        exk.routerPlanR1(e.*, sc.ref("rlogits"), .{ .buf = mo.bias }, sc.ref("tids"), sc.ref("tw"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), .{ .experts = c.experts, .topk = c.topk });
                        exk.preRotH(e.*, sc.ref("lat"), mo.signs_in, .{ .buf = exsc.x_rot_lat }, exsc.xSumLat(), 1, L, L);
                        if (m.runs_shared) exk.sharedGuPart(e.*, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_up_su, part_sh, sargs);
                        e.barrier();

                        // Wave 3: routedGuPart + sharedGuEpi!
                        exk.routedGuPart(e.*, .{ .buf = exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.up_su, sc.ref("slots"), sc.ref("nslots"), part_r, max_slots, rargs);
                        if (m.runs_shared) exk.sharedGuEpi(e.*, part_sh, mo.sh_gate_su, mo.sh_up_su, mo.sh_gate_svh, mo.sh_up_svh, mo.sh_down_suh, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs);
                        e.barrier();

                        // Wave 4: routedGuEpi + sharedDownPart!
                        exk.routedGuEpi(e.*, part_r, mo.gate_su, mo.up_su, mo.gate_svh, mo.up_svh, mo.down_suh, sc.ref("slots"), sc.ref("nslots"), exsc.xSumLat(), .{ .buf = exsc.act_rot }, exsc.actSum(), max_slots, rargs);
                        if (m.runs_shared) exk.sharedDownPart(e.*, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, part_sh, sargs);
                        e.barrier();

                        // Wave 5: routedDown + sharedDownEpi!
                        exk.routedDown(e.*, .{ .buf = exsc.act_rot }, mo.down_t, sc.ref("slots"), sc.ref("nslots"), .{ .buf = exsc.z_out }, false, max_slots, rargs);
                        if (m.runs_shared) exk.sharedDownEpi(e.*, part_sh, mo.sh_down_sv, mo.sh_signs_out, exsc.shActSum(), sh_dst, sh_f32, sargs);
                        e.barrier();
                    } else {
                        // Wave 2a (rows=2..8): parallel routeTopkFast + routed preRotH (int16) + sharedGuVerifyPart!
                        exk.routeTopkFast(e.*, sc.ref("rlogits"), .{ .buf = mo.bias }, sc.ref("tids"), sc.ref("tw"), sc.rows, .{ .experts = c.experts, .topk = c.topk });
                        exk.preRotH(e.*, sc.ref("lat"), mo.signs_in, .{ .buf = exsc.x_rot_lat }, exsc.xSumLat(), sc.rows, L, L);
                        if (m.runs_shared) exk.sharedGuVerifyPart(e.*, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_up_su, part_sh, sargs);
                        e.barrier();

                        // Wave 2b: fast O(pairs) planFast + sharedGuVerifyEpi!
                        exk.planFast(e.*, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), c.experts, c.topk, sc.rows);
                        if (m.runs_shared) exk.sharedGuVerifyEpi(e.*, part_sh, mo.sh_gate_su, mo.sh_up_su, mo.sh_gate_svh, mo.sh_up_svh, mo.sh_down_suh, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs);
                        e.barrier();

                        // Wave 3: routedGuVerifyPart + sharedDownVerifyPart!
                        exk.routedGuVerifyPart(e.*, .{ .buf = exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.up_su, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), part_r, max_slots, rargs);
                        if (m.runs_shared) exk.sharedDownVerifyPart(e.*, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, part_sh, sargs);
                        e.barrier();

                        // Wave 4: routedGuVerifyEpi + sharedDownVerifyEpi!
                        exk.routedGuVerifyEpi(e.*, part_r, mo.gate_su, mo.up_su, mo.gate_svh, mo.up_svh, mo.down_suh, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), exsc.xSumLat(), .{ .buf = exsc.act_rot }, exsc.actSum(), max_slots, rargs);
                        if (m.runs_shared) exk.sharedDownVerifyEpi(e.*, part_sh, mo.sh_down_sv, mo.sh_signs_out, exsc.shActSum(), sh_dst, sh_f32, sargs);
                        e.barrier();

                        // Wave 5: routedDownVerify!
                        exk.routedDownVerify(e.*, .{ .buf = exsc.act_rot }, mo.down_t, sc.ref("slots"), sc.ref("nslots"), .{ .buf = exsc.z_out }, max_slots, rargs);
                        e.barrier();
                    }

                    if (pair) |p| {
                        const dst = p.part();
                        exk.routedCombine(e.*, .{ .buf = exsc.z_out }, sc.ref("where"), sc.ref("tids"), sc.ref("tw"), mo.down_sv, mo.signs_out, exsc.actSum(), dst, true, sc.rows, L, c.topk, pkt_stride, m.slice.owned());
                        e.barrier();
                        const tkt = p.relay(e, @as(usize, sc.rows) * pkt_stride * 4, true);
                        exk.pairMoeExchange(e.*, .{ .buf = p.wbuf, .off = tkt.sync_off }, .{ .buf = p.wbuf, .off = tkt.flag_off }, .{ .buf = p.wbuf, .off = tkt.send_off }, .{ .buf = p.wbuf, .off = tkt.recv_off }, .{ .buf = mo.norm }, sc.ref("ynorm"), sc.ref("sh"), sc.rows, L, H, p.rank, if (tkt.spin) tkt.x else 0, c.eps);
                        if (!tkt.spin) e.barrier();
                    } else {
                        exk.routedCombine(e.*, .{ .buf = exsc.z_out }, sc.ref("where"), sc.ref("tids"), sc.ref("tw"), mo.down_sv, mo.signs_out, exsc.actSum(), sc.ref("ysum"), false, sc.rows, L, c.topk, L, m.slice.owned());
                        e.barrier();
                        k.rmsNorm(e.*, sc.ref("ysum"), .{ .buf = mo.norm }, sc.ref("ynorm"), sc.rows, .{ .D = L, .x_stride = L, .y_stride = L, .eps = c.eps });
                        e.barrier();
                    }
                    if (mo.up == .q4) {
                        exk.q4RowsAdd(e.*, sc.ref("ynorm"), .{ .buf = mo.up.q4.q }, .{ .buf = mo.up.q4.s }, sc.ref("sh"), sc.ref("delta"), .{ .K = L, .N = H, .rows = sc.rows, .x_stride = L, .y_stride = H });
                    } else {
                        matRows(k, exk, e.*, sc.ref("ynorm"), mo.up, sc.ref("up"), sc.ref("part"), false, L, H, sc.rows, L, H);
                        e.barrier();
                        k.add(e.*, sc.ref("up"), sc.ref("sh"), sc.ref("delta"), sc.rows * H);
                    }
                    e.barrier();
                } else {
                    // Serial path for multi-row prefill / draft verify (rows > 8)
                    matRows(k, exk, e.*, xin, mo.router, sc.ref("rlogits"), sc.ref("part"), true, H, c.experts, sc.rows, H, c.experts);
                    exk.routeTopkFast(e.*, sc.ref("rlogits"), .{ .buf = mo.bias }, sc.ref("tids"), sc.ref("tw"), sc.rows, .{ .experts = c.experts, .topk = c.topk });
                    k.plan(e.*, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), .{
                        .pairs = pairs,
                        .experts = c.experts,
                        .first = 0,
                        .last = c.experts,
                    });
                    matRows(k, exk, e.*, xin, mo.down, sc.ref("lat"), sc.ref("part"), false, H, L, sc.rows, H, L);
                    if (!many) {
                        exk.preRotH(e.*, sc.ref("lat"), mo.signs_in, .{ .buf = exsc.x_rot_lat }, exsc.xSumLat(), sc.rows, L, L);
                    } else {
                        exk.preRot(e.*, sc.ref("lat"), mo.signs_in, .{ .buf = exsc.x_rot_lat }, exsc.xSumLat(), sc.rows, L, L);
                    }
                    exk.routedGu(e.*, .{ .buf = exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.gate_svh, mo.up_su, mo.up_svh, mo.down_suh, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), part_r, exsc.xSumLat(), .{ .buf = exsc.act_rot }, exsc.actSum(), many, max_slots, rargs);
                    exk.routedDown(e.*, .{ .buf = exsc.act_rot }, mo.down_t, sc.ref("slots"), sc.ref("nslots"), .{ .buf = exsc.z_out }, many, max_slots, rargs);

                    if (pair) |p| {
                        const pkt_stride = L + H;
                        const dst = p.part();
                        exk.routedCombine(e.*, .{ .buf = exsc.z_out }, sc.ref("where"), sc.ref("tids"), sc.ref("tw"), mo.down_sv, mo.signs_out, exsc.actSum(), dst, true, sc.rows, L, c.topk, pkt_stride, m.slice.owned());
                        if (m.runs_shared) {
                            const sargs: ek.Exlr8SharedArgs = .{ .H = H, .I = c.shared_inter, .rows = sc.rows, .y_stride = pkt_stride, .beta = c.situ_beta, .lin = c.situ_linear };
                            if (!many) {
                                exk.preRotH(e.*, xin, mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), sc.rows, H, H);
                            } else {
                                exk.preRot(e.*, xin, mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), sc.rows, H, H);
                            }
                            exk.sharedGu(e.*, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, part_sh, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs);
                            exk.sharedDown(e.*, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, part_sh, exsc.shActSum(), dst.at(L * 4), true, sargs);
                        }
                        const tkt = p.relay(e, @as(usize, sc.rows) * pkt_stride * 4, sc.rows <= 16);
                        exk.pairMoeExchange(e.*, .{ .buf = p.wbuf, .off = tkt.sync_off }, .{ .buf = p.wbuf, .off = tkt.flag_off }, .{ .buf = p.wbuf, .off = tkt.send_off }, .{ .buf = p.wbuf, .off = tkt.recv_off }, .{ .buf = mo.norm }, sc.ref("ynorm"), sc.ref("sh"), sc.rows, L, H, p.rank, if (tkt.spin) tkt.x else 0, c.eps);
                    } else {
                        exk.routedCombine(e.*, .{ .buf = exsc.z_out }, sc.ref("where"), sc.ref("tids"), sc.ref("tw"), mo.down_sv, mo.signs_out, exsc.actSum(), sc.ref("ysum"), false, sc.rows, L, c.topk, L, m.slice.owned());
                        if (m.runs_shared) {
                            const sargs: ek.Exlr8SharedArgs = .{ .H = H, .I = c.shared_inter, .rows = sc.rows, .y_stride = H, .beta = c.situ_beta, .lin = c.situ_linear };
                            if (!many) {
                                exk.preRotH(e.*, xin, mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), sc.rows, H, H);
                            } else {
                                exk.preRot(e.*, xin, mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), sc.rows, H, H);
                            }
                            exk.sharedGu(e.*, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, part_sh, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs);
                            exk.sharedDown(e.*, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, part_sh, exsc.shActSum(), sc.ref("sh"), false, sargs);
                        }
                        k.rmsNorm(e.*, sc.ref("ysum"), .{ .buf = mo.norm }, sc.ref("ynorm"), sc.rows, .{ .D = L, .x_stride = L, .y_stride = L, .eps = c.eps });
                    }
                    if (sc.rows < kernels.mma_rows and mo.up == .q4) {
                        exk.q4RowsAdd(e.*, sc.ref("ynorm"), .{ .buf = mo.up.q4.q }, .{ .buf = mo.up.q4.s }, sc.ref("sh"), sc.ref("delta"), .{ .K = L, .N = H, .rows = sc.rows, .x_stride = L, .y_stride = H });
                    } else {
                        matRows(k, exk, e.*, sc.ref("ynorm"), mo.up, sc.ref("up"), sc.ref("part"), false, L, H, sc.rows, L, H);
                        k.add(e.*, sc.ref("up"), sc.ref("sh"), sc.ref("delta"), sc.rows * H);
                    }
                }
            },
        }
    }
};

fn encodeResidual(k: *const kernels.Kernels, c: *const Config, sc: *round.Scratch, e: mtl.ComputeEncoder, i: u32, w: *const Layer, pre: bool) void {
    const boundary = i % c.block == 0;
    var flags: u32 = kernels.res_delta | kernels.res_prefix;
    if (pre and i == 0) flags = kernels.res_prefix;
    if (pre and boundary) flags |= kernels.res_append;
    if (!pre and boundary) flags = kernels.res_delta;
    const blocks = if (pre) c.blocksBefore(i) else i / c.block + 1;
    const nw = if (pre) w.sa_res_norm else w.mlp_res_norm;
    const pw = if (pre) w.sa_res_proj else w.mlp_res_proj;
    const out_w = if (pre) w.in_norm else w.post_norm;
    k.resNorm(e, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), .{ .buf = nw }, .{ .buf = pw }, .{ .buf = out_w }, sc.ref("xin"), .{
        .D = c.hidden,
        .rows = sc.rows,
        .blocks = blocks,
        .flags = flags,
        .eps = c.eps,
    });
}

fn encodeResidualTap(exk: *const ek.Exlr8Kernels, c: *const Config, sc: *round.Scratch, e: mtl.ComputeEncoder, i: u32, w: *const Layer, tap_buf: mtl.Buffer, tap_idx: u32, num_taps: u32) void {
    const boundary = i % c.block == 0;
    var flags: u32 = kernels.res_delta | kernels.res_prefix;
    if (i == 0) flags = kernels.res_prefix;
    if (boundary) flags |= kernels.res_append;
    exk.resNormTap(e, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), .{ .buf = w.sa_res_norm }, .{ .buf = w.sa_res_proj }, .{ .buf = w.in_norm }, sc.ref("xin"), .{ .buf = tap_buf }, .{
        .D = c.hidden,
        .rows = sc.rows,
        .blocks = c.blocksBefore(i),
        .flags = flags,
        .eps = c.eps,
    }, tap_idx, num_taps);
}

fn matRows(k: *const kernels.Kernels, exk: *const ek.Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseMat, y: Ref, part: Ref, f32_out: bool, K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32) void {
    switch (w) {
        .bf16 => |b| k.rows(e, x, .{ .buf = b }, y, part, f32_out, .{ .K = K, .N = N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride }),
        .q8 => |q| exk.q8Rows(k, e, x, .{ .buf = q.q }, .{ .buf = q.s }, y, part, f32_out, .{ .K = K, .N = N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride }),
        .q4 => |q| exk.q4Rows(k, e, x, .{ .buf = q.q }, .{ .buf = q.s }, y, part, f32_out, .{ .K = K, .N = N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride }),
    }
}

fn matGlu(k: *const kernels.Kernels, exk: *const ek.Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, g: DenseMat, u: DenseMat, y: Ref, part: Ref, K: u32, N: u32, rows: u32, beta: f32, lin: f32) void {
    switch (g) {
        .bf16 => |gb| k.glu(e, x, .{ .buf = gb }, .{ .buf = u.bf16 }, y, part, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N, .beta = beta, .lin = lin }),
        .q8 => |gq| exk.q8Glu(k, e, x, .{ .buf = gq.q }, .{ .buf = gq.s }, .{ .buf = u.q8.q }, .{ .buf = u.q8.s }, y, part, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N, .beta = beta, .lin = lin }),
        .q4 => |gq| exk.q4Glu(k, e, x, .{ .buf = gq.q }, .{ .buf = gq.s }, .{ .buf = u.q4.q }, .{ .buf = u.q4.s }, y, part, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N, .beta = beta, .lin = lin }),
    }
}

fn copyWhole(device: mtl.Device, map: *const DenseBufSt, name: []const u8) !mtl.Buffer {
    const en = try map.getEntry(name);
    const buf = try device.buffer(en.bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    @memcpy(buf.slice(u8, en.bytes), map.bytes[en.offset..][0..en.bytes]);
    return buf;
}

fn copyTensor(device: mtl.Device, map: *const DenseBufSt, name: []const u8, sub_off: usize, sub_len: usize) !mtl.Buffer {
    const en = try map.getEntry(name);
    if (sub_off + sub_len > en.bytes) return error.BadTensorSlice;
    const buf = try device.buffer(sub_len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    @memcpy(buf.slice(u8, sub_len), map.bytes[en.offset + sub_off ..][0..sub_len]);
    return buf;
}

fn loadBf16Interleaved(device: mtl.Device, enc: mtl.ComputeEncoder, k: *const kernels.Kernels, map: *const DenseBufSt, name: []const u8, N: u32, K: u32, row0: u32, col0: u32, src_stride: u32) !mtl.Buffer {
    const en = try map.getEntry(name);
    const dst = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    if (col0 == 0 and src_stride == K) {
        const src: Ref = .{ .buf = map.buf, .off = en.offset + @as(usize, row0) * src_stride * 2 };
        k.interleaved(enc, src, .{ .buf = dst }, N, K);
    } else {
        // Row-sliced submatrix copy + interleave on CPU for BF16 row-split projections
        const dst_u8 = dst.slice(u8, @as(usize, N) * K * 2);
        const blocks: usize = K / 8;
        const per_slice: usize = blocks / 8;
        for (0..N) |n| {
            const src_row = map.bytes[en.offset + (@as(usize, row0 + @as(u32, @intCast(n))) * src_stride + col0) * 2 ..];
            for (0..blocks) |b| {
                const t = b / 8;
                const s = b % 8;
                const from = s * per_slice + t;
                @memcpy(dst_u8[(n * blocks + b) * 16 ..][0..16], src_row[from * 16 ..][0..16]);
            }
        }
    }
    return dst;
}

const MatMode = enum { bf16, q8, q4 };

fn loadMat(device: mtl.Device, enc: mtl.ComputeEncoder, k: *const kernels.Kernels, exk: *const ek.Exlr8Kernels, map: *const DenseBufSt, name: []const u8, N: u32, K: u32, row0: u32, col0: u32, src_stride: u32, mode: MatMode) !DenseMat {
    if (mode == .bf16 or K % 256 != 0) {
        return .{ .bf16 = try loadBf16Interleaved(device, enc, k, map, name, N, K, row0, col0, src_stride) };
    }
    const en = try map.getEntry(name);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const src: Ref = .{ .buf = map.buf, .off = en.offset + @as(usize, row0) * src_stride * 2 };
    if (mode == .q4 and K % 512 == 0) {
        const wq = try device.buffer(@as(usize, N) * (K / 2), opts);
        errdefer wq.deinit();
        const ws = try device.buffer(@as(usize, N) * (K / 64) * 4, opts);
        errdefer ws.deinit();
        exk.q4Quantize(enc, src, .{ .buf = wq }, .{ .buf = ws }, .{
            .K = K,
            .N = N,
            .src_stride = src_stride,
            .src_col0 = col0,
        });
        return .{ .q4 = .{ .q = wq, .s = ws } };
    }
    const wq = try device.buffer(@as(usize, N) * K, opts);
    errdefer wq.deinit();
    const ws = try device.buffer(@as(usize, N) * (K / 32) * 2, opts);
    errdefer ws.deinit();
    exk.q8Quantize(enc, src, .{ .buf = wq }, .{ .buf = ws }, .{
        .K = K,
        .N = N,
        .src_stride = src_stride,
        .src_col0 = col0,
    });
    return .{ .q8 = .{ .q = wq, .s = ws } };
}
