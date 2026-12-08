//! Native Metal DSpark drafter for Kimi-K3.1-Pro (Inferact/Kimi-K3.1-Pro-DSpark).
//! Runs 100% locally on Rank 0 (Mac A) with zero TB5 RDMA syncs:
//! - Target layers [76, 80, 84, 88, 92] tapped as bf16(prefix + delta) into row-major [rows, 5*H]
//! - Context absorption: fc (Q8) -> hidden_norm -> 5x (k_proj, v_proj, k_norm + NeoX RoPE -> 2048 ring)
//! - Block proposal (depth <= 7): [embed(anchor), embed(mask) x (depth-1)] -> 5 Qwen3 GQA sliding-window
//!   layers (Q4-g64 or Q8) -> final norm -> local full-vocab Q4 lm_head -> GPU top-128 -> exact BF16
//!   Markov transition head + acceptance confidence head.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("kernels.zig");
const ek = @import("exlr8_kernels.zig");
const exm = @import("exlr8_model.zig");
const Ref = kernels.Ref;
const DenseMat = exm.DenseMat;
const StEntry = exm.StEntry;

const F_NOCACHE: c_int = 48;

pub const max_taps: usize = 8;
pub const max_layers: usize = 8;
pub const max_block: u32 = 16;
pub const topk_blocks: u32 = 64;
pub const topk_per_blk: u32 = 16;
pub const topk_cands: u32 = 128;

pub const DsparkConfig = struct {
    tap_layers: [max_taps]u32 = .{ 76, 80, 84, 88, 92, 0, 0, 0 },
    num_taps: u32 = 5,
    block_size: u32 = 7,
    mask_token_id: u32 = 163839,
    sample_from_anchor: bool = true,
    sliding_window: u32 = 2048,
    is_causal: bool = true,
    num_layers: u32 = 5,
    hidden: u32 = 7168,
    inter: u32 = 14336,
    n_q_heads: u32 = 96,
    n_kv_heads: u32 = 16,
    head_dim: u32 = 64,
    vocab: u32 = 163840,
    markov_rank: u32 = 512,
    eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    enable_confidence_head: bool = true,
    confidence_head_with_markov: bool = true,

    pub fn taps(c: *const DsparkConfig) []const u32 {
        return c.tap_layers[0..c.num_taps];
    }

    pub fn qDim(c: *const DsparkConfig) u32 {
        return c.n_q_heads * c.head_dim;
    }

    pub fn kvDim(c: *const DsparkConfig) u32 {
        return c.n_kv_heads * c.head_dim;
    }

    pub fn parse(gpa: std.mem.Allocator, json: []const u8) !DsparkConfig {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDsparkConfig;
        const root = parsed.value.object;
        var c = DsparkConfig{};

        if (root.get("aux_hidden_state_layer_ids")) |v| {
            if (v == .array and v.array.items.len > 0 and v.array.items.len <= max_taps) {
                c.num_taps = @intCast(v.array.items.len);
                for (v.array.items, 0..) |item, i| c.tap_layers[i] = @intCast(item.integer);
            }
        }
        if (root.get("block_size")) |v| if (v == .integer) {
            c.block_size = @intCast(v.integer);
        };
        if (root.get("mask_token_id")) |v| if (v == .integer) {
            c.mask_token_id = @intCast(v.integer);
        };
        if (root.get("sample_from_anchor")) |v| if (v == .bool) {
            c.sample_from_anchor = v.bool;
        };
        if (root.get("sliding_window_non_causal")) |v| if (v == .bool) {
            c.is_causal = !v.bool;
        };
        if (root.get("markov_rank")) |v| if (v == .integer) {
            c.markov_rank = @intCast(v.integer);
        };
        if (root.get("enable_confidence_head")) |v| if (v == .bool) {
            c.enable_confidence_head = v.bool;
        };
        if (root.get("confidence_head_with_markov")) |v| if (v == .bool) {
            c.confidence_head_with_markov = v.bool;
        };

        const tc_val = root.get("transformer_layer_config") orelse parsed.value;
        if (tc_val == .object) {
            const tc = tc_val.object;
            if (tc.get("num_hidden_layers")) |v| if (v == .integer) {
                c.num_layers = @intCast(v.integer);
            };
            if (tc.get("hidden_size")) |v| if (v == .integer) {
                c.hidden = @intCast(v.integer);
            };
            if (tc.get("intermediate_size")) |v| if (v == .integer) {
                c.inter = @intCast(v.integer);
            };
            if (tc.get("num_attention_heads")) |v| if (v == .integer) {
                c.n_q_heads = @intCast(v.integer);
            };
            if (tc.get("num_key_value_heads")) |v| if (v == .integer) {
                c.n_kv_heads = @intCast(v.integer);
            };
            if (tc.get("head_dim")) |v| if (v == .integer) {
                c.head_dim = @intCast(v.integer);
            };
            if (tc.get("vocab_size")) |v| if (v == .integer) {
                c.vocab = @intCast(v.integer);
            };
            if (tc.get("sliding_window")) |v| if (v == .integer) {
                c.sliding_window = @intCast(v.integer);
            };
            if (tc.get("rms_norm_eps")) |v| {
                c.eps = switch (v) {
                    .float => |f| @floatCast(f),
                    .integer => |i| @floatFromInt(i),
                    else => c.eps,
                };
            }
            if (tc.get("rope_parameters")) |rp| if (rp == .object) {
                if (rp.object.get("rope_theta")) |v| {
                    c.rope_theta = switch (v) {
                        .float => |f| @floatCast(f),
                        .integer => |i| @floatFromInt(i),
                        else => c.rope_theta,
                    };
                }
            };
        }
        if (c.num_layers == 0 or c.num_layers > max_layers) return error.BadDsparkConfig;
        if (c.block_size == 0 or c.block_size > max_block) return error.BadDsparkConfig;
        if (c.head_dim != 64) return error.BadDsparkConfig;
        if (!std.math.isPowerOfTwo(c.sliding_window)) return error.BadDsparkConfig;
        return c;
    }
};

const DsparkNormArgs = extern struct {
    D: u32,
    rows: u32,
    add_res: u32,
    eps: f32,
};

const DsparkRopeArgs = extern struct {
    rows: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_mask: u32,
    eps: f32,
    rope_theta: f32,
};

const DsparkAttendArgs = extern struct {
    rows: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    anchor_pos: u32,
    ctx_valid: u32,
    window: u32,
    ring_mask: u32,
    is_causal: u32,
    scale: f32,
};

const DsparkTopkArgs = extern struct {
    vocab: u32,
    rows: u32,
    blocks: u32,
    per_blk: u32,
    out_k: u32,
};

pub const Pipelines = struct {
    tap_add: mtl.Pipeline,
    res_norm: mtl.Pipeline,
    silu_mul: mtl.Pipeline,
    ctx_kv_commit: mtl.Pipeline,
    qk_rope: mtl.Pipeline,
    attend: mtl.Pipeline,
    topk_stage1: mtl.Pipeline,
    topk_stage2: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p: Pipelines = undefined;
        p.tap_add = try mtl.Pipeline.init(device, lib, "k3_dspark_tap_add", false);
        errdefer p.tap_add.deinit();
        p.res_norm = try mtl.Pipeline.init(device, lib, "k3_dspark_res_norm", false);
        errdefer p.res_norm.deinit();
        p.silu_mul = try mtl.Pipeline.init(device, lib, "k3_dspark_silu_mul", false);
        errdefer p.silu_mul.deinit();
        p.ctx_kv_commit = try mtl.Pipeline.init(device, lib, "k3_dspark_ctx_kv_commit", false);
        errdefer p.ctx_kv_commit.deinit();
        p.qk_rope = try mtl.Pipeline.init(device, lib, "k3_dspark_qk_rope", false);
        errdefer p.qk_rope.deinit();
        p.attend = try mtl.Pipeline.init(device, lib, "k3_dspark_attend", false);
        errdefer p.attend.deinit();
        p.topk_stage1 = try mtl.Pipeline.init(device, lib, "k3_dspark_topk_stage1", false);
        errdefer p.topk_stage1.deinit();
        p.topk_stage2 = try mtl.Pipeline.init(device, lib, "k3_dspark_topk_stage2", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.tap_add.deinit();
        p.res_norm.deinit();
        p.silu_mul.deinit();
        p.ctx_kv_commit.deinit();
        p.qk_rope.deinit();
        p.attend.deinit();
        p.topk_stage1.deinit();
        p.topk_stage2.deinit();
    }
};

const LayerWeights = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    q_proj: DenseMat,
    k_proj: DenseMat,
    v_proj: DenseMat,
    o_proj: DenseMat,
    gate_proj: DenseMat,
    up_proj: DenseMat,
    down_proj: DenseMat,

    fn deinit(l: LayerWeights) void {
        inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm }) |b| b.deinit();
        inline for (.{ l.q_proj, l.k_proj, l.v_proj, l.o_proj, l.gate_proj, l.up_proj, l.down_proj }) |m| m.deinit();
    }

    fn appendBuffers(l: LayerWeights, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm }) |b| try out.append(gpa, b);
        inline for (.{ l.q_proj, l.k_proj, l.v_proj, l.o_proj, l.gate_proj, l.up_proj, l.down_proj }) |m| try m.appendBuffers(out, gpa);
    }

    fn bytes(l: LayerWeights) usize {
        var total: usize = 0;
        inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm }) |b| total += b.length();
        inline for (.{ l.q_proj, l.k_proj, l.v_proj, l.o_proj, l.gate_proj, l.up_proj, l.down_proj }) |m| total += m.bytes();
        return total;
    }
};

const SlotRing = struct {
    k_ring: [max_layers]?mtl.Buffer = @splat(null),
    v_ring: [max_layers]?mtl.Buffer = @splat(null),
    ctx_end: u32 = 0,
    ctx_valid: u32 = 0,
    held: [max_block]u32 = @splat(0),
    conf: [max_block]f32 = @splat(0),
    held_len: u32 = 0,
    tree_tokens: [16]u32 = @splat(0),
    tree_parents: [16]i32 = @splat(-1),
    tree_reach: [16]f32 = @splat(0),
    tree_len: u32 = 0,

    fn init(device: mtl.Device, c: *const DsparkConfig) !SlotRing {
        var r = SlotRing{};
        errdefer r.deinit();
        const bytes = @as(usize, c.sliding_window) * c.kvDim() * 2;
        const opts = mtl.ResourceOptions.shared;
        for (0..c.num_layers) |i| {
            r.k_ring[i] = try device.buffer(bytes, opts);
            r.v_ring[i] = try device.buffer(bytes, opts);
        }
        return r;
    }

    fn reset(r: *SlotRing) void {
        r.ctx_end = 0;
        r.ctx_valid = 0;
        r.held_len = 0;
        r.tree_len = 0;
    }

    fn deinit(r: *SlotRing) void {
        for (0..max_layers) |i| {
            if (r.k_ring[i]) |b| b.deinit();
            if (r.v_ring[i]) |b| b.deinit();
            r.k_ring[i] = null;
            r.v_ring[i] = null;
        }
    }

    fn appendBuffers(r: *const SlotRing, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        for (0..max_layers) |i| {
            if (r.k_ring[i]) |b| try out.append(gpa, b);
            if (r.v_ring[i]) |b| try out.append(gpa, b);
        }
    }
};

pub const SampleOpts = struct {
    temperature: f32 = 0,
    seed: u64 = 0,
    uniformFn: ?*const fn (seed: u64, pos: u64, tok: u64) f64 = null,
};

pub const LoadOptions = struct {
    streams: u32 = 1,
    max_absorb_rows: u32 = 128,
    use_q8: bool = true, // default: Q8 for fc + 5 Qwen3 layers (+0.96 GiB, +0.43 AL on prose!), Q4 for local lm_head (~3.22 GiB total)
    is_causal_override: ?bool = null,
};

pub const Dspark = struct {
    gpa: std.mem.Allocator,
    c: DsparkConfig,
    pipes: Pipelines,

    // Weights
    fc: DenseMat,
    hidden_norm: mtl.Buffer,
    layers: [max_layers]?LayerWeights = @splat(null),
    norm: mtl.Buffer,
    lm_head: DenseMat, // Local full-vocab Q4-g64 [vocab, hidden]
    markov_w1: []u16, // [vocab * markov_rank] bf16 (host)
    markov_w2: []u16, // [vocab * markov_rank] bf16 (host)
    conf_w: ?[]f32 = null, // [hidden + markov_rank] f32
    conf_b: f32 = 0,

    // Scratch buffers
    taps_buf: mtl.Buffer, // [max_absorb_rows, num_taps * H] bf16
    ctx_h: mtl.Buffer, // [max_absorb_rows, H] bf16
    ctx_hn: mtl.Buffer, // [max_absorb_rows, H] bf16
    ctx_k: mtl.Buffer, // [max_absorb_rows, kv_dim] bf16
    ctx_v: mtl.Buffer, // [max_absorb_rows, kv_dim] bf16
    res: mtl.Buffer, // [max_block, H] bf16
    normed: mtl.Buffer, // [max_block, H] bf16
    delta: mtl.Buffer, // [max_block, H] bf16
    q_buf: mtl.Buffer, // [max_block, q_dim] bf16
    attn_out: mtl.Buffer, // [max_block, q_dim] bf16
    k_blk: mtl.Buffer, // [max_block, kv_dim] bf16
    v_blk: mtl.Buffer, // [max_block, kv_dim] bf16
    gate_buf: mtl.Buffer, // [max_block, inter] bf16
    up_buf: mtl.Buffer, // [max_block, inter] bf16
    act_buf: mtl.Buffer, // [max_block, inter] bf16
    logits: mtl.Buffer, // [max_block, vocab] bf16
    part: mtl.Buffer, // [8 * max_absorb_rows * H] f32 (for q8/q4 slice_mma during prefill absorb)
    stage_ids: mtl.Buffer, // [max_block, topk_blocks * topk_per_blk] i32
    stage_vals: mtl.Buffer, // [max_block, topk_blocks * topk_per_blk] f32
    cand_ids: mtl.Buffer, // [max_block, topk_cands] i32
    cand_vals: mtl.Buffer, // [max_block, topk_cands] f32
    max_absorb_rows: u32,

    // Per-stream KV rings
    slots: []SlotRing,

    // Stats
    weight_bytes: usize = 0,
    last_propose_ms: f64 = 0,
    last_absorb_ms: f64 = 0,

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        exk: *const ek.Exlr8Kernels,
        drafter_dir: []const u8,
        target_dir: []const u8,
        target_head: *const exm.Head,
        opts: LoadOptions,
    ) !*Dspark {
        const cfg_path = try std.fs.path.join(gpa, &.{ drafter_dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
        defer gpa.free(cfg_bytes);
        var c = try DsparkConfig.parse(gpa, cfg_bytes);
        if (opts.is_causal_override) |ov| c.is_causal = ov;

        const d = try gpa.create(Dspark);
        errdefer gpa.destroy(d);
        d.* = .{
            .gpa = gpa,
            .c = c,
            .pipes = try Pipelines.init(device, lib),
            .fc = undefined,
            .hidden_norm = undefined,
            .norm = undefined,
            .lm_head = undefined,
            .markov_w1 = &.{},
            .markov_w2 = &.{},
            .taps_buf = undefined,
            .ctx_h = undefined,
            .ctx_hn = undefined,
            .ctx_k = undefined,
            .ctx_v = undefined,
            .res = undefined,
            .normed = undefined,
            .delta = undefined,
            .q_buf = undefined,
            .attn_out = undefined,
            .k_blk = undefined,
            .v_blk = undefined,
            .gate_buf = undefined,
            .up_buf = undefined,
            .act_buf = undefined,
            .logits = undefined,
            .part = undefined,
            .stage_ids = undefined,
            .stage_vals = undefined,
            .cand_ids = undefined,
            .cand_vals = undefined,
            .max_absorb_rows = opts.max_absorb_rows,
            .slots = &.{},
        };
        errdefer d.pipes.deinit();

        // Parse drafter model.safetensors header using F_NOCACHE fd (no page-cache bloat!).
        var tmp_arena = std.heap.ArenaAllocator.init(gpa);
        defer tmp_arena.deinit();
        const ta = tmp_arena.allocator();

        const st_path = try std.fmt.allocPrintSentinel(ta, "{s}/model.safetensors", .{drafter_dir}, 0);
        const fd = std.c.open(st_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.DsparkFileOpenFailed;
        defer _ = std.c.close(fd);
        _ = std.c.fcntl(fd, F_NOCACHE, @as(c_int, 1));

        var st_stat: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_stat) != 0) return error.FileStatFailed;
        const file_size: usize = @intCast(st_stat.size);
        if (file_size < 8) return error.BadSafetensors;

        var hlen_buf: [8]u8 = undefined;
        if (std.c.pread(fd, &hlen_buf, 8, 0) != 8) return error.FileReadFailed;
        const hlen = std.mem.readInt(u64, &hlen_buf, .little);
        if (hlen > 64 << 20 or 8 + hlen > file_size) return error.BadSafetensors;
        const hdr_bytes = try ta.alloc(u8, @intCast(hlen));
        if (std.c.pread(fd, hdr_bytes.ptr, hdr_bytes.len, 8) != @as(isize, @intCast(hdr_bytes.len))) return error.FileReadFailed;
        const data_off: usize = @intCast(8 + hlen);

        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, ta, hdr_bytes, .{});
        if (parsed != .object) return error.BadSafetensors;
        var entries: std.StringHashMapUnmanaged(StEntry) = .empty;
        var it = parsed.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) continue;
            const offs = kv.value_ptr.object.get("data_offsets") orelse continue;
            if (offs != .array or offs.array.items.len != 2) continue;
            const b: usize = @intCast(offs.array.items[0].integer);
            const e: usize = @intCast(offs.array.items[1].integer);
            if (e < b or data_off + e > file_size) return error.BadSafetensors;
            try entries.put(ta, kv.key_ptr.*, .{ .offset = data_off + b, .bytes = e - b });
        }

        // Reusable staging buffer (max single tensor: lm_head half = 81920 * 7168 * 2 = 1.12 GiB,
        // or fc = 7168 * 35840 * 2 = 513 MiB). We quantize in <= 512 MiB chunks so peak scratch stays <= 520 MiB!
        const stage_cap: usize = std.mem.alignForward(usize, @max(@as(usize, c.hidden) * c.num_taps * c.hidden * 2, @as(usize, 32768) * c.hidden * 2), 16384);
        var stage = try device.buffer(stage_cap, mtl.ResourceOptions.shared);
        defer stage.deinit();

        const readTensor = struct {
            fn f(file_fd: std.c.fd_t, en: StEntry, dst: [*]u8) !void {
                var off: usize = 0;
                while (off < en.bytes) {
                    const chunk = @min(en.bytes - off, 64 << 20);
                    const n = std.c.pread(file_fd, dst + off, chunk, @intCast(en.offset + off));
                    if (n <= 0) return error.FileReadFailed;
                    off += @intCast(n);
                }
            }
        }.f;

        const loadVec = struct {
            fn f(dev: mtl.Device, file_fd: std.c.fd_t, map: *const std.StringHashMapUnmanaged(StEntry), name: []const u8) !mtl.Buffer {
                const en = map.get(name) orelse {
                    std.log.err("dspark: missing tensor {s}", .{name});
                    return error.MissingDsparkTensor;
                };
                const buf = try dev.buffer(en.bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                errdefer buf.deinit();
                try readTensor(file_fd, en, buf.slice(u8, en.bytes).ptr);
                return buf;
            }
        }.f;

        const quantizeMat = struct {
            fn f(
                dev: mtl.Device,
                q: mtl.Queue,
                xk: *const ek.Exlr8Kernels,
                file_fd: std.c.fd_t,
                map: *const std.StringHashMapUnmanaged(StEntry),
                stg: mtl.Buffer,
                name: []const u8,
                N: u32,
                K: u32,
                use_q8: bool,
            ) !DenseMat {
                const en = map.get(name) orelse {
                    std.log.err("dspark: missing tensor {s}", .{name});
                    return error.MissingDsparkTensor;
                };
                if (en.bytes != @as(usize, N) * K * 2) return error.BadTensorShape;
                try readTensor(file_fd, en, stg.slice(u8, en.bytes).ptr);
                const mopts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = q.commandBuffer();
                const enc = cb.compute(.serial);
                var mat: DenseMat = undefined;
                if (!use_q8 and K % 512 == 0) {
                    const wq = try dev.buffer(@as(usize, N) * (K / 2), mopts);
                    errdefer wq.deinit();
                    const ws = try dev.buffer(@as(usize, N) * (K / 64) * 4, mopts);
                    errdefer ws.deinit();
                    xk.q4Quantize(enc, .{ .buf = stg }, .{ .buf = wq }, .{ .buf = ws }, .{ .K = K, .N = N, .src_stride = K, .src_col0 = 0 });
                    mat = .{ .q4 = .{ .q = wq, .s = ws } };
                } else {
                    const wq = try dev.buffer(@as(usize, N) * K, mopts);
                    errdefer wq.deinit();
                    const ws = try dev.buffer(@as(usize, N) * (K / 32) * 2, mopts);
                    errdefer ws.deinit();
                    xk.q8Quantize(enc, .{ .buf = stg }, .{ .buf = wq }, .{ .buf = ws }, .{ .K = K, .N = N, .src_stride = K, .src_col0 = 0 });
                    mat = .{ .q8 = .{ .q = wq, .s = ws } };
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.log.err("dspark quantize {s} failed: {s}", .{ name, msg });
                    mat.deinit();
                    return error.GpuFailed;
                }
                return mat;
            }
        }.f;

        // 1. Load fc (always Q8 for high-fidelity tap projection!) + hidden_norm + norm
        const H = c.hidden;
        const fc_in = c.num_taps * H;
        d.fc = try quantizeMat(device, queue, exk, fd, &entries, stage, "fc.weight", H, fc_in, true);
        errdefer d.fc.deinit();
        d.hidden_norm = try loadVec(device, fd, &entries, "hidden_norm.weight");
        errdefer d.hidden_norm.deinit();
        d.norm = try loadVec(device, fd, &entries, "norm.weight");
        errdefer d.norm.deinit();
        d.weight_bytes += d.fc.bytes() + d.hidden_norm.length() + d.norm.length();

        // 2. Load 5 Qwen3 layers (Q8 by default for high prose AL; set KIMI_DSPARK_Q4=1 to drop to Q4)
        const layer_q8 = if (std.c.getenv("KIMI_DSPARK_Q4")) |v|
            !std.mem.eql(u8, std.mem.span(v), "1")
        else if (std.c.getenv("KIMI_DSPARK_Q8")) |v|
            std.mem.eql(u8, std.mem.span(v), "1")
        else
            opts.use_q8;
        var loaded_layers: usize = 0;
        errdefer for (0..loaded_layers) |li| if (d.layers[li]) |lw| lw.deinit();
        for (0..c.num_layers) |li| {
            var nb: [96]u8 = undefined;
            const lw = LayerWeights{
                .in_norm = try loadVec(device, fd, &entries, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li})),
                .post_norm = try loadVec(device, fd, &entries, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li})),
                .q_norm = try loadVec(device, fd, &entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li})),
                .k_norm = try loadVec(device, fd, &entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li})),
                .q_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}), c.qDim(), H, layer_q8),
                .k_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}), c.kvDim(), H, layer_q8),
                .v_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}), c.kvDim(), H, layer_q8),
                .o_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}), H, c.qDim(), layer_q8),
                .gate_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}), c.inter, H, layer_q8),
                .up_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}), c.inter, H, layer_q8),
                .down_proj = try quantizeMat(device, queue, exk, fd, &entries, stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}), H, c.inter, layer_q8),
            };
            d.layers[li] = lw;
            d.weight_bytes += lw.bytes();
            loaded_layers += 1;
        }

        // 3. Load Markov tables (BF16 host arrays) & confidence head (F32 host)
        if (c.markov_rank > 0) {
            const w1_en = entries.get("markov_head.markov_w1.weight") orelse return error.MissingDsparkTensor;
            const w2_en = entries.get("markov_head.markov_w2.weight") orelse return error.MissingDsparkTensor;
            d.markov_w1 = try gpa.alloc(u16, w1_en.bytes / 2);
            errdefer gpa.free(d.markov_w1);
            try readTensor(fd, w1_en, std.mem.sliceAsBytes(d.markov_w1).ptr);
            d.markov_w2 = try gpa.alloc(u16, w2_en.bytes / 2);
            errdefer gpa.free(d.markov_w2);
            try readTensor(fd, w2_en, std.mem.sliceAsBytes(d.markov_w2).ptr);
            d.weight_bytes += w1_en.bytes + w2_en.bytes;
        }
        if (c.enable_confidence_head) {
            if (entries.get("confidence_head.proj.weight")) |cw_en| {
                const raw = try ta.alloc(u16, cw_en.bytes / 2);
                try readTensor(fd, cw_en, std.mem.sliceAsBytes(raw).ptr);
                const cw = try gpa.alloc(f32, raw.len);
                for (raw, cw) |bits, *out| out.* = bf16ToF32(bits);
                d.conf_w = cw;
                if (entries.get("confidence_head.proj.bias")) |cb_en| {
                    var cb_bits: [1]u16 = .{0};
                    try readTensor(fd, cb_en, std.mem.sliceAsBytes(&cb_bits).ptr);
                    d.conf_b = bf16ToF32(cb_bits[0]);
                }
            }
        }

        // 4. Load local full-vocab lm_head [vocab, H] from target's exlr8-vocab.safetensors in 32768-row chunks (Q4 default, or Q8 via KIMI_DSPARK_LM_Q8=1)!
        {
            const lm_q8 = if (std.c.getenv("KIMI_DSPARK_LM_Q8")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
            const vpath = try std.fmt.allocPrintSentinel(ta, "{s}/dense/exlr8-vocab.safetensors", .{target_dir}, 0);
            const vfd = std.c.open(vpath.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (vfd < 0) return error.FileOpenFailed;
            defer _ = std.c.close(vfd);
            _ = std.c.fcntl(vfd, F_NOCACHE, @as(c_int, 1));

            const mopts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
            const wq = try device.buffer(@as(usize, c.vocab) * (if (lm_q8) H else H / 2), mopts);
            errdefer wq.deinit();
            const ws = try device.buffer(@as(usize, c.vocab) * (if (lm_q8) (H / 32) * 2 else (H / 64) * 4), mopts);
            errdefer ws.deinit();

            const chunk_rows: u32 = 32768;
            var r0: u32 = 0;
            while (r0 < c.vocab) : (r0 += chunk_rows) {
                const nr = @min(chunk_rows, c.vocab - r0);
                const chunk_bytes = @as(usize, nr) * H * 2;
                const file_off = target_head.lm_head_off + @as(usize, r0) * H * 2;
                try readTensor(vfd, .{ .offset = file_off, .bytes = chunk_bytes }, stage.slice(u8, chunk_bytes).ptr);
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                if (lm_q8) {
                    exk.q8Quantize(
                        enc,
                        .{ .buf = stage },
                        .{ .buf = wq, .off = @as(usize, r0) * H },
                        .{ .buf = ws, .off = @as(usize, r0) * (H / 32) * 2 },
                        .{ .K = H, .N = nr, .src_stride = H, .src_col0 = 0 },
                    );
                } else {
                    exk.q4Quantize(
                        enc,
                        .{ .buf = stage },
                        .{ .buf = wq, .off = @as(usize, r0) * (H / 2) },
                        .{ .buf = ws, .off = @as(usize, r0) * (H / 64) * 4 },
                        .{ .K = H, .N = nr, .src_stride = H, .src_col0 = 0 },
                    );
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.log.err("dspark local lm_head quantize failed: {s}", .{msg});
                    return error.GpuFailed;
                }
            }
            d.lm_head = if (lm_q8) .{ .q8 = .{ .q = wq, .s = ws } } else .{ .q4 = .{ .q = wq, .s = ws } };
            d.weight_bytes += d.lm_head.bytes();
        }

        // 5. Allocate scratch buffers & per-stream KV rings
        const sopts = mtl.ResourceOptions.shared;
        const R: usize = opts.max_absorb_rows;
        const B: usize = max_block;
        d.taps_buf = try device.buffer(R * fc_in * 2, sopts);
        d.ctx_h = try device.buffer(R * H * 2, sopts);
        d.ctx_hn = try device.buffer(R * H * 2, sopts);
        d.ctx_k = try device.buffer(R * c.kvDim() * 2, sopts);
        d.ctx_v = try device.buffer(R * c.kvDim() * 2, sopts);
        d.res = try device.buffer(B * H * 2, sopts);
        d.normed = try device.buffer(B * H * 2, sopts);
        d.delta = try device.buffer(B * H * 2, sopts);
        d.q_buf = try device.buffer(B * c.qDim() * 2, sopts);
        d.attn_out = try device.buffer(B * c.qDim() * 2, sopts);
        d.k_blk = try device.buffer(B * c.kvDim() * 2, sopts);
        d.v_blk = try device.buffer(B * c.kvDim() * 2, sopts);
        d.gate_buf = try device.buffer(B * c.inter * 2, sopts);
        d.up_buf = try device.buffer(B * c.inter * 2, sopts);
        d.act_buf = try device.buffer(B * c.inter * 2, sopts);
        d.logits = try device.buffer(B * c.vocab * 2, sopts);
        d.part = try device.buffer(8 * R * H * 4, sopts);
        d.stage_ids = try device.buffer(B * topk_blocks * topk_per_blk * 4, sopts);
        d.stage_vals = try device.buffer(B * topk_blocks * topk_per_blk * 4, sopts);
        d.cand_ids = try device.buffer(B * topk_cands * 4, sopts);
        d.cand_vals = try device.buffer(B * topk_cands * 4, sopts);

        d.slots = try gpa.alloc(SlotRing, opts.streams);
        var made_slots: usize = 0;
        errdefer {
            for (0..made_slots) |si| d.slots[si].deinit();
            gpa.free(d.slots);
        }
        for (d.slots) |*sr| {
            sr.* = try SlotRing.init(device, &c);
            made_slots += 1;
        }

        std.log.info("kimi-dspark: loaded {d}L Qwen3 drafter ({d:.2} GiB {s} + local {s} lm_head, taps={any}, block={d}, window={d}, causal={any}, markov_r={d})", .{
            c.num_layers,
            @as(f64, @floatFromInt(d.weight_bytes)) / (1 << 30),
            if (layer_q8) "Q8" else "Q4",
            if (d.lm_head == .q8) "Q8" else "Q4",
            c.taps(),
            c.block_size,
            c.sliding_window,
            c.is_causal,
            c.markov_rank,
        });
        return d;
    }

    pub fn deinit(d: *Dspark) void {
        for (d.slots) |*sr| sr.deinit();
        if (d.slots.len > 0) d.gpa.free(d.slots);
        inline for (.{
            d.taps_buf, d.ctx_h,     d.ctx_hn,     d.ctx_k,    d.ctx_v,
            d.res,      d.normed,    d.delta,      d.q_buf,    d.attn_out,
            d.k_blk,    d.v_blk,     d.gate_buf,   d.up_buf,   d.act_buf,
            d.logits,   d.part,      d.stage_ids,  d.stage_vals, d.cand_ids,
            d.cand_vals,
        }) |b| b.deinit();
        d.lm_head.deinit();
        if (d.conf_w) |cw| d.gpa.free(cw);
        if (d.markov_w2.len > 0) d.gpa.free(d.markov_w2);
        if (d.markov_w1.len > 0) d.gpa.free(d.markov_w1);
        for (0..d.c.num_layers) |li| if (d.layers[li]) |lw| lw.deinit();
        d.norm.deinit();
        d.hidden_norm.deinit();
        d.fc.deinit();
        d.pipes.deinit();
        d.gpa.destroy(d);
    }

    pub fn appendBuffers(d: *const Dspark, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try d.fc.appendBuffers(out, gpa);
        try out.append(gpa, d.hidden_norm);
        try out.append(gpa, d.norm);
        try d.lm_head.appendBuffers(out, gpa);
        for (0..d.c.num_layers) |li| if (d.layers[li]) |lw| try lw.appendBuffers(out, gpa);
        inline for (.{
            d.taps_buf, d.ctx_h,     d.ctx_hn,     d.ctx_k,    d.ctx_v,
            d.res,      d.normed,    d.delta,      d.q_buf,    d.attn_out,
            d.k_blk,    d.v_blk,     d.gate_buf,   d.up_buf,   d.act_buf,
            d.logits,   d.part,      d.stage_ids,  d.stage_vals, d.cand_ids,
            d.cand_vals,
        }) |b| try out.append(gpa, b);
        for (d.slots) |*sr| try sr.appendBuffers(out, gpa);
    }

    pub fn tapOut(d: *const Dspark) exm.TapOut {
        return .{
            .layers = d.c.taps(),
            .buf = d.taps_buf,
            .pipeline = d.pipes.tap_add,
        };
    }

    pub fn reset(d: *Dspark, slot: u32) void {
        if (slot < d.slots.len) d.slots[slot].reset();
    }

    pub const Snap = struct {
        ctx_end: u32,
        ctx_valid: u32,
        rows: u32,
        data: []u8,

        pub fn deinit(s: *Snap, a: std.mem.Allocator) void {
            a.free(s.data);
            s.data = &.{};
        }
    };

    pub fn snapBytes(d: *const Dspark, at: u32) u64 {
        const rows: u64 = @min(@as(u64, at), d.c.sliding_window);
        return @as(u64, d.c.num_layers) * 2 * rows * d.c.kvDim() * 2;
    }

    pub fn saveSnap(d: *const Dspark, a: std.mem.Allocator, slot: u32) !Snap {
        const ring = &d.slots[slot];
        const rows: u32 = if (ring.ctx_end <= d.c.sliding_window) ring.ctx_end else d.c.sliding_window;
        const per_buf: usize = @as(usize, rows) * d.c.kvDim() * 2;
        const total: usize = @as(usize, d.c.num_layers) * 2 * per_buf;
        const data = try a.alloc(u8, total);
        var off: usize = 0;
        if (per_buf > 0) {
            for (0..d.c.num_layers) |i| {
                const kb = ring.k_ring[i].?;
                const vb = ring.v_ring[i].?;
                @memcpy(data[off..][0..per_buf], kb.slice(u8, per_buf));
                off += per_buf;
                @memcpy(data[off..][0..per_buf], vb.slice(u8, per_buf));
                off += per_buf;
            }
        }
        return .{ .ctx_end = ring.ctx_end, .ctx_valid = ring.ctx_valid, .rows = rows, .data = data };
    }

    pub fn restoreSnap(d: *Dspark, slot: u32, snap: *const Snap) void {
        if (slot >= d.slots.len) return;
        const ring = &d.slots[slot];
        ring.ctx_end = snap.ctx_end;
        ring.ctx_valid = snap.ctx_valid;
        ring.held_len = 0;
        ring.tree_len = 0;
        const per_buf: usize = @as(usize, snap.rows) * d.c.kvDim() * 2;
        if (per_buf > 0 and snap.data.len == @as(usize, d.c.num_layers) * 2 * per_buf) {
            var off: usize = 0;
            for (0..d.c.num_layers) |i| {
                const kb = ring.k_ring[i].?;
                const vb = ring.v_ring[i].?;
                @memcpy(kb.slice(u8, per_buf), snap.data[off..][0..per_buf]);
                off += per_buf;
                @memcpy(vb.slice(u8, per_buf), snap.data[off..][0..per_buf]);
                off += per_buf;
            }
        }
    }

    pub fn heldSlice(d: *const Dspark, slot: u32) []const u32 {
        return d.slots[slot].held[0..d.slots[slot].held_len];
    }

    pub fn confSlice(d: *const Dspark, slot: u32) []const f32 {
        return d.slots[slot].conf[0..d.slots[slot].held_len];
    }

    pub fn treeLen(d: *const Dspark, slot: u32) u32 {
        return d.slots[slot].tree_len;
    }

    pub fn treeTokensSlice(d: *const Dspark, slot: u32) []const u32 {
        return d.slots[slot].tree_tokens[0..d.slots[slot].tree_len];
    }

    pub fn treeParentsSlice(d: *const Dspark, slot: u32) []const i32 {
        return d.slots[slot].tree_parents[0..d.slots[slot].tree_len];
    }

    pub fn treeReachSlice(d: *const Dspark, slot: u32) []const f32 {
        return d.slots[slot].tree_reach[0..d.slots[slot].tree_len];
    }

    pub fn clearHeld(d: *Dspark, slot: u32) void {
        if (slot < d.slots.len) {
            d.slots[slot].held_len = 0;
            d.slots[slot].tree_len = 0;
        }
    }

    /// Compact a non-contiguous topological winning path in `d.taps_buf` to contiguous rows `[0..path.len)`.
    /// Safe in-place because `row_off + path[i] >= i` for every `i` in topological order.
    pub fn compactTapsInPlace(d: *Dspark, row_off: u32, path: []const u32) u32 {
        var noncontig = false;
        for (path, 0..) |p, i| {
            if (p != i) {
                noncontig = true;
                break;
            }
        }
        if (!noncontig) return row_off;
        const row_bytes: usize = @as(usize, d.c.num_taps) * d.c.hidden * 2;
        const buf = d.taps_buf.slice(u8, @as(usize, d.max_absorb_rows) * row_bytes);
        for (path, 0..) |src_idx, dst_idx| {
            const s_idx: usize = @as(usize, row_off) + src_idx;
            if (s_idx != dst_idx) {
                @memcpy(buf[dst_idx * row_bytes ..][0..row_bytes], buf[s_idx * row_bytes ..][0..row_bytes]);
            }
        }
        return 0;
    }

    /// Absorb a (possibly non-contiguous) winning tree path into `slot`'s KV ring at `start_pos`.
    pub fn absorbPath(
        d: *Dspark,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        slot: u32,
        start_pos: u32,
        row_off: u32,
        path: []const u32,
    ) !void {
        if (path.len == 0) return;
        const off = d.compactTapsInPlace(row_off, path);
        try d.absorb(queue, k, exk, slot, start_pos, off, @intCast(path.len));
    }

    fn encodeAbsorb(
        d: *Dspark,
        e: mtl.ComputeEncoder,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        slot: u32,
        start_pos: u32,
        row_off: u32,
        rows: u32,
        conc: bool,
    ) void {
        const c = &d.c;
        const H = c.hidden;
        const fc_in = c.num_taps * H;
        const sr = &d.slots[slot];

        // 1. fc: [rows, 5*H] -> ctx_h [rows, H]
        const taps_ref: Ref = .{ .buf = d.taps_buf, .off = @as(usize, row_off) * fc_in * 2 };
        matRows(k, exk, e, taps_ref, d.fc, .{ .buf = d.ctx_h }, .{ .buf = d.part }, fc_in, H, rows);
        if (conc) e.barrier();

        // 2. hidden_norm: ctx_h -> ctx_hn
        e.setPipeline(d.pipes.res_norm);
        e.setBuffer(d.ctx_h, 0, 0);
        e.setBuffer(d.ctx_h, 0, 1);
        e.setBuffer(d.hidden_norm, 0, 2);
        e.setBuffer(d.ctx_hn, 0, 3);
        e.setValue(DsparkNormArgs{ .D = H, .rows = rows, .add_res = 0, .eps = c.eps }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(512, 1, 1));
        if (conc) e.barrier();

        // 3. For each of 5 layers: k_proj, v_proj, then k_norm + NeoX RoPE + ring commit
        const rope_args = DsparkRopeArgs{
            .rows = rows,
            .n_q_heads = c.n_q_heads,
            .n_kv_heads = c.n_kv_heads,
            .head_dim = c.head_dim,
            .start_pos = start_pos,
            .ring_mask = c.sliding_window - 1,
            .eps = c.eps,
            .rope_theta = c.rope_theta,
        };
        for (0..c.num_layers) |li| {
            const lw = d.layers[li].?;
            matRows(k, exk, e, .{ .buf = d.ctx_hn }, lw.k_proj, .{ .buf = d.ctx_k }, .{ .buf = d.part }, H, c.kvDim(), rows);
            matRows(k, exk, e, .{ .buf = d.ctx_hn }, lw.v_proj, .{ .buf = d.ctx_v }, .{ .buf = d.part }, H, c.kvDim(), rows);
            if (conc) e.barrier();
            e.setPipeline(d.pipes.ctx_kv_commit);
            e.setBuffer(d.ctx_k, 0, 0);
            e.setBuffer(d.ctx_v, 0, 1);
            e.setBuffer(lw.k_norm, 0, 2);
            e.setBuffer(sr.k_ring[li].?, 0, 3);
            e.setBuffer(sr.v_ring[li].?, 0, 4);
            e.setValue(rope_args, 5);
            e.dispatchGroups(mtl.Size.of(c.n_kv_heads, rows, 1), mtl.Size.of(32, 1, 1));
            if (conc) e.barrier();
        }
    }

    fn finishAbsorb(d: *Dspark, slot: u32, start_pos: u32, rows: u32) void {
        const c = &d.c;
        const sr = &d.slots[slot];
        sr.ctx_end = start_pos + rows;
        if (sr.ctx_end > c.sliding_window) {
            sr.ctx_valid = @max(sr.ctx_valid, sr.ctx_end - c.sliding_window);
        }
    }

    /// Absorb `rows` committed target rows from `taps_buf` (starting at `row_off`) into `slot`'s KV ring at `start_pos`.
    pub fn absorb(
        d: *Dspark,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        slot: u32,
        start_pos: u32,
        row_off: u32,
        rows: u32,
    ) !void {
        if (rows == 0) return;
        if (slot >= d.slots.len or row_off + rows > d.max_absorb_rows) return error.BadDsparkAbsorb;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        d.encodeAbsorb(e, k, exk, slot, start_pos, row_off, rows, false);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("dspark absorb failed: {s}", .{msg});
            return error.GpuFailed;
        }
        d.last_absorb_ms = cb.gpuSeconds() * 1e3;
        d.finishAbsorb(slot, start_pos, rows);
    }

    /// Run 5-layer DSpark draft block for `anchor_tok` at `anchor_pos` (`depth <= block_size`),
    /// returning proposed tokens in `slots[slot].held[0..depth]` and confidences in `slots[slot].conf[0..depth]`.
    pub fn propose(
        d: *Dspark,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        target_head: *const exm.Head,
        slot: u32,
        anchor_tok: u32,
        anchor_pos: u32,
        depth_req: u32,
    ) !u32 {
        return d.absorbAndPropose(queue, k, exk, target_head, slot, 0, 0, 0, anchor_tok, anchor_pos, depth_req, null);
    }

    /// Fused optional absorb + 5-layer DSpark draft block in a single Metal command buffer!
    pub fn absorbAndPropose(
        d: *Dspark,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        target_head: *const exm.Head,
        slot: u32,
        absorb_start_pos: u32,
        absorb_row_off: u32,
        absorb_rows: u32,
        anchor_tok: u32,
        anchor_pos: u32,
        depth_req: u32,
        sample_opt: ?SampleOpts,
    ) !u32 {
        const c = &d.c;
        const depth = @min(depth_req, c.block_size);
        if (slot >= d.slots.len) return 0;
        if (absorb_rows > 0 and absorb_row_off + absorb_rows > d.max_absorb_rows) return error.BadDsparkAbsorb;
        if (depth == 0) {
            if (absorb_rows > 0) try d.absorb(queue, k, exk, slot, absorb_start_pos, absorb_row_off, absorb_rows);
            return 0;
        }
        const H = c.hidden;
        const sr = &d.slots[slot];

        // 1. CPU embedding lookup: [anchor_tok, mask_token_id x (depth - 1)] -> d.res
        {
            const row_bytes: usize = @as(usize, H) * 2;
            const dst = d.res.slice(u8, @as(usize, depth) * row_bytes);
            const src_base = target_head.vocab_map.bytes;
            @memcpy(dst[0..row_bytes], src_base[target_head.embed_off + @as(usize, anchor_tok) * row_bytes ..][0..row_bytes]);
            const mask_src = src_base[target_head.embed_off + @as(usize, c.mask_token_id) * row_bytes ..][0..row_bytes];
            for (1..depth) |r| {
                @memcpy(dst[r * row_bytes ..][0..row_bytes], mask_src);
            }
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);

        // Optional fused absorb in the SAME concurrent encoder with explicit memory barriers!
        if (absorb_rows > 0) {
            if (absorb_rows > 16) {
                // q8Sliced/q4Sliced need serial ordering on d.part; end concurrent encoder not needed if rare, fallback:
                e.end();
                const ae = cb.compute(.serial);
                d.encodeAbsorb(ae, k, exk, slot, absorb_start_pos, absorb_row_off, absorb_rows, false);
                ae.end();
                cb.commit();
                cb.wait();
                d.finishAbsorb(slot, absorb_start_pos, absorb_rows);
                return d.absorbAndPropose(queue, k, exk, target_head, slot, 0, 0, 0, anchor_tok, anchor_pos, depth_req, sample_opt);
            }
            d.encodeAbsorb(e, k, exk, slot, absorb_start_pos, absorb_row_off, absorb_rows, true);
            d.finishAbsorb(slot, absorb_start_pos, absorb_rows);
        }

        const rope_args = DsparkRopeArgs{
            .rows = depth,
            .n_q_heads = c.n_q_heads,
            .n_kv_heads = c.n_kv_heads,
            .head_dim = c.head_dim,
            .start_pos = anchor_pos,
            .ring_mask = c.sliding_window - 1,
            .eps = c.eps,
            .rope_theta = c.rope_theta,
        };
        const attn_args = DsparkAttendArgs{
            .rows = depth,
            .n_q_heads = c.n_q_heads,
            .n_kv_heads = c.n_kv_heads,
            .head_dim = c.head_dim,
            .anchor_pos = anchor_pos,
            .ctx_valid = sr.ctx_valid,
            .window = c.sliding_window,
            .ring_mask = c.sliding_window - 1,
            .is_causal = @intFromBool(c.is_causal),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
        };

        // 2. Five Qwen3 decoder layers (concurrent waves for Q/K/V and Gate/Up!)
        for (0..c.num_layers) |li| {
            const lw = d.layers[li].?;
            // Pre-attention norm (layer 0: add_res=0; layers 1..4: add previous layer's MLP delta into res!)
            e.setPipeline(d.pipes.res_norm);
            e.setBuffer(d.res, 0, 0);
            e.setBuffer(d.delta, 0, 1);
            e.setBuffer(lw.in_norm, 0, 2);
            e.setBuffer(d.normed, 0, 3);
            e.setValue(DsparkNormArgs{ .D = H, .rows = depth, .add_res = @intFromBool(li > 0), .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(512, 1, 1));
            e.barrier();

            // Q, K, V projections concurrently!
            matRows(k, exk, e, .{ .buf = d.normed }, lw.q_proj, .{ .buf = d.q_buf }, .{ .buf = d.part }, H, c.qDim(), depth);
            matRows(k, exk, e, .{ .buf = d.normed }, lw.k_proj, .{ .buf = d.k_blk }, .{ .buf = d.part }, H, c.kvDim(), depth);
            matRows(k, exk, e, .{ .buf = d.normed }, lw.v_proj, .{ .buf = d.v_blk }, .{ .buf = d.part }, H, c.kvDim(), depth);
            e.barrier();

            // Q/K per-head RMSNorm + NeoX RoPE
            e.setPipeline(d.pipes.qk_rope);
            e.setBuffer(d.q_buf, 0, 0);
            e.setBuffer(d.k_blk, 0, 1);
            e.setBuffer(lw.q_norm, 0, 2);
            e.setBuffer(lw.k_norm, 0, 3);
            e.setValue(rope_args, 4);
            e.dispatchGroups(mtl.Size.of(c.n_q_heads + c.n_kv_heads, depth, 1), mtl.Size.of(32, 1, 1));
            e.barrier();

            // GQA sliding-window attention over [ctx_ring | block]
            e.setPipeline(d.pipes.attend);
            e.setBuffer(d.q_buf, 0, 0);
            e.setBuffer(d.k_blk, 0, 1);
            e.setBuffer(d.v_blk, 0, 2);
            e.setBuffer(sr.k_ring[li].?, 0, 3);
            e.setBuffer(sr.v_ring[li].?, 0, 4);
            e.setBuffer(d.attn_out, 0, 5);
            e.setValue(attn_args, 6);
            e.dispatchGroups(mtl.Size.of(c.n_q_heads, depth, 1), mtl.Size.of(128, 1, 1));
            e.barrier();

            // O projection -> delta
            matRows(k, exk, e, .{ .buf = d.attn_out }, lw.o_proj, .{ .buf = d.delta }, .{ .buf = d.part }, c.qDim(), H, depth);
            e.barrier();

            // Post-attention residual add + norm
            e.setPipeline(d.pipes.res_norm);
            e.setBuffer(d.res, 0, 0);
            e.setBuffer(d.delta, 0, 1);
            e.setBuffer(lw.post_norm, 0, 2);
            e.setBuffer(d.normed, 0, 3);
            e.setValue(DsparkNormArgs{ .D = H, .rows = depth, .add_res = 1, .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(512, 1, 1));
            e.barrier();

            // MLP gate + up concurrently!
            matRows(k, exk, e, .{ .buf = d.normed }, lw.gate_proj, .{ .buf = d.gate_buf }, .{ .buf = d.part }, H, c.inter, depth);
            matRows(k, exk, e, .{ .buf = d.normed }, lw.up_proj, .{ .buf = d.up_buf }, .{ .buf = d.part }, H, c.inter, depth);
            e.barrier();

            // SiLU(gate) * up
            const total_mlp: u32 = depth * c.inter;
            e.setPipeline(d.pipes.silu_mul);
            e.setBuffer(d.gate_buf, 0, 0);
            e.setBuffer(d.up_buf, 0, 1);
            e.setBuffer(d.act_buf, 0, 2);
            e.setValue(total_mlp, 3);
            e.dispatchGroups(mtl.Size.of((total_mlp + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            // Down projection -> delta
            matRows(k, exk, e, .{ .buf = d.act_buf }, lw.down_proj, .{ .buf = d.delta }, .{ .buf = d.part }, c.inter, H, depth);
            e.barrier();
        }

        // 3. Final residual add + norm -> d.normed (used by BOTH lm_head AND confidence_head!)
        e.setPipeline(d.pipes.res_norm);
        e.setBuffer(d.res, 0, 0);
        e.setBuffer(d.delta, 0, 1);
        e.setBuffer(d.norm, 0, 2);
        e.setBuffer(d.normed, 0, 3);
        e.setValue(DsparkNormArgs{ .D = H, .rows = depth, .add_res = 1, .eps = c.eps }, 4);
        e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(512, 1, 1));
        e.barrier();

        // 4. Local full-vocab Q4 lm_head -> d.logits [depth, vocab] bf16
        matRows(k, exk, e, .{ .buf = d.normed }, d.lm_head, .{ .buf = d.logits }, .{ .buf = d.part }, H, c.vocab, depth);
        e.barrier();

        // 5. GPU two-stage top-128 extraction -> cand_ids [depth, 128], cand_vals [depth, 128]
        const tk_args = DsparkTopkArgs{
            .vocab = c.vocab,
            .rows = depth,
            .blocks = topk_blocks,
            .per_blk = topk_per_blk,
            .out_k = topk_cands,
        };
        e.setPipeline(d.pipes.topk_stage1);
        e.setBuffer(d.logits, 0, 0);
        e.setBuffer(d.stage_ids, 0, 1);
        e.setBuffer(d.stage_vals, 0, 2);
        e.setValue(tk_args, 3);
        e.dispatchGroups(mtl.Size.of(topk_blocks, depth, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        e.setPipeline(d.pipes.topk_stage2);
        e.setBuffer(d.stage_ids, 0, 0);
        e.setBuffer(d.stage_vals, 0, 1);
        e.setBuffer(d.cand_ids, 0, 2);
        e.setBuffer(d.cand_vals, 0, 3);
        e.setValue(tk_args, 4);
        e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(256, 1, 1));

        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("dspark propose failed: {s}", .{msg});
            return error.GpuFailed;
        }
        d.last_propose_ms = cb.gpuSeconds() * 1e3;

        // 6. Sequential Markov head + Confidence head on CPU over top-128 candidates (~0.04 ms!)
        const cids = d.cand_ids.slice(i32, @as(usize, depth) * topk_cands);
        const cvals = d.cand_vals.slice(f32, @as(usize, depth) * topk_cands);
        const h_bf16 = d.normed.slice(u16, @as(usize, depth) * H);

        var prev: u32 = anchor_tok;
        const rank: usize = c.markov_rank;
        const V8 = @Vector(8, f32);

        for (0..depth) |step| {
            const row_ids = cids[step * topk_cands ..][0..topk_cands];
            const row_vals = cvals[step * topk_cands ..][0..topk_cands];

            var best_v: f32 = -std.math.inf(f32);
            var best_id: u32 = prev;

            const sample_pos: u64 = @as(u64, anchor_pos) + 1 + step;
            const use_gumbel = if (sample_opt) |so| (so.temperature > 0 and so.uniformFn != null) else false;
            const inv_temp: f32 = if (use_gumbel) 1.0 / sample_opt.?.temperature else 1.0;

            if (rank > 0 and d.markov_w1.len > 0) {
                const w1_row = d.markov_w1[@as(usize, prev) * rank ..][0..rank];
                var w1_f32: [512]f32 = undefined;
                for (0..rank) |r| w1_f32[r] = bf16ToF32(w1_row[r]);

                for (row_ids, row_vals) |cid, base_v| {
                    if (cid < 0) break;
                    const uid: u32 = @intCast(cid);
                    const w2_row = d.markov_w2[@as(usize, uid) * rank ..][0..rank];
                    var acc: V8 = @splat(0.0);
                    var r: usize = 0;
                    while (r < rank) : (r += 8) {
                        const a_vec: V8 = w1_f32[r..][0..8].*;
                        var b_vec: V8 = undefined;
                        inline for (0..8) |j| b_vec[j] = bf16ToF32(w2_row[r + j]);
                        acc += a_vec * b_vec;
                    }
                    var z = base_v + @reduce(.Add, acc);
                    if (use_gumbel) {
                        const so = sample_opt.?;
                        const u = @min(so.uniformFn.?(so.seed, sample_pos, uid), 1.0 - 0x1p-53);
                        const gumbel: f32 = @floatCast(-@log(-@log(@max(u, 1e-300))));
                        z = z * inv_temp + gumbel;
                    }
                    if (z > best_v or (z == best_v and uid < best_id)) {
                        best_v = z;
                        best_id = uid;
                    }
                }
            } else {
                if (row_ids[0] >= 0) best_id = @intCast(row_ids[0]);
            }

            // Confidence head: sigmoid(conf_w . [normed_h[step] ; markov_w1[prev]] + conf_b)
            var prob: f32 = 0.5;
            if (d.conf_w) |cw| {
                const hr = h_bf16[step * H ..][0..H];
                var acc: V8 = @splat(0.0);
                var i: usize = 0;
                while (i < H) : (i += 8) {
                    var hv: V8 = undefined;
                    inline for (0..8) |j| hv[j] = bf16ToF32(hr[i + j]);
                    const wv: V8 = cw[i..][0..8].*;
                    acc += hv * wv;
                }
                var dot = @reduce(.Add, acc) + d.conf_b;
                if (c.confidence_head_with_markov and rank > 0 and cw.len >= H + rank) {
                    const w1_row = d.markov_w1[@as(usize, prev) * rank ..][0..rank];
                    var macc: V8 = @splat(0.0);
                    var r: usize = 0;
                    while (r < rank) : (r += 8) {
                        var mv: V8 = undefined;
                        inline for (0..8) |j| mv[j] = bf16ToF32(w1_row[r + j]);
                        const wv: V8 = cw[H + r ..][0..8].*;
                        macc += mv * wv;
                    }
                    dot += @reduce(.Add, macc);
                }
                prob = @floatCast(1.0 / (1.0 + @exp(-@as(f64, dot))));
            }

            sr.held[step] = best_id;
            sr.conf[step] = prob;
            prev = best_id;
        }
        sr.held_len = depth;
        sr.tree_len = 0;
        return depth;
    }

    fn runDraftGpuPass(
        d: *Dspark,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        target_head: *const exm.Head,
        slot: u32,
        absorb_start_pos: u32,
        absorb_row_off: u32,
        absorb_rows: u32,
        in_tokens: []const u32,
        anchor_pos: u32,
    ) !f64 {
        const c = &d.c;
        const depth: u32 = @intCast(in_tokens.len);
        const H = c.hidden;
        const sr = &d.slots[slot];

        // 1. CPU embedding lookup: in_tokens[0..depth] -> d.res
        {
            const row_bytes: usize = @as(usize, H) * 2;
            const dst = d.res.slice(u8, @as(usize, depth) * row_bytes);
            const src_base = target_head.vocab_map.bytes;
            for (in_tokens, 0..) |tok, r| {
                @memcpy(dst[r * row_bytes ..][0..row_bytes], src_base[target_head.embed_off + @as(usize, tok) * row_bytes ..][0..row_bytes]);
            }
        }

        if (absorb_rows > 16) {
            try d.absorb(queue, k, exk, slot, absorb_start_pos, absorb_row_off, absorb_rows);
            return d.runDraftGpuPass(queue, k, exk, target_head, slot, 0, 0, 0, in_tokens, anchor_pos);
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);

        if (absorb_rows > 0) {
            d.encodeAbsorb(e, k, exk, slot, absorb_start_pos, absorb_row_off, absorb_rows, true);
            d.finishAbsorb(slot, absorb_start_pos, absorb_rows);
        }

        const rope_args = DsparkRopeArgs{
            .rows = depth,
            .n_q_heads = c.n_q_heads,
            .n_kv_heads = c.n_kv_heads,
            .head_dim = c.head_dim,
            .start_pos = anchor_pos,
            .ring_mask = c.sliding_window - 1,
            .eps = c.eps,
            .rope_theta = c.rope_theta,
        };
        const attn_args = DsparkAttendArgs{
            .rows = depth,
            .n_q_heads = c.n_q_heads,
            .n_kv_heads = c.n_kv_heads,
            .head_dim = c.head_dim,
            .anchor_pos = anchor_pos,
            .ctx_valid = sr.ctx_valid,
            .window = c.sliding_window,
            .ring_mask = c.sliding_window - 1,
            .is_causal = @intFromBool(c.is_causal),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
        };

        for (0..c.num_layers) |li| {
            const lw = d.layers[li].?;
            e.setPipeline(d.pipes.res_norm);
            e.setBuffer(d.res, 0, 0);
            e.setBuffer(d.delta, 0, 1);
            e.setBuffer(lw.in_norm, 0, 2);
            e.setBuffer(d.normed, 0, 3);
            e.setValue(DsparkNormArgs{ .D = H, .rows = depth, .add_res = @intFromBool(li > 0), .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(512, 1, 1));
            e.barrier();

            matRows(k, exk, e, .{ .buf = d.normed }, lw.q_proj, .{ .buf = d.q_buf }, .{ .buf = d.part }, H, c.qDim(), depth);
            matRows(k, exk, e, .{ .buf = d.normed }, lw.k_proj, .{ .buf = d.k_blk }, .{ .buf = d.part }, H, c.kvDim(), depth);
            matRows(k, exk, e, .{ .buf = d.normed }, lw.v_proj, .{ .buf = d.v_blk }, .{ .buf = d.part }, H, c.kvDim(), depth);
            e.barrier();

            e.setPipeline(d.pipes.qk_rope);
            e.setBuffer(d.q_buf, 0, 0);
            e.setBuffer(d.k_blk, 0, 1);
            e.setBuffer(lw.q_norm, 0, 2);
            e.setBuffer(lw.k_norm, 0, 3);
            e.setValue(rope_args, 4);
            e.dispatchGroups(mtl.Size.of(c.n_q_heads + c.n_kv_heads, depth, 1), mtl.Size.of(32, 1, 1));
            e.barrier();

            e.setPipeline(d.pipes.attend);
            e.setBuffer(d.q_buf, 0, 0);
            e.setBuffer(d.k_blk, 0, 1);
            e.setBuffer(d.v_blk, 0, 2);
            e.setBuffer(sr.k_ring[li].?, 0, 3);
            e.setBuffer(sr.v_ring[li].?, 0, 4);
            e.setBuffer(d.attn_out, 0, 5);
            e.setValue(attn_args, 6);
            e.dispatchGroups(mtl.Size.of(c.n_q_heads, depth, 1), mtl.Size.of(128, 1, 1));
            e.barrier();

            matRows(k, exk, e, .{ .buf = d.attn_out }, lw.o_proj, .{ .buf = d.delta }, .{ .buf = d.part }, c.qDim(), H, depth);
            e.barrier();

            e.setPipeline(d.pipes.res_norm);
            e.setBuffer(d.res, 0, 0);
            e.setBuffer(d.delta, 0, 1);
            e.setBuffer(lw.post_norm, 0, 2);
            e.setBuffer(d.normed, 0, 3);
            e.setValue(DsparkNormArgs{ .D = H, .rows = depth, .add_res = 1, .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(512, 1, 1));
            e.barrier();

            matRows(k, exk, e, .{ .buf = d.normed }, lw.gate_proj, .{ .buf = d.gate_buf }, .{ .buf = d.part }, H, c.inter, depth);
            matRows(k, exk, e, .{ .buf = d.normed }, lw.up_proj, .{ .buf = d.up_buf }, .{ .buf = d.part }, H, c.inter, depth);
            e.barrier();

            const total_mlp: u32 = depth * c.inter;
            e.setPipeline(d.pipes.silu_mul);
            e.setBuffer(d.gate_buf, 0, 0);
            e.setBuffer(d.up_buf, 0, 1);
            e.setBuffer(d.act_buf, 0, 2);
            e.setValue(total_mlp, 3);
            e.dispatchGroups(mtl.Size.of((total_mlp + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            matRows(k, exk, e, .{ .buf = d.act_buf }, lw.down_proj, .{ .buf = d.delta }, .{ .buf = d.part }, c.inter, H, depth);
            e.barrier();
        }

        e.setPipeline(d.pipes.res_norm);
        e.setBuffer(d.res, 0, 0);
        e.setBuffer(d.delta, 0, 1);
        e.setBuffer(d.norm, 0, 2);
        e.setBuffer(d.normed, 0, 3);
        e.setValue(DsparkNormArgs{ .D = H, .rows = depth, .add_res = 1, .eps = c.eps }, 4);
        e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(512, 1, 1));
        e.barrier();

        matRows(k, exk, e, .{ .buf = d.normed }, d.lm_head, .{ .buf = d.logits }, .{ .buf = d.part }, H, c.vocab, depth);
        e.barrier();

        const tk_args = DsparkTopkArgs{
            .vocab = c.vocab,
            .rows = depth,
            .blocks = topk_blocks,
            .per_blk = topk_per_blk,
            .out_k = topk_cands,
        };
        e.setPipeline(d.pipes.topk_stage1);
        e.setBuffer(d.logits, 0, 0);
        e.setBuffer(d.stage_ids, 0, 1);
        e.setBuffer(d.stage_vals, 0, 2);
        e.setValue(tk_args, 3);
        e.dispatchGroups(mtl.Size.of(topk_blocks, depth, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        e.setPipeline(d.pipes.topk_stage2);
        e.setBuffer(d.stage_ids, 0, 0);
        e.setBuffer(d.stage_vals, 0, 1);
        e.setBuffer(d.cand_ids, 0, 2);
        e.setBuffer(d.cand_vals, 0, 3);
        e.setValue(tk_args, 4);
        e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(256, 1, 1));

        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("dspark propose gpu pass failed: {s}", .{msg});
            return error.GpuFailed;
        }
        return cb.gpuSeconds() * 1e3;
    }

    fn computeConfBases(d: *const Dspark, depth: u32, out: *[max_block]f32) void {
        const H = d.c.hidden;
        const cw = d.conf_w orelse {
            for (0..depth) |s| out[s] = 0.0;
            return;
        };
        const h_bf16 = d.normed.slice(u16, @as(usize, depth) * H);
        const V8 = @Vector(8, f32);
        for (0..depth) |step| {
            const hr = h_bf16[step * H ..][0..H];
            var acc: V8 = @splat(0.0);
            var i: usize = 0;
            while (i < H) : (i += 8) {
                var hv: V8 = undefined;
                inline for (0..8) |j| hv[j] = bf16ToF32(hr[i + j]);
                const wv: V8 = cw[i..][0..8].*;
                acc += hv * wv;
            }
            out[step] = @reduce(.Add, acc) + d.conf_b;
        }
    }

    const StepChild = struct { tok: u32 = 0, prob: f32 = 0 };

    fn evalMarkovTopK(
        d: *const Dspark,
        prev_tok: u32,
        row_ids: []const i32,
        row_vals: []const f32,
        conf_base: f32,
        sample_pos: u64,
        sample_opt: ?SampleOpts,
        out_k: usize,
        out: []StepChild,
    ) usize {
        const c = &d.c;
        const rank: usize = c.markov_rank;
        const V8 = @Vector(8, f32);
        const use_gumbel = if (sample_opt) |so| (so.temperature > 0 and so.uniformFn != null) else false;
        const inv_temp: f32 = if (use_gumbel) 1.0 / sample_opt.?.temperature else 1.0;

        var w1_f32: [512]f32 = undefined;
        const has_markov = rank > 0 and d.markov_w1.len > 0;
        if (has_markov) {
            const w1_row = d.markov_w1[@as(usize, prev_tok) * rank ..][0..rank];
            for (0..rank) |r| w1_f32[r] = bf16ToF32(w1_row[r]);
        }

        var scores: [topk_cands]f32 = undefined;
        var rank_scores: [topk_cands]f32 = undefined;
        var ids_u32: [topk_cands]u32 = undefined;
        var n: usize = 0;
        var max_z: f32 = -std.math.inf(f32);

        for (row_ids, row_vals) |cid, base_v| {
            if (cid < 0) break;
            const uid: u32 = @intCast(cid);
            var z: f32 = base_v;
            if (has_markov) {
                const w2_row = d.markov_w2[@as(usize, uid) * rank ..][0..rank];
                var acc: V8 = @splat(0.0);
                var r: usize = 0;
                while (r < rank) : (r += 8) {
                    const a_vec: V8 = w1_f32[r..][0..8].*;
                    var b_vec: V8 = undefined;
                    inline for (0..8) |j| b_vec[j] = bf16ToF32(w2_row[r + j]);
                    acc += a_vec * b_vec;
                }
                z += @reduce(.Add, acc);
            }
            const z_scaled = if (use_gumbel) z * inv_temp else z;
            var rz = z_scaled;
            if (use_gumbel) {
                const so = sample_opt.?;
                const u = @min(so.uniformFn.?(so.seed, sample_pos, uid), 1.0 - 0x1p-53);
                const gumbel: f32 = @floatCast(-@log(-@log(@max(u, 1e-300))));
                rz += gumbel;
            }
            scores[n] = z_scaled;
            rank_scores[n] = rz;
            ids_u32[n] = uid;
            if (z_scaled > max_z) max_z = z_scaled;
            n += 1;
        }
        if (n == 0) return 0;

        var sum_exp: f64 = 0.0;
        var exps: [topk_cands]f32 = undefined;
        for (0..n) |i| {
            const ev: f32 = @exp(scores[i] - max_z);
            exps[i] = ev;
            sum_exp += ev;
        }
        const inv_sum: f32 = @floatCast(1.0 / @max(sum_exp, 1e-30));

        // Calibrate probability scale using DSpark's confidence head so weak drafter steps don't overestimate acceptance.
        var c_head: f32 = 1.0;
        if (d.conf_w) |cw| {
            var dot = conf_base;
            if (c.confidence_head_with_markov and has_markov and cw.len >= c.hidden + rank) {
                var macc: V8 = @splat(0.0);
                var r: usize = 0;
                while (r < rank) : (r += 8) {
                    const mv: V8 = w1_f32[r..][0..8].*;
                    const wv: V8 = cw[c.hidden + r ..][0..8].*;
                    macc += mv * wv;
                }
                dot += @reduce(.Add, macc);
            }
            c_head = @floatCast(1.0 / (1.0 + @exp(-@as(f64, dot))));
        }

        // Pick top `out_k` by `rank_scores` (exact greedy or keyed Gumbel ranking).
        const take = @min(out_k, @min(n, out.len));
        var used: [topk_cands]bool = @splat(false);
        var top0_prob: f32 = 0.0;
        for (0..take) |k_idx| {
            var best_i: usize = 0;
            var best_rz: f32 = -std.math.inf(f32);
            var best_id: u32 = std.math.maxInt(u32);
            for (0..n) |i| {
                if (used[i]) continue;
                if (rank_scores[i] > best_rz or (rank_scores[i] == best_rz and ids_u32[i] < best_id)) {
                    best_rz = rank_scores[i];
                    best_id = ids_u32[i];
                    best_i = i;
                }
            }
            used[best_i] = true;
            const p = exps[best_i] * inv_sum;
            if (k_idx == 0) top0_prob = p;
            out[k_idx] = .{ .tok = ids_u32[best_i], .prob = p };
        }
        // Calibrate with DSpark's trained confidence head:
        // Rank-0 uses exact c_head (matching trained P(accept top-1)), and remaining mass (1 - c_head)
        // is distributed across sibling branches proportional to their softmax weights (sum <= 1.0!).
        if (d.conf_w != null and take > 0) {
            const c_clamped = std.math.clamp(c_head, 0.01, 0.99);
            out[0].prob = c_clamped;
            if (take > 1) {
                const rem_sm = @max(@as(f32, 1.0) - top0_prob, 1e-4);
                const rem_cal = @as(f32, 1.0) - c_clamped;
                for (1..take) |k_idx| {
                    out[k_idx].prob = rem_cal * (out[k_idx].prob / rem_sm);
                }
            }
        }
        return take;
    }

    /// Best-First Markov SpecTree + Optional Pass-2 Cached-KV Beam expansion (Tessera-inspired).
    /// High-confidence tokens naturally form a pure linear chain (D=7); uncertain prose branches 2-3 ways
    /// at depths 0-2 and optionally runs a 2nd contextual 5L pass on the #2 branch when top-1 confidence < threshold.
    pub fn absorbAndProposeTree(
        d: *Dspark,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        exk: *const ek.Exlr8Kernels,
        target_head: *const exm.Head,
        slot: u32,
        absorb_start_pos: u32,
        absorb_row_off: u32,
        absorb_path: []const u32,
        anchor_tok: u32,
        anchor_pos: u32,
        budget_req: u32,
        sample_opt: ?SampleOpts,
    ) !u32 {
        const c = &d.c;
        if (slot >= d.slots.len) return 0;
        const max_nodes: u32 = @min(budget_req, 15);
        const eff_off: u32 = if (absorb_path.len > 0) d.compactTapsInPlace(absorb_row_off, absorb_path) else 0;
        const absorb_rows: u32 = @intCast(absorb_path.len);
        if (absorb_rows > 0 and eff_off + absorb_rows > d.max_absorb_rows) return error.BadDsparkAbsorb;
        if (max_nodes == 0) {
            if (absorb_rows > 0) try d.absorb(queue, k, exk, slot, absorb_start_pos, eff_off, absorb_rows);
            d.clearHeld(slot);
            return 0;
        }

        const depth: u32 = @min(c.block_size, 7);
        var p1_tokens: [max_block]u32 = undefined;
        p1_tokens[0] = anchor_tok;
        for (1..depth) |i| p1_tokens[i] = c.mask_token_id;

        var total_ms = try d.runDraftGpuPass(queue, k, exk, target_head, slot, absorb_start_pos, eff_off, absorb_rows, p1_tokens[0..depth], anchor_pos);

        // Snapshot Pass-1 top-128 candidates (~7 KiB) and confidence-head hidden dots (7 floats!)
        var p1_cids: [max_block * topk_cands]i32 = undefined;
        var p1_cvals: [max_block * topk_cands]f32 = undefined;
        @memcpy(p1_cids[0 .. depth * topk_cands], d.cand_ids.slice(i32, @as(usize, depth) * topk_cands));
        @memcpy(p1_cvals[0 .. depth * topk_cands], d.cand_vals.slice(f32, @as(usize, depth) * topk_cands));
        var conf_base_p1: [max_block]f32 = @splat(0);
        d.computeConfBases(depth, &conf_base_p1);

        // Evaluate root (step 0) Markov children
        var root_children: [4]StepChild = undefined;
        const n_root = d.evalMarkovTopK(
            anchor_tok,
            p1_cids[0..topk_cands],
            p1_cvals[0..topk_cands],
            conf_base_p1[0],
            @as(u64, anchor_pos) + 1,
            sample_opt,
            4,
            &root_children,
        );
        if (n_root == 0) {
            d.clearHeld(slot);
            return 0;
        }

        // Optional Pass-2 Contextual Beam on #2 root candidate (opt-in via KIMI_BEAM_PASS2=1)
        const beam_enabled = if (std.c.getenv("KIMI_BEAM_PASS2")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        const beam_thresh_pct: u32 = blk: {
            const raw = std.c.getenv("KIMI_BEAM_THRESH_PCT") orelse break :blk 68;
            break :blk std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 68;
        };
        const beam_thresh: f32 = @as(f32, @floatFromInt(beam_thresh_pct)) / 100.0;
        const p2_depth: u32 = @min(depth, 5);
        var has_p2 = false;
        var p2_cids: [max_block * topk_cands]i32 = undefined;
        var p2_cvals: [max_block * topk_cands]f32 = undefined;
        var conf_base_p2: [max_block]f32 = @splat(0);

        if (beam_enabled and max_nodes >= 4 and p2_depth >= 3 and n_root >= 2 and
            root_children[0].prob < beam_thresh and root_children[1].prob >= 0.14)
        {
            var p2_tokens: [max_block]u32 = undefined;
            p2_tokens[0] = anchor_tok;
            p2_tokens[1] = root_children[1].tok;
            for (2..p2_depth) |i| p2_tokens[i] = c.mask_token_id;
            total_ms += try d.runDraftGpuPass(queue, k, exk, target_head, slot, 0, 0, 0, p2_tokens[0..p2_depth], anchor_pos);
            @memcpy(p2_cids[0 .. p2_depth * topk_cands], d.cand_ids.slice(i32, @as(usize, p2_depth) * topk_cands));
            @memcpy(p2_cvals[0 .. p2_depth * topk_cands], d.cand_vals.slice(f32, @as(usize, p2_depth) * topk_cands));
            d.computeConfBases(p2_depth, &conf_base_p2);
            has_p2 = true;
        }

        // Best-First Markov SpecTree expansion (topological order: parent always emitted before child;
        // highest cumulative reach probability first, so any prefix cut keeps the optimal subtree!).
        const Frontier = struct {
            tok: u32 = 0,
            parent: i32 = -1,
            depth: u32 = 0,
            reach: f32 = 0,
            branch: u8 = 0, // 0: Pass-1, 1: Beam Pass-2 (#2 root), 2: Deep-Code Pass-2 (depths 7..13)
            used: bool = false,
        };
        var front: [96]Frontier = @splat(.{});
        var f_len: usize = 0;

        for (0..n_root) |ci| {
            if (f_len >= front.len) break;
            if (ci > 0 and root_children[ci].prob < 0.04) continue;
            front[f_len] = .{
                .tok = root_children[ci].tok,
                .parent = -1,
                .depth = 0,
                .reach = root_children[ci].prob,
                .branch = if (ci == 1 and has_p2) 1 else 0,
                .used = false,
            };
            f_len += 1;
        }

        const sr = &d.slots[slot];
        var out_len: u32 = 0;
        var deep_leaf_idx: ?u32 = null;
        var deep_leaf_reach: f32 = 0.0;
        var deep_max_depth: u32 = depth;
        var deep_cids: [max_block * topk_cands]i32 = undefined;
        var deep_cvals: [max_block * topk_cands]f32 = undefined;
        var conf_base_deep: [max_block]f32 = @splat(0);
        var has_deep = false;

        const phase1_limit: u32 = @min(max_nodes, depth);
        const deep_enabled = if (std.c.getenv("KIMI_DEEP_CODE_PASS2")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const deep_thresh_pct: u32 = blk: {
            const raw = std.c.getenv("KIMI_DEEP_THRESH_PCT") orelse break :blk 35;
            break :blk std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 35;
        };
        const deep_thresh: f32 = @as(f32, @floatFromInt(deep_thresh_pct)) / 100.0;

        // Two-phase unified Best-First loop:
        // Phase 0: expand up to phase1_limit (<= 7) nodes using Pass 1.
        // Between Phase 0 & 1: if max_nodes > 7 and a depth-6 leaf has reach >= deep_thresh,
        // run a single 14-row causal DSpark Pass 2 ([anchor, chain[0..6], MASK x 6]) to unlock depth 7..13!
        // Otherwise skip Pass 2 (0 extra ms!) and expand branching Markov SpecTree up to max_nodes (15)!
        for (0..2) |phase| {
            const limit: u32 = if (phase == 0) phase1_limit else max_nodes;
            if (phase == 1) {
                if (out_len >= max_nodes) break;
                if (deep_enabled and max_nodes > depth and deep_leaf_idx != null and deep_leaf_reach >= deep_thresh and depth + c.block_size <= max_block) {
                    const lidx = deep_leaf_idx.?;
                    // Reconstruct root->leaf token chain (length == depth)
                    var chain: [8]u32 = undefined;
                    var cur: i32 = @intCast(lidx);
                    var k_rev: u32 = depth;
                    while (cur >= 0 and k_rev > 0) {
                        k_rev -= 1;
                        chain[k_rev] = sr.tree_tokens[@intCast(cur)];
                        cur = sr.tree_parents[@intCast(cur)];
                    }
                    if (k_rev == 0) {
                        const extra: u32 = @min(c.block_size, max_nodes - out_len);
                        const d_rows: u32 = depth + extra; // 1 anchor + (depth-1) chain + chain[depth-1] + (extra-1) MASKs <= 14!
                        if (d_rows <= max_block) {
                            var d_tokens: [max_block]u32 = undefined;
                            d_tokens[0] = anchor_tok;
                            for (0..depth) |ci| d_tokens[1 + ci] = chain[ci];
                            for (depth + 1 .. d_rows) |ci| d_tokens[ci] = c.mask_token_id;
                            total_ms += try d.runDraftGpuPass(queue, k, exk, target_head, slot, 0, 0, 0, d_tokens[0..d_rows], anchor_pos);
                            @memcpy(deep_cids[0 .. d_rows * topk_cands], d.cand_ids.slice(i32, @as(usize, d_rows) * topk_cands));
                            @memcpy(deep_cvals[0 .. d_rows * topk_cands], d.cand_vals.slice(f32, @as(usize, d_rows) * topk_cands));
                            d.computeConfBases(d_rows, &conf_base_deep);
                            deep_max_depth = d_rows;
                            has_deep = true;

                            // Push depth-7 children of deep_leaf_idx from deep_cids[depth]!
                            var ch: [3]StepChild = undefined;
                            const nch = d.evalMarkovTopK(
                                sr.tree_tokens[lidx],
                                deep_cids[depth * topk_cands ..][0..topk_cands],
                                deep_cvals[depth * topk_cands ..][0..topk_cands],
                                conf_base_deep[depth],
                                @as(u64, anchor_pos) + 1 + depth,
                                sample_opt,
                                3,
                                &ch,
                            );
                            for (0..nch) |ci| {
                                if (f_len >= front.len) break;
                                const child_reach = deep_leaf_reach * ch[ci].prob;
                                if (ci > 0 and child_reach < 0.03) continue;
                                front[f_len] = .{
                                    .tok = ch[ci].tok,
                                    .parent = @intCast(lidx),
                                    .depth = depth,
                                    .reach = child_reach,
                                    .branch = 2,
                                    .used = false,
                                };
                                f_len += 1;
                            }
                        }
                    }
                }
            }

            while (out_len < limit) {
                var best_idx: ?usize = null;
                var best_reach: f32 = -1.0;
                for (0..f_len) |fi| {
                    if (front[fi].used) continue;
                    if (front[fi].reach > best_reach or
                        (front[fi].reach == best_reach and best_idx != null and front[fi].depth < front[best_idx.?].depth))
                    {
                        best_reach = front[fi].reach;
                        best_idx = fi;
                    }
                }
                const bi = best_idx orelse break;
                front[bi].used = true;
                const node = front[bi];

                const idx = out_len;
                sr.tree_tokens[idx] = node.tok;
                sr.tree_parents[idx] = node.parent;
                sr.tree_reach[idx] = node.reach;
                sr.held[idx] = node.tok;
                sr.conf[idx] = node.reach;
                out_len += 1;

                if (phase == 0 and node.depth + 1 == depth and node.branch == 0 and node.reach > deep_leaf_reach) {
                    deep_leaf_idx = idx;
                    deep_leaf_reach = node.reach;
                }

                const max_d_for_branch: u32 = if (node.branch == 2 and has_deep) deep_max_depth else depth;
                if (out_len < max_nodes and node.depth + 1 < max_d_for_branch) {
                    const next_step = node.depth + 1;
                    const use_deep = (node.branch == 2) and has_deep and (next_step < deep_max_depth);
                    const use_p2 = (!use_deep) and (node.branch == 1) and has_p2 and (next_step < p2_depth);
                    const cids_src = if (use_deep) deep_cids[next_step * topk_cands ..][0..topk_cands] else if (use_p2) p2_cids[next_step * topk_cands ..][0..topk_cands] else p1_cids[next_step * topk_cands ..][0..topk_cands];
                    const cvals_src = if (use_deep) deep_cvals[next_step * topk_cands ..][0..topk_cands] else if (use_p2) p2_cvals[next_step * topk_cands ..][0..topk_cands] else p1_cvals[next_step * topk_cands ..][0..topk_cands];
                    const cb_val = if (use_deep) conf_base_deep[next_step] else if (use_p2) conf_base_p2[next_step] else conf_base_p1[next_step];

                    var ch: [3]StepChild = undefined;
                    const nch = d.evalMarkovTopK(
                        node.tok,
                        cids_src,
                        cvals_src,
                        cb_val,
                        @as(u64, anchor_pos) + 1 + next_step,
                        sample_opt,
                        3,
                        &ch,
                    );
                    for (0..nch) |ci| {
                        if (f_len >= front.len) break;
                        const child_reach = node.reach * ch[ci].prob;
                        if (ci > 0 and child_reach < 0.03) continue;
                        front[f_len] = .{
                            .tok = ch[ci].tok,
                            .parent = @intCast(idx),
                            .depth = next_step,
                            .reach = child_reach,
                            .branch = node.branch,
                            .used = false,
                        };
                        f_len += 1;
                    }
                }
            }
        }
        d.last_propose_ms = total_ms;
        sr.held_len = out_len;
        sr.tree_len = out_len;
        return out_len;
    }
};

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn matRows(k: *const kernels.Kernels, exk: *const ek.Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseMat, y: Ref, part: Ref, K: u32, N: u32, rows: u32) void {
    switch (w) {
        .bf16 => |b| k.rows(e, x, .{ .buf = b }, y, part, false, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N }),
        .q8 => |q| exk.q8Rows(k, e, x, .{ .buf = q.q }, .{ .buf = q.s }, y, part, false, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N }),
        .q4 => |q| exk.q4Rows(k, e, x, .{ .buf = q.q }, .{ .buf = q.s }, y, part, false, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N }),
    }
}
