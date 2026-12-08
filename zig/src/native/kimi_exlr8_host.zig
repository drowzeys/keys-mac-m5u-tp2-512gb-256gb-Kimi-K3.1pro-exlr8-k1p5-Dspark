//! Kimi K3.1 Pro (EXLR8 v4 pmul1x-f16 K1.5/K2) native Metal server on one Mac or a two-Mac TP=2 TB5 MCDMA pair.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const family = @import("kimi_k3");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const be = lanes.backend;
const pr = tf.pair_rows;
const cache_fit = @import("cache_fit.zig");
const A = std.mem.Allocator;

const gpu_rows: u32 = 1024;
const window: u32 = family.backend.window;
const GiB: u64 = 1 << 30;

const CmdKind = enum(u32) {
    reset = 1,
    run = 2,
    advance = 3,
    run_one = 4,
    snap_save = 5,
    snap_restore = 6,
    snap_drop = 7,
    run_tree = 8,
    advance_tree = 9,
};

const Exlr8Snap = struct {
    id: u32,
    owner: *anyopaque,
    position: family.state.Stream,
    data: []u8,
    tokens: []const u32,
    logits: []const u16,
    dspark: ?family.dspark.Dspark.Snap = null,

    fn deinit(s: *Exlr8Snap, a: A) void {
        a.free(s.data);
        if (s.tokens.len > 0) a.free(s.tokens);
        if (s.logits.len > 0) a.free(s.logits);
        if (s.dspark) |*ds| ds.deinit(a);
        a.destroy(s);
    }

    fn charge(s: *const Exlr8Snap) u64 {
        const ds_bytes: u64 = if (s.dspark) |ds| ds.data.len else 0;
        return @sizeOf(Exlr8Snap) + s.data.len + s.tokens.len * 4 + s.logits.len * 2 + ds_bytes;
    }
};

const SnapPart = struct { buffer: mtl.Buffer, offset: usize, len: usize };

fn envU32(name: [*:0]const u8) ?u32 {
    const raw = platform.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u32, std.mem.span(raw), 10) catch null;
}

fn pairPartFn(ptr: *anyopaque) family.kernels.Ref {
    const p: *pr.Pair = @ptrCast(@alignCast(ptr));
    const r = p.part().ref;
    return .{ .buf = r.buf, .off = r.off };
}

fn pairRelayFn(ptr: *anyopaque, e: *mtl.ComputeEncoder, bytes: usize, use_spin: bool) family.exlr8_model.PairHooks.QueueTicket {
    const p: *pr.Pair = @ptrCast(@alignCast(ptr));
    const t = p.relaySeam(e, bytes, use_spin);
    return .{ .x = t.x, .send_off = t.send_off, .recv_off = t.recv_off, .sync_off = t.sync_off, .flag_off = t.flag_off, .spin = t.spin };
}

fn makePairHooks(p: *pr.Pair) family.exlr8_model.PairHooks {
    return .{
        .ptr = p,
        .rank = p.rank,
        .wbuf = p.wbuf,
        .partFn = pairPartFn,
        .relayFn = pairRelayFn,
    };
}

const SlotState = struct {
    stream: ?*lanes.Stream = null,
    start: u32 = 0,
    first: usize = 0,
    verified: usize = 0,
    pending_abs_pos: u32 = 0,
    pending_abs_row_off: u32 = 0,
    pending_abs_rows: u32 = 0,
    pending_abs_path: [16]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
};

// Measured 93-layer TP=2 (Mac A 512GB + Mac B 256GB, 4x TB5 MCDMA) forward latency by total rows (1..16 fast concurrent + int16 imad EXLR8 + templated shared_v + q4/q8_mma8/mma16 path).
const verify_window_max: u32 = 16;
/// Default 8 (measured fastest live); KIMI_VERIFY_WINDOW=9..16 opts into the 16-row mma16/Tree-16 verify path.
fn verifyWindow() u32 {
    const v = envU32("KIMI_VERIFY_WINDOW") orelse 8;
    return std.math.clamp(v, 2, verify_window_max);
}
const tp2_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 51.7 },
    .{ .width = 2, .ms = 72.5 },
    .{ .width = 3, .ms = 90.0 },
    .{ .width = 4, .ms = 106.0 },
    .{ .width = 5, .ms = 122.0 },
    .{ .width = 6, .ms = 137.0 },
    .{ .width = 7, .ms = 152.0 },
    .{ .width = 8, .ms = 166.0 },
    // 9..16 (KIMI_VERIFY_WINDOW > 8 only): scaled from the 5-layer local forward of each rank relative to
    // 8 rows (rank 0: 8.5 -> 10.3 / 12.1 / 14.8 ms at 9 / 12 / 16 rows; rank 1: 8.9 -> 10.4 / 15.7 ms).
    // Rows 9..16 take the mma16 dense kernels, which cost ~1.7x the mma8 ones, so width 9 is a step, not a slope.
    .{ .width = 9, .ms = 198.0 },
    .{ .width = 10, .ms = 207.0 },
    .{ .width = 11, .ms = 216.0 },
    .{ .width = 12, .ms = 231.0 },
    .{ .width = 13, .ms = 248.0 },
    .{ .width = 14, .ms = 265.0 },
    .{ .width = 15, .ms = 282.0 },
    .{ .width = 16, .ms = 300.0 },
};

const Exlr8Metal = struct {
    a: A,
    device: mtl.Device,
    queue: mtl.Queue,
    library: mtl.Library,
    k: family.kernels.Kernels,
    exk: family.exlr8_kernels.Exlr8Kernels,
    model: family.exlr8_model.Model,
    dspark: ?*family.dspark.Dspark,
    state: family.state.State,
    scratch: family.round.Scratch,
    exsc: family.exlr8_model.Exlr8Scratch,
    pair: ?*pr.Pair,
    slots: []SlotState,
    last: mtl.Buffer,
    resident: mtl.ResidencySet,
    values: []f32,
    words: std.ArrayList(u32) = .empty,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),
    last_gpu_ms: f64 = 0,
    use_tree: bool = true,
    /// Tree drafting only while the anchor position is below this (0 = always); linear chains past it.
    /// Default 2048: past the DSA top-2048 threshold linear chains measured faster (6-test DSA +13%, 14.5K agent turn 2 +6%).
    tree_max_pos: u32 = 2048,
    verify_w: u32 = 8,
    snaps: std.AutoHashMapUnmanaged(u32, *Exlr8Snap) = .empty,
    next_snap_id: u32 = 1,

    fn init(gpa: A, io: std.Io, dir: []const u8, speed_up: ?[]const u8, drafter_dir: ?[]const u8, streams: u32, capacity: u32) !*Exlr8Metal {
        const m = try gpa.create(Exlr8Metal);
        errdefer gpa.destroy(m);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const library = try mtl.Library.fromBytes(device, @import("kimi_metallib").bytes);
        errdefer library.deinit();
        var k = try family.kernels.Kernels.init(device, library);
        errdefer k.deinit();
        var exk = try family.exlr8_kernels.Exlr8Kernels.init(device, library);
        errdefer exk.deinit();

        var pair_opt: ?*pr.Pair = null;
        if (speed_up) |settings_path| {
            // Max single exchange: max(256 * 10752 * 4 = 11 MiB, 256 * 81920 * 2 = 40 MiB -> prefill only needs last row logits or 16 window rows = 2.6 MiB, so 12 MiB covers 256 MoE rows & 64 logit rows!)
            pair_opt = try pr.Pair.init(gpa, io, device, settings_path, @as(usize, gpu_rows) * 10752 * 4);
        }
        errdefer if (pair_opt) |p| p.deinit();

        const tp: u32 = if (pair_opt != null) 2 else 1;
        const my_rank: u32 = if (pair_opt) |p| p.rank else 0;
        const quant_q8 = (envU32("KIMI_DENSE_BF16") orelse 0) == 0;
        const quant_q4 = quant_q8 and (envU32("KIMI_DENSE_Q8") orelse 0) == 0;
        const layers_limit = envU32("KIMI_LAYERS");

        const t0 = std.Io.Timestamp.now(io, .awake);
        var model = try family.exlr8_model.Model.load(gpa, io, device, queue, &k, &exk, dir, .{
            .tp = tp,
            .rank = my_rank,
            .quant_q8 = quant_q8,
            .quant_q4 = quant_q4,
            .layers_limit = layers_limit,
            .verbose = true,
        });
        errdefer model.deinit();

        const c = model.c;
        const layer_ids = try gpa.alloc(u32, model.ready);
        defer gpa.free(layer_ids);
        for (layer_ids, 0..) |*li, i| li.* = @intCast(i);

        const local_kda_heads = c.kda_heads / tp;
        var state = try family.state.State.init(gpa, device, c, .{ .slots = streams, .log_rows = window, .max_ctx = capacity, .dsa_sparse = c.dsa != null }, layer_ids, local_kda_heads);
        errdefer state.deinit();
        var scratch = try family.round.Scratch.init(device, &c, gpu_rows);
        errdefer scratch.deinit();
        var exsc = try family.exlr8_model.Exlr8Scratch.init(device, &c, gpu_rows, model.slice.owned(), tp, capacity);
        errdefer exsc.deinit();

        const slots = try gpa.alloc(SlotState, streams);
        errdefer gpa.free(slots);
        @memset(slots, .{});

        var dspark_opt: ?*family.dspark.Dspark = null;
        if (my_rank == 0) if (drafter_dir) |ddir| {
            dspark_opt = try family.dspark.Dspark.load(gpa, io, device, queue, library, &exk, ddir, dir, &model.head.?, .{
                .streams = streams,
                .max_absorb_rows = gpu_rows,
                .use_q8 = (envU32("KIMI_DSPARK_Q4") orelse 0) == 0,
            });
        };
        errdefer if (dspark_opt) |d| d.deinit();

        const last = try device.buffer(@as(usize, streams) * c.vocab * 2, mtl.ResourceOptions.shared);
        errdefer last.deinit();
        const values = try gpa.alloc(f32, c.vocab);
        errdefer gpa.free(values);

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        // With Q4/Q8 hybrid dense (16.9 GiB) + MADV_DONTNEED on BF16 dense shards, BOTH 512 GB Mac A and 256 GB Mac B keep all 92 layers permanently wired with >50 GiB free!
        try model.buffers(&bufs, gpa, true);
        if (dspark_opt) |d| try d.appendBuffers(&bufs, gpa);
        try state.buffers(&bufs, gpa);
        try exsc.buffers(&bufs, gpa);
        inline for (@typeInfo(family.round.Scratch).@"struct".field_names, @typeInfo(family.round.Scratch).@"struct".field_types) |f, T| {
            if (T == mtl.Buffer) try bufs.append(gpa, @field(scratch, f));
        }
        try bufs.append(gpa, last);
        if (pair_opt) |p| try bufs.append(gpa, p.wbuf);

        const resident = try device.residencySet(bufs.items.len);
        errdefer resident.deinit();
        for (bufs.items) |b| resident.add(b);
        resident.commit();
        queue.addResidencySet(resident);

        // Warm up GPU residency set before signaling pair ready() so first request doesn't stall wiring 300+ GiB!
        {
            const wcb = queue.commandBuffer();
            const wenc = wcb.compute(.serial);
            wenc.end();
            wcb.commit();
            wcb.wait();
        }

        if (pair_opt) |p| try p.ready();
        const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
        std.log.info("kimi-exlr8 rank {d}/{d}: READY in {d:.1} s (dense {d:.1} GiB {s}, experts {d:.1} GiB, halves {d}..{d}, shared={any}, ctx={d}, streams={d})", .{
            my_rank,
            tp,
            secs,
            @as(f64, @floatFromInt(model.dense_bytes)) / (1 << 30),
            if (!quant_q8) "BF16" else if (quant_q4) "Q4/Q8" else "Q8",
            @as(f64, @floatFromInt(model.expert_bytes)) / (1 << 30),
            model.slice.half_lo,
            model.slice.half_hi,
            model.runs_shared,
            capacity,
            streams,
        });

        m.* = .{
            .a = gpa,
            .device = device,
            .queue = queue,
            .library = library,
            .k = k,
            .exk = exk,
            .model = model,
            .dspark = dspark_opt,
            .state = state,
            .scratch = scratch,
            .exsc = exsc,
            .pair = pair_opt,
            .slots = slots,
            .last = last,
            .resident = resident,
            .values = values,
            .use_tree = (dspark_opt != null) and ((envU32("KIMI_TREE") orelse 1) != 0),
            .tree_max_pos = envU32("KIMI_TREE_MAX_CTX") orelse 2048,
            .verify_w = verifyWindow(),
        };
        return m;
    }

    fn deinit(m: *Exlr8Metal) void {
        var sit = m.snaps.valueIterator();
        while (sit.next()) |sp| sp.*.deinit(m.a);
        m.snaps.deinit(m.a);
        m.queue.removeResidencySet(m.resident);
        m.resident.deinit();
        if (m.pair) |p| p.deinit();
        m.words.deinit(m.a);
        m.last.deinit();
        m.state.deinit();
        m.scratch.deinit();
        m.exsc.deinit();
        if (m.dspark) |d| d.deinit();
        m.model.deinit();
        m.exk.deinit();
        m.k.deinit();
        m.library.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.a.free(m.values);
        m.a.free(m.slots);
        m.a.destroy(m);
    }

    fn rank(m: *const Exlr8Metal) u32 {
        return if (m.pair) |p| p.rank else 0;
    }

    fn sendReset(m: *Exlr8Metal, slot: u32) !void {
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.append(m.a, slot);
            try p.send(@intFromEnum(CmdKind.reset), m.words.items);
        };
        m.state.reset(slot);
    }

    fn sendAdvance(m: *Exlr8Metal, slot: u32, start_pos: u32, rows: u32, commit: bool, kept: u32) !void {
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.appendSlice(m.a, &.{ slot, start_pos, rows, @intFromBool(commit), kept });
            try p.send(@intFromEnum(CmdKind.advance), m.words.items);
        };
        m.state.streams[slot].pos = start_pos;
        m.state.advance(slot, rows, commit, kept);
    }

    fn sendAdvanceTree(m: *Exlr8Metal, slot: u32, start_pos: u32, rows: u32, path: []const u32) !void {
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.appendSlice(m.a, &.{ slot, start_pos, rows, @intCast(path.len) });
            try m.words.appendSlice(m.a, path);
            try p.send(@intFromEnum(CmdKind.advance_tree), m.words.items);
        };
        try m.model.compactMla(m.queue, &m.exk, &m.state, slot, start_pos, path);
        m.state.streams[slot].pos = start_pos;
        m.state.advancePath(slot, rows, path);
    }

    fn sendRun(m: *Exlr8Metal, segments: []const family.round.Segment, ids: []const u32) !void {
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.append(m.a, @intCast(segments.len));
            for (segments) |s| try m.words.appendSlice(m.a, &.{ s.slot, s.rows, @intFromBool(s.commit) });
            try m.words.append(m.a, @intCast(ids.len));
            try m.words.appendSlice(m.a, ids);
            try p.send(@intFromEnum(CmdKind.run), m.words.items);
        };
        try m.runLocal(segments, ids);
    }

    fn sendRunTree(m: *Exlr8Metal, slot: u32, rows: u32, commit: bool, tree_base: u32, parents: []const i32, ids: []const u32) !void {
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.appendSlice(m.a, &.{ slot, rows, @intFromBool(commit), tree_base });
            for (parents) |par| try m.words.append(m.a, @bitCast(par));
            try m.words.appendSlice(m.a, ids);
            try p.send(@intFromEnum(CmdKind.run_tree), m.words.items);
        };
        try m.runLocalTree(slot, rows, commit, tree_base, parents, ids);
    }

    fn flushPendingAbsorb(m: *Exlr8Metal) !void {
        const d = m.dspark orelse return;
        for (m.slots, 0..) |*slot, i| {
            if (slot.pending_abs_rows > 0) {
                const rows = slot.pending_abs_rows;
                slot.pending_abs_rows = 0;
                try d.absorbPath(m.queue, &m.k, &m.exk, @intCast(i), slot.pending_abs_pos, slot.pending_abs_row_off, slot.pending_abs_path[0..rows]);
            }
        }
    }

    fn snapBound(m: *const Exlr8Metal, at: u32) u64 {
        const c = &m.model.c;
        const sz: u64 = @as(u64, m.state.heads) * c.kda_dim;
        const recurrent = sz * c.kda_dim * 4 + @as(u64, c.conv - 1) * 3 * sz * 2 + @as(u64, window) * sz * (3 * 4 + 3 * 2);
        const idx_dim: u64 = if (m.state.limits.dsa_sparse) (if (c.dsa) |d| d.dim else 128) else 0;
        const mla = @as(u64, at) * (c.kv_lora + c.rope + idx_dim) * 2;
        const ds_bytes: u64 = if (m.dspark) |d| d.snapBytes(at) else 0;
        return @sizeOf(Exlr8Snap) + @as(u64, at) * 4 + @as(u64, c.vocab) * 2 + recurrent * c.countKind(.kda) + mla * c.countKind(.mla) + ds_bytes;
    }

    fn snapParts(m: *const Exlr8Metal, slot: u32, position: family.state.Stream) ![]SnapPart {
        if (position.pos > m.state.limits.max_ctx or position.kept > m.state.limits.log_rows) return error.KimiSnapshotPosition;
        var out: std.ArrayList(SnapPart) = .empty;
        errdefer out.deinit(m.a);
        const c = &m.model.c;
        const sz: usize = @as(usize, m.state.heads) * c.kda_dim;
        const idx_dim: usize = if (c.dsa) |d| d.dim else 128;
        for (m.state.kda, m.state.mla, m.state.mla_idx) |maybe, mla, mla_idx| {
            if (maybe) |k| {
                const sizes = .{
                    .{ "S", sz * c.kda_dim * 4, sz * c.kda_dim * 4 },
                    .{ "conv", (c.conv - 1) * 3 * sz * 2, (c.conv - 1) * 3 * sz * 2 },
                    .{ "log_a", m.state.limits.log_rows * sz * 4, position.kept * sz * 4 },
                    .{ "log_k", m.state.limits.log_rows * sz * 4, position.kept * sz * 4 },
                    .{ "log_u", m.state.limits.log_rows * sz * 4, position.kept * sz * 4 },
                    .{ "log_x", m.state.limits.log_rows * 3 * sz * 2, position.kept * 3 * sz * 2 },
                };
                inline for (sizes) |entry| try out.append(m.a, .{ .buffer = @field(k, entry[0]), .offset = @as(usize, slot) * entry[1], .len = entry[2] });
            } else if (mla) |buffer| {
                const row = (c.kv_lora + c.rope) * 2;
                try out.append(m.a, .{ .buffer = buffer, .offset = @as(usize, slot) * m.state.limits.max_ctx * row, .len = @as(usize, position.pos) * row });
                if (mla_idx) |ibuf| {
                    const irow = idx_dim * 2;
                    try out.append(m.a, .{ .buffer = ibuf, .offset = @as(usize, slot) * m.state.limits.max_ctx * irow, .len = @as(usize, position.pos) * irow });
                }
            }
        }
        return out.toOwnedSlice(m.a);
    }

    fn saveLocalSnap(m: *Exlr8Metal, slot: u32, snap_id: u32, tokens: []const u32, save_rank0: bool) !*Exlr8Snap {
        const position = m.state.streams[slot];
        if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
        if (save_rank0 and tokens.len != position.pos) return error.KimiSnapshotPosition;
        const list = try m.snapParts(slot, position);
        defer m.a.free(list);
        var size: usize = 0;
        for (list) |p| size += p.len;
        const s = try m.a.create(Exlr8Snap);
        errdefer m.a.destroy(s);
        const data = try m.a.alloc(u8, size);
        errdefer m.a.free(data);
        const ids = if (save_rank0) try m.a.dupe(u32, tokens) else &.{};
        errdefer if (save_rank0) m.a.free(ids);
        const lg = if (save_rank0) try m.a.dupe(u16, m.logits(slot)) else &.{};
        errdefer if (save_rank0) m.a.free(lg);
        var ds_opt: ?family.dspark.Dspark.Snap = null;
        if (save_rank0) if (m.dspark) |d| {
            ds_opt = try d.saveSnap(m.a, slot);
        };
        errdefer if (ds_opt) |*ds| ds.deinit(m.a);
        var at: usize = 0;
        for (list) |p| {
            if (p.len > 0) @memcpy(data[at..][0..p.len], p.buffer.slice(u8, p.offset + p.len)[p.offset..]);
            at += p.len;
        }
        s.* = .{ .id = snap_id, .owner = m, .position = position, .data = data, .tokens = ids, .logits = lg, .dspark = ds_opt };
        const prev = try m.snaps.fetchPut(m.a, snap_id, s);
        if (prev) |kv| kv.value.deinit(m.a);
        return s;
    }

    fn restoreLocalSnap(m: *Exlr8Metal, slot: u32, s: *const Exlr8Snap, restore_rank0: bool) !void {
        if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
        if (s.position.pos > m.state.limits.max_ctx) return error.KimiSnapshotCapacity;
        const list = try m.snapParts(slot, s.position);
        defer m.a.free(list);
        var size: usize = 0;
        for (list) |p| size += p.len;
        if (size != s.data.len) return error.KimiSnapshotShape;
        var offset: usize = 0;
        for (list) |p| {
            if (p.len > 0) @memcpy(p.buffer.slice(u8, p.offset + p.len)[p.offset..], s.data[offset..][0..p.len]);
            offset += p.len;
        }
        if (restore_rank0) {
            @memcpy(m.logits(slot), s.logits);
            if (m.dspark) |d| {
                if (s.dspark) |*ds| d.restoreSnap(slot, ds) else d.reset(slot);
            }
        }
        m.state.streams[slot] = s.position;
    }

    fn saveSnap(m: *Exlr8Metal, slot: u32, tokens: []const u32) !*Exlr8Snap {
        try m.flushPendingAbsorb();
        const position = m.state.streams[slot];
        if (!m.healthy.load(.acquire) or tokens.len != position.pos) return error.KimiSnapshotPosition;
        const snap_id = m.next_snap_id;
        m.next_snap_id +%= 1;
        if (m.next_snap_id == 0) m.next_snap_id = 1;
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.appendSlice(m.a, &.{ slot, snap_id, position.pos, position.kept });
            try p.send(@intFromEnum(CmdKind.snap_save), m.words.items);
        };
        return try m.saveLocalSnap(slot, snap_id, tokens, true);
    }

    fn restoreSnap(m: *Exlr8Metal, slot: u32, s: *const Exlr8Snap, prompt: []const u32, at: u32) !void {
        if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
        if (at > m.state.limits.max_ctx or s.position.pos > m.state.limits.max_ctx) return error.KimiSnapshotCapacity;
        if (s.owner != @as(*anyopaque, @ptrCast(m)) or at != s.position.pos or at > prompt.len or
            !std.mem.eql(u32, prompt[0..at], s.tokens) or s.logits.len != m.model.c.vocab) return error.KimiSnapshotPrefix;
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.appendSlice(m.a, &.{ slot, s.id });
            try p.send(@intFromEnum(CmdKind.snap_restore), m.words.items);
        };
        try m.restoreLocalSnap(slot, s, true);
    }

    fn dropSnap(m: *Exlr8Metal, s: *Exlr8Snap) void {
        const snap_id = s.id;
        _ = m.snaps.remove(snap_id);
        if (m.pair) |p| if (p.rank == 0 and m.healthy.load(.acquire) and !p.failed()) {
            m.words.clearRetainingCapacity();
            m.words.append(m.a, snap_id) catch {};
            if (m.words.items.len == 1) p.send(@intFromEnum(CmdKind.snap_drop), m.words.items) catch {};
        };
        s.deinit(m.a);
    }

    fn runLocal(m: *Exlr8Metal, segments: []const family.round.Segment, ids: []const u32) !void {
        if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
        for (ids) |id| if (id >= m.model.c.vocab) return error.KimiTokenOutOfRange;
        try m.flushPendingAbsorb();
        try m.scratch.load(&m.state, segments, ids);
        const ph: ?family.exlr8_model.PairHooks = if (m.pair) |p| makePairHooks(p) else null;
        const tap_opt: ?family.exlr8_model.TapOut = if (m.dspark) |d| d.tapOut() else null;
        // Keep decode/verify (rows <= 16) in 1 command buffer for max tok/s; split prefill into 12-layer command buffers well under Apple's ~8s GPU watchdog.
        const chunk_layers: u32 = if (ids.len <= 16) 96 else blk: {
            const n = envU32("KIMI_CHUNK_LAYERS") orelse 12;
            break :blk if (n == 0) 12 else n;
        };
        const gpu_s = m.model.runForwardWithTaps(m.queue, &m.k, &m.exk, &m.scratch, &m.exsc, &m.state, ph, chunk_layers, tap_opt) catch |err| {
            m.healthy.store(false, .release);
            return err;
        };
        if (m.pair) |p| if (p.failed()) {
            std.log.err("kimi-exlr8 rank {d}: pair failed after rows={d} (broken={any}, gaveUp={d})", .{ p.rank, ids.len, p.broken.load(.acquire), p.gaveUp() });
            m.healthy.store(false, .release);
            return error.PairLinkFailed;
        };
        m.last_gpu_ms = gpu_s * 1e3;
    }

    fn runLocalTree(m: *Exlr8Metal, slot: u32, rows: u32, commit: bool, tree_base: u32, parents: []const i32, ids: []const u32) !void {
        if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
        for (ids) |id| if (id >= m.model.c.vocab) return error.KimiTokenOutOfRange;
        try m.flushPendingAbsorb();
        try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = commit }}, ids);
        const ph: ?family.exlr8_model.PairHooks = if (m.pair) |p| makePairHooks(p) else null;
        const tap_opt: ?family.exlr8_model.TapOut = if (m.dspark) |d| d.tapOut() else null;
        const gpu_s = m.model.runForwardTree(
            m.queue,
            &m.k,
            &m.exk,
            &m.scratch,
            &m.exsc,
            &m.state,
            ph,
            96,
            tap_opt,
            .{ .parents = parents, .tree_base = tree_base },
        ) catch |err| {
            m.healthy.store(false, .release);
            return err;
        };
        if (m.pair) |p| if (p.failed()) {
            std.log.err("kimi-exlr8 rank {d}: pair failed after tree rows={d} (broken={any}, gaveUp={d})", .{ p.rank, ids.len, p.broken.load(.acquire), p.gaveUp() });
            m.healthy.store(false, .release);
            return error.PairLinkFailed;
        };
        m.last_gpu_ms = gpu_s * 1e3;
    }

    fn followLoop(m: *Exlr8Metal) !void {
        const p = m.pair orelse return;
        var cmd_words: std.ArrayList(u32) = .empty;
        defer cmd_words.deinit(m.a);
        var segs: [8]family.round.Segment = undefined;
        while (try p.next(m.a, &cmd_words)) |raw_kind| {
            const kind = std.enums.fromInt(CmdKind, raw_kind) orelse return error.CommandOutOfStep;
            const w = cmd_words.items;
            switch (kind) {
                .reset => {
                    if (w.len != 1) return error.CommandOutOfStep;
                    m.state.reset(w[0]);
                },
                .advance => {
                    if (w.len != 5) return error.CommandOutOfStep;
                    m.state.streams[w[0]].pos = w[1];
                    m.state.advance(w[0], w[2], w[3] != 0, w[4]);
                },
                .run => {
                    if (w.len < 2) return error.CommandOutOfStep;
                    const nseg = w[0];
                    if (nseg == 0 or nseg > 8 or w.len < 1 + 3 * nseg + 1) return error.CommandOutOfStep;
                    for (0..nseg) |j| {
                        segs[j] = .{ .slot = w[1 + 3 * j], .rows = w[1 + 3 * j + 1], .commit = w[1 + 3 * j + 2] != 0 };
                    }
                    const nids = w[1 + 3 * nseg];
                    const ids_off = 2 + 3 * nseg;
                    if (w.len != ids_off + nids) return error.CommandOutOfStep;
                    try m.runLocal(segs[0..nseg], w[ids_off..][0..nids]);
                },
                .run_one => {
                    if (w.len != 2) return error.CommandOutOfStep;
                    try m.runLocal(&.{.{ .slot = w[0], .rows = 1, .commit = true }}, &.{w[1]});
                    m.state.advance(w[0], 1, true, 1);
                },
                .snap_save => {
                    if (w.len != 4) return error.CommandOutOfStep;
                    const slot = w[0];
                    const snap_id = w[1];
                    const pos = w[2];
                    const kept = w[3];
                    if (m.state.streams[slot].pos != pos or m.state.streams[slot].kept != kept) return error.KimiSnapshotPosition;
                    _ = try m.saveLocalSnap(slot, snap_id, &.{}, false);
                },
                .snap_restore => {
                    if (w.len != 2) return error.CommandOutOfStep;
                    const slot = w[0];
                    const snap_id = w[1];
                    const snap = m.snaps.get(snap_id) orelse return error.KimiSnapshotPrefix;
                    try m.restoreLocalSnap(slot, snap, false);
                },
                .snap_drop => {
                    if (w.len != 1) return error.CommandOutOfStep;
                    if (m.snaps.fetchRemove(w[0])) |kv| kv.value.deinit(m.a);
                },
                .run_tree => {
                    if (w.len < 4) return error.CommandOutOfStep;
                    const slot = w[0];
                    const rows = w[1];
                    const commit = w[2] != 0;
                    const tree_base = w[3];
                    if (rows == 0 or rows > 16 or w.len != 4 + 2 * rows) return error.CommandOutOfStep;
                    var parents: [16]i32 = undefined;
                    for (0..rows) |r| parents[r] = @bitCast(w[4 + r]);
                    const ids_slice = w[4 + rows ..][0..rows];
                    try m.runLocalTree(slot, rows, commit, tree_base, parents[0..rows], ids_slice);
                },
                .advance_tree => {
                    if (w.len < 4) return error.CommandOutOfStep;
                    const slot = w[0];
                    const start_pos = w[1];
                    const rows = w[2];
                    const path_len = w[3];
                    if (path_len == 0 or path_len > 16 or w.len != 4 + path_len) return error.CommandOutOfStep;
                    const path_slice = w[4..][0..path_len];
                    try m.model.compactMla(m.queue, &m.exk, &m.state, slot, start_pos, path_slice);
                    m.state.streams[slot].pos = start_pos;
                    m.state.advancePath(slot, rows, path_slice);
                },
            }
        }
    }

    fn facts(m: *const Exlr8Metal) lanes.Model {
        if (m.dspark != null) {
            return .{
                .exact_width = m.verify_w,
                .hidden_rows = true,
                .batch_rows = gpu_rows,
                .max_streams = @intCast(m.slots.len),
                .streams_exact = true,
                .copy_drafts = true,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .fixed_draft_block = true,
                .drafts = m.verify_w - 1,
                .mtp_step_ms = 3.6 / @as(f64, @min(m.verify_w - 1, 7)),
                .draft_probabilities = true,
                .plain_guard = true,
                .window_costs = tp2_window_costs[0..m.verify_w],
                .shared_costs = tp2_window_costs[0..m.verify_w],
            };
        }
        return .{ .exact_width = m.verify_w, .hidden_rows = true, .batch_rows = gpu_rows, .max_streams = @intCast(m.slots.len), .streams_exact = true, .copy_drafts = true, .window_costs = &tp2_window_costs, .shared_costs = &tp2_window_costs };
    }

    fn backend(m: *Exlr8Metal) be.Backend {
        return .{ .ptr = m, .chunk_invariant = true, .vtable = &.{
            .prefill = prefill,
            .prefill_step = step,
            .reports_fill = true,
            .first = first,
            .first_masked = firstMasked,
            .queue = queueOne,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .held = held,
            .tree = treeFn,
            .probabilities = probabilities,
            .release = release,
        } };
    }

    fn self(ptr: *anyopaque) *Exlr8Metal {
        return @ptrCast(@alignCast(ptr));
    }

    fn find(m: *Exlr8Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownKimiStream;
    }

    fn logits(m: *Exlr8Metal, slot: u32) []u16 {
        const v = m.model.c.vocab;
        return m.last.slice(u16, m.slots.len * v)[@as(usize, slot) * v ..][0..v];
    }

    fn storeLast(m: *Exlr8Metal, slot: u32, row: usize) void {
        const v = m.model.c.vocab;
        @memcpy(m.logits(slot), m.scratch.logits.slice(u16, (row + 1) * v)[row * v ..]);
    }

    fn acquire(m: *Exlr8Metal, s: *lanes.Stream) !u32 {
        if (m.rank() != 0) return error.FollowsPeer;
        if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
        const cap = m.state.limits.max_ctx;
        if (s.prompt_len == 0 or s.prompt_len > cap or s.max_new > cap - s.prompt_len) return error.KimiContextLimit;
        if (s.images.len > 0 or s.embedding != null) return error.KimiTextOnly;
        if (s.logprobs != null or s.prompt_logprobs != null) return error.KimiLogprobsUnsupported;
        for (s.prompt()) |id| if (id >= m.model.c.vocab) return error.KimiTokenOutOfRange;
        for (m.slots, 0..) |*slot, i| if (slot.stream == null) {
            try m.sendReset(@intCast(i));
            if (m.dspark) |d| d.reset(@intCast(i));
            slot.* = .{ .stream = s };
            errdefer slot.* = .{};
            if (s.reuse.saved) |ptr| {
                const snap: *const Exlr8Snap = @ptrCast(@alignCast(ptr));
                try m.restoreSnap(@intCast(i), snap, s.prompt(), @intCast(s.reuse.at));
            }
            s.cached = m.state.streams[i].pos;
            s.fill_at.store(m.state.streams[i].pos, .release);
            return @intCast(i);
        };
        return error.KimiNoStreamSlot;
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = self(ptr);
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.state.streams[slot].pos;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(pos);
            return error.Cancelled;
        }
        if (pos == s.prompt_len) return true;
        // Prefill computes lm_head on the last row only (160 KiB), so full 256-row chunks fit easily in pair slot_bytes!
        const cap_rows: u32 = gpu_rows;
        var end = @min(s.prompt_len, pos + @min(cap_rows, if (max_rows == 0) cap_rows else max_rows));
        for (s.chunks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        for (s.reuse.marks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        const rows: u32 = @intCast(end - pos);
        try m.sendRun(&.{.{ .slot = slot, .rows = rows, .commit = true }}, s.prompt()[pos..end]);
        if (m.dspark) |d| try d.absorb(m.queue, &m.k, &m.exk, slot, pos, 0, rows);
        lanes.prefill_widths.completed(m.a, s, rows);
        m.storeLast(slot, rows - 1);
        try m.sendAdvance(slot, pos, rows, true, rows);
        s.fill_at.store(@intCast(end), .release);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        return end == s.prompt_len;
    }

    fn draw(m: *Exlr8Metal, s: *lanes.Stream, logits_: []const u16, pos: u64, mask: []const u32) !u32 {
        for (logits_, m.values, 0..) |bits, *out, i| {
            out.* = @bitCast(@as(u32, bits) << 16);
            if (mask.len > 0 and !lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
        }
        if (s.sampling) |sample| if (sample.temperature > 0)
            return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
        return greedy(m.values);
    }

    fn answer(m: *Exlr8Metal, token: u32) !u64 {
        m.next = try std.math.add(u64, m.next, 1);
        m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
        return m.next;
    }

    fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
        return firstMasked(ptr, s, pos, &.{});
    }

    fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
        const m = self(ptr);
        const slot = try m.find(s);
        if (pos != m.state.streams[slot].pos) return error.KimiPosition;
        return m.answer(try m.draw(s, m.logits(slot), pos, mask));
    }

    fn sendRunOne(m: *Exlr8Metal, slot: u32, token: u32) !void {
        if (m.pair) |p| if (p.rank == 0) {
            m.words.clearRetainingCapacity();
            try m.words.appendSlice(m.a, &.{ slot, token });
            try p.send(@intFromEnum(CmdKind.run_one), m.words.items);
        };
        try m.runLocal(&.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token});
        m.state.advance(slot, 1, true, 1);
    }

    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = self(ptr);
        const slot = try m.find(s);
        if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.KimiPosition;
        const token = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        try m.sendRunOne(slot, token);
        if (m.dspark != null) {
            m.slots[slot].pending_abs_pos = @intCast(pos - 1);
            m.slots[slot].pending_abs_row_off = 0;
            m.slots[slot].pending_abs_rows = 1;
            m.slots[slot].pending_abs_path[0] = 0;
        }
        const is_greedy = if (s.sampling) |sm| sm.temperature <= 0 else true;
        if (is_greedy) {
            return m.answer(m.scratch.tokens.slice(u32, 1)[0]);
        }
        return m.answer(try m.draw(s, m.scratch.logits.slice(u16, m.model.c.vocab), pos, &.{}));
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        const m = self(ptr);
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.KimiStaleDraw;
        return value.token;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = self(ptr);
        if (windows.len != out.len or windows.len > m.slots.len) return error.KimiWindow;

        // Branching speculative tree path (single-stream Tree-KDA + Tree-MLA / Tree-DSA)
        if (windows.len == 1 and windows[0].parents != null) {
            const w = windows[0];
            const o = out[0];
            const parents = w.parents.?;
            const n = w.rows();
            if (n == 0 or n > window or parents.len != n or parents[0] != -1 or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n) return error.KimiWindow;
            const slot = try m.find(w.stream);
            const base_pos = m.state.streams[slot].pos;
            var depths: [16]u32 = undefined;
            depths[0] = 0;
            if (w.positions[0] != @as(u64, base_pos) + 1) return error.KimiPosition;
            for (1..n) |r| {
                const par = parents[r];
                if (par < 0 or par >= @as(i32, @intCast(r))) return error.KimiWindow;
                depths[r] = depths[@intCast(par)] + 1;
                if (w.positions[r] != @as(u64, base_pos) + depths[r] + 1) return error.KimiPosition;
            }
            var ids: [16]u32 = undefined;
            ids[0] = w.pending;
            if (w.held > 0) {
                const d = m.dspark orelse return error.KimiNoDraftHead;
                const hs = d.heldSlice(slot);
                if (w.held > hs.len) return error.KimiWindow;
                @memcpy(ids[1..][0..w.held], hs[0..w.held]);
                @memcpy(o.drafts[0..w.held], hs[0..w.held]);
            }
            if (w.tokens.len > 0) {
                @memcpy(ids[1 + w.held ..][0..w.tokens.len], w.tokens);
                @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            }
            m.slots[slot].start = base_pos;
            m.slots[slot].first = 0;
            m.slots[slot].verified = n;
            try m.sendRunTree(slot, @intCast(n), false, base_pos, parents, ids[0..n]);

            const vocab = m.model.c.vocab;
            const all = m.scratch.logits.slice(u16, n * vocab);
            const gpu_toks = m.scratch.tokens.slice(u32, n);
            const words_n = (vocab + 31) / 32;
            const is_greedy = if (w.stream.sampling) |sm| sm.temperature <= 0 else true;
            for (o.sampled, 0..) |*sampled, r| {
                const mask = if (w.masks.len >= (r + 1) * words_n) w.masks[r * words_n ..][0..words_n] else &.{};
                if (is_greedy and mask.len == 0) {
                    sampled.* = gpu_toks[r];
                } else {
                    sampled.* = try m.draw(w.stream, all[r * vocab ..][0..vocab], w.positions[r], mask);
                }
            }
            // Provisionally advance root [0]; lanes.Engine always calls keep() right after for tree windows.
            m.storeLast(slot, 0);
            try m.sendAdvance(slot, base_pos, @intCast(n), false, 1);
            if (m.dspark != null) {
                m.slots[slot].pending_abs_pos = base_pos;
                m.slots[slot].pending_abs_row_off = 0;
                m.slots[slot].pending_abs_rows = 1;
                m.slots[slot].pending_abs_path[0] = 0;
            }
            return;
        }

        var segments: [8]family.round.Segment = undefined;
        var ids: [gpu_rows]u32 = undefined;
        var total: usize = 0;
        for (windows, out, 0..) |w, o, i| {
            const n = w.rows();
            if (n > window or total + n > gpu_rows or w.parents != null or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n) return error.KimiWindow;
            const slot = try m.find(w.stream);
            for (segments[0..i]) |s| if (s.slot == slot) return error.KimiWindow;
            for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.KimiPosition;
            segments[i] = .{ .slot = slot, .rows = @intCast(n), .commit = false };
            ids[total] = w.pending;
            if (w.held > 0) {
                const d = m.dspark orelse return error.KimiNoDraftHead;
                const hs = d.heldSlice(slot);
                if (w.held > hs.len) return error.KimiWindow;
                @memcpy(ids[total + 1 ..][0..w.held], hs[0..w.held]);
                @memcpy(o.drafts[0..w.held], hs[0..w.held]);
            }
            if (w.tokens.len > 0) {
                @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
                @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            }
            m.slots[slot].start = m.state.streams[slot].pos;
            m.slots[slot].first = total;
            m.slots[slot].verified = n;
            total += n;
        }
        try m.sendRun(segments[0..windows.len], ids[0..total]);
        const vocab = m.model.c.vocab;
        const all = m.scratch.logits.slice(u16, total * vocab);
        const gpu_toks = m.scratch.tokens.slice(u32, total);
        const words_n = (vocab + 31) / 32;
        for (windows, out, segments[0..windows.len]) |w, o, segment| {
            const is_greedy = if (w.stream.sampling) |sm| sm.temperature <= 0 else true;
            for (o.sampled, 0..) |*sampled, r| {
                const row = m.slots[segment.slot].first + r;
                const mask = if (w.masks.len >= (r + 1) * words_n) w.masks[r * words_n ..][0..words_n] else &.{};
                if (is_greedy and mask.len == 0) {
                    sampled.* = gpu_toks[row];
                } else {
                    sampled.* = try m.draw(w.stream, all[row * vocab ..][0..vocab], w.positions[r], mask);
                }
            }
            m.storeLast(segment.slot, m.slots[segment.slot].first + o.sampled.len - 1);
            // Publish full window provisionally (keep rolls back if partial)
            try m.sendAdvance(segment.slot, m.slots[segment.slot].start, @intCast(m.slots[segment.slot].verified), false, @intCast(o.sampled.len));
            if (m.dspark != null) {
                m.slots[segment.slot].pending_abs_pos = m.slots[segment.slot].start;
                m.slots[segment.slot].pending_abs_row_off = @intCast(m.slots[segment.slot].first);
                m.slots[segment.slot].pending_abs_rows = @intCast(o.sampled.len);
                for (0..o.sampled.len) |ri| m.slots[segment.slot].pending_abs_path[ri] = @intCast(ri);
            }
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const m = self(ptr);
        if (windows.len != paths.len) return error.KimiWindow;
        for (windows, paths) |w, path| {
            const slot = try m.find(w.stream);
            if (path.len == 0 or path.len > w.rows() or path.len > 16 or m.slots[slot].verified != w.rows() or path[0] != 0) return error.KimiWindow;
            for (1..path.len) |i| if (path[i] <= path[i - 1] or path[i] >= w.rows()) return error.KimiWindow;
        }
        for (windows, paths) |w, path| {
            const slot = try m.find(w.stream);
            m.storeLast(slot, m.slots[slot].first + path[path.len - 1]);
            var noncontig = false;
            for (path, 0..) |p, i| {
                if (p != i) {
                    noncontig = true;
                    break;
                }
            }
            if (noncontig) {
                try m.sendAdvanceTree(slot, m.slots[slot].start, @intCast(m.slots[slot].verified), path);
            } else {
                try m.sendAdvance(slot, m.slots[slot].start, @intCast(m.slots[slot].verified), false, @intCast(path.len));
            }
            if (m.dspark != null) {
                m.slots[slot].pending_abs_rows = @intCast(path.len);
                @memcpy(m.slots[slot].pending_abs_path[0..path.len], path);
            }
            m.slots[slot].verified = 0;
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const m = self(ptr);
        const d = m.dspark orelse {
            for (requests) |r| if (r.depth != 0) return error.KimiNoDraftHead;
            return;
        };
        for (requests) |r| {
            const slot = try m.find(r.stream);
            var abs_pos = m.slots[slot].pending_abs_pos;
            const abs_row_off = m.slots[slot].pending_abs_row_off;
            var abs_rows = m.slots[slot].pending_abs_rows;
            var abs_path_buf: [16]u32 = m.slots[slot].pending_abs_path;
            if (r.rows) |kept_rows| {
                if (abs_rows > 0) {
                    abs_pos = @intCast(r.start);
                    abs_rows = @intCast(kept_rows.len);
                    @memcpy(abs_path_buf[0..kept_rows.len], kept_rows);
                }
            }
            m.slots[slot].pending_abs_rows = 0;

            if (r.depth == 0) {
                if (abs_rows > 0) try d.absorbPath(m.queue, &m.k, &m.exk, slot, abs_pos, abs_row_off, abs_path_buf[0..abs_rows]);
                d.clearHeld(slot);
                continue;
            }
            const anchor_tok: u32 = if (r.rows != null)
                r.follow[r.follow.len - 1]
            else switch (r.first orelse return error.KimiNoFirstToken) {
                .value => |id| id,
                .handle => |h| try read(ptr, h),
            };
            const anchor_pos: u32 = m.state.streams[slot].pos;
            const sample_opt: ?family.dspark.SampleOpts = if (r.stream.sampling) |sm|
                if (sm.temperature > 0) .{ .temperature = @floatCast(sm.temperature), .seed = sm.seed, .uniformFn = lanes.sampling.uniform } else null
            else
                null;
            // Past KIMI_TREE_MAX_CTX (default 2048, the DSA top-k threshold; 0 = always tree) rounds verify linear chains;
            // the linear propose leaves tree_len = 0, so treeFn hands the engine no tree for that round.
            const tree_now = m.use_tree and (m.tree_max_pos == 0 or anchor_pos < m.tree_max_pos);
            const prop_depth: u32 = if (tree_now) @min(r.depth, m.verify_w - 1) else @min(r.depth, d.c.block_size);
            if (tree_now) {
                _ = try d.absorbAndProposeTree(
                    m.queue,
                    &m.k,
                    &m.exk,
                    &m.model.head.?,
                    slot,
                    abs_pos,
                    abs_row_off,
                    abs_path_buf[0..abs_rows],
                    anchor_tok,
                    anchor_pos,
                    prop_depth,
                    sample_opt,
                );
            } else {
                const eff_off = if (abs_rows > 0) d.compactTapsInPlace(abs_row_off, abs_path_buf[0..abs_rows]) else 0;
                _ = try d.absorbAndPropose(
                    m.queue,
                    &m.k,
                    &m.exk,
                    &m.model.head.?,
                    slot,
                    abs_pos,
                    eff_off,
                    abs_rows,
                    anchor_tok,
                    anchor_pos,
                    prop_depth,
                    sample_opt,
                );
            }
        }
    }

    fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const m = self(ptr);
        const d = m.dspark orelse {
            if (out.len != 0) return error.KimiNoDraftHead;
            return;
        };
        const slot = try m.find(s);
        const hs = d.heldSlice(slot);
        if (out.len > hs.len) return error.KimiWindow;
        @memcpy(out, hs[0..out.len]);
    }

    fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const m = self(ptr);
        if (!m.use_tree) return null;
        const d = m.dspark orelse return null;
        const slot = m.find(s) catch return null;
        const n = d.treeLen(slot);
        if (n == 0) return null;
        const toks = try gpa.dupe(u32, d.treeTokensSlice(slot));
        errdefer gpa.free(toks);
        const pars = try gpa.dupe(i32, d.treeParentsSlice(slot));
        return .{ .count = n, .tokens = toks, .parents = pars };
    }

    fn probabilities(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
        const m = self(ptr);
        const d = m.dspark orelse return false;
        const slot = m.find(s) catch return false;
        if (d.treeLen(slot) > 0) {
            const reach = d.treeReachSlice(slot);
            if (out.len > reach.len) return false;
            for (out, reach[0..out.len]) |*p, r| p.* = @as(f64, r);
            return true;
        }
        const conf = d.confSlice(slot);
        if (out.len > conf.len) return false;
        var reach: f64 = 1.0;
        for (out, 0..) |*p, i| {
            reach *= @as(f64, conf[i]);
            p.* = reach;
        }
        return true;
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = self(ptr);
        const slot = m.find(s) catch return;
        m.sendReset(slot) catch {};
        if (m.dspark) |d| d.reset(slot);
        m.slots[slot] = .{};
    }
};

fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

const Host = struct {
    a: A,
    metal: *Exlr8Metal,
    cache: ?api.prompt_cache.Store = null,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    follower: ?std.Thread = null,
    started: bool = false,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.stop();
        if (h.cache) |*store| store.deinit();
        if (h.follower) |th| {
            if (h.metal.pair) |p| p.stopFollowing();
            th.join();
        }
        h.core.deinit();
        h.config.deinit(h.a);
        h.metal.deinit();
        h.a.destroy(h);
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.metal.pair) |p| if (p.failed()) return false;
        return h.metal.healthy.load(.acquire);
    }

    fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
        return cache_fit.hostMemory(0, reset_peak);
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.snapBound(at);
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.KimiSnapshotOwner));
        const m = h.metal;
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.KimiSnapshotPosition;
        const saved = try m.saveSnap(slot, stream.prompt()[0..at]);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.KimiSnapshotOwner));
        const snap: *const Exlr8Snap = @ptrCast(@alignCast(saved));
        const m = h.metal;
        const slot = m.find(stream) catch try m.acquire(stream);
        try m.restoreSnap(slot, snap, stream.prompt(), @intCast(stream.reuse.at));
    }

    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *Exlr8Snap = @ptrCast(@alignCast(saved));
        h.metal.dropSnap(snap);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const Exlr8Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

fn followThread(h: *Host) void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    h.metal.followLoop() catch |err| {
        h.metal.healthy.store(false, .release);
        std.log.err("kimi-exlr8 rank 1: following rank 0 ended: {s}", .{@errorName(err)});
    };
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.FollowsPeer => "this Mac is rank 1 of the Kimi K3.1 EXLR8 pair: send requests to rank 0",
        error.K31ContextLimit => family.config.dsa_config.limit_message,
        error.KimiContextLimit => "Kimi: prompt plus reply exceeds configured --context",
        error.KimiSnapshotCapacity => "Kimi: cached prompt state exceeds configured --context",
        error.KimiSnapshotPrefix => "Kimi: cached prompt state does not match this prompt or engine",
        else => null,
    };
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (o.lanes == 0 or o.lanes > 8) {
        problem.* = "Kimi EXLR8: --parallel must be 1 through 8";
        return null;
    }
    const capacity: i64 = o.context orelse 16384;
    if (capacity < 1 or capacity > 1048576) {
        problem.* = "Kimi EXLR8: --context must be 1 through 1048576";
        return null;
    }
    const cache_bytes: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(@max(0.0, g) * @as(f64, GiB)) else 8 * GiB;

    const drafter_dir = if (o.drafts) o.drafter else null;
    const metal = Exlr8Metal.init(gpa, io, o.dir, o.speed_up, drafter_dir, o.lanes, @intCast(capacity)) catch |err| {
        if (err == error.OutOfMemory) return err;
        problem.* = try std.fmt.allocPrint(a, "Kimi EXLR8: failed to open {s} ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    errdefer metal.deinit();

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);

    var facts = metal.facts();
    facts.copy_drafts = o.drafts;
    const use_cache = metal.rank() == 0 and cache_bytes > 0;
    h.a = gpa;
    h.metal = metal;
    h.cache = null;
    h.config = try lanes.Config.init(gpa, facts, metal.verify_w, metal.verify_w - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .benchmark_ranks = if (metal.pair != null) 2 else 1,
        .name = "kimi_k31_exlr8",
        .lanes = o.lanes,
        .context_window = @intCast(capacity),
        .prefill_step = gpu_rows,
        .structures = false,
        .thinking_budget = false,
        .reasoning = true,
        .prompt_cache = use_cache,
        .warm_turns = use_cache,
        .plain_only = !o.drafts,
        .draft_sources = .{ .drafter = if (metal.dspark != null) .{ .kind = "DSpark", .name = o.drafter_name orelse drafter_dir.? } else null },
    });
    h.host.info_.answer_limit = false;
    h.host.info_.loop_guard = false;
    h.host.explain = .{ .text = words };
    h.host.memory = .{ .ctx = h, .read = Host.readMemory };
    h.host.health = .{ .ctx = h, .read = Host.healthy };
    if (use_cache) {
        h.cache = api.prompt_cache.Store.init(
            gpa,
            .{ .ptr = h, .vtable = &.{ .bytes = Host.snapBytes, .save = Host.snapSave, .restore = Host.snapRestore, .drop = Host.snapDrop, .charged = Host.snapCharge } },
            .{ .chunk = gpu_rows, .min_prompt = 0, .warm = .on, .repeat_min = 1 },
            cache_bytes,
        );
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache_capacity = .{ .budget_bytes = cache_bytes, .minimum_state_bytes = Host.snapBytes(h, 1) };
    }
    errdefer if (h.cache) |*store| store.deinit();
    h.follower = null;
    h.started = false;

    try h.host.start();
    h.started = true;
    errdefer h.host.stop();

    if (metal.rank() == 1) {
        h.follower = try std.Thread.spawn(.{ .stack_size = 16 << 20 }, followThread, .{h});
    }
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}
