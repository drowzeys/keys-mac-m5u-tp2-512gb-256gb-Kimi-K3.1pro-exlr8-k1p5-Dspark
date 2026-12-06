//! Full 93-layer TP=2 Kimi K3.1 Pro EXLR8 coherence, warm decode, and optional DSpark speculative benchmark.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const k3 = @import("kimi_k3");
const pr = @import("tensorfold").pair_rows;

fn pairPartFn(ptr: *anyopaque) k3.kernels.Ref {
    const p: *pr.Pair = @ptrCast(@alignCast(ptr));
    const r = p.part().ref;
    return .{ .buf = r.buf, .off = r.off };
}

fn pairRelayFn(ptr: *anyopaque, e: *mtl.ComputeEncoder, bytes: usize, use_spin: bool) k3.exlr8_model.PairHooks.QueueTicket {
    const p: *pr.Pair = @ptrCast(@alignCast(ptr));
    const t = p.relaySeam(e, bytes, use_spin);
    return .{ .x = t.x, .send_off = t.send_off, .recv_off = t.recv_off, .sync_off = t.sync_off, .flag_off = t.flag_off, .spin = t.spin };
}

fn envBool(name: [*:0]const u8) bool {
    const raw = platform.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), "1");
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);

    const settings_path = args[1];
    const model_dir = args[2];
    const nlayers: u32 = if (args.len > 3) try std.fmt.parseInt(u32, args[3], 10) else 93;
    const steps: u32 = if (args.len > 4) try std.fmt.parseInt(u32, args[4], 10) else 32;

    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(gpa);
    if (args.len > 5) {
        var it = std.mem.splitScalar(u8, args[5], ',');
        while (it.next()) |tok| {
            if (tok.len > 0) try prompt_ids.append(gpa, try std.fmt.parseInt(u32, tok, 10));
        }
    } else {
        try prompt_ids.append(gpa, 163584);
    }

    const drafter_arg: ?[]const u8 = if (args.len > 6 and args[6].len > 0 and !std.mem.eql(u8, args[6], "none")) args[6] else null;
    const draft_depth: u32 = if (args.len > 7) try std.fmt.parseInt(u32, args[7], 10) else 7;
    const dspark_mode = args.len > 6 and args[6].len > 0; // both ranks pass arg6 (rank0=dir, rank1="peer" or dir)

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, @import("kimi_metallib").bytes);
    defer lib.deinit();
    var k = try k3.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var exk = try k3.exlr8_kernels.Exlr8Kernels.init(device, lib);
    defer exk.deinit();

    const p = try pr.Pair.init(gpa, io, device, settings_path, 256 * 10752 * 4);
    defer p.deinit();

    const t0 = std.Io.Timestamp.now(io, .awake);
    var model = try k3.exlr8_model.Model.load(gpa, io, device, queue, &k, &exk, model_dir, .{
        .tp = 2,
        .rank = p.rank,
        .quant_q8 = true,
        .quant_q4 = true,
        .layers_limit = nlayers,
        .verbose = true,
    });
    defer model.deinit();

    var drafter_opt: ?*k3.dspark.Dspark = null;
    if (p.rank == 0) if (drafter_arg) |ddir| if (!std.mem.eql(u8, ddir, "peer")) {
        drafter_opt = try k3.dspark.Dspark.load(gpa, io, device, queue, lib, &exk, ddir, model_dir, &model.head.?, .{
            .streams = 1,
            .max_absorb_rows = 64,
            .use_q8 = !envBool("KIMI_DSPARK_Q4"),
            .is_causal_override = if (envBool("KIMI_DSPARK_NONCAUSAL")) false else null,
        });
    };
    defer if (drafter_opt) |d| d.deinit();

    const c = &model.c;
    const lids = try gpa.alloc(u32, model.ready);
    defer gpa.free(lids);
    for (lids, 0..) |*x, i| x.* = @intCast(i);
    var state = try k3.state.State.init(gpa, device, c.*, .{ .slots = 1, .log_rows = 16, .max_ctx = 8192, .dsa_sparse = c.dsa != null }, lids, c.kda_heads / 2);
    defer state.deinit();
    var scratch = try k3.round.Scratch.init(device, c, 64);
    defer scratch.deinit();
    var exsc = try k3.exlr8_model.Exlr8Scratch.init(device, c, 64, model.slice.owned(), 2, 8192);
    defer exsc.deinit();

    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer bufs.deinit(gpa);
    try model.buffers(&bufs, gpa, true);
    try state.buffers(&bufs, gpa);
    try exsc.buffers(&bufs, gpa);
    inline for (@typeInfo(k3.round.Scratch).@"struct".field_names, @typeInfo(k3.round.Scratch).@"struct".field_types) |f, T| {
        if (T == mtl.Buffer) try bufs.append(gpa, @field(scratch, f));
    }
    try bufs.append(gpa, p.wbuf);
    if (drafter_opt) |d| try d.appendBuffers(&bufs, gpa);
    const rset = try device.residencySet(bufs.items.len);
    defer rset.deinit();
    for (bufs.items) |b| rset.add(b);
    rset.commit();
    queue.addResidencySet(rset);

    {
        const wcb = queue.commandBuffer();
        const wenc = wcb.compute(.serial);
        wenc.end();
        wcb.commit();
        wcb.wait();
    }
    try p.ready();
    const load_s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    std.debug.print("[r{d}] READY in {d:.1}s (dense {d:.1} GiB, experts {d:.1} GiB)\n", .{
        p.rank,
        load_s,
        @as(f64, @floatFromInt(model.dense_bytes)) / (1 << 30),
        @as(f64, @floatFromInt(model.expert_bytes)) / (1 << 30),
    });

    const ph: k3.exlr8_model.PairHooks = .{
        .ptr = p,
        .rank = p.rank,
        .wbuf = p.wbuf,
        .partFn = pairPartFn,
        .relayFn = pairRelayFn,
    };

    // Pass 0: Plain greedy 1-token decode (reference baseline)
    var ref_gen: std.ArrayList(u32) = .empty;
    defer ref_gen.deinit(gpa);
    {
        state.reset(0);
        var pos: usize = 0;
        var next_tok: u32 = 0;
        const tp0 = std.Io.Timestamp.now(io, .awake);
        while (pos < prompt_ids.items.len) {
            const chunk = @min(@as(usize, 64), prompt_ids.items.len - pos);
            try scratch.load(&state, &.{.{ .slot = 0, .rows = @intCast(chunk), .commit = true }}, prompt_ids.items[pos .. pos + chunk]);
            _ = try model.runForward(queue, &k, &exk, &scratch, &exsc, &state, ph, 96);
            if (p.failed()) return error.PairFailed;
            state.advance(0, @intCast(chunk), true, @intCast(chunk));
            next_tok = scratch.tokens.slice(u32, chunk)[chunk - 1];
            pos += chunk;
        }
        const pf_ms = @as(f64, @floatFromInt(tp0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        try ref_gen.append(gpa, next_tok);

        var wall_ms: f64 = 0;
        var gpu_ms: f64 = 0;
        var n_dec: u32 = 0;
        for (1..steps) |s| {
            const ts0 = std.Io.Timestamp.now(io, .awake);
            try scratch.load(&state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{next_tok});
            const gs = try model.runForward(queue, &k, &exk, &scratch, &exsc, &state, ph, 96);
            if (p.failed()) return error.PairFailed;
            state.advance(0, 1, true, 1);
            const wms = @as(f64, @floatFromInt(ts0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
            wall_ms += wms;
            gpu_ms += gs * 1e3;
            n_dec += 1;
            next_tok = scratch.tokens.slice(u32, 1)[0];
            try ref_gen.append(gpa, next_tok);
            if (p.rank == 0 and (s < 4 or s == steps - 1)) {
                std.debug.print("  [plain] step {d}: tok={d} wall={d:.2}ms gpu={d:.2}ms\n", .{ s, next_tok, wms, gs * 1e3 });
            }
            if (next_tok == 163586) break;
        }
        if (p.rank == 0) {
            const avg_w = wall_ms / @as(f64, @floatFromInt(@max(1, n_dec)));
            const avg_g = gpu_ms / @as(f64, @floatFromInt(@max(1, n_dec)));
            std.debug.print("PLAIN: PREFILL {d} toks in {d:.1} ms | DECODE ({d} toks): wall={d:.2} ms/tok ({d:.2} tok/s) gpu={d:.2} ms/tok\n", .{
                prompt_ids.items.len, pf_ms, n_dec, avg_w, 1000.0 / avg_w, avg_g,
            });
            std.debug.print("REF_IDS:", .{});
            for (ref_gen.items) |id| std.debug.print(" {d}", .{id});
            std.debug.print("\n", .{});
        }
    }

    if (!dspark_mode) return;

    // Pass 1: DSpark Speculative Decode (Rank 0 drafts locally, sends verify window to Rank 1, exact rollback!)
    state.reset(0);
    if (drafter_opt) |d| d.reset(0);
    const tap_opt: ?k3.exlr8_model.TapOut = if (drafter_opt) |d| d.tapOut() else null;

    // 1. Prefill + absorb all prompt rows into DSpark KV ring
    var pos: usize = 0;
    var anchor: u32 = 0;
    const tp0 = std.Io.Timestamp.now(io, .awake);
    while (pos < prompt_ids.items.len) {
        const chunk = @min(@as(usize, 64), prompt_ids.items.len - pos);
        try scratch.load(&state, &.{.{ .slot = 0, .rows = @intCast(chunk), .commit = true }}, prompt_ids.items[pos .. pos + chunk]);
        _ = try model.runForwardWithTaps(queue, &k, &exk, &scratch, &exsc, &state, ph, 96, tap_opt);
        if (p.failed()) return error.PairFailed;
        if (drafter_opt) |d| {
            try d.absorb(queue, &k, &exk, 0, @intCast(pos), 0, @intCast(chunk));
        }
        state.advance(0, @intCast(chunk), true, @intCast(chunk));
        anchor = scratch.tokens.slice(u32, chunk)[chunk - 1];
        pos += chunk;
    }
    const pf_ms = @as(f64, @floatFromInt(tp0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;

    var spec_gen: std.ArrayList(u32) = .empty;
    defer spec_gen.deinit(gpa);
    try spec_gen.append(gpa, anchor);

    var cmd_words: std.ArrayList(u32) = .empty;
    defer cmd_words.deinit(gpa);

    if (p.rank == 0) {
        const d = drafter_opt orelse return error.MissingDrafterOnRank0;
        var rounds: u32 = 0;
        var total_emitted: u32 = 0;
        var total_wall_ms: f64 = 0;
        var total_verify_gpu_ms: f64 = 0;
        var total_propose_ms: f64 = 0;
        const total_absorb_ms: f64 = 0;
        var verify_ids: [16]u32 = undefined;

        var pending_abs_pos: u32 = 0;
        var pending_abs_rows: u32 = 0;

        while (spec_gen.items.len < ref_gen.items.len and anchor != 163586) {
            const tr0 = std.Io.Timestamp.now(io, .awake);
            const cur_pos: u32 = state.streams[0].pos;
            const rem: u32 = @intCast(ref_gen.items.len - spec_gen.items.len);
            const adaptive = draft_depth == 0;
            const prop_depth: u32 = @min(if (adaptive) @as(u32, 6) else draft_depth, rem);

            // Fused absorb (previous round's kept rows) + propose locally on Rank 0 (1 cmdbuf, ZERO TB5 syncs!)
            const got_all = try d.absorbAndPropose(
                queue,
                &k,
                &exk,
                &model.head.?,
                0,
                pending_abs_pos,
                0,
                pending_abs_rows,
                anchor,
                cur_pos,
                prop_depth,
                null,
            );
            pending_abs_rows = 0;
            total_propose_ms += d.last_propose_ms;

            const held = d.heldSlice(0);
            const confs = d.confSlice(0);
            var got: u32 = got_all;
            if (adaptive) {
                // Pick optimal verify depth k* in 0..got_all maximizing E[tokens(k)] / verify_cost(1+k)!
                // Calibrated live TP=2 verify_ms(1..8) with int16 imad + templated shared: ~51.5, 73.0, 92.0, 108.0, 127.0, 143.0, 159.0, 175.0 ms!
                const w_costs = [_]f64{ 51.5, 73.0, 92.0, 108.0, 127.0, 143.0, 159.0, 175.0 };
                var best_k: u32 = 0;
                var best_tps: f64 = 1.0 / (w_costs[0] + d.last_propose_ms);
                var reach: f64 = 1.0;
                var exp_toks: f64 = 1.0;
                for (0..got_all) |j| {
                    reach *= @as(f64, confs[j]);
                    exp_toks += reach;
                    const cost = w_costs[j + 1] + d.last_propose_ms;
                    const tps_k = exp_toks / cost;
                    if (tps_k > best_tps) {
                        best_tps = tps_k;
                        best_k = @intCast(j + 1);
                    }
                }
                got = best_k;
            }
            const n_rows: u32 = 1 + got;
            verify_ids[0] = anchor;
            for (0..got) |j| verify_ids[1 + j] = held[j];

            // Tell Rank 1 to run verify(n_rows)
            cmd_words.clearRetainingCapacity();
            try cmd_words.append(gpa, n_rows);
            try cmd_words.appendSlice(gpa, verify_ids[0..n_rows]);
            try p.send(1, cmd_words.items);

            // Run target verify(n_rows) with tap capture!
            try scratch.load(&state, &.{.{ .slot = 0, .rows = n_rows, .commit = false }}, verify_ids[0..n_rows]);
            const v_gs = try model.runForwardWithTaps(queue, &k, &exk, &scratch, &exsc, &state, ph, 96, tap_opt);
            if (p.failed()) return error.PairFailed;
            total_verify_gpu_ms += v_gs * 1e3;

            const sampled = scratch.tokens.slice(u32, n_rows);
            var kept: u32 = 1; // row 0 (anchor -> sampled[0]) is ALWAYS accepted!
            while (kept < n_rows and sampled[kept - 1] == verify_ids[kept]) {
                kept += 1;
            }
            // Tell Rank 1 how many rows were kept so KDA/MLA state rolls back identically!
            cmd_words.clearRetainingCapacity();
            try cmd_words.appendSlice(gpa, &.{ n_rows, kept });
            try p.send(2, cmd_words.items);
            state.advance(0, n_rows, false, kept);

            // Defer absorbing `kept` accepted rows so it fuses into the next round's propose cmdbuf!
            pending_abs_pos = cur_pos;
            pending_abs_rows = kept;

            const round_ms = @as(f64, @floatFromInt(tr0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
            total_wall_ms += round_ms;
            rounds += 1;
            total_emitted += kept;

            for (0..kept) |j| {
                const tok = sampled[j];
                try spec_gen.append(gpa, tok);
                anchor = tok;
                if (tok == 163586 or spec_gen.items.len >= ref_gen.items.len) break;
            }

            if (rounds <= 12 or rounds % 5 == 0) {
                std.debug.print("  [dspark r{d:2}] rows={d} kept={d} ({d:.1}ms: prop={d:.2} ver_gpu={d:.2} abs={d:.2}) conf0={d:.2} drafts=[", .{
                    rounds, n_rows, kept, round_ms, d.last_propose_ms, v_gs * 1e3, d.last_absorb_ms, if (confs.len > 0) confs[0] else 0.0,
                });
                for (0..got) |j| std.debug.print("{s}{d}", .{ if (j > 0) "," else "", held[j] });
                std.debug.print("]\n", .{});
            }
        }
        // Tell Rank 1 we're done
        try p.send(3, &.{});

        // Verify 100% exact parity against plain decode!
        var mismatches: usize = 0;
        const cmp_len = @min(ref_gen.items.len, spec_gen.items.len);
        for (0..cmp_len) |i| {
            if (ref_gen.items[i] != spec_gen.items[i]) {
                if (mismatches < 5) std.debug.print("MISMATCH at {d}: ref={d} spec={d}\n", .{ i, ref_gen.items[i], spec_gen.items[i] });
                mismatches += 1;
            }
        }
        const al = @as(f64, @floatFromInt(total_emitted)) / @as(f64, @floatFromInt(@max(1, rounds)));
        const tps = @as(f64, @floatFromInt(total_emitted)) * 1000.0 / total_wall_ms;
        const avg_v = total_verify_gpu_ms / @as(f64, @floatFromInt(@max(1, rounds)));
        const avg_p = total_propose_ms / @as(f64, @floatFromInt(@max(1, rounds)));
        const avg_a = total_absorb_ms / @as(f64, @floatFromInt(@max(1, rounds)));
        std.debug.print("DSPARK: PREFILL {d} toks in {d:.1} ms | DECODE ({d} toks / {d} rounds): AL={d:.2} | wall={d:.2} tok/s ({d:.2} ms/tok) | round: prop={d:.2}ms ver_gpu={d:.2}ms abs={d:.2}ms | parity={s} ({d}/{d})\n", .{
            prompt_ids.items.len,
            pf_ms,
            total_emitted,
            rounds,
            al,
            tps,
            total_wall_ms / @as(f64, @floatFromInt(@max(1, total_emitted))),
            avg_p,
            avg_v,
            avg_a,
            if (mismatches == 0 and ref_gen.items.len == spec_gen.items.len) "EXACT" else "DIFF",
            cmp_len - mismatches,
            ref_gen.items.len,
        });
    } else {
        // Rank 1 follower loop for DSpark verification
        while (try p.next(gpa, &cmd_words)) |kind| {
            const w = cmd_words.items;
            if (kind == 1) {
                const n_rows = w[0];
                try scratch.load(&state, &.{.{ .slot = 0, .rows = n_rows, .commit = false }}, w[1..][0..n_rows]);
                _ = try model.runForward(queue, &k, &exk, &scratch, &exsc, &state, ph, 96);
                if (p.failed()) return error.PairFailed;
            } else if (kind == 2) {
                state.advance(0, w[0], false, w[1]);
            } else if (kind == 3) {
                break;
            }
        }
    }
}
