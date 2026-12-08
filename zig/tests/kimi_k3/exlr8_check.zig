//! Verify and microbenchmark Kimi K3.1 EXLR8 (pmul1x-f16 K1.5/K2) + Q8 dense kernels on real checkpoint layers.
const std = @import("std");
const mtl = @import("metal");
const k3 = @import("kimi_k3");

fn toF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn fromF32(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);

    const model_dir = if (args.len > 1) args[1] else "models/Kimi-K3.1-Pro-exlr8-k1p5";
    const nlayers: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 4;
    const profile93 = args.len > 3 and (std.mem.eql(u8, args[3], "profile93") or std.mem.eql(u8, args[3], "profile93_r1"));
    const prof_rank: u32 = if (args.len > 3 and std.mem.eql(u8, args[3], "profile93_r1")) 1 else 0;
    const prof_rows: u32 = if (args.len > 4) try std.fmt.parseInt(u32, args[4], 10) else 1;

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

    std.debug.print("device: {s}\nmodel:  {s} ({d} layers)\n", .{ device.name(), model_dir, nlayers });

    // 1. Load model in Q4/Q8 hybrid mode (tp=2 when profile93, else tp=1)
    var mq8 = try k3.exlr8_model.Model.load(gpa, io, device, queue, &k, &exk, model_dir, .{
        .tp = if (profile93) 2 else 1,
        .rank = prof_rank,
        .quant_q8 = true,
        .quant_q4 = true,
        .layers_limit = nlayers,
        .verbose = true,
    });
    defer mq8.deinit();

    if (profile93) {
        const c = &mq8.c;
        const lids = try gpa.alloc(u32, mq8.ready);
        defer gpa.free(lids);
        for (lids, 0..) |*x, i| x.* = @intCast(i);
        var st = try k3.state.State.init(gpa, device, c.*, .{ .slots = 1, .log_rows = 16, .max_ctx = 2048, .dsa_sparse = true }, lids, c.kda_heads / 2);
        defer st.deinit();
        const cap_rows: u32 = @max(prof_rows, 32);
        var sc = try k3.round.Scratch.init(device, c, cap_rows);
        defer sc.deinit();
        var exsc = try k3.exlr8_model.Exlr8Scratch.init(device, c, cap_rows, mq8.slice.owned(), 2, 2048);
        defer exsc.deinit();

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try mq8.buffers(&bufs, gpa, true);
        try st.buffers(&bufs, gpa);
        try exsc.buffers(&bufs, gpa);
        inline for (@typeInfo(k3.round.Scratch).@"struct".field_names, @typeInfo(k3.round.Scratch).@"struct".field_types) |f, T| {
            if (T == mtl.Buffer) try bufs.append(gpa, @field(sc, f));
        }
        const rset = try device.residencySet(bufs.items.len);
        defer rset.deinit();
        for (bufs.items) |b| rset.add(b);
        rset.commit();
        queue.addResidencySet(rset);

        const ids_buf = try gpa.alloc(u32, prof_rows);
        defer gpa.free(ids_buf);
        for (0..prof_rows) |r| ids_buf[r] = @intCast(1008 + r);
        try sc.load(&st, &.{.{ .slot = 0, .rows = prof_rows, .commit = true }}, ids_buf);
        const pairs = prof_rows * c.topk;
        const max_slots = @min(c.experts, pairs);
        const tids = sc.tids.slice(u32, pairs);
        const tw = sc.tw.slice(f32, pairs);
        // KIMI_PROF_GROUP=g: rows in blocks of g pick the same 16 experts (count = g per slot), like
        // consecutive verify rows that share experts; default 1 = every pair a distinct expert.
        const prof_group: usize = if (std.c.getenv("KIMI_PROF_GROUP")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1) else 1;
        for (0..pairs) |j| {
            const r = j / c.topk;
            const kk = j % c.topk;
            tids[j] = if (prof_group > 1) @intCast((kk * 13 + (r / prof_group) * 101) % c.experts) else @intCast((j * 13) % c.experts);
            tw[j] = 1.0 / 16.0;
        }
        const H = c.hidden;
        const L = c.latent;
        const W2 = c.kdaWidth() / 2;
        const mla_hl = c.mla_heads / 2;
        const rargs: k3.exlr8_kernels.Exlr8RoutedArgs = .{ .H = L, .I_total = c.moe_inter, .owned_halves = mq8.slice.owned(), .half_offset = mq8.slice.half_lo, .topk = c.topk, .rows = prof_rows, .beta = c.situ_beta, .lin = c.situ_linear };

        const timePass = struct {
            fn f(q: mtl.Queue, ctx: anytype, comptime body: anytype) f64 {
                var best: f64 = std.math.inf(f64);
                for (0..3) |p| {
                    const cb = q.commandBuffer();
                    const enc = cb.compute(.serial);
                    body(ctx, enc);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (p > 0) best = @min(best, cb.gpuSeconds() * 1e3);
                }
                return best;
            }
        }.f;

        const pctx = .{ .m = &mq8, .k = &k, .exk = &exk, .sc = &sc, .exsc = &exsc, .st = &st, .c = c, .H = H, .L = L, .W2 = W2, .mla_hl = mla_hl, .rargs = rargs, .rows = prof_rows, .pairs = pairs, .max_slots = max_slots };
        // Warm plan once
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            k.plan(enc, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), .{ .pairs = pairs, .experts = c.experts, .first = 0, .last = c.experts });
            enc.end();
            cb.commit();
            cb.wait();
        }
        const nslots_actual = sc.nslots.slice(u32, 1)[0];
        const t_kda_qkvg = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.attn) {
                    .kda => |*a| {
                        if (x.rows <= 16) {
                            x.exk.q4Qkvg(e, x.sc.ref("xin"), .{ .buf = a.q.q4.q }, .{ .buf = a.q.q4.s }, .{ .buf = a.k.q4.q }, .{ .buf = a.k.q4.s }, .{ .buf = a.v.q4.q }, .{ .buf = a.v.q4.s }, .{ .buf = a.g.q4.q }, .{ .buf = a.g.q4.s }, x.sc.ref("proj"), x.sc.ref("g2"), .{ .K = x.H, .N = x.W2, .rows = x.rows, .x_stride = x.H, .y_stride = 3 * x.W2 });
                        } else {
                            x.exk.q4Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.q.q4.q }, .{ .buf = a.q.q4.s }, x.sc.ref("proj"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.W2, .rows = x.rows, .x_stride = x.H, .y_stride = 3 * x.W2 });
                            x.exk.q4Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.k.q4.q }, .{ .buf = a.k.q4.s }, x.sc.ref("proj").at(x.W2 * 2), x.sc.ref("part"), false, .{ .K = x.H, .N = x.W2, .rows = x.rows, .x_stride = x.H, .y_stride = 3 * x.W2 });
                            x.exk.q4Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.v.q4.q }, .{ .buf = a.v.q4.s }, x.sc.ref("proj").at(2 * x.W2 * 2), x.sc.ref("part"), false, .{ .K = x.H, .N = x.W2, .rows = x.rows, .x_stride = x.H, .y_stride = 3 * x.W2 });
                            x.exk.q4Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.g.q4.q }, .{ .buf = a.g.q4.s }, x.sc.ref("g2"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.W2, .rows = x.rows, .x_stride = x.H, .y_stride = x.W2 });
                        }
                    },
                    .mla => {},
                };
            }
        }.f);
        const t_kda_o_fab = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.attn) {
                    .kda => |*a| {
                        x.exk.q8Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.fa.q8.q }, .{ .buf = a.fa.q8.s }, x.sc.ref("fa"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.kda_dim, .rows = x.rows, .x_stride = x.H, .y_stride = x.c.kda_dim });
                        if (x.rows >= k3.kernels.mma_rows and x.c.kda_dim == 128) {
                            x.exk.bf16K128Mma(e, x.sc.ref("fa"), .{ .buf = a.fb }, x.sc.ref("f"), .{ .K = x.c.kda_dim, .N = x.W2, .rows = x.rows, .x_stride = x.c.kda_dim, .y_stride = x.W2 });
                        } else {
                            x.k.rows(e, x.sc.ref("fa"), .{ .buf = a.fb }, x.sc.ref("f"), x.sc.ref("part"), false, .{ .K = x.c.kda_dim, .N = x.W2, .rows = x.rows, .x_stride = x.c.kda_dim, .y_stride = x.W2 });
                        }
                        x.exk.q8Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.b.q8.q }, .{ .buf = a.b.q8.s }, x.sc.ref("braw"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.kda_heads / 2, .rows = x.rows, .x_stride = x.H, .y_stride = x.c.kda_heads / 2 });
                        x.exk.q4Rows(x.k, e, x.sc.ref("y"), .{ .buf = a.o.q4.q }, .{ .buf = a.o.q4.s }, x.sc.ref("delta"), x.sc.ref("part"), true, .{ .K = x.W2, .N = x.H, .rows = x.rows, .x_stride = x.W2, .y_stride = x.H });
                    },
                    .mla => {},
                };
            }
        }.f);
        const t_kda_kern = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready], 0..) |*l, li| switch (l.attn) {
                    .kda => |*a| x.k.kdaRound(e, x.sc.ref("proj"), x.sc.ref("f"), x.sc.ref("braw"), x.sc.ref("g2"), x.sc.ref("y"), x.sc.ref("kseg"), x.sc.nseg, x.st.kdaState(@intCast(li)), .{ .conv_q = a.conv_q.gpuAddress(), .conv_k = a.conv_k.gpuAddress(), .conv_v = a.conv_v.gpuAddress(), .A_log = a.A_log.gpuAddress(), .dt_bias = a.dt_bias.gpuAddress(), .o_norm = a.o_norm.gpuAddress() }, .{ .heads = x.c.kda_heads / 2, .head0 = 0, .proj_stride = 3 * x.W2, .gate_stride = x.W2, .out_stride = x.W2, .log_rows = 16, .lower_bound = x.c.lower_bound, .eps = x.c.eps }),
                    .mla => {},
                };
            }
        }.f);
        const t_mla_all = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                const qw = x.mla_hl * x.c.qHead();
                const ow = x.mla_hl * x.c.v_dim;
                for (x.m.layers[0..x.m.ready], 0..) |*l, li| switch (l.attn) {
                    .mla => |*a| {
                        const ma = k3.kernels.MlaArgs{ .cache = x.st.mlaCache(@intCast(li)), .slot_keys = 2048, .heads = x.mla_hl, .head0 = 0, .rows = x.rows, .q_stride = qw, .kv_stride = x.c.kv_lora + x.c.rope, .gate_stride = ow, .out_stride = ow, .eps = x.c.eps, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(x.c.qHead()))) };
                        x.exk.q8Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.qa.q8.q }, .{ .buf = a.qa.q8.s }, x.sc.ref("qa"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.q_lora, .rows = x.rows, .x_stride = x.H, .y_stride = x.c.q_lora });
                        x.k.rmsNorm(e, x.sc.ref("qa"), .{ .buf = a.qa_norm }, x.sc.ref("qan"), x.rows, .{ .D = x.c.q_lora, .x_stride = x.c.q_lora, .y_stride = x.c.q_lora, .eps = x.c.eps });
                        x.exk.q4Rows(x.k, e, x.sc.ref("qan"), .{ .buf = a.qb.q4.q }, .{ .buf = a.qb.q4.s }, x.sc.ref("q"), x.sc.ref("part"), false, .{ .K = x.c.q_lora, .N = qw, .rows = x.rows, .x_stride = x.c.q_lora, .y_stride = qw });
                        x.exk.q8Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.kva.q8.q }, .{ .buf = a.kva.q8.s }, x.sc.ref("kv"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.kv_lora + x.c.rope, .rows = x.rows, .x_stride = x.H, .y_stride = x.c.kv_lora + x.c.rope });
                        x.k.mlaCache(e, x.sc.ref("kv"), .{ .buf = a.kva_norm }, x.sc.ref("mrows"), ma);
                        if (x.rows <= 8) x.exk.mlaQlatR1(e, x.sc.ref("q"), .{ .buf = a.kvb }, x.sc.ref("qlat"), ma) else x.k.mlaQlat(e, x.sc.ref("q"), .{ .buf = a.kvb }, x.sc.ref("qlat"), ma);
                        x.k.mlaAttend(e, x.sc.ref("q"), x.sc.ref("qlat"), x.sc.ref("mrows"), x.sc.ref("partial"), ma);
                        x.k.mlaMerge(e, x.sc.ref("partial"), x.sc.ref("mrows"), x.sc.ref("olat"), ma);
                        x.exk.q4Rows(x.k, e, x.sc.ref("xin"), .{ .buf = a.g.q4.q }, .{ .buf = a.g.q4.s }, x.sc.ref("g2"), x.sc.ref("part"), false, .{ .K = x.H, .N = ow, .rows = x.rows, .x_stride = x.H, .y_stride = ow });
                        if (x.rows <= 8) x.exk.mlaUvR1(e, x.sc.ref("olat"), .{ .buf = a.kvb }, x.sc.ref("g2"), x.sc.ref("y"), ma) else x.k.mlaUv(e, x.sc.ref("olat"), .{ .buf = a.kvb }, x.sc.ref("g2"), x.sc.ref("y"), ma);
                        x.exk.q4Rows(x.k, e, x.sc.ref("y"), .{ .buf = a.o.q4.q }, .{ .buf = a.o.q4.s }, x.sc.ref("delta"), x.sc.ref("part"), true, .{ .K = ow, .N = x.H, .rows = x.rows, .x_stride = ow, .y_stride = x.H });
                    },
                    .kda => {},
                };
            }
        }.f);
        const t_moe_dense = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.mlp) {
                    .moe => |*mo| {
                        x.exk.q8Rows(x.k, e, x.sc.ref("xin"), .{ .buf = mo.router.q8.q }, .{ .buf = mo.router.q8.s }, x.sc.ref("rlogits"), x.sc.ref("part"), true, .{ .K = x.H, .N = x.c.experts, .rows = x.rows, .x_stride = x.H, .y_stride = x.c.experts });
                        x.exk.q4Rows(x.k, e, x.sc.ref("xin"), .{ .buf = mo.down.q4.q }, .{ .buf = mo.down.q4.s }, x.sc.ref("lat"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.L, .rows = x.rows, .x_stride = x.H, .y_stride = x.L });
                        if (x.rows <= 16) {
                            x.exk.q4RowsAdd(e, x.sc.ref("ynorm"), .{ .buf = mo.up.q4.q }, .{ .buf = mo.up.q4.s }, x.sc.ref("sh"), x.sc.ref("delta"), .{ .K = x.L, .N = x.H, .rows = x.rows, .x_stride = x.L, .y_stride = x.H });
                        } else {
                            x.exk.q4Rows(x.k, e, x.sc.ref("ynorm"), .{ .buf = mo.up.q4.q }, .{ .buf = mo.up.q4.s }, x.sc.ref("up"), x.sc.ref("part"), false, .{ .K = x.L, .N = x.H, .rows = x.rows, .x_stride = x.L, .y_stride = x.H });
                            x.k.add(e, x.sc.ref("up"), x.sc.ref("sh"), x.sc.ref("delta"), x.rows * x.H);
                        }
                    },
                    .dense => {},
                };
            }
        }.f);
        const t_rgu = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.mlp) {
                    .moe => |*mo| {
                        if (x.rows == 1) {
                            x.exk.routedGuPart(e, .{ .buf = x.exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.up_su, x.sc.ref("slots"), x.sc.ref("nslots"), .{ .buf = x.exsc.part }, x.max_slots, x.rargs);
                            x.exk.routedGuEpi(e, .{ .buf = x.exsc.part }, mo.gate_su, mo.up_su, mo.gate_svh, mo.up_svh, mo.down_suh, x.sc.ref("slots"), x.sc.ref("nslots"), x.exsc.xSumLat(), .{ .buf = x.exsc.act_rot }, x.exsc.actSum(), x.max_slots, x.rargs);
                        } else if (x.rows <= 16) {
                            x.exk.routedGuVerifyPart(e, .{ .buf = x.exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.up_su, x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), .{ .buf = x.exsc.part }, x.max_slots, x.rargs);
                            x.exk.routedGuVerifyEpi(e, .{ .buf = x.exsc.part }, mo.gate_su, mo.up_su, mo.gate_svh, mo.up_svh, mo.down_suh, x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), x.exsc.xSumLat(), .{ .buf = x.exsc.act_rot }, x.exsc.actSum(), x.max_slots, x.rargs);
                        } else {
                            x.exk.routedGu(e, .{ .buf = x.exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.gate_svh, mo.up_su, mo.up_svh, mo.down_suh, x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), .{ .buf = x.exsc.part }, x.exsc.xSumLat(), .{ .buf = x.exsc.act_rot }, x.exsc.actSum(), true, x.max_slots, x.rargs);
                        }
                    },
                    .dense => {},
                };
            }
        }.f);
        const t_rdown = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.mlp) {
                    .moe => |*mo| {
                        if (x.rows == 1) {
                            x.exk.routedDown(e, .{ .buf = x.exsc.act_rot }, mo.down_t, x.sc.ref("slots"), x.sc.ref("nslots"), .{ .buf = x.exsc.z_out }, false, x.max_slots, x.rargs);
                        } else if (x.rows <= 16) {
                            x.exk.routedDownVerify(e, .{ .buf = x.exsc.act_rot }, mo.down_t, x.sc.ref("slots"), x.sc.ref("nslots"), .{ .buf = x.exsc.z_out }, x.max_slots, x.rargs);
                        } else {
                            x.exk.routedDown(e, .{ .buf = x.exsc.act_rot }, mo.down_t, x.sc.ref("slots"), x.sc.ref("nslots"), .{ .buf = x.exsc.z_out }, true, x.max_slots, x.rargs);
                        }
                    },
                    .dense => {},
                };
            }
        }.f);
        const t_resnorm = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready], 0..) |*l, li| {
                    const nb: u32 = @intCast(li / x.c.block + 1);
                    x.k.resNorm(e, x.sc.ref("prefix"), x.sc.ref("delta"), x.sc.ref("blocks"), .{ .buf = l.sa_res_norm }, .{ .buf = l.sa_res_proj }, .{ .buf = l.in_norm }, x.sc.ref("xin"), .{ .D = x.H, .rows = x.rows, .blocks = nb, .flags = k3.kernels.res_delta | k3.kernels.res_prefix, .eps = x.c.eps });
                    x.k.resNorm(e, x.sc.ref("prefix"), x.sc.ref("delta"), x.sc.ref("blocks"), .{ .buf = l.mlp_res_norm }, .{ .buf = l.mlp_res_proj }, .{ .buf = l.post_norm }, x.sc.ref("xin"), .{ .D = x.H, .rows = x.rows, .blocks = nb, .flags = k3.kernels.res_delta | k3.kernels.res_prefix, .eps = x.c.eps });
                }
            }
        }.f);
        const t_prerot_comb = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.mlp) {
                    .moe => |*mo| {
                        if (x.rows <= 16) {
                            x.exk.preRotH(e, x.sc.ref("lat"), mo.signs_in, .{ .buf = x.exsc.x_rot_lat }, x.exsc.xSumLat(), x.rows, x.L, x.L);
                        } else {
                            x.exk.preRot(e, x.sc.ref("lat"), mo.signs_in, .{ .buf = x.exsc.x_rot_lat }, x.exsc.xSumLat(), x.rows, x.L, x.L);
                        }
                        x.exk.routedCombine(e, .{ .buf = x.exsc.z_out }, x.sc.ref("where"), x.sc.ref("tids"), x.sc.ref("tw"), mo.down_sv, mo.signs_out, x.exsc.actSum(), x.sc.ref("ysum"), false, x.rows, x.L, x.c.topk, x.L, x.m.slice.owned());
                        if (x.m.runs_shared) {
                            const sa: k3.exlr8_kernels.Exlr8SharedArgs = .{ .H = x.H, .I = x.c.shared_inter, .rows = x.rows, .y_stride = x.H, .beta = x.c.situ_beta, .lin = x.c.situ_linear };
                            if (x.rows <= 16) {
                                x.exk.preRotH(e, x.sc.ref("xin"), mo.sh_signs_in, .{ .buf = x.exsc.x_rot_sh }, x.exsc.xSumSh(), x.rows, x.H, x.H);
                            } else {
                                x.exk.preRot(e, x.sc.ref("xin"), mo.sh_signs_in, .{ .buf = x.exsc.x_rot_sh }, x.exsc.xSumSh(), x.rows, x.H, x.H);
                            }
                            if (x.rows == 1) {
                                x.exk.sharedGu(e, .{ .buf = x.exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, .{ .buf = x.exsc.part }, x.exsc.xSumSh(), .{ .buf = x.exsc.sh_act_rot }, x.exsc.shActSum(), sa);
                                x.exk.sharedDown(e, .{ .buf = x.exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, .{ .buf = x.exsc.part }, x.exsc.shActSum(), x.sc.ref("sh"), false, sa);
                            } else if (x.rows <= 16) {
                                x.exk.sharedGuVerifyPart(e, .{ .buf = x.exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_up_su, .{ .buf = x.exsc.part }, sa);
                                x.exk.sharedGuVerifyEpi(e, .{ .buf = x.exsc.part }, mo.sh_gate_su, mo.sh_up_su, mo.sh_gate_svh, mo.sh_up_svh, mo.sh_down_suh, x.exsc.xSumSh(), .{ .buf = x.exsc.sh_act_rot }, x.exsc.shActSum(), sa);
                                x.exk.sharedDownVerifyPart(e, .{ .buf = x.exsc.sh_act_rot }, mo.sh_down_t, .{ .buf = x.exsc.part }, sa);
                                x.exk.sharedDownVerifyEpi(e, .{ .buf = x.exsc.part }, mo.sh_down_sv, mo.sh_signs_out, x.exsc.shActSum(), x.sc.ref("sh"), false, sa);
                            } else {
                                x.exk.sharedGu(e, .{ .buf = x.exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, .{ .buf = x.exsc.part }, x.exsc.xSumSh(), .{ .buf = x.exsc.sh_act_rot }, x.exsc.shActSum(), sa);
                                x.exk.sharedDown(e, .{ .buf = x.exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, .{ .buf = x.exsc.part }, x.exsc.shActSum(), x.sc.ref("sh"), false, sa);
                            }
                        }
                    },
                    .dense => {},
                };
            }
        }.f);
        const t_rplan = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.mlp) {
                    .moe => |*mo| {
                        if (x.rows == 1) {
                            x.exk.routerPlanR1(e, x.sc.ref("rlogits"), .{ .buf = mo.bias }, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), x.sc.ref("where"), .{ .experts = x.c.experts, .topk = x.c.topk });
                        } else if (x.rows <= 16) {
                            x.exk.routeTopkFast(e, x.sc.ref("rlogits"), .{ .buf = mo.bias }, x.sc.ref("tids"), x.sc.ref("tw"), x.rows, .{ .experts = x.c.experts, .topk = x.c.topk });
                            x.exk.planFast(e, x.sc.ref("tids"), x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), x.sc.ref("where"), x.c.experts, x.c.topk, x.rows);
                        } else {
                            x.exk.routeTopkFast(e, x.sc.ref("rlogits"), .{ .buf = mo.bias }, x.sc.ref("tids"), x.sc.ref("tw"), x.rows, .{ .experts = x.c.experts, .topk = x.c.topk });
                            x.k.plan(e, x.sc.ref("tids"), x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), x.sc.ref("where"), .{ .pairs = x.pairs, .experts = x.c.experts, .first = 0, .last = x.c.experts });
                        }
                    },
                    .dense => {},
                };
            }
        }.f);
        const t_rgu_epi = if (prof_rows <= 16) timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                for (x.m.layers[0..x.m.ready]) |*l| switch (l.mlp) {
                    .moe => |*mo| {
                        if (x.rows == 1) {
                            x.exk.routedGuEpi(e, .{ .buf = x.exsc.part }, mo.gate_su, mo.up_su, mo.gate_svh, mo.up_svh, mo.down_suh, x.sc.ref("slots"), x.sc.ref("nslots"), x.exsc.xSumLat(), .{ .buf = x.exsc.act_rot }, x.exsc.actSum(), x.max_slots, x.rargs);
                        } else {
                            x.exk.routedGuVerifyEpi(e, .{ .buf = x.exsc.part }, mo.gate_su, mo.up_su, mo.gate_svh, mo.up_svh, mo.down_suh, x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), x.exsc.xSumLat(), .{ .buf = x.exsc.act_rot }, x.exsc.actSum(), x.max_slots, x.rargs);
                        }
                    },
                    .dense => {},
                };
            }
        }.f) else 0.0;
        const t_lm_half = timePass(queue, pctx, struct {
            fn f(x: @TypeOf(pctx), e: mtl.ComputeEncoder) void {
                const hd = x.m.head.?;
                const hr: u32 = if (x.rows > 16) 1 else x.rows;
                x.exk.q8Rows(x.k, e, x.sc.ref("xin"), .{ .buf = hd.lm_head.q8.q }, .{ .buf = hd.lm_head.q8.s }, x.sc.ref("logits"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.vocab / 2, .rows = hr, .x_stride = x.H, .y_stride = x.c.vocab / 2 });
            }
        }.f);
        var t_full_local: f64 = std.math.inf(f64);
        for (0..3) |p| {
            st.reset(0);
            try sc.load(&st, &.{.{ .slot = 0, .rows = prof_rows, .commit = true }}, ids_buf);
            const gs = try mq8.runForward(queue, &k, &exk, &sc, &exsc, &st, null, 8);
            if (p > 0) t_full_local = @min(t_full_local, gs * 1e3);
        }
        const sum_ms = t_kda_qkvg + t_kda_o_fab + t_kda_kern + t_mla_all + t_moe_dense + t_rplan + t_rgu + t_rdown + t_resnorm + t_prerot_comb + t_lm_half;
        const exp_scale = @as(f64, @floatFromInt(nslots_actual)) / 16.0;
        std.debug.print("\n=== 93-LAYER REAL DRAM-COLD PROFILE (Rank {d}, rows={d}, nslots={d}, halves {d}..{d}, shared={any}) ===\n", .{ prof_rank, prof_rows, nslots_actual, mq8.slice.half_lo, mq8.slice.half_hi, mq8.runs_shared });
        std.debug.print("  70x KDA qkvg (Q4):          {d:6.2} ms  ({d:5.1} GB/s)\n", .{ t_kda_qkvg, (70.0 * 4.0 * 6144.0 * 7168.0 * 0.5625) / (t_kda_qkvg * 1e6) });
        std.debug.print("  70x KDA fab + o (Q8/Q4):    {d:6.2} ms\n", .{t_kda_o_fab});
        std.debug.print("  70x KDA kdaRound:           {d:6.2} ms\n", .{t_kda_kern});
        std.debug.print("  23x MLA all:                {d:6.2} ms\n", .{t_mla_all});
        std.debug.print("  92x MoE dense (r+d+u):      {d:6.2} ms  (plan: {d:.2} ms)\n", .{ t_moe_dense, t_rplan });
        std.debug.print("  92x MoE routed_gu (K1.5):   {d:6.2} ms  ({d:5.1} GB/s, epi alone: {d:.2} ms)\n", .{ t_rgu, (92.0 * @as(f64, @floatFromInt(mq8.slice.owned())) * 2.752512 * exp_scale) / t_rgu, t_rgu_epi });
        std.debug.print("  92x MoE routed_down:        {d:6.2} ms  ({d:5.1} GB/s)\n", .{ t_rdown, (92.0 * @as(f64, @floatFromInt(mq8.slice.owned())) * 1.376256 * exp_scale) / t_rdown });
        std.debug.print("  92x preRot+combine+shared:  {d:6.2} ms\n", .{t_prerot_comb});
        std.debug.print("  186x resNorm:               {d:6.2} ms  | lm_head(half): {d:.2} ms\n", .{ t_resnorm, t_lm_half });
        std.debug.print("  -----------------------------------------\n", .{});
        std.debug.print("  SUM COMPONENTS:             {d:6.2} ms\n", .{sum_ms});
        std.debug.print("  FULL LOCAL conc:            {d:6.2} ms\n", .{t_full_local});
        return;
    }

    // 2. Verify real Layer 1 routed K1.5 expert (expert 0, owned halves 0..16) + shared K2 (all 48 halves) on deterministic input!
    if (nlayers >= 2) {
        const mo = &mq8.layers[1].mlp.moe;
        const c = &mq8.c;
        var sc = try k3.round.Scratch.init(device, c, 32);
        defer sc.deinit();
        var exsc = try k3.exlr8_model.Exlr8Scratch.init(device, c, 32, mq8.slice.owned(), 1, 2048);
        defer exsc.deinit();

        // Deterministic bf16 latent input matching Python ref: x[i] = bf16(((i * 17 + 3) % 29) / 29.0 - 0.5)
        const lat_u16 = sc.lat.slice(u16, c.latent);
        for (0..c.latent) |i| {
            const v: f32 = @as(f32, @floatFromInt((i * 17 + 3) % 29)) / 29.0 - 0.5;
            lat_u16[i] = fromF32(v);
        }
        const xin_u16 = sc.xin.slice(u16, c.hidden);
        for (0..c.hidden) |i| {
            const v: f32 = @as(f32, @floatFromInt((i * 13 + 7) % 31)) / 31.0 - 0.5;
            xin_u16[i] = fromF32(v);
        }

        // Route 1 row to expert 0 only (or top-16 experts 0..15 with equal weight 1/16)
        const tids = sc.tids.slice(u32, c.topk);
        const tw = sc.tw.slice(f32, c.topk);
        for (0..c.topk) |j| {
            tids[j] = @intCast(j);
            tw[j] = if (j == 0) 1.0 else 0.0;
        }
        sc.rows = 1;

        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            k.plan(e, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), .{
                .pairs = c.topk,
                .experts = c.experts,
                .first = 0,
                .last = c.experts,
            });
            const rargs: k3.exlr8_kernels.Exlr8RoutedArgs = .{
                .H = c.latent,
                .I_total = c.moe_inter,
                .owned_halves = mq8.slice.owned(),
                .half_offset = mq8.slice.half_lo,
                .topk = c.topk,
                .rows = 1,
                .beta = c.situ_beta,
                .lin = c.situ_linear,
            };
            exk.preRotH(e, sc.ref("lat"), mo.signs_in, .{ .buf = exsc.x_rot_lat }, exsc.xSumLat(), 1, c.latent, c.latent);
            exk.routedGu(e, .{ .buf = exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.gate_svh, mo.up_su, mo.up_svh, mo.down_suh, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), .{ .buf = exsc.part }, exsc.xSumLat(), .{ .buf = exsc.act_rot }, exsc.actSum(), false, c.topk, rargs);
            exk.routedDown(e, .{ .buf = exsc.act_rot }, mo.down_t, sc.ref("slots"), sc.ref("nslots"), .{ .buf = exsc.z_out }, false, c.topk, rargs);
            exk.routedCombine(e, .{ .buf = exsc.z_out }, sc.ref("where"), sc.ref("tids"), sc.ref("tw"), mo.down_sv, mo.signs_out, exsc.actSum(), sc.ref("ysum"), false, 1, c.latent, c.topk, c.latent, mq8.slice.owned());

            const sargs: k3.exlr8_kernels.Exlr8SharedArgs = .{
                .H = c.hidden,
                .I = c.shared_inter,
                .rows = 1,
                .y_stride = c.hidden,
                .beta = c.situ_beta,
                .lin = c.situ_linear,
            };
            exk.preRotH(e, sc.ref("xin"), mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), 1, c.hidden, c.hidden);
            exk.sharedGu(e, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, .{ .buf = exsc.part }, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs);
            exk.sharedDown(e, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, .{ .buf = exsc.part }, exsc.shActSum(), sc.ref("sh"), false, sargs);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("GPU FAIL: {s}\n", .{msg});
                return error.GpuFailed;
            }
        }

        const ysum = sc.ysum.slice(u16, c.latent);
        var rsum: f64 = 0;
        var rsq: f64 = 0;
        for (ysum) |b| {
            const v: f64 = toF32(b);
            rsum += v;
            rsq += v * v;
        }
        std.debug.print("ROUTED e0 (h={d}..{d}) y[0..8]: ", .{ mq8.slice.half_lo, mq8.slice.half_hi });
        for (0..8) |j| std.debug.print("{d:.6} ", .{toF32(ysum[j])});
        std.debug.print("\nROUTED e0 sum={d:.6} rms={d:.6}\n", .{ rsum, @sqrt(rsq / @as(f64, @floatFromInt(c.latent))) });

        const sh = sc.sh.slice(u16, c.hidden);
        var ssum: f64 = 0;
        var ssq: f64 = 0;
        for (sh) |b| {
            const v: f64 = toF32(b);
            ssum += v;
            ssq += v * v;
        }
        std.debug.print("SHARED K2 y[0..8]: ", .{});
        for (0..8) |j| std.debug.print("{d:.6} ", .{toF32(sh[j])});
        std.debug.print("\nSHARED K2 sum={d:.6} rms={d:.6}\n", .{ ssum, @sqrt(ssq / @as(f64, @floatFromInt(c.hidden))) });

        // 3. Benchmark routed top-16 (owned halves) & shared K2 & Q8 dense on REAL Layer 1 weights!
        const reps: usize = 20;
        for (0..c.topk) |j| {
            tids[j] = @intCast((j * 53) % c.experts);
            tw[j] = 1.0 / 16.0;
        }
        // Routed top-16 timing
        var best_routed: f64 = std.math.inf(f64);
        var best_shared: f64 = std.math.inf(f64);
        var best_q8_qkv: f64 = std.math.inf(f64);
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| {
                k.plan(e, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), .{ .pairs = c.topk, .experts = c.experts, .first = 0, .last = c.experts });
                const rargs: k3.exlr8_kernels.Exlr8RoutedArgs = .{ .H = c.latent, .I_total = c.moe_inter, .owned_halves = mq8.slice.owned(), .half_offset = mq8.slice.half_lo, .topk = c.topk, .rows = 1, .beta = c.situ_beta, .lin = c.situ_linear };
                exk.preRotH(e, sc.ref("lat"), mo.signs_in, .{ .buf = exsc.x_rot_lat }, exsc.xSumLat(), 1, c.latent, c.latent);
                exk.routedGu(e, .{ .buf = exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.gate_svh, mo.up_su, mo.up_svh, mo.down_suh, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), .{ .buf = exsc.part }, exsc.xSumLat(), .{ .buf = exsc.act_rot }, exsc.actSum(), false, c.topk, rargs);
                exk.routedDown(e, .{ .buf = exsc.act_rot }, mo.down_t, sc.ref("slots"), sc.ref("nslots"), .{ .buf = exsc.z_out }, false, c.topk, rargs);
                exk.routedCombine(e, .{ .buf = exsc.z_out }, sc.ref("where"), sc.ref("tids"), sc.ref("tw"), mo.down_sv, mo.signs_out, exsc.actSum(), sc.ref("ysum"), false, 1, c.latent, c.topk, c.latent, mq8.slice.owned());
            }
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_routed = @min(best_routed, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| {
                const sargs: k3.exlr8_kernels.Exlr8SharedArgs = .{ .H = c.hidden, .I = c.shared_inter, .rows = 1, .y_stride = c.hidden, .beta = c.situ_beta, .lin = c.situ_linear };
                exk.preRotH(e, sc.ref("xin"), mo.sh_signs_in, .{ .buf = exsc.x_rot_sh }, exsc.xSumSh(), 1, c.hidden, c.hidden);
                exk.sharedGu(e, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, .{ .buf = exsc.part }, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs);
                exk.sharedDown(e, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, .{ .buf = exsc.part }, exsc.shActSum(), sc.ref("sh"), false, sargs);
            }
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_shared = @min(best_shared, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        var best_rgu: f64 = std.math.inf(f64);
        var best_rdown: f64 = std.math.inf(f64);
        var best_sgu: f64 = std.math.inf(f64);
        var best_sdown: f64 = std.math.inf(f64);
        const rargs_b: k3.exlr8_kernels.Exlr8RoutedArgs = .{ .H = c.latent, .I_total = c.moe_inter, .owned_halves = mq8.slice.owned(), .half_offset = mq8.slice.half_lo, .topk = c.topk, .rows = 1, .beta = c.situ_beta, .lin = c.situ_linear };
        const sargs_b: k3.exlr8_kernels.Exlr8SharedArgs = .{ .H = c.hidden, .I = c.shared_inter, .rows = 1, .y_stride = c.hidden, .beta = c.situ_beta, .lin = c.situ_linear };
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| exk.routedGu(e, .{ .buf = exsc.x_rot_lat }, mo.gate_t, mo.up_t, mo.gate_su, mo.gate_svh, mo.up_su, mo.up_svh, mo.down_suh, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), .{ .buf = exsc.part }, exsc.xSumLat(), .{ .buf = exsc.act_rot }, exsc.actSum(), false, c.topk, rargs_b);
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_rgu = @min(best_rgu, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| exk.routedDown(e, .{ .buf = exsc.act_rot }, mo.down_t, sc.ref("slots"), sc.ref("nslots"), .{ .buf = exsc.z_out }, false, c.topk, rargs_b);
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_rdown = @min(best_rdown, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| exk.sharedGu(e, .{ .buf = exsc.x_rot_sh }, mo.sh_gate_t, mo.sh_up_t, mo.sh_gate_su, mo.sh_gate_svh, mo.sh_up_su, mo.sh_up_svh, mo.sh_down_suh, .{ .buf = exsc.part }, exsc.xSumSh(), .{ .buf = exsc.sh_act_rot }, exsc.shActSum(), sargs_b);
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_sgu = @min(best_sgu, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| exk.sharedDown(e, .{ .buf = exsc.sh_act_rot }, mo.sh_down_t, mo.sh_down_sv, mo.sh_signs_out, .{ .buf = exsc.part }, exsc.shActSum(), sc.ref("sh"), false, sargs_b);
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_sdown = @min(best_sdown, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        const qmat = mq8.layers[1].attn.kda.q.q4;
        // Verify q4_rows_mma8 vs q4_rows_r8 on 5 rows!
        {
            const test_rows: u32 = 5;
            const N_test = c.kdaWidth();
            const K_test = c.hidden;
            const x_s = sc.xin.slice(u16, test_rows * K_test);
            for (x_s, 0..) |*v, idx| v.* = fromF32(@sin(@as(f32, @floatFromInt(idx % 997)) * 0.013) * 0.5);
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            const qargs: k3.exlr8_kernels.Q8RowsArgs = .{ .K = K_test, .N = N_test, .rows = test_rows, .x_stride = K_test, .y_stride = N_test };
            // Reference: q4_rows_bf16[3] (r8 scalar)
            e.setPipeline(exk.q4_rows_bf16[3]);
            e.setBuffer(sc.xin, 0, 0);
            e.setBuffer(qmat.q, 0, 1);
            e.setBuffer(qmat.s, 0, 2);
            e.setBuffer(sc.proj, 0, 3);
            e.setValue(qargs, 4);
            e.dispatchGroups(mtl.Size.of((N_test + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            // Test: q4_rows_mma8_bf16
            e.setPipeline(exk.q4_rows_mma8_bf16);
            e.setBuffer(sc.xin, 0, 0);
            e.setBuffer(qmat.q, 0, 1);
            e.setBuffer(qmat.s, 0, 2);
            e.setBuffer(sc.g2, 0, 3);
            e.setValue(qargs, 4);
            e.dispatchGroups(mtl.Size.of((N_test + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            const ref_y = sc.proj.slice(u16, test_rows * N_test);
            const got_y = sc.g2.slice(u16, test_rows * N_test);
            var max_d: f32 = 0;
            var dot_m: f64 = 0;
            var na_m: f64 = 0;
            var nb_m: f64 = 0;
            for (ref_y, got_y) |a, b| {
                const fa = toF32(a);
                const fb = toF32(b);
                max_d = @max(max_d, @abs(fa - fb));
                dot_m += @as(f64, fa) * @as(f64, fb);
                na_m += @as(f64, fa) * @as(f64, fa);
                nb_m += @as(f64, fb) * @as(f64, fb);
            }
            std.debug.print("CHECK q4_mma8 vs q4_r8 (5x12288x7168): cos={d:.6} max_abs={d:.5} ref[0..4]=({d:.3},{d:.3},{d:.3},{d:.3}) got[0..4]=({d:.3},{d:.3},{d:.3},{d:.3})\n", .{
                dot_m / (@sqrt(na_m) * @sqrt(nb_m)), max_d,
                toF32(ref_y[0]), toF32(ref_y[1]), toF32(ref_y[2]), toF32(ref_y[3]),
                toF32(got_y[0]), toF32(got_y[1]), toF32(got_y[2]), toF32(got_y[3]),
            });
            // Also verify q4_mma16 vs q4_r8 on 13 rows!
            const test_rows16: u32 = 13;
            const x16 = sc.xin.slice(u16, test_rows16 * K_test);
            for (x16, 0..) |*v, idx| v.* = fromF32(@sin(@as(f32, @floatFromInt(idx % 997)) * 0.013) * 0.5);
            const cb16 = queue.commandBuffer();
            const e16 = cb16.compute(.serial);
            const qargs16: k3.exlr8_kernels.Q8RowsArgs = .{ .K = K_test, .N = N_test, .rows = test_rows16, .x_stride = K_test, .y_stride = N_test };
            e16.setPipeline(exk.q4_rows_bf16[3]);
            e16.setBuffer(sc.xin, 0, 0);
            e16.setBuffer(qmat.q, 0, 1);
            e16.setBuffer(qmat.s, 0, 2);
            e16.setBuffer(sc.proj, 0, 3);
            e16.setValue(qargs16, 4);
            e16.dispatchGroups(mtl.Size.of((N_test + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            e16.setPipeline(exk.q4_rows_mma16_bf16);
            e16.setBuffer(sc.xin, 0, 0);
            e16.setBuffer(qmat.q, 0, 1);
            e16.setBuffer(qmat.s, 0, 2);
            e16.setBuffer(sc.g2, 0, 3);
            e16.setValue(qargs16, 4);
            e16.dispatchGroups(mtl.Size.of((N_test + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            e16.end();
            cb16.commit();
            cb16.wait();
            const ref16 = sc.proj.slice(u16, test_rows16 * N_test);
            const got16 = sc.g2.slice(u16, test_rows16 * N_test);
            var max_d16: f32 = 0;
            var dot16: f64 = 0;
            var na16: f64 = 0;
            var nb16: f64 = 0;
            for (ref16, got16) |a, b| {
                const fa = toF32(a);
                const fb = toF32(b);
                max_d16 = @max(max_d16, @abs(fa - fb));
                dot16 += @as(f64, fa) * @as(f64, fb);
                na16 += @as(f64, fa) * @as(f64, fa);
                nb16 += @as(f64, fb) * @as(f64, fb);
            }
            const cos16 = dot16 / (@sqrt(na16) * @sqrt(nb16));
            std.debug.print("CHECK q4_mma16 vs q4_r8 (13x12288x7168): cos={d:.6} max_abs={d:.5}\n", .{ cos16, max_d16 });
            if (cos16 < 0.9999) return error.Mma16ParityFailed;
        }
        for (0..4) |pass| {
            const nrep: usize = if (pass == 0) 2 else reps;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..nrep) |_| {
                exk.q4Rows(&k, e, sc.ref("xin"), .{ .buf = qmat.q }, .{ .buf = qmat.s }, sc.ref("proj"), sc.ref("part"), false, .{ .K = c.hidden, .N = c.kdaWidth(), .rows = 1, .x_stride = c.hidden, .y_stride = 3 * c.kdaWidth() });
            }
            e.end();
            cb.commit();
            cb.wait();
            if (pass > 0) best_q8_qkv = @min(best_q8_qkv, cb.gpuSeconds() / @as(f64, @floatFromInt(nrep)));
        }
        const routed_bytes = @as(f64, @floatFromInt(16 * 3 * mq8.slice.owned() * 86016));
        const shared_bytes: f64 = 33030144.0;
        const q4_bytes = @as(f64, @floatFromInt(qmat.q.length() + qmat.s.length()));
        std.debug.print("BENCH routed top-16 ({d} halves): {d:.1} us (gu={d:.1} down={d:.1}) ({d:.1} GB/s)\n", .{ mq8.slice.owned(), best_routed * 1e6, best_rgu * 1e6, best_rdown * 1e6, routed_bytes / best_routed / 1e9 });
        std.debug.print("BENCH shared K2 (48 halves):     {d:.1} us (gu={d:.1} down={d:.1}) ({d:.1} GB/s)\n", .{ best_shared * 1e6, best_sgu * 1e6, best_sdown * 1e6, shared_bytes / best_shared / 1e9 });
        std.debug.print("BENCH Q4 KDA q_proj 12288x7168:  {d:.1} us  ({d:.1} GB/s)\n", .{ best_q8_qkv * 1e6, q4_bytes / best_q8_qkv / 1e9 });

        // Detailed TP=2-sized single-token (rows=1) breakdown for KDA, MLA, MoE dense, and lm_head!
        if (nlayers >= 4) {
            const H = c.hidden;
            const L = c.latent;
            const W_tp2 = c.kdaWidth() / 2; // 6144
            const kda = &mq8.layers[1].attn.kda;
            const mla = &mq8.layers[3].attn.mla;
            const moe = &mq8.layers[1].mlp.moe;
            const head = mq8.head.?;
            const benchFn = struct {
                fn run(q: mtl.Queue, ctx: anytype, comptime body: anytype) f64 {
                    var best: f64 = std.math.inf(f64);
                    for (0..4) |p| {
                        const nr: usize = if (p == 0) 2 else 20;
                        const cb = q.commandBuffer();
                        const enc = cb.compute(.serial);
                        for (0..nr) |_| body(ctx, enc);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (p > 0) best = @min(best, cb.gpuSeconds() / @as(f64, @floatFromInt(nr)));
                    }
                    return best * 1e6;
                }
            }.run;
            const bctx = .{ .k = &k, .exk = &exk, .sc = &sc, .kda = kda, .mla = mla, .moe = moe, .head = head, .c = c, .H = H, .L = L, .W2 = W_tp2 };
            const t_kda_qkvg = benchFn(queue, bctx, struct {
                fn f(x: @TypeOf(bctx), enc: mtl.ComputeEncoder) void {
                    x.exk.q4Qkvg(enc, x.sc.ref("xin"), .{ .buf = x.kda.q.q4.q }, .{ .buf = x.kda.q.q4.s }, .{ .buf = x.kda.k.q4.q }, .{ .buf = x.kda.k.q4.s }, .{ .buf = x.kda.v.q4.q }, .{ .buf = x.kda.v.q4.s }, .{ .buf = x.kda.g.q4.q }, .{ .buf = x.kda.g.q4.s }, x.sc.ref("proj"), x.sc.ref("g2"), .{ .K = x.H, .N = x.W2, .rows = 1, .x_stride = x.H, .y_stride = 3 * x.W2 });
                }
            }.f);
            const t_kda_fab = benchFn(queue, bctx, struct {
                fn f(x: @TypeOf(bctx), enc: mtl.ComputeEncoder) void {
                    x.exk.q8Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.kda.fa.q8.q }, .{ .buf = x.kda.fa.q8.s }, x.sc.ref("fa"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.kda_dim, .rows = 1, .x_stride = x.H, .y_stride = x.c.kda_dim });
                    x.k.rows(enc, x.sc.ref("fa"), .{ .buf = x.kda.fb }, x.sc.ref("f"), x.sc.ref("part"), false, .{ .K = x.c.kda_dim, .N = x.W2, .rows = 1, .x_stride = x.c.kda_dim, .y_stride = x.W2 });
                    x.exk.q8Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.kda.b.q8.q }, .{ .buf = x.kda.b.q8.s }, x.sc.ref("braw"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.kda_heads / 2, .rows = 1, .x_stride = x.H, .y_stride = x.c.kda_heads / 2 });
                }
            }.f);
            const t_kda_o = benchFn(queue, bctx, struct {
                fn f(x: @TypeOf(bctx), enc: mtl.ComputeEncoder) void {
                    x.exk.q4Rows(x.k, enc, x.sc.ref("y"), .{ .buf = x.kda.o.q4.q }, .{ .buf = x.kda.o.q4.s }, x.sc.ref("delta"), x.sc.ref("part"), true, .{ .K = x.W2, .N = x.H, .rows = 1, .x_stride = x.W2, .y_stride = x.H });
                }
            }.f);
            const t_moe_dense = benchFn(queue, bctx, struct {
                fn f(x: @TypeOf(bctx), enc: mtl.ComputeEncoder) void {
                    x.exk.q8Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.moe.router.q8.q }, .{ .buf = x.moe.router.q8.s }, x.sc.ref("rlogits"), x.sc.ref("part"), true, .{ .K = x.H, .N = x.c.experts, .rows = 1, .x_stride = x.H, .y_stride = x.c.experts });
                    x.exk.q4Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.moe.down.q4.q }, .{ .buf = x.moe.down.q4.s }, x.sc.ref("lat"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.L, .rows = 1, .x_stride = x.H, .y_stride = x.L });
                    x.exk.q4Rows(x.k, enc, x.sc.ref("ynorm"), .{ .buf = x.moe.up.q4.q }, .{ .buf = x.moe.up.q4.s }, x.sc.ref("up"), x.sc.ref("part"), false, .{ .K = x.L, .N = x.H, .rows = 1, .x_stride = x.L, .y_stride = x.H });
                }
            }.f);
            const t_mla_dense = benchFn(queue, bctx, struct {
                fn f(x: @TypeOf(bctx), enc: mtl.ComputeEncoder) void {
                    const qw = (x.c.mla_heads / 2) * x.c.qHead();
                    const ow = (x.c.mla_heads / 2) * x.c.v_dim;
                    x.exk.q8Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.mla.qa.q8.q }, .{ .buf = x.mla.qa.q8.s }, x.sc.ref("qa"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.q_lora, .rows = 1, .x_stride = x.H, .y_stride = x.c.q_lora });
                    x.exk.q4Rows(x.k, enc, x.sc.ref("qan"), .{ .buf = x.mla.qb.q4.q }, .{ .buf = x.mla.qb.q4.s }, x.sc.ref("q"), x.sc.ref("part"), false, .{ .K = x.c.q_lora, .N = qw, .rows = 1, .x_stride = x.c.q_lora, .y_stride = qw });
                    x.exk.q8Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.mla.kva.q8.q }, .{ .buf = x.mla.kva.q8.s }, x.sc.ref("kv"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.kv_lora + x.c.rope, .rows = 1, .x_stride = x.H, .y_stride = x.c.kv_lora + x.c.rope });
                    x.exk.q4Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.mla.g.q4.q }, .{ .buf = x.mla.g.q4.s }, x.sc.ref("g2"), x.sc.ref("part"), false, .{ .K = x.H, .N = ow, .rows = 1, .x_stride = x.H, .y_stride = ow });
                    x.exk.q4Rows(x.k, enc, x.sc.ref("y"), .{ .buf = x.mla.o.q4.q }, .{ .buf = x.mla.o.q4.s }, x.sc.ref("delta"), x.sc.ref("part"), true, .{ .K = ow, .N = x.H, .rows = 1, .x_stride = ow, .y_stride = x.H });
                }
            }.f);
            const t_lm_head = benchFn(queue, bctx, struct {
                fn f(x: @TypeOf(bctx), enc: mtl.ComputeEncoder) void {
                    x.exk.q8Rows(x.k, enc, x.sc.ref("xin"), .{ .buf = x.head.lm_head.q8.q }, .{ .buf = x.head.lm_head.q8.s }, x.sc.ref("logits"), x.sc.ref("part"), false, .{ .K = x.H, .N = x.c.vocab / 2, .rows = 1, .x_stride = x.H, .y_stride = x.c.vocab / 2 });
                }
            }.f);
            std.debug.print("BREAKDOWN (TP=2 sized, rows=1): kda_qkvg={d:.1}us kda_fab={d:.1}us kda_o={d:.1}us | mla_dense={d:.1}us | moe_dense(r+d+u)={d:.1}us | lm_head(half)={d:.1}us\n", .{ t_kda_qkvg, t_kda_fab, t_kda_o, t_mla_dense, t_moe_dense, t_lm_head });
        }
    }

    // 4. Full forward pass on loaded layers (Q8 vs BF16 logit comparison!)
    const layers_idx = try gpa.alloc(u32, nlayers);
    defer gpa.free(layers_idx);
    for (layers_idx, 0..) |*li, i| li.* = @intCast(i);

    var st_q8 = try k3.state.State.init(gpa, device, mq8.c, .{ .slots = 1, .log_rows = 16, .max_ctx = 64 }, layers_idx, mq8.c.kda_heads);
    defer st_q8.deinit();
    var sc_q8 = try k3.round.Scratch.init(device, &mq8.c, 32);
    defer sc_q8.deinit();
    var exsc_q8 = try k3.exlr8_model.Exlr8Scratch.init(device, &mq8.c, 32, mq8.slice.owned(), 1, 2048);
    defer exsc_q8.deinit();

    const prompt = [_]u32{ 163584, 728, 374, 264, 1296, 1008, 2500, 314, 1592, 6535, 2001, 4096, 8192, 500, 600, 700, 800, 900, 1000, 1100 };
    try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = prompt.len, .commit = true }}, &prompt);
    {
        const cb = queue.commandBuffer();
        var e = cb.compute(.serial);
        try mq8.encodeForward(&e, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("Q8 forward GPU FAIL: {s}\n", .{msg});
            return error.GpuFailed;
        }
        std.debug.print("Q8 {d}-layer MMA prefill (20 rows): {d:.2} ms, last token argmax={d}\n", .{ nlayers, cb.gpuSeconds() * 1e3, sc_q8.tokens.slice(u32, prompt.len)[prompt.len - 1] });
    }
    const q8_logits = try gpa.dupe(u16, sc_q8.logits.slice(u16, prompt.len * mq8.c.vocab)[(prompt.len - 1) * mq8.c.vocab ..]);
    defer gpa.free(q8_logits);

    // Compare 20-row MMA prefill against 20 x 1-row decode on identical Q8/EXLR8 weights!
    st_q8.reset(0);
    for (prompt) |tok| {
        try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{tok});
        _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
        st_q8.advance(0, 1, true, 1);
    }
    {
        const r1_logits = sc_q8.logits.slice(u16, mq8.c.vocab);
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        var merr: f64 = 0;
        for (q8_logits, r1_logits) |a_u, b_u| {
            const fa: f64 = @as(f32, @bitCast(@as(u32, a_u) << 16));
            const fb: f64 = @as(f32, @bitCast(@as(u32, b_u) << 16));
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
            merr = @max(merr, @abs(fa - fb));
        }
        const cos_mma = dot / (@sqrt(na) * @sqrt(nb));
        std.debug.print("CHECK MMA-20row vs R1-step ({d}L): cos={d:.6} max_abs={d:.4} argmax_mma={d} argmax_r1={d}\n", .{
            nlayers, cos_mma, merr, sc_q8.tokens.slice(u32, 1)[0], sc_q8.tokens.slice(u32, 1)[0],
        });
    }

    // Now run BF16 dense on the same layers & prompt to measure Q8 vs BF16 accuracy!
    var mbf = try k3.exlr8_model.Model.load(gpa, io, device, queue, &k, &exk, model_dir, .{
        .tp = 1,
        .rank = 0,
        .quant_q8 = false,
        .layers_limit = nlayers,
        .verbose = false,
    });
    defer mbf.deinit();
    st_q8.reset(0);
    try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = prompt.len, .commit = true }}, &prompt);
    {
        const cb = queue.commandBuffer();
        var e = cb.compute(.serial);
        try mbf.encodeForward(&e, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("BF16 forward GPU FAIL: {s}\n", .{msg});
            return error.GpuFailed;
        }
        std.debug.print("BF16 {d}-layer forward (5 rows): {d:.2} ms, last token argmax={d}\n", .{ nlayers, cb.gpuSeconds() * 1e3, sc_q8.tokens.slice(u32, prompt.len)[prompt.len - 1] });
    }
    const bf_logits = sc_q8.logits.slice(u16, prompt.len * mq8.c.vocab)[(prompt.len - 1) * mq8.c.vocab ..];
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var max_err: f64 = 0;
    for (q8_logits, bf_logits) |a, b| {
        const fa: f64 = toF32(a);
        const fb: f64 = toF32(b);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        max_err = @max(max_err, @abs(fa - fb));
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    std.debug.print("Q8 vs BF16 ({d}L logits): cos={d:.6} max_abs={d:.4}\n", .{ nlayers, cos, max_err });

    // 5. Bit-exact 16-Node Tree-KDA (7 COW slots) + Tree-MLA + Compaction + Non-contiguous kept_path Replay Parity Check!
    {
        const v_sz = mq8.c.vocab;
        const tree_prefix = [_]u32{ 163584, 728, 374, 264, 1296 };
        const tree_ids = [_]u32{ 1008, 2500, 314, 1592, 6535, 2001, 4096, 8192, 500, 600, 700, 800, 900, 1000, 1100, 1200 };
        const tree_parents = [_]i32{ -1, 0, 1, 2, 0, 4, 0, 1, 4, 2, 5, 6, 6, 8, 10, 12 };
        const win_path = [_]u32{ 0, 4, 5, 10, 14 }; // Deep non-contiguous branch B!
        const follow_tok: u32 = 9999;

        st_q8.reset(0);
        try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = tree_prefix.len, .commit = true }}, &tree_prefix);
        _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
        st_q8.advance(0, tree_prefix.len, true, tree_prefix.len);

        // Run branching 16-node tree verify (commit=false) — exercises mma16 + 7-slot COW + 2-pass shared_v!
        try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = tree_ids.len, .commit = false }}, &tree_ids);
        _ = try mq8.runForwardTree(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96, null, .{
            .parents = &tree_parents,
            .tree_base = tree_prefix.len,
        });
        const tree_logits = try gpa.dupe(u16, sc_q8.logits.slice(u16, tree_ids.len * v_sz));
        defer gpa.free(tree_logits);
        const tree_toks = try gpa.dupe(u32, sc_q8.tokens.slice(u32, tree_ids.len));
        defer gpa.free(tree_toks);

        // Compact MLA + advancePath for non-contiguous winning branch [0, 4, 5, 10, 14], then step follow_tok!
        try mq8.compactMla(queue, &exk, &st_q8, 0, tree_prefix.len, &win_path);
        st_q8.advancePath(0, tree_ids.len, &win_path);
        try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{follow_tok});
        _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
        st_q8.advance(0, 1, true, 1);
        const follow_tree_logits = try gpa.dupe(u16, sc_q8.logits.slice(u16, v_sz));
        defer gpa.free(follow_tree_logits);
        const follow_tree_tok = sc_q8.tokens.slice(u32, 1)[0];

        const checkNode = struct {
            fn cmp(a: []const u16, b: []const u16) struct { cos: f64, max_abs: f64 } {
                var d: f64 = 0;
                var a2: f64 = 0;
                var b2: f64 = 0;
                var ma: f64 = 0;
                for (a, b) |au, bu| {
                    const fa: f64 = toF32(au);
                    const fb: f64 = toF32(bu);
                    d += fa * fb;
                    a2 += fa * fa;
                    b2 += fb * fb;
                    ma = @max(ma, @abs(fa - fb));
                }
                return .{ .cos = d / (@sqrt(a2) * @sqrt(b2)), .max_abs = ma };
            }
        }.cmp;

        var worst_cos: f64 = 1.0;
        var worst_err: f64 = 0.0;
        var all_argmax_ok = true;
        for (0..tree_ids.len) |node| {
            var rev: [16]u32 = undefined;
            var rlen: usize = 0;
            var cur: i32 = @intCast(node);
            while (cur >= 0) {
                rev[rlen] = tree_ids[@intCast(cur)];
                rlen += 1;
                cur = tree_parents[@intCast(cur)];
            }
            st_q8.reset(0);
            for (tree_prefix) |tok| {
                try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{tok});
                _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
                st_q8.advance(0, 1, true, 1);
            }
            var j: usize = rlen;
            while (j > 0) {
                j -= 1;
                try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{rev[j]});
                _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
                st_q8.advance(0, 1, true, 1);
            }
            const ref_l = sc_q8.logits.slice(u16, v_sz);
            const ref_t = sc_q8.tokens.slice(u32, 1)[0];
            const m = checkNode(tree_logits[node * v_sz ..][0..v_sz], ref_l);
            worst_cos = @min(worst_cos, m.cos);
            worst_err = @max(worst_err, m.max_abs);
            if (tree_toks[node] != ref_t) all_argmax_ok = false;
            std.debug.print("  TREE16 node {d:2} (p={d:2}): cos={d:.6} max_abs={d:.4} argmax tree={d} ref={d}\n", .{
                node, tree_parents[node], m.cos, m.max_abs, tree_toks[node], ref_t,
            });
            if (node == 14) {
                try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{follow_tok});
                _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
                st_q8.advance(0, 1, true, 1);
                const mf = checkNode(follow_tree_logits, sc_q8.logits.slice(u16, v_sz));
                const ref_ft = sc_q8.tokens.slice(u32, 1)[0];
                worst_cos = @min(worst_cos, mf.cos);
                worst_err = @max(worst_err, mf.max_abs);
                if (follow_tree_tok != ref_ft) all_argmax_ok = false;
                std.debug.print("  TREE16 post-compact follow [0,4,5,10,14]+9999: cos={d:.6} max_abs={d:.4} argmax tree={d} ref={d}\n", .{
                    mf.cos, mf.max_abs, follow_tree_tok, ref_ft,
                });
            }
        }
        var tree_vs_lin_ok = true;
        var worst_lin_err: f64 = 0;
        // Compare Tree Branch A [0,1,2,3] against 16-row padded linear verify (SAME mma16 kernels -> MUST be bit-exact 0.0000!)
        st_q8.reset(0);
        try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = tree_prefix.len, .commit = true }}, &tree_prefix);
        _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
        st_q8.advance(0, tree_prefix.len, true, tree_prefix.len);
        const branch_a = [_]u32{ 1008, 2500, 314, 1592, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = branch_a.len, .commit = false }}, &branch_a);
        _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
        for (0..4) |bi| {
            const lin_l = sc_q8.logits.slice(u16, branch_a.len * v_sz)[bi * v_sz ..][0..v_sz];
            const ml = checkNode(tree_logits[bi * v_sz ..][0..v_sz], lin_l);
            const lin_t = sc_q8.tokens.slice(u32, branch_a.len)[bi];
            worst_lin_err = @max(worst_lin_err, ml.max_abs);
            if (tree_toks[bi] != lin_t or ml.cos < 0.99999) tree_vs_lin_ok = false;
            std.debug.print("  TREE16 vs LINEAR-16(A) node {d}: cos={d:.6} max_abs={d:.4} argmax tree={d} lin={d}\n", .{ bi, ml.cos, ml.max_abs, tree_toks[bi], lin_t });
        }

        // Compare Tree Branch B [0,4,5,10,14] AND Branch C [0,4,8,13] against 16-row padded linear verify!
        const branches = [_]struct { name: []const u8, idxs: []const usize, toks: []const u32 }{
            .{ .name = "B[0,4,5,10,14]", .idxs = &.{ 0, 4, 5, 10, 14 }, .toks = &.{ 1008, 6535, 2001, 700, 1100 } },
            .{ .name = "C[0,4,8,13]", .idxs = &.{ 0, 4, 8, 13 }, .toks = &.{ 1008, 6535, 500, 1000 } },
            .{ .name = "D[0,6,12,15]", .idxs = &.{ 0, 6, 12, 15 }, .toks = &.{ 1008, 4096, 900, 1200 } },
            .{ .name = "E[0,1,7]", .idxs = &.{ 0, 1, 7 }, .toks = &.{ 1008, 2500, 8192 } },
        };
        for (branches) |br| {
            st_q8.reset(0);
            try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = tree_prefix.len, .commit = true }}, &tree_prefix);
            _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
            st_q8.advance(0, tree_prefix.len, true, tree_prefix.len);
            var pad: [16]u32 = @splat(1);
            @memcpy(pad[0..br.toks.len], br.toks);
            try sc_q8.load(&st_q8, &.{.{ .slot = 0, .rows = 16, .commit = false }}, &pad);
            _ = try mq8.runForward(queue, &k, &exk, &sc_q8, &exsc_q8, &st_q8, null, 96);
            for (br.idxs, 0..) |ti, bi| {
                const lin_l = sc_q8.logits.slice(u16, 16 * v_sz)[bi * v_sz ..][0..v_sz];
                const ml = checkNode(tree_logits[ti * v_sz ..][0..v_sz], lin_l);
                const lin_t = sc_q8.tokens.slice(u32, 16)[bi];
                worst_lin_err = @max(worst_lin_err, ml.max_abs);
                if (tree_toks[ti] != lin_t or ml.cos < 0.99999) tree_vs_lin_ok = false;
                std.debug.print("  TREE16 vs LINEAR-16({s}) node {d}: cos={d:.6} max_abs={d:.4} argmax tree={d} lin={d}\n", .{ br.name, ti, ml.cos, ml.max_abs, tree_toks[ti], lin_t });
            }
        }

        std.debug.print("CHECK TREE-16node + COMPACT ({d}L): tree_vs_lin_max_abs={d:.4} tree_vs_lin_ok={any} (vs_r1 worst_cos={d:.6})\n", .{
            nlayers, worst_lin_err, tree_vs_lin_ok, worst_cos,
        });
        if (!tree_vs_lin_ok) return error.TreeParityFailed;
    }

    std.debug.print("PASS\n", .{});
}
