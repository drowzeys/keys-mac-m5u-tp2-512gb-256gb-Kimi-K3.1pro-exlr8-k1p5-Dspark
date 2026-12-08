//! Metal pipelines and dispatch helpers for Kimi K3.1 EXLR8 (pmul1x-f16 K1.5/K2), Q8 dense projections, and TP=2 Pair sync.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("kernels.zig");
const Ref = kernels.Ref;

pub const Exlr8RoutedArgs = extern struct {
    H: u32,
    I_total: u32,
    owned_halves: u32,
    half_offset: u32,
    topk: u32,
    rows: u32,
    beta: f32,
    lin: f32,
};

pub const Exlr8SharedArgs = extern struct {
    H: u32,
    I: u32,
    rows: u32,
    y_stride: u32,
    beta: f32,
    lin: f32,
};

pub const Q8RowsArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    w_stride: u32 = 0,
    beta: f32 = 0,
    lin: f32 = 0,
};

pub const Q8QuantArgs = extern struct {
    K: u32,
    N: u32,
    src_stride: u32,
    src_col0: u32,
};

pub const DsaIndexArgs = extern struct {
    idx_cache: u64,
    rows: u32,
    slot_keys: u32,
    score_stride: u32,
    eps: f32,
    key_scale: f32,
    head_scale: f32,
};

pub const KdaTreeMeta = extern struct {
    kept_path: [16]u32,
    parents: [16]i32,
};

pub const MlaCompactArgs = extern struct {
    mla_cache: u64,
    idx_cache: u64,
    slot: u32,
    slot_keys: u32,
    base_pos: u32,
    path_len: u32,
    has_idx: u32,
    path: [16]u32,
};

const row_blocks = [_]u32{ 1, 2, 4, 8 };

fn rowBlock(rows: u32) usize {
    for (row_blocks, 0..) |rb, i| if (rows <= rb) return i;
    return row_blocks.len - 1;
}

fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

pub const Exlr8Kernels = struct {
    pre_rot: mtl.Pipeline,
    pre_rot_h: mtl.Pipeline,
    routed_gu_r1_part: mtl.Pipeline,
    routed_gu_r1_epi: mtl.Pipeline,
    routed_gu_v_part: mtl.Pipeline,
    routed_gu_v_epi: mtl.Pipeline,
    routed_gu_r4: mtl.Pipeline,
    routed_down: [2]mtl.Pipeline,
    routed_down_v: mtl.Pipeline,
    routed_combine_bf16: mtl.Pipeline,
    routed_combine_f32: mtl.Pipeline,
    shared_gu_r1_part: mtl.Pipeline,
    shared_gu_r1_epi: mtl.Pipeline,
    shared_gu_v_part: [3]mtl.Pipeline,
    shared_gu_v_epi: mtl.Pipeline,
    shared_gu_r4: mtl.Pipeline,
    shared_down_r1_part: mtl.Pipeline,
    shared_down_bf16_r1_epi: mtl.Pipeline,
    shared_down_f32_r1_epi: mtl.Pipeline,
    shared_down_v_part: [3]mtl.Pipeline,
    shared_down_bf16_v_epi: mtl.Pipeline,
    shared_down_f32_v_epi: mtl.Pipeline,
    shared_down_bf16_r4: mtl.Pipeline,
    shared_down_f32_r4: mtl.Pipeline,
    pair_sum_bf16: mtl.Pipeline,
    pair_sum_res_norm: mtl.Pipeline,
    pair_moe_exchange: mtl.Pipeline,
    pair_gather_bf16: mtl.Pipeline,
    q8_quantize: mtl.Pipeline,
    q8_rows_bf16: [4]mtl.Pipeline,
    q8_rows_f32: [4]mtl.Pipeline,
    q8_rows_small_bf16: [4]mtl.Pipeline,
    q8_rows_small_f32: [4]mtl.Pipeline,
    q8_glu: [4]mtl.Pipeline,
    q8_slice_mma: mtl.Pipeline,
    q8_rows_mma8_bf16: mtl.Pipeline,
    q8_rows_mma8_f32: mtl.Pipeline,
    q8_rows_mma16_bf16: mtl.Pipeline,
    q8_rows_mma16_f32: mtl.Pipeline,
    q4_quantize: mtl.Pipeline,
    q4_rows_bf16: [4]mtl.Pipeline,
    q4_rows_f32: [4]mtl.Pipeline,
    q4_rows_add: [4]mtl.Pipeline,
    q4_qkvg: [4]mtl.Pipeline,
    q4_glu: [4]mtl.Pipeline,
    q4_slice_mma: mtl.Pipeline,
    q4_rows_mma8_bf16: mtl.Pipeline,
    q4_rows_mma8_f32: mtl.Pipeline,
    q4_rows_add_mma8: mtl.Pipeline,
    q4_qkvg_mma8: mtl.Pipeline,
    q4_rows_mma16_bf16: mtl.Pipeline,
    q4_rows_mma16_f32: mtl.Pipeline,
    q4_rows_add_mma16: mtl.Pipeline,
    q4_qkvg_mma16: mtl.Pipeline,
    bf16_k128_mma: mtl.Pipeline,
    dsa_key: mtl.Pipeline,
    dsa_scores: mtl.Pipeline,
    dsa_topk: mtl.Pipeline,
    mla_attend_sparse: mtl.Pipeline,
    mla_merge_sparse: mtl.Pipeline,
    mla_qlat_r1: mtl.Pipeline,
    mla_qlat_r4: mtl.Pipeline,
    mla_qlat_r8: mtl.Pipeline,
    mla_uv_r1: mtl.Pipeline,
    mla_uv_r4: mtl.Pipeline,
    mla_uv_r8: mtl.Pipeline,
    router_plan_r1: mtl.Pipeline,
    router_plan_v: mtl.Pipeline,
    route_topk_fast: mtl.Pipeline,
    router_plan_many: mtl.Pipeline,
    res_norm_tap: mtl.Pipeline,
    kda_tree_qkv: mtl.Pipeline,
    kda_tree_state: mtl.Pipeline,
    kda_tree_out: mtl.Pipeline,
    mla_attend_tree: mtl.Pipeline,
    dsa_scores_tree: mtl.Pipeline,
    mla_compact: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Exlr8Kernels {
        var k: Exlr8Kernels = undefined;
        k.pre_rot = try mtl.Pipeline.init(device, lib, "k3_exlr8_pre_rot", false);
        k.pre_rot_h = try mtl.Pipeline.init(device, lib, "k3_exlr8_pre_rot_h", false);
        k.routed_gu_r1_part = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_gu_r1_part", false);
        k.routed_gu_r1_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_gu_r1_epi", false);
        k.routed_gu_v_part = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_gu_v_part", false);
        k.routed_gu_v_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_gu_v_epi", false);
        k.routed_gu_r4 = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_gu_r4", false);
        k.routed_down_v = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_down_v", false);
        k.routed_combine_bf16 = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_combine_bf16", false);
        k.routed_combine_f32 = try mtl.Pipeline.init(device, lib, "k3_exlr8_routed_combine_f32", false);
        k.shared_gu_r1_part = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_gu_r1_part", false);
        k.shared_gu_r1_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_gu_r1_epi", false);
        for ([_]u32{ 2, 4, 8 }, 0..) |nr, i| {
            var buf: [48]u8 = undefined;
            k.shared_gu_v_part[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_exlr8_shared_gu_v_part_r{d}", .{nr}), false);
            k.shared_down_v_part[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_exlr8_shared_down_v_part_r{d}", .{nr}), false);
        }
        k.shared_gu_v_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_gu_v_epi", false);
        k.shared_gu_r4 = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_gu_r4", false);
        k.shared_down_r1_part = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_r1_part", false);
        k.shared_down_bf16_r1_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_bf16_r1_epi", false);
        k.shared_down_f32_r1_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_f32_r1_epi", false);
        k.shared_down_bf16_v_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_bf16_v_epi", false);
        k.shared_down_f32_v_epi = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_f32_v_epi", false);
        k.shared_down_bf16_r4 = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_bf16_r4", false);
        k.shared_down_f32_r4 = try mtl.Pipeline.init(device, lib, "k3_exlr8_shared_down_f32_r4", false);
        k.pair_sum_bf16 = try mtl.Pipeline.init(device, lib, "k3_pair_sum_bf16", false);
        k.pair_sum_res_norm = try mtl.Pipeline.init(device, lib, "k3_pair_sum_res_norm", false);
        k.pair_moe_exchange = try mtl.Pipeline.init(device, lib, "k3_pair_moe_exchange", false);
        k.pair_gather_bf16 = try mtl.Pipeline.init(device, lib, "k3_pair_gather_bf16", false);
        k.q8_quantize = try mtl.Pipeline.init(device, lib, "k3_q8_quantize", false);
        k.q8_slice_mma = try mtl.Pipeline.init(device, lib, "k3_q8_slice_mma", false);
        k.q8_rows_mma8_bf16 = try mtl.Pipeline.init(device, lib, "k3_q8_rows_mma8_bf16", false);
        k.q8_rows_mma8_f32 = try mtl.Pipeline.init(device, lib, "k3_q8_rows_mma8_f32", false);
        k.q8_rows_mma16_bf16 = try mtl.Pipeline.init(device, lib, "k3_q8_rows_mma16_bf16", false);
        k.q8_rows_mma16_f32 = try mtl.Pipeline.init(device, lib, "k3_q8_rows_mma16_f32", false);
        k.q4_quantize = try mtl.Pipeline.init(device, lib, "k3_q4_quantize", false);
        k.q4_slice_mma = try mtl.Pipeline.init(device, lib, "k3_q4_slice_mma", false);
        k.q4_rows_mma8_bf16 = try mtl.Pipeline.init(device, lib, "k3_q4_rows_mma8_bf16", false);
        k.q4_rows_mma8_f32 = try mtl.Pipeline.init(device, lib, "k3_q4_rows_mma8_f32", false);
        k.q4_rows_add_mma8 = try mtl.Pipeline.init(device, lib, "k3_q4_rows_add_mma8", false);
        k.q4_qkvg_mma8 = try mtl.Pipeline.init(device, lib, "k3_q4_qkvg_mma8", false);
        k.q4_rows_mma16_bf16 = try mtl.Pipeline.init(device, lib, "k3_q4_rows_mma16_bf16", false);
        k.q4_rows_mma16_f32 = try mtl.Pipeline.init(device, lib, "k3_q4_rows_mma16_f32", false);
        k.q4_rows_add_mma16 = try mtl.Pipeline.init(device, lib, "k3_q4_rows_add_mma16", false);
        k.q4_qkvg_mma16 = try mtl.Pipeline.init(device, lib, "k3_q4_qkvg_mma16", false);
        k.bf16_k128_mma = try mtl.Pipeline.init(device, lib, "k3_bf16_k128_mma", false);
        k.dsa_key = try mtl.Pipeline.init(device, lib, "k3_dsa_key", false);
        k.dsa_scores = try mtl.Pipeline.init(device, lib, "k3_dsa_scores", false);
        k.dsa_topk = try mtl.Pipeline.init(device, lib, "k3_dsa_topk", false);
        k.mla_attend_sparse = try mtl.Pipeline.init(device, lib, "k3_mla_attend_sparse", false);
        k.mla_merge_sparse = try mtl.Pipeline.init(device, lib, "k3_mla_merge_sparse", false);
        k.mla_qlat_r1 = try mtl.Pipeline.init(device, lib, "k3_mla_qlat_r1", false);
        k.mla_qlat_r4 = try mtl.Pipeline.init(device, lib, "k3_mla_qlat_r4", false);
        k.mla_qlat_r8 = try mtl.Pipeline.init(device, lib, "k3_mla_qlat_r8", false);
        k.mla_uv_r1 = try mtl.Pipeline.init(device, lib, "k3_mla_uv_r1", false);
        k.mla_uv_r4 = try mtl.Pipeline.init(device, lib, "k3_mla_uv_r4", false);
        k.mla_uv_r8 = try mtl.Pipeline.init(device, lib, "k3_mla_uv_r8", false);
        k.router_plan_r1 = try mtl.Pipeline.init(device, lib, "k3_router_plan_r1", false);
        k.router_plan_v = try mtl.Pipeline.init(device, lib, "k3_router_plan_v", false);
        k.route_topk_fast = try mtl.Pipeline.init(device, lib, "k3_route_topk_fast", false);
        k.router_plan_many = try mtl.Pipeline.init(device, lib, "k3_router_plan_many", false);
        k.res_norm_tap = try mtl.Pipeline.init(device, lib, "k3_res_norm_tap", false);
        k.kda_tree_qkv = try mtl.Pipeline.init(device, lib, "k3_kda_tree_qkv", false);
        k.kda_tree_state = try mtl.Pipeline.init(device, lib, "k3_kda_tree_state", false);
        k.kda_tree_out = try mtl.Pipeline.init(device, lib, "k3_kda_tree_out", false);
        k.mla_attend_tree = try mtl.Pipeline.init(device, lib, "k3_mla_attend_tree", false);
        k.dsa_scores_tree = try mtl.Pipeline.init(device, lib, "k3_dsa_scores_tree", false);
        k.mla_compact = try mtl.Pipeline.init(device, lib, "k3_mla_compact", false);
        for ([_]u32{ 1, 4 }, 0..) |rp, i| {
            var buf: [48]u8 = undefined;
            k.routed_down[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_exlr8_routed_down_r{d}", .{rp}), false);
        }
        for (row_blocks, 0..) |rb, i| {
            var buf: [48]u8 = undefined;
            k.q8_rows_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q8_rows_bf16_r{d}", .{rb}), false);
            k.q8_rows_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q8_rows_f32_r{d}", .{rb}), false);
            k.q8_rows_small_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q8_rows_small_bf16_r{d}", .{rb}), false);
            k.q8_rows_small_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q8_rows_small_f32_r{d}", .{rb}), false);
            k.q8_glu[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q8_glu_r{d}", .{rb}), false);
            k.q4_rows_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q4_rows_bf16_r{d}", .{rb}), false);
            k.q4_rows_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q4_rows_f32_r{d}", .{rb}), false);
            k.q4_rows_add[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q4_rows_add_r{d}", .{rb}), false);
            k.q4_qkvg[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q4_qkvg_r{d}", .{rb}), false);
            k.q4_glu[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_q4_glu_r{d}", .{rb}), false);
        }
        return k;
    }

    pub fn deinit(k: *Exlr8Kernels) void {
        k.pre_rot.deinit();
        k.pre_rot_h.deinit();
        k.routed_gu_r1_part.deinit();
        k.routed_gu_r1_epi.deinit();
        k.routed_gu_v_part.deinit();
        k.routed_gu_v_epi.deinit();
        k.routed_gu_r4.deinit();
        k.routed_down_v.deinit();
        k.routed_combine_bf16.deinit();
        k.routed_combine_f32.deinit();
        k.shared_gu_r1_part.deinit();
        k.shared_gu_r1_epi.deinit();
        for (&k.shared_gu_v_part) |*p| p.deinit();
        k.shared_gu_v_epi.deinit();
        k.shared_gu_r4.deinit();
        k.shared_down_r1_part.deinit();
        k.shared_down_bf16_r1_epi.deinit();
        k.shared_down_f32_r1_epi.deinit();
        for (&k.shared_down_v_part) |*p| p.deinit();
        k.shared_down_bf16_v_epi.deinit();
        k.shared_down_f32_v_epi.deinit();
        k.shared_down_bf16_r4.deinit();
        k.shared_down_f32_r4.deinit();
        k.pair_sum_bf16.deinit();
        k.pair_sum_res_norm.deinit();
        k.pair_moe_exchange.deinit();
        k.pair_gather_bf16.deinit();
        k.q8_quantize.deinit();
        k.q8_slice_mma.deinit();
        k.q8_rows_mma8_bf16.deinit();
        k.q8_rows_mma8_f32.deinit();
        k.q8_rows_mma16_bf16.deinit();
        k.q8_rows_mma16_f32.deinit();
        k.q4_quantize.deinit();
        k.q4_slice_mma.deinit();
        k.q4_rows_mma8_bf16.deinit();
        k.q4_rows_mma8_f32.deinit();
        k.q4_rows_add_mma8.deinit();
        k.q4_qkvg_mma8.deinit();
        k.q4_rows_mma16_bf16.deinit();
        k.q4_rows_mma16_f32.deinit();
        k.q4_rows_add_mma16.deinit();
        k.q4_qkvg_mma16.deinit();
        k.bf16_k128_mma.deinit();
        k.dsa_key.deinit();
        k.dsa_scores.deinit();
        k.dsa_topk.deinit();
        k.mla_attend_sparse.deinit();
        k.mla_merge_sparse.deinit();
        k.mla_qlat_r1.deinit();
        k.mla_qlat_r4.deinit();
        k.mla_qlat_r8.deinit();
        k.mla_uv_r1.deinit();
        k.mla_uv_r4.deinit();
        k.mla_uv_r8.deinit();
        k.router_plan_r1.deinit();
        k.router_plan_v.deinit();
        k.route_topk_fast.deinit();
        k.router_plan_many.deinit();
        k.res_norm_tap.deinit();
        k.kda_tree_qkv.deinit();
        k.kda_tree_state.deinit();
        k.kda_tree_out.deinit();
        k.mla_attend_tree.deinit();
        k.dsa_scores_tree.deinit();
        k.mla_compact.deinit();
        for (&k.routed_down) |*p| p.deinit();
        for (&k.q8_rows_bf16) |*p| p.deinit();
        for (&k.q8_rows_f32) |*p| p.deinit();
        for (&k.q8_rows_small_bf16) |*p| p.deinit();
        for (&k.q8_rows_small_f32) |*p| p.deinit();
        for (&k.q8_glu) |*p| p.deinit();
        for (&k.q4_rows_bf16) |*p| p.deinit();
        for (&k.q4_rows_f32) |*p| p.deinit();
        for (&k.q4_rows_add) |*p| p.deinit();
        for (&k.q4_qkvg) |*p| p.deinit();
        for (&k.q4_glu) |*p| p.deinit();
    }

    pub fn preRot(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, signs_in: Ref, x_rot: Ref, x_sum: Ref, rows: u32, H: u32, stride: u32) void {
        e.setPipeline(k.pre_rot);
        bind(e, .{ x, signs_in, x_rot, x_sum });
        e.setValue([2]u32{ H, stride }, 4);
        e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn preRotH(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, signs_in: Ref, x_rot_h: Ref, x_sum: Ref, rows: u32, H: u32, stride: u32) void {
        e.setPipeline(k.pre_rot_h);
        bind(e, .{ x, signs_in, x_rot_h, x_sum });
        e.setValue([2]u32{ H, stride }, 4);
        e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn routedGuPart(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        x_rot: Ref,
        gate_t: Ref,
        up_t: Ref,
        gate_su: Ref,
        up_su: Ref,
        slots: Ref,
        nslots: Ref,
        part: Ref,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        const ksplit: u32 = if (a.owned_halves <= 8) 4 else 2;
        e.setPipeline(k.routed_gu_r1_part);
        bind(e, .{ x_rot, gate_t, up_t, gate_su, up_su, slots, nslots, part });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.owned_halves, max_slots, 2 * ksplit), mtl.Size.of(128, 1, 1));
    }

    pub fn routedGuEpi(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        part: Ref,
        gate_su: Ref,
        up_su: Ref,
        gate_svh: Ref,
        up_svh: Ref,
        down_suh: Ref,
        slots: Ref,
        nslots: Ref,
        x_sum: Ref,
        act_rot: Ref,
        act_sum: Ref,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        e.setPipeline(k.routed_gu_r1_epi);
        bind(e, .{ part, gate_su, up_su, gate_svh, up_svh, down_suh, slots, nslots, x_sum, act_rot, act_sum });
        e.setValue(a, 11);
        e.dispatchGroups(mtl.Size.of(a.owned_halves, max_slots, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn routedGu(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        x_rot: Ref,
        gate_t: Ref,
        up_t: Ref,
        gate_su: Ref,
        gate_svh: Ref,
        up_su: Ref,
        up_svh: Ref,
        down_suh: Ref,
        slots: Ref,
        nslots: Ref,
        pairs: Ref,
        part: Ref,
        x_sum: Ref,
        act_rot: Ref,
        act_sum: Ref,
        many: bool,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        if (!many) {
            k.routedGuPart(e, x_rot, gate_t, up_t, gate_su, up_su, slots, nslots, part, max_slots, a);
            k.routedGuEpi(e, part, gate_su, up_su, gate_svh, up_svh, down_suh, slots, nslots, x_sum, act_rot, act_sum, max_slots, a);
            return;
        }
        e.setPipeline(k.routed_gu_r4);
        bind(e, .{ x_rot, gate_t, up_t, gate_su, gate_svh, up_su, up_svh, down_suh, slots, nslots, pairs, act_rot });
        e.setValue(a, 12);
        e.dispatchGroups(mtl.Size.of(a.owned_halves, max_slots, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn routedDown(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        act_rot: Ref,
        down_t: Ref,
        slots: Ref,
        nslots: Ref,
        z_out: Ref,
        many: bool,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        e.setPipeline(k.routed_down[@intFromBool(many)]);
        bind(e, .{ act_rot, down_t, slots, nslots, z_out });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.H / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn routedGuVerifyPart(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        x_rot: Ref,
        gate_t: Ref,
        up_t: Ref,
        gate_su: Ref,
        up_su: Ref,
        slots: Ref,
        nslots: Ref,
        pairs: Ref,
        part: Ref,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        e.setPipeline(k.routed_gu_v_part);
        bind(e, .{ x_rot, gate_t, up_t, gate_su, up_su, slots, nslots, pairs, part });
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(a.owned_halves, max_slots, 2), mtl.Size.of(128, 1, 1));
    }

    pub fn routedGuVerifyEpi(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        part: Ref,
        gate_su: Ref,
        up_su: Ref,
        gate_svh: Ref,
        up_svh: Ref,
        down_suh: Ref,
        slots: Ref,
        nslots: Ref,
        pairs: Ref,
        x_sum: Ref,
        act_rot: Ref,
        act_sum: Ref,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        e.setPipeline(k.routed_gu_v_epi);
        bind(e, .{ part, gate_su, up_su, gate_svh, up_svh, down_suh, slots, nslots, pairs, x_sum, act_rot, act_sum });
        e.setValue(a, 12);
        e.dispatchGroups(mtl.Size.of(a.owned_halves, max_slots, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn routedDownVerify(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        act_rot: Ref,
        down_t: Ref,
        slots: Ref,
        nslots: Ref,
        z_out: Ref,
        max_slots: u32,
        a: Exlr8RoutedArgs,
    ) void {
        e.setPipeline(k.routed_down_v);
        bind(e, .{ act_rot, down_t, slots, nslots, z_out });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.H / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
    }

    /// Row groups of the NR=2/4/8 shared verify kernels: one below 9 rows, two for 9..16.
    fn sharedRowGroups(rows: u32) u32 {
        return if (rows <= 8) 1 else (rows + 7) / 8;
    }

    pub fn sharedGuVerifyPart(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, x_rot: Ref, gate_t: Ref, up_t: Ref, gate_su: Ref, up_su: Ref, part: Ref, a: Exlr8SharedArgs) void {
        const idx: usize = if (a.rows <= 2) 0 else if (a.rows <= 4) 1 else 2;
        e.setPipeline(k.shared_gu_v_part[idx]);
        bind(e, .{ x_rot, gate_t, up_t, gate_su, up_su, part });
        e.setValue(a, 6);
        // rows 9..16: two row groups of 8 in parallel threadgroups (grid y = 8 * groups).
        e.dispatchGroups(mtl.Size.of(a.I / 128, 8 * sharedRowGroups(a.rows), 2), mtl.Size.of(128, 1, 1));
    }

    pub fn sharedGuVerifyEpi(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, part: Ref, gate_su: Ref, up_su: Ref, gate_svh: Ref, up_svh: Ref, down_suh: Ref, x_sum: Ref, act_rot: Ref, sh_act_sum: Ref, a: Exlr8SharedArgs) void {
        e.setPipeline(k.shared_gu_v_epi);
        bind(e, .{ part, gate_su, up_su, gate_svh, up_svh, down_suh, x_sum, act_rot, sh_act_sum });
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(a.I / 128, a.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn sharedDownVerifyPart(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, act_rot: Ref, down_t: Ref, part: Ref, a: Exlr8SharedArgs) void {
        const idx: usize = if (a.rows <= 2) 0 else if (a.rows <= 4) 1 else 2;
        e.setPipeline(k.shared_down_v_part[idx]);
        bind(e, .{ act_rot, down_t, part });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.H / 128, 8 * sharedRowGroups(a.rows), 1), mtl.Size.of(128, 1, 1));
    }

    pub fn sharedDownVerifyEpi(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, part: Ref, down_sv: Ref, signs_out: Ref, sh_act_sum: Ref, y: Ref, f32_out: bool, a: Exlr8SharedArgs) void {
        e.setPipeline(if (f32_out) k.shared_down_f32_v_epi else k.shared_down_bf16_v_epi);
        bind(e, .{ part, down_sv, signs_out, sh_act_sum, y });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.H / 128, a.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn routedCombine(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        z_out: Ref,
        where: Ref,
        tids: Ref,
        tw: Ref,
        down_sv: Ref,
        signs_out: Ref,
        act_sum: Ref,
        y: Ref,
        f32_out: bool,
        rows: u32,
        H: u32,
        topk: u32,
        y_stride: u32,
        owned_halves: u32,
    ) void {
        const bias_halves: u32 = if (rows <= 16) owned_halves else 0;
        e.setPipeline(if (f32_out) k.routed_combine_f32 else k.routed_combine_bf16);
        bind(e, .{ z_out, where, tids, tw, down_sv, signs_out, act_sum, y });
        e.setValue([4]u32{ H, topk, y_stride, bias_halves }, 8);
        e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn sharedGuPart(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, x_rot: Ref, gate_t: Ref, up_t: Ref, gate_su: Ref, up_su: Ref, part: Ref, a: Exlr8SharedArgs) void {
        e.setPipeline(k.shared_gu_r1_part);
        bind(e, .{ x_rot, gate_t, up_t, gate_su, up_su, part });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.I / 128, 8, 2), mtl.Size.of(128, 1, 1));
    }

    pub fn sharedGuEpi(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, part: Ref, gate_su: Ref, up_su: Ref, gate_svh: Ref, up_svh: Ref, down_suh: Ref, x_sum: Ref, act_rot: Ref, sh_act_sum: Ref, a: Exlr8SharedArgs) void {
        e.setPipeline(k.shared_gu_r1_epi);
        bind(e, .{ part, gate_su, up_su, gate_svh, up_svh, down_suh, x_sum, act_rot, sh_act_sum });
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(a.I / 128, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn sharedGu(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        x_rot: Ref,
        gate_t: Ref,
        up_t: Ref,
        gate_su: Ref,
        gate_svh: Ref,
        up_su: Ref,
        up_svh: Ref,
        down_suh: Ref,
        part: Ref,
        x_sum: Ref,
        act_rot: Ref,
        sh_act_sum: Ref,
        a: Exlr8SharedArgs,
    ) void {
        if (a.rows == 1) {
            k.sharedGuPart(e, x_rot, gate_t, up_t, gate_su, up_su, part, a);
            k.sharedGuEpi(e, part, gate_su, up_su, gate_svh, up_svh, down_suh, x_sum, act_rot, sh_act_sum, a);
            return;
        }
        e.setPipeline(k.shared_gu_r4);
        bind(e, .{ x_rot, gate_t, up_t, gate_su, gate_svh, up_su, up_svh, down_suh, act_rot });
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(a.I / 128, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn sharedDownPart(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, act_rot: Ref, down_t: Ref, part: Ref, a: Exlr8SharedArgs) void {
        e.setPipeline(k.shared_down_r1_part);
        bind(e, .{ act_rot, down_t, part });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.H / 128, 8, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn sharedDownEpi(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, part: Ref, down_sv: Ref, signs_out: Ref, sh_act_sum: Ref, y: Ref, f32_out: bool, a: Exlr8SharedArgs) void {
        e.setPipeline(if (f32_out) k.shared_down_f32_r1_epi else k.shared_down_bf16_r1_epi);
        bind(e, .{ part, down_sv, signs_out, sh_act_sum, y });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.H / 128, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn sharedDown(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        act_rot: Ref,
        down_t: Ref,
        down_sv: Ref,
        signs_out: Ref,
        part: Ref,
        sh_act_sum: Ref,
        y: Ref,
        f32_out: bool,
        a: Exlr8SharedArgs,
    ) void {
        if (a.rows == 1) {
            k.sharedDownPart(e, act_rot, down_t, part, a);
            k.sharedDownEpi(e, part, down_sv, signs_out, sh_act_sum, y, f32_out, a);
            return;
        }
        e.setPipeline(if (f32_out) k.shared_down_f32_r4 else k.shared_down_bf16_r4);
        bind(e, .{ act_rot, down_t, down_sv, signs_out, y });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.H / 128, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q8Quantize(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, src: Ref, wq: Ref, ws: Ref, a: Q8QuantArgs) void {
        e.setPipeline(k.q8_quantize);
        bind(e, .{ src, wq, ws });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.K / 32, a.N, 1), mtl.Size.of(32, 1, 1));
    }

    /// Q8 matrix multiply: 1-row-per-TG for small N (rows<=8 N<=1536, or rows<=16 N<=256), concurrent-safe mma8/mma16 for rows=3..16, Metal 4 slice_mma for rows>16!
    pub fn q8Rows(k: *const Exlr8Kernels, base: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, ws: Ref, y: Ref, part: Ref, f32_out: bool, args: Q8RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows > 16 and a.K % 256 == 0) {
            return k.q8Sliced(base, e, x, wq, ws, null, null, y, part, f32_out, a);
        }
        if (((a.rows <= 8 and a.N <= 1536) or (a.rows <= 16 and a.N <= 256)) and a.K % 256 == 0) {
            const rb = rowBlock(a.rows);
            e.setPipeline(if (f32_out) k.q8_rows_small_f32[rb] else k.q8_rows_small_bf16[rb]);
            bind(e, .{ x, wq, ws, y });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of(a.N, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if (a.rows >= 9 and a.rows <= 16 and a.K % 256 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(if (f32_out) k.q8_rows_mma16_f32 else k.q8_rows_mma16_bf16);
            bind(e, .{ x, wq, ws, y });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows >= 3 and a.rows <= 8 and a.K % 256 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(if (f32_out) k.q8_rows_mma8_f32 else k.q8_rows_mma8_bf16);
            bind(e, .{ x, wq, ws, y });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(if (f32_out) k.q8_rows_f32[rowBlock(a.rows)] else k.q8_rows_bf16[rowBlock(a.rows)]);
        bind(e, .{ x, wq, ws, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q8Glu(k: *const Exlr8Kernels, base: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, gq: Ref, gs: Ref, uq: Ref, us: Ref, y: Ref, part: Ref, args: Q8RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows > 16 and a.K % 256 == 0 and a.N % 32 == 0) {
            return k.q8Sliced(base, e, x, gq, gs, uq, us, y, part, false, a);
        }
        e.setPipeline(k.q8_glu[rowBlock(a.rows)]);
        bind(e, .{ x, gq, gs, uq, us, y });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    fn q8Sliced(
        k: *const Exlr8Kernels,
        base: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        w0q: Ref,
        w0s: Ref,
        w1q: ?Ref,
        w1s: ?Ref,
        y: Ref,
        part: Ref,
        f32_out: bool,
        args: Q8RowsArgs,
    ) void {
        const glu_on: u32 = @intFromBool(w1q != null);
        const chunk: u32 = if (w1q != null) 8192 else 16384;
        const tile: u32 = if (w1q != null) 32 else 64;
        const ysize: usize = if (f32_out) 4 else 2;
        var c0: u32 = 0;
        while (c0 < args.N) : (c0 += chunk) {
            var a = args;
            a.N = @min(chunk, args.N - c0);
            const qoff = @as(usize, c0) * a.K;
            const soff = @as(usize, c0) * (a.K / 32) * 2;
            e.setPipeline(k.q8_slice_mma);
            bind(e, .{ x, w0q.at(qoff), w0s.at(soff), (w1q orelse w0q).at(qoff), (w1s orelse w0s).at(soff), part });
            e.setValue(a, 6);
            e.setValue(glu_on, 7);
            e.dispatchGroups(mtl.Size.of(8, (a.N + tile - 1) / tile, (a.rows + 31) / 32), mtl.Size.of(128, 1, 1));
            const out_args: kernels.RowsArgs = .{ .K = a.K, .N = a.N, .rows = a.rows, .x_stride = a.x_stride, .y_stride = a.y_stride, .beta = a.beta, .lin = a.lin };
            e.setPipeline(if (f32_out) base.slice_out_f32 else base.slice_out_bf16);
            bind(e, .{ part, y.at(c0 * ysize) });
            e.setValue(out_args, 2);
            e.setValue(glu_on, 3);
            e.dispatchThreads(mtl.Size.of(a.N, a.rows, 1), mtl.Size.of(64, 4, 1));
        }
    }

    pub fn q4Quantize(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, src: Ref, wq: Ref, ws: Ref, a: Q8QuantArgs) void {
        e.setPipeline(k.q4_quantize);
        bind(e, .{ src, wq, ws });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.K / 64, a.N, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn q4Rows(k: *const Exlr8Kernels, base: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, ws: Ref, y: Ref, part: Ref, f32_out: bool, args: Q8RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows > 16 and a.K % 256 == 0) {
            return k.q4Sliced(base, e, x, wq, ws, null, null, y, part, f32_out, a);
        }
        if (a.rows >= 9 and a.rows <= 16 and a.K % 512 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(if (f32_out) k.q4_rows_mma16_f32 else k.q4_rows_mma16_bf16);
            bind(e, .{ x, wq, ws, y });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows >= 3 and a.rows <= 8 and a.K % 512 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(if (f32_out) k.q4_rows_mma8_f32 else k.q4_rows_mma8_bf16);
            bind(e, .{ x, wq, ws, y });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(if (f32_out) k.q4_rows_f32[rowBlock(a.rows)] else k.q4_rows_bf16[rowBlock(a.rows)]);
        bind(e, .{ x, wq, ws, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4RowsAdd(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, ws: Ref, add: Ref, y: Ref, args: Q8RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= 9 and a.rows <= 16 and a.K % 512 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(k.q4_rows_add_mma16);
            bind(e, .{ x, wq, ws, add, y });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows >= 3 and a.rows <= 8 and a.K % 512 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(k.q4_rows_add_mma8);
            bind(e, .{ x, wq, ws, add, y });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(k.q4_rows_add[rowBlock(a.rows)]);
        bind(e, .{ x, wq, ws, add, y });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4Qkvg(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        qq: Ref,
        qs: Ref,
        kq: Ref,
        ks: Ref,
        vq: Ref,
        vs: Ref,
        gq: Ref,
        gs: Ref,
        proj: Ref,
        gout: Ref,
        args: Q8RowsArgs,
    ) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= 9 and a.rows <= 16 and a.K % 512 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(k.q4_qkvg_mma16);
            bind(e, .{ x, qq, qs, kq, ks, vq, vs, gq, gs, proj, gout });
            e.setValue(a, 11);
            e.dispatchGroups(mtl.Size.of(4 * (a.N / 16), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows >= 3 and a.rows <= 8 and a.K % 512 == 0 and a.x_stride % 8 == 0) {
            e.setPipeline(k.q4_qkvg_mma8);
            bind(e, .{ x, qq, qs, kq, ks, vq, vs, gq, gs, proj, gout });
            e.setValue(a, 11);
            e.dispatchGroups(mtl.Size.of(4 * (a.N / 16), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(k.q4_qkvg[rowBlock(a.rows)]);
        bind(e, .{ x, qq, qs, kq, ks, vq, vs, gq, gs, proj, gout });
        e.setValue(a, 11);
        e.dispatchGroups(mtl.Size.of(4 * (a.N / 16), 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4Glu(k: *const Exlr8Kernels, base: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, gq: Ref, gs: Ref, uq: Ref, us: Ref, y: Ref, part: Ref, args: Q8RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows > 16 and a.K % 256 == 0 and a.N % 32 == 0) {
            return k.q4Sliced(base, e, x, gq, gs, uq, us, y, part, false, a);
        }
        e.setPipeline(k.q4_glu[rowBlock(a.rows)]);
        bind(e, .{ x, gq, gs, uq, us, y });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    fn q4Sliced(
        k: *const Exlr8Kernels,
        base: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        w0q: Ref,
        w0s: Ref,
        w1q: ?Ref,
        w1s: ?Ref,
        y: Ref,
        part: Ref,
        f32_out: bool,
        args: Q8RowsArgs,
    ) void {
        const glu_on: u32 = @intFromBool(w1q != null);
        const chunk: u32 = if (w1q != null) 8192 else 16384;
        const tile: u32 = if (w1q != null) 32 else 64;
        const ysize: usize = if (f32_out) 4 else 2;
        var c0: u32 = 0;
        while (c0 < args.N) : (c0 += chunk) {
            var a = args;
            a.N = @min(chunk, args.N - c0);
            const qoff = @as(usize, c0) * (a.K / 2);
            const soff = @as(usize, c0) * (a.K / 64) * 4;
            e.setPipeline(k.q4_slice_mma);
            bind(e, .{ x, w0q.at(qoff), w0s.at(soff), (w1q orelse w0q).at(qoff), (w1s orelse w0s).at(soff), part });
            e.setValue(a, 6);
            e.setValue(glu_on, 7);
            e.dispatchGroups(mtl.Size.of(8, (a.N + tile - 1) / tile, (a.rows + 31) / 32), mtl.Size.of(128, 1, 1));
            const out_args: kernels.RowsArgs = .{ .K = a.K, .N = a.N, .rows = a.rows, .x_stride = a.x_stride, .y_stride = a.y_stride, .beta = a.beta, .lin = a.lin };
            e.setPipeline(if (f32_out) base.slice_out_f32 else base.slice_out_bf16);
            bind(e, .{ part, y.at(c0 * ysize) });
            e.setValue(out_args, 2);
            e.setValue(glu_on, 3);
            e.dispatchThreads(mtl.Size.of(a.N, a.rows, 1), mtl.Size.of(64, 4, 1));
        }
    }

    pub const PairResArgs = extern struct {
        D: u32,
        rows: u32,
        blocks: u32,
        flags: u32,
        eps: f32,
        rank: u32,
        spin_x: u32,
        pad: u32 = 0,
    };

    pub fn pairSumResNorm(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        sync: Ref,
        flag: Ref,
        mine: Ref,
        peer: Ref,
        prefix: Ref,
        blocks_buf: Ref,
        w_norm: Ref,
        w_proj: Ref,
        w_out: Ref,
        out: Ref,
        a: PairResArgs,
    ) void {
        e.setPipeline(k.pair_sum_res_norm);
        bind(e, .{ sync, flag, mine, peer, prefix, blocks_buf, w_norm, w_proj, w_out, out });
        e.setValue(a, 10);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(512, 1, 1));
        if (a.spin_x != 0) e.barrier();
    }

    pub fn pairSumBf16(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, sync: Ref, flag: Ref, mine: Ref, peer: Ref, out: Ref, rows: u32, width: u32, stride: u32, rank: u32, spin_x: u32) void {
        e.setPipeline(k.pair_sum_bf16);
        bind(e, .{ sync, flag, mine, peer, out });
        e.setValue([4]u32{ width, stride, rank, spin_x }, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        if (spin_x != 0) e.barrier();
    }

    pub fn pairMoeExchange(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, sync: Ref, flag: Ref, mine: Ref, peer: Ref, norm_w: Ref, ynorm_out: Ref, sh_out: Ref, rows: u32, L: u32, H: u32, rank: u32, spin_x: u32, eps: f32) void {
        e.setPipeline(k.pair_moe_exchange);
        bind(e, .{ sync, flag, mine, peer, norm_w, ynorm_out, sh_out });
        e.setValue([4]u32{ L, H, rank, spin_x }, 7);
        e.setValue(eps, 8);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        if (spin_x != 0) e.barrier();
    }

    pub fn pairGatherBf16(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, sync: Ref, flag: Ref, mine: Ref, peer: Ref, full_out: Ref, rows: u32, half_vocab: u32, full_vocab: u32, rank: u32, spin_x: u32) void {
        e.setPipeline(k.pair_gather_bf16);
        bind(e, .{ sync, flag, mine, peer, full_out });
        e.setValue([4]u32{ half_vocab / 2, full_vocab / 2, rank, spin_x }, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        if (spin_x != 0) e.barrier();
    }

    pub fn dsaKey(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, k_raw: Ref, w: Ref, b: Ref, mrows: Ref, a: DsaIndexArgs) void {
        e.setPipeline(k.dsa_key);
        bind(e, .{ k_raw, w, b, mrows });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn dsaScores(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, q: Ref, w: Ref, mrows: Ref, scores: Ref, max_n: u32, a: DsaIndexArgs) void {
        e.setPipeline(k.dsa_scores);
        bind(e, .{ q, w, mrows, scores });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((max_n + 255) / 256, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn dsaTopk(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, scores: Ref, mrows: Ref, list: Ref, nkeys: Ref, a: DsaIndexArgs) void {
        e.setPipeline(k.dsa_topk);
        bind(e, .{ scores, mrows, list, nkeys });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn mlaAttendSparse(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, mrows: Ref, list: Ref, nkeys: Ref, partial: Ref, a: kernels.MlaArgs) void {
        e.setPipeline(k.mla_attend_sparse);
        bind(e, .{ q, qlat, mrows, list, nkeys, partial });
        e.setValue(a, 6);
        // At most 2048 keys -> at most 4 splits of 512 (still dispatch mla_splits=16 or 4; 4 splits covers 2048!)
        e.dispatchGroups(mtl.Size.of((a.heads + 7) / 8, 4, a.rows), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaMergeSparse(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, partial: Ref, nkeys: Ref, olat: Ref, a: kernels.MlaArgs) void {
        e.setPipeline(k.mla_merge_sparse);
        bind(e, .{ partial, nkeys, olat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaQlatR1(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: kernels.MlaArgs) void {
        const pipe = if (a.rows == 1) k.mla_qlat_r1 else if (a.rows <= 4) k.mla_qlat_r4 else k.mla_qlat_r8;
        e.setPipeline(pipe);
        bind(e, .{ q, kvb, qlat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(2, a.heads, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaUvR1(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: kernels.MlaArgs) void {
        const pipe = if (a.rows == 1) k.mla_uv_r1 else if (a.rows <= 4) k.mla_uv_r4 else k.mla_uv_r8;
        e.setPipeline(pipe);
        bind(e, .{ olat, kvb, gate, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(128 / 8, a.heads, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn routerPlanR1(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, ids: Ref, weights: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, a: kernels.RouteArgs) void {
        e.setPipeline(k.router_plan_r1);
        bind(e, .{ logits, bias, ids, weights, slots, nslots, pairs, where });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn routerPlanV(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, ids: Ref, weights: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, experts: u32, topk: u32, rows: u32) void {
        e.setPipeline(k.router_plan_v);
        bind(e, .{ logits, bias, ids, weights, slots, nslots, pairs, where });
        e.setValue([4]u32{ experts, topk, rows, 0 }, 8);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn routeTopkFast(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32, a: kernels.RouteArgs) void {
        e.setPipeline(k.route_topk_fast);
        bind(e, .{ logits, bias, ids, weights });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn planFast(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, ids: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, experts: u32, topk: u32, rows: u32) void {
        e.setPipeline(k.router_plan_many);
        bind(e, .{ ids, slots, nslots, pairs, where });
        e.setValue([4]u32{ experts, topk, rows, 0 }, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn resNormTap(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        prefix: Ref,
        delta: Ref,
        blocks_buf: Ref,
        w_norm: Ref,
        w_proj: Ref,
        w_out: Ref,
        out: Ref,
        tap_out: Ref,
        a: kernels.ResArgs,
        tap_idx: u32,
        num_taps: u32,
    ) void {
        e.setPipeline(k.res_norm_tap);
        bind(e, .{ prefix, delta, blocks_buf, w_norm, w_proj, w_out, out, tap_out });
        e.setValue(a, 8);
        e.setValue([2]u32{ tap_idx, num_taps }, 9);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(512, 1, 1));
    }

    /// 3-stage Zero-Spill COW Tree-KDA (with internal barriers for safe concurrent execution).
    pub fn kdaTree(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        proj: Ref,
        fgate: Ref,
        braw: Ref,
        g2: Ref,
        y: Ref,
        segs: Ref,
        meta: Ref,
        qn: Ref,
        kn: Ref,
        tv: Ref,
        ta: Ref,
        beta: Ref,
        o_buf: Ref,
        o_norm: Ref,
        state: kernels.KdaState,
        w: kernels.KdaWeights,
        a: kernels.KdaArgs,
        nseg: u32,
        max_seg_rows: u32,
    ) void {
        e.setPipeline(k.kda_tree_qkv);
        bind(e, .{ proj, fgate, braw, segs, meta, qn, kn, tv, ta, beta });
        e.setValue(state, 10);
        e.setValue(w, 11);
        e.setValue(a, 12);
        e.dispatchGroups(mtl.Size.of(a.heads, nseg, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_tree_state);
        bind(e, .{ qn, kn, tv, ta, beta, o_buf, segs, meta });
        e.setValue(state, 8);
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(a.heads, 16, nseg), mtl.Size.of(32, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_tree_out);
        bind(e, .{ o_buf, kn, ta, g2, o_norm, y, segs });
        e.setValue(state, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.heads, max_seg_rows, nseg), mtl.Size.of(32, 1, 1));
    }

    pub fn mlaAttendTree(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        q: Ref,
        qlat: Ref,
        mrows: Ref,
        partial: Ref,
        tree_mask: Ref,
        tree_base: u32,
        a: kernels.MlaArgs,
    ) void {
        e.setPipeline(k.mla_attend_tree);
        bind(e, .{ q, qlat, mrows, partial, tree_mask });
        e.setValue(tree_base, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.heads + 7) / 8, kernels.mla_splits, a.rows), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaScoresTree(
        k: *const Exlr8Kernels,
        e: mtl.ComputeEncoder,
        q: Ref,
        w: Ref,
        mrows: Ref,
        scores: Ref,
        tree_mask: Ref,
        tree_base: u32,
        max_n: u32,
        a: DsaIndexArgs,
    ) void {
        e.setPipeline(k.dsa_scores_tree);
        bind(e, .{ q, w, mrows, scores, tree_mask });
        e.setValue(tree_base, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((max_n + 255) / 256, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn mlaCompact(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, a: MlaCompactArgs) void {
        e.setPipeline(k.mla_compact);
        e.setValue(a, 0);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn bf16K128Mma(k: *const Exlr8Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, args: Q8RowsArgs) void {
        e.setPipeline(k.bf16_k128_mma);
        bind(e, .{ x, w, y });
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of((args.N + 63) / 64, (args.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }
};
