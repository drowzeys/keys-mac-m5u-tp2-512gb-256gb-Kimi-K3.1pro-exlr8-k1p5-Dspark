// Native Metal kernels for Kimi-K3.1-Pro-DSpark (5-layer Qwen3 GQA sliding-window drafter + Markov/Confidence head).
#include "kimi_common.h"

struct DsparkTapArgs {
  uint H;
  uint rows;
  uint tap_idx;
  uint num_taps;
};

// Write bf16(prefix + delta) into row-major [rows, num_taps * H] at column offset tap_idx * H.
// Grid: (ceil(H/8 / 256), rows, 1), TG: (256, 1, 1).
kernel void k3_dspark_tap_add(device const bfloat* P [[buffer(0)]],
                              device const bfloat* D [[buffer(1)]],
                              device bfloat* out [[buffer(2)]],
                              constant DsparkTapArgs& a [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint r = gid.y;
  const uint H8 = a.H >> 3;
  if (i >= H8 || r >= a.rows) return;
  const ulong src_off = ulong(r) * H8 + i;
  const ulong dst_off = ulong(r) * (ulong(a.num_taps) * H8) + ulong(a.tap_idx) * H8 + i;
  const uint4 pu = reinterpret_cast<device const uint4*>(P)[src_off];
  const uint4 du = reinterpret_cast<device const uint4*>(D)[src_off];
  const float4 s0 = k3_bf16x4(pu.xy) + k3_bf16x4(du.xy);
  const float4 s1 = k3_bf16x4(pu.zw) + k3_bf16x4(du.zw);
  reinterpret_cast<device uint4*>(out)[dst_off] = uint4(
      as_type<uint>(bfloat2(s0.xy)), as_type<uint>(bfloat2(s0.zw)),
      as_type<uint>(bfloat2(s1.xy)), as_type<uint>(bfloat2(s1.zw)));
}

struct DsparkNormArgs {
  uint D;
  uint rows;
  uint add_res; // 0: out = rmsnorm(res, w); 1: res = bf16(res + delta), out = rmsnorm(res, w)
  float eps;
};

// Qwen3 residual add + RMSNorm (vectorized uint4, 512 threads/TG = <=2 iters for D=7168).
// Grid: (rows, 1, 1), TG: (512, 1, 1).
kernel void k3_dspark_res_norm(device bfloat* res [[buffer(0)]],
                               device const bfloat* delta [[buffer(1)]],
                               device const bfloat* w [[buffer(2)]],
                               device bfloat* out [[buffer(3)]],
                               constant DsparkNormArgs& a [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NT = 512u;
  constexpr uint NSG = NT / 32u;
  const uint D8 = a.D >> 3;
  device uint4* r8 = reinterpret_cast<device uint4*>(res + ulong(row) * a.D);
  device const uint4* d8 = reinterpret_cast<device const uint4*>(delta + ulong(row) * a.D);
  device const uint4* w8 = reinterpret_cast<device const uint4*>(w);
  device uint4* o8 = reinterpret_cast<device uint4*>(out + ulong(row) * a.D);

  float4 v0[2], v1[2];
  float ss = 0.0f;
  uint n = 0u;
  for (uint i = tid; i < D8; i += NT, ++n) {
    const uint4 ru = r8[i];
    float4 x0 = k3_bf16x4(ru.xy), x1 = k3_bf16x4(ru.zw);
    if (a.add_res) {
      const uint4 du = d8[i];
      x0 = float4(bfloat4(x0 + k3_bf16x4(du.xy)));
      x1 = float4(bfloat4(x1 + k3_bf16x4(du.zw)));
      r8[i] = uint4(as_type<uint>(bfloat2(x0.xy)), as_type<uint>(bfloat2(x0.zw)),
                    as_type<uint>(bfloat2(x1.xy)), as_type<uint>(bfloat2(x1.zw)));
    }
    v0[n] = x0;
    v1[n] = x1;
    ss += (x0.x * x0.x + x0.y * x0.y) + (x0.z * x0.z + x0.w * x0.w)
        + (x1.x * x1.x + x1.y * x1.y) + (x1.z * x1.z + x1.w * x1.w);
  }
  threadgroup float part[NSG];
  const float s_sg = simd_sum(ss);
  if (lane == 0u) part[sg] = s_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = simd_sum(lane < NSG ? part[lane] : 0.0f);
  const float inv = precise::rsqrt(total / float(a.D) + a.eps);

  n = 0u;
  for (uint i = tid; i < D8; i += NT, ++n) {
    const uint4 wu = w8[i];
    const float4 y0 = v0[n] * inv * k3_bf16x4(wu.xy);
    const float4 y1 = v1[n] * inv * k3_bf16x4(wu.zw);
    o8[i] = uint4(as_type<uint>(bfloat2(y0.xy)), as_type<uint>(bfloat2(y0.zw)),
                  as_type<uint>(bfloat2(y1.xy)), as_type<uint>(bfloat2(y1.zw)));
  }
}

// Elementwise SiLU(gate) * up -> out (BF16).
// Grid: (ceil(total/256), 1, 1), TG: (256, 1, 1).
kernel void k3_dspark_silu_mul(device const bfloat* gate [[buffer(0)]],
                               device const bfloat* up [[buffer(1)]],
                               device bfloat* out [[buffer(2)]],
                               constant uint& total [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const float g = float(gate[gid]);
  const float u = float(up[gid]);
  const float s = g / (1.0f + precise::exp(-g));
  out[gid] = bfloat(s * u);
}

struct DsparkRopeArgs {
  uint rows;
  uint n_q_heads;  // 96
  uint n_kv_heads; // 16
  uint head_dim;   // 64
  uint start_pos;
  uint ring_mask;  // 2047 (window - 1)
  float eps;
  float rope_theta; // 10000.0
};

// Context KV commit: per-head k_norm (RMSNorm over 64) + NeoX rotate_half RoPE at pos=start_pos+row,
// writing K and V into the 2048-slot ring buffer [2048, n_kv_heads, 64] bf16.
// Grid: (n_kv_heads, rows, 1), TG: (32, 1, 1) (1 simdgroup per head: lane owns d and d+32!).
kernel void k3_dspark_ctx_kv_commit(device const bfloat* k_in [[buffer(0)]],
                                    device const bfloat* v_in [[buffer(1)]],
                                    device const bfloat* k_norm_w [[buffer(2)]],
                                    device bfloat* k_ring [[buffer(3)]],
                                    device bfloat* v_ring [[buffer(4)]],
                                    constant DsparkRopeArgs& a [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint r = tg.y;
  if (h >= a.n_kv_heads || r >= a.rows) return;
  const uint half_d = a.head_dim >> 1; // 32
  const ulong in_off = (ulong(r) * a.n_kv_heads + h) * a.head_dim;
  const uint pos = a.start_pos + r;
  const uint slot = pos & a.ring_mask;
  const ulong out_off = (ulong(slot) * a.n_kv_heads + h) * a.head_dim;

  const float k0 = float(k_in[in_off + lane]);
  const float k1 = float(k_in[in_off + lane + half_d]);
  const float ss = simd_sum(k0 * k0 + k1 * k1);
  const float inv = precise::rsqrt(ss / float(a.head_dim) + a.eps);

  const float kn0 = float(bfloat(k0 * inv * float(k_norm_w[lane])));
  const float kn1 = float(bfloat(k1 * inv * float(k_norm_w[lane + half_d])));

  const float inv_freq = precise::pow(a.rope_theta, -float(2u * lane) / float(a.head_dim));
  const float angle = float(pos) * inv_freq;
  const float c = precise::cos(angle);
  const float s = precise::sin(angle);

  k_ring[out_off + lane] = bfloat(kn0 * c - kn1 * s);
  k_ring[out_off + lane + half_d] = bfloat(kn1 * c + kn0 * s);

  v_ring[out_off + lane] = v_in[in_off + lane];
  v_ring[out_off + lane + half_d] = v_in[in_off + lane + half_d];
}

// Block Q and K in-place per-head RMSNorm + NeoX rotate_half RoPE at pos=start_pos+row.
// Grid: (n_q_heads + n_kv_heads, rows, 1), TG: (32, 1, 1).
kernel void k3_dspark_qk_rope(device bfloat* Q [[buffer(0)]],
                              device bfloat* K [[buffer(1)]],
                              device const bfloat* q_norm_w [[buffer(2)]],
                              device const bfloat* k_norm_w [[buffer(3)]],
                              constant DsparkRopeArgs& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint idx = tg.x;
  const uint r = tg.y;
  if (r >= a.rows) return;
  const bool is_q = idx < a.n_q_heads;
  const uint h = is_q ? idx : (idx - a.n_q_heads);
  const uint nh = is_q ? a.n_q_heads : a.n_kv_heads;
  if (h >= nh) return;
  device bfloat* ptr = (is_q ? Q : K) + (ulong(r) * nh + h) * a.head_dim;
  device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
  const uint half_d = a.head_dim >> 1; // 32

  const float x0 = float(ptr[lane]);
  const float x1 = float(ptr[lane + half_d]);
  const float ss = simd_sum(x0 * x0 + x1 * x1);
  const float inv = precise::rsqrt(ss / float(a.head_dim) + a.eps);

  const float n0 = float(bfloat(x0 * inv * float(nw[lane])));
  const float n1 = float(bfloat(x1 * inv * float(nw[lane + half_d])));

  const uint pos = a.start_pos + r;
  const float inv_freq = precise::pow(a.rope_theta, -float(2u * lane) / float(a.head_dim));
  const float angle = float(pos) * inv_freq;
  const float c = precise::cos(angle);
  const float s = precise::sin(angle);

  ptr[lane] = bfloat(n0 * c - n1 * s);
  ptr[lane + half_d] = bfloat(n1 * c + n0 * s);
}

struct DsparkAttendArgs {
  uint rows;        // block_size (1..7)
  uint n_q_heads;   // 96
  uint n_kv_heads;  // 16
  uint head_dim;    // 64
  uint anchor_pos;  // P (context keys are strictly < P)
  uint ctx_valid;   // earliest valid context position (normally 0)
  uint window;      // 2048
  uint ring_mask;   // 2047
  uint is_causal;   // 1 for sliding_window_non_causal=false
  float scale;      // 1 / sqrt(64) = 0.125
};

// GQA online-softmax attention for 7-row draft block over [ctx_ring (<=2048) | block (<=7)].
// Grid: (n_q_heads, rows, 1) = 672 TGs, TG: (128, 1, 1) = 4 simdgroups splitting context keys!
kernel void k3_dspark_attend(device const bfloat* Q [[buffer(0)]],
                             device const bfloat* K_blk [[buffer(1)]],
                             device const bfloat* V_blk [[buffer(2)]],
                             device const bfloat* K_ring [[buffer(3)]],
                             device const bfloat* V_ring [[buffer(4)]],
                             device bfloat* O [[buffer(5)]],
                             constant DsparkAttendArgs& a [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NSG = 4u;
  const uint qh = tg.x;
  const uint qr = tg.y;
  if (qh >= a.n_q_heads || qr >= a.rows) return;
  const uint kvh = qh / (a.n_q_heads / a.n_kv_heads); // 96/16 = 6
  const uint half_d = a.head_dim >> 1;                // 32
  const ulong q_off = (ulong(qr) * a.n_q_heads + qh) * a.head_dim;

  const float q0 = float(Q[q_off + lane]) * a.scale;
  const float q1 = float(Q[q_off + lane + half_d]) * a.scale;

  // Context range: kv_pos in [ctx_lo, anchor_pos) where kv_pos > (anchor_pos + qr) - window.
  const uint q_pos = a.anchor_pos + qr;
  const uint win_lo = (q_pos + 1u > a.window) ? (q_pos + 1u - a.window) : 0u;
  const uint ctx_lo = max(a.ctx_valid, win_lo);
  const uint ctx_hi = a.anchor_pos;
  const uint ctx_len = (ctx_hi > ctx_lo) ? (ctx_hi - ctx_lo) : 0u;

  float m = -INFINITY;
  float l = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  // 1. Stride across context ring keys (4 simdgroups share context keys).
  for (uint j = sg; j < ctx_len; j += NSG) {
    const uint slot = (ctx_lo + j) & a.ring_mask;
    const ulong kv_off = (ulong(slot) * a.n_kv_heads + kvh) * a.head_dim;
    const float k0 = float(K_ring[kv_off + lane]);
    const float k1 = float(K_ring[kv_off + lane + half_d]);
    const float score = simd_sum(q0 * k0 + q1 * k1);
    const float nm = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - nm);
    const float p = precise::exp(score - nm);
    const float v0 = float(V_ring[kv_off + lane]);
    const float v1 = float(V_ring[kv_off + lane + half_d]);
    o0 = o0 * alpha + p * v0;
    o1 = o1 * alpha + p * v1;
    l = l * alpha + p;
    m = nm;
  }

  // 2. Own-block keys: sg 0 handles all <= 7 block keys (causal if is_causal != 0).
  if (sg == 0u) {
    const uint b_end = a.is_causal ? (qr + 1u) : a.rows;
    for (uint b = 0u; b < b_end; ++b) {
      const ulong kv_off = (ulong(b) * a.n_kv_heads + kvh) * a.head_dim;
      const float k0 = float(K_blk[kv_off + lane]);
      const float k1 = float(K_blk[kv_off + lane + half_d]);
      const float score = simd_sum(q0 * k0 + q1 * k1);
      const float nm = max(m, score);
      const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - nm);
      const float p = precise::exp(score - nm);
      const float v0 = float(V_blk[kv_off + lane]);
      const float v1 = float(V_blk[kv_off + lane + half_d]);
      o0 = o0 * alpha + p * v0;
      o1 = o1 * alpha + p * v1;
      l = l * alpha + p;
      m = nm;
    }
  }

  // 3. Merge 4 simdgroups in threadgroup memory.
  threadgroup float sm[NSG];
  threadgroup float sl[NSG];
  threadgroup float so[NSG][64];
  if (lane == 0u) {
    sm[sg] = m;
    sl[sg] = l;
  }
  so[sg][lane] = o0;
  so[sg][lane + half_d] = o1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = sm[0];
    for (uint s = 1u; s < NSG; ++s) gm = max(gm, sm[s]);
    float gl = 0.0f;
    float go0 = 0.0f;
    float go1 = 0.0f;
    for (uint s = 0u; s < NSG; ++s) {
      if (sm[s] == -INFINITY) continue;
      const float w = precise::exp(sm[s] - gm);
      gl += sl[s] * w;
      go0 += so[s][lane] * w;
      go1 += so[s][lane + half_d] * w;
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    O[q_off + lane] = bfloat(go0 * inv_l);
    O[q_off + lane + half_d] = bfloat(go1 * inv_l);
  }
}

struct DsparkTopkArgs {
  uint vocab;   // 163840
  uint rows;    // <= 7
  uint blocks;  // 64
  uint per_blk; // 16
  uint out_k;   // 128
};

// Stage 1: Each of 64 blocks per row scans vocab/64=2560 logits (128 threads = 20 elems/thread)
// and writes its exact top-16 (value desc, id asc) into stage_ids/stage_vals [rows, 64*16].
// Grid: (64, rows, 1), TG: (128, 1, 1).
kernel void k3_dspark_topk_stage1(device const bfloat* logits [[buffer(0)]],
                                  device int* stage_ids [[buffer(1)]],
                                  device float* stage_vals [[buffer(2)]],
                                  constant DsparkTopkArgs& a [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NT = 128u;
  constexpr uint NSG = NT / 32u;
  const uint blk = tg.x;
  const uint row = tg.y;
  if (blk >= a.blocks || row >= a.rows) return;

  const uint chunk = (a.vocab + a.blocks - 1u) / a.blocks;
  const uint start = blk * chunk;
  const uint end = min(start + chunk, a.vocab);
  device const bfloat* row_l = logits + ulong(row) * a.vocab;

  // Load up to 20 values per thread into registers (for vocab=163840, blocks=64, chunk=2560, 2560/128=20!).
  float vals[24];
  int ids[24];
  uint cnt = 0u;
  for (uint idx = start + tid; idx < end && cnt < 24u; idx += NT, ++cnt) {
    vals[cnt] = float(row_l[idx]);
    ids[cnt] = int(idx);
  }

  threadgroup float sg_val[NSG];
  threadgroup int sg_id[NSG];
  const ulong out_base = (ulong(row) * a.blocks + blk) * a.per_blk;

  for (uint k = 0u; k < a.per_blk; ++k) {
    float best_v = -INFINITY;
    int best_id = 0x7fffffff;
    uint best_j = 0xffffffffu;
    for (uint j = 0u; j < cnt; ++j) {
      if (vals[j] > best_v || (vals[j] == best_v && ids[j] < best_id)) {
        best_v = vals[j];
        best_id = ids[j];
        best_j = j;
      }
    }
    // Simdgroup reduction (value desc, id asc).
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(best_v, off);
      const int oi = simd_shuffle_down(best_id, off);
      if (ov > best_v || (ov == best_v && oi < best_id)) {
        best_v = ov;
        best_id = oi;
      }
    }
    if (lane == 0u) {
      sg_val[sg] = best_v;
      sg_id[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float win_v = -INFINITY;
    int win_id = 0x7fffffff;
    for (uint s = 0u; s < NSG; ++s) {
      if (sg_val[s] > win_v || (sg_val[s] == win_v && sg_id[s] < win_id)) {
        win_v = sg_val[s];
        win_id = sg_id[s];
      }
    }
    if (tid == 0u) {
      stage_ids[out_base + k] = (win_v == -INFINITY) ? -1 : win_id;
      stage_vals[out_base + k] = win_v;
    }
    if (best_j != 0xffffffffu && ids[best_j] == win_id) {
      vals[best_j] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 2: Reduce 64*16=1024 candidates per row to exact top-128 (value desc, id asc).
// Grid: (rows, 1, 1), TG: (256, 1, 1) (4 elements/thread).
kernel void k3_dspark_topk_stage2(device const int* stage_ids [[buffer(0)]],
                                  device const float* stage_vals [[buffer(1)]],
                                  device int* out_ids [[buffer(2)]],
                                  device float* out_vals [[buffer(3)]],
                                  constant DsparkTopkArgs& a [[buffer(4)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NT = 256u;
  constexpr uint NSG = NT / 32u;
  if (row >= a.rows) return;
  const uint total = a.blocks * a.per_blk; // 1024
  const ulong in_base = ulong(row) * total;
  const ulong out_base = ulong(row) * a.out_k;

  float vals[8];
  int ids[8];
  uint cnt = 0u;
  for (uint idx = tid; idx < total && cnt < 8u; idx += NT, ++cnt) {
    vals[cnt] = stage_vals[in_base + idx];
    ids[cnt] = stage_ids[in_base + idx];
  }

  threadgroup float sg_val[NSG];
  threadgroup int sg_id[NSG];

  for (uint k = 0u; k < a.out_k; ++k) {
    float best_v = -INFINITY;
    int best_id = 0x7fffffff;
    uint best_j = 0xffffffffu;
    for (uint j = 0u; j < cnt; ++j) {
      if (ids[j] >= 0 && (vals[j] > best_v || (vals[j] == best_v && ids[j] < best_id))) {
        best_v = vals[j];
        best_id = ids[j];
        best_j = j;
      }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(best_v, off);
      const int oi = simd_shuffle_down(best_id, off);
      if (ov > best_v || (ov == best_v && oi < best_id)) {
        best_v = ov;
        best_id = oi;
      }
    }
    if (lane == 0u) {
      sg_val[sg] = best_v;
      sg_id[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float win_v = -INFINITY;
    int win_id = 0x7fffffff;
    for (uint s = 0u; s < NSG; ++s) {
      if (sg_val[s] > win_v || (sg_val[s] == win_v && sg_id[s] < win_id)) {
        win_v = sg_val[s];
        win_id = sg_id[s];
      }
    }
    if (tid == 0u) {
      out_ids[out_base + k] = (win_v == -INFINITY) ? -1 : win_id;
      out_vals[out_base + k] = win_v;
    }
    if (best_j != 0xffffffffu && ids[best_j] == win_id) {
      vals[best_j] = -INFINITY;
      ids[best_j] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
