// Kimi Delta Attention for a round: per (segment, head) the conv, gates and delta rule run row by row in order.
#include "kimi_common.h"

constant constexpr uint D = 128;
constant constexpr uint TAPS = 4;

struct KdaArgs {
  uint heads, head0, proj_stride, gate_stride, out_stride, log_rows;
  float lower_bound, eps;
};

// A segment: one stream's rows of this round; kept rows of its last logged window are replayed first.
struct KdaSeg {
  uint first, rows, kept, flags, slot;
};

constant constexpr uint SEG_COMMIT = 1;

// One layer's state arenas, slot-major: S [heads][D][D] fp32, conv window [3][3W] bf16, the logged window's rows.
struct KdaState {
  device float* S;
  device bfloat* conv;
  device float* log_a;
  device float* log_k;
  device float* log_u;
  device bfloat* log_x;
};

struct KdaWeights {
  device const float* conv_q;
  device const float* conv_k;
  device const float* conv_v;
  device const float* A_log;
  device const float* dt_bias;
  device const float* o_norm;
};

// The delta rule on one thread's 16 values x 4 keys: decay, then S += k u (u = beta (v - S^T k)).
inline void k3_kda_update(thread float (&st)[16][4], thread const float* a, thread const float* kn,
                          thread const float* u) {
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 4; ++i) st[j][i] = fma(kn[i], u[j], st[j][i] * a[i]);
}

kernel void k3_kda(device const bfloat* proj [[buffer(0)]], device const bfloat* fgate [[buffer(1)]],
                   device const bfloat* braw [[buffer(2)]], device const bfloat* g2 [[buffer(3)]],
                   device bfloat* y [[buffer(4)]], device const KdaSeg* segs [[buffer(5)]],
                   constant KdaState& base [[buffer(6)]], constant KdaWeights& w [[buffer(7)]],
                   constant KdaArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tq[D], tk[D], tv[D], ta[D], part[8];
  threadgroup float beta;
  const uint hl = tg.x, h = a.head0 + hl, W = a.heads * D;
  const KdaSeg seg = segs[tg.y];
  const uint lr = a.log_rows, sz = a.heads * D;
  const KdaState s = {base.S + seg.slot * sz * D, base.conv + seg.slot * 9 * W, base.log_a + seg.slot * lr * sz,
                      base.log_k + seg.slot * lr * sz, base.log_u + seg.slot * lr * sz, base.log_x + seg.slot * lr * 3 * W};
  device float* S = s.S + hl * D * D;
  float st[16][4];
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 4; ++i) st[j][i] = S[(16 * sg + j) * D + 4 * lane + i];
  uint ch[2];
  float cw[2][TAPS], win[2][TAPS - 1];
  const uint nch = t < 128 ? 2 : 1;
  for (uint c = 0; c < nch; ++c) {
    const uint lc = t + 256 * c, part3 = lc / D, d = lc % D;
    ch[c] = part3 * W + hl * D + d;
    device const float* cwp = (part3 == 0 ? w.conv_q : part3 == 1 ? w.conv_k : w.conv_v) + (h * D + d) * TAPS;
    for (uint j = 0; j < TAPS; ++j) cw[c][j] = cwp[j];
    for (uint j = 0; j < TAPS - 1; ++j) win[c][j] = float(s.conv[j * 3 * W + ch[c]]);
  }
  for (uint r = 0; r < seg.kept; ++r) {
    float ka[4], kk[4], ku[16];
    for (int i = 0; i < 4; ++i) {
      ka[i] = s.log_a[(r * a.heads + hl) * D + 4 * lane + i];
      kk[i] = s.log_k[(r * a.heads + hl) * D + 4 * lane + i];
    }
    for (int j = 0; j < 16; ++j) ku[j] = s.log_u[(r * a.heads + hl) * D + 16 * sg + j];
    k3_kda_update(st, ka, kk, ku);
    for (uint c = 0; c < nch; ++c) {
      win[c][0] = win[c][1], win[c][1] = win[c][2];
      win[c][2] = float(s.log_x[r * 3 * W + ch[c]]);
    }
  }
  const float A = precise::exp(w.A_log[h]);
  for (uint r = 0; r <= seg.rows; ++r) {
    if ((r == 0 && seg.kept > 0) || (r == seg.rows && (seg.flags & SEG_COMMIT) != 0)) {
      for (int j = 0; j < 16; ++j)
        for (int i = 0; i < 4; ++i) S[(16 * sg + j) * D + 4 * lane + i] = st[j][i];
      for (uint c = 0; c < nch; ++c)
        for (uint j = 0; j < TAPS - 1; ++j) s.conv[j * 3 * W + ch[c]] = bfloat(win[c][j]);
    }
    if (r == seg.rows) break;
    const uint row = seg.first + r;
    const bool log = (seg.flags & SEG_COMMIT) == 0;
    for (uint c = 0; c < nch; ++c) {
      const float x = float(proj[row * a.proj_stride + ch[c]]);
      float acc = win[c][0] * cw[c][0];
      acc = fma(win[c][1], cw[c][1], acc);
      acc = fma(win[c][2], cw[c][2], acc);
      acc = fma(x, cw[c][3], acc);
      const float act = float(bfloat(acc * k3_sigmoid(acc)));
      const uint lc = t + 256 * c;
      (lc < D ? tq : lc < 2 * D ? tk : tv)[lc % D] = act;
      win[c][0] = win[c][1], win[c][1] = win[c][2], win[c][2] = x;
      if (log) s.log_x[r * 3 * W + ch[c]] = bfloat(x);
    }
    if (t < D) {
      const float g = float(fgate[row * a.gate_stride + hl * D + t]) + w.dt_bias[h * D + t];
      ta[t] = precise::exp(a.lower_bound * k3_sigmoid(A * g));
    }
    if (t == 0) beta = k3_sigmoid(float(braw[row * a.heads + hl]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qn[4], kn[4], av[4], ss_q = 0.0f, ss_k = 0.0f;
    for (int i = 0; i < 4; ++i) {
      qn[i] = tq[4 * lane + i], kn[i] = tk[4 * lane + i], av[i] = ta[4 * lane + i];
      ss_q = fma(qn[i], qn[i], ss_q);
      ss_k = fma(kn[i], kn[i], ss_k);
    }
    const float rq = precise::sqrt(simd_sum(ss_q) + 1e-6f), rk = precise::sqrt(simd_sum(ss_k) + 1e-6f);
    for (int i = 0; i < 4; ++i) qn[i] = qn[i] / rq * 0.08838834764831845f, kn[i] = kn[i] / rk;
    float u[16], o[16];
    for (int j = 0; j < 16; ++j) {
      float p = 0.0f;
      for (int i = 0; i < 4; ++i) p = fma(st[j][i] * av[i], kn[i], p);
      u[j] = (tv[16 * sg + j] - simd_sum(p)) * beta;
    }
    k3_kda_update(st, av, kn, u);
    for (int j = 0; j < 16; ++j) {
      float p = 0.0f;
      for (int i = 0; i < 4; ++i) p = fma(st[j][i], qn[i], p);
      o[j] = float(bfloat(simd_sum(p)));
    }
    if (log) {
      if (sg == 0)
        for (int i = 0; i < 4; ++i) {
          s.log_a[(r * a.heads + hl) * D + 4 * lane + i] = av[i];
          s.log_k[(r * a.heads + hl) * D + 4 * lane + i] = kn[i];
        }
      if (lane == 0)
        for (int j = 0; j < 16; ++j) s.log_u[(r * a.heads + hl) * D + 16 * sg + j] = u[j];
    }
    float ss = 0.0f;
    for (int j = 0; j < 16; ++j) ss = fma(o[j], o[j], ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint g = 0; g < 8; ++g) var += part[g];
    const float rstd = 1.0f / precise::sqrt(var / float(D) + a.eps);
    if (lane < 16) {
      const uint v = 16 * sg + lane;
      const float gate = k3_sigmoid(float(g2[row * a.gate_stride + hl * D + v]));
      y[row * a.out_stride + hl * D + v] = bfloat(o[lane] * rstd * w.o_norm[v] * gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Zero-Spill COW Shared-Memory Tree-KDA (ported from Tessera tree_kda.cu):
// Supports arbitrary branching speculative trees (up to 16 nodes in heavy-last DFS)
// and non-contiguous kept_path replay from the previous tree round.
// ============================================================================
constant constexpr uint TKDA_MAX_NODES = 16u;
constant constexpr uint TKDA_MAX_SLOTS = 7u;
constant constexpr uchar TKDA_NONE = 255u;

struct KdaTreeMeta {
  uint kept_path[TKDA_MAX_NODES];
  int parents[TKDA_MAX_NODES];
};

// Stage 1: Replay kept_path conv window, then traverse tree in heavy-last DFS with 5-slot COW conv pool.
// Outputs normalized qn[r, hl, D], kn[r, hl, D], tv[r, hl, D], ta[r, hl, D], beta_out[r, hl], and logs log_x/log_a/log_k.
// Grid: (heads_local, nseg, 1), threadgroup: (256, 1, 1).
kernel void k3_kda_tree_qkv(device const bfloat* proj [[buffer(0)]], device const bfloat* fgate [[buffer(1)]],
                            device const bfloat* braw [[buffer(2)]], device const KdaSeg* segs [[buffer(3)]],
                            device const KdaTreeMeta* meta [[buffer(4)]], device float* qn_out [[buffer(5)]],
                            device float* kn_out [[buffer(6)]], device float* tv_out [[buffer(7)]],
                            device float* ta_out [[buffer(8)]], device float* beta_out [[buffer(9)]],
                            constant KdaState& base [[buffer(10)]], constant KdaWeights& w [[buffer(11)]],
                            constant KdaArgs& a [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat c_cow[TKDA_MAX_SLOTS][TAPS - 1][3 * D];
  threadgroup float tq[D], tk[D];
  threadgroup uchar s_rem[TKDA_MAX_NODES], s_slot[TKDA_MAX_NODES];
  threadgroup uint s_cmd[4];  // 0: save_sl, 1: load_sl, 2: load_base
  const uint hl = tg.x, h = a.head0 + hl, W = a.heads * D;
  const KdaSeg seg = segs[tg.y];
  const KdaTreeMeta m = meta[tg.y];
  const uint lr = a.log_rows, sz = a.heads * D;
  const KdaState s = {base.S + seg.slot * sz * D, base.conv + seg.slot * 9 * W, base.log_a + seg.slot * lr * sz,
                      base.log_k + seg.slot * lr * sz, base.log_u + seg.slot * lr * sz, base.log_x + seg.slot * lr * 3 * W};
  uint ch[2];
  float cw[2][TAPS], win[2][TAPS - 1], base_win[2][TAPS - 1];
  const uint nch = t < 128 ? 2 : 1;
  for (uint c = 0; c < nch; ++c) {
    const uint lc = t + 256 * c, part3 = lc / D, d = lc % D;
    ch[c] = part3 * W + hl * D + d;
    device const float* cwp = (part3 == 0 ? w.conv_q : part3 == 1 ? w.conv_k : w.conv_v) + (h * D + d) * TAPS;
    for (uint j = 0; j < TAPS; ++j) cw[c][j] = cwp[j];
    for (uint j = 0; j < TAPS - 1; ++j) win[c][j] = float(s.conv[j * 3 * W + ch[c]]);
  }
  // Replay winning kept_path from previous round and commit s.conv!
  for (uint r = 0; r < seg.kept; ++r) {
    const uint kr = m.kept_path[r];
    for (uint c = 0; c < nch; ++c) {
      win[c][0] = win[c][1], win[c][1] = win[c][2];
      win[c][2] = float(s.log_x[kr * 3 * W + ch[c]]);
    }
  }
  if (seg.kept > 0) {
    for (uint c = 0; c < nch; ++c)
      for (uint j = 0; j < TAPS - 1; ++j) s.conv[j * 3 * W + ch[c]] = bfloat(win[c][j]);
  }
  for (uint c = 0; c < nch; ++c)
    for (uint j = 0; j < TAPS - 1; ++j) base_win[c][j] = win[c][j];

  if (t < TKDA_MAX_NODES) { s_rem[t] = 0u; s_slot[t] = TKDA_NONE; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    for (uint r = 0; r < seg.rows; ++r) {
      const int p = m.parents[r];
      if (p >= 0 && uint(p) < r) s_rem[p]++;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint free_mask = (1u << TKDA_MAX_SLOTS) - 1u;
  int prev_node = -1;
  const float A = precise::exp(w.A_log[h]);
  const bool log = (seg.flags & SEG_COMMIT) == 0;

  for (uint r = 0; r < seg.rows; ++r) {
    if (t == 0) {
      const int p = m.parents[r];
      uint save_sl = TKDA_NONE, load_sl = TKDA_NONE, load_base = 0u;
      if (p < 0) {
        if (prev_node >= 0 && s_rem[prev_node] > 0 && s_slot[prev_node] == TKDA_NONE && free_mask != 0u) {
          const uint sl = ctz(free_mask);
          free_mask &= ~(1u << sl);
          s_slot[prev_node] = uchar(sl);
          save_sl = sl;
        }
        load_base = 1u;
      } else if (p == prev_node) {
        if (s_rem[p] > 1 && s_slot[p] == TKDA_NONE && free_mask != 0u) {
          const uint sl = ctz(free_mask);
          free_mask &= ~(1u << sl);
          s_slot[p] = uchar(sl);
          save_sl = sl;
        }
        s_rem[p]--;
        if (s_rem[p] == 0 && s_slot[p] != TKDA_NONE) {
          free_mask |= (1u << uint(s_slot[p]));
          s_slot[p] = TKDA_NONE;
        }
      } else {
        if (prev_node >= 0 && s_rem[prev_node] > 0 && s_slot[prev_node] == TKDA_NONE && free_mask != 0u) {
          const uint sl = ctz(free_mask);
          free_mask &= ~(1u << sl);
          s_slot[prev_node] = uchar(sl);
          save_sl = sl;
        }
        load_sl = uint(s_slot[p]);
        s_rem[p]--;
        if (s_rem[p] == 0 && s_slot[p] != TKDA_NONE) {
          free_mask |= (1u << uint(s_slot[p]));
          s_slot[p] = TKDA_NONE;
        }
      }
      s_cmd[0] = save_sl;
      s_cmd[1] = load_sl;
      s_cmd[2] = load_base;
      prev_node = int(r);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint save_sl = s_cmd[0], load_sl = s_cmd[1], load_base = s_cmd[2];
    if (save_sl != TKDA_NONE) {
      for (uint c = 0; c < nch; ++c) {
        const uint lc = t + 256 * c;
        for (uint j = 0; j < TAPS - 1; ++j) c_cow[save_sl][j][lc] = bfloat(win[c][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (load_base) {
      for (uint c = 0; c < nch; ++c)
        for (uint j = 0; j < TAPS - 1; ++j) win[c][j] = base_win[c][j];
    } else if (load_sl != TKDA_NONE) {
      for (uint c = 0; c < nch; ++c) {
        const uint lc = t + 256 * c;
        for (uint j = 0; j < TAPS - 1; ++j) win[c][j] = float(c_cow[load_sl][j][lc]);
      }
    }

    const uint row = seg.first + r;
    for (uint c = 0; c < nch; ++c) {
      const float x = float(proj[row * a.proj_stride + ch[c]]);
      float acc = win[c][0] * cw[c][0];
      acc = fma(win[c][1], cw[c][1], acc);
      acc = fma(win[c][2], cw[c][2], acc);
      acc = fma(x, cw[c][3], acc);
      const float act = float(bfloat(acc * k3_sigmoid(acc)));
      const uint lc = t + 256 * c;
      if (lc < D) tq[lc] = act;
      else if (lc < 2 * D) tk[lc - D] = act;
      else tv_out[(row * a.heads + hl) * D + (lc - 2 * D)] = act;
      win[c][0] = win[c][1], win[c][1] = win[c][2], win[c][2] = x;
      if (log) s.log_x[r * 3 * W + ch[c]] = bfloat(x);
    }
    if (t < D) {
      const float g = float(fgate[row * a.gate_stride + hl * D + t]) + w.dt_bias[h * D + t];
      const float av = precise::exp(a.lower_bound * k3_sigmoid(A * g));
      ta_out[(row * a.heads + hl) * D + t] = av;
    }
    if (t == 0) beta_out[row * a.heads + hl] = k3_sigmoid(float(braw[row * a.heads + hl]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float qv[4], kv[4], sq = 0.0f, sk = 0.0f;
      for (int i = 0; i < 4; ++i) {
        qv[i] = tq[4 * lane + i];
        kv[i] = tk[4 * lane + i];
        sq = fma(qv[i], qv[i], sq);
        sk = fma(kv[i], kv[i], sk);
      }
      const float rq = precise::sqrt(simd_sum(sq) + 1e-6f), rk = precise::sqrt(simd_sum(sk) + 1e-6f);
      for (int i = 0; i < 4; ++i) {
        const float qn = qv[i] / rq * 0.08838834764831845f;
        const float kn = kv[i] / rk;
        qn_out[(row * a.heads + hl) * D + 4 * lane + i] = qn;
        kn_out[(row * a.heads + hl) * D + 4 * lane + i] = kn;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if ((seg.flags & SEG_COMMIT) != 0) {
    for (uint c = 0; c < nch; ++c)
      for (uint j = 0; j < TAPS - 1; ++j) s.conv[j * 3 * W + ch[c]] = bfloat(win[c][j]);
  }
}

// Stage 2: Bank-conflict-free 1-simdgroup zero-spill COW state pool (20 KiB TG memory!).
// Each TG handles 1 head x 8 V-rows (16 TGs/head -> 512 TGs across M5 Ultra!).
// Grid: (heads_local, 16, nseg), threadgroup: (32, 1, 1).
kernel void k3_kda_tree_state(device const float* qn_in [[buffer(0)]], device const float* kn_in [[buffer(1)]],
                              device const float* tv_in [[buffer(2)]], device const float* ta_in [[buffer(3)]],
                              device const float* beta_in [[buffer(4)]], device float* o_out [[buffer(5)]],
                              device const KdaSeg* segs [[buffer(6)]], device const KdaTreeMeta* meta [[buffer(7)]],
                              constant KdaState& base [[buffer(8)]], constant KdaArgs& a [[buffer(9)]],
                              uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float s_cow[TKDA_MAX_SLOTS][32][32];
  threadgroup uchar s_rem[TKDA_MAX_NODES], s_slot[TKDA_MAX_NODES];
  threadgroup uint s_cmd[3];  // 0: save_sl, 1: load_sl, 2: load_base
  const uint hl = tg.x, v_blk = tg.y;
  const KdaSeg seg = segs[tg.z];
  const KdaTreeMeta m = meta[tg.z];
  const uint lr = a.log_rows, sz = a.heads * D;
  const KdaState s = {base.S + seg.slot * sz * D, base.conv + seg.slot * 9 * sz, base.log_a + seg.slot * lr * sz,
                      base.log_k + seg.slot * lr * sz, base.log_u + seg.slot * lr * sz, base.log_x + seg.slot * lr * 3 * sz};
  const uint kh_q = lane >> 3u, v_sub = lane & 7u;  // 4 K-quarters x 8 V-rows
  const uint j0 = v_blk * 8u + v_sub;
  const uint k_off = kh_q * 32u;
  device float* S_row = s.S + (hl * D + j0) * D + k_off;

  float col[32];
  for (uint i = 0u; i < 32u; ++i) col[i] = S_row[i];

  // Replay previous round's winning kept_path and commit S!
  for (uint r = 0u; r < seg.kept; ++r) {
    const uint kr = m.kept_path[r];
    const float u = s.log_u[(kr * a.heads + hl) * D + j0];
    device const float* ap = s.log_a + (kr * a.heads + hl) * D + k_off;
    device const float* kp = s.log_k + (kr * a.heads + hl) * D + k_off;
    for (uint i = 0u; i < 32u; ++i) col[i] = fma(kp[i], u, col[i] * ap[i]);
  }
  if (seg.kept > 0u) {
    for (uint i = 0u; i < 32u; ++i) S_row[i] = col[i];
  }

  if (lane < TKDA_MAX_NODES) { s_rem[lane] = 0u; s_slot[lane] = TKDA_NONE; }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    for (uint r = 0u; r < seg.rows; ++r) {
      const int p = m.parents[r];
      if (p >= 0 && uint(p) < r) s_rem[p]++;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  uint free_mask = (1u << TKDA_MAX_SLOTS) - 1u;
  int prev_node = -1;
  const bool log = (seg.flags & SEG_COMMIT) == 0u;

  for (uint r = 0u; r < seg.rows; ++r) {
    if (lane == 0u) {
      const int p = m.parents[r];
      uint save_sl = TKDA_NONE, load_sl = TKDA_NONE, load_base = 0u;
      if (p < 0) {
        if (prev_node >= 0 && s_rem[prev_node] > 0 && s_slot[prev_node] == TKDA_NONE && free_mask != 0u) {
          const uint sl = ctz(free_mask);
          free_mask &= ~(1u << sl);
          s_slot[prev_node] = uchar(sl);
          save_sl = sl;
        }
        load_base = 1u;
      } else if (p == prev_node) {
        if (s_rem[p] > 1 && s_slot[p] == TKDA_NONE && free_mask != 0u) {
          const uint sl = ctz(free_mask);
          free_mask &= ~(1u << sl);
          s_slot[p] = uchar(sl);
          save_sl = sl;
        }
        s_rem[p]--;
        if (s_rem[p] == 0 && s_slot[p] != TKDA_NONE) {
          free_mask |= (1u << uint(s_slot[p]));
          s_slot[p] = TKDA_NONE;
        }
      } else {
        if (prev_node >= 0 && s_rem[prev_node] > 0 && s_slot[prev_node] == TKDA_NONE && free_mask != 0u) {
          const uint sl = ctz(free_mask);
          free_mask &= ~(1u << sl);
          s_slot[prev_node] = uchar(sl);
          save_sl = sl;
        }
        load_sl = uint(s_slot[p]);
        s_rem[p]--;
        if (s_rem[p] == 0 && s_slot[p] != TKDA_NONE) {
          free_mask |= (1u << uint(s_slot[p]));
          s_slot[p] = TKDA_NONE;
        }
      }
      s_cmd[0] = save_sl;
      s_cmd[1] = load_sl;
      s_cmd[2] = load_base;
      prev_node = int(r);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint save_sl = s_cmd[0], load_sl = s_cmd[1], load_base = s_cmd[2];
    if (save_sl != TKDA_NONE) {
      for (uint i = 0u; i < 32u; ++i) s_cow[save_sl][i][lane] = col[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (load_base) {
      if (r > 0u) {
        for (uint i = 0u; i < 32u; ++i) col[i] = S_row[i];
      }
    } else if (load_sl != TKDA_NONE) {
      for (uint i = 0u; i < 32u; ++i) col[i] = s_cow[load_sl][i][lane];
    }

    const uint row = seg.first + r;
    const ulong off = ulong(row * a.heads + hl) * D + k_off;
    device const float* qp = qn_in + off;
    device const float* kp = kn_in + off;
    device const float* ap = ta_in + off;
    const float v_val = tv_in[(row * a.heads + hl) * D + j0];
    const float beta = beta_in[row * a.heads + hl];

    float seen = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
      const float cv = col[i] * ap[i];
      col[i] = cv;
      seen = fma(cv, kp[i], seen);
    }
    // Sum across the 4 K-quarters sharing v_sub (lanes v_sub, v_sub+8, v_sub+16, v_sub+24).
    const float seen_all = (simd_shuffle(seen, ushort(v_sub)) + simd_shuffle(seen, ushort(v_sub + 8u))) +
                           (simd_shuffle(seen, ushort(v_sub + 16u)) + simd_shuffle(seen, ushort(v_sub + 24u)));
    const float u = (v_val - seen_all) * beta;
    float oq = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
      const float cv = fma(kp[i], u, col[i]);
      col[i] = cv;
      oq = fma(cv, qp[i], oq);
    }
    const float o_all = (simd_shuffle(oq, ushort(v_sub)) + simd_shuffle(oq, ushort(v_sub + 8u))) +
                        (simd_shuffle(oq, ushort(v_sub + 16u)) + simd_shuffle(oq, ushort(v_sub + 24u)));
    if (kh_q == 0u) {
      o_out[(row * a.heads + hl) * D + j0] = float(bfloat(o_all));
      if (log) s.log_u[(r * a.heads + hl) * D + j0] = u;
    }
  }
  if ((seg.flags & SEG_COMMIT) != 0u) {
    for (uint i = 0u; i < 32u; ++i) S_row[i] = col[i];
  }
}

// Stage 3: Per-head RMSNorm + o_norm * sigmoid(g2) -> bf16 y, and log log_a/log_k safely after Stage 2 replay.
// Grid: (heads_local, max_seg_rows, nseg), threadgroup: (32, 1, 1).
kernel void k3_kda_tree_out(device const float* o_in [[buffer(0)]], device const float* kn_in [[buffer(1)]],
                            device const float* ta_in [[buffer(2)]], device const bfloat* g2 [[buffer(3)]],
                            device const float* o_norm [[buffer(4)]], device bfloat* y [[buffer(5)]],
                            device const KdaSeg* segs [[buffer(6)]], constant KdaState& base [[buffer(7)]],
                            constant KdaArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint hl = tg.x, r = tg.y;
  const KdaSeg seg = segs[tg.z];
  if (r >= seg.rows) return;
  const uint row = seg.first + r;
  device const float* op = o_in + (row * a.heads + hl) * D;
  float ov[4], ss = 0.0f;
  for (uint q = 0u; q < 4u; ++q) {
    ov[q] = op[lane + 32u * q];
    ss = fma(ov[q], ov[q], ss);
  }
  const float rstd = 1.0f / precise::sqrt(simd_sum(ss) / float(D) + a.eps);
  for (uint q = 0u; q < 4u; ++q) {
    const uint v = lane + 32u * q;
    const float gate = k3_sigmoid(float(g2[row * a.gate_stride + hl * D + v]));
    y[row * a.out_stride + hl * D + v] = bfloat(ov[q] * rstd * o_norm[v] * gate);
  }
  if ((seg.flags & SEG_COMMIT) == 0u) {
    const uint lr = a.log_rows, sz = a.heads * D;
    device float* la = base.log_a + seg.slot * lr * sz + (r * a.heads + hl) * D;
    device float* lk = base.log_k + seg.slot * lr * sz + (r * a.heads + hl) * D;
    device const float* ta = ta_in + (row * a.heads + hl) * D;
    device const float* kn = kn_in + (row * a.heads + hl) * D;
    for (uint q = 0u; q < 4u; ++q) {
      const uint v = lane + 32u * q;
      la[v] = ta[v];
      lk[v] = kn[v];
    }
  }
}
