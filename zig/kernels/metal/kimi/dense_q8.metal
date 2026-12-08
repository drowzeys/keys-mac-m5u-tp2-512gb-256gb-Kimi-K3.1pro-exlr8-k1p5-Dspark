// Q8_0 (group-32 symmetric int8 + fp16 scale) slice-interleaved dense projections for Kimi K3.1 on M5 Ultra.
// Every matrix with K % 256 == 0 is split into 8 K-slices of ks = K/8 (ng = ks/32 groups of 32 per slice):
//   W_q: [N, ng, 2, 8] uint4 (16 int8s per uint4; 8 slice lanes read a 128-byte cache line!)
//   W_s: [N, ng, 8]    half  (8 slice lanes read a contiguous 16-byte half8!)
#include "kimi_common.h"
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using K3DenseTgBF = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
#endif

struct Q8RowsArgs {
  uint K, N, rows, x_stride, y_stride, w_stride;
  float beta, lin;
};

struct Q8QuantArgs {
  uint K, N, src_stride, src_col0;
};

// GPU quantizer: converts bf16 src[row, src_col0 .. src_col0 + K] into slice-interleaved (W_q, W_s).
// Grid: (K/32, N, 1), threadgroup: (32, 1, 1) (1 simdgroup per group of 32 weights!).
kernel void k3_q8_quantize(device const bfloat* src [[buffer(0)]], device char* W_q [[buffer(1)]],
                           device half* W_s [[buffer(2)]], constant Q8QuantArgs& a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint g_flat = tg.x;   // 0 .. K/32 - 1
  const uint n = tg.y;        // 0 .. N - 1
  const uint ng = a.K / 256u; // groups per slice (a.K / 8 / 32)
  const uint s = g_flat / ng; // slice 0..7
  const uint g = g_flat % ng; // group within slice 0..ng-1

  const float v = float(src[ulong(n) * a.src_stride + a.src_col0 + g_flat * 32u + lane]);
  const float amax = simd_max(fabs(v));
  const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const half hscale = half(scale);
  const float inv = float(hscale) > 0.0f ? (1.0f / float(hscale)) : 0.0f;
  const int qi = clamp(int(rint(v * inv)), -127, 127);

  const ulong row_q = ulong(n) * a.K;
  const uint h = lane >> 4;
  const uint sub = lane & 15u;
  W_q[row_q + ulong((2u * g + h) * 8u + s) * 16u + sub] = char(qi);
  if (lane == 0u) {
    W_s[ulong(n) * (a.K / 32u) + g * 8u + s] = hscale;
  }
}

inline float k3_q8_tree8(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  return v;
}

inline float k3_q8_dot16(float acc, device const bfloat* x, uint4 q) {
  const uint4 x0 = *reinterpret_cast<device const uint4*>(x);
  const uint4 x1 = *reinterpret_cast<device const uint4*>(x + 8);
  const float4 f0 = k3_bf16x4(x0.xy), f1 = k3_bf16x4(x0.zw);
  const float4 f2 = k3_bf16x4(x1.xy), f3 = k3_bf16x4(x1.zw);
  const char4 c0 = as_type<char4>(q.x), c1 = as_type<char4>(q.y);
  const char4 c2 = as_type<char4>(q.z), c3 = as_type<char4>(q.w);
  acc = fma(f0.x, float(c0.x), fma(f0.y, float(c0.y), fma(f0.z, float(c0.z), fma(f0.w, float(c0.w), acc))));
  acc = fma(f1.x, float(c1.x), fma(f1.y, float(c1.y), fma(f1.z, float(c1.z), fma(f1.w, float(c1.w), acc))));
  acc = fma(f2.x, float(c2.x), fma(f2.y, float(c2.y), fma(f2.z, float(c2.z), fma(f2.w, float(c2.w), acc))));
  acc = fma(f3.x, float(c3.x), fma(f3.y, float(c3.y), fma(f3.z, float(c3.z), fma(f3.w, float(c3.w), acc))));
  return acc;
}

// Y[r, n] = X[r] . W_q8[n] for 1-15 rows: 128 threads = 4 simdgroups = 16 output rows per threadgroup.
template <typename OutT, int RB>
kernel void k3_q8_rows(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                       device const half* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                       constant Q8RowsArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u;
  const uint n = (tg * nsg + sg) * 4u + (lane >> 3);
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint ks = a.K / 8u;
  const uint ng = ks / 32u;
  const uint rn_idx = live ? n : 0u;
  device const uint4* wq = W_q + ulong(rn_idx) * (a.K / 16u) + s;
  device const half* ws = W_s + ulong(rn_idx) * (a.K / 32u) + s;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float sc = float(ws[g * 8u]);
      const uint4 q0 = wq[(2u * g) * 8u];
      const uint4 q1 = wq[(2u * g + 1u) * 8u];
      for (int r = 0; r < RB; ++r) {
        if (r0 + uint(r) >= a.rows) break;
        device const bfloat* xp = X + ulong(r0 + uint(r)) * a.x_stride + s * ks + 32u * g;
        float p = k3_q8_dot16(0.0f, xp, q0);
        p = k3_q8_dot16(p, xp + 16u, q1);
        acc[r] = fma(p, sc, acc[r]);
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float v = k3_q8_tree8(acc[r]);
      if (s == 0u && live && r0 + uint(r) < a.rows) Y[ulong(r0 + uint(r)) * a.y_stride + n] = OutT(v);
    }
  }
}

// Fused Q8 GLU (Layer 0 dense MLP gate+up+SiTU) for 1-15 rows.
template <int RB>
kernel void k3_q8_glu(device const bfloat* X [[buffer(0)]], device const uint4* G_q [[buffer(1)]],
                      device const half* G_s [[buffer(2)]], device const uint4* U_q [[buffer(3)]],
                      device const half* U_s [[buffer(4)]], device bfloat* Y [[buffer(5)]],
                      constant Q8RowsArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u;
  const uint n = (tg * nsg + sg) * 4u + (lane >> 3);
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint ks = a.K / 8u;
  const uint ng = ks / 32u;
  const uint rn_idx = live ? n : 0u;
  device const uint4* gq = G_q + ulong(rn_idx) * (a.K / 16u) + s;
  device const half* gs = G_s + ulong(rn_idx) * (a.K / 32u) + s;
  device const uint4* uq = U_q + ulong(rn_idx) * (a.K / 16u) + s;
  device const half* us = U_s + ulong(rn_idx) * (a.K / 32u) + s;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float ag[RB], au[RB];
    for (int r = 0; r < RB; ++r) ag[r] = au[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float sg_v = float(gs[g * 8u]);
      const float su_v = float(us[g * 8u]);
      const uint4 g0 = gq[(2u * g) * 8u], g1 = gq[(2u * g + 1u) * 8u];
      const uint4 u0 = uq[(2u * g) * 8u], u1 = uq[(2u * g + 1u) * 8u];
      for (int r = 0; r < RB; ++r) {
        if (r0 + uint(r) >= a.rows) break;
        device const bfloat* xp = X + ulong(r0 + uint(r)) * a.x_stride + s * ks + 32u * g;
        float pg = k3_q8_dot16(0.0f, xp, g0);
        pg = k3_q8_dot16(pg, xp + 16u, g1);
        float pu = k3_q8_dot16(0.0f, xp, u0);
        pu = k3_q8_dot16(pu, xp + 16u, u1);
        ag[r] = fma(pg, sg_v, ag[r]);
        au[r] = fma(pu, su_v, au[r]);
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float g_val = float(bfloat(k3_q8_tree8(ag[r])));
      const float u_val = float(bfloat(k3_q8_tree8(au[r])));
      if (s == 0u && live && r0 + uint(r) < a.rows)
        Y[ulong(r0 + uint(r)) * a.y_stride + n] = bfloat(k3_situ(g_val, u_val, a.beta, a.lin));
    }
  }
}

// Prefill simdgroup MMA for Q8 weights (rows >= 16): dequants 64x32 tiles to threadgroup bf16 and runs MMA!
constant constexpr uint Q8_LD = 40u;

inline uint2 k3_q8_frag_at(uint lane) {
  return uint2((lane >> 4) * 4u + ((lane & 7u) >> 1), ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
}

inline void k3_q8_stage(threadgroup bfloat* ws, threadgroup bfloat* xs, device const uint4* W0q, device const half* W0s,
                        device const uint4* W1q, device const half* W1s, device const bfloat* X,
                        constant Q8RowsArgs& a, uint n0, uint r0, uint s, uint g, uint tid, uint glu) {
  const uint ks = a.K / 8u;
  const uint row_q_stride = a.K / 16u;
  const uint row_s_stride = a.K / 32u;
  {
    const uint row = tid >> 1;      // 0..63
    const uint h = tid & 1u;        // 0 or 1
    const uint is_u = glu && (row >= 32u);
    const uint wn = n0 + (is_u ? (row - 32u) : row);
    const bool live = wn < a.N;
    device const uint4* wq = (is_u ? W1q : W0q) + ulong(live ? wn : 0u) * row_q_stride;
    device const half* wsv = (is_u ? W1s : W0s) + ulong(live ? wn : 0u) * row_s_stride;
    const float sc = live ? float(wsv[g * 8u + s]) : 0.0f;
    const uint4 qv = live ? wq[(2u * g + h) * 8u + s] : uint4(0);
    const char4 c0 = as_type<char4>(qv.x), c1 = as_type<char4>(qv.y);
    const char4 c2 = as_type<char4>(qv.z), c3 = as_type<char4>(qv.w);
    threadgroup bfloat* dst = ws + row * Q8_LD + h * 16u;
    dst[0] = bfloat(float(c0.x) * sc); dst[1] = bfloat(float(c0.y) * sc);
    dst[2] = bfloat(float(c0.z) * sc); dst[3] = bfloat(float(c0.w) * sc);
    dst[4] = bfloat(float(c1.x) * sc); dst[5] = bfloat(float(c1.y) * sc);
    dst[6] = bfloat(float(c1.z) * sc); dst[7] = bfloat(float(c1.w) * sc);
    dst[8] = bfloat(float(c2.x) * sc); dst[9] = bfloat(float(c2.y) * sc);
    dst[10] = bfloat(float(c2.z) * sc); dst[11] = bfloat(float(c2.w) * sc);
    dst[12] = bfloat(float(c3.x) * sc); dst[13] = bfloat(float(c3.y) * sc);
    dst[14] = bfloat(float(c3.z) * sc); dst[15] = bfloat(float(c3.w) * sc);
  }
  {
    const uint row = tid >> 2;
    const uint b = tid & 3u;
    uint4 xv = uint4(0);
    if (r0 + row < a.rows) xv = *reinterpret_cast<device const uint4*>(X + ulong(r0 + row) * a.x_stride + s * ks + 32u * g + 8u * b);
    *reinterpret_cast<threadgroup uint4*>(xs + row * Q8_LD + 8u * b) = xv;
  }
}

kernel void k3_q8_slice_mma(device const bfloat* X [[buffer(0)]], device const uint4* W0q [[buffer(1)]],
                            device const half* W0s [[buffer(2)]], device const uint4* W1q [[buffer(3)]],
                            device const half* W1s [[buffer(4)]], device float* P [[buffer(5)]],
                            constant Q8RowsArgs& a [[buffer(6)]], constant uint& glu [[buffer(7)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ws[2][64 * Q8_LD], xs[2][32 * Q8_LD];
  const uint s = tg.x, n0 = tg.y * (glu ? 32u : 64u), r0 = tg.z * 32u;
  const uint ng = a.K / 256u;
  const uint width = glu ? 2u * a.N : a.N;
#if __METAL_VERSION__ >= 400
  (void)sg; (void)lane;
  constexpr auto desc = matmul2d_descriptor(
      32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<K3DenseTgBF, K3DenseTgBF, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }
  k3_q8_stage(ws[0], xs[0], W0q, W0s, W1q, W1s, X, a, n0, r0, s, 0u, tid, glu);
  for (uint g = 0u; g < ng; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g + 1u < ng) k3_q8_stage(ws[(g + 1u) & 1u], xs[(g + 1u) & 1u], W0q, W0s, W1q, W1s, X, a, n0, r0, s, g + 1u, tid, glu);
    K3DenseTgBF ta(xs[g & 1u], dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, int(Q8_LD)}));
    K3DenseTgBF tb(ws[g & 1u], dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, int(Q8_LD)}));
    op.run(ta, tb, acc);
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto at = acc.get_multidimensional_index(i);
      const uint wr = uint(at[0]), r = r0 + uint(at[1]);
      if (r >= a.rows) continue;
      const uint local_c = glu ? (wr < 32u ? n0 + wr : n0 + wr - 32u) : n0 + wr;
      if (local_c >= a.N) continue;
      const uint col = glu ? (wr < 32u ? local_c : a.N + local_c) : local_c;
      P[(tg.x * a.rows + r) * width + col] = acc[i];
    }
  }
#else
  const uint sn = sg / 2u, sr = sg % 2u;
  simdgroup_float8x8 acc[4][2];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
  k3_q8_stage(ws[0], xs[0], W0q, W0s, W1q, W1s, X, a, n0, r0, s, 0u, tid, glu);
  for (uint g = 0u; g < ng; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g + 1u < ng) k3_q8_stage(ws[(g + 1u) & 1u], xs[(g + 1u) & 1u], W0q, W0s, W1q, W1s, X, a, n0, r0, s, g + 1u, tid, glu);
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[2];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws[g & 1u] + (32u * sn + 8u * i) * Q8_LD + 8u * kk, Q8_LD);
      for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], xs[g & 1u] + (16u * sr + 8u * j) * Q8_LD + 8u * kk, Q8_LD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
  }
  const uint2 at = k3_q8_frag_at(lane);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const uint wr = 32u * sn + 8u * i + at.x, r = r0 + 16u * sr + 8u * j + at.y;
      const uint col = glu ? (wr < 32u ? n0 + wr : a.N + n0 + wr - 32u) : n0 + wr;
      if ((glu ? (wr < 32u ? n0 + wr : n0 + wr - 32u) : n0 + wr) >= a.N) continue;
      const auto e = acc[i][j].thread_elements();
      for (uint d = 0u; d < 2u; ++d)
        if (r + d < a.rows) P[(tg.x * a.rows + r + d) * width + col] = e[d];
    }
#endif
}

#define K3_Q8_ROWS(T, NAME, RB) \
  template [[host_name("k3_q8_rows_" #NAME "_r" #RB)]] kernel void k3_q8_rows<T, RB>( \
      device const bfloat*, device const uint4*, device const half*, device T*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q8_ROWS(bfloat, bf16, 1)
K3_Q8_ROWS(bfloat, bf16, 2)
K3_Q8_ROWS(bfloat, bf16, 4)
K3_Q8_ROWS(bfloat, bf16, 8)
K3_Q8_ROWS(float, f32, 1)
K3_Q8_ROWS(float, f32, 2)
K3_Q8_ROWS(float, f32, 4)
K3_Q8_ROWS(float, f32, 8)

#define K3_Q8_GLU(RB) \
  template [[host_name("k3_q8_glu_r" #RB)]] kernel void k3_q8_glu<RB>( \
      device const bfloat*, device const uint4*, device const half*, device const uint4*, device const half*, \
      device bfloat*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q8_GLU(1)
K3_Q8_GLU(2)
K3_Q8_GLU(4)
K3_Q8_GLU(8)

// ============================================================================
// Affine Group-64 Q4 (u4 nibbles + half2(scale, min)) slice-interleaved dense kernels.
// Layout for K % 512 == 0 (8 K-slices, ng = K/512 groups of 64 per slice):
//   W_q: [N, ng, 2, 8] uint4  (16 bytes = 32 u4 nibbles; 8 slice lanes read a 128-byte cache line!)
//   W_s: [N, ng, 8]    half2  (scale, min; 8 slice lanes read a 32-byte line; 0.5625 B/elem!)
// ============================================================================

// GPU quantizer: bf16 src[row, src_col0 .. src_col0 + K] -> affine group-64 (W_q, W_s).
// Grid: (K/64, N, 1), threadgroup: (32, 1, 1).
kernel void k3_q4_quantize(device const bfloat* src [[buffer(0)]], device uint4* W_q [[buffer(1)]],
                           device half2* W_s [[buffer(2)]], constant Q8QuantArgs& a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint g_flat = tg.x;    // 0 .. K/64 - 1
  const uint n = tg.y;
  const uint ng = a.K / 512u;  // groups of 64 per slice
  const uint s = g_flat / ng;
  const uint g = g_flat % ng;

  const ulong base = ulong(n) * a.src_stride + a.src_col0 + g_flat * 64u + lane;
  const float v0 = float(src[base]);
  const float v1 = float(src[base + 32u]);
  const float vmin = simd_min(min(v0, v1));
  const float vmax = simd_max(max(v0, v1));
  const half hmin = half(vmin);
  const half hscale = half(vmax > vmin ? ((vmax - vmin) / 15.0f) : 0.0f);
  const float fmin = float(hmin);
  const float inv = float(hscale) > 0.0f ? (1.0f / float(hscale)) : 0.0f;

  // Pack 32 nibbles for half 0 (v0)
  {
    const uint qi = uint(clamp(int(rint((v0 - fmin) * inv)), 0, 15));
    uint w = qi << ((lane & 7u) * 4u);
    w |= simd_shuffle_xor(w, ushort(1));
    w |= simd_shuffle_xor(w, ushort(2));
    w |= simd_shuffle_xor(w, ushort(4));
    const uint w0 = simd_shuffle(w, ushort(0));
    const uint w1 = simd_shuffle(w, ushort(8));
    const uint w2 = simd_shuffle(w, ushort(16));
    const uint w3 = simd_shuffle(w, ushort(24));
    if (lane == 0u) W_q[ulong(n) * (a.K / 32u) + (2u * g) * 8u + s] = uint4(w0, w1, w2, w3);
  }
  // Pack 32 nibbles for half 1 (v1)
  {
    const uint qi = uint(clamp(int(rint((v1 - fmin) * inv)), 0, 15));
    uint w = qi << ((lane & 7u) * 4u);
    w |= simd_shuffle_xor(w, ushort(1));
    w |= simd_shuffle_xor(w, ushort(2));
    w |= simd_shuffle_xor(w, ushort(4));
    const uint w0 = simd_shuffle(w, ushort(0));
    const uint w1 = simd_shuffle(w, ushort(8));
    const uint w2 = simd_shuffle(w, ushort(16));
    const uint w3 = simd_shuffle(w, ushort(24));
    if (lane == 0u) {
      W_q[ulong(n) * (a.K / 32u) + (2u * g + 1u) * 8u + s] = uint4(w0, w1, w2, w3);
      W_s[ulong(n) * (a.K / 64u) + g * 8u + s] = half2(hscale, hmin);
    }
  }
}

// Dot 32 bf16 inputs x[0..31] with 32 affine u4 nibbles packed in uint4 q, returning (sum(q*x), sum(x)).
inline float2 k3_q4_dot32(device const bfloat* x, uint4 q) {
  float pq = 0.0f, sx = 0.0f;
  const uint words[4] = {q.x, q.y, q.z, q.w};
  for (uint j = 0u; j < 4u; ++j) {
    const uint4 xv = *reinterpret_cast<device const uint4*>(x + 8u * j);
    const float4 f0 = k3_bf16x4(xv.xy);
    const float4 f1 = k3_bf16x4(xv.zw);
    const uint w = words[j];
    sx += (f0.x + f0.y) + (f0.z + f0.w) + (f1.x + f1.y) + (f1.z + f1.w);
    pq = fma(f0.x, float(w & 15u), fma(f0.y, float((w >> 4u) & 15u),
         fma(f0.z, float((w >> 8u) & 15u), fma(f0.w, float((w >> 12u) & 15u), pq))));
    pq = fma(f1.x, float((w >> 16u) & 15u), fma(f1.y, float((w >> 20u) & 15u),
         fma(f1.z, float((w >> 24u) & 15u), fma(f1.w, float((w >> 28u) & 15u), pq))));
  }
  return float2(pq, sx);
}

// Multi-row Q4 group-64 dot (zero register spill: loops rows over k3_q4_dot32).
template <int RB>
inline void k3_q4_dot64_rb(device const bfloat* x_base, uint x_stride, uint r0, uint rows,
                           uint4 q0, uint4 q1, float2 sm, thread float (&acc)[RB]) {
  for (int r = 0; r < RB; ++r) {
    if (r0 + uint(r) >= rows) break;
    device const bfloat* xp = x_base + ulong(r) * x_stride;
    const float2 p0 = k3_q4_dot32(xp, q0);
    const float2 p1 = k3_q4_dot32(xp + 32u, q1);
    acc[r] = fma(p0.x + p1.x, sm.x, fma(p0.y + p1.y, sm.y, acc[r]));
  }
}

// Y[r, n] = X[r] . W_q4[n] (group-64) for 1-15 rows: 128 threads = 4 simdgroups = 16 output rows per threadgroup.
template <typename OutT, int RB>
kernel void k3_q4_rows(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                       device const half2* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                       constant Q8RowsArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u;
  const uint n = (tg * nsg + sg) * 4u + (lane >> 3);
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint ks = a.K / 8u;
  const uint ng = ks / 64u;
  const uint rn_idx = live ? n : 0u;
  device const uint4* wq = W_q + ulong(rn_idx) * (a.K / 32u) + s;
  device const half2* ws = W_s + ulong(rn_idx) * (a.K / 64u) + s;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float2 sm = float2(ws[g * 8u]);
      const uint4 q0 = wq[(2u * g) * 8u];
      const uint4 q1 = wq[(2u * g + 1u) * 8u];
      device const bfloat* xp0 = X + ulong(r0) * a.x_stride + s * ks + 64u * g;
      k3_q4_dot64_rb<RB>(xp0, a.x_stride, r0, a.rows, q0, q1, sm, acc);
    }
    for (int r = 0; r < RB; ++r) {
      const float v = k3_q8_tree8(acc[r]);
      if (s == 0u && live && r0 + uint(r) < a.rows) Y[ulong(r0 + uint(r)) * a.y_stride + n] = OutT(v);
    }
  }
}

// Fused Q4 GLU (Layer 0 dense MLP gate+up+SiTU, group-64) for 1-15 rows.
template <int RB>
kernel void k3_q4_glu(device const bfloat* X [[buffer(0)]], device const uint4* G_q [[buffer(1)]],
                      device const half2* G_s [[buffer(2)]], device const uint4* U_q [[buffer(3)]],
                      device const half2* U_s [[buffer(4)]], device bfloat* Y [[buffer(5)]],
                      constant Q8RowsArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u;
  const uint n = (tg * nsg + sg) * 4u + (lane >> 3);
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint ks = a.K / 8u;
  const uint ng = ks / 64u;
  const uint rn_idx = live ? n : 0u;
  device const uint4* gq = G_q + ulong(rn_idx) * (a.K / 32u) + s;
  device const half2* gs = G_s + ulong(rn_idx) * (a.K / 64u) + s;
  device const uint4* uq = U_q + ulong(rn_idx) * (a.K / 32u) + s;
  device const half2* us = U_s + ulong(rn_idx) * (a.K / 64u) + s;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float ag[RB], au[RB];
    for (int r = 0; r < RB; ++r) ag[r] = au[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float2 smg = float2(gs[g * 8u]);
      const float2 smu = float2(us[g * 8u]);
      const uint4 g0 = gq[(2u * g) * 8u], g1 = gq[(2u * g + 1u) * 8u];
      const uint4 u0 = uq[(2u * g) * 8u], u1 = uq[(2u * g + 1u) * 8u];
      for (int r = 0; r < RB; ++r) {
        if (r0 + uint(r) >= a.rows) break;
        device const bfloat* xp = X + ulong(r0 + uint(r)) * a.x_stride + s * ks + 64u * g;
        const float2 pg0 = k3_q4_dot32(xp, g0), pg1 = k3_q4_dot32(xp + 32u, g1);
        const float2 pu0 = k3_q4_dot32(xp, u0), pu1 = k3_q4_dot32(xp + 32u, u1);
        ag[r] = fma(pg0.x + pg1.x, smg.x, fma(pg0.y + pg1.y, smg.y, ag[r]));
        au[r] = fma(pu0.x + pu1.x, smu.x, fma(pu0.y + pu1.y, smu.y, au[r]));
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float g_val = float(bfloat(k3_q8_tree8(ag[r])));
      const float u_val = float(bfloat(k3_q8_tree8(au[r])));
      if (s == 0u && live && r0 + uint(r) < a.rows)
        Y[ulong(r0 + uint(r)) * a.y_stride + n] = bfloat(k3_situ(g_val, u_val, a.beta, a.lin));
    }
  }
}

inline void k3_q4_stage(threadgroup bfloat* ws, threadgroup bfloat* xs, device const uint4* W0q, device const half2* W0s,
                        device const uint4* W1q, device const half2* W1s, device const bfloat* X,
                        constant Q8RowsArgs& a, uint n0, uint r0, uint s, uint g, uint tid, uint glu) {
  const uint ks = a.K / 8u;
  const uint q_stride = a.K / 32u;
  const uint s_stride = a.K / 64u;
  {
    const uint row = tid >> 1;      // 0..63
    const uint h = tid & 1u;        // 0 or 1 (16 weights each)
    const uint is_u = glu && (row >= 32u);
    const uint wn = n0 + (is_u ? (row - 32u) : row);
    const bool live = wn < a.N;
    const ulong qidx = ulong(live ? wn : 0u) * q_stride + g * 8u + s;
    const ulong sidx = ulong(live ? wn : 0u) * s_stride + (g >> 1) * 8u + s;
    const float2 sm = live ? float2((is_u ? W1s : W0s)[sidx]) : float2(0.0f);
    const uint4 qv = live ? (is_u ? W1q : W0q)[qidx] : uint4(0);
    const uint w0 = h == 0u ? qv.x : qv.z;
    const uint w1 = h == 0u ? qv.y : qv.w;
    threadgroup bfloat* dst = ws + row * Q8_LD + h * 16u;
    for (uint k = 0u; k < 8u; ++k) {
      dst[k] = bfloat(fma(float((w0 >> (4u * k)) & 15u), sm.x, sm.y));
      dst[8u + k] = bfloat(fma(float((w1 >> (4u * k)) & 15u), sm.x, sm.y));
    }
  }
  {
    const uint row = tid >> 2;
    const uint b = tid & 3u;
    uint4 xv = uint4(0);
    if (r0 + row < a.rows) xv = *reinterpret_cast<device const uint4*>(X + ulong(r0 + row) * a.x_stride + s * ks + 32u * g + 8u * b);
    *reinterpret_cast<threadgroup uint4*>(xs + row * Q8_LD + 8u * b) = xv;
  }
}

kernel void k3_q4_slice_mma(device const bfloat* X [[buffer(0)]], device const uint4* W0q [[buffer(1)]],
                            device const half2* W0s [[buffer(2)]], device const uint4* W1q [[buffer(3)]],
                            device const half2* W1s [[buffer(4)]], device float* P [[buffer(5)]],
                            constant Q8RowsArgs& a [[buffer(6)]], constant uint& glu [[buffer(7)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ws[2][64 * Q8_LD], xs[2][32 * Q8_LD];
  const uint s = tg.x, n0 = tg.y * (glu ? 32u : 64u), r0 = tg.z * 32u;
  const uint ng = a.K / 256u;
  const uint width = glu ? 2u * a.N : a.N;
#if __METAL_VERSION__ >= 400
  (void)sg; (void)lane;
  constexpr auto desc = matmul2d_descriptor(
      32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<K3DenseTgBF, K3DenseTgBF, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }
  k3_q4_stage(ws[0], xs[0], W0q, W0s, W1q, W1s, X, a, n0, r0, s, 0u, tid, glu);
  for (uint g = 0u; g < ng; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g + 1u < ng) k3_q4_stage(ws[(g + 1u) & 1u], xs[(g + 1u) & 1u], W0q, W0s, W1q, W1s, X, a, n0, r0, s, g + 1u, tid, glu);
    K3DenseTgBF ta(xs[g & 1u], dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, int(Q8_LD)}));
    K3DenseTgBF tb(ws[g & 1u], dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, int(Q8_LD)}));
    op.run(ta, tb, acc);
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto at = acc.get_multidimensional_index(i);
      const uint wr = uint(at[0]), r = r0 + uint(at[1]);
      if (r >= a.rows) continue;
      const uint local_c = glu ? (wr < 32u ? n0 + wr : n0 + wr - 32u) : n0 + wr;
      if (local_c >= a.N) continue;
      const uint col = glu ? (wr < 32u ? local_c : a.N + local_c) : local_c;
      P[(tg.x * a.rows + r) * width + col] = acc[i];
    }
  }
#else
  const uint sn = sg / 2u, sr = sg % 2u;
  simdgroup_float8x8 acc[4][2];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
  k3_q4_stage(ws[0], xs[0], W0q, W0s, W1q, W1s, X, a, n0, r0, s, 0u, tid, glu);
  for (uint g = 0u; g < ng; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g + 1u < ng) k3_q4_stage(ws[(g + 1u) & 1u], xs[(g + 1u) & 1u], W0q, W0s, W1q, W1s, X, a, n0, r0, s, g + 1u, tid, glu);
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[2];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws[g & 1u] + (32u * sn + 8u * i) * Q8_LD + 8u * kk, Q8_LD);
      for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], xs[g & 1u] + (16u * sr + 8u * j) * Q8_LD + 8u * kk, Q8_LD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
  }
  const uint2 at = k3_q8_frag_at(lane);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const uint wr = 32u * sn + 8u * i + at.x, r = r0 + 16u * sr + 8u * j + at.y;
      const uint col = glu ? (wr < 32u ? n0 + wr : a.N + n0 + wr - 32u) : n0 + wr;
      if ((glu ? (wr < 32u ? n0 + wr : n0 + wr - 32u) : n0 + wr) >= a.N) continue;
      const auto e = acc[i][j].thread_elements();
      for (uint d = 0u; d < 2u; ++d)
        if (r + d < a.rows) P[(tg.x * a.rows + r + d) * width + col] = e[d];
    }
#endif
}

#define K3_Q4_ROWS(T, NAME, RB) \
  template [[host_name("k3_q4_rows_" #NAME "_r" #RB)]] kernel void k3_q4_rows<T, RB>( \
      device const bfloat*, device const uint4*, device const half2*, device T*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q4_ROWS(bfloat, bf16, 1)
K3_Q4_ROWS(bfloat, bf16, 2)
K3_Q4_ROWS(bfloat, bf16, 4)
K3_Q4_ROWS(bfloat, bf16, 8)
K3_Q4_ROWS(float, f32, 1)
K3_Q4_ROWS(float, f32, 2)
K3_Q4_ROWS(float, f32, 4)
K3_Q4_ROWS(float, f32, 8)

#define K3_Q4_GLU(RB) \
  template [[host_name("k3_q4_glu_r" #RB)]] kernel void k3_q4_glu<RB>( \
      device const bfloat*, device const uint4*, device const half2*, device const uint4*, device const half2*, \
      device bfloat*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q4_GLU(1)
K3_Q4_GLU(2)
K3_Q4_GLU(4)
K3_Q4_GLU(8)

// Small-N (N <= 1536, rows = 1..8) Q8 projection: 1 output row per 256-thread TG so all 80 cores stay busy!
// Unpacks weights once across all RB rows! Grid: (N, 1, 1), threadgroup: (256, 1, 1).
template <typename OutT, int RB>
kernel void k3_q8_rows_small(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                             device const half* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                             constant Q8RowsArgs& a [[buffer(4)]], uint n [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint ks = a.K / 8u;
  const uint ng = ks / 32u;
  const uint s = tid & 7u;
  device const uint4* wq = W_q + ulong(n) * (a.K / 16u) + s;
  device const half* ws = W_s + ulong(n) * (a.K / 32u) + s;

  threadgroup float sm[RB][8];
  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = tid >> 3; g < ng; g += 32u) {
      const float sc = float(ws[g * 8u]);
      const uint4 q0 = wq[(2u * g) * 8u];
      const uint4 q1 = wq[(2u * g + 1u) * 8u];
      for (int r = 0; r < RB; ++r) {
        if (r0 + uint(r) >= a.rows) break;
        device const bfloat* xp = X + ulong(r0 + uint(r)) * a.x_stride + s * ks + 32u * g;
        float p = k3_q8_dot16(0.0f, xp, q0);
        p = k3_q8_dot16(p, xp + 16u, q1);
        acc[r] = fma(p, sc, acc[r]);
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float sv = simd_sum(acc[r]);
      if (lane == 0u) sm[r][sg] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (int r = 0; r < RB; ++r) {
        if (r0 + uint(r) >= a.rows) break;
        float v = lane < 8u ? sm[r][lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) Y[ulong(r0 + uint(r)) * a.y_stride + n] = OutT(v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define K3_Q8_SMALL(T, NAME, RB) \
  template [[host_name("k3_q8_rows_small_" #NAME "_r" #RB)]] kernel void k3_q8_rows_small<T, RB>( \
      device const bfloat*, device const uint4*, device const half*, device T*, \
      constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q8_SMALL(bfloat, bf16, 1)
K3_Q8_SMALL(bfloat, bf16, 2)
K3_Q8_SMALL(bfloat, bf16, 4)
K3_Q8_SMALL(bfloat, bf16, 8)
K3_Q8_SMALL(float, f32, 1)
K3_Q8_SMALL(float, f32, 2)
K3_Q8_SMALL(float, f32, 4)
K3_Q8_SMALL(float, f32, 8)

// Fused KDA Q+K+V+G Q4 projection (1 dispatch instead of 4 across all 70 KDA layers!).
// Grid: (4 * (N / 16), 1, 1) where N == W_local (multiple of 16), threadgroup: (128, 1, 1).
// Writes Q,K,V into Proj[r * (3*N) + (0|1|2)*N + n] and G into Gout[r * N + n].
template <int RB>
kernel void k3_q4_qkvg(device const bfloat* X [[buffer(0)]],
                       device const uint4* Qq [[buffer(1)]], device const half2* Qs [[buffer(2)]],
                       device const uint4* Kq [[buffer(3)]], device const half2* Ks [[buffer(4)]],
                       device const uint4* Vq [[buffer(5)]], device const half2* Vs [[buffer(6)]],
                       device const uint4* Gq [[buffer(7)]], device const half2* Gs [[buffer(8)]],
                       device bfloat* Proj [[buffer(9)]], device bfloat* Gout [[buffer(10)]],
                       constant Q8RowsArgs& a [[buffer(11)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u;
  const uint n_flat = (tg * nsg + sg) * 4u + (lane >> 3);
  const uint q_idx = n_flat / a.N;
  const uint n = n_flat - q_idx * a.N;
  const uint ks = a.K / 8u;
  const uint ng = ks / 64u;
  const ulong q_off = ulong(n) * (a.K / 32u) + s;
  const ulong s_off = ulong(n) * (a.K / 64u) + s;
  device const uint4* wq = (q_idx == 0u ? Qq : (q_idx == 1u ? Kq : (q_idx == 2u ? Vq : Gq))) + q_off;
  device const half2* ws = (q_idx == 0u ? Qs : (q_idx == 1u ? Ks : (q_idx == 2u ? Vs : Gs))) + s_off;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float2 sm = float2(ws[g * 8u]);
      const uint4 q0 = wq[(2u * g) * 8u];
      const uint4 q1 = wq[(2u * g + 1u) * 8u];
      device const bfloat* xp0 = X + ulong(r0) * a.x_stride + s * ks + 64u * g;
      k3_q4_dot64_rb<RB>(xp0, a.x_stride, r0, a.rows, q0, q1, sm, acc);
    }
    for (int r = 0; r < RB; ++r) {
      const float v = k3_q8_tree8(acc[r]);
      if (s == 0u && r0 + uint(r) < a.rows) {
        if (q_idx < 3u) {
          Proj[ulong(r0 + uint(r)) * (3u * a.N) + q_idx * a.N + n] = bfloat(v);
        } else {
          Gout[ulong(r0 + uint(r)) * a.N + n] = bfloat(v);
        }
      }
    }
  }
}

#define K3_Q4_QKVG(RB) \
  template [[host_name("k3_q4_qkvg_r" #RB)]] kernel void k3_q4_qkvg<RB>( \
      device const bfloat*, device const uint4*, device const half2*, device const uint4*, device const half2*, \
      device const uint4*, device const half2*, device const uint4*, device const half2*, \
      device bfloat*, device bfloat*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q4_QKVG(1)
K3_Q4_QKVG(2)
K3_Q4_QKVG(4)
K3_Q4_QKVG(8)

// Fused Q4 matmul + bf16 residual add: Y[r, n] = bf16(bf16(X[r] . W_q4[n]) + Add[r, n]).
// Eliminates 92 k3_add2 dispatches + DRAM roundtrips on routed_up + shared!
template <int RB>
kernel void k3_q4_rows_add(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                           device const half2* W_s [[buffer(2)]], device const bfloat* Add [[buffer(3)]],
                           device bfloat* Y [[buffer(4)]], constant Q8RowsArgs& a [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u;
  const uint n = (tg * nsg + sg) * 4u + (lane >> 3);
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint ks = a.K / 8u;
  const uint ng = ks / 64u;
  const uint rn_idx = live ? n : 0u;
  device const uint4* wq = W_q + ulong(rn_idx) * (a.K / 32u) + s;
  device const half2* ws = W_s + ulong(rn_idx) * (a.K / 64u) + s;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float2 sm = float2(ws[g * 8u]);
      const uint4 q0 = wq[(2u * g) * 8u];
      const uint4 q1 = wq[(2u * g + 1u) * 8u];
      device const bfloat* xp0 = X + ulong(r0) * a.x_stride + s * ks + 64u * g;
      k3_q4_dot64_rb<RB>(xp0, a.x_stride, r0, a.rows, q0, q1, sm, acc);
    }
    for (int r = 0; r < RB; ++r) {
      const float v = float(bfloat(k3_q8_tree8(acc[r])));
      if (s == 0u && live && r0 + uint(r) < a.rows) {
        const ulong idx = ulong(r0 + uint(r)) * a.y_stride + n;
        Y[idx] = bfloat(v + float(Add[idx]));
      }
    }
  }
}

#define K3_Q4_ROWS_ADD(RB) \
  template [[host_name("k3_q4_rows_add_r" #RB)]] kernel void k3_q4_rows_add<RB>( \
      device const bfloat*, device const uint4*, device const half2*, device const bfloat*, \
      device bfloat*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q4_ROWS_ADD(1)
K3_Q4_ROWS_ADD(2)
K3_Q4_ROWS_ADD(4)
K3_Q4_ROWS_ADD(8)

// ============================================================================
// Multi-row (rows = 2..8) Hardware-MMA Q4 group-64 kernels:
// Unpacks each Q4 weight ONCE across all 2..8 verify rows (ZERO part buffer, ZERO slice_out!).
// 128 threads (4 simdgroups), N_TILE = 16, all 8 K-slices loaded in 128-byte coalesced bursts!
// ============================================================================
inline uint4 k3_q4_unpack8_bf16(uint w, float s, float m) {
  const bfloat2 a0 = bfloat2(bfloat(fma(float(w & 15u), s, m)), bfloat(fma(float((w >> 4u) & 15u), s, m)));
  const bfloat2 a1 = bfloat2(bfloat(fma(float((w >> 8u) & 15u), s, m)), bfloat(fma(float((w >> 12u) & 15u), s, m)));
  const bfloat2 a2 = bfloat2(bfloat(fma(float((w >> 16u) & 15u), s, m)), bfloat(fma(float((w >> 20u) & 15u), s, m)));
  const bfloat2 a3 = bfloat2(bfloat(fma(float((w >> 24u) & 15u), s, m)), bfloat(fma(float((w >> 28u) & 15u), s, m)));
  return uint4(as_type<uint>(a0), as_type<uint>(a1), as_type<uint>(a2), as_type<uint>(a3));
}

inline float k3_q4_mma8_core(device const bfloat* X, device const uint4* W_q, device const half2* W_s,
                             constant Q8RowsArgs& a, uint n0, uint tid, uint sg,
                             threadgroup uint4* ws_raw, threadgroup uint4* xs_raw) {
  threadgroup bfloat* ws = reinterpret_cast<threadgroup bfloat*>(ws_raw);
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(xs_raw);
  const uint ks = a.K / 8u;
  const uint nc = a.K / 256u;
  const uint q_stride = a.K / 32u;
  const uint s_stride = a.K / 64u;

  const uint w_row = tid >> 3;           // 0..15
  const uint w_s = tid & 7u;             // 0..7
  const uint wn = n0 + w_row;
  const bool w_live = wn < a.N;
  const ulong wq_base = ulong(w_live ? wn : 0u) * q_stride + w_s;
  const ulong ws_base = ulong(w_live ? wn : 0u) * s_stride + w_s;

  const uint x_row = tid >> 4;           // 0..7
  const uint x_s = (tid >> 1) & 7u;      // 0..7
  const uint x_h = tid & 1u;             // 0..1 (loads 2 uint4s = 16 bf16)
  const bool x_live = x_row < a.rows;
  const ulong x_base = ulong(x_live ? x_row : 0u) * a.x_stride + x_s * ks + x_h * 16u;
  threadgroup uint4* x_dst = xs_raw + (x_s * 8u + x_row) * 4u + x_h * 2u;
  threadgroup uint4* w_dst4 = ws_raw + (w_s * 16u + w_row) * 4u;

  simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

  // Software-pipelined DRAM prefetch: issue next tile loads before MMA so memory overlaps compute!
  uint4 qv = w_live ? W_q[wq_base] : uint4(0);
  float2 sm = w_live ? float2(W_s[ws_base]) : float2(0.0f);
  uint4 xv0 = uint4(0), xv1 = uint4(0);
  if (x_live) {
    device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base);
    xv0 = xp[0];
    xv1 = xp[1];
  }

  for (uint c = 0u; c < nc; ++c) {
    w_dst4[0] = k3_q4_unpack8_bf16(qv.x, sm.x, sm.y);
    w_dst4[1] = k3_q4_unpack8_bf16(qv.y, sm.x, sm.y);
    w_dst4[2] = k3_q4_unpack8_bf16(qv.z, sm.x, sm.y);
    w_dst4[3] = k3_q4_unpack8_bf16(qv.w, sm.x, sm.y);
    x_dst[0] = xv0;
    x_dst[1] = xv1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefetch next chunk from DRAM while MMA executes on current chunk!
    const uint cn = c + 1u;
    if (cn < nc) {
      qv = w_live ? W_q[wq_base + cn * 8u] : uint4(0);
      if ((cn & 1u) == 0u) sm = w_live ? float2(W_s[ws_base + (cn >> 1) * 8u]) : float2(0.0f);
      if (x_live) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base + cn * 32u);
        xv0 = xp[0];
        xv1 = xp[1];
      }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint ss = sg + pass * 4u;
      threadgroup const bfloat* wsg = ws + (ss * 16u) * 32u;
      threadgroup const bfloat* xsg = xs + (ss * 8u) * 32u;
      for (uint kk = 0u; kk < 4u; ++kk) {
        simdgroup_bfloat8x8 xb, wa0, wa1;
        simdgroup_load(xb, xsg + 8u * kk, 32u, ulong2(0, 0), true);
        simdgroup_load(wa0, wsg + 8u * kk, 32u);
        simdgroup_load(wa1, wsg + 8u * 32u + 8u * kk, 32u);
        simdgroup_multiply_accumulate(acc0, wa0, xb, acc0);
        simdgroup_multiply_accumulate(acc1, wa1, xb, acc1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* red = reinterpret_cast<threadgroup float*>(ws_raw);
  simdgroup_store(acc0, red + sg * 128u, 8u);
  simdgroup_store(acc1, red + sg * 128u + 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return red[tid] + red[128u + tid] + red[256u + tid] + red[384u + tid];
}

template <typename OutT>
kernel void k3_q4_rows_mma8(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                            device const half2* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                            constant Q8RowsArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];  // 8192 B (8 slices x 16 cols x 32 bf16)
  threadgroup uint4 xs_raw[256];  // 4096 B (8 slices x 8 rows x 32 bf16)
  const uint n0 = tg * 16u;
  const float val = k3_q4_mma8_core(X, W_q, W_s, a, n0, tid, sg, ws_raw, xs_raw);
  const uint n = n0 + (tid >> 3);
  const uint r = tid & 7u;
  if (n < a.N && r < a.rows) Y[ulong(r) * a.y_stride + n] = OutT(val);
}

template [[host_name("k3_q4_rows_mma8_bf16")]] kernel void k3_q4_rows_mma8<bfloat>(
    device const bfloat*, device const uint4*, device const half2*, device bfloat*, constant Q8RowsArgs&, uint, uint, uint);
template [[host_name("k3_q4_rows_mma8_f32")]] kernel void k3_q4_rows_mma8<float>(
    device const bfloat*, device const uint4*, device const half2*, device float*, constant Q8RowsArgs&, uint, uint, uint);

kernel void k3_q4_rows_add_mma8(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                                device const half2* W_s [[buffer(2)]], device const bfloat* Add [[buffer(3)]],
                                device bfloat* Y [[buffer(4)]], constant Q8RowsArgs& a [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];
  threadgroup uint4 xs_raw[256];
  const uint n0 = tg * 16u;
  const float val = float(bfloat(k3_q4_mma8_core(X, W_q, W_s, a, n0, tid, sg, ws_raw, xs_raw)));
  const uint n = n0 + (tid >> 3);
  const uint r = tid & 7u;
  if (n < a.N && r < a.rows) {
    const ulong idx = ulong(r) * a.y_stride + n;
    Y[idx] = bfloat(val + float(Add[idx]));
  }
}

kernel void k3_q4_qkvg_mma8(device const bfloat* X [[buffer(0)]],
                            device const uint4* Qq [[buffer(1)]], device const half2* Qs [[buffer(2)]],
                            device const uint4* Kq [[buffer(3)]], device const half2* Ks [[buffer(4)]],
                            device const uint4* Vq [[buffer(5)]], device const half2* Vs [[buffer(6)]],
                            device const uint4* Gq [[buffer(7)]], device const half2* Gs [[buffer(8)]],
                            device bfloat* Proj [[buffer(9)]], device bfloat* Gout [[buffer(10)]],
                            constant Q8RowsArgs& a [[buffer(11)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];
  threadgroup uint4 xs_raw[256];
  const uint tiles_per_mat = a.N / 16u;
  const uint q_idx = tg / tiles_per_mat;
  const uint n0 = (tg - q_idx * tiles_per_mat) * 16u;
  device const uint4* wq = (q_idx == 0u ? Qq : (q_idx == 1u ? Kq : (q_idx == 2u ? Vq : Gq)));
  device const half2* ws = (q_idx == 0u ? Qs : (q_idx == 1u ? Ks : (q_idx == 2u ? Vs : Gs)));
  const float val = k3_q4_mma8_core(X, wq, ws, a, n0, tid, sg, ws_raw, xs_raw);
  const uint n = n0 + (tid >> 3);
  const uint r = tid & 7u;
  if (n < a.N && r < a.rows) {
    if (q_idx < 3u) {
      Proj[ulong(r) * (3u * a.N) + q_idx * a.N + n] = bfloat(val);
    } else {
      Gout[ulong(r) * a.N + n] = bfloat(val);
    }
  }
}

// ============================================================================
// Multi-row (rows = 3..8) Hardware-MMA Q8 group-32 kernel:
// Speeds up Q8 DSpark 5L backbone (propose 5.7ms -> ~3.4ms) & target Q8 lm_head!
// ============================================================================
inline uint4 k3_q8_unpack8_bf16(uint w0, uint w1, float s) {
  const char4 c0 = as_type<char4>(w0), c1 = as_type<char4>(w1);
  const bfloat2 a0 = bfloat2(bfloat(float(c0.x) * s), bfloat(float(c0.y) * s));
  const bfloat2 a1 = bfloat2(bfloat(float(c0.z) * s), bfloat(float(c0.w) * s));
  const bfloat2 a2 = bfloat2(bfloat(float(c1.x) * s), bfloat(float(c1.y) * s));
  const bfloat2 a3 = bfloat2(bfloat(float(c1.z) * s), bfloat(float(c1.w) * s));
  return uint4(as_type<uint>(a0), as_type<uint>(a1), as_type<uint>(a2), as_type<uint>(a3));
}

template <typename OutT>
kernel void k3_q8_rows_mma8(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                            device const half* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                            constant Q8RowsArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];  // 8192 B (8 slices x 16 cols x 32 bf16)
  threadgroup uint4 xs_raw[256];  // 4096 B (8 slices x 8 rows x 32 bf16)
  threadgroup bfloat* ws = reinterpret_cast<threadgroup bfloat*>(ws_raw);
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(xs_raw);

  const uint n0 = tg * 16u;
  const uint ks = a.K / 8u;
  const uint ng = ks / 32u;
  const uint q_stride = a.K / 16u;
  const uint s_stride = a.K / 32u;

  const uint w_row = tid >> 3;           // 0..15
  const uint w_s = tid & 7u;             // 0..7
  const uint wn = n0 + w_row;
  const bool w_live = wn < a.N;
  const ulong wq_base = ulong(w_live ? wn : 0u) * q_stride + w_s;
  const ulong ws_base = ulong(w_live ? wn : 0u) * s_stride + w_s;

  const uint x_row = tid >> 4;           // 0..7
  const uint x_s = (tid >> 1) & 7u;      // 0..7
  const uint x_h = tid & 1u;             // 0..1
  const bool x_live = x_row < a.rows;
  const ulong x_base = ulong(x_live ? x_row : 0u) * a.x_stride + x_s * ks + x_h * 16u;
  threadgroup uint4* x_dst = xs_raw + (x_s * 8u + x_row) * 4u + x_h * 2u;
  threadgroup uint4* w_dst4 = ws_raw + (w_s * 16u + w_row) * 4u;

  simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

  uint4 q0 = w_live ? W_q[wq_base] : uint4(0);
  uint4 q1 = w_live ? W_q[wq_base + 8u] : uint4(0);
  float sc = w_live ? float(W_s[ws_base]) : 0.0f;
  uint4 xv0 = uint4(0), xv1 = uint4(0);
  if (x_live) {
    device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base);
    xv0 = xp[0];
    xv1 = xp[1];
  }

  for (uint g = 0u; g < ng; ++g) {
    w_dst4[0] = k3_q8_unpack8_bf16(q0.x, q0.y, sc);
    w_dst4[1] = k3_q8_unpack8_bf16(q0.z, q0.w, sc);
    w_dst4[2] = k3_q8_unpack8_bf16(q1.x, q1.y, sc);
    w_dst4[3] = k3_q8_unpack8_bf16(q1.z, q1.w, sc);
    x_dst[0] = xv0;
    x_dst[1] = xv1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gn = g + 1u;
    if (gn < ng) {
      q0 = w_live ? W_q[wq_base + (2u * gn) * 8u] : uint4(0);
      q1 = w_live ? W_q[wq_base + (2u * gn + 1u) * 8u] : uint4(0);
      sc = w_live ? float(W_s[ws_base + gn * 8u]) : 0.0f;
      if (x_live) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base + gn * 32u);
        xv0 = xp[0];
        xv1 = xp[1];
      }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint ss = sg + pass * 4u;
      threadgroup const bfloat* wsg = ws + (ss * 16u) * 32u;
      threadgroup const bfloat* xsg = xs + (ss * 8u) * 32u;
      for (uint kk = 0u; kk < 4u; ++kk) {
        simdgroup_bfloat8x8 xb, wa0, wa1;
        simdgroup_load(xb, xsg + 8u * kk, 32u, ulong2(0, 0), true);
        simdgroup_load(wa0, wsg + 8u * kk, 32u);
        simdgroup_load(wa1, wsg + 8u * 32u + 8u * kk, 32u);
        simdgroup_multiply_accumulate(acc0, wa0, xb, acc0);
        simdgroup_multiply_accumulate(acc1, wa1, xb, acc1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* red = reinterpret_cast<threadgroup float*>(ws_raw);
  simdgroup_store(acc0, red + sg * 128u, 8u);
  simdgroup_store(acc1, red + sg * 128u + 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float val = red[tid] + red[128u + tid] + red[256u + tid] + red[384u + tid];
  const uint n = n0 + (tid >> 3);
  const uint r = tid & 7u;
  if (n < a.N && r < a.rows) Y[ulong(r) * a.y_stride + n] = OutT(val);
}

template [[host_name("k3_q8_rows_mma8_bf16")]] kernel void k3_q8_rows_mma8<bfloat>(
    device const bfloat*, device const uint4*, device const half*, device bfloat*, constant Q8RowsArgs&, uint, uint, uint);
template [[host_name("k3_q8_rows_mma8_f32")]] kernel void k3_q8_rows_mma8<float>(
    device const bfloat*, device const uint4*, device const half*, device float*, constant Q8RowsArgs&, uint, uint, uint);

// ============================================================================
// Multi-row (rows = 9..16) Hardware-MMA Q4 group-64 & Q8 group-32 kernels:
// Unpacks weights ONCE across all 9..16 verify rows (ZERO part buffer, ZERO slice_out -> 100% concurrent-safe!).
// ============================================================================
inline float2 k3_q4_mma16_core(device const bfloat* X, device const uint4* W_q, device const half2* W_s,
                               constant Q8RowsArgs& a, uint n0, uint tid, uint sg,
                               threadgroup uint4* ws_raw, threadgroup uint4* xs_raw) {
  threadgroup bfloat* ws = reinterpret_cast<threadgroup bfloat*>(ws_raw);
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(xs_raw);
  const uint ks = a.K / 8u;
  const uint nc = a.K / 256u;
  const uint q_stride = a.K / 32u;
  const uint s_stride = a.K / 64u;

  const uint w_row = tid >> 3;           // 0..15
  const uint w_s = tid & 7u;             // 0..7
  const uint wn = n0 + w_row;
  const bool w_live = wn < a.N;
  const ulong wq_base = ulong(w_live ? wn : 0u) * q_stride + w_s;
  const ulong ws_base = ulong(w_live ? wn : 0u) * s_stride + w_s;

  const uint x_row = tid >> 3;           // 0..15
  const uint x_s = tid & 7u;             // 0..7
  const bool x_live = x_row < a.rows;
  const ulong x_base = ulong(x_live ? x_row : 0u) * a.x_stride + x_s * ks;
  threadgroup uint4* x_dst = xs_raw + (x_s * 16u + x_row) * 4u;
  threadgroup uint4* w_dst4 = ws_raw + (w_s * 16u + w_row) * 4u;

  simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);

  uint4 qv = w_live ? W_q[wq_base] : uint4(0);
  float2 sm = w_live ? float2(W_s[ws_base]) : float2(0.0f);
  uint4 xv0 = uint4(0), xv1 = uint4(0), xv2 = uint4(0), xv3 = uint4(0);
  if (x_live) {
    device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base);
    xv0 = xp[0]; xv1 = xp[1]; xv2 = xp[2]; xv3 = xp[3];
  }

  for (uint c = 0u; c < nc; ++c) {
    w_dst4[0] = k3_q4_unpack8_bf16(qv.x, sm.x, sm.y);
    w_dst4[1] = k3_q4_unpack8_bf16(qv.y, sm.x, sm.y);
    w_dst4[2] = k3_q4_unpack8_bf16(qv.z, sm.x, sm.y);
    w_dst4[3] = k3_q4_unpack8_bf16(qv.w, sm.x, sm.y);
    x_dst[0] = xv0; x_dst[1] = xv1; x_dst[2] = xv2; x_dst[3] = xv3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cn = c + 1u;
    if (cn < nc) {
      qv = w_live ? W_q[wq_base + cn * 8u] : uint4(0);
      if ((cn & 1u) == 0u) sm = w_live ? float2(W_s[ws_base + (cn >> 1) * 8u]) : float2(0.0f);
      if (x_live) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base + cn * 32u);
        xv0 = xp[0]; xv1 = xp[1]; xv2 = xp[2]; xv3 = xp[3];
      }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint ss = sg + pass * 4u;
      threadgroup const bfloat* wsg = ws + (ss * 16u) * 32u;
      threadgroup const bfloat* xsg = xs + (ss * 16u) * 32u;
      for (uint kk = 0u; kk < 4u; ++kk) {
        simdgroup_bfloat8x8 xb0, xb1, wa0, wa1;
        simdgroup_load(xb0, xsg + 8u * kk, 32u, ulong2(0, 0), true);
        simdgroup_load(xb1, xsg + 8u * 32u + 8u * kk, 32u, ulong2(0, 0), true);
        simdgroup_load(wa0, wsg + 8u * kk, 32u);
        simdgroup_load(wa1, wsg + 8u * 32u + 8u * kk, 32u);
        simdgroup_multiply_accumulate(acc00, wa0, xb0, acc00);
        simdgroup_multiply_accumulate(acc01, wa0, xb1, acc01);
        simdgroup_multiply_accumulate(acc10, wa1, xb0, acc10);
        simdgroup_multiply_accumulate(acc11, wa1, xb1, acc11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* red = reinterpret_cast<threadgroup float*>(ws_raw);
  simdgroup_store(acc00, red + sg * 256u + 0u, 8u);
  simdgroup_store(acc01, red + sg * 256u + 64u, 8u);
  simdgroup_store(acc10, red + sg * 256u + 128u, 8u);
  simdgroup_store(acc11, red + sg * 256u + 192u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float v0 = red[tid] + red[256u + tid] + red[512u + tid] + red[768u + tid];
  const float v1 = red[128u + tid] + red[384u + tid] + red[640u + tid] + red[896u + tid];
  return float2(v0, v1);
}

template <typename OutT>
kernel void k3_q4_rows_mma16(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                             device const half2* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                             constant Q8RowsArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];  // 8192 B (8 slices x 16 cols x 32 bf16)
  threadgroup uint4 xs_raw[512];  // 8192 B (8 slices x 16 rows x 32 bf16)
  const uint n0 = tg * 16u;
  const float2 val = k3_q4_mma16_core(X, W_q, W_s, a, n0, tid, sg, ws_raw, xs_raw);
  const uint n_lo = n0 + ((tid & 63u) >> 3);
  const uint n_hi = n_lo + 8u;
  const uint r = ((tid >> 6) << 3) | (tid & 7u);
  if (r < a.rows) {
    if (n_lo < a.N) Y[ulong(r) * a.y_stride + n_lo] = OutT(val.x);
    if (n_hi < a.N) Y[ulong(r) * a.y_stride + n_hi] = OutT(val.y);
  }
}

template [[host_name("k3_q4_rows_mma16_bf16")]] kernel void k3_q4_rows_mma16<bfloat>(
    device const bfloat*, device const uint4*, device const half2*, device bfloat*, constant Q8RowsArgs&, uint, uint, uint);
template [[host_name("k3_q4_rows_mma16_f32")]] kernel void k3_q4_rows_mma16<float>(
    device const bfloat*, device const uint4*, device const half2*, device float*, constant Q8RowsArgs&, uint, uint, uint);

kernel void k3_q4_rows_add_mma16(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                                 device const half2* W_s [[buffer(2)]], device const bfloat* Add [[buffer(3)]],
                                 device bfloat* Y [[buffer(4)]], constant Q8RowsArgs& a [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];
  threadgroup uint4 xs_raw[512];
  const uint n0 = tg * 16u;
  const float2 val = k3_q4_mma16_core(X, W_q, W_s, a, n0, tid, sg, ws_raw, xs_raw);
  const uint n_lo = n0 + ((tid & 63u) >> 3);
  const uint n_hi = n_lo + 8u;
  const uint r = ((tid >> 6) << 3) | (tid & 7u);
  if (r < a.rows) {
    if (n_lo < a.N) {
      const ulong idx = ulong(r) * a.y_stride + n_lo;
      Y[idx] = bfloat(float(bfloat(val.x)) + float(Add[idx]));
    }
    if (n_hi < a.N) {
      const ulong idx = ulong(r) * a.y_stride + n_hi;
      Y[idx] = bfloat(float(bfloat(val.y)) + float(Add[idx]));
    }
  }
}

kernel void k3_q4_qkvg_mma16(device const bfloat* X [[buffer(0)]],
                             device const uint4* Qq [[buffer(1)]], device const half2* Qs [[buffer(2)]],
                             device const uint4* Kq [[buffer(3)]], device const half2* Ks [[buffer(4)]],
                             device const uint4* Vq [[buffer(5)]], device const half2* Vs [[buffer(6)]],
                             device const uint4* Gq [[buffer(7)]], device const half2* Gs [[buffer(8)]],
                             device bfloat* Proj [[buffer(9)]], device bfloat* Gout [[buffer(10)]],
                             constant Q8RowsArgs& a [[buffer(11)]], uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];
  threadgroup uint4 xs_raw[512];
  const uint tiles_per_mat = a.N / 16u;
  const uint q_idx = tg / tiles_per_mat;
  const uint n0 = (tg - q_idx * tiles_per_mat) * 16u;
  device const uint4* wq = (q_idx == 0u ? Qq : (q_idx == 1u ? Kq : (q_idx == 2u ? Vq : Gq)));
  device const half2* ws = (q_idx == 0u ? Qs : (q_idx == 1u ? Ks : (q_idx == 2u ? Vs : Gs)));
  const float2 val = k3_q4_mma16_core(X, wq, ws, a, n0, tid, sg, ws_raw, xs_raw);
  const uint n_lo = n0 + ((tid & 63u) >> 3);
  const uint n_hi = n_lo + 8u;
  const uint r = ((tid >> 6) << 3) | (tid & 7u);
  if (r < a.rows) {
    if (q_idx < 3u) {
      if (n_lo < a.N) Proj[ulong(r) * (3u * a.N) + q_idx * a.N + n_lo] = bfloat(val.x);
      if (n_hi < a.N) Proj[ulong(r) * (3u * a.N) + q_idx * a.N + n_hi] = bfloat(val.y);
    } else {
      if (n_lo < a.N) Gout[ulong(r) * a.N + n_lo] = bfloat(val.x);
      if (n_hi < a.N) Gout[ulong(r) * a.N + n_hi] = bfloat(val.y);
    }
  }
}

template <typename OutT>
kernel void k3_q8_rows_mma16(device const bfloat* X [[buffer(0)]], device const uint4* W_q [[buffer(1)]],
                             device const half* W_s [[buffer(2)]], device OutT* Y [[buffer(3)]],
                             constant Q8RowsArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 ws_raw[512];  // 8192 B (8 slices x 16 cols x 32 bf16)
  threadgroup uint4 xs_raw[512];  // 8192 B (8 slices x 16 rows x 32 bf16)
  threadgroup bfloat* ws = reinterpret_cast<threadgroup bfloat*>(ws_raw);
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(xs_raw);

  const uint n0 = tg * 16u;
  const uint ks = a.K / 8u;
  const uint ng = ks / 32u;
  const uint q_stride = a.K / 16u;
  const uint s_stride = a.K / 32u;

  const uint w_row = tid >> 3;
  const uint w_s = tid & 7u;
  const uint wn = n0 + w_row;
  const bool w_live = wn < a.N;
  const ulong wq_base = ulong(w_live ? wn : 0u) * q_stride + w_s;
  const ulong ws_base = ulong(w_live ? wn : 0u) * s_stride + w_s;

  const uint x_row = tid >> 3;
  const uint x_s = tid & 7u;
  const bool x_live = x_row < a.rows;
  const ulong x_base = ulong(x_live ? x_row : 0u) * a.x_stride + x_s * ks;
  threadgroup uint4* x_dst = xs_raw + (x_s * 16u + x_row) * 4u;
  threadgroup uint4* w_dst4 = ws_raw + (w_s * 16u + w_row) * 4u;

  simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);

  uint4 q0 = w_live ? W_q[wq_base] : uint4(0);
  uint4 q1 = w_live ? W_q[wq_base + 8u] : uint4(0);
  float sc = w_live ? float(W_s[ws_base]) : 0.0f;
  uint4 xv0 = uint4(0), xv1 = uint4(0), xv2 = uint4(0), xv3 = uint4(0);
  if (x_live) {
    device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base);
    xv0 = xp[0]; xv1 = xp[1]; xv2 = xp[2]; xv3 = xp[3];
  }

  for (uint g = 0u; g < ng; ++g) {
    w_dst4[0] = k3_q8_unpack8_bf16(q0.x, q0.y, sc);
    w_dst4[1] = k3_q8_unpack8_bf16(q0.z, q0.w, sc);
    w_dst4[2] = k3_q8_unpack8_bf16(q1.x, q1.y, sc);
    w_dst4[3] = k3_q8_unpack8_bf16(q1.z, q1.w, sc);
    x_dst[0] = xv0; x_dst[1] = xv1; x_dst[2] = xv2; x_dst[3] = xv3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gn = g + 1u;
    if (gn < ng) {
      q0 = w_live ? W_q[wq_base + (2u * gn) * 8u] : uint4(0);
      q1 = w_live ? W_q[wq_base + (2u * gn + 1u) * 8u] : uint4(0);
      sc = w_live ? float(W_s[ws_base + gn * 8u]) : 0.0f;
      if (x_live) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(X + x_base + gn * 32u);
        xv0 = xp[0]; xv1 = xp[1]; xv2 = xp[2]; xv3 = xp[3];
      }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint ss = sg + pass * 4u;
      threadgroup const bfloat* wsg = ws + (ss * 16u) * 32u;
      threadgroup const bfloat* xsg = xs + (ss * 16u) * 32u;
      for (uint kk = 0u; kk < 4u; ++kk) {
        simdgroup_bfloat8x8 xb0, xb1, wa0, wa1;
        simdgroup_load(xb0, xsg + 8u * kk, 32u, ulong2(0, 0), true);
        simdgroup_load(xb1, xsg + 8u * 32u + 8u * kk, 32u, ulong2(0, 0), true);
        simdgroup_load(wa0, wsg + 8u * kk, 32u);
        simdgroup_load(wa1, wsg + 8u * 32u + 8u * kk, 32u);
        simdgroup_multiply_accumulate(acc00, wa0, xb0, acc00);
        simdgroup_multiply_accumulate(acc01, wa0, xb1, acc01);
        simdgroup_multiply_accumulate(acc10, wa1, xb0, acc10);
        simdgroup_multiply_accumulate(acc11, wa1, xb1, acc11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* red = reinterpret_cast<threadgroup float*>(ws_raw);
  simdgroup_store(acc00, red + sg * 256u + 0u, 8u);
  simdgroup_store(acc01, red + sg * 256u + 64u, 8u);
  simdgroup_store(acc10, red + sg * 256u + 128u, 8u);
  simdgroup_store(acc11, red + sg * 256u + 192u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float v0 = red[tid] + red[256u + tid] + red[512u + tid] + red[768u + tid];
  const float v1 = red[128u + tid] + red[384u + tid] + red[640u + tid] + red[896u + tid];
  const uint n_lo = n0 + ((tid & 63u) >> 3);
  const uint n_hi = n_lo + 8u;
  const uint r = ((tid >> 6) << 3) | (tid & 7u);
  if (r < a.rows) {
    if (n_lo < a.N) Y[ulong(r) * a.y_stride + n_lo] = OutT(v0);
    if (n_hi < a.N) Y[ulong(r) * a.y_stride + n_hi] = OutT(v1);
  }
}

template [[host_name("k3_q8_rows_mma16_bf16")]] kernel void k3_q8_rows_mma16<bfloat>(
    device const bfloat*, device const uint4*, device const half*, device bfloat*, constant Q8RowsArgs&, uint, uint, uint);
template [[host_name("k3_q8_rows_mma16_f32")]] kernel void k3_q8_rows_mma16<float>(
    device const bfloat*, device const uint4*, device const half*, device float*, constant Q8RowsArgs&, uint, uint, uint);

// Metal 4 matmul2d BF16 projection for K == 128 slice-interleaved weights (e.g. KDA f_b_proj [W_local, 128]).
// Eliminates the 52 ms scalar fallback during 1024-row prefill!
// Grid: ((N + 63) / 64, (rows + 63) / 64, 1), threadgroup: (128, 1, 1).
kernel void k3_bf16_k128_mma(device const bfloat* X [[buffer(0)]], device const uint4* W_u4 [[buffer(1)]],
                             device bfloat* Y [[buffer(2)]], constant Q8RowsArgs& a [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint LD = 72u;
  threadgroup bfloat xs[64 * LD];
  threadgroup bfloat ws[64 * LD];
  const uint n0 = tg.x * 64u;
  const uint r0 = tg.y * 64u;
#if __METAL_VERSION__ >= 400
  constexpr auto desc = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<K3DenseTgBF, K3DenseTgBF, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }
  K3DenseTgBF ta(xs, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, int(LD)}));
  K3DenseTgBF tb(ws, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, int(LD)}));
  for (uint half_k = 0u; half_k < 2u; ++half_k) {
    for (uint i = tid; i < 512u; i += 128u) {
      const uint rr = i >> 3;
      const uint q = i & 7u;
      const uint r = r0 + rr;
      *reinterpret_cast<threadgroup uint4*>(xs + rr * LD + q * 8u) =
          (r < a.rows) ? *reinterpret_cast<device const uint4*>(X + ulong(r) * a.x_stride + half_k * 64u + q * 8u) : uint4(0u);
      const uint wr = rr;
      const uint n = n0 + wr;
      const uint t_blk = q & 1u;
      const uint s_loc = q >> 1;
      const uint s = half_k * 4u + s_loc;
      const uint src_b = t_blk * 8u + s;
      *reinterpret_cast<threadgroup uint4*>(ws + wr * LD + s_loc * 16u + t_blk * 8u) =
          (n < a.N) ? W_u4[ulong(n) * 16u + src_b] : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(ta, tb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto at = acc.get_multidimensional_index(i);
      const uint col = n0 + uint(at[0]), r = r0 + uint(at[1]);
      if (r < a.rows && col < a.N) Y[ulong(r) * a.y_stride + col] = bfloat(acc[i]);
    }
  }
#else
  (void)X; (void)W_u4; (void)Y; (void)a; (void)n0; (void)r0; (void)tid;
#endif
}
