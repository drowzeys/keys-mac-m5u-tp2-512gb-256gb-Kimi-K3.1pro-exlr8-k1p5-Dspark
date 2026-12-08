// EXLR8 v4 pmul1x-f16 trellis experts (K=1.5 routed, K=2.0 shared) + two-Mac MCDMA pair reductions for Kimi K3.1.
// Optimized for Apple M5 Ultra (80-core GPU, 1.2 TB/s):
//   - Hoisted 2-word 32-bit bit-window extraction (never loads 3rd word; 0 branches on o<32)
//   - uchar4 byte-sum + deferred -510*xsum cancellation (0 subtracts in inner loop)
//   - Direct L1-cached device reads with ZERO threadgroup barriers in RP==1 decode loops
//   - Split-K (S=2 for routed, S=4 for shared) for full 80-core GPU saturation
#include "kimi_common.h"
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using K3TgBF = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
#endif

constant constexpr uint PMUL1X_1 = 0x13755EC1u;
constant constexpr uint PMUL1X_2 = 0xF8D9B559u;
constant constexpr float C_MUL1_OVER_128 = 0.00676727294921875f * 0.0078125f;
constant constexpr uint EXLR8_NOWHERE = 0xFFFFFFFFu;

// Unnormalized 128-point Sylvester FWHT on 4 values per lane held at index (lane + 32*q).
inline void k3_fwht128(thread float (&v)[4], uint lane) {
  for (ushort d = 1; d < 32; d <<= 1) {
    for (uint q = 0; q < 4; ++q) {
      const float other = simd_shuffle_xor(v[q], d);
      v[q] = (lane & d) ? (other - v[q]) : (v[q] + other);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
}

// Precomputed per-lane bit-window descriptor for one 16x16 pmul1x-f16 tile.
// All 4 states of a lane span 3*K2+20 <= 32 bits (29 for K2=3, 32 for K2=4),
// so they ALWAYS fit inside a single 32-bit uint extracted from only 2 words (w0, w1)!
template <uint K2>
struct PmulLane {
  uint a;
  uint a1;
  uint b0;
  uint rs;
  uint lane;
  static inline PmulLane make(uint lane_) {
    constexpr uint NW = 4u * K2;
    constexpr uint TOTAL = 32u * NW;
    const uint first = (K2 * (4u * lane_ + 1u) + TOTAL - 20u) % TOTAL;
    const uint a_ = first >> 5;
    const uint a1_ = (a_ + 1u == NW) ? 0u : (a_ + 1u);
    const uint b0_ = first & 31u;
    return {a_, a1_, b0_, 32u - b0_, lane_};
  }
};

// Accumulate unsigned pmul1x dot product (without -510 bias) into float2 acc for 1 row (lo, hi).
// Hoisted 2-word bit-window + 32-bit SWAR pairwise byte sums (optimal ALU mix per K2)!
template <uint K2>
inline void k3_pmul1x_acc1_words(uint w0, uint w1, PmulLane<K2> pl, float2 lo, float2 hi, thread float2& acc) {
  const uint bits32 = (K2 == 3u) ? ((w0 << pl.b0) | (w1 >> pl.rs))
                                 : (pl.b0 ? ((w0 << 16u) | (w1 >> 16u)) : w0);
  const uint s0 = bits32 >> 12u;
  const uint s1 = (bits32 << K2) >> 12u;
  const uint s2 = (bits32 << (2u * K2)) >> 12u;
  const uint s3 = (K2 == 4u) ? (bits32 & 0xFFFFFu) : ((bits32 << (3u * K2)) >> 12u);
  {
    const uint m1 = s0 * PMUL1X_1;
    const uint m2 = s0 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    acc.x = fma(float(u.y), lo.y, fma(float(u.x), lo.x, acc.x));
  }
  {
    const uint m1 = s1 * PMUL1X_1;
    const uint m2 = s1 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    acc.x = fma(float(u.y), hi.y, fma(float(u.x), hi.x, acc.x));
  }
  {
    const uint m1 = s2 * PMUL1X_1;
    const uint m2 = s2 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    acc.y = fma(float(u.y), lo.y, fma(float(u.x), lo.x, acc.y));
  }
  {
    const uint m1 = s3 * PMUL1X_1;
    const uint m2 = s3 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    acc.y = fma(float(u.y), hi.y, fma(float(u.x), hi.x, acc.y));
  }
}

template <uint K2>
inline void k3_pmul1x_acc1_direct(const device uint* tile, PmulLane<K2> pl, float2 lo, float2 hi, thread float2& acc) {
  const uint w0 = tile[pl.a];
  const uint w1 = (K2 == 4u && pl.b0 == 0u) ? 0u : tile[pl.a1];
  k3_pmul1x_acc1_words<K2>(w0, w1, pl, lo, hi, acc);
}

// Decode lane's 8 unsigned weights (u[0..3] as 4 ushort2 pairs, NO -510 subtraction!) from pre-loaded (w0, w1).
template <uint K2>
inline void k3_pmul1x_decode_u16_words(uint w0, uint w1, PmulLane<K2> pl, thread ushort2 (&u)[4]) {
  const uint bits32 = (K2 == 3u) ? ((w0 << pl.b0) | (w1 >> pl.rs))
                                 : (pl.b0 ? ((w0 << 16u) | (w1 >> 16u)) : w0);
  const uint st[4] = {
      bits32 >> 12u,
      extract_bits(bits32, 12u - K2, 20u),
      extract_bits(bits32, 12u - 2u * K2, 20u),
      (K2 == 4u) ? (bits32 & 0xFFFFFu) : extract_bits(bits32, 12u - 3u * K2, 20u),
  };
  for (uint q = 0u; q < 4u; ++q) {
    const uint m1 = st[q] * PMUL1X_1;
    const uint m2 = st[q] * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    u[q] = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
  }
}

template <uint K2>
inline void k3_pmul1x_decode_u16(const device uint* tile, PmulLane<K2> pl, thread ushort2 (&u)[4]) {
  const uint w0 = tile[pl.a];
  const uint w1 = (K2 == 4u && pl.b0 == 0u) ? 0u : tile[pl.a1];
  k3_pmul1x_decode_u16_words<K2>(w0, w1, pl, u);
}

inline void k3_pmul1x_fma_u16(thread const ushort2 (&u)[4], float2 lo, float2 hi, thread float2& acc) {
  acc.x = fma(float(u[0].y), lo.y, fma(float(u[0].x), lo.x, acc.x));
  acc.x = fma(float(u[1].y), hi.y, fma(float(u[1].x), hi.x, acc.x));
  acc.y = fma(float(u[2].y), lo.y, fma(float(u[2].x), lo.x, acc.y));
  acc.y = fma(float(u[3].y), hi.y, fma(float(u[3].x), hi.x, acc.y));
}

// Native int16 x uint10 -> int32 imad pmul1x dot product (+13% faster than f32 under metal4.0, 15-bit per-block precision!).
template <uint K2>
inline void k3_pmul1x_acc1_i16_words(uint w0, uint w1, PmulLane<K2> pl, short2 lo, short2 hi, thread int2& acc) {
  const uint bits32 = (K2 == 3u) ? ((w0 << pl.b0) | (w1 >> pl.rs))
                                 : (pl.b0 ? ((w0 << 16u) | (w1 >> 16u)) : w0);
  const uint s0 = bits32 >> 12u;
  const uint s1 = extract_bits(bits32, 12u - K2, 20u);
  const uint s2 = extract_bits(bits32, 12u - 2u * K2, 20u);
  const uint s3 = (K2 == 4u) ? (bits32 & 0xFFFFFu) : extract_bits(bits32, 12u - 3u * K2, 20u);
  {
    const uint m1 = s0 * PMUL1X_1, m2 = s0 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = as_type<ushort2>(a1) + as_type<ushort2>(a2).yx;
    acc.x += int(u.x) * int(lo.x) + int(u.y) * int(lo.y);
  }
  {
    const uint m1 = s1 * PMUL1X_1, m2 = s1 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = as_type<ushort2>(a1) + as_type<ushort2>(a2).yx;
    acc.x += int(u.x) * int(hi.x) + int(u.y) * int(hi.y);
  }
  {
    const uint m1 = s2 * PMUL1X_1, m2 = s2 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = as_type<ushort2>(a1) + as_type<ushort2>(a2).yx;
    acc.y += int(u.x) * int(lo.x) + int(u.y) * int(lo.y);
  }
  {
    const uint m1 = s3 * PMUL1X_1, m2 = s3 * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = as_type<ushort2>(a1) + as_type<ushort2>(a2).yx;
    acc.y += int(u.x) * int(hi.x) + int(u.y) * int(hi.y);
  }
}

template <uint K2>
inline void k3_pmul1x_acc1_i16_direct(const device uint* tile, PmulLane<K2> pl, short2 lo, short2 hi, thread int2& acc) {
  const uint w0 = tile[pl.a];
  const uint w1 = (K2 == 4u && pl.b0 == 0u) ? 0u : tile[pl.a1];
  k3_pmul1x_acc1_i16_words<K2>(w0, w1, pl, lo, hi, acc);
}

inline void k3_pmul1x_fma_i16(thread const ushort2 (&u)[4], short2 lo, short2 hi, thread int2& acc) {
  acc.x += int(u[0].x) * int(lo.x) + int(u[0].y) * int(lo.y);
  acc.x += int(u[1].x) * int(hi.x) + int(u[1].y) * int(hi.y);
  acc.y += int(u[2].x) * int(lo.x) + int(u[2].y) * int(lo.y);
  acc.y += int(u[3].x) * int(hi.x) + int(u[3].y) * int(hi.y);
}

// Decode lane's 8 signed weights directly into transposed [128, 72] bfloat TG buffer ws[col * 72 + k] (bank-conflict-free!) for Metal 4 matmul2d.
constant constexpr uint K3_WS_LD = 72u;

template <uint K2>
inline void k3_pmul1x_decode_bf16_t64(const device uint* tile, PmulLane<K2> pl, uint r0, uint c0, uint k_off, uint col_off,
                                      float sc, threadgroup bfloat* ws) {
  const uint w0 = tile[pl.a];
  const uint bits32 = (K2 == 3u) ? ((w0 << pl.b0) | (tile[pl.a1] >> pl.rs))
                                 : (pl.b0 ? ((w0 << 16u) | (tile[pl.a1] >> 16u)) : w0);
  for (uint q = 0u; q < 4u; ++q) {
    const uint st = (K2 == 4u && q == 3u) ? (bits32 & 0xFFFFFu) : extract_bits(bits32, 12u - K2 * q, 20u);
    const uint m1 = st * PMUL1X_1;
    const uint m2 = st * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    const uint rr = k_off + r0 + ((q & 1u) ? 8u : 0u);
    const uint cc = col_off + c0 + ((q >= 2u) ? 8u : 0u);
    *reinterpret_cast<threadgroup bfloat2*>(ws + cc * K3_WS_LD + rr) =
        bfloat2(bfloat(float(int(u.x) - 510) * sc), bfloat(float(int(u.y) - 510) * sc));
  }
}

// Decode lane's 8 signed weights directly into a 16x16 row-major bfloat TG tile ws[k][c] scaled by sc.
template <uint K2>
inline void k3_pmul1x_decode_bf16_tile(const device uint* tile, PmulLane<K2> pl, uint r0, uint c0, float sc,
                                       threadgroup bfloat* ws) {
  const uint w0 = tile[pl.a];
  const uint bits32 = (K2 == 3u) ? ((w0 << pl.b0) | (tile[pl.a1] >> pl.rs))
                                 : (pl.b0 ? ((w0 << 16u) | (tile[pl.a1] >> 16u)) : w0);
  for (uint q = 0u; q < 4u; ++q) {
    const uint st = (K2 == 4u && q == 3u) ? (bits32 & 0xFFFFFu) : ((bits32 << (K2 * q)) >> 12u);
    const uint m1 = st * PMUL1X_1;
    const uint m2 = st * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    const uint rr = r0 + ((q & 1u) ? 8u : 0u);
    const uint cc = c0 + ((q >= 2u) ? 8u : 0u);
    ws[rr * 16u + cc] = bfloat(float(int(u.x) - 510) * sc);
    ws[(rr + 1u) * 16u + cc] = bfloat(float(int(u.y) - 510) * sc);
  }
}

// Decode lane's 8 signed weights (s - 510) using hoisted 2-word extraction + 32-bit SWAR (for multi-row RP>1 prefill & draft verify).
template <uint K2>
inline void k3_pmul1x_decode_fast(const device uint* tile, PmulLane<K2> pl, uint lane, thread float (&w)[8]) {
  (void)lane;
  const uint w0 = tile[pl.a];
  const uint bits32 = (K2 == 3u) ? ((w0 << pl.b0) | (tile[pl.a1] >> pl.rs))
                                 : (pl.b0 ? ((w0 << 16u) | (tile[pl.a1] >> 16u)) : w0);
  for (uint q = 0u; q < 4u; ++q) {
    const uint st = (K2 == 4u && q == 3u) ? (bits32 & 0xFFFFFu) : ((bits32 << (K2 * q)) >> 12u);
    const uint m1 = st * PMUL1X_1;
    const uint m2 = st * PMUL1X_2;
    const uint a1 = (m1 & 0x00FF00FFu) + ((m1 >> 8u) & 0x00FF00FFu);
    const uint a2 = (m2 & 0x00FF00FFu) + ((m2 >> 8u) & 0x00FF00FFu);
    const ushort2 u = (K2 == 4u) ? as_type<ushort2>(a1 + rotate(a2, 16u)) : (as_type<ushort2>(a1) + as_type<ushort2>(a2).yx);
    w[2u * q] = float(int(u.x) - 510);
    w[2u * q + 1u] = float(int(u.y) - 510);
  }
}

// Pre-rotate bf16 X [rows, B*128] with layer signs_in and unnormalized FWHT128 into f32 X_rot [rows, B*128].
// Also records x_sum[b] = (-510 * 128^2) * z[0] for row 0 so decode inner loops skip -510*xsum completely!
// Grid: (B, rows, 1), threadgroup: (32, 1, 1).
kernel void k3_exlr8_pre_rot(device const bfloat* X [[buffer(0)]], device const char* signs_in [[buffer(1)]],
                             device float* X_rot [[buffer(2)]], device float* x_sum [[buffer(3)]],
                             constant uint2& dims [[buffer(4)]],
                             uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x, row = tg.y, H = dims.x, stride = dims.y;
  const uint base = b * 128u;
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    v[q] = float(X[ulong(row) * stride + c]) * float(signs_in[c]);
  }
  if (row < 16u && lane == 0u) x_sum[row * (H / 128u) + b] = (-510.0f * 16384.0f) * v[0];
  k3_fwht128(v, lane);
  for (uint q = 0u; q < 4u; ++q) {
    X_rot[ulong(row) * H + base + lane + 32u * q] = v[q];
  }
}

// Pre-rotate bf16 X [rows, B*128] with layer signs_in and unnormalized FWHT128 into per-block int16 + float scale!
// Row layout in existing 4*H-byte buffer (2*H shorts/row): shorts [0..H) + float scales [0..B) at short offset H!
kernel void k3_exlr8_pre_rot_h(device const bfloat* X [[buffer(0)]], device const char* signs_in [[buffer(1)]],
                               device short* X_rot_i16 [[buffer(2)]], device float* x_sum [[buffer(3)]],
                               constant uint2& dims [[buffer(4)]],
                               uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x, row = tg.y, H = dims.x, stride = dims.y;
  const uint base = b * 128u;
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    v[q] = float(X[ulong(row) * stride + c]) * float(signs_in[c]);
  }
  if (row < 16u && lane == 0u) x_sum[row * (H / 128u) + b] = (-510.0f * 16384.0f) * v[0];
  k3_fwht128(v, lane);
  const float amax = simd_max(max(max(abs(v[0]), abs(v[1])), max(abs(v[2]), abs(v[3]))));
  const float inv_s = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
  device short* row_base = X_rot_i16 + ulong(row) * (2u * H);
  for (uint q = 0u; q < 4u; ++q) {
    row_base[base + lane + 32u * q] = short(rint(v[q] * inv_s));
  }
  if (lane == 0u) reinterpret_cast<device float*>(row_base + H)[b] = amax * (1.0f / 32767.0f);
}

struct Exlr8RoutedArgs {
  uint H;              // 3584 (28 blocks)
  uint I_total;        // 3072 (24 halves)
  uint owned_halves;   // 16 on Mac A, 8 on Mac B
  uint half_offset;    // 0 on Mac A, 16 on Mac B
  uint topk;           // 16
  uint rows;           // batch rows
  float beta;          // 4.0
  float lin;           // 25.0
};

// Fast decode (rows==1) routed K=1.5 Gate+Up Pass 1:
// 128 threads/TG (4 sgs x 2ct), direct L1 reads + extract_bits + native int16 imad, ZERO TG mem/barriers!
kernel void k3_exlr8_routed_gu_r1_part(device const short* X_rot [[buffer(0)]], device const uint* gate_trellis [[buffer(1)]],
                                       device const uint* up_trellis [[buffer(2)]], device const half* gate_su [[buffer(3)]],
                                       device const half* up_su [[buffer(4)]], device const uint* slots [[buffer(5)]],
                                       device const uint* nslots [[buffer(6)]], device float* part [[buffer(7)]],
                                       constant Exlr8RoutedArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint ksplit = (a.owned_halves <= 8u) ? 4u : 2u;
  const uint lh = tg.x;
  const uint slot = tg.y;
  const uint z = tg.z;
  const uint which = z / ksplit;    // 0=gate, 1=up
  const uint ks = z - which * ksplit;
  const uint e = slots[3u * slot];
  const uint B = a.H / 128u;
  constexpr uint NW = 12u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<3u> pl = PmulLane<3u>::make(lane);
  const ulong half_words = ulong(B) * 64u * NW;
  const ulong eh_off = ulong(e * a.owned_halves + lh) * half_words;
  const device uint* tbase = (which == 0u ? gate_trellis : up_trellis) + eh_off;
  const device half* tsu = (which == 0u ? gate_su : up_su) + ulong(e) * B;
  const device float* xsc = reinterpret_cast<const device float*>(X_rot + a.H);

  float2 tv0 = float2(0.0f), tv1 = float2(0.0f);
  for (uint ib = ks; ib < B; ib += ksplit) {
    int2 p0 = int2(0), p1 = int2(0);
    const device short* xblk = X_rot + ib * 128u + r0;
    const ulong b_off = ulong(ib) * 64u * NW;
    for (uint k8 = 0u; k8 < 8u; ++k8) {
      const device short* xp = xblk + 16u * k8;
      const short2 lo = *reinterpret_cast<const device short2*>(xp);
      const short2 hi = *reinterpret_cast<const device short2*>(xp + 8);
      const device uint* t0 = tbase + b_off + ulong(k8 * 8u + sg) * NW;
      const device uint* t1 = t0 + 4u * NW;
      k3_pmul1x_acc1_i16_direct<3u>(t0, pl, lo, hi, p0);
      k3_pmul1x_acc1_i16_direct<3u>(t1, pl, lo, hi, p1);
    }
    const float sc = float(tsu[ib]) * xsc[ib];
    tv0 = fma(sc, float2(p0), tv0);
    tv1 = fma(sc, float2(p1), tv1);
  }
  tv0 += simd_shuffle_xor(tv0, ushort(1));
  tv0 += simd_shuffle_xor(tv0, ushort(2));
  tv1 += simd_shuffle_xor(tv1, ushort(1));
  tv1 += simd_shuffle_xor(tv1, ushort(2));
  if ((lane & 3u) == 0u) {
    const ulong base = (ulong(slot * a.owned_halves + lh) * (2u * ksplit) + z) * 128u;
    part[base + 16u * sg + c0] = tv0.x;
    part[base + 16u * sg + c0 + 8u] = tv0.y;
    part[base + 16u * (sg + 4u) + c0] = tv1.x;
    part[base + 16u * (sg + 4u) + c0 + 8u] = tv1.y;
  }
}

// Fast decode (rows==1) routed K=1.5 Gate+Up Pass 2 (epilogue: sum partials + FWHT + Hadamard bias + SiTU + FWHT + int16 quant):
// Grid: (owned_halves, max_slots, 1), threadgroup: (32, 1, 1).
kernel void k3_exlr8_routed_gu_r1_epi(device const float* part [[buffer(0)]], device const half* gate_su [[buffer(1)]],
                                      device const half* up_su [[buffer(2)]], device const half* gate_svh [[buffer(3)]],
                                      device const half* up_svh [[buffer(4)]], device const half* down_suh [[buffer(5)]],
                                      device const uint* slots [[buffer(6)]], device const uint* nslots [[buffer(7)]],
                                      device const float* x_sum [[buffer(8)]], device float* act_rot [[buffer(9)]],
                                      device float* act_sum [[buffer(10)]], constant Exlr8RoutedArgs& a [[buffer(11)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint ksplit = (a.owned_halves <= 8u) ? 4u : 2u;
  const uint lh = tg.x;
  const uint slot = tg.y;
  const uint gh = a.half_offset + lh;
  const uint e = slots[3u * slot];
  const uint first = slots[3u * slot + 1u];
  const uint B = a.H / 128u;
  const ulong pbase = ulong(slot * a.owned_halves + lh) * (2u * ksplit * 128u);
  float vg[4], vu[4], va[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    float sg_s = 0.0f, su_s = 0.0f;
    for (uint ks = 0u; ks < ksplit; ++ks) {
      sg_s += part[pbase + ks * 128u + c];
      su_s += part[pbase + (ksplit + ks) * 128u + c];
    }
    vg[q] = sg_s;
    vu[q] = su_s;
  }
  const float xsb = lane < B ? x_sum[lane] : 0.0f;
  const float cg = simd_sum(lane < B ? float(gate_su[ulong(e) * B + lane]) * xsb : 0.0f);
  const float cu = simd_sum(lane < B ? float(up_su[ulong(e) * B + lane]) * xsb : 0.0f);
  k3_fwht128(vg, lane);
  k3_fwht128(vu, lane);
  if (lane == 0u) {
    vg[0] += cg;
    vu[0] += cu;
  }
  const ulong chan_base = ulong(e) * a.I_total + ulong(gh) * 128u;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
    const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
    va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
  }
  if (lane == 0u) act_sum[ulong(first) * a.owned_halves + lh] = (-510.0f * 16384.0f) * va[0];
  k3_fwht128(va, lane);
  const float amax = simd_max(max(max(abs(va[0]), abs(va[1])), max(abs(va[2]), abs(va[3]))));
  const float inv_s = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
  const uint row_el = a.owned_halves * 128u;
  device short* arow = reinterpret_cast<device short*>(act_rot) + ulong(first) * (2u * row_el);
  for (uint q = 0u; q < 4u; ++q) arow[lh * 128u + lane + 32u * q] = short(rint(va[q] * inv_s));
  if (lane == 0u) reinterpret_cast<device float*>(arow + row_el)[lh] = amax * (1.0f / 32767.0f);
}

// Multi-row (prefill) routed K=1.5 Gate+Up using Metal 4 mpp::tensor_ops::matmul2d (Apple M5 Neural Accelerators, 128 threads/TG).
template <int RP>
kernel void k3_exlr8_routed_gu_many(device const float* X_rot [[buffer(0)]], device const uint* gate_trellis [[buffer(1)]],
                                    device const uint* up_trellis [[buffer(2)]], device const half* gate_su [[buffer(3)]],
                                    device const half* gate_svh [[buffer(4)]], device const half* up_su [[buffer(5)]],
                                    device const half* up_svh [[buffer(6)]], device const half* down_suh [[buffer(7)]],
                                    device const uint* slots [[buffer(8)]], device const uint* nslots [[buffer(9)]],
                                    device const uint* pairs [[buffer(10)]], device float* act_rot [[buffer(11)]],
                                    constant Exlr8RoutedArgs& a [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint lh = tg.x;
  const uint gh = a.half_offset + lh;
  const uint e = slots[3u * tg.y];
  const uint first = slots[3u * tg.y + 1u];
  const uint count = slots[3u * tg.y + 2u];
  const uint B = a.H / 128u;
  constexpr uint NW = 12u;
  const ulong half_words = ulong(B) * 64u * NW;
  const ulong eh_off = ulong(e * a.owned_halves + lh) * half_words;
  const device uint* gbase = gate_trellis + eh_off;
  const device uint* ubase = up_trellis + eh_off;
  const device half* gsu = gate_su + ulong(e) * B;
  const device half* usu = up_su + ulong(e) * B;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<3u> pl = PmulLane<3u>::make(lane);

#if __METAL_VERSION__ >= 400
  threadgroup union {
    struct {
      bfloat xs[RP * 64];
      bfloat ws[128 * K3_WS_LD];
    } in;
    struct {
      float zg[16 * 128];
      float zu[16 * 128];
    } out;
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws = smem.in.ws;
  threadgroup float* zg = smem.out.zg;
  threadgroup float* zu = smem.out.zu;

  constexpr auto desc = matmul2d_descriptor(
      RP, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  K3TgBF ta(xs, dextents<int32_t, 2>(64, RP));
  K3TgBF tb(ws, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, int(K3_WS_LD)}));

  for (uint p0 = 0u; p0 < count; p0 += uint(RP)) {
    const uint rn = min(uint(RP), count - p0);
    uint rows_idx[RP];
    for (int r = 0; r < RP; ++r) {
      rows_idx[r] = uint(r) < rn ? (pairs[first + p0 + uint(r)] / a.topk) : 0u;
    }

    auto acc_g = op.template get_destination_cooperative_tensor<K3TgBF, K3TgBF, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<K3TgBF, K3TgBF, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
      if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc_u.get_capacity(); ++i) {
      if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
    }

    for (uint ib = 0u; ib < B; ++ib) {
      const float sg_b = float(gsu[ib]);
      const float su_b = float(usu[ib]);
      for (uint half_k = 0u; half_k < 2u; ++half_k) {
        const uint k_base = ib * 128u + half_k * 64u;
        for (uint i = tid; i < uint(RP) * 64u; i += 128u) {
          const uint rr = i >> 6;
          xs[i] = rr < rn ? bfloat(X_rot[ulong(rows_idx[rr]) * a.H + k_base + (i & 63u)]) : bfloat(0.0f);
        }
        // Decode gate [128, 64]: 4 sgs x 2 cols-tiles (32 cols/sg) x 4 k-tiles (64 K)
        #pragma unroll
        for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
          const uint k8 = half_k * 4u + k_sub;
          const ulong row_t = ulong((ib * 8u + k8) * 8u) * NW;
          k3_pmul1x_decode_bf16_t64<3u>(gbase + row_t + ulong(2u * sg) * NW, pl, r0, c0, k_sub * 16u, sg * 32u, sg_b, ws);
          k3_pmul1x_decode_bf16_t64<3u>(gbase + row_t + ulong(2u * sg + 1u) * NW, pl, r0, c0, k_sub * 16u, sg * 32u + 16u, sg_b, ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(ta, tb, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Decode up [128, 64] into same ws (xs stays valid!)
        #pragma unroll
        for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
          const uint k8 = half_k * 4u + k_sub;
          const ulong row_t = ulong((ib * 8u + k8) * 8u) * NW;
          k3_pmul1x_decode_bf16_t64<3u>(ubase + row_t + ulong(2u * sg) * NW, pl, r0, c0, k_sub * 16u, sg * 32u, su_b, ws);
          k3_pmul1x_decode_bf16_t64<3u>(ubase + row_t + ulong(2u * sg + 1u) * NW, pl, r0, c0, k_sub * 16u, sg * 32u + 16u, su_b, ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(ta, tb, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    const ulong chan_base = ulong(e) * a.I_total + ulong(gh) * 128u;
    for (uint r_off = 0u; r_off < rn; r_off += 16u) {
      const uint r_end = min(16u, rn - r_off);
      #pragma unroll
      for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
          auto at = acc_g.get_multidimensional_index(i);
          const uint col = uint(at[0]), row = uint(at[1]);
          if (row >= r_off && row < r_off + 16u) zg[(row - r_off) * 128u + col] = acc_g[i];
        }
      }
      #pragma unroll
      for (uint16_t i = 0; i < acc_u.get_capacity(); ++i) {
        if (acc_u.is_valid_element(i)) {
          auto at = acc_u.get_multidimensional_index(i);
          const uint col = uint(at[0]), row = uint(at[1]);
          if (row >= r_off && row < r_off + 16u) zu[(row - r_off) * 128u + col] = acc_u[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = sg; r < r_end; r += 4u) {
        float vg[4], vu[4], va[4];
        for (uint q = 0u; q < 4u; ++q) {
          vg[q] = zg[r * 128u + lane + 32u * q];
          vu[q] = zu[r * 128u + lane + 32u * q];
        }
        k3_fwht128(vg, lane);
        k3_fwht128(vu, lane);
        for (uint q = 0u; q < 4u; ++q) {
          const uint c = lane + 32u * q;
          const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
          const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
          va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
        }
        k3_fwht128(va, lane);
        device float* dst = act_rot + ulong(first + p0 + r_off + r) * (a.owned_halves * 128u) + lh * 128u;
        for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = va[q];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#else
  constexpr int MR = RP / 8;
  threadgroup union {
    struct {
      bfloat xs[RP * 128];
      bfloat ws[8 * 256];
    } in;
    struct {
      float zg[RP * 128];
      float zu[RP * 128];
    } out;
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws_sg = smem.in.ws + sg * 256u;
  threadgroup float* zg = smem.out.zg;
  threadgroup float* zu = smem.out.zu;

  for (uint p0 = 0u; p0 < count; p0 += uint(RP)) {
    const uint rn = min(uint(RP), count - p0);
    uint rows_idx[RP];
    for (int r = 0; r < RP; ++r) {
      rows_idx[r] = uint(r) < rn ? (pairs[first + p0 + uint(r)] / a.topk) : 0u;
    }

    simdgroup_float8x8 tot_g[MR][2], tot_u[MR][2];
    for (int m = 0; m < MR; ++m) {
      tot_g[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      tot_g[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      tot_u[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      tot_u[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint ib = 0u; ib < B; ++ib) {
      for (uint i = tid; i < uint(RP) * 128u; i += 256u) {
        const uint rr = i >> 7;
        xs[i] = rr < rn ? bfloat(X_rot[ulong(rows_idx[rr]) * a.H + ib * 128u + (i & 127u)]) : bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float sg_b = float(gsu[ib]);
      const float su_b = float(usu[ib]);
      for (uint k8 = 0u; k8 < 8u; ++k8) {
        const ulong t_off = ulong((ib * 8u + k8) * 8u + sg) * NW;
        simdgroup_bfloat8x8 ma0[MR], ma1[MR], mb0, mb1;
        for (int m = 0; m < MR; ++m) {
          simdgroup_load(ma0[m], xs + uint(m * 8) * 128u + 16u * k8 + 0u, 128u);
          simdgroup_load(ma1[m], xs + uint(m * 8) * 128u + 16u * k8 + 8u, 128u);
        }
        k3_pmul1x_decode_bf16_tile<3u>(gbase + t_off, pl, r0, c0, sg_b, ws_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(mb0, ws_sg + 0u, 16u);
        simdgroup_load(mb1, ws_sg + 8u, 16u);
        for (int m = 0; m < MR; ++m) {
          simdgroup_multiply_accumulate(tot_g[m][0], ma0[m], mb0, tot_g[m][0]);
          simdgroup_multiply_accumulate(tot_g[m][1], ma0[m], mb1, tot_g[m][1]);
        }
        simdgroup_load(mb0, ws_sg + 8u * 16u + 0u, 16u);
        simdgroup_load(mb1, ws_sg + 8u * 16u + 8u, 16u);
        for (int m = 0; m < MR; ++m) {
          simdgroup_multiply_accumulate(tot_g[m][0], ma1[m], mb0, tot_g[m][0]);
          simdgroup_multiply_accumulate(tot_g[m][1], ma1[m], mb1, tot_g[m][1]);
        }

        k3_pmul1x_decode_bf16_tile<3u>(ubase + t_off, pl, r0, c0, su_b, ws_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(mb0, ws_sg + 0u, 16u);
        simdgroup_load(mb1, ws_sg + 8u, 16u);
        for (int m = 0; m < MR; ++m) {
          simdgroup_multiply_accumulate(tot_u[m][0], ma0[m], mb0, tot_u[m][0]);
          simdgroup_multiply_accumulate(tot_u[m][1], ma0[m], mb1, tot_u[m][1]);
        }
        simdgroup_load(mb0, ws_sg + 8u * 16u + 0u, 16u);
        simdgroup_load(mb1, ws_sg + 8u * 16u + 8u, 16u);
        for (int m = 0; m < MR; ++m) {
          simdgroup_multiply_accumulate(tot_u[m][0], ma1[m], mb0, tot_u[m][0]);
          simdgroup_multiply_accumulate(tot_u[m][1], ma1[m], mb1, tot_u[m][1]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int m = 0; m < MR; ++m) {
      simdgroup_store(tot_g[m][0], zg + uint(m * 8) * 128u + 16u * sg + 0u, 128u);
      simdgroup_store(tot_g[m][1], zg + uint(m * 8) * 128u + 16u * sg + 8u, 128u);
      simdgroup_store(tot_u[m][0], zu + uint(m * 8) * 128u + 16u * sg + 0u, 128u);
      simdgroup_store(tot_u[m][1], zu + uint(m * 8) * 128u + 16u * sg + 8u, 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong chan_base = ulong(e) * a.I_total + ulong(gh) * 128u;
    for (uint r = sg; r < rn; r += 8u) {
      float vg[4], vu[4], va[4];
      for (uint q = 0u; q < 4u; ++q) {
        vg[q] = zg[r * 128u + lane + 32u * q];
        vu[q] = zu[r * 128u + lane + 32u * q];
      }
      k3_fwht128(vg, lane);
      k3_fwht128(vu, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const uint c = lane + 32u * q;
        const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
        const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
        va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
      }
      k3_fwht128(va, lane);
      device float* dst = act_rot + ulong(first + p0 + r) * (a.owned_halves * 128u) + lh * 128u;
      for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = va[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
}

// Fast decode (rows==1) routed K=1.5 Down projection: 128 threads/TG (4 sgs x 2ct), direct L1 reads + extract_bits + native int16 imad!
kernel void k3_exlr8_routed_down_r1(device const short* act_rot [[buffer(0)]], device const uint* down_trellis [[buffer(1)]],
                                    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                                    device float* z_out [[buffer(4)]], constant Exlr8RoutedArgs& a [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint ob = tg.x;
  const uint e = slots[3u * tg.y];
  const uint first = slots[3u * tg.y + 1u];
  const uint B = a.H / 128u;
  constexpr uint NW = 12u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<3u> pl = PmulLane<3u>::make(lane);

  const uint row_el = a.owned_halves * 128u;
  const device short* arow = act_rot + ulong(first) * (2u * row_el);
  const device float* asc = reinterpret_cast<const device float*>(arow + row_el);
  float2 tv0 = float2(0.0f), tv1 = float2(0.0f);
  for (uint lh = 0u; lh < a.owned_halves; ++lh) {
    int2 p0 = int2(0), p1 = int2(0);
    const device short* ablk = arow + lh * 128u + r0;
    const device uint* blk = down_trellis + (ulong(e * a.owned_halves + lh) * B + ob) * 64u * NW;
    for (uint r8 = 0u; r8 < 8u; ++r8) {
      const device short* xp = ablk + 16u * r8;
      const short2 lo = *reinterpret_cast<const device short2*>(xp);
      const short2 hi = *reinterpret_cast<const device short2*>(xp + 8);
      const device uint* t0 = blk + ulong(r8 * 8u + sg) * NW;
      const device uint* t1 = t0 + 4u * NW;
      k3_pmul1x_acc1_i16_direct<3u>(t0, pl, lo, hi, p0);
      k3_pmul1x_acc1_i16_direct<3u>(t1, pl, lo, hi, p1);
    }
    const float sc = asc[lh];
    tv0 = fma(sc, float2(p0), tv0);
    tv1 = fma(sc, float2(p1), tv1);
  }
  tv0 += simd_shuffle_xor(tv0, ushort(1));
  tv0 += simd_shuffle_xor(tv0, ushort(2));
  tv1 += simd_shuffle_xor(tv1, ushort(1));
  tv1 += simd_shuffle_xor(tv1, ushort(2));
  if ((lane & 3u) == 0u) {
    device float* dst = z_out + ulong(first) * a.H + ob * 128u;
    dst[16u * sg + c0] = tv0.x;
    dst[16u * sg + c0 + 8u] = tv0.y;
    dst[16u * (sg + 4u) + c0] = tv1.x;
    dst[16u * (sg + 4u) + c0 + 8u] = tv1.y;
  }
}

// Multi-row (prefill) routed K=1.5 Down projection using Metal 4 mpp::tensor_ops::matmul2d (Apple M5 Neural Accelerators, 128 threads/TG).
template <int RP>
kernel void k3_exlr8_routed_down_many(device const float* act_rot [[buffer(0)]], device const uint* down_trellis [[buffer(1)]],
                                      device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                                      device float* z_out [[buffer(4)]], constant Exlr8RoutedArgs& a [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint ob = tg.x;
  const uint e = slots[3u * tg.y];
  const uint first = slots[3u * tg.y + 1u];
  const uint count = slots[3u * tg.y + 2u];
  const uint B = a.H / 128u;
  constexpr uint NW = 12u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<3u> pl = PmulLane<3u>::make(lane);

#if __METAL_VERSION__ >= 400
  threadgroup union {
    struct {
      bfloat xs[RP * 64];
      bfloat ws[128 * K3_WS_LD];
    } in;
    float zs[16 * 128];
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws = smem.in.ws;
  threadgroup float* zs = smem.zs;

  constexpr auto desc = matmul2d_descriptor(
      RP, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  K3TgBF ta(xs, dextents<int32_t, 2>(64, RP));
  K3TgBF tb(ws, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, int(K3_WS_LD)}));

  for (uint p0 = 0u; p0 < count; p0 += uint(RP)) {
    const uint rn = min(uint(RP), count - p0);
    auto acc = op.template get_destination_cooperative_tensor<K3TgBF, K3TgBF, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint lh = 0u; lh < a.owned_halves; ++lh) {
      const ulong blk_off = (ulong(e * a.owned_halves + lh) * B + ob) * 64u * NW;
      const device uint* blk = down_trellis + blk_off;
      for (uint half_k = 0u; half_k < 2u; ++half_k) {
        const uint k_base = lh * 128u + half_k * 64u;
        for (uint i = tid; i < uint(RP) * 64u; i += 128u) {
          const uint rr = i >> 6;
          xs[i] = rr < rn ? bfloat(act_rot[ulong(first + p0 + rr) * (a.owned_halves * 128u) + k_base + (i & 63u)]) : bfloat(0.0f);
        }
        #pragma unroll
        for (uint r_sub = 0u; r_sub < 4u; ++r_sub) {
          const uint r8 = half_k * 4u + r_sub;
          const ulong row_t = ulong(r8 * 8u) * NW;
          k3_pmul1x_decode_bf16_t64<3u>(blk + row_t + ulong(2u * sg) * NW, pl, r0, c0, r_sub * 16u, sg * 32u, 1.0f, ws);
          k3_pmul1x_decode_bf16_t64<3u>(blk + row_t + ulong(2u * sg + 1u) * NW, pl, r0, c0, r_sub * 16u, sg * 32u + 16u, 1.0f, ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(ta, tb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    for (uint r_off = 0u; r_off < rn; r_off += 16u) {
      const uint r_end = min(16u, rn - r_off);
      #pragma unroll
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto at = acc.get_multidimensional_index(i);
          const uint col = uint(at[0]), row = uint(at[1]);
          if (row >= r_off && row < r_off + 16u) zs[(row - r_off) * 128u + col] = acc[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = sg; r < r_end; r += 4u) {
        device float* dst = z_out + ulong(first + p0 + r_off + r) * a.H + ob * 128u;
        for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = zs[r * 128u + lane + 32u * q];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#else
  constexpr int MR = RP / 8;
  threadgroup union {
    struct {
      bfloat xs[RP * 128];
      bfloat ws[8 * 256];
    } in;
    float zs[RP * 128];
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws_sg = smem.in.ws + sg * 256u;
  threadgroup float* zs = smem.zs;

  for (uint p0 = 0u; p0 < count; p0 += uint(RP)) {
    const uint rn = min(uint(RP), count - p0);
    simdgroup_float8x8 tot[MR][2];
    for (int m = 0; m < MR; ++m) {
      tot[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      tot[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint lh = 0u; lh < a.owned_halves; ++lh) {
      for (uint i = tid; i < uint(RP) * 128u; i += 256u) {
        const uint rr = i >> 7;
        xs[i] = rr < rn ? bfloat(act_rot[ulong(first + p0 + rr) * (a.owned_halves * 128u) + lh * 128u + (i & 127u)]) : bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const ulong blk_off = (ulong(e * a.owned_halves + lh) * B + ob) * 64u * NW;
      const device uint* blk = down_trellis + blk_off;
      for (uint r8 = 0u; r8 < 8u; ++r8) {
        k3_pmul1x_decode_bf16_tile<3u>(blk + ulong(r8 * 8u + sg) * NW, pl, r0, c0, 1.0f, ws_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_bfloat8x8 ma0, ma1, mb0, mb1;
        simdgroup_load(mb0, ws_sg + 0u, 16u);
        simdgroup_load(mb1, ws_sg + 8u, 16u);
        for (int m = 0; m < MR; ++m) {
          simdgroup_load(ma0, xs + uint(m * 8) * 128u + 16u * r8 + 0u, 128u);
          simdgroup_multiply_accumulate(tot[m][0], ma0, mb0, tot[m][0]);
          simdgroup_multiply_accumulate(tot[m][1], ma0, mb1, tot[m][1]);
        }
        simdgroup_load(mb0, ws_sg + 8u * 16u + 0u, 16u);
        simdgroup_load(mb1, ws_sg + 8u * 16u + 8u, 16u);
        for (int m = 0; m < MR; ++m) {
          simdgroup_load(ma1, xs + uint(m * 8) * 128u + 16u * r8 + 8u, 128u);
          simdgroup_multiply_accumulate(tot[m][0], ma1, mb0, tot[m][0]);
          simdgroup_multiply_accumulate(tot[m][1], ma1, mb1, tot[m][1]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int m = 0; m < MR; ++m) {
      simdgroup_store(tot[m][0], zs + uint(m * 8) * 128u + 16u * sg + 0u, 128u);
      simdgroup_store(tot[m][1], zs + uint(m * 8) * 128u + 16u * sg + 8u, 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < rn; r += 8u) {
      device float* dst = z_out + ulong(first + p0 + r) * a.H + ob * 128u;
      for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = zs[r * 128u + lane + 32u * q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
}

// Combine routed experts for output block ob & row: sum_k (tw * sv_block) * z_out, one FWHT128, Hadamard bias (r1), signs_out * C_MUL1 / 128.
// dims.w == 0 for multi-row (no Hadamard bias); dims.w == owned_halves for r1!
// Grid: (B=28, rows, 1), threadgroup: (32, 1, 1).
template <typename OutT>
kernel void k3_exlr8_routed_combine(device const float* z_out [[buffer(0)]], device const uint* where [[buffer(1)]],
                                    device const uint* tids [[buffer(2)]], device const float* tw [[buffer(3)]],
                                    device const half* down_sv [[buffer(4)]], device const char* signs_out [[buffer(5)]],
                                    device const float* act_sum [[buffer(6)]], device OutT* y [[buffer(7)]],
                                    constant uint4& dims [[buffer(8)]],
                                    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint ob = tg.x, row = tg.y;
  const uint H = dims.x, B = H / 128u, topk = dims.y, y_stride = dims.z;
  const uint owned_halves = dims.w;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ctot = 0.0f;
  for (uint k = 0u; k < topk; ++k) {
    const uint p = where[row * topk + k];
    if (p == EXLR8_NOWHERE) continue;
    const uint e = tids[row * topk + k];
    const float sc = tw[row * topk + k] * float(down_sv[ulong(e) * B + ob]);
    const device float* zp = z_out + ulong(p) * H + ob * 128u;
    for (uint q = 0u; q < 4u; ++q) v[q] = fma(sc, zp[lane + 32u * q], v[q]);
    if (owned_halves > 0u) {
      const float as_p = simd_sum(lane < owned_halves ? act_sum[ulong(p) * owned_halves + lane] : 0.0f);
      ctot = fma(sc, as_p, ctot);
    }
  }
  k3_fwht128(v, lane);
  if (owned_halves > 0u && lane == 0u) v[0] += ctot;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = ob * 128u + lane + 32u * q;
    y[ulong(row) * y_stride + c] = OutT(v[q] * float(signs_out[c]) * C_MUL1_OVER_128);
  }
}

struct Exlr8SharedArgs {
  uint H;         // 7168 (56 blocks)
  uint I;         // 6144 (48 halves)
  uint rows;      // batch rows
  uint y_stride;  // output row stride (7168 or combined)
  float beta;     // 4.0
  float lin;      // 25.0
};

// Fast decode (rows==1) Shared K=2.0 Gate+Up Pass 1:
// 128 threads/TG (4 sgs x 2ct) + coalesced uint4 TG staging (256 uint4s = 4KB/ib) + native int16 imad!
kernel void k3_exlr8_shared_gu_r1_part(device const short* X_rot [[buffer(0)]], device const uint* gate_trellis [[buffer(1)]],
                                       device const uint* up_trellis [[buffer(2)]], device const half* gate_su [[buffer(3)]],
                                       device const half* up_su [[buffer(4)]], device float* part [[buffer(5)]],
                                       constant Exlr8SharedArgs& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint ks = tg.y;      // 0..7
  const uint which = tg.z;   // 0=gate, 1=up
  const uint B = a.H / 128u;
  constexpr uint NW = 16u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<4u> pl = PmulLane<4u>::make(lane);
  const device uint4* tbase4 = reinterpret_cast<const device uint4*>(which == 0u ? gate_trellis : up_trellis) + ulong(h) * (ulong(B) * 256u);
  const device half* tsu = which == 0u ? gate_su : up_su;
  const device float* xsc = reinterpret_cast<const device float*>(X_rot + a.H);

  threadgroup uint4 tg_u4[256];
  threadgroup const uint* tg_u = reinterpret_cast<threadgroup const uint*>(tg_u4);

  float2 tv0 = float2(0.0f), tv1 = float2(0.0f);
  for (uint ib = ks; ib < B; ib += 8u) {
    tg_u4[tid] = tbase4[ulong(ib) * 256u + tid];
    tg_u4[128u + tid] = tbase4[ulong(ib) * 256u + 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int2 p0 = int2(0), p1 = int2(0);
    const device short* xblk = X_rot + ib * 128u + r0;
    for (uint k8 = 0u; k8 < 8u; ++k8) {
      const device short* xp = xblk + 16u * k8;
      const short2 lo = *reinterpret_cast<const device short2*>(xp);
      const short2 hi = *reinterpret_cast<const device short2*>(xp + 8);
      const threadgroup uint* t0 = tg_u + (k8 * 8u + sg) * NW;
      const threadgroup uint* t1 = tg_u + (k8 * 8u + sg + 4u) * NW;
      k3_pmul1x_acc1_i16_words<4u>(t0[pl.a], pl.b0 ? t0[pl.a1] : 0u, pl, lo, hi, p0);
      k3_pmul1x_acc1_i16_words<4u>(t1[pl.a], pl.b0 ? t1[pl.a1] : 0u, pl, lo, hi, p1);
    }
    const float sc = float(tsu[ib]) * xsc[ib];
    tv0 = fma(sc, float2(p0), tv0);
    tv1 = fma(sc, float2(p1), tv1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  tv0 += simd_shuffle_xor(tv0, ushort(1));
  tv0 += simd_shuffle_xor(tv0, ushort(2));
  tv1 += simd_shuffle_xor(tv1, ushort(1));
  tv1 += simd_shuffle_xor(tv1, ushort(2));
  if ((lane & 3u) == 0u) {
    const ulong base = (ulong(h) * 16u + which * 8u + ks) * 128u;
    part[base + 16u * sg + c0] = tv0.x;
    part[base + 16u * sg + c0 + 8u] = tv0.y;
    part[base + 16u * (sg + 4u) + c0] = tv1.x;
    part[base + 16u * (sg + 4u) + c0 + 8u] = tv1.y;
  }
}

// Fast decode (rows==1) Shared K=2.0 Gate+Up Pass 2 (epilogue + Hadamard bias + int16 quant):
// Grid: (I/128 = 48, 1, 1), threadgroup: (32, 1, 1).
kernel void k3_exlr8_shared_gu_r1_epi(device const float* part [[buffer(0)]], device const half* gate_su [[buffer(1)]],
                                      device const half* up_su [[buffer(2)]], device const half* gate_svh [[buffer(3)]],
                                      device const half* up_svh [[buffer(4)]], device const half* down_suh [[buffer(5)]],
                                      device const float* x_sum [[buffer(6)]], device float* act_rot [[buffer(7)]],
                                      device float* sh_act_sum [[buffer(8)]], constant Exlr8SharedArgs& a [[buffer(9)]],
                                      uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint B = a.H / 128u;
  const ulong pbase = ulong(h) * (16u * 128u);
  float vg[4], vu[4], va[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    float sg_s = 0.0f, su_s = 0.0f;
    for (uint ks = 0u; ks < 8u; ++ks) {
      sg_s += part[pbase + ks * 128u + c];
      su_s += part[pbase + (8u + ks) * 128u + c];
    }
    vg[q] = sg_s;
    vu[q] = su_s;
  }
  float sg_c = 0.0f, su_c = 0.0f;
  for (uint ib = lane; ib < B; ib += 32u) {
    const float xsb = x_sum[ib];
    sg_c = fma(float(gate_su[ib]), xsb, sg_c);
    su_c = fma(float(up_su[ib]), xsb, su_c);
  }
  const float cg = simd_sum(sg_c), cu = simd_sum(su_c);
  k3_fwht128(vg, lane);
  k3_fwht128(vu, lane);
  if (lane == 0u) {
    vg[0] += cg;
    vu[0] += cu;
  }
  const uint chan_base = h * 128u;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
    const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
    va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
  }
  if (lane == 0u) sh_act_sum[h] = (-510.0f * 16384.0f) * va[0];
  k3_fwht128(va, lane);
  const float amax = simd_max(max(max(abs(va[0]), abs(va[1])), max(abs(va[2]), abs(va[3]))));
  const float inv_s = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
  device short* arow = reinterpret_cast<device short*>(act_rot);
  for (uint q = 0u; q < 4u; ++q) arow[h * 128u + lane + 32u * q] = short(rint(va[q] * inv_s));
  if (lane == 0u) reinterpret_cast<device float*>(arow + a.I)[h] = amax * (1.0f / 32767.0f);
}

// Multi-row (prefill) Shared K=2.0 Gate+Up using Metal 4 mpp::tensor_ops::matmul2d (Apple M5 Neural Accelerators, 128 threads/TG).
template <int RP>
kernel void k3_exlr8_shared_gu_many(device const float* X_rot [[buffer(0)]], device const uint* gate_trellis [[buffer(1)]],
                                    device const uint* up_trellis [[buffer(2)]], device const half* gate_su [[buffer(3)]],
                                    device const half* gate_svh [[buffer(4)]], device const half* up_su [[buffer(5)]],
                                    device const half* up_svh [[buffer(6)]], device const half* down_suh [[buffer(7)]],
                                    device float* act_rot [[buffer(8)]], constant Exlr8SharedArgs& a [[buffer(9)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint r_base = tg.y * uint(RP);
  if (r_base >= a.rows) return;
  const uint rn = min(uint(RP), a.rows - r_base);
  const uint B = a.H / 128u;
  constexpr uint NW = 16u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<4u> pl = PmulLane<4u>::make(lane);
  const ulong half_words = ulong(B) * 64u * NW;
  const device uint* gbase = gate_trellis + ulong(h) * half_words;
  const device uint* ubase = up_trellis + ulong(h) * half_words;

#if __METAL_VERSION__ >= 400
  threadgroup union {
    struct {
      bfloat xs[RP * 64];
      bfloat ws[128 * K3_WS_LD];
    } in;
    struct {
      float zg[16 * 128];
      float zu[16 * 128];
    } out;
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws = smem.in.ws;
  threadgroup float* zg = smem.out.zg;
  threadgroup float* zu = smem.out.zu;

  constexpr auto desc = matmul2d_descriptor(
      RP, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  K3TgBF ta(xs, dextents<int32_t, 2>(64, RP));
  K3TgBF tb(ws, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, int(K3_WS_LD)}));

  auto acc_g = op.template get_destination_cooperative_tensor<K3TgBF, K3TgBF, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<K3TgBF, K3TgBF, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc_u.get_capacity(); ++i) {
    if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
  }

  for (uint ib = 0u; ib < B; ++ib) {
    const float sg_b = float(gate_su[ib]);
    const float su_b = float(up_su[ib]);
    for (uint half_k = 0u; half_k < 2u; ++half_k) {
      const uint k_base = ib * 128u + half_k * 64u;
      for (uint i = tid; i < uint(RP) * 64u; i += 128u) {
        const uint rr = i >> 6;
        xs[i] = rr < rn ? bfloat(X_rot[ulong(r_base + rr) * a.H + k_base + (i & 63u)]) : bfloat(0.0f);
      }
      #pragma unroll
      for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
        const uint k8 = half_k * 4u + k_sub;
        const ulong row_t = ulong((ib * 8u + k8) * 8u) * NW;
        k3_pmul1x_decode_bf16_t64<4u>(gbase + row_t + ulong(2u * sg) * NW, pl, r0, c0, k_sub * 16u, sg * 32u, sg_b, ws);
        k3_pmul1x_decode_bf16_t64<4u>(gbase + row_t + ulong(2u * sg + 1u) * NW, pl, r0, c0, k_sub * 16u, sg * 32u + 16u, sg_b, ws);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc_g);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
        const uint k8 = half_k * 4u + k_sub;
        const ulong row_t = ulong((ib * 8u + k8) * 8u) * NW;
        k3_pmul1x_decode_bf16_t64<4u>(ubase + row_t + ulong(2u * sg) * NW, pl, r0, c0, k_sub * 16u, sg * 32u, su_b, ws);
        k3_pmul1x_decode_bf16_t64<4u>(ubase + row_t + ulong(2u * sg + 1u) * NW, pl, r0, c0, k_sub * 16u, sg * 32u + 16u, su_b, ws);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc_u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint chan_base = h * 128u;
  for (uint r_off = 0u; r_off < rn; r_off += 16u) {
    const uint r_end = min(16u, rn - r_off);
    #pragma unroll
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
      if (acc_g.is_valid_element(i)) {
        auto at = acc_g.get_multidimensional_index(i);
        const uint col = uint(at[0]), row = uint(at[1]);
        if (row >= r_off && row < r_off + 16u) zg[(row - r_off) * 128u + col] = acc_g[i];
      }
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc_u.get_capacity(); ++i) {
      if (acc_u.is_valid_element(i)) {
        auto at = acc_u.get_multidimensional_index(i);
        const uint col = uint(at[0]), row = uint(at[1]);
        if (row >= r_off && row < r_off + 16u) zu[(row - r_off) * 128u + col] = acc_u[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < r_end; r += 4u) {
      float vg[4], vu[4], va[4];
      for (uint q = 0u; q < 4u; ++q) {
        const uint c = lane + 32u * q;
        vg[q] = zg[r * 128u + c];
        vu[q] = zu[r * 128u + c];
      }
      k3_fwht128(vg, lane);
      k3_fwht128(vu, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const uint c = lane + 32u * q;
        const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
        const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
        va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
      }
      k3_fwht128(va, lane);
      device float* dst = act_rot + ulong(r_base + r_off + r) * a.I + h * 128u;
      for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = va[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  constexpr int MR = RP / 8;
  threadgroup union {
    struct {
      bfloat xs[RP * 128];
      bfloat ws[8 * 256];
    } in;
    struct {
      float zg[RP * 128];
      float zu[RP * 128];
    } out;
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws_sg = smem.in.ws + sg * 256u;
  threadgroup float* zg = smem.out.zg;
  threadgroup float* zu = smem.out.zu;

  simdgroup_float8x8 tot_g[MR][2], tot_u[MR][2];
  for (int m = 0; m < MR; ++m) {
    tot_g[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    tot_g[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    tot_u[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    tot_u[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint ib = 0u; ib < B; ++ib) {
    for (uint i = tid; i < uint(RP) * 128u; i += 256u) {
      const uint rr = i >> 7;
      xs[i] = rr < rn ? bfloat(X_rot[ulong(r_base + rr) * a.H + ib * 128u + (i & 127u)]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sg_b = float(gate_su[ib]);
    const float su_b = float(up_su[ib]);
    for (uint k8 = 0u; k8 < 8u; ++k8) {
      const ulong t_off = ulong((ib * 8u + k8) * 8u + sg) * NW;
      simdgroup_bfloat8x8 ma0[MR], ma1[MR], mb0, mb1;
      for (int m = 0; m < MR; ++m) {
        simdgroup_load(ma0[m], xs + uint(m * 8) * 128u + 16u * k8 + 0u, 128u);
        simdgroup_load(ma1[m], xs + uint(m * 8) * 128u + 16u * k8 + 8u, 128u);
      }
      k3_pmul1x_decode_bf16_tile<4u>(gbase + t_off, pl, r0, c0, sg_b, ws_sg);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_load(mb0, ws_sg + 0u, 16u);
      simdgroup_load(mb1, ws_sg + 8u, 16u);
      for (int m = 0; m < MR; ++m) {
        simdgroup_multiply_accumulate(tot_g[m][0], ma0[m], mb0, tot_g[m][0]);
        simdgroup_multiply_accumulate(tot_g[m][1], ma0[m], mb1, tot_g[m][1]);
      }
      simdgroup_load(mb0, ws_sg + 8u * 16u + 0u, 16u);
      simdgroup_load(mb1, ws_sg + 8u * 16u + 8u, 16u);
      for (int m = 0; m < MR; ++m) {
        simdgroup_multiply_accumulate(tot_g[m][0], ma1[m], mb0, tot_g[m][0]);
        simdgroup_multiply_accumulate(tot_g[m][1], ma1[m], mb1, tot_g[m][1]);
      }

      k3_pmul1x_decode_bf16_tile<4u>(ubase + t_off, pl, r0, c0, su_b, ws_sg);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_load(mb0, ws_sg + 0u, 16u);
      simdgroup_load(mb1, ws_sg + 8u, 16u);
      for (int m = 0; m < MR; ++m) {
        simdgroup_multiply_accumulate(tot_u[m][0], ma0[m], mb0, tot_u[m][0]);
        simdgroup_multiply_accumulate(tot_u[m][1], ma0[m], mb1, tot_u[m][1]);
      }
      simdgroup_load(mb0, ws_sg + 8u * 16u + 0u, 16u);
      simdgroup_load(mb1, ws_sg + 8u * 16u + 8u, 16u);
      for (int m = 0; m < MR; ++m) {
        simdgroup_multiply_accumulate(tot_u[m][0], ma1[m], mb0, tot_u[m][0]);
        simdgroup_multiply_accumulate(tot_u[m][1], ma1[m], mb1, tot_u[m][1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int m = 0; m < MR; ++m) {
    simdgroup_store(tot_g[m][0], zg + uint(m * 8) * 128u + 16u * sg + 0u, 128u);
    simdgroup_store(tot_g[m][1], zg + uint(m * 8) * 128u + 16u * sg + 8u, 128u);
    simdgroup_store(tot_u[m][0], zu + uint(m * 8) * 128u + 16u * sg + 0u, 128u);
    simdgroup_store(tot_u[m][1], zu + uint(m * 8) * 128u + 16u * sg + 8u, 128u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint chan_base = h * 128u;
  for (uint r = sg; r < rn; r += 8u) {
    float vg[4], vu[4], va[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = lane + 32u * q;
      vg[q] = zg[r * 128u + c];
      vu[q] = zu[r * 128u + c];
    }
    k3_fwht128(vg, lane);
    k3_fwht128(vu, lane);
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = lane + 32u * q;
      const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
      const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
      va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
    }
    k3_fwht128(va, lane);
    device float* dst = act_rot + ulong(r_base + r) * a.I + h * 128u;
    for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = va[q];
  }
#endif
}

// Fast decode (rows==1) Shared K=2.0 Down Pass 1:
// 128 threads/TG (4 sgs x 2ct) + coalesced uint4 TG staging (256 uint4s/h) + native int16 imad!
kernel void k3_exlr8_shared_down_r1_part(device const short* act_rot [[buffer(0)]], device const uint* down_trellis [[buffer(1)]],
                                         device float* part [[buffer(2)]], constant Exlr8SharedArgs& a [[buffer(3)]],
                                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint ob = tg.x;
  const uint ks = tg.y;    // 0..7
  const uint B = a.H / 128u;
  const uint U = a.I / 128u;
  constexpr uint NW = 16u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<4u> pl = PmulLane<4u>::make(lane);
  const device uint4* down4 = reinterpret_cast<const device uint4*>(down_trellis);
  const device float* asc = reinterpret_cast<const device float*>(act_rot + a.I);

  threadgroup uint4 tg_u4[256];
  threadgroup const uint* tg_u = reinterpret_cast<threadgroup const uint*>(tg_u4);

  float2 tv0 = float2(0.0f), tv1 = float2(0.0f);
  for (uint h = ks; h < U; h += 8u) {
    const ulong blk_u4 = (ulong(h) * B + ob) * 256u;
    tg_u4[tid] = down4[blk_u4 + tid];
    tg_u4[128u + tid] = down4[blk_u4 + 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int2 p0 = int2(0), p1 = int2(0);
    const device short* ablk = act_rot + h * 128u + r0;
    for (uint r8 = 0u; r8 < 8u; ++r8) {
      const device short* xp = ablk + 16u * r8;
      const short2 lo = *reinterpret_cast<const device short2*>(xp);
      const short2 hi = *reinterpret_cast<const device short2*>(xp + 8);
      const threadgroup uint* t0 = tg_u + (r8 * 8u + sg) * NW;
      const threadgroup uint* t1 = tg_u + (r8 * 8u + sg + 4u) * NW;
      k3_pmul1x_acc1_i16_words<4u>(t0[pl.a], pl.b0 ? t0[pl.a1] : 0u, pl, lo, hi, p0);
      k3_pmul1x_acc1_i16_words<4u>(t1[pl.a], pl.b0 ? t1[pl.a1] : 0u, pl, lo, hi, p1);
    }
    const float sc = asc[h];
    tv0 = fma(sc, float2(p0), tv0);
    tv1 = fma(sc, float2(p1), tv1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  tv0 += simd_shuffle_xor(tv0, ushort(1));
  tv0 += simd_shuffle_xor(tv0, ushort(2));
  tv1 += simd_shuffle_xor(tv1, ushort(1));
  tv1 += simd_shuffle_xor(tv1, ushort(2));
  if ((lane & 3u) == 0u) {
    const ulong base = (ulong(ob) * 8u + ks) * 128u;
    part[base + 16u * sg + c0] = tv0.x;
    part[base + 16u * sg + c0 + 8u] = tv0.y;
    part[base + 16u * (sg + 4u) + c0] = tv1.x;
    part[base + 16u * (sg + 4u) + c0 + 8u] = tv1.y;
  }
}

// Fast decode (rows==1) Shared K=2.0 Down Pass 2 (epilogue + Hadamard bias):
// Grid: (H/128 = 56, 1, 1), threadgroup: (32, 1, 1).
template <typename OutT>
kernel void k3_exlr8_shared_down_r1_epi(device const float* part [[buffer(0)]], device const half* down_sv [[buffer(1)]],
                                        device const char* signs_out [[buffer(2)]], device const float* sh_act_sum [[buffer(3)]],
                                        device OutT* Y [[buffer(4)]], constant Exlr8SharedArgs& a [[buffer(5)]],
                                        uint ob [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint U = a.I / 128u;
  const ulong pbase = ulong(ob) * (8u * 128u);
  const float sv = float(down_sv[ob]) * C_MUL1_OVER_128;
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    float s = 0.0f;
    for (uint ks = 0u; ks < 8u; ++ks) s += part[pbase + ks * 128u + c];
    v[q] = s;
  }
  float csum = 0.0f;
  for (uint h = lane; h < U; h += 32u) csum += sh_act_sum[h];
  const float cd = simd_sum(csum);
  k3_fwht128(v, lane);
  if (lane == 0u) v[0] += cd;
  for (uint q = 0u; q < 4u; ++q) {
    const uint col = ob * 128u + lane + 32u * q;
    Y[col] = OutT(v[q] * sv * float(signs_out[col]));
  }
}

// Multi-row (prefill) Shared K=2.0 Down using Metal 4 mpp::tensor_ops::matmul2d (Apple M5 Neural Accelerators, 128 threads/TG).
template <typename OutT, int RP>
kernel void k3_exlr8_shared_down_many(device const float* act_rot [[buffer(0)]], device const uint* down_trellis [[buffer(1)]],
                                      device const half* down_sv [[buffer(2)]], device const char* signs_out [[buffer(3)]],
                                      device OutT* Y [[buffer(4)]], constant Exlr8SharedArgs& a [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint ob = tg.x;
  const uint r_base = tg.y * uint(RP);
  if (r_base >= a.rows) return;
  const uint rn = min(uint(RP), a.rows - r_base);
  const uint B = a.H / 128u;
  const uint U = a.I / 128u;
  constexpr uint NW = 16u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<4u> pl = PmulLane<4u>::make(lane);

#if __METAL_VERSION__ >= 400
  threadgroup union {
    struct {
      bfloat xs[RP * 64];
      bfloat ws[128 * K3_WS_LD];
    } in;
    float zs[16 * 128];
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws = smem.in.ws;
  threadgroup float* zs = smem.zs;

  constexpr auto desc = matmul2d_descriptor(
      RP, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  K3TgBF ta(xs, dextents<int32_t, 2>(64, RP));
  K3TgBF tb(ws, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, int(K3_WS_LD)}));

  auto acc = op.template get_destination_cooperative_tensor<K3TgBF, K3TgBF, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  for (uint h = 0u; h < U; ++h) {
    const device uint* blk = down_trellis + (ulong(h) * B + ob) * 64u * NW;
    for (uint half_k = 0u; half_k < 2u; ++half_k) {
      const uint k_base = h * 128u + half_k * 64u;
      for (uint i = tid; i < uint(RP) * 64u; i += 128u) {
        const uint rr = i >> 6;
        xs[i] = rr < rn ? bfloat(act_rot[ulong(r_base + rr) * a.I + k_base + (i & 63u)]) : bfloat(0.0f);
      }
      #pragma unroll
      for (uint r_sub = 0u; r_sub < 4u; ++r_sub) {
        const uint r8 = half_k * 4u + r_sub;
        const ulong row_t = ulong(r8 * 8u) * NW;
        k3_pmul1x_decode_bf16_t64<4u>(blk + row_t + ulong(2u * sg) * NW, pl, r0, c0, r_sub * 16u, sg * 32u, 1.0f, ws);
        k3_pmul1x_decode_bf16_t64<4u>(blk + row_t + ulong(2u * sg + 1u) * NW, pl, r0, c0, r_sub * 16u, sg * 32u + 16u, 1.0f, ws);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float sv = float(down_sv[ob]) * C_MUL1_OVER_128;
  for (uint r_off = 0u; r_off < rn; r_off += 16u) {
    const uint r_end = min(16u, rn - r_off);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto at = acc.get_multidimensional_index(i);
        const uint col = uint(at[0]), row = uint(at[1]);
        if (row >= r_off && row < r_off + 16u) zs[(row - r_off) * 128u + col] = acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < r_end; r += 4u) {
      float v[4];
      for (uint q = 0u; q < 4u; ++q) v[q] = zs[r * 128u + lane + 32u * q];
      k3_fwht128(v, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const uint col = ob * 128u + lane + 32u * q;
        Y[ulong(r_base + r_off + r) * a.y_stride + col] = OutT(v[q] * sv * float(signs_out[col]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  constexpr int MR = RP / 8;
  threadgroup union {
    struct {
      bfloat xs[RP * 128];
      bfloat ws[8 * 256];
    } in;
    float zs[RP * 128];
  } smem;
  threadgroup bfloat* xs = smem.in.xs;
  threadgroup bfloat* ws_sg = smem.in.ws + sg * 256u;
  threadgroup float* zs = smem.zs;

  simdgroup_float8x8 tot[MR][2];
  for (int m = 0; m < MR; ++m) {
    tot[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    tot[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint h = 0u; h < U; ++h) {
    for (uint i = tid; i < uint(RP) * 128u; i += 256u) {
      const uint rr = i >> 7;
      xs[i] = rr < rn ? bfloat(act_rot[ulong(r_base + rr) * a.I + h * 128u + (i & 127u)]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* blk = down_trellis + (ulong(h) * B + ob) * 64u * NW;
    for (uint r8 = 0u; r8 < 8u; ++r8) {
      k3_pmul1x_decode_bf16_tile<4u>(blk + ulong(r8 * 8u + sg) * NW, pl, r0, c0, 1.0f, ws_sg);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_bfloat8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(mb0, ws_sg + 0u, 16u);
      simdgroup_load(mb1, ws_sg + 8u, 16u);
      for (int m = 0; m < MR; ++m) {
        simdgroup_load(ma0, xs + uint(m * 8) * 128u + 16u * r8 + 0u, 128u);
        simdgroup_multiply_accumulate(tot[m][0], ma0, mb0, tot[m][0]);
        simdgroup_multiply_accumulate(tot[m][1], ma0, mb1, tot[m][1]);
      }
      simdgroup_load(mb0, ws_sg + 8u * 16u + 0u, 16u);
      simdgroup_load(mb1, ws_sg + 8u * 16u + 8u, 16u);
      for (int m = 0; m < MR; ++m) {
        simdgroup_load(ma1, xs + uint(m * 8) * 128u + 16u * r8 + 8u, 128u);
        simdgroup_multiply_accumulate(tot[m][0], ma1, mb0, tot[m][0]);
        simdgroup_multiply_accumulate(tot[m][1], ma1, mb1, tot[m][1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int m = 0; m < MR; ++m) {
    simdgroup_store(tot[m][0], zs + uint(m * 8) * 128u + 16u * sg + 0u, 128u);
    simdgroup_store(tot[m][1], zs + uint(m * 8) * 128u + 16u * sg + 8u, 128u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float sv = float(down_sv[ob]) * C_MUL1_OVER_128;
  for (uint r = sg; r < rn; r += 8u) {
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = lane + 32u * q;
      v[q] = zs[r * 128u + c];
    }
    k3_fwht128(v, lane);
    for (uint q = 0u; q < 4u; ++q) {
      const uint col = ob * 128u + lane + 32u * q;
      Y[ulong(r_base + r) * a.y_stride + col] = OutT(v[q] * sv * float(signs_out[col]));
    }
  }
#endif
}

// ============================================================================
// Two-Mac MCDMA Pair Exchange Kernels:
//   - Decode (p.w != 0): system-coherent GPU spin-wait (zero encoder breaks, ~15-25 us/exchange!)
//   - Prefill (p.w == 0): post-MTLSharedEvent seam (already landed!)
// ============================================================================
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}

constant constexpr uint K3_PAIR_SPIN_POSTED = 4u;
constant constexpr uint K3_PAIR_GAVE_UP = 16u;

inline void k3_pair_post_wait_sys(volatile coherent(system) device uint* sync,
                                  volatile coherent(system) device uint* flag, uint x, uint t) {
  if (x == 0u) return;
  if (t == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
    sync[K3_PAIR_SPIN_POSTED] = x;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
    uint polls = 0u;
    while (true) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
      if (int(flag[0] - x) >= 0) break;
      if (++polls > 200000000u) {
        sync[K3_PAIR_GAVE_UP] = sync[K3_PAIR_GAVE_UP] + 1u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
        break;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
}

kernel void k3_pair_sum_bf16(volatile coherent(system) device uint* sync [[buffer(0)]],
                             volatile coherent(system) device uint* flag [[buffer(1)]],
                             const device float* mine [[buffer(2)]],
                             volatile coherent(system) device uint* peer [[buffer(3)]],
                             device bfloat* out [[buffer(4)]], constant uint4& p [[buffer(5)]],
                             uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  k3_pair_post_wait_sys(sync, flag, p.w, t);
  const uint width = p.x, stride = p.y, rank = p.z;
  for (uint i = t; i < width; i += 256u) {
    const ulong at = ulong(r) * width + i;
    const float other = as_type<float>(peer[at]);
    const float sum = rank == 0u ? (mine[at] + other) : (other + mine[at]);
    out[ulong(r) * stride + i] = bfloat(sum);
  }
}

struct PairResArgs {
  uint D, rows, blocks, flags;
  float eps;
  uint rank, spin_x, pad;
};

// Fused TP=2 post-attention pair sum + AttnRes + KimiRMSNorm (eliminates 93 resNorm launches, 93 delta DRAM roundtrips & 93 barriers!).
// Grid: (rows, 1, 1), threadgroup: (512, 1, 1).
kernel void k3_pair_sum_res_norm(volatile coherent(system) device uint* sync [[buffer(0)]],
                                 volatile coherent(system) device uint* flag [[buffer(1)]],
                                 const device float* mine [[buffer(2)]],
                                 volatile coherent(system) device uint* peer [[buffer(3)]],
                                 device bfloat* P [[buffer(4)]], device bfloat* B [[buffer(5)]],
                                 device const bfloat* w_norm [[buffer(6)]], device const bfloat* w_proj [[buffer(7)]],
                                 device const bfloat* w_out [[buffer(8)]], device bfloat* out [[buffer(9)]],
                                 constant PairResArgs& a [[buffer(10)]], uint row [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  k3_pair_post_wait_sys(sync, flag, a.spin_x, t);
  constexpr uint RTG = 512u;
  constexpr uint RNSG = RTG / 32u;
  constexpr uint MAXE = 10u;
  constexpr uint RES_PREFIX = 2u, RES_APPEND = 4u;
  const uint D = a.D, D8 = D >> 3, nb = a.blocks;
  device uint4* p8 = reinterpret_cast<device uint4*>(P + ulong(row) * D);
  device uint4* B8 = reinterpret_cast<device uint4*>(B);
  device const uint4* wn8 = reinterpret_cast<device const uint4*>(w_norm);
  device const uint4* wp8 = reinterpret_cast<device const uint4*>(w_proj);
  device const uint4* wo8 = reinterpret_cast<device const uint4*>(w_out);
  device uint4* out8 = reinterpret_cast<device uint4*>(out + ulong(row) * D);
  const ulong plane8 = ulong(a.rows) * D8;
  const ulong row8 = ulong(row) * D8;
  const ulong base_f = ulong(row) * D;

  float sq[MAXE], dot[MAXE];
  for (uint e = 0u; e <= nb; ++e) sq[e] = dot[e] = 0.0f;
  float4 pv0[2], pv1[2];
  uint n = 0u;
  for (uint i = t; i < D8; i += RTG, ++n) {
    const ulong off = base_f + ulong(i) * 8u;
    const float4 m0 = *reinterpret_cast<const device float4*>(mine + off);
    const float4 m1 = *reinterpret_cast<const device float4*>(mine + off + 4u);
    const float4 o0 = float4(as_type<float>(peer[off]), as_type<float>(peer[off + 1u]),
                             as_type<float>(peer[off + 2u]), as_type<float>(peer[off + 3u]));
    const float4 o1 = float4(as_type<float>(peer[off + 4u]), as_type<float>(peer[off + 5u]),
                             as_type<float>(peer[off + 6u]), as_type<float>(peer[off + 7u]));
    const float4 dv0 = float4(bfloat4(a.rank == 0u ? (m0 + o0) : (o0 + m0)));
    const float4 dv1 = float4(bfloat4(a.rank == 0u ? (m1 + o1) : (o1 + m1)));
    float4 v0 = dv0, v1 = dv1;
    if (a.flags & RES_PREFIX) {
      const uint4 pu = p8[i];
      v0 = float4(bfloat4(k3_bf16x4(pu.xy) + dv0));
      v1 = float4(bfloat4(k3_bf16x4(pu.zw) + dv1));
    }
    const uint4 pv_u4 = uint4(as_type<uint>(bfloat2(v0.xy)), as_type<uint>(bfloat2(v0.zw)),
                              as_type<uint>(bfloat2(v1.xy)), as_type<uint>(bfloat2(v1.zw)));
    p8[i] = pv_u4;
    pv0[n] = k3_bf16x4(pv_u4.xy);
    pv1[n] = k3_bf16x4(pv_u4.zw);
    if (nb == 0u) continue;
    const uint4 wnu = wn8[i], wpu = wp8[i];
    const float4 sw0 = k3_bf16x4(wnu.xy) * k3_bf16x4(wpu.xy);
    const float4 sw1 = k3_bf16x4(wnu.zw) * k3_bf16x4(wpu.zw);
    for (uint e = 0u; e < nb; ++e) {
      const uint4 bu = B8[e * plane8 + row8 + i];
      const float4 b0 = k3_bf16x4(bu.xy), b1 = k3_bf16x4(bu.zw);
      sq[e] += (b0.x * b0.x + b0.y * b0.y) + (b0.z * b0.z + b0.w * b0.w)
             + (b1.x * b1.x + b1.y * b1.y) + (b1.z * b1.z + b1.w * b1.w);
      dot[e] += (b0.x * sw0.x + b0.y * sw0.y) + (b0.z * sw0.z + b0.w * sw0.w)
              + (b1.x * sw1.x + b1.y * sw1.y) + (b1.z * sw1.z + b1.w * sw1.w);
    }
    const float4 c0 = pv0[n], c1 = pv1[n];
    sq[nb] += (c0.x * c0.x + c0.y * c0.y) + (c0.z * c0.z + c0.w * c0.w)
            + (c1.x * c1.x + c1.y * c1.y) + (c1.z * c1.z + c1.w * c1.w);
    dot[nb] += (c0.x * sw0.x + c0.y * sw0.y) + (c0.z * sw0.z + c0.w * sw0.w)
             + (c1.x * sw1.x + c1.y * sw1.y) + (c1.z * sw1.z + c1.w * sw1.w);
  }

  float prob[MAXE];
  if (nb > 0u) {
    threadgroup float part_sq[MAXE][RNSG];
    threadgroup float part_dot[MAXE][RNSG];
    for (uint e = 0u; e <= nb; ++e) {
      const float vs = simd_sum(sq[e]);
      const float vd = simd_sum(dot[e]);
      if (lane == 0u) {
        part_sq[e][sg] = vs;
        part_dot[e][sg] = vd;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (uint e = 0u; e <= nb; ++e) {
      const float s_sq = simd_sum(lane < RNSG ? part_sq[e][lane] : 0.0f);
      const float s_dot = simd_sum(lane < RNSG ? part_dot[e][lane] : 0.0f);
      prob[e] = s_dot * precise::rsqrt(s_sq / float(D) + a.eps);
      m = max(m, prob[e]);
    }
    float z = 0.0f;
    for (uint e = 0u; e <= nb; ++e) {
      prob[e] = precise::exp(prob[e] - m);
      z += prob[e];
    }
    for (uint e = 0u; e <= nb; ++e) prob[e] /= z;
  }

  float4 hs0[2], hs1[2];
  float ss = 0.0f;
  n = 0u;
  for (uint i = t; i < D8; i += RTG, ++n) {
    float4 h0 = pv0[n], h1 = pv1[n];
    if (nb > 0u) {
      float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
      for (uint e = 0u; e < nb; ++e) {
        const uint4 bu = B8[e * plane8 + row8 + i];
        acc0 = fma(prob[e], k3_bf16x4(bu.xy), acc0);
        acc1 = fma(prob[e], k3_bf16x4(bu.zw), acc1);
      }
      h0 = float4(bfloat4(fma(prob[nb], h0, acc0)));
      h1 = float4(bfloat4(fma(prob[nb], h1, acc1)));
    }
    if (a.flags & RES_APPEND) {
      const float4 p0 = pv0[n], p1 = pv1[n];
      B8[nb * plane8 + row8 + i] = uint4(as_type<uint>(bfloat2(p0.xy)), as_type<uint>(bfloat2(p0.zw)),
                                         as_type<uint>(bfloat2(p1.xy)), as_type<uint>(bfloat2(p1.zw)));
    }
    hs0[n] = h0;
    hs1[n] = h1;
    ss += (h0.x * h0.x + h0.y * h0.y) + (h0.z * h0.z + h0.w * h0.w)
        + (h1.x * h1.x + h1.y * h1.y) + (h1.z * h1.z + h1.w * h1.w);
  }

  threadgroup float part_ss[RNSG];
  ss = simd_sum(ss);
  if (lane == 0u) part_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot_ss = simd_sum(lane < RNSG ? part_ss[lane] : 0.0f);
  const float r = precise::rsqrt(tot_ss / float(D) + a.eps);

  n = 0u;
  for (uint i = t; i < D8; i += RTG, ++n) {
    const uint4 wou = wo8[i];
    const float4 y0 = k3_bf16x4(wou.xy) * float4(bfloat4(hs0[n] * r));
    const float4 y1 = k3_bf16x4(wou.zw) * float4(bfloat4(hs1[n] * r));
    out8[i] = uint4(as_type<uint>(bfloat2(y0.xy)), as_type<uint>(bfloat2(y0.zw)),
                    as_type<uint>(bfloat2(y1.xy)), as_type<uint>(bfloat2(y1.zw)));
  }
}

// Fused MoE pair exchange + KimiRMSNorm on ysum -> ynorm (eliminates 92 k3_rms_norm launches + DRAM roundtrips!).
kernel void k3_pair_moe_exchange(volatile coherent(system) device uint* sync [[buffer(0)]],
                                 volatile coherent(system) device uint* flag [[buffer(1)]],
                                 const device float* mine [[buffer(2)]],
                                 volatile coherent(system) device uint* peer [[buffer(3)]],
                                 device const bfloat* norm_w [[buffer(4)]],
                                 device bfloat* ynorm_out [[buffer(5)]], device bfloat* sh_out [[buffer(6)]],
                                 constant uint4& p [[buffer(7)]], constant float& eps [[buffer(8)]],
                                 uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  k3_pair_post_wait_sys(sync, flag, p.w, t);
  const uint L = p.x, H = p.y, rank = p.z, pkt = L + H;
  const ulong base = ulong(r) * pkt;
  float yvals[16];
  float ss = 0.0f;
  uint n = 0u;
  for (uint i = t; i < L; i += 256u, ++n) {
    const float other = as_type<float>(peer[base + i]);
    const float sum = rank == 0u ? (mine[base + i] + other) : (other + mine[base + i]);
    const float yb = float(bfloat(sum));
    yvals[n] = yb;
    ss = fma(yb, yb, ss);
  }
  ss = simd_sum(ss);
  threadgroup float part[8];
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0u; g < 8u; ++g) var += part[g];
  const float inv = precise::rsqrt(var / float(L) + eps);
  n = 0u;
  for (uint i = t; i < L; i += 256u, ++n) {
    ynorm_out[ulong(r) * L + i] = bfloat(float(norm_w[i]) * float(bfloat(yvals[n] * inv)));
  }
  for (uint i = t; i < H; i += 256u) {
    const float sh = rank == 0u ? as_type<float>(peer[base + L + i]) : mine[base + L + i];
    sh_out[ulong(r) * H + i] = bfloat(sh);
  }
}

kernel void k3_pair_gather_bf16(volatile coherent(system) device uint* sync [[buffer(0)]],
                                volatile coherent(system) device uint* flag [[buffer(1)]],
                                const device uint* mine [[buffer(2)]],
                                volatile coherent(system) device uint* peer [[buffer(3)]],
                                device uint* full_out [[buffer(4)]], constant uint4& p [[buffer(5)]],
                                uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  k3_pair_post_wait_sys(sync, flag, p.w, t);
  const uint half_u = p.x, full_u = p.y, rank = p.z;
  const ulong row_in = ulong(r) * half_u;
  const ulong row_out = ulong(r) * full_u;
  const uint off_mine = rank == 0u ? 0u : half_u;
  const uint off_peer = rank == 0u ? half_u : 0u;
  for (uint i = t; i < half_u; i += 256u) {
    full_out[row_out + off_mine + i] = mine[row_in + i];
    full_out[row_out + off_peer + i] = peer[row_in + i];
  }
}

// Fast verify (rows=2..8) routed K=1.5 Gate+Up Pass 1:
// 128 threads/TG (4 sgs x 2ct), native int16 imad, ZERO TG mem, ZERO barriers!
// Grid: (owned_halves, max_slots, 2), threadgroup: (128, 1, 1).
kernel void k3_exlr8_routed_gu_v_part(device const short* X_rot [[buffer(0)]], device const uint* gate_trellis [[buffer(1)]],
                                      device const uint* up_trellis [[buffer(2)]], device const half* gate_su [[buffer(3)]],
                                      device const half* up_su [[buffer(4)]], device const uint* slots [[buffer(5)]],
                                      device const uint* nslots [[buffer(6)]], device const uint* pairs [[buffer(7)]],
                                      device float* part [[buffer(8)]], constant Exlr8RoutedArgs& a [[buffer(9)]],
                                      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint lh = tg.x;
  const uint slot = tg.y;
  const uint which = tg.z; // 0=gate, 1=up
  const uint e = slots[3u * slot];
  const uint first = slots[3u * slot + 1u];
  const uint count = slots[3u * slot + 2u];
  const uint B = a.H / 128u;
  constexpr uint NW = 12u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<3u> pl = PmulLane<3u>::make(lane);
  const ulong eh_off = ulong(e * a.owned_halves + lh) * (ulong(B) * 64u * NW);
  const device uint* tbase = (which == 0u ? gate_trellis : up_trellis) + eh_off;
  const device half* tsu = (which == 0u ? gate_su : up_su) + ulong(e) * B;

  if (count == 1u) {
    const uint row0 = pairs[first] / a.topk;
    const device short* xrow_base = X_rot + ulong(row0) * (2u * a.H);
    const device float* xsc = reinterpret_cast<const device float*>(xrow_base + a.H);
    const device short* xrow = xrow_base + r0;
    float2 tv0 = float2(0.0f), tv1 = float2(0.0f);
    for (uint ib = 0u; ib < B; ++ib) {
      int2 p0 = int2(0), p1 = int2(0);
      const device short* xblk = xrow + ib * 128u;
      const ulong b_off = ulong(ib) * 64u * NW;
      for (uint k8 = 0u; k8 < 8u; ++k8) {
        const device short* xp = xblk + 16u * k8;
        const short2 lo = *reinterpret_cast<const device short2*>(xp);
        const short2 hi = *reinterpret_cast<const device short2*>(xp + 8);
        const device uint* t0 = tbase + b_off + ulong(k8 * 8u + sg) * NW;
        const device uint* t1 = t0 + 4u * NW;
        k3_pmul1x_acc1_i16_direct<3u>(t0, pl, lo, hi, p0);
        k3_pmul1x_acc1_i16_direct<3u>(t1, pl, lo, hi, p1);
      }
      const float sc = float(tsu[ib]) * xsc[ib];
      tv0 = fma(sc, float2(p0), tv0);
      tv1 = fma(sc, float2(p1), tv1);
    }
    tv0 += simd_shuffle_xor(tv0, ushort(1)); tv0 += simd_shuffle_xor(tv0, ushort(2));
    tv1 += simd_shuffle_xor(tv1, ushort(1)); tv1 += simd_shuffle_xor(tv1, ushort(2));
    if ((lane & 3u) == 0u) {
      const ulong base = ((ulong(first) * a.owned_halves + lh) * 2u + which) * 128u;
      part[base + 16u * sg + c0] = tv0.x;
      part[base + 16u * sg + c0 + 8u] = tv0.y;
      part[base + 16u * (sg + 4u) + c0] = tv1.x;
      part[base + 16u * (sg + 4u) + c0 + 8u] = tv1.y;
    }
    return;
  }

  if (count == 2u) {
    const uint row0 = pairs[first] / a.topk;
    const uint row1 = pairs[first + 1u] / a.topk;
    const device short* xrow0_base = X_rot + ulong(row0) * (2u * a.H);
    const device short* xrow1_base = X_rot + ulong(row1) * (2u * a.H);
    const device float* xsc0 = reinterpret_cast<const device float*>(xrow0_base + a.H);
    const device float* xsc1 = reinterpret_cast<const device float*>(xrow1_base + a.H);
    const device short* xrow0 = xrow0_base + r0;
    const device short* xrow1 = xrow1_base + r0;
    float2 tv0_a = 0.0f, tv1_a = 0.0f, tv0_b = 0.0f, tv1_b = 0.0f;
    for (uint ib = 0u; ib < B; ++ib) {
      int2 p0_a = 0, p1_a = 0, p0_b = 0, p1_b = 0;
      const device short* xblk0 = xrow0 + ib * 128u;
      const device short* xblk1 = xrow1 + ib * 128u;
      const ulong b_off = ulong(ib) * 64u * NW;
      for (uint k8 = 0u; k8 < 8u; ++k8) {
        const device short* xp0 = xblk0 + 16u * k8;
        const short2 lo0 = *reinterpret_cast<const device short2*>(xp0);
        const short2 hi0 = *reinterpret_cast<const device short2*>(xp0 + 8);
        const device short* xp1 = xblk1 + 16u * k8;
        const short2 lo1 = *reinterpret_cast<const device short2*>(xp1);
        const short2 hi1 = *reinterpret_cast<const device short2*>(xp1 + 8);
        const device uint* t0 = tbase + b_off + ulong(k8 * 8u + sg) * NW;
        const device uint* t1 = t0 + 4u * NW;
        {
          ushort2 u[4];
          k3_pmul1x_decode_u16<3u>(t0, pl, u);
          k3_pmul1x_fma_i16(u, lo0, hi0, p0_a);
          k3_pmul1x_fma_i16(u, lo1, hi1, p0_b);
        }
        {
          ushort2 u[4];
          k3_pmul1x_decode_u16<3u>(t1, pl, u);
          k3_pmul1x_fma_i16(u, lo0, hi0, p1_a);
          k3_pmul1x_fma_i16(u, lo1, hi1, p1_b);
        }
      }
      const float su = float(tsu[ib]);
      const float sc0 = su * xsc0[ib], sc1 = su * xsc1[ib];
      tv0_a = fma(sc0, float2(p0_a), tv0_a); tv1_a = fma(sc0, float2(p1_a), tv1_a);
      tv0_b = fma(sc1, float2(p0_b), tv0_b); tv1_b = fma(sc1, float2(p1_b), tv1_b);
    }
    tv0_a += simd_shuffle_xor(tv0_a, ushort(1)); tv0_a += simd_shuffle_xor(tv0_a, ushort(2));
    tv1_a += simd_shuffle_xor(tv1_a, ushort(1)); tv1_a += simd_shuffle_xor(tv1_a, ushort(2));
    tv0_b += simd_shuffle_xor(tv0_b, ushort(1)); tv0_b += simd_shuffle_xor(tv0_b, ushort(2));
    tv1_b += simd_shuffle_xor(tv1_b, ushort(1)); tv1_b += simd_shuffle_xor(tv1_b, ushort(2));
    if ((lane & 3u) == 0u) {
      const ulong base0 = ((ulong(first) * a.owned_halves + lh) * 2u + which) * 128u;
      part[base0 + 16u * sg + c0] = tv0_a.x; part[base0 + 16u * sg + c0 + 8u] = tv0_a.y;
      part[base0 + 16u * (sg + 4u) + c0] = tv1_a.x; part[base0 + 16u * (sg + 4u) + c0 + 8u] = tv1_a.y;
      const ulong base1 = ((ulong(first + 1u) * a.owned_halves + lh) * 2u + which) * 128u;
      part[base1 + 16u * sg + c0] = tv0_b.x; part[base1 + 16u * sg + c0 + 8u] = tv0_b.y;
      part[base1 + 16u * (sg + 4u) + c0] = tv1_b.x; part[base1 + 16u * (sg + 4u) + c0 + 8u] = tv1_b.y;
    }
    return;
  }

  // count > 2: groups of 4 rows; each group's 4 activation rows are staged once per 128-block in threadgroup
  // memory (one load per uint4 instead of 4 simdgroups x 8 k8 x 2 device reads per row).
  threadgroup uint4 tg_x4[4 * 16];
  threadgroup const short* tg_x = reinterpret_cast<threadgroup const short*>(tg_x4);
  const uint tid = sg * 32u + lane;
  for (uint p0_i = 0u; p0_i < count; p0_i += 4u) {
    const uint nr = min(4u, count - p0_i);
    uint rows_i[4];
    for (int r = 0; r < 4; ++r) rows_i[r] = uint(r) < nr ? (pairs[first + p0_i + uint(r)] / a.topk) : 0u;
    float2 tv0[4], tv1[4];
    for (int r = 0; r < 4; ++r) { tv0[r] = 0.0f; tv1[r] = 0.0f; }
    for (uint ib = 0u; ib < B; ++ib) {
      if (tid < 64u) {
        const uint r = tid >> 4;
        tg_x4[tid] = r < nr ? reinterpret_cast<const device uint4*>(X_rot + ulong(rows_i[r]) * (2u * a.H) + ib * 128u)[tid & 15u] : uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int2 p0[4], p1[4];
      for (int r = 0; r < 4; ++r) { p0[r] = 0; p1[r] = 0; }
      const ulong b_off = ulong(ib) * 64u * NW;
      for (uint k8 = 0u; k8 < 8u; ++k8) {
        const device uint* t0 = tbase + b_off + ulong(k8 * 8u + sg) * NW;
        const device uint* t1 = t0 + 4u * NW;
        ushort2 u0[4], u1[4];
        k3_pmul1x_decode_u16<3u>(t0, pl, u0);
        k3_pmul1x_decode_u16<3u>(t1, pl, u1);
        for (int r = 0; r < 4; ++r) {
          if (uint(r) < nr) {
            const threadgroup short* xp = tg_x + uint(r) * 128u + 16u * k8 + r0;
            const short2 lo = *reinterpret_cast<const threadgroup short2*>(xp);
            const short2 hi = *reinterpret_cast<const threadgroup short2*>(xp + 8);
            k3_pmul1x_fma_i16(u0, lo, hi, p0[r]);
            k3_pmul1x_fma_i16(u1, lo, hi, p1[r]);
          }
        }
      }
      const float su = float(tsu[ib]);
      for (int r = 0; r < 4; ++r) {
        if (uint(r) < nr) {
          const float sc = su * reinterpret_cast<const device float*>(X_rot + ulong(rows_i[r]) * (2u * a.H) + a.H)[ib];
          tv0[r] = fma(sc, float2(p0[r]), tv0[r]);
          tv1[r] = fma(sc, float2(p1[r]), tv1[r]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < 4; ++r) {
      if (uint(r) < nr) {
        tv0[r] += simd_shuffle_xor(tv0[r], ushort(1)); tv0[r] += simd_shuffle_xor(tv0[r], ushort(2));
        tv1[r] += simd_shuffle_xor(tv1[r], ushort(1)); tv1[r] += simd_shuffle_xor(tv1[r], ushort(2));
        if ((lane & 3u) == 0u) {
          const ulong base_r = ((ulong(first + p0_i + uint(r)) * a.owned_halves + lh) * 2u + which) * 128u;
          part[base_r + 16u * sg + c0] = tv0[r].x;
          part[base_r + 16u * sg + c0 + 8u] = tv0[r].y;
          part[base_r + 16u * (sg + 4u) + c0] = tv1[r].x;
          part[base_r + 16u * (sg + 4u) + c0 + 8u] = tv1[r].y;
        }
      }
    }
  }
}

// Fast verify (rows=2..8) routed K=1.5 Gate+Up Pass 2 (epilogue + exact Hadamard bias + int16 quant):
// Grid: (owned_halves, max_slots, 1), threadgroup: (32, 1, 1).
kernel void k3_exlr8_routed_gu_v_epi(device const float* part [[buffer(0)]], device const half* gate_su [[buffer(1)]],
                                     device const half* up_su [[buffer(2)]], device const half* gate_svh [[buffer(3)]],
                                     device const half* up_svh [[buffer(4)]], device const half* down_suh [[buffer(5)]],
                                     device const uint* slots [[buffer(6)]], device const uint* nslots [[buffer(7)]],
                                     device const uint* pairs [[buffer(8)]], device const float* x_sum [[buffer(9)]],
                                     device float* act_rot [[buffer(10)]], device float* act_sum [[buffer(11)]],
                                     constant Exlr8RoutedArgs& a [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint lh = tg.x;
  const uint slot = tg.y;
  const uint gh = a.half_offset + lh;
  const uint e = slots[3u * slot];
  const uint first = slots[3u * slot + 1u];
  const uint count = slots[3u * slot + 2u];
  const uint B = a.H / 128u;
  const uint row_el = a.owned_halves * 128u;
  const device half* gsu = gate_su + ulong(e) * B;
  const device half* usu = up_su + ulong(e) * B;
  const ulong chan_base = ulong(e) * a.I_total + ulong(gh) * 128u;

  for (uint p = 0u; p < count; ++p) {
    const uint pair_idx = first + p;
    const uint row = pairs[pair_idx] / a.topk;
    const ulong gbase = ((ulong(pair_idx) * a.owned_halves + lh) * 2u) * 128u;
    const ulong ubase = gbase + 128u;
    float vg[4], vu[4], va[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = lane + 32u * q;
      vg[q] = part[gbase + c];
      vu[q] = part[ubase + c];
    }
    const float xsb = lane < B ? x_sum[row * B + lane] : 0.0f;
    const float cg = simd_sum(lane < B ? float(gsu[lane]) * xsb : 0.0f);
    const float cu = simd_sum(lane < B ? float(usu[lane]) * xsb : 0.0f);
    k3_fwht128(vg, lane);
    k3_fwht128(vu, lane);
    if (lane == 0u) {
      vg[0] += cg;
      vu[0] += cu;
    }
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = lane + 32u * q;
      const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
      const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
      va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
    }
    if (lane == 0u) act_sum[ulong(pair_idx) * a.owned_halves + lh] = (-510.0f * 16384.0f) * va[0];
    k3_fwht128(va, lane);
    const float amax = simd_max(max(max(abs(va[0]), abs(va[1])), max(abs(va[2]), abs(va[3]))));
    const float inv_s = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
    device short* arow = reinterpret_cast<device short*>(act_rot) + ulong(pair_idx) * (2u * row_el);
    for (uint q = 0u; q < 4u; ++q) arow[lh * 128u + lane + 32u * q] = short(rint(va[q] * inv_s));
    if (lane == 0u) reinterpret_cast<device float*>(arow + row_el)[lh] = amax * (1.0f / 32767.0f);
  }
}

// Fast verify (rows=2..8) routed K=1.5 Down projection: 128 threads/TG (4 sgs x 2ct), native int16 imad, ZERO TG mem, ZERO barriers!
// Grid: (B=28, max_slots, 1), threadgroup: (128, 1, 1).
kernel void k3_exlr8_routed_down_v(device const short* act_rot [[buffer(0)]], device const uint* down_trellis [[buffer(1)]],
                                   device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                                   device float* z_out [[buffer(4)]], constant Exlr8RoutedArgs& a [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint ob = tg.x;
  const uint e = slots[3u * tg.y];
  const uint first = slots[3u * tg.y + 1u];
  const uint count = slots[3u * tg.y + 2u];
  const uint B = a.H / 128u;
  const uint row_el = a.owned_halves * 128u;
  constexpr uint NW = 12u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<3u> pl = PmulLane<3u>::make(lane);

  if (count == 1u) {
    const device short* arow = act_rot + ulong(first) * (2u * row_el);
    const device float* asc = reinterpret_cast<const device float*>(arow + row_el);
    float2 tv0 = float2(0.0f), tv1 = float2(0.0f);
    for (uint lh = 0u; lh < a.owned_halves; ++lh) {
      int2 p0 = int2(0), p1 = int2(0);
      const device short* ablk = arow + lh * 128u + r0;
      const device uint* blk = down_trellis + (ulong(e * a.owned_halves + lh) * B + ob) * 64u * NW;
      for (uint r8 = 0u; r8 < 8u; ++r8) {
        const device short* xp = ablk + 16u * r8;
        const short2 lo = *reinterpret_cast<const device short2*>(xp);
        const short2 hi = *reinterpret_cast<const device short2*>(xp + 8);
        const device uint* t0 = blk + ulong(r8 * 8u + sg) * NW;
        const device uint* t1 = t0 + 4u * NW;
        k3_pmul1x_acc1_i16_direct<3u>(t0, pl, lo, hi, p0);
        k3_pmul1x_acc1_i16_direct<3u>(t1, pl, lo, hi, p1);
      }
      const float sc = asc[lh];
      tv0 = fma(sc, float2(p0), tv0);
      tv1 = fma(sc, float2(p1), tv1);
    }
    tv0 += simd_shuffle_xor(tv0, ushort(1)); tv0 += simd_shuffle_xor(tv0, ushort(2));
    tv1 += simd_shuffle_xor(tv1, ushort(1)); tv1 += simd_shuffle_xor(tv1, ushort(2));
    if ((lane & 3u) == 0u) {
      device float* dst = z_out + ulong(first) * a.H + ob * 128u;
      dst[16u * sg + c0] = tv0.x;
      dst[16u * sg + c0 + 8u] = tv0.y;
      dst[16u * (sg + 4u) + c0] = tv1.x;
      dst[16u * (sg + 4u) + c0 + 8u] = tv1.y;
    }
    return;
  }

  if (count == 2u) {
    const device short* arow0 = act_rot + ulong(first) * (2u * row_el);
    const device short* arow1 = act_rot + ulong(first + 1u) * (2u * row_el);
    const device float* asc0 = reinterpret_cast<const device float*>(arow0 + row_el);
    const device float* asc1 = reinterpret_cast<const device float*>(arow1 + row_el);
    float2 tv0_a = 0.0f, tv1_a = 0.0f, tv0_b = 0.0f, tv1_b = 0.0f;
    for (uint lh = 0u; lh < a.owned_halves; ++lh) {
      int2 p0_a = 0, p1_a = 0, p0_b = 0, p1_b = 0;
      const device short* ablk0 = arow0 + lh * 128u + r0;
      const device short* ablk1 = arow1 + lh * 128u + r0;
      const device uint* blk = down_trellis + (ulong(e * a.owned_halves + lh) * B + ob) * 64u * NW;
      for (uint r8 = 0u; r8 < 8u; ++r8) {
        const device short* xp0 = ablk0 + 16u * r8;
        const short2 lo0 = *reinterpret_cast<const device short2*>(xp0);
        const short2 hi0 = *reinterpret_cast<const device short2*>(xp0 + 8);
        const device short* xp1 = ablk1 + 16u * r8;
        const short2 lo1 = *reinterpret_cast<const device short2*>(xp1);
        const short2 hi1 = *reinterpret_cast<const device short2*>(xp1 + 8);
        const device uint* t0 = blk + ulong(r8 * 8u + sg) * NW;
        const device uint* t1 = t0 + 4u * NW;
        {
          ushort2 u[4];
          k3_pmul1x_decode_u16<3u>(t0, pl, u);
          k3_pmul1x_fma_i16(u, lo0, hi0, p0_a);
          k3_pmul1x_fma_i16(u, lo1, hi1, p0_b);
        }
        {
          ushort2 u[4];
          k3_pmul1x_decode_u16<3u>(t1, pl, u);
          k3_pmul1x_fma_i16(u, lo0, hi0, p1_a);
          k3_pmul1x_fma_i16(u, lo1, hi1, p1_b);
        }
      }
      const float sc0 = asc0[lh], sc1 = asc1[lh];
      tv0_a = fma(sc0, float2(p0_a), tv0_a); tv1_a = fma(sc0, float2(p1_a), tv1_a);
      tv0_b = fma(sc1, float2(p0_b), tv0_b); tv1_b = fma(sc1, float2(p1_b), tv1_b);
    }
    tv0_a += simd_shuffle_xor(tv0_a, ushort(1)); tv0_a += simd_shuffle_xor(tv0_a, ushort(2));
    tv1_a += simd_shuffle_xor(tv1_a, ushort(1)); tv1_a += simd_shuffle_xor(tv1_a, ushort(2));
    tv0_b += simd_shuffle_xor(tv0_b, ushort(1)); tv0_b += simd_shuffle_xor(tv0_b, ushort(2));
    tv1_b += simd_shuffle_xor(tv1_b, ushort(1)); tv1_b += simd_shuffle_xor(tv1_b, ushort(2));
    if ((lane & 3u) == 0u) {
      device float* dst0 = z_out + ulong(first) * a.H + ob * 128u;
      dst0[16u * sg + c0] = tv0_a.x; dst0[16u * sg + c0 + 8u] = tv0_a.y;
      dst0[16u * (sg + 4u) + c0] = tv1_a.x; dst0[16u * (sg + 4u) + c0 + 8u] = tv1_a.y;
      device float* dst1 = z_out + ulong(first + 1u) * a.H + ob * 128u;
      dst1[16u * sg + c0] = tv0_b.x; dst1[16u * sg + c0 + 8u] = tv0_b.y;
      dst1[16u * (sg + 4u) + c0] = tv1_b.x; dst1[16u * (sg + 4u) + c0 + 8u] = tv1_b.y;
    }
    return;
  }

  // count > 2: groups of 4 rows; activations staged per 128-block in threadgroup memory.
  threadgroup uint4 tg_x4[4 * 16];
  threadgroup const short* tg_x = reinterpret_cast<threadgroup const short*>(tg_x4);
  const uint tid = sg * 32u + lane;
  for (uint p0_i = 0u; p0_i < count; p0_i += 4u) {
    const uint nr = min(4u, count - p0_i);
    float2 tv0[4], tv1[4];
    for (int r = 0; r < 4; ++r) { tv0[r] = 0.0f; tv1[r] = 0.0f; }
    for (uint lh = 0u; lh < a.owned_halves; ++lh) {
      if (tid < 64u) {
        const uint r = tid >> 4;
        tg_x4[tid] = r < nr ? reinterpret_cast<const device uint4*>(act_rot + ulong(first + p0_i + r) * (2u * row_el) + lh * 128u)[tid & 15u] : uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int2 p0[4], p1[4];
      for (int r = 0; r < 4; ++r) { p0[r] = 0; p1[r] = 0; }
      const device uint* blk = down_trellis + (ulong(e * a.owned_halves + lh) * B + ob) * 64u * NW;
      for (uint r8 = 0u; r8 < 8u; ++r8) {
        const device uint* t0 = blk + ulong(r8 * 8u + sg) * NW;
        const device uint* t1 = t0 + 4u * NW;
        ushort2 u0[4], u1[4];
        k3_pmul1x_decode_u16<3u>(t0, pl, u0);
        k3_pmul1x_decode_u16<3u>(t1, pl, u1);
        for (int r = 0; r < 4; ++r) {
          if (uint(r) < nr) {
            const threadgroup short* xp = tg_x + uint(r) * 128u + 16u * r8 + r0;
            const short2 lo = *reinterpret_cast<const threadgroup short2*>(xp);
            const short2 hi = *reinterpret_cast<const threadgroup short2*>(xp + 8);
            k3_pmul1x_fma_i16(u0, lo, hi, p0[r]);
            k3_pmul1x_fma_i16(u1, lo, hi, p1[r]);
          }
        }
      }
      for (int r = 0; r < 4; ++r) {
        if (uint(r) < nr) {
          const float sc = reinterpret_cast<const device float*>(act_rot + ulong(first + p0_i + uint(r)) * (2u * row_el) + row_el)[lh];
          tv0[r] = fma(sc, float2(p0[r]), tv0[r]);
          tv1[r] = fma(sc, float2(p1[r]), tv1[r]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < 4; ++r) {
      if (uint(r) < nr) {
        tv0[r] += simd_shuffle_xor(tv0[r], ushort(1)); tv0[r] += simd_shuffle_xor(tv0[r], ushort(2));
        tv1[r] += simd_shuffle_xor(tv1[r], ushort(1)); tv1[r] += simd_shuffle_xor(tv1[r], ushort(2));
        if ((lane & 3u) == 0u) {
          device float* dst = z_out + ulong(first + p0_i + uint(r)) * a.H + ob * 128u;
          dst[16u * sg + c0] = tv0[r].x;
          dst[16u * sg + c0 + 8u] = tv0[r].y;
          dst[16u * (sg + 4u) + c0] = tv1[r].x;
          dst[16u * (sg + 4u) + c0 + 8u] = tv1[r].y;
        }
      }
    }
  }
}

// Fast verify (rows=2..8) Shared K=2.0 Gate+Up Pass 1 (templated NR=2/4/8: compile-time scalar regs, ZERO spills, 1 DRAM pass!):
// 128 threads/TG (4 sgs x 2ct) + coalesced uint4 TG staging (256 uint4s/ib) + native int16 imad!
template <int NR>
kernel void k3_exlr8_shared_gu_v_part_t(device const short* X_rot [[buffer(0)]], device const uint* gate_trellis [[buffer(1)]],
                                        device const uint* up_trellis [[buffer(2)]], device const half* gate_su [[buffer(3)]],
                                        device const half* up_su [[buffer(4)]], device float* part [[buffer(5)]],
                                        constant Exlr8SharedArgs& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  // Grid: (I/128, 8 * row_groups, 2). tg.y = row_group * 8 + ks; each row group of NR rows runs in its own
  // threadgroups (rows 9..16 no longer re-stream the K2 weights serially inside one threadgroup).
  const uint h = tg.x;
  const uint ks = tg.y & 7u;
  const uint r_base = (tg.y >> 3) * uint(NR);
  const uint which = tg.z; // 0=gate, 1=up
  if (r_base >= a.rows) return;
  const uint B = a.H / 128u;
  constexpr uint NW = 16u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<4u> pl = PmulLane<4u>::make(lane);
  const device uint4* tbase4 = reinterpret_cast<const device uint4*>(which == 0u ? gate_trellis : up_trellis) + ulong(h) * (ulong(B) * 256u);
  const device half* tsu = which == 0u ? gate_su : up_su;

  threadgroup uint4 tg_u4[256];
  threadgroup const uint* tg_u = reinterpret_cast<threadgroup const uint*>(tg_u4);
  // This block's NR activation rows (128 int16 each), staged once per ib instead of re-read from device per k8.
  threadgroup uint4 tg_x4[NR * 16];
  threadgroup const short* tg_x = reinterpret_cast<threadgroup const short*>(tg_x4);

  float2 tv0[NR];
  float2 tv1[NR];
  for (int r = 0; r < NR; ++r) { tv0[r] = float2(0.0f); tv1[r] = float2(0.0f); }

  for (uint ib = ks; ib < B; ib += 8u) {
    tg_u4[tid] = tbase4[ulong(ib) * 256u + tid];
    tg_u4[128u + tid] = tbase4[ulong(ib) * 256u + 128u + tid];
    if (tid < uint(NR) * 16u) {
      const uint row = r_base + (tid >> 4);
      tg_x4[tid] = row < a.rows
          ? reinterpret_cast<const device uint4*>(X_rot + ulong(row) * (2u * a.H) + ib * 128u)[tid & 15u]
          : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int2 p0[NR];
    int2 p1[NR];
    for (int r = 0; r < NR; ++r) { p0[r] = int2(0); p1[r] = int2(0); }
    for (uint k8 = 0u; k8 < 8u; ++k8) {
      const threadgroup uint* t0 = tg_u + (k8 * 8u + sg) * NW;
      const threadgroup uint* t1 = tg_u + (k8 * 8u + sg + 4u) * NW;
      ushort2 u0[4];
      ushort2 u1[4];
      k3_pmul1x_decode_u16_words<4u>(t0[pl.a], pl.b0 ? t0[pl.a1] : 0u, pl, u0);
      k3_pmul1x_decode_u16_words<4u>(t1[pl.a], pl.b0 ? t1[pl.a1] : 0u, pl, u1);
      for (int r = 0; r < NR; ++r) {
        if (r_base + uint(r) < a.rows) {
          const threadgroup short* xp = tg_x + uint(r) * 128u + 16u * k8 + r0;
          const short2 lo = *reinterpret_cast<const threadgroup short2*>(xp);
          const short2 hi = *reinterpret_cast<const threadgroup short2*>(xp + 8);
          k3_pmul1x_fma_i16(u0, lo, hi, p0[r]);
          k3_pmul1x_fma_i16(u1, lo, hi, p1[r]);
        }
      }
    }
    const float su = float(tsu[ib]);
    for (int r = 0; r < NR; ++r) {
      const uint row = r_base + uint(r);
      if (row < a.rows) {
        const float xsc = reinterpret_cast<const device float*>(X_rot + ulong(row) * (2u * a.H) + a.H)[ib];
        const float sc = su * xsc;
        tv0[r] = fma(sc, float2(p0[r]), tv0[r]);
        tv1[r] = fma(sc, float2(p1[r]), tv1[r]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = 0; r < NR; ++r) {
    const uint row = r_base + uint(r);
    if (row < a.rows) {
      tv0[r] += simd_shuffle_xor(tv0[r], ushort(1)); tv0[r] += simd_shuffle_xor(tv0[r], ushort(2));
      tv1[r] += simd_shuffle_xor(tv1[r], ushort(1)); tv1[r] += simd_shuffle_xor(tv1[r], ushort(2));
      if ((lane & 3u) == 0u) {
        const ulong base = ((ulong(row) * (a.I / 128u) + h) * 16u + which * 8u + ks) * 128u;
        part[base + 16u * sg + c0] = tv0[r].x;
        part[base + 16u * sg + c0 + 8u] = tv0[r].y;
        part[base + 16u * (sg + 4u) + c0] = tv1[r].x;
        part[base + 16u * (sg + 4u) + c0 + 8u] = tv1[r].y;
      }
    }
  }
}

// Fast verify (rows=2..8) Shared K=2.0 Gate+Up Pass 2: Grid (I/128 = 48, rows, 1), TG (32, 1, 1).
kernel void k3_exlr8_shared_gu_v_epi(device const float* part [[buffer(0)]], device const half* gate_su [[buffer(1)]],
                                     device const half* up_su [[buffer(2)]], device const half* gate_svh [[buffer(3)]],
                                     device const half* up_svh [[buffer(4)]], device const half* down_suh [[buffer(5)]],
                                     device const float* x_sum [[buffer(6)]], device float* act_rot [[buffer(7)]],
                                     device float* sh_act_sum [[buffer(8)]], constant Exlr8SharedArgs& a [[buffer(9)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint row = tg.y;
  const uint B = a.H / 128u;
  const uint U = a.I / 128u;
  const ulong pbase = (ulong(row) * U + h) * (16u * 128u);
  float vg[4], vu[4], va[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    float sg_s = 0.0f, su_s = 0.0f;
    for (uint ks = 0u; ks < 8u; ++ks) {
      sg_s += part[pbase + ks * 128u + c];
      su_s += part[pbase + (8u + ks) * 128u + c];
    }
    vg[q] = sg_s;
    vu[q] = su_s;
  }
  float sg_c = 0.0f, su_c = 0.0f;
  for (uint ib = lane; ib < B; ib += 32u) {
    const float xsb = x_sum[row * B + ib];
    sg_c = fma(float(gate_su[ib]), xsb, sg_c);
    su_c = fma(float(up_su[ib]), xsb, su_c);
  }
  const float cg = simd_sum(sg_c), cu = simd_sum(su_c);
  k3_fwht128(vg, lane);
  k3_fwht128(vu, lane);
  if (lane == 0u) {
    vg[0] += cg;
    vu[0] += cu;
  }
  const uint chan_base = h * 128u;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    const float g = vg[q] * float(gate_svh[chan_base + c]) * C_MUL1_OVER_128;
    const float u = vu[q] * float(up_svh[chan_base + c]) * C_MUL1_OVER_128;
    va[q] = k3_situ(g, u, a.beta, a.lin) * float(down_suh[chan_base + c]);
  }
  if (lane == 0u) sh_act_sum[row * U + h] = (-510.0f * 16384.0f) * va[0];
  k3_fwht128(va, lane);
  const float amax = simd_max(max(max(abs(va[0]), abs(va[1])), max(abs(va[2]), abs(va[3]))));
  const float inv_s = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
  device short* arow = reinterpret_cast<device short*>(act_rot) + ulong(row) * (2u * a.I);
  for (uint q = 0u; q < 4u; ++q) arow[h * 128u + lane + 32u * q] = short(rint(va[q] * inv_s));
  if (lane == 0u) reinterpret_cast<device float*>(arow + a.I)[h] = amax * (1.0f / 32767.0f);
}

// Fast verify (rows=2..8) Shared K=2.0 Down Pass 1 (templated NR=2/4/8: compile-time scalar regs, ZERO spills, 1 DRAM pass!):
template <int NR>
kernel void k3_exlr8_shared_down_v_part_t(device const short* act_rot [[buffer(0)]], device const uint* down_trellis [[buffer(1)]],
                                          device float* part [[buffer(2)]], constant Exlr8SharedArgs& a [[buffer(3)]],
                                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // Grid: (H/128, 8 * row_groups, 1). tg.y = row_group * 8 + ks.
  const uint ob = tg.x;
  const uint ks = tg.y & 7u;
  const uint r_base = (tg.y >> 3) * uint(NR);
  if (r_base >= a.rows) return;
  const uint B = a.H / 128u;
  const uint U = a.I / 128u;
  constexpr uint NW = 16u;
  const uint r0 = 2u * (lane & 3u);
  const uint c0 = lane >> 2;
  const PmulLane<4u> pl = PmulLane<4u>::make(lane);
  const device uint4* down4 = reinterpret_cast<const device uint4*>(down_trellis);

  threadgroup uint4 tg_u4[256];
  threadgroup const uint* tg_u = reinterpret_cast<threadgroup const uint*>(tg_u4);
  threadgroup uint4 tg_x4[NR * 16];
  threadgroup const short* tg_x = reinterpret_cast<threadgroup const short*>(tg_x4);

  float2 tv0[NR];
  float2 tv1[NR];
  for (int r = 0; r < NR; ++r) { tv0[r] = float2(0.0f); tv1[r] = float2(0.0f); }

  for (uint h = ks; h < U; h += 8u) {
    const ulong blk_u4 = (ulong(h) * B + ob) * 256u;
    tg_u4[tid] = down4[blk_u4 + tid];
    tg_u4[128u + tid] = down4[blk_u4 + 128u + tid];
    if (tid < uint(NR) * 16u) {
      const uint row = r_base + (tid >> 4);
      tg_x4[tid] = row < a.rows
          ? reinterpret_cast<const device uint4*>(act_rot + ulong(row) * (2u * a.I) + h * 128u)[tid & 15u]
          : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int2 p0[NR];
    int2 p1[NR];
    for (int r = 0; r < NR; ++r) { p0[r] = int2(0); p1[r] = int2(0); }
    for (uint r8 = 0u; r8 < 8u; ++r8) {
      const threadgroup uint* t0 = tg_u + (r8 * 8u + sg) * NW;
      const threadgroup uint* t1 = tg_u + (r8 * 8u + sg + 4u) * NW;
      ushort2 u0[4];
      ushort2 u1[4];
      k3_pmul1x_decode_u16_words<4u>(t0[pl.a], pl.b0 ? t0[pl.a1] : 0u, pl, u0);
      k3_pmul1x_decode_u16_words<4u>(t1[pl.a], pl.b0 ? t1[pl.a1] : 0u, pl, u1);
      for (int r = 0; r < NR; ++r) {
        if (r_base + uint(r) < a.rows) {
          const threadgroup short* xp = tg_x + uint(r) * 128u + 16u * r8 + r0;
          const short2 lo = *reinterpret_cast<const threadgroup short2*>(xp);
          const short2 hi = *reinterpret_cast<const threadgroup short2*>(xp + 8);
          k3_pmul1x_fma_i16(u0, lo, hi, p0[r]);
          k3_pmul1x_fma_i16(u1, lo, hi, p1[r]);
        }
      }
    }
    for (int r = 0; r < NR; ++r) {
      const uint row = r_base + uint(r);
      if (row < a.rows) {
        const float sc = reinterpret_cast<const device float*>(act_rot + ulong(row) * (2u * a.I) + a.I)[h];
        tv0[r] = fma(sc, float2(p0[r]), tv0[r]);
        tv1[r] = fma(sc, float2(p1[r]), tv1[r]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = 0; r < NR; ++r) {
    const uint row = r_base + uint(r);
    if (row < a.rows) {
      tv0[r] += simd_shuffle_xor(tv0[r], ushort(1)); tv0[r] += simd_shuffle_xor(tv0[r], ushort(2));
      tv1[r] += simd_shuffle_xor(tv1[r], ushort(1)); tv1[r] += simd_shuffle_xor(tv1[r], ushort(2));
      if ((lane & 3u) == 0u) {
        const ulong base = ((ulong(row) * B + ob) * 8u + ks) * 128u;
        part[base + 16u * sg + c0] = tv0[r].x;
        part[base + 16u * sg + c0 + 8u] = tv0[r].y;
        part[base + 16u * (sg + 4u) + c0] = tv1[r].x;
        part[base + 16u * (sg + 4u) + c0 + 8u] = tv1[r].y;
      }
    }
  }
}

// Fast verify (rows=2..8) Shared K=2.0 Down Pass 2: Grid (H/128 = 56, rows, 1), TG (32, 1, 1).
template <typename OutT>
kernel void k3_exlr8_shared_down_v_epi(device const float* part [[buffer(0)]], device const half* down_sv [[buffer(1)]],
                                       device const char* signs_out [[buffer(2)]], device const float* sh_act_sum [[buffer(3)]],
                                       device OutT* Y [[buffer(4)]], constant Exlr8SharedArgs& a [[buffer(5)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint ob = tg.x;
  const uint row = tg.y;
  const uint B = a.H / 128u;
  const uint U = a.I / 128u;
  const ulong pbase = (ulong(row) * B + ob) * (8u * 128u);
  const float sv = float(down_sv[ob]) * C_MUL1_OVER_128;
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = lane + 32u * q;
    float s = 0.0f;
    for (uint ks = 0u; ks < 8u; ++ks) s += part[pbase + ks * 128u + c];
    v[q] = s;
  }
  float csum = 0.0f;
  for (uint h = lane; h < U; h += 32u) csum += sh_act_sum[row * U + h];
  const float cd = simd_sum(csum);
  k3_fwht128(v, lane);
  if (lane == 0u) v[0] += cd;
  for (uint q = 0u; q < 4u; ++q) {
    const uint col = ob * 128u + lane + 32u * q;
    Y[ulong(row) * a.y_stride + col] = OutT(v[q] * sv * float(signs_out[col]));
  }
}

// Explicit template instantiations
template [[host_name("k3_exlr8_shared_gu_v_part_r2")]] kernel void k3_exlr8_shared_gu_v_part_t<2>(
    device const short*, device const uint*, device const uint*, device const half*, device const half*,
    device float*, constant Exlr8SharedArgs&, uint3, uint, uint, uint);
template [[host_name("k3_exlr8_shared_gu_v_part_r4")]] kernel void k3_exlr8_shared_gu_v_part_t<4>(
    device const short*, device const uint*, device const uint*, device const half*, device const half*,
    device float*, constant Exlr8SharedArgs&, uint3, uint, uint, uint);
template [[host_name("k3_exlr8_shared_gu_v_part_r8")]] kernel void k3_exlr8_shared_gu_v_part_t<8>(
    device const short*, device const uint*, device const uint*, device const half*, device const half*,
    device float*, constant Exlr8SharedArgs&, uint3, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_v_part_r2")]] kernel void k3_exlr8_shared_down_v_part_t<2>(
    device const short*, device const uint*, device float*, constant Exlr8SharedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_v_part_r4")]] kernel void k3_exlr8_shared_down_v_part_t<4>(
    device const short*, device const uint*, device float*, constant Exlr8SharedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_v_part_r8")]] kernel void k3_exlr8_shared_down_v_part_t<8>(
    device const short*, device const uint*, device float*, constant Exlr8SharedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_bf16_v_epi")]] kernel void k3_exlr8_shared_down_v_epi<bfloat>(
    device const float*, device const half*, device const char*, device const float*, device bfloat*,
    constant Exlr8SharedArgs&, uint2, uint);
template [[host_name("k3_exlr8_shared_down_f32_v_epi")]] kernel void k3_exlr8_shared_down_v_epi<float>(
    device const float*, device const half*, device const char*, device const float*, device float*,
    constant Exlr8SharedArgs&, uint2, uint);
#if __METAL_VERSION__ >= 400
template [[host_name("k3_exlr8_routed_gu_r4")]] kernel void k3_exlr8_routed_gu_many<32>(
    device const float*, device const uint*, device const uint*, device const half*, device const half*,
    device const half*, device const half*, device const half*, device const uint*, device const uint*,
    device const uint*, device float*, constant Exlr8RoutedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_routed_down_r4")]] kernel void k3_exlr8_routed_down_many<32>(
    device const float*, device const uint*, device const uint*, device const uint*, device float*,
    constant Exlr8RoutedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_gu_r4")]] kernel void k3_exlr8_shared_gu_many<64>(
    device const float*, device const uint*, device const uint*, device const half*, device const half*,
    device const half*, device const half*, device const half*, device float*, constant Exlr8SharedArgs&,
    uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_bf16_r4")]] kernel void k3_exlr8_shared_down_many<bfloat, 64>(
    device const float*, device const uint*, device const half*, device const char*, device bfloat*,
    constant Exlr8SharedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_f32_r4")]] kernel void k3_exlr8_shared_down_many<float, 64>(
    device const float*, device const uint*, device const half*, device const char*, device float*,
    constant Exlr8SharedArgs&, uint2, uint, uint, uint);
#else
template [[host_name("k3_exlr8_routed_gu_r4")]] kernel void k3_exlr8_routed_gu_many<16>(
    device const float*, device const uint*, device const uint*, device const half*, device const half*,
    device const half*, device const half*, device const half*, device const uint*, device const uint*,
    device const uint*, device float*, constant Exlr8RoutedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_routed_down_r4")]] kernel void k3_exlr8_routed_down_many<16>(
    device const float*, device const uint*, device const uint*, device const uint*, device float*,
    constant Exlr8RoutedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_gu_r4")]] kernel void k3_exlr8_shared_gu_many<16>(
    device const float*, device const uint*, device const uint*, device const half*, device const half*,
    device const half*, device const half*, device const half*, device float*, constant Exlr8SharedArgs&,
    uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_bf16_r4")]] kernel void k3_exlr8_shared_down_many<bfloat, 16>(
    device const float*, device const uint*, device const half*, device const char*, device bfloat*,
    constant Exlr8SharedArgs&, uint2, uint, uint, uint);
template [[host_name("k3_exlr8_shared_down_f32_r4")]] kernel void k3_exlr8_shared_down_many<float, 16>(
    device const float*, device const uint*, device const half*, device const char*, device float*,
    constant Exlr8SharedArgs&, uint2, uint, uint, uint);
#endif
template [[host_name("k3_exlr8_shared_down_bf16_r1_epi")]] kernel void k3_exlr8_shared_down_r1_epi<bfloat>(
    device const float*, device const half*, device const char*, device const float*, device bfloat*,
    constant Exlr8SharedArgs&, uint, uint);
template [[host_name("k3_exlr8_shared_down_f32_r1_epi")]] kernel void k3_exlr8_shared_down_r1_epi<float>(
    device const float*, device const half*, device const char*, device const float*, device float*,
    constant Exlr8SharedArgs&, uint, uint);

template [[host_name("k3_exlr8_routed_combine_bf16")]] kernel void k3_exlr8_routed_combine<bfloat>(
    device const float*, device const uint*, device const uint*, device const float*, device const half*,
    device const char*, device const float*, device bfloat*, constant uint4&, uint, uint2);
template [[host_name("k3_exlr8_routed_combine_f32")]] kernel void k3_exlr8_routed_combine<float>(
    device const float*, device const uint*, device const uint*, device const float*, device const half*,
    device const char*, device const float*, device float*, constant uint4&, uint, uint2);
