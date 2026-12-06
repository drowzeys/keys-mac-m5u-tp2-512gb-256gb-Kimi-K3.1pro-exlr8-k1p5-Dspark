// Row kernels around the layers: attention residuals fused with the residual add and Kimi's RMS norm, router, argmax.
#include "kimi_common.h"

constant constexpr uint TG = 256;
constant constexpr uint MAXE = 10;

// Threadgroup sum of one value a thread, in a fixed order: simd_sum, then the simdgroups' sums in index order.
inline float k3_tg_sum(float v, threadgroup float* part, uint sg, uint lane) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = 0; i < TG / 32; ++i) s += part[i];
  return s;
}

struct ResArgs {
  uint D, rows, blocks, flags;
  float eps;
};

constant constexpr uint RES_DELTA = 1, RES_PREFIX = 2, RES_APPEND = 4;

// prefix = bf16(prefix + delta) (or delta), attention residual over [blocks, prefix], then KimiRMSNorm into out.
// Vectorized 128-bit uint4 (8 bf16s/load) with 512 threads (<=2 iters/thread!) and simd_sum TG reduction.
kernel void k3_res_norm(device bfloat* P [[buffer(0)]], device const bfloat* delta [[buffer(1)]],
                        device bfloat* B [[buffer(2)]], device const bfloat* w_norm [[buffer(3)]],
                        device const bfloat* w_proj [[buffer(4)]], device const bfloat* w_out [[buffer(5)]],
                        device bfloat* out [[buffer(6)]], constant ResArgs& a [[buffer(7)]],
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint RTG = 512u;
  constexpr uint RNSG = RTG / 32u;
  const uint D = a.D, D8 = D >> 3, nb = a.blocks;
  device uint4* p8 = reinterpret_cast<device uint4*>(P + ulong(row) * D);
  device const uint4* d8 = reinterpret_cast<device const uint4*>(delta + ulong(row) * D);
  device uint4* B8 = reinterpret_cast<device uint4*>(B);
  device const uint4* wn8 = reinterpret_cast<device const uint4*>(w_norm);
  device const uint4* wp8 = reinterpret_cast<device const uint4*>(w_proj);
  device const uint4* wo8 = reinterpret_cast<device const uint4*>(w_out);
  device uint4* out8 = reinterpret_cast<device uint4*>(out + ulong(row) * D);
  const ulong plane8 = ulong(a.rows) * D8;
  const ulong row8 = ulong(row) * D8;

  float sq[MAXE], dot[MAXE];
  for (uint e = 0u; e <= nb; ++e) sq[e] = dot[e] = 0.0f;
  float4 pv0[2], pv1[2];
  uint n = 0u;
  for (uint i = t; i < D8; i += RTG, ++n) {
    float4 v0 = float4(0.0f), v1 = float4(0.0f);
    if (a.flags & RES_PREFIX) {
      const uint4 pu = p8[i];
      v0 = k3_bf16x4(pu.xy);
      v1 = k3_bf16x4(pu.zw);
    }
    if (a.flags & RES_DELTA) {
      const uint4 du = d8[i];
      const float4 dv0 = k3_bf16x4(du.xy), dv1 = k3_bf16x4(du.zw);
      v0 = (a.flags & RES_PREFIX) ? float4(bfloat4(v0 + dv0)) : dv0;
      v1 = (a.flags & RES_PREFIX) ? float4(bfloat4(v1 + dv1)) : dv1;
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

// Same as k3_res_norm, also writing the pre-RMSNorm AttnRes hidden state hs (bf16) into tap_out[row, tap_idx * D ..].
kernel void k3_res_norm_tap(device bfloat* P [[buffer(0)]], device const bfloat* delta [[buffer(1)]],
                            device bfloat* B [[buffer(2)]], device const bfloat* w_norm [[buffer(3)]],
                            device const bfloat* w_proj [[buffer(4)]], device const bfloat* w_out [[buffer(5)]],
                            device bfloat* out [[buffer(6)]], device bfloat* tap_out [[buffer(7)]],
                            constant ResArgs& a [[buffer(8)]], constant uint2& tap_info [[buffer(9)]],
                            uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint RTG = 512u;
  constexpr uint RNSG = RTG / 32u;
  const uint D = a.D, D8 = D >> 3, nb = a.blocks;
  device uint4* p8 = reinterpret_cast<device uint4*>(P + ulong(row) * D);
  device const uint4* d8 = reinterpret_cast<device const uint4*>(delta + ulong(row) * D);
  device uint4* B8 = reinterpret_cast<device uint4*>(B);
  device const uint4* wn8 = reinterpret_cast<device const uint4*>(w_norm);
  device const uint4* wp8 = reinterpret_cast<device const uint4*>(w_proj);
  device const uint4* wo8 = reinterpret_cast<device const uint4*>(w_out);
  device uint4* out8 = reinterpret_cast<device uint4*>(out + ulong(row) * D);
  device uint4* tap8 = reinterpret_cast<device uint4*>(tap_out + (ulong(row) * tap_info.y + tap_info.x) * D);
  const ulong plane8 = ulong(a.rows) * D8;
  const ulong row8 = ulong(row) * D8;

  float sq[MAXE], dot[MAXE];
  for (uint e = 0u; e <= nb; ++e) sq[e] = dot[e] = 0.0f;
  float4 pv0[2], pv1[2];
  uint n = 0u;
  for (uint i = t; i < D8; i += RTG, ++n) {
    float4 v0 = float4(0.0f), v1 = float4(0.0f);
    if (a.flags & RES_PREFIX) {
      const uint4 pu = p8[i];
      v0 = k3_bf16x4(pu.xy);
      v1 = k3_bf16x4(pu.zw);
    }
    if (a.flags & RES_DELTA) {
      const uint4 du = d8[i];
      const float4 dv0 = k3_bf16x4(du.xy), dv1 = k3_bf16x4(du.zw);
      v0 = (a.flags & RES_PREFIX) ? float4(bfloat4(v0 + dv0)) : dv0;
      v1 = (a.flags & RES_PREFIX) ? float4(bfloat4(v1 + dv1)) : dv1;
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
    tap8[i] = uint4(as_type<uint>(bfloat2(h0.xy)), as_type<uint>(bfloat2(h0.zw)),
                    as_type<uint>(bfloat2(h1.xy)), as_type<uint>(bfloat2(h1.zw)));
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

struct NormArgs {
  uint D, x_stride, y_stride;
  float eps;
};

// KimiRMSNorm on a row: bf16(w * bf16(x * rsqrt(mean(x^2) + eps))).
kernel void k3_rms_norm(device const bfloat* X [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                        device bfloat* Y [[buffer(2)]], constant NormArgs& a [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[TG / 32];
  device const bfloat* x = X + row * a.x_stride;
  float ss = 0.0f;
  for (uint i = t; i < a.D; i += TG) ss = fma(float(x[i]), float(x[i]), ss);
  const float r = precise::rsqrt(k3_tg_sum(ss, part, sg, lane) / float(a.D) + a.eps);
  for (uint i = t; i < a.D; i += TG) Y[row * a.y_stride + i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * r)));
}

// out = bf16(a + b), four values a thread.
kernel void k3_add2(device const uint2* x [[buffer(0)]], device const uint2* y [[buffer(1)]],
                    device uint2* out [[buffer(2)]], constant uint& n4 [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  const float4 s = k3_bf16x4(x[i]) + k3_bf16x4(y[i]);
  out[i] = uint2(as_type<uint>(bfloat2(s.xy)), as_type<uint>(bfloat2(s.zw)));
}

// Embedding rows by token id (bf16 copy, 8 bytes a thread).
kernel void k3_embed(device const uint* ids [[buffer(0)]], device const uint2* table [[buffer(1)]],
                     device uint2* out [[buffer(2)]], constant uint& D [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
  const uint q = D / 4;
  if (gid.x < q) out[gid.y * q + gid.x] = table[ids[gid.y] * q + gid.x];
}

struct RouteArgs {
  uint experts, topk;
};

// Sigmoid router: top-k of score + bias (ties to the lower id) in rank order, weights renormalised in rank order.
kernel void k3_router(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                      constant RouteArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float s_val[1024];
  threadgroup float best_v[32];
  threadgroup uint best_i[32];
  threadgroup uint chosen[32];
  for (uint e = t; e < a.experts; e += nt) s_val[e] = k3_sigmoid(logits[row * a.experts + e]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float c = t < a.experts ? s_val[t] + bias[t] : -INFINITY;
  for (uint k = 0; k < a.topk; ++k) {
    float v = c;
    uint i = t;
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(v, off);
      const uint oi = simd_shuffle_down(i, off);
      if (ov > v || (ov == v && oi < i)) v = ov, i = oi;
    }
    if (lane == 0) best_v[sg] = v, best_i[sg] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float bv = best_v[0];
      uint bi = best_i[0];
      for (uint g = 1; g < (nt + 31) / 32; ++g)
        if (best_v[g] > bv || (best_v[g] == bv && best_i[g] < bi)) bv = best_v[g], bi = best_i[g];
      chosen[k] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == chosen[k]) c = -INFINITY;
  }
  if (t == 0) {
    float z = 0.0f;
    for (uint k = 0; k < a.topk; ++k) z += s_val[chosen[k]];
    z += 1e-20f;
    for (uint k = 0; k < a.topk; ++k) {
      ids[row * a.topk + k] = chosen[k];
      weights[row * a.topk + k] = s_val[chosen[k]] / z;
    }
  }
}

// Fast decode (rows==1) fused sigmoid top-k router + expert plan (256 threads = 4 experts/thread, ZERO register spill!).
// Supports up to 4*256 = 1024 experts (Kimi K3.1 has 896 experts!). Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void k3_router_plan_r1(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                              device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                              device uint* slots [[buffer(4)]], device uint* nslots [[buffer(5)]],
                              device uint* pairs [[buffer(6)]], device uint* where [[buffer(7)]],
                              constant RouteArgs& a [[buffer(8)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  float sv[4], sc[4];
  uint ei[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint e = tid + 256u * j;
    ei[j] = e;
    if (e < a.experts) {
      sv[j] = k3_sigmoid(logits[e]);
      sc[j] = sv[j] + bias[e];
    } else {
      sv[j] = 0.0f;
      sc[j] = -INFINITY;
    }
  }
  threadgroup float sg_v[8], sg_s[8];
  threadgroup uint sg_i[8];
  uint my_id = 0u;
  float my_s = 0.0f;

  for (uint k = 0u; k < a.topk; ++k) {
    float v = sc[0], s = sv[0];
    uint idx = ei[0];
    for (uint j = 1u; j < 4u; ++j) {
      if (sc[j] > v || (sc[j] == v && ei[j] < idx)) {
        v = sc[j];
        s = sv[j];
        idx = ei[j];
      }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(v, off);
      const float os = simd_shuffle_down(s, off);
      const uint oi = simd_shuffle_down(idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        s = os;
        idx = oi;
      }
    }
    if (lane == 0u) {
      sg_v[sg] = v;
      sg_s[sg] = s;
      sg_i[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bv = sg_v[0], bs = sg_s[0];
    uint bi = sg_i[0];
    for (uint g = 1u; g < 8u; ++g) {
      if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
        bv = sg_v[g];
        bs = sg_s[g];
        bi = sg_i[g];
      }
    }
    if (tid == k) {
      my_id = bi;
      my_s = bs;
    }
    for (uint j = 0u; j < 4u; ++j) {
      if (ei[j] == bi) sc[j] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u) {
    const float z = simd_sum(lane < a.topk ? my_s : 0.0f) + 1e-20f;
    if (lane < a.topk) {
      ids[lane] = my_id;
      weights[lane] = my_s / z;
      slots[3u * lane] = my_id;
      slots[3u * lane + 1u] = lane;
      slots[3u * lane + 2u] = 1u;
      pairs[lane] = lane;
      where[lane] = lane;
    }
    if (lane == 0u) nslots[0] = a.topk;
  }
}

struct RouteManyArgs {
  uint experts;
  uint topk;
  uint rows;
  uint pad;
};

// Fast parallel top-k router for rows=2..8 (1 TG of 256 threads per row = 4 experts/thread, ZERO spill!).
// Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void k3_route_topk_fast(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                               device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                               constant RouteArgs& a [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  device const float* rl = logits + ulong(row) * a.experts;
  float sv[4], sc[4];
  uint ei[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint e = tid + 256u * j;
    ei[j] = e;
    if (e < a.experts) {
      sv[j] = k3_sigmoid(rl[e]);
      sc[j] = sv[j] + bias[e];
    } else {
      sv[j] = 0.0f;
      sc[j] = -INFINITY;
    }
  }
  threadgroup float sg_v[8], sg_s[8];
  threadgroup uint sg_i[8];
  uint my_id = 0u;
  float my_s = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    float v = sc[0], s = sv[0];
    uint idx = ei[0];
    for (uint j = 1u; j < 4u; ++j) {
      if (sc[j] > v || (sc[j] == v && ei[j] < idx)) {
        v = sc[j];
        s = sv[j];
        idx = ei[j];
      }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(v, off);
      const float os = simd_shuffle_down(s, off);
      const uint oi = simd_shuffle_down(idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        s = os;
        idx = oi;
      }
    }
    if (lane == 0u) {
      sg_v[sg] = v;
      sg_s[sg] = s;
      sg_i[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bv = sg_v[0], bs = sg_s[0];
    uint bi = sg_i[0];
    for (uint g = 1u; g < 8u; ++g) {
      if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
        bv = sg_v[g];
        bs = sg_s[g];
        bi = sg_i[g];
      }
    }
    if (tid == k) {
      my_id = bi;
      my_s = bs;
    }
    for (uint j = 0u; j < 4u; ++j) {
      if (ei[j] == bi) sc[j] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u) {
    const float z = simd_sum(lane < a.topk ? my_s : 0.0f) + 1e-20f;
    if (lane < a.topk) {
      ids[row * a.topk + lane] = my_id;
      weights[row * a.topk + lane] = my_s / z;
    }
  }
}

// Fast verify (rows=2..8) O(pairs<=128) expert grouping after parallel k3_route_topk_fast!
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void k3_router_plan_many(device const uint* ids [[buffer(0)]],
                                device uint* slots [[buffer(1)]], device uint* nslots [[buffer(2)]],
                                device uint* pairs [[buffer(3)]], device uint* where [[buffer(4)]],
                                constant RouteManyArgs& a [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup short tg_head[896];
  threadgroup short tg_next[128];
  threadgroup ushort tg_slot_e[128];

  for (uint e = tid; e < a.experts; e += 128u) tg_head[e] = -1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint total = a.rows * a.topk;
    uint ns = 0u;
    for (uint p = 0u; p < total; ++p) {
      const uint e = ids[p];
      const short h = tg_head[e];
      if (h < 0) {
        tg_slot_e[ns] = ushort(e);
        ns++;
      }
      tg_next[p] = h;
      tg_head[e] = short(p);
    }
    uint out_pos = 0u;
    for (uint s = 0u; s < ns; ++s) {
      const uint e = tg_slot_e[s];
      const uint first = out_pos;
      uint cnt = 0u;
      for (short cur = tg_head[e]; cur >= 0; cur = tg_next[cur]) {
        const uint p = uint(cur);
        pairs[out_pos] = p;
        where[p] = out_pos;
        out_pos++;
        cnt++;
      }
      slots[3u * s] = e;
      slots[3u * s + 1u] = first;
      slots[3u * s + 2u] = cnt;
    }
    nslots[0] = ns;
  }
}

// Fused verify (rows=2..8) top-k router + O(pairs<=128) expert planner in ONE 256-thread TG (8 sgs = 1 sg per row)!
// Eliminates 92 launches + 92 full-GPU barriers across all MoE layers!
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void k3_router_plan_v(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                             device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                             device uint* slots [[buffer(4)]], device uint* nslots [[buffer(5)]],
                             device uint* pairs [[buffer(6)]], device uint* where [[buffer(7)]],
                             constant RouteManyArgs& a [[buffer(8)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup short tg_head[896];
  threadgroup short tg_next[128];
  threadgroup ushort tg_slot_e[128];
  threadgroup ushort tg_ids[128];

  for (uint e = tid; e < a.experts; e += 256u) tg_head[e] = -1;

  // Each simdgroup sg < a.rows independently finds top-k over a.experts (28 experts/lane, ZERO TG barriers!).
  if (sg < a.rows) {
    device const float* rl = logits + ulong(sg) * a.experts;
    float sv[28], sc[28];
    uint ei[28];
    for (uint j = 0u; j < 28u; ++j) {
      const uint e = lane + 32u * j;
      ei[j] = e;
      if (e < a.experts) {
        sv[j] = k3_sigmoid(rl[e]);
        sc[j] = sv[j] + bias[e];
      } else {
        sv[j] = 0.0f;
        sc[j] = -INFINITY;
      }
    }
    uint my_id = 0u;
    float my_s = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
      float v = sc[0], s = sv[0];
      uint idx = ei[0];
      for (uint j = 1u; j < 28u; ++j) {
        if (sc[j] > v || (sc[j] == v && ei[j] < idx)) {
          v = sc[j];
          s = sv[j];
          idx = ei[j];
        }
      }
      for (ushort off = 16; off >= 1; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const float os = simd_shuffle_down(s, off);
        const uint oi = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oi < idx)) {
          v = ov;
          s = os;
          idx = oi;
        }
      }
      const uint bi = simd_broadcast(idx, ushort(0));
      const float bs = simd_broadcast(s, ushort(0));
      if (lane == k) {
        my_id = bi;
        my_s = bs;
      }
      for (uint j = 0u; j < 28u; ++j) {
        if (ei[j] == bi) sc[j] = -INFINITY;
      }
    }
    const float z = simd_sum(lane < a.topk ? my_s : 0.0f) + 1e-20f;
    if (lane < a.topk) {
      const uint p = sg * a.topk + lane;
      ids[p] = my_id;
      weights[p] = my_s / z;
      tg_ids[p] = ushort(my_id);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint total = a.rows * a.topk;
    uint ns = 0u;
    for (uint p = 0u; p < total; ++p) {
      const uint e = tg_ids[p];
      const short h = tg_head[e];
      if (h < 0) {
        tg_slot_e[ns] = ushort(e);
        ns++;
      }
      tg_next[p] = h;
      tg_head[e] = short(p);
    }
    uint out_pos = 0u;
    for (uint s = 0u; s < ns; ++s) {
      const uint e = tg_slot_e[s];
      const uint first = out_pos;
      uint cnt = 0u;
      for (short cur = tg_head[e]; cur >= 0; cur = tg_next[cur]) {
        const uint p = uint(cur);
        pairs[out_pos] = p;
        where[p] = out_pos;
        out_pos++;
        cnt++;
      }
      slots[3u * s] = e;
      slots[3u * s + 1u] = first;
      slots[3u * s + 2u] = cnt;
    }
    nslots[0] = ns;
  }
}

// Greedy token: the largest bf16 logit of a row, ties to the lower id.
kernel void k3_argmax(device const bfloat* logits [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant uint& V [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[TG / 32];
  threadgroup uint bi[TG / 32];
  float v = -INFINITY;
  uint i = 0;
  for (uint k = t; k < V; k += TG) {
    const float x = float(logits[row * V + k]);
    if (x > v) v = x, i = k;
  }
  for (ushort off = 16; off >= 1; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(i, off);
    if (ov > v || (ov == v && oi < i)) v = ov, i = oi;
  }
  if (lane == 0) bv[sg] = v, bi[sg] = i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    for (uint g = 1; g < TG / 32; ++g)
      if (bv[g] > v || (bv[g] == v && bi[g] < i)) v = bv[g], i = bi[g];
    out[row] = i;
  }
}
