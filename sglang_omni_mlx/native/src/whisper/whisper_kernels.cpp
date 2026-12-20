// SPDX-License-Identifier: Apache-2.0
#include "whisper/whisper_kernels.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace whisper {

namespace mx = mlx::core;

namespace {

constexpr const char *kWhisperMetalHeader = R"(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float whisper_erf(float x) {
  float ax = metal::abs(x);
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t -
                 0.284496736f) * t + 0.254829592f) * t;
  float y = 1.0f - poly * metal::exp(-ax * ax);
  return (x >= 0.0f) ? y : -y;
}

inline float whisper_gelu(float x) {
  return 0.5f * x * (1.0f + whisper_erf(x * 0.7071067811865475f));
}

inline short2 whisper_mma_coord(uint sg_lane) {
  const short qid = static_cast<short>(sg_lane) / 4;
  const short fm = (qid & 4) + ((static_cast<short>(sg_lane) / 2) % 4);
  const short fn = (qid & 2) * 2 + (static_cast<short>(sg_lane) % 2) * 2;
  return short2(fn, fm);
}

inline void whisper_mma_f32(thread float2 &d, float2 a, float2 b, float2 c) {
  simdgroup_float8x8 ma;
  simdgroup_float8x8 mb;
  simdgroup_float8x8 mc;
  ma.thread_elements()[0] = a.x;
  ma.thread_elements()[1] = a.y;
  mb.thread_elements()[0] = b.x;
  mb.thread_elements()[1] = b.y;
  mc.thread_elements()[0] = c.x;
  mc.thread_elements()[1] = c.y;
  simdgroup_multiply_accumulate(mc, ma, mb, mc);
  d.x = mc.thread_elements()[0];
  d.y = mc.thread_elements()[1];
}
)";

const mx::fast::CustomKernelFunction &SplitQkvHeads64Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_split_qkv_heads64", {"qkv"}, {"q_out", "k_out", "v_out"},
      R"(
        // 16 lanes per token (half4 each = 64 dims) -> 2 tokens per simdgroup,
        // 8 tokens per 128-thread TG (8x fewer threadgroups on S = 1500).
        uint tid = thread_index_in_threadgroup;
        uint sub = tid & 15;
        uint local_tok = tid >> 4;
        uint token = threadgroup_position_in_grid.y * 8 + local_tok;
        uint seq_len = uint(qkv_shape[1]);
        if (token >= seq_len) {
          return;
        }
        uint b_head = threadgroup_position_in_grid.z;
        uint h_total = uint(HEADS);
        uint batch = b_head / (3 * h_total);
        uint head_global = b_head - batch * (3 * h_total);
        uint dim = h_total * 64;
        uint d0 = sub * 4;
        uint row_base = (batch * seq_len + token) * (3 * dim);
        if (head_global < h_total) {
          uint in_off = row_base + head_global * 64 + d0;
          uint out_off = ((batch * h_total + head_global) * seq_len + token) * 64 + d0;
          *(device metal::vec<T, 4> *)(q_out + out_off) =
              *(const device metal::vec<T, 4> *)(qkv + in_off);
        } else if (head_global < 2 * h_total) {
          uint head = head_global - h_total;
          uint in_off = row_base + dim + head * 64 + d0;
          uint out_off = ((batch * h_total + head) * seq_len + token) * 64 + d0;
          *(device metal::vec<T, 4> *)(k_out + out_off) =
              *(const device metal::vec<T, 4> *)(qkv + in_off);
        } else {
          uint head = head_global - 2 * h_total;
          uint in_off = row_base + 2 * dim + head * 64 + d0;
          uint out_off = ((batch * h_total + head) * seq_len + token) * 64 + d0;
          *(device metal::vec<T, 4> *)(v_out + out_off) =
              *(const device metal::vec<T, 4> *)(qkv + in_off);
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &SplitCrossKvHeads64Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_split_cross_kv_heads64", {"kv"}, {"k_out", "v_out"},
      R"(
        uint tid = thread_index_in_threadgroup;
        uint sub = tid & 15;
        uint local_tok = tid >> 4;
        uint token = threadgroup_position_in_grid.y * 8 + local_tok;
        uint seq_len = uint(kv_shape[1]);
        if (token >= seq_len) {
          return;
        }
        uint b_head = threadgroup_position_in_grid.z;
        uint h_total = uint(HEADS);
        uint batch = b_head / (2 * h_total);
        uint head_global = b_head - batch * (2 * h_total);
        uint dim = h_total * 64;
        uint d0 = sub * 4;
        uint row_base = (batch * seq_len + token) * (2 * dim);
        if (head_global < h_total) {
          uint in_off = row_base + head_global * 64 + d0;
          uint out_off = ((batch * h_total + head_global) * seq_len + token) * 64 + d0;
          *(device metal::vec<T, 4> *)(k_out + out_off) =
              *(const device metal::vec<T, 4> *)(kv + in_off);
        } else {
          uint head = head_global - h_total;
          uint in_off = row_base + dim + head * 64 + d0;
          uint out_off = ((batch * h_total + head) * seq_len + token) * 64 + d0;
          *(device metal::vec<T, 4> *)(v_out + out_off) =
              *(const device metal::vec<T, 4> *)(kv + in_off);
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &SplitCrossKvInt864Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_split_cross_kv_int8_64", {"kv"}, {"k_q", "k_s", "v_q", "v_s"},
      R"(
        // 16 lanes per token (half4 each = 64 dims) -> 2 tokens per simdgroup,
        // 8 tokens per 128-thread TG; 4-step xor reduction for per-token amax.
        uint tid = thread_index_in_threadgroup;
        uint sub = tid & 15;
        uint local_tok = tid >> 4;
        uint token = threadgroup_position_in_grid.y * 8 + local_tok;
        uint seq_len = uint(kv_shape[1]);
        if (token >= seq_len) {
          return;
        }
        uint b_head = threadgroup_position_in_grid.z;
        uint h_total = uint(HEADS);
        uint batch = b_head / (2 * h_total);
        uint head_global = b_head - batch * (2 * h_total);
        uint dim = h_total * 64;
        uint d0 = sub * 4;
        uint row_base = (batch * seq_len + token) * (2 * dim);
        bool is_key = (head_global < h_total);
        uint head = is_key ? head_global : (head_global - h_total);
        uint in_off = row_base + (is_key ? 0 : dim) + head * 64 + d0;
        half4 hv = *(const device half4 *)(kv + in_off);
        float4 fv = float4(hv);
        float amax = max(max(metal::abs(fv.x), metal::abs(fv.y)),
                         max(metal::abs(fv.z), metal::abs(fv.w)));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        amax = max(amax, simd_shuffle_xor(amax, 8));
        float scale = max(amax, 1e-6f) * (1.0f / 127.0f);
        half h_scale = half(scale);
        float inv_scale = 1.0f / float(h_scale);
        float4 qf = clamp(rint(fv * inv_scale), -127.0f, 127.0f);
        char4 qv = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
        uint s_idx = (batch * h_total + head) * seq_len + token;
        uint q_off = s_idx * 64 + d0;
        if (is_key) {
          *(device char4 *)(k_q + q_off) = qv;
          if (sub == 0) {
            k_s[s_idx] = h_scale;
          }
        } else {
          *(device char4 *)(v_q + q_off) = qv;
          if (sub == 0) {
            v_s[s_idx] = h_scale;
          }
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &SelfSdpaM164Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_self_sdpa_m1_64", {"q", "k_cache", "v_cache", "params"}, {"out"},
      R"(
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint bh = threadgroup_position_in_grid.y;

        uint H = uint(k_cache_shape[1]);
        uint cap = uint(k_cache_shape[2]);
        uint valid_len = uint(params[0]);
        float scale = params[1];

        uint sub = lane & 7;
        uint slot = lane >> 3;
        uint d0 = sub * 8;

        uint q_off = bh * 64 + d0;
        float4 qf0 = float4(float(q[q_off]), float(q[q_off + 1]),
                            float(q[q_off + 2]), float(q[q_off + 3])) * scale;
        float4 qf1 = float4(float(q[q_off + 4]), float(q[q_off + 5]),
                            float(q[q_off + 6]), float(q[q_off + 7])) * scale;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        uint kv_base = bh * cap * 64 + d0;
        for (uint t = sg * 4 + slot; t < valid_len; t += 16) {
          uint off = kv_base + t * 64;
          float4 kf0 = float4(float(k_cache[off]), float(k_cache[off + 1]),
                              float(k_cache[off + 2]), float(k_cache[off + 3]));
          float4 kf1 = float4(float(k_cache[off + 4]), float(k_cache[off + 5]),
                              float(k_cache[off + 6]), float(k_cache[off + 7]));
          float4 vf0 = float4(float(v_cache[off]), float(v_cache[off + 1]),
                              float(v_cache[off + 2]), float(v_cache[off + 3]));
          float4 vf1 = float4(float(v_cache[off + 4]), float(v_cache[off + 5]),
                              float(v_cache[off + 6]), float(v_cache[off + 7]));
          float qk = metal::dot(qf0, kf0) + metal::dot(qf1, kf1);
          qk += simd_shuffle_xor(qk, 1);
          qk += simd_shuffle_xor(qk, 2);
          qk += simd_shuffle_xor(qk, 4);
          float nm = max(m_max, qk);
          float a = metal::fast::exp(m_max - nm);
          float b = metal::fast::exp(qk - nm);
          l_sum = l_sum * a + b;
          o0 = o0 * a + b * vf0;
          o1 = o1 * a + b * vf1;
          m_max = nm;
        }

        for (ushort xor_mask = 8; xor_mask <= 16; xor_mask <<= 1) {
          float m_other = simd_shuffle_xor(m_max, xor_mask);
          float l_other = simd_shuffle_xor(l_sum, xor_mask);
          float4 o0_other = simd_shuffle_xor(o0, xor_mask);
          float4 o1_other = simd_shuffle_xor(o1, xor_mask);
          float nm = max(m_max, m_other);
          float wa = metal::fast::exp(m_max - nm);
          float wb = metal::fast::exp(m_other - nm);
          m_max = nm;
          l_sum = l_sum * wa + l_other * wb;
          o0 = o0 * wa + o0_other * wb;
          o1 = o1 * wa + o1_other * wb;
        }

        threadgroup float sh_m[4];
        threadgroup float sh_l[4];
        threadgroup float4 sh_o0[4 * 8];
        threadgroup float4 sh_o1[4 * 8];
        if (slot == 0) {
          if (sub == 0) {
            sh_m[sg] = m_max;
            sh_l[sg] = l_sum;
          }
          sh_o0[sg * 8 + sub] = o0;
          sh_o1[sg * 8 + sub] = o1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && slot == 0) {
          float gmax = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
          float gl = 0.0f;
          float4 go0 = float4(0.0f);
          float4 go1 = float4(0.0f);
          for (uint s = 0; s < 4; ++s) {
            float w = metal::fast::exp(sh_m[s] - gmax);
            gl += sh_l[s] * w;
            go0 += sh_o0[s * 8 + sub] * w;
            go1 += sh_o1[s * 8 + sub] * w;
          }
          float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
          go0 *= inv_l;
          go1 *= inv_l;
          out[q_off + 0] = T(go0.x);
          out[q_off + 1] = T(go0.y);
          out[q_off + 2] = T(go0.z);
          out[q_off + 3] = T(go0.w);
          out[q_off + 4] = T(go1.x);
          out[q_off + 5] = T(go1.y);
          out[q_off + 6] = T(go1.z);
          out[q_off + 7] = T(go1.w);
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &CrossSdpaM1Int8Pass1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_cross_m1_int8_p1", {"q", "kq", "ks", "vq", "vs", "scale_arr"},
      {"part_o", "part_ml"},
      R"(
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint split = threadgroup_position_in_grid.y;
        uint bh = threadgroup_position_in_grid.z;

        uint L = uint(kq_shape[2]);
        float scale = scale_arr[0];

        uint sub = lane & 7;
        uint slot = lane >> 3;
        uint d0 = sub * 8;

        uint q_off = bh * 64 + d0;
        half4 qh0 = *(const device half4 *)(q + q_off);
        half4 qh1 = *(const device half4 *)(q + q_off + 4);
        // Scale by log2(e) so inner loop uses 1-cycle hardware exp2.
        float scale_log2 = scale * 1.4426950408889634f;
        float4 qf0 = float4(qh0) * scale_log2;
        float4 qf1 = float4(qh1) * scale_log2;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        uint chunk = (L + SPLITS - 1) / SPLITS;
        uint t_start = split * chunk;
        uint t_end = min(t_start + chunk, L);
        uint kv_base = bh * L * 64 + d0;
        uint s_base = bh * L;

        for (uint t = t_start + sg * 4 + slot; t < t_end; t += 16) {
          uint off = kv_base + t * 64;
          char4 kc0 = *(const device char4 *)(kq + off);
          char4 kc1 = *(const device char4 *)(kq + off + 4);
          char4 vc0 = *(const device char4 *)(vq + off);
          char4 vc1 = *(const device char4 *)(vq + off + 4);
          float k_sc = float(ks[s_base + t]);
          float v_sc = float(vs[s_base + t]);
          float qk = (metal::dot(qf0, float4(kc0)) + metal::dot(qf1, float4(kc1))) * k_sc;
          qk += simd_shuffle_xor(qk, 1);
          qk += simd_shuffle_xor(qk, 2);
          qk += simd_shuffle_xor(qk, 4);
          float nm = max(m_max, qk);
          float a = metal::fast::exp2(m_max - nm);
          float b = metal::fast::exp2(qk - nm);
          float bv = b * v_sc;
          l_sum = l_sum * a + b;
          o0 = o0 * a + bv * float4(vc0);
          o1 = o1 * a + bv * float4(vc1);
          m_max = nm;
        }

        for (ushort xor_mask = 8; xor_mask <= 16; xor_mask <<= 1) {
          float m_other = simd_shuffle_xor(m_max, xor_mask);
          float l_other = simd_shuffle_xor(l_sum, xor_mask);
          float4 o0_other = simd_shuffle_xor(o0, xor_mask);
          float4 o1_other = simd_shuffle_xor(o1, xor_mask);
          float nm = max(m_max, m_other);
          float wa = metal::fast::exp2(m_max - nm);
          float wb = metal::fast::exp2(m_other - nm);
          m_max = nm;
          l_sum = l_sum * wa + l_other * wb;
          o0 = o0 * wa + o0_other * wb;
          o1 = o1 * wa + o1_other * wb;
        }

        threadgroup float sh_m[4];
        threadgroup float sh_l[4];
        threadgroup float4 sh_o0[4 * 8];
        threadgroup float4 sh_o1[4 * 8];
        if (slot == 0) {
          if (sub == 0) {
            sh_m[sg] = m_max;
            sh_l[sg] = l_sum;
          }
          sh_o0[sg * 8 + sub] = o0;
          sh_o1[sg * 8 + sub] = o1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && slot == 0) {
          float gmax = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
          float gl = 0.0f;
          float4 go0 = float4(0.0f);
          float4 go1 = float4(0.0f);
          for (uint s = 0; s < 4; ++s) {
            float w = metal::fast::exp2(sh_m[s] - gmax);
            gl += sh_l[s] * w;
            go0 += sh_o0[s * 8 + sub] * w;
            go1 += sh_o1[s * 8 + sub] * w;
          }
          uint po_off = (bh * SPLITS + split) * 64 + d0;
          *(device float4 *)(part_o + po_off) = go0;
          *(device float4 *)(part_o + po_off + 4) = go1;
          if (sub == 0) {
            uint ml_off = (bh * SPLITS + split) * 2;
            part_ml[ml_off] = gmax;
            part_ml[ml_off + 1] = gl;
          }
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &CrossSdpaMq4Int8Pass1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_cross_mq4_int8_p1", {"q", "kq", "ks", "vq", "vs", "scale_arr"},
      {"part_o", "part_ml"},
      R"(
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint split_qblk = threadgroup_position_in_grid.y;
        uint bh = threadgroup_position_in_grid.z;

        uint M = uint(q_shape[1]);
        uint H = uint(kq_shape[1]);
        uint L = uint(kq_shape[2]);
        uint batch = bh / H;
        uint head = bh - batch * H;
        uint qblk = split_qblk / SPLITS;
        uint split = split_qblk - qblk * SPLITS;
        uint m0 = qblk * 4;
        float scale_log2 = scale_arr[0] * 1.4426950408889634f;

        uint sub = lane & 7;
        uint slot = lane >> 3;
        uint d0 = sub * 8;

        float4 qf0[4];
        float4 qf1[4];
        float m_max[4];
        float l_sum[4];
        float4 o0[4];
        float4 o1[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
          uint m = m0 + r;
          if (m < M) {
            uint q_off = ((batch * M + m) * H + head) * 64 + d0;
            half4 qh0 = *(const device half4 *)(q + q_off);
            half4 qh1 = *(const device half4 *)(q + q_off + 4);
            qf0[r] = float4(qh0) * scale_log2;
            qf1[r] = float4(qh1) * scale_log2;
          } else {
            qf0[r] = float4(0.0f);
            qf1[r] = float4(0.0f);
          }
          m_max[r] = -1e30f;
          l_sum[r] = 0.0f;
          o0[r] = float4(0.0f);
          o1[r] = float4(0.0f);
        }

        uint chunk = (L + SPLITS - 1) / SPLITS;
        uint t_start = split * chunk;
        uint t_end = min(t_start + chunk, L);
        uint kv_base = bh * L * 64 + d0;
        uint s_base = bh * L;

        for (uint t = t_start + sg * 4 + slot; t < t_end; t += 16) {
          uint off = kv_base + t * 64;
          char4 kc0 = *(const device char4 *)(kq + off);
          char4 kc1 = *(const device char4 *)(kq + off + 4);
          char4 vc0 = *(const device char4 *)(vq + off);
          char4 vc1 = *(const device char4 *)(vq + off + 4);
          float k_sc = float(ks[s_base + t]);
          float v_sc = float(vs[s_base + t]);
          float4 kf0 = float4(kc0) * k_sc;
          float4 kf1 = float4(kc1) * k_sc;
          float4 vf0 = float4(vc0) * v_sc;
          float4 vf1 = float4(vc1) * v_sc;
          #pragma clang loop unroll(full)
          for (uint r = 0; r < 4; ++r) {
            float qk = metal::dot(qf0[r], kf0) + metal::dot(qf1[r], kf1);
            qk += simd_shuffle_xor(qk, 1);
            qk += simd_shuffle_xor(qk, 2);
            qk += simd_shuffle_xor(qk, 4);
            float nm = max(m_max[r], qk);
            float a = metal::fast::exp2(m_max[r] - nm);
            float b = metal::fast::exp2(qk - nm);
            l_sum[r] = l_sum[r] * a + b;
            o0[r] = o0[r] * a + b * vf0;
            o1[r] = o1[r] * a + b * vf1;
            m_max[r] = nm;
          }
        }

        threadgroup float sh_m[4];
        threadgroup float sh_l[4];
        threadgroup float4 sh_o0[4 * 8];
        threadgroup float4 sh_o1[4 * 8];

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
          uint m = m0 + r;
          if (m >= M) {
            break;
          }
          float mm = m_max[r];
          float ls = l_sum[r];
          float4 ov0 = o0[r];
          float4 ov1 = o1[r];
          for (ushort xm = 8; xm <= 16; xm <<= 1) {
            float mo = simd_shuffle_xor(mm, xm);
            float lo = simd_shuffle_xor(ls, xm);
            float4 o0o = simd_shuffle_xor(ov0, xm);
            float4 o1o = simd_shuffle_xor(ov1, xm);
            float nm = max(mm, mo);
            float wa = metal::fast::exp2(mm - nm);
            float wb = metal::fast::exp2(mo - nm);
            mm = nm;
            ls = ls * wa + lo * wb;
            ov0 = ov0 * wa + o0o * wb;
            ov1 = ov1 * wa + o1o * wb;
          }
          if (slot == 0) {
            if (sub == 0) {
              sh_m[sg] = mm;
              sh_l[sg] = ls;
            }
            sh_o0[sg * 8 + sub] = ov0;
            sh_o1[sg * 8 + sub] = ov1;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0 && slot == 0) {
            float gmax = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
            float gl = 0.0f;
            float4 go0 = float4(0.0f);
            float4 go1 = float4(0.0f);
            for (uint s = 0; s < 4; ++s) {
              float w = metal::fast::exp2(sh_m[s] - gmax);
              gl += sh_l[s] * w;
              go0 += sh_o0[s * 8 + sub] * w;
              go1 += sh_o1[s * 8 + sub] * w;
            }
            uint po_off = ((bh * SPLITS + split) * M + m) * 64 + d0;
            *(device float4 *)(part_o + po_off) = go0;
            *(device float4 *)(part_o + po_off + 4) = go1;
            if (sub == 0) {
              uint ml_off = ((bh * SPLITS + split) * M + m) * 2;
              part_ml[ml_off] = gmax;
              part_ml[ml_off + 1] = gl;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &CrossSdpaMultiPass2Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_cross_multi_p2", {"part_o", "part_ml"}, {"out"},
      R"(
        uint lane = thread_index_in_simdgroup;
        uint m = threadgroup_position_in_grid.y;
        uint bh = threadgroup_position_in_grid.z;
        uint M = uint(part_o_shape[2]);
        uint H = uint(HEADS);
        uint batch = bh / H;
        uint head = bh - batch * H;
        uint d0 = lane * 2;
        float gmax = -1e30f;
        for (uint s = 0; s < SPLITS; ++s) {
          gmax = max(gmax, part_ml[((bh * SPLITS + s) * M + m) * 2]);
        }
        float gl = 0.0f;
        float go0 = 0.0f;
        float go1 = 0.0f;
        for (uint s = 0; s < SPLITS; ++s) {
          uint ml_off = ((bh * SPLITS + s) * M + m) * 2;
          float w = metal::fast::exp2(part_ml[ml_off] - gmax);
          gl += part_ml[ml_off + 1] * w;
          uint po_off = ((bh * SPLITS + s) * M + m) * 64 + d0;
          go0 += part_o[po_off] * w;
          go1 += part_o[po_off + 1] * w;
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint o_off = ((batch * M + m) * H + head) * 64 + d0;
        *(device half2 *)(out + o_off) = half2(half(go0 * inv_l), half(go1 * inv_l));
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &CrossSdpaM1Float16Pass1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_cross_m1_f16_p1", {"q", "k", "v", "scale_arr"},
      {"part_o", "part_ml"},
      R"(
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint split = threadgroup_position_in_grid.y;
        uint bh = threadgroup_position_in_grid.z;

        uint L = uint(k_shape[2]);
        float scale = scale_arr[0];

        uint sub = lane & 7;
        uint slot = lane >> 3;
        uint d0 = sub * 8;

        uint q_off = bh * 64 + d0;
        half4 qh0 = *(const device half4 *)(q + q_off);
        half4 qh1 = *(const device half4 *)(q + q_off + 4);
        float4 qf0 = float4(qh0) * scale;
        float4 qf1 = float4(qh1) * scale;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        uint chunk = (L + SPLITS - 1) / SPLITS;
        uint t_start = split * chunk;
        uint t_end = min(t_start + chunk, L);
        uint kv_base = bh * L * 64 + d0;

        for (uint t = t_start + sg * 4 + slot; t < t_end; t += 16) {
          uint off = kv_base + t * 64;
          half4 kh0 = *(const device half4 *)(k + off);
          half4 kh1 = *(const device half4 *)(k + off + 4);
          half4 vh0 = *(const device half4 *)(v + off);
          half4 vh1 = *(const device half4 *)(v + off + 4);
          float qk = metal::dot(qf0, float4(kh0)) + metal::dot(qf1, float4(kh1));
          qk += simd_shuffle_xor(qk, 1);
          qk += simd_shuffle_xor(qk, 2);
          qk += simd_shuffle_xor(qk, 4);
          float nm = max(m_max, qk);
          float a = metal::fast::exp(m_max - nm);
          float b = metal::fast::exp(qk - nm);
          l_sum = l_sum * a + b;
          o0 = o0 * a + b * float4(vh0);
          o1 = o1 * a + b * float4(vh1);
          m_max = nm;
        }

        for (ushort xor_mask = 8; xor_mask <= 16; xor_mask <<= 1) {
          float m_other = simd_shuffle_xor(m_max, xor_mask);
          float l_other = simd_shuffle_xor(l_sum, xor_mask);
          float4 o0_other = simd_shuffle_xor(o0, xor_mask);
          float4 o1_other = simd_shuffle_xor(o1, xor_mask);
          float nm = max(m_max, m_other);
          float wa = metal::fast::exp(m_max - nm);
          float wb = metal::fast::exp(m_other - nm);
          m_max = nm;
          l_sum = l_sum * wa + l_other * wb;
          o0 = o0 * wa + o0_other * wb;
          o1 = o1 * wa + o1_other * wb;
        }

        threadgroup float sh_m[4];
        threadgroup float sh_l[4];
        threadgroup float4 sh_o0[4 * 8];
        threadgroup float4 sh_o1[4 * 8];
        if (slot == 0) {
          if (sub == 0) {
            sh_m[sg] = m_max;
            sh_l[sg] = l_sum;
          }
          sh_o0[sg * 8 + sub] = o0;
          sh_o1[sg * 8 + sub] = o1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && slot == 0) {
          float gmax = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
          float gl = 0.0f;
          float4 go0 = float4(0.0f);
          float4 go1 = float4(0.0f);
          for (uint s = 0; s < 4; ++s) {
            float w = metal::fast::exp(sh_m[s] - gmax);
            gl += sh_l[s] * w;
            go0 += sh_o0[s * 8 + sub] * w;
            go1 += sh_o1[s * 8 + sub] * w;
          }
          uint po_off = (bh * SPLITS + split) * 64 + d0;
          *(device float4 *)(part_o + po_off) = go0;
          *(device float4 *)(part_o + po_off + 4) = go1;
          if (sub == 0) {
            uint ml_off = (bh * SPLITS + split) * 2;
            part_ml[ml_off] = gmax;
            part_ml[ml_off + 1] = gl;
          }
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &CrossSdpaM1Pass2Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_cross_m1_p2", {"part_o", "part_ml"}, {"out"},
      R"(
        uint lane = thread_index_in_simdgroup;
        uint bh = threadgroup_position_in_grid.y;
        uint d0 = lane * 2;
        float gmax = -1e30f;
        for (uint s = 0; s < SPLITS; ++s) {
          gmax = max(gmax, part_ml[(bh * SPLITS + s) * 2]);
        }
        float gl = 0.0f;
        float go0 = 0.0f;
        float go1 = 0.0f;
        for (uint s = 0; s < SPLITS; ++s) {
          uint ml_off = (bh * SPLITS + s) * 2;
          float w = USE_EXP2 ? metal::fast::exp2(part_ml[ml_off] - gmax)
                             : metal::fast::exp(part_ml[ml_off] - gmax);
          gl += part_ml[ml_off + 1] * w;
          uint po_off = (bh * SPLITS + s) * 64 + d0;
          go0 += part_o[po_off] * w;
          go1 += part_o[po_off + 1] * w;
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint o_off = bh * 64 + d0;
        *(device half2 *)(out + o_off) = half2(half(go0 * inv_l), half(go1 * inv_l));
      )");
  return kernel;
}

// Fused LayerNorm + 8-bit/4-bit (group_size=64) QMV + out_bias (+ optional
// GELU) for M = 1, K % 256 == 0, N % 8 == 0. 4 simdgroups x 2 rows = 8 output
// rows per threadgroup; LayerNorm runs once cooperatively across 128 threads
// into threadgroup T tg_x[K].
const mx::fast::CustomKernelFunction &FusedLayerNormQmvKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_fused_ln_qmv",
      {"x", "ln_w", "ln_b", "eps_arr", "w", "scales", "q_biases", "out_bias"},
      {"y"},
      R"(
        constexpr int kSimds = 4;
        constexpr int kRowsPerSimd = 2;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tid = sg * 32 + lane;
        uint out_row = threadgroup_position_in_grid.y * (kSimds * kRowsPerSimd) +
                       sg * kRowsPerSimd;

        threadgroup T tg_x[K_DIM];
        float local_sum = 0.0f;
        for (uint i = tid; i < K_DIM; i += 128) {
          local_sum += float(x[i]);
        }
        threadgroup float sh_sum[4];
        threadgroup float sh_var[4];
        float s_val = simd_sum(local_sum);
        if (lane == 0) {
          sh_sum[sg] = s_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) *
                     (1.0f / float(K_DIM));
        float local_var = 0.0f;
        for (uint i = tid; i < K_DIM; i += 128) {
          float d = float(x[i]) - mean;
          local_var = fma(d, d, local_var);
        }
        float v_val = simd_sum(local_var);
        if (lane == 0) {
          sh_var[sg] = v_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = metal::rsqrt(
            (sh_var[0] + sh_var[1] + sh_var[2] + sh_var[3]) *
                (1.0f / float(K_DIM)) +
            eps_arr[0]);
        for (uint i = tid; i < K_DIM; i += 128) {
          float normed = (float(x[i]) - mean) * inv_std;
          tg_x[i] = T(normed * float(ln_w[i]) + float(ln_b[i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint kRowGroups = K_DIM / 64;
        uint g_lane = lane >> 3;
        float acc[2] = {0.0f, 0.0f};

        if (BITS == 8) {
          constexpr uint kRowU32 = K_DIM / 4;
          uint w_lane = lane * 2;
          for (uint k = 0; k < K_DIM; k += 256) {
            uint x_off = k + lane * 8;
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
              xv[i] = float(tg_x[x_off + i]);
              xsum += xv[i];
            }
            uint k_u32 = k >> 2;
            uint k_g = k >> 6;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
              uint row = out_row + r;
              uint2 p = *(const device uint2 *)(w + row * kRowU32 + k_u32 + w_lane);
              float sc = float(scales[row * kRowGroups + k_g + g_lane]);
              float bs = float(q_biases[row * kRowGroups + k_g + g_lane]);
              uchar4 c0 = as_type<uchar4>(p.x);
              uchar4 c1 = as_type<uchar4>(p.y);
              float dot_v = xv[0] * float(c0.x) + xv[1] * float(c0.y) +
                            xv[2] * float(c0.z) + xv[3] * float(c0.w) +
                            xv[4] * float(c1.x) + xv[5] * float(c1.y) +
                            xv[6] * float(c1.z) + xv[7] * float(c1.w);
              acc[r] += fma(sc, dot_v, bs * xsum);
            }
          }
        } else {
          constexpr uint kRowU32 = K_DIM / 8;
          uint w_lane = lane;
          for (uint k = 0; k < K_DIM; k += 256) {
            uint x_off = k + lane * 8;
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; i += 4) {
              float a0 = float(tg_x[x_off + i + 0]);
              float a1 = float(tg_x[x_off + i + 1]);
              float a2 = float(tg_x[x_off + i + 2]);
              float a3 = float(tg_x[x_off + i + 3]);
              xsum += a0 + a1 + a2 + a3;
              xv[i + 0] = a0;
              xv[i + 1] = a1 * (1.0f / 16.0f);
              xv[i + 2] = a2 * (1.0f / 256.0f);
              xv[i + 3] = a3 * (1.0f / 4096.0f);
            }
            uint k_u32 = k >> 3;
            uint k_g = k >> 6;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
              uint row = out_row + r;
              uint p = w[row * kRowU32 + k_u32 + w_lane];
              uint16_t p0 = uint16_t(p & 0xffffu);
              uint16_t p1 = uint16_t(p >> 16);
              float sc = float(scales[row * kRowGroups + k_g + g_lane]);
              float bs = float(q_biases[row * kRowGroups + k_g + g_lane]);
              float dot_v = xv[0] * float(p0 & 0x000fu) + xv[1] * float(p0 & 0x00f0u) +
                            xv[2] * float(p0 & 0x0f00u) + xv[3] * float(p0 & 0xf000u) +
                            xv[4] * float(p1 & 0x000fu) + xv[5] * float(p1 & 0x00f0u) +
                            xv[6] * float(p1 & 0x0f00u) + xv[7] * float(p1 & 0xf000u);
              acc[r] += fma(sc, dot_v, bs * xsum);
            }
          }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
          float sum_r = simd_sum(acc[r]);
          if (lane == 0) {
            float val = sum_r + float(out_bias[out_row + r]);
            if (APPLY_GELU) {
              val = whisper_gelu(val);
            }
            y[out_row + r] = T(val);
          }
        }
      )",
      kWhisperMetalHeader);
  return kernel;
}

// Fused 8-bit/4-bit (group_size=64) QMV + out_bias + residual add for M = 1.
const mx::fast::CustomKernelFunction &FusedQmvBiasResidualKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_fused_qmv_bias_res",
      {"x", "w", "scales", "q_biases", "out_bias", "residual"}, {"y"},
      R"(
        constexpr int kSimds = 4;
        constexpr int kRowsPerSimd = 2;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint out_row = threadgroup_position_in_grid.y * (kSimds * kRowsPerSimd) +
                       sg * kRowsPerSimd;

        constexpr uint kRowGroups = K_DIM / 64;
        uint g_lane = lane >> 3;
        float acc[2] = {0.0f, 0.0f};

        if (BITS == 8) {
          constexpr uint kRowU32 = K_DIM / 4;
          uint w_lane = lane * 2;
          for (uint k = 0; k < K_DIM; k += 256) {
            uint x_off = k + lane * 8;
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
              xv[i] = float(x[x_off + i]);
              xsum += xv[i];
            }
            uint k_u32 = k >> 2;
            uint k_g = k >> 6;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
              uint row = out_row + r;
              uint2 p = *(const device uint2 *)(w + row * kRowU32 + k_u32 + w_lane);
              float sc = float(scales[row * kRowGroups + k_g + g_lane]);
              float bs = float(q_biases[row * kRowGroups + k_g + g_lane]);
              uchar4 c0 = as_type<uchar4>(p.x);
              uchar4 c1 = as_type<uchar4>(p.y);
              float dot_v = xv[0] * float(c0.x) + xv[1] * float(c0.y) +
                            xv[2] * float(c0.z) + xv[3] * float(c0.w) +
                            xv[4] * float(c1.x) + xv[5] * float(c1.y) +
                            xv[6] * float(c1.z) + xv[7] * float(c1.w);
              acc[r] += fma(sc, dot_v, bs * xsum);
            }
          }
        } else {
          constexpr uint kRowU32 = K_DIM / 8;
          uint w_lane = lane;
          for (uint k = 0; k < K_DIM; k += 256) {
            uint x_off = k + lane * 8;
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; i += 4) {
              float a0 = float(x[x_off + i + 0]);
              float a1 = float(x[x_off + i + 1]);
              float a2 = float(x[x_off + i + 2]);
              float a3 = float(x[x_off + i + 3]);
              xsum += a0 + a1 + a2 + a3;
              xv[i + 0] = a0;
              xv[i + 1] = a1 * (1.0f / 16.0f);
              xv[i + 2] = a2 * (1.0f / 256.0f);
              xv[i + 3] = a3 * (1.0f / 4096.0f);
            }
            uint k_u32 = k >> 3;
            uint k_g = k >> 6;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
              uint row = out_row + r;
              uint p = w[row * kRowU32 + k_u32 + w_lane];
              uint16_t p0 = uint16_t(p & 0xffffu);
              uint16_t p1 = uint16_t(p >> 16);
              float sc = float(scales[row * kRowGroups + k_g + g_lane]);
              float bs = float(q_biases[row * kRowGroups + k_g + g_lane]);
              float dot_v = xv[0] * float(p0 & 0x000fu) + xv[1] * float(p0 & 0x00f0u) +
                            xv[2] * float(p0 & 0x0f00u) + xv[3] * float(p0 & 0xf000u) +
                            xv[4] * float(p1 & 0x000fu) + xv[5] * float(p1 & 0x00f0u) +
                            xv[6] * float(p1 & 0x0f00u) + xv[7] * float(p1 & 0xf000u);
              acc[r] += fma(sc, dot_v, bs * xsum);
            }
          }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
          float sum_r = simd_sum(acc[r]);
          if (lane == 0) {
            y[out_row + r] = T(sum_r + float(out_bias[out_row + r]) +
                               float(residual[out_row + r]));
          }
        }
      )");
  return kernel;
}

// Fused 8-bit/4-bit MMA + bias (+ optional GELU or residual) for 2 <= M <= 16.
// Reuses Apple M4 simdgroup MMA tiling (WK=4, BK=128, GS=64, BN=32).
const mx::fast::CustomKernelFunction &FusedMmaLinearKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_fused_mma_linear",
      {"x", "w", "scales", "q_biases", "out_bias", "residual"}, {"out"},
      R"(
        constexpr int BK = 128;
        constexpr int GS = 64;
        constexpr short TN = BN / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int N = w_shape[0];

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const short2 coord = whisper_mma_coord(sg_lane);
        const short fn = coord.x;
        const short fm = coord.y;

        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_col >= N) {
          return;
        }

        const int row_scales = K / GS;
        const int64_t s_off =
            (y_col + fm) * static_cast<int64_t>(row_scales) + (16 * fn) / GS;
        const device T *sl = scales + s_off;
        const device T *bl = q_biases + s_off;
        const device T *xl = x + fn * static_cast<int64_t>(K) + 16 * fm;

        bool x_rows[TM][2];
        float2 C[TN][TM];
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; ++mt) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; ++j) {
            x_rows[mt][j] = (8 * mt + fn + j) < M;
          }
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            C[t][mt] = float2(0.0f);
          }
        }

        if (BITS == 8) {
          const int row_bytes = K;
          const device uint8_t *wl =
              reinterpret_cast<const device uint8_t *>(w) +
              (y_col + fm) * static_cast<int64_t>(row_bytes) + 16 * fn;
          for (int k = sg_id * BK; k < K; k += WK * BK) {
            metal::vec<T, 8> xs[TM][2][2];
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                const device T *xr =
                    xl + (8 * mt + j) * static_cast<int64_t>(K) + k;
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; ++h) {
                  xs[mt][j][h] = x_rows[mt][j]
                      ? *reinterpret_cast<const device metal::vec<T, 8> *>(xr + 8 * h)
                      : metal::vec<T, 8>(T(0));
                }
              }
            }
            float2 b_all[4][4][TM];
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const short f = 4 * g + i;
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  b_all[g][i][mt] = float2(
                      static_cast<float>(xs[mt][0][f / 8][f % 8]),
                      static_cast<float>(xs[mt][1][f / 8][f % 8]));
                }
              }
            }
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              const device uint4 *wp = reinterpret_cast<const device uint4 *>(
                  wl + 8 * t * static_cast<int64_t>(row_bytes) + k);
              const uint4 w0 = wp[0];
              const uint4 w1 = wp[1];
              const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
              const int64_t si =
                  8 * t * static_cast<int64_t>(row_scales) + (k / GS);
              const float sc = static_cast<float>(sl[si]);
              const float bs = static_cast<float>(bl[si]);
              #pragma clang loop unroll(full)
              for (short g = 0; g < 4; ++g) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; ++i) {
                  const uint p = ((ws[g] >> (8 * i)) & 0xffu) |
                                 (((ws[4 + g] >> (8 * i)) & 0xffu) << 16);
                  const half2 v =
                      as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                  const float2 a_frag(fma(static_cast<float>(v.x), sc, bs),
                                      fma(static_cast<float>(v.y), sc, bs));
                  #pragma clang loop unroll(full)
                  for (short mt = 0; mt < TM; ++mt) {
                    whisper_mma_f32(C[t][mt], a_frag, b_all[g][i][mt], C[t][mt]);
                  }
                }
              }
            }
          }
        } else {
          const int row_bytes = K / 2;
          const device uint8_t *wl =
              reinterpret_cast<const device uint8_t *>(w) +
              (y_col + fm) * static_cast<int64_t>(row_bytes) + 8 * fn;
          for (int k = sg_id * BK; k < K; k += WK * BK) {
            metal::vec<T, 8> xs[TM][2][2];
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                const device T *xr =
                    xl + (8 * mt + j) * static_cast<int64_t>(K) + k;
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; ++h) {
                  xs[mt][j][h] = x_rows[mt][j]
                      ? *reinterpret_cast<const device metal::vec<T, 8> *>(xr + 8 * h)
                      : metal::vec<T, 8>(T(0));
                }
              }
            }
            float2 b_all[4][4][TM];
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const short f = 4 * g + i;
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  b_all[g][i][mt] = float2(
                      static_cast<float>(xs[mt][0][f / 8][f % 8]),
                      static_cast<float>(xs[mt][1][f / 8][f % 8]));
                }
              }
            }
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              const uint4 wv = *reinterpret_cast<const device uint4 *>(
                  wl + 8 * t * static_cast<int64_t>(row_bytes) + (k / 2));
              const int64_t si =
                  8 * t * static_cast<int64_t>(row_scales) + (k / GS);
              const float sc = static_cast<float>(sl[si]);
              const float bs = static_cast<float>(bl[si]);
              #pragma clang loop unroll(full)
              for (short g = 0; g < 4; ++g) {
                const uint lo = (g < 2) ? wv.x : wv.y;
                const uint hi = (g < 2) ? wv.z : wv.w;
                const uint q = ((g & 1) == 0)
                                   ? ((lo & 0xffffu) | (hi << 16))
                                   : ((lo >> 16) | (hi & 0xffff0000u));
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; ++i) {
                  const uint p = (q >> (4 * i)) & 0x000f000fu;
                  const half2 v =
                      as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                  const float2 a_frag(fma(static_cast<float>(v.x), sc, bs),
                                      fma(static_cast<float>(v.y), sc, bs));
                  #pragma clang loop unroll(full)
                  for (short mt = 0; mt < TM; ++mt) {
                    whisper_mma_f32(C[t][mt], a_frag, b_all[g][i][mt], C[t][mt]);
                  }
                }
              }
            }
          }
        }

        constexpr int kTileElems = TN * TM * 2;
        threadgroup float Ps[(WK - 1) * kTileElems * 32];
        if (sg_id > 0) {
          threadgroup float *p = Ps + (sg_id - 1) * kTileElems * 32 + sg_lane;
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
          for (int s = 0; s < WK - 1; ++s) {
            const threadgroup float *p = Ps + s * kTileElems * 32 + sg_lane;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              #pragma clang loop unroll(full)
              for (short mt = 0; mt < TM; ++mt) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 2; ++j) {
                  C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
                }
              }
            }
          }
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; ++mt) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
              if (x_rows[mt][j]) {
                const int64_t row_off =
                    (8 * mt + fn + j) * static_cast<int64_t>(N) + y_col + fm;
                device T *yr = out + row_off;
                const device T *rr = residual + row_off;
                #pragma clang loop unroll(full)
                for (short t = 0; t < TN; ++t) {
                  float val = C[t][mt][j] + float(out_bias[y_col + fm + 8 * t]);
                  if (POST_OP == 1) {
                    val = whisper_gelu(val);
                  } else if (POST_OP == 2) {
                    val += float(rr[8 * t]);
                  }
                  yr[8 * t] = T(val);
                }
              }
            }
          }
        }
      )",
      kWhisperMetalHeader);
  return kernel;
}

// Fused Final LayerNorm + LM head (8-bit or 4-bit) + Suppression Mask + Block
// Argmax for M = 1 (eliding [1, vocab] float32 logits materialization).
const mx::fast::CustomKernelFunction &LmHeadMaskArgmaxM1Stage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_lm_head_mask_argmax_m1_s1",
      {"x", "ln_w", "ln_b", "eps_arr", "w", "scales", "q_biases", "mask"},
      {"block_vals", "block_idxs"},
      R"(
        constexpr int kSimds = 4;
        constexpr int kRowsPerSimd = 8;
        constexpr int kBlockRows = kSimds * kRowsPerSimd; // 32 vocab rows/TG
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tid = sg * 32 + lane;
        uint blk = threadgroup_position_in_grid.x;
        uint vocab = uint(w_shape[0]);

        threadgroup T tg_x[K_DIM];
        if (FUSE_LN) {
          float local_sum = 0.0f;
          for (uint i = tid; i < K_DIM; i += 128) {
            local_sum += float(x[i]);
          }
          threadgroup float sh_sum[4];
          threadgroup float sh_var[4];
          float s_val = simd_sum(local_sum);
          if (lane == 0) {
            sh_sum[sg] = s_val;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float mean = (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) *
                       (1.0f / float(K_DIM));
          float local_var = 0.0f;
          for (uint i = tid; i < K_DIM; i += 128) {
            float d = float(x[i]) - mean;
            local_var = fma(d, d, local_var);
          }
          float v_val = simd_sum(local_var);
          if (lane == 0) {
            sh_var[sg] = v_val;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float inv_std = metal::rsqrt(
              (sh_var[0] + sh_var[1] + sh_var[2] + sh_var[3]) *
                  (1.0f / float(K_DIM)) +
              eps_arr[0]);
          for (uint i = tid; i < K_DIM; i += 128) {
            float normed = (float(x[i]) - mean) * inv_std;
            tg_x[i] = T(normed * float(ln_w[i]) + float(ln_b[i]));
          }
        } else {
          for (uint i = tid; i < K_DIM; i += 128) {
            tg_x[i] = x[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint kRowGroups = K_DIM / 64;
        uint g_lane = lane >> 3;
        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;

        uint base_row = blk * kBlockRows + sg * kRowsPerSimd;
        for (uint r = 0; r < kRowsPerSimd; ++r) {
          uint row = base_row + r;
          if (row >= vocab) {
            break;
          }
          float acc = 0.0f;
          if (BITS == 8) {
            constexpr uint kRowU32 = K_DIM / 4;
            uint w_lane = lane * 2;
            for (uint k = 0; k < K_DIM; k += 256) {
              uint x_off = k + lane * 8;
              float xv[8];
              float xsum = 0.0f;
              #pragma clang loop unroll(full)
              for (int i = 0; i < 8; ++i) {
                xv[i] = float(tg_x[x_off + i]);
                xsum += xv[i];
              }
              uint2 p = *(const device uint2 *)(w + row * kRowU32 + (k >> 2) + w_lane);
              float sc = float(scales[row * kRowGroups + (k >> 6) + g_lane]);
              float bs = float(q_biases[row * kRowGroups + (k >> 6) + g_lane]);
              uchar4 c0 = as_type<uchar4>(p.x);
              uchar4 c1 = as_type<uchar4>(p.y);
              float dot_v = xv[0] * float(c0.x) + xv[1] * float(c0.y) +
                            xv[2] * float(c0.z) + xv[3] * float(c0.w) +
                            xv[4] * float(c1.x) + xv[5] * float(c1.y) +
                            xv[6] * float(c1.z) + xv[7] * float(c1.w);
              acc += fma(sc, dot_v, bs * xsum);
            }
          } else {
            constexpr uint kRowU32 = K_DIM / 8;
            uint w_lane = lane;
            for (uint k = 0; k < K_DIM; k += 256) {
              uint x_off = k + lane * 8;
              float xv[8];
              float xsum = 0.0f;
              #pragma clang loop unroll(full)
              for (int i = 0; i < 8; i += 4) {
                float a0 = float(tg_x[x_off + i + 0]);
                float a1 = float(tg_x[x_off + i + 1]);
                float a2 = float(tg_x[x_off + i + 2]);
                float a3 = float(tg_x[x_off + i + 3]);
                xsum += a0 + a1 + a2 + a3;
                xv[i + 0] = a0;
                xv[i + 1] = a1 * (1.0f / 16.0f);
                xv[i + 2] = a2 * (1.0f / 256.0f);
                xv[i + 3] = a3 * (1.0f / 4096.0f);
              }
              uint p = w[row * kRowU32 + (k >> 3) + w_lane];
              uint16_t p0 = uint16_t(p & 0xffffu);
              uint16_t p1 = uint16_t(p >> 16);
              float sc = float(scales[row * kRowGroups + (k >> 6) + g_lane]);
              float bs = float(q_biases[row * kRowGroups + (k >> 6) + g_lane]);
              float dot_v = xv[0] * float(p0 & 0x000fu) + xv[1] * float(p0 & 0x00f0u) +
                            xv[2] * float(p0 & 0x0f00u) + xv[3] * float(p0 & 0xf000u) +
                            xv[4] * float(p1 & 0x000fu) + xv[5] * float(p1 & 0x00f0u) +
                            xv[6] * float(p1 & 0x0f00u) + xv[7] * float(p1 & 0xf000u);
              acc += fma(sc, dot_v, bs * xsum);
            }
          }
          acc = simd_sum(acc);
          if (lane == 0) {
            float logit = float(T(acc)) + mask[row];
            if (logit > best_v || (logit == best_v && row < best_i)) {
              best_v = logit;
              best_i = row;
            }
          }
        }

        threadgroup float sg_vals[kSimds];
        threadgroup uint sg_idxs[kSimds];
        if (lane == 0) {
          sg_vals[sg] = best_v;
          sg_idxs[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
          float mv = sg_vals[0];
          uint mi = sg_idxs[0];
          for (int s = 1; s < kSimds; ++s) {
            if (sg_vals[s] > mv || (sg_vals[s] == mv && sg_idxs[s] < mi)) {
              mv = sg_vals[s];
              mi = sg_idxs[s];
            }
          }
          block_vals[blk] = mv;
          block_idxs[blk] = mi;
        }
      )");
  return kernel;
}

// Fused LM head (8-bit or 4-bit MMA) + Suppression Mask + Block Argmax for
// 2 <= M <= 16.
const mx::fast::CustomKernelFunction &LmHeadMaskArgmaxMmaStage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_lm_head_mask_argmax_mma_s1",
      {"x", "w", "scales", "q_biases", "mask"}, {"block_vals", "block_idxs"},
      R"(
        constexpr int BK = 128;
        constexpr int GS = 64;
        constexpr short TN = BN / 8;

        const int K = x_shape[x_ndim - 1];
        const int M = x_shape[0];
        const int N = w_shape[0];
        const int num_blocks = (N + BN - 1) / BN;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const short2 coord = whisper_mma_coord(sg_lane);
        const short fn = coord.x;
        const short fm = coord.y;

        const int blk = static_cast<int>(threadgroup_position_in_grid.x);
        const int y_col = blk * BN;
        if (y_col >= N) {
          return;
        }

        const int row_scales = K / GS;
        const device T *xl = x + fn * static_cast<int64_t>(K) + 16 * fm;

        bool x_rows[TM][2];
        float2 C[TN][TM];
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; ++mt) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; ++j) {
            x_rows[mt][j] = (8 * mt + fn + j) < M;
          }
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            C[t][mt] = float2(0.0f);
          }
        }

        if (BITS == 8) {
          const int row_bytes = K;
          for (int k = sg_id * BK; k < K; k += WK * BK) {
            metal::vec<T, 8> xs[TM][2][2];
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                const device T *xr =
                    xl + (8 * mt + j) * static_cast<int64_t>(K) + k;
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; ++h) {
                  xs[mt][j][h] = x_rows[mt][j]
                      ? *reinterpret_cast<const device metal::vec<T, 8> *>(xr + 8 * h)
                      : metal::vec<T, 8>(T(0));
                }
              }
            }
            float2 b_all[4][4][TM];
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const short f = 4 * g + i;
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  b_all[g][i][mt] = float2(
                      static_cast<float>(xs[mt][0][f / 8][f % 8]),
                      static_cast<float>(xs[mt][1][f / 8][f % 8]));
                }
              }
            }
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              const int w_row = metal::min(y_col + 8 * t + fm, N - 1);
              const device uint4 *wp = reinterpret_cast<const device uint4 *>(
                  reinterpret_cast<const device uint8_t *>(w) +
                  w_row * static_cast<int64_t>(row_bytes) + 16 * fn + k);
              const uint4 w0 = wp[0];
              const uint4 w1 = wp[1];
              const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
              const int64_t si =
                  w_row * static_cast<int64_t>(row_scales) + (16 * fn + k) / GS;
              const float sc = static_cast<float>(scales[si]);
              const float bs = static_cast<float>(q_biases[si]);
              #pragma clang loop unroll(full)
              for (short g = 0; g < 4; ++g) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; ++i) {
                  const uint p = ((ws[g] >> (8 * i)) & 0xffu) |
                                 (((ws[4 + g] >> (8 * i)) & 0xffu) << 16);
                  const half2 v =
                      as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                  const float2 a_frag(fma(static_cast<float>(v.x), sc, bs),
                                      fma(static_cast<float>(v.y), sc, bs));
                  #pragma clang loop unroll(full)
                  for (short mt = 0; mt < TM; ++mt) {
                    whisper_mma_f32(C[t][mt], a_frag, b_all[g][i][mt], C[t][mt]);
                  }
                }
              }
            }
          }
        } else {
          const int row_bytes = K / 2;
          for (int k = sg_id * BK; k < K; k += WK * BK) {
            metal::vec<T, 8> xs[TM][2][2];
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                const device T *xr =
                    xl + (8 * mt + j) * static_cast<int64_t>(K) + k;
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; ++h) {
                  xs[mt][j][h] = x_rows[mt][j]
                      ? *reinterpret_cast<const device metal::vec<T, 8> *>(xr + 8 * h)
                      : metal::vec<T, 8>(T(0));
                }
              }
            }
            float2 b_all[4][4][TM];
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const short f = 4 * g + i;
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  b_all[g][i][mt] = float2(
                      static_cast<float>(xs[mt][0][f / 8][f % 8]),
                      static_cast<float>(xs[mt][1][f / 8][f % 8]));
                }
              }
            }
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              const int w_row = metal::min(y_col + 8 * t + fm, N - 1);
              const uint4 wv = *reinterpret_cast<const device uint4 *>(
                  reinterpret_cast<const device uint8_t *>(w) +
                  w_row * static_cast<int64_t>(row_bytes) + 8 * fn + (k / 2));
              const int64_t si =
                  w_row * static_cast<int64_t>(row_scales) + (16 * fn + k) / GS;
              const float sc = static_cast<float>(scales[si]);
              const float bs = static_cast<float>(q_biases[si]);
              #pragma clang loop unroll(full)
              for (short g = 0; g < 4; ++g) {
                const uint lo = (g < 2) ? wv.x : wv.y;
                const uint hi = (g < 2) ? wv.z : wv.w;
                const uint q = ((g & 1) == 0)
                                   ? ((lo & 0xffffu) | (hi << 16))
                                   : ((lo >> 16) | (hi & 0xffff0000u));
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; ++i) {
                  const uint p = (q >> (4 * i)) & 0x000f000fu;
                  const half2 v =
                      as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                  const float2 a_frag(fma(static_cast<float>(v.x), sc, bs),
                                      fma(static_cast<float>(v.y), sc, bs));
                  #pragma clang loop unroll(full)
                  for (short mt = 0; mt < TM; ++mt) {
                    whisper_mma_f32(C[t][mt], a_frag, b_all[g][i][mt], C[t][mt]);
                  }
                }
              }
            }
          }
        }

        constexpr int kTileElems = TN * TM * 2;
        threadgroup float Ps[(WK - 1) * kTileElems * 32];
        if (sg_id > 0) {
          threadgroup float *p = Ps + (sg_id - 1) * kTileElems * 32 + sg_lane;
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
          for (int s = 0; s < WK - 1; ++s) {
            const threadgroup float *p = Ps + s * kTileElems * 32 + sg_lane;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              #pragma clang loop unroll(full)
              for (short mt = 0; mt < TM; ++mt) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 2; ++j) {
                  C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
                }
              }
            }
          }
          const ushort masks[3] = {2, 4, 16};
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; ++mt) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
              float best_v = -INFINITY;
              uint best_i = 0xffffffffu;
              #pragma clang loop unroll(full)
              for (short t = 0; t < TN; ++t) {
                const int col = y_col + 8 * t + fm;
                if (col < N) {
                  const float v = static_cast<float>(static_cast<T>(C[t][mt][j])) +
                                  mask[col];
                  const uint idx = static_cast<uint>(col);
                  if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                  }
                }
              }
              #pragma clang loop unroll(full)
              for (short m_idx = 0; m_idx < 3; ++m_idx) {
                const float ov = simd_shuffle_xor(best_v, masks[m_idx]);
                const uint oi = simd_shuffle_xor(best_i, masks[m_idx]);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                  best_v = ov;
                  best_i = oi;
                }
              }
              const int row = 8 * mt + fn + j;
              if (fm == 0 && row < M) {
                const int out_offset = row * num_blocks + blk;
                block_vals[out_offset] = best_v;
                block_idxs[out_offset] = best_i;
              }
            }
          }
        }
      )",
      kWhisperMetalHeader);
  return kernel;
}

const mx::fast::CustomKernelFunction &LmHeadArgmaxStage2Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "whisper_lm_head_argmax_s2", {"block_vals", "block_idxs"}, {"out_idx"},
      R"(
        constexpr int kThreads = 256;
        constexpr int kSimds = kThreads / 32;
        const int row = static_cast<int>(threadgroup_position_in_grid.y);
        const int num_blocks = block_vals_shape[1];
        const uint tid = thread_index_in_threadgroup;
        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;

        const device float *rv = block_vals + row * num_blocks;
        const device uint *ri = block_idxs + row * num_blocks;

        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        for (int b = static_cast<int>(tid); b < num_blocks; b += kThreads) {
          const float v = rv[b];
          const uint idx = ri[b];
          if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
          }
        }

        for (ushort mask = 16; mask > 0; mask >>= 1) {
          const float ov = simd_shuffle_xor(best_v, mask);
          const uint oi = simd_shuffle_xor(best_i, mask);
          if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
          }
        }

        threadgroup float s_vals[kSimds];
        threadgroup uint s_idxs[kSimds];
        if (sg_lane == 0) {
          s_vals[sg_id] = best_v;
          s_idxs[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
          best_v = (sg_lane < kSimds) ? s_vals[sg_lane] : -INFINITY;
          best_i = (sg_lane < kSimds) ? s_idxs[sg_lane] : 0xffffffffu;
          for (ushort mask = 4; mask > 0; mask >>= 1) {
            const float ov = simd_shuffle_xor(best_v, mask);
            const uint oi = simd_shuffle_xor(best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
              best_v = ov;
              best_i = oi;
            }
          }
          if (sg_lane == 0) {
            out_idx[row] = best_i;
          }
        }
      )");
  return kernel;
}

} // namespace

bool UseWhisperMetalKernels() {
  return mx::default_device().type == mx::Device::DeviceType::gpu;
}

std::tuple<mx::array, mx::array, mx::array>
SplitQkvHeads64(const mx::array &qkv, int head_count) {
  const int batch = qkv.shape(0);
  const int seq_len = qkv.shape(1);
  const int tok_blocks = (seq_len + 7) / 8;
  const mx::Shape out_shape = {batch, head_count, seq_len, 64};
  const std::vector<mx::array> outs = SplitQkvHeads64Kernel()(
      {qkv}, {out_shape, out_shape, out_shape},
      {qkv.dtype(), qkv.dtype(), qkv.dtype()},
      {128, tok_blocks, batch * 3 * head_count}, {128, 1, 1},
      {{"HEADS", head_count}, {"T", qkv.dtype()}}, std::nullopt, false, {});
  return {outs[0], outs[1], outs[2]};
}

std::pair<mx::array, mx::array> SplitCrossKvHeads64(const mx::array &kv,
                                                    int head_count) {
  const int batch = kv.shape(0);
  const int seq_len = kv.shape(1);
  const int tok_blocks = (seq_len + 7) / 8;
  const mx::Shape out_shape = {batch, head_count, seq_len, 64};
  const std::vector<mx::array> outs = SplitCrossKvHeads64Kernel()(
      {kv}, {out_shape, out_shape}, {kv.dtype(), kv.dtype()},
      {128, tok_blocks, batch * 2 * head_count}, {128, 1, 1},
      {{"HEADS", head_count}, {"T", kv.dtype()}}, std::nullopt, false, {});
  return {outs[0], outs[1]};
}

QuantizedCrossKv SplitCrossKvInt864(const mx::array &kv, int head_count) {
  const int batch = kv.shape(0);
  const int seq_len = kv.shape(1);
  const int tok_blocks = (seq_len + 7) / 8;
  const mx::Shape q_shape = {batch, head_count, seq_len, 64};
  const mx::Shape s_shape = {batch, head_count, seq_len};
  const std::vector<mx::array> outs = SplitCrossKvInt864Kernel()(
      {kv}, {q_shape, s_shape, q_shape, s_shape},
      {mx::int8, mx::float16, mx::int8, mx::float16},
      {128, tok_blocks, batch * 2 * head_count}, {128, 1, 1},
      {{"HEADS", head_count}}, std::nullopt, false, {});
  return {outs[0], outs[1], outs[2], outs[3]};
}

mx::array SelfSdpaM164(const mx::array &q, const mx::array &k_cache,
                       const mx::array &v_cache, int valid_length,
                       float scale) {
  const int batch = q.shape(0);
  const int head_count = k_cache.shape(1);
  const float params_values[2] = {static_cast<float>(valid_length), scale};
  const mx::array params(params_values, {2}, mx::float32);
  return SelfSdpaM164Kernel()({q, k_cache, v_cache, params}, {q.shape()},
                              {q.dtype()}, {128, batch * head_count, 1},
                              {128, 1, 1}, {{"T", q.dtype()}}, std::nullopt,
                              false, {})[0];
}

mx::array CrossSdpaInt864(const mx::array &q, const QuantizedCrossKv &cross_kv,
                          float scale) {
  const int batch = q.shape(0);
  const int seq_len = q.shape(1);
  const int head_count = cross_kv.key_int8.shape(1);
  const mx::array scale_arr(&scale, {1}, mx::float32);
  if (seq_len == 1) {
    const int splits = (batch == 1) ? 32 : 8;
    const std::vector<mx::array> pass1 = CrossSdpaM1Int8Pass1Kernel()(
        {q, cross_kv.key_int8, cross_kv.key_scales, cross_kv.value_int8,
         cross_kv.value_scales, scale_arr},
        {{batch * head_count, splits, 64}, {batch * head_count, splits, 2}},
        {mx::float32, mx::float32}, {128, splits, batch * head_count},
        {128, 1, 1}, {{"SPLITS", splits}}, std::nullopt, false, {});
    return CrossSdpaM1Pass2Kernel()(
        {pass1[0], pass1[1]}, {q.shape()}, {mx::float16},
        {32, batch * head_count, 1}, {32, 1, 1},
        {{"SPLITS", splits}, {"USE_EXP2", 1}}, std::nullopt, false, {})[0];
  } else {
    const int q_blocks = (seq_len + 3) / 4;
    const int splits = (batch == 1 && q_blocks <= 2) ? 8 : 4;
    const std::vector<mx::array> pass1 = CrossSdpaMq4Int8Pass1Kernel()(
        {q, cross_kv.key_int8, cross_kv.key_scales, cross_kv.value_int8,
         cross_kv.value_scales, scale_arr},
        {{batch * head_count, splits, seq_len, 64},
         {batch * head_count, splits, seq_len, 2}},
        {mx::float32, mx::float32},
        {128, splits * q_blocks, batch * head_count}, {128, 1, 1},
        {{"SPLITS", splits}}, std::nullopt, false, {});
    return CrossSdpaMultiPass2Kernel()(
        {pass1[0], pass1[1]}, {q.shape()}, {mx::float16},
        {32, seq_len, batch * head_count}, {32, 1, 1},
        {{"SPLITS", splits}, {"HEADS", head_count}}, std::nullopt, false,
        {})[0];
  }
}

mx::array CrossSdpaM1Float1664(const mx::array &q, const mx::array &keys,
                               const mx::array &values, float scale) {
  const int batch = q.shape(0);
  const int head_count = keys.shape(1);
  const int splits = (batch == 1) ? 16 : 8;
  const mx::array scale_arr(&scale, {1}, mx::float32);
  const std::vector<mx::array> pass1 = CrossSdpaM1Float16Pass1Kernel()(
      {q, keys, values, scale_arr},
      {{batch * head_count, splits, 64}, {batch * head_count, splits, 2}},
      {mx::float32, mx::float32}, {128, splits, batch * head_count},
      {128, 1, 1}, {{"SPLITS", splits}}, std::nullopt, false, {});
  return CrossSdpaM1Pass2Kernel()(
      {pass1[0], pass1[1]}, {q.shape()}, {mx::float16},
      {32, batch * head_count, 1}, {32, 1, 1},
      {{"SPLITS", splits}, {"USE_EXP2", 0}}, std::nullopt, false, {})[0];
}

bool CanUseQuantizedWhisperLinear(const mx::array &x,
                                  const omni_common::QuantizationConfig &quant,
                                  int out_rows) {
  const int in_cols = x.shape(-1);
  return UseWhisperMetalKernels() &&
         (x.dtype() == mx::float16 || x.dtype() == mx::bfloat16) &&
         (quant.bits == 8 || quant.bits == 4) && quant.group_size == 64 &&
         quant.mode == "affine" && (in_cols % 256) == 0 && in_cols <= 5120 &&
         out_rows >= 32 && (out_rows % 32) == 0;
}

mx::array FusedLayerNormQmv(const mx::array &x, const mx::array &ln_weight,
                            const mx::array &ln_bias, float eps,
                            const mx::array &weight, const mx::array &scales,
                            const mx::array &q_biases,
                            const mx::array &out_bias, int bits,
                            bool apply_gelu) {
  const int in_cols = x.shape(-1);
  const int out_rows = weight.shape(0);
  mx::Shape out_shape = x.shape();
  out_shape.back() = out_rows;
  const mx::array eps_arr(&eps, {1}, mx::float32);
  return FusedLayerNormQmvKernel()(
      {x, ln_weight, ln_bias, eps_arr, weight, scales, q_biases, out_bias},
      {out_shape}, {x.dtype()}, {128, out_rows / 8, 1}, {128, 1, 1},
      {{"T", x.dtype()},
       {"K_DIM", in_cols},
       {"BITS", bits},
       {"APPLY_GELU", apply_gelu ? 1 : 0}},
      std::nullopt, false, {})[0];
}

mx::array FusedQmvBiasResidual(const mx::array &x, const mx::array &weight,
                               const mx::array &scales,
                               const mx::array &q_biases,
                               const mx::array &out_bias,
                               const mx::array &residual, int bits) {
  const int in_cols = x.shape(-1);
  const int out_rows = weight.shape(0);
  mx::Shape out_shape = x.shape();
  out_shape.back() = out_rows;
  return FusedQmvBiasResidualKernel()(
      {x, weight, scales, q_biases, out_bias, residual}, {out_shape},
      {x.dtype()}, {128, out_rows / 8, 1}, {128, 1, 1},
      {{"T", x.dtype()}, {"K_DIM", in_cols}, {"BITS", bits}}, std::nullopt,
      false, {})[0];
}

mx::array FusedMmaLinear(const mx::array &x, const mx::array &weight,
                         const mx::array &scales, const mx::array &q_biases,
                         const mx::array &out_bias,
                         const std::optional<mx::array> &residual, int bits,
                         WhisperMmaPostOp post_op) {
  const int in_cols = x.shape(-1);
  const int row_count = static_cast<int>(x.size() / in_cols);
  const int out_rows = weight.shape(0);
  const int tm = (row_count <= 8) ? 1 : 2;
  const int bn = 32;
  const int wk = ((in_cols / 128) % 4 == 0) ? 4 : 2;
  const int threads = wk * 32;
  mx::Shape out_shape = x.shape();
  out_shape.back() = out_rows;
  const mx::array &res_input = residual.has_value() ? *residual : x;
  return FusedMmaLinearKernel()(
      {x, weight, scales, q_biases, out_bias, res_input}, {out_shape},
      {x.dtype()}, {(out_rows / bn) * threads, 1, 1}, {threads, 1, 1},
      {{"T", x.dtype()},
       {"BITS", bits},
       {"WK", wk},
       {"BN", bn},
       {"TM", tm},
       {"POST_OP", static_cast<int>(post_op)}},
      std::nullopt, false, {})[0];
}

mx::array FusedLmHeadMaskArgmax(const mx::array &hidden_rows,
                                const std::optional<mx::array> &ln_weight,
                                const std::optional<mx::array> &ln_bias,
                                float eps, const mx::array &weight,
                                const mx::array &scales,
                                const mx::array &q_biases,
                                const mx::array &suppression_mask, int bits) {
  const int row_count = hidden_rows.shape(0);
  const int in_cols = hidden_rows.shape(1);
  const int vocab_size = weight.shape(0);
  constexpr int kBlockCols = 32;
  const int num_blocks = (vocab_size + kBlockCols - 1) / kBlockCols;

  std::vector<mx::array> stage1;
  if (row_count == 1) {
    const mx::array eps_arr(&eps, {1}, mx::float32);
    const bool fuse_ln = ln_weight.has_value() && ln_bias.has_value();
    const mx::array &w_ln = fuse_ln ? *ln_weight : hidden_rows;
    const mx::array &b_ln = fuse_ln ? *ln_bias : hidden_rows;
    stage1 = LmHeadMaskArgmaxM1Stage1Kernel()(
        {hidden_rows, w_ln, b_ln, eps_arr, weight, scales, q_biases,
         suppression_mask},
        {{1, num_blocks}, {1, num_blocks}}, {mx::float32, mx::uint32},
        {num_blocks * 128, 1, 1}, {128, 1, 1},
        {{"T", hidden_rows.dtype()},
         {"K_DIM", in_cols},
         {"BITS", bits},
         {"FUSE_LN", fuse_ln ? 1 : 0}},
        std::nullopt, false, {});
  } else {
    const int tm = (row_count <= 8) ? 1 : 2;
    const int wk = ((in_cols / 128) % 4 == 0) ? 4 : 2;
    const int threads = wk * 32;
    stage1 = LmHeadMaskArgmaxMmaStage1Kernel()(
        {hidden_rows, weight, scales, q_biases, suppression_mask},
        {{row_count, num_blocks}, {row_count, num_blocks}},
        {mx::float32, mx::uint32}, {num_blocks * threads, 1, 1},
        {threads, 1, 1},
        {{"T", hidden_rows.dtype()},
         {"BITS", bits},
         {"WK", wk},
         {"BN", kBlockCols},
         {"TM", tm}},
        std::nullopt, false, {});
  }
  return LmHeadArgmaxStage2Kernel()(
      {stage1[0], stage1[1]}, {{row_count}}, {mx::uint32}, {256, row_count, 1},
      {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

} // namespace whisper
