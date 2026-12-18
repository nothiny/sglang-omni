// SPDX-License-Identifier: Apache-2.0
#include "common/qwen3_decoder.h"

#include <algorithm>
#include <cassert>
#include <cmath>

#include "common/generation.h"
#include "common/kv_cache.h"

namespace omni_common {

namespace mx = mlx::core;

namespace {

// The longest input, such as a draft's verify block, that runs as one graph.
constexpr int kSingleGraphTokens = 32;

// Empirical on Apple M4: MLX routes Q <= 8 to sdpa_vector; prepending dummy
// query rows to reach 9 selects steel_attention, which is 17-37% faster for
// KV <= 512 and slower past 512 where 2-pass split-KV dominates.
constexpr int kSdpaSteelPadMinQueries = 6;
constexpr int kSdpaSteelPadMaxQueries = 8;
constexpr int kSdpaSteelPadTargetQueries = 9;
constexpr int kSdpaSteelPadMaxKeys = 512;
constexpr int kFusedHeadDim = 128;
constexpr int kFusedRmsThreads = 256;
constexpr int kFusedRmsMaxRegisterElements = 8;

bool UseMetalFusedKernels() {
  return mx::default_device().type == mx::Device::DeviceType::gpu;
}

const mx::fast::CustomKernelFunction &FusedQkvNormRopeKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_fused_qkv_norm_rope",
      {"qkv", "q_norm_w", "k_norm_w", "offset", "params", "inv_freq"},
      {"q_out", "k_out", "v_out"},
      R"(
        uint lane = thread_position_in_threadgroup.x;
        uint head_token = threadgroup_position_in_grid.y;
        uint batch_index = threadgroup_position_in_grid.z;

        uint seq_len = uint(qkv_shape[1]);
        uint head_global = head_token / seq_len;
        uint token_index = head_token % seq_len;

        uint q_dim = H_q * 128;
        uint kv_dim = H_kv * 128;
        uint total_dim = q_dim + 2 * kv_dim;
        uint row_base = (batch_index * seq_len + token_index) * total_dim;
        float eps = params[0];

        if (head_global < H_q) {
          uint in_base = row_base + head_global * 128;
          uint i0 = lane;
          uint i1 = lane + 32;
          uint i2 = lane + 64;
          uint i3 = lane + 96;
          float x0 = float(qkv[in_base + i0]);
          float x1 = float(qkv[in_base + i1]);
          float x2 = float(qkv[in_base + i2]);
          float x3 = float(qkv[in_base + i3]);

          float sum_sq = simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
          float inv_rms = metal::rsqrt(sum_sq * (1.0f / 128.0f) + eps);

          x0 = x0 * inv_rms * float(q_norm_w[i0]);
          x1 = x1 * inv_rms * float(q_norm_w[i1]);
          x2 = x2 * inv_rms * float(q_norm_w[i2]);
          x3 = x3 * inv_rms * float(q_norm_w[i3]);

          float position = float(offset[0] + int(token_index));
          float angle0 = position * inv_freq[i0];
          float angle1 = position * inv_freq[i1];
          float cos0 = metal::cos(angle0), sin0 = metal::sin(angle0);
          float cos1 = metal::cos(angle1), sin1 = metal::sin(angle1);

          uint out_base = ((batch_index * H_q + head_global) * seq_len + token_index) * 128;
          q_out[out_base + i0] = T(x0 * cos0 - x2 * sin0);
          q_out[out_base + i2] = T(x2 * cos0 + x0 * sin0);
          q_out[out_base + i1] = T(x1 * cos1 - x3 * sin1);
          q_out[out_base + i3] = T(x3 * cos1 + x1 * sin1);
        } else if (head_global < H_q + H_kv) {
          uint kv_head = head_global - H_q;
          uint in_base = row_base + q_dim + kv_head * 128;
          uint i0 = lane;
          uint i1 = lane + 32;
          uint i2 = lane + 64;
          uint i3 = lane + 96;
          float x0 = float(qkv[in_base + i0]);
          float x1 = float(qkv[in_base + i1]);
          float x2 = float(qkv[in_base + i2]);
          float x3 = float(qkv[in_base + i3]);

          float sum_sq = simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
          float inv_rms = metal::rsqrt(sum_sq * (1.0f / 128.0f) + eps);

          x0 = x0 * inv_rms * float(k_norm_w[i0]);
          x1 = x1 * inv_rms * float(k_norm_w[i1]);
          x2 = x2 * inv_rms * float(k_norm_w[i2]);
          x3 = x3 * inv_rms * float(k_norm_w[i3]);

          float position = float(offset[0] + int(token_index));
          float angle0 = position * inv_freq[i0];
          float angle1 = position * inv_freq[i1];
          float cos0 = metal::cos(angle0), sin0 = metal::sin(angle0);
          float cos1 = metal::cos(angle1), sin1 = metal::sin(angle1);

          uint out_base = ((batch_index * H_kv + kv_head) * seq_len + token_index) * 128;
          k_out[out_base + i0] = T(x0 * cos0 - x2 * sin0);
          k_out[out_base + i2] = T(x2 * cos0 + x0 * sin0);
          k_out[out_base + i1] = T(x1 * cos1 - x3 * sin1);
          k_out[out_base + i3] = T(x3 * cos1 + x1 * sin1);
        } else {
          uint v_head = head_global - H_q - H_kv;
          uint in_base = row_base + q_dim + kv_dim + v_head * 128;
          uint out_base = ((batch_index * H_kv + v_head) * seq_len + token_index) * 128;
          v_out[out_base + lane] = qkv[in_base + lane];
          v_out[out_base + lane + 32] = qkv[in_base + lane + 32];
          v_out[out_base + lane + 64] = qkv[in_base + lane + 64];
          v_out[out_base + lane + 96] = qkv[in_base + lane + 96];
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &FusedAddRmsNormKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_fused_add_rms_norm", {"x", "residual", "weight", "params"},
      {"sum_out", "norm_out"},
      R"(
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.y;
        uint base = row * D;
        float eps = params[0];

        float cached[8];
        float local_sum_sq = 0.0f;
        uint count = 0;
        for (uint i = tid; i < D; i += 256) {
          float sum_val = float(x[base + i]) + float(residual[base + i]);
          sum_out[base + i] = T(sum_val);
          if (count < 8) {
            cached[count] = sum_val;
          }
          ++count;
          local_sum_sq += sum_val * sum_val;
        }

        threadgroup float shared_sum_sq[8];
        float simd_total = simd_sum(local_sum_sq);
        if (thread_index_in_simdgroup == 0) {
          shared_sum_sq[simdgroup_index_in_threadgroup] = simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sum_sq = tid < 8 ? shared_sum_sq[tid] : 0.0f;
        total_sum_sq = simd_sum(total_sum_sq);
        if (tid == 0) {
          shared_sum_sq[0] = metal::rsqrt(total_sum_sq / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared_sum_sq[0];

        uint idx = 0;
        for (uint i = tid; i < D; i += 256) {
          float sum_val = idx < 8 ? cached[idx] : float(sum_out[base + i]);
          ++idx;
          norm_out[base + i] = T(sum_val * inv_rms * float(weight[i]));
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &FusedSwigluCatKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_fused_swiglu_cat", {"gate_up"}, {"out"},
                             R"(
        uint idx = thread_position_in_grid.x;
        uint row = idx / D;
        uint col = idx % D;
        uint base = row * (2 * D);
        float gate = float(gate_up[base + col]);
        float up = float(gate_up[base + D + col]);
        float sigmoid_gate = 1.0f / (1.0f + metal::exp(-gate));
        out[idx] = T(gate * sigmoid_gate * up);
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &FusedQmvAdd4BitKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_fused_qmv_add_4bit_u4",
                             {"x", "w", "scales", "biases", "residual"}, {"y"},
                             R"(
        constexpr int num_simds = 4;
        constexpr int results_per_simd = 2;

        uint simd_lid = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint out_row =
            threadgroup_position_in_grid.y * (num_simds * results_per_simd) +
            simd_gid * results_per_simd;

        constexpr int row_u32 = K / 8;
        constexpr int row_g = K / 64;
        uint w_lane_off = simd_lid * 4;
        uint g_lane_off = simd_lid / 2;

        float result[2] = {0.0f, 0.0f};
        float xt[32];

        for (int k = 0; k < K; k += 1024) {
          float sum = 0.0f;
          uint x_base = k + simd_lid * 32;
          for (int i = 0; i < 32; i += 4) {
            float a0 = float(x[x_base + i + 0]);
            float a1 = float(x[x_base + i + 1]);
            float a2 = float(x[x_base + i + 2]);
            float a3 = float(x[x_base + i + 3]);
            sum += a0 + a1 + a2 + a3;
            xt[i + 0] = a0;
            xt[i + 1] = a1 * (1.0f / 16.0f);
            xt[i + 2] = a2 * (1.0f / 256.0f);
            xt[i + 3] = a3 * (1.0f / 4096.0f);
          }

          int k_u32 = k / 8;
          int k_g = k / 64;
          for (int r = 0; r < 2; ++r) {
            int row = out_row + r;
            uint4 packed4 =
                *((const device uint4*)(w + row * row_u32 + k_u32 + w_lane_off));
            uint16_t p0 = uint16_t(packed4.x & 0xffffu);
            uint16_t p1 = uint16_t(packed4.x >> 16);
            uint16_t p2 = uint16_t(packed4.y & 0xffffu);
            uint16_t p3 = uint16_t(packed4.y >> 16);
            uint16_t p4 = uint16_t(packed4.z & 0xffffu);
            uint16_t p5 = uint16_t(packed4.z >> 16);
            uint16_t p6 = uint16_t(packed4.w & 0xffffu);
            uint16_t p7 = uint16_t(packed4.w >> 16);

            float s = float(scales[row * row_g + k_g + g_lane_off]);
            float b = float(biases[row * row_g + k_g + g_lane_off]);
            float acc =
                xt[0] * float(p0 & 0x000fu) + xt[1] * float(p0 & 0x00f0u) +
                xt[2] * float(p0 & 0x0f00u) + xt[3] * float(p0 & 0xf000u) +
                xt[4] * float(p1 & 0x000fu) + xt[5] * float(p1 & 0x00f0u) +
                xt[6] * float(p1 & 0x0f00u) + xt[7] * float(p1 & 0xf000u) +
                xt[8] * float(p2 & 0x000fu) + xt[9] * float(p2 & 0x00f0u) +
                xt[10] * float(p2 & 0x0f00u) + xt[11] * float(p2 & 0xf000u) +
                xt[12] * float(p3 & 0x000fu) + xt[13] * float(p3 & 0x00f0u) +
                xt[14] * float(p3 & 0x0f00u) + xt[15] * float(p3 & 0xf000u) +
                xt[16] * float(p4 & 0x000fu) + xt[17] * float(p4 & 0x00f0u) +
                xt[18] * float(p4 & 0x0f00u) + xt[19] * float(p4 & 0xf000u) +
                xt[20] * float(p5 & 0x000fu) + xt[21] * float(p5 & 0x00f0u) +
                xt[22] * float(p5 & 0x0f00u) + xt[23] * float(p5 & 0xf000u) +
                xt[24] * float(p6 & 0x000fu) + xt[25] * float(p6 & 0x00f0u) +
                xt[26] * float(p6 & 0x0f00u) + xt[27] * float(p6 & 0xf000u) +
                xt[28] * float(p7 & 0x000fu) + xt[29] * float(p7 & 0x00f0u) +
                xt[30] * float(p7 & 0x0f00u) + xt[31] * float(p7 & 0xf000u);
            result[r] += s * acc + b * sum;
          }
        }

        for (int r = 0; r < 2; ++r) {
          float val = simd_sum(result[r]);
          if (simd_lid == 0) {
            y[out_row + r] = T(val + float(residual[out_row + r]));
          }
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &MegaFusedQkvQmv4NormRopeKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_mega_qkv_qmv4_norm_rope",
                             {"x", "w", "scales", "biases", "q_norm_w",
                              "k_norm_w", "offset", "params", "inv_freq"},
                             {"q_out", "k_out", "v_out"},
                             R"(
        uint simd_lid = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint tid = simd_gid * 32 + simd_lid;
        uint head_global = threadgroup_position_in_grid.y;

        constexpr int row_u32 = K / 8;
        constexpr int row_g = K / 64;
        uint w_lane_off = simd_lid * 4;
        uint g_lane_off = simd_lid / 2;

        threadgroup float head_buf[128];
        uint head_row_base = head_global * 128 + simd_gid * 32;

        for (uint r_base = 0; r_base < 32; r_base += 2) {
          float res0 = 0.0f;
          float res1 = 0.0f;
          for (int k = 0; k < K; k += 1024) {
            float xt[32];
            float sum = 0.0f;
            uint x_base = k + simd_lid * 32;
            for (int i = 0; i < 32; i += 4) {
              float a0 = float(x[x_base + i + 0]);
              float a1 = float(x[x_base + i + 1]);
              float a2 = float(x[x_base + i + 2]);
              float a3 = float(x[x_base + i + 3]);
              sum += a0 + a1 + a2 + a3;
              xt[i + 0] = a0;
              xt[i + 1] = a1 * (1.0f / 16.0f);
              xt[i + 2] = a2 * (1.0f / 256.0f);
              xt[i + 3] = a3 * (1.0f / 4096.0f);
            }
            int k_u32 = k / 8;
            int k_g = k / 64;
            {
              uint row = head_row_base + r_base;
              uint4 p = *((const device uint4*)(w + row * row_u32 + k_u32 + w_lane_off));
              uint16_t p0 = uint16_t(p.x & 0xffffu), p1 = uint16_t(p.x >> 16);
              uint16_t p2 = uint16_t(p.y & 0xffffu), p3 = uint16_t(p.y >> 16);
              uint16_t p4 = uint16_t(p.z & 0xffffu), p5 = uint16_t(p.z >> 16);
              uint16_t p6 = uint16_t(p.w & 0xffffu), p7 = uint16_t(p.w >> 16);
              float s = float(scales[row * row_g + k_g + g_lane_off]);
              float b = float(biases[row * row_g + k_g + g_lane_off]);
              float acc =
                  xt[0] * float(p0 & 0x000fu) + xt[1] * float(p0 & 0x00f0u) +
                  xt[2] * float(p0 & 0x0f00u) + xt[3] * float(p0 & 0xf000u) +
                  xt[4] * float(p1 & 0x000fu) + xt[5] * float(p1 & 0x00f0u) +
                  xt[6] * float(p1 & 0x0f00u) + xt[7] * float(p1 & 0xf000u) +
                  xt[8] * float(p2 & 0x000fu) + xt[9] * float(p2 & 0x00f0u) +
                  xt[10] * float(p2 & 0x0f00u) + xt[11] * float(p2 & 0xf000u) +
                  xt[12] * float(p3 & 0x000fu) + xt[13] * float(p3 & 0x00f0u) +
                  xt[14] * float(p3 & 0x0f00u) + xt[15] * float(p3 & 0xf000u) +
                  xt[16] * float(p4 & 0x000fu) + xt[17] * float(p4 & 0x00f0u) +
                  xt[18] * float(p4 & 0x0f00u) + xt[19] * float(p4 & 0xf000u) +
                  xt[20] * float(p5 & 0x000fu) + xt[21] * float(p5 & 0x00f0u) +
                  xt[22] * float(p5 & 0x0f00u) + xt[23] * float(p5 & 0xf000u) +
                  xt[24] * float(p6 & 0x000fu) + xt[25] * float(p6 & 0x00f0u) +
                  xt[26] * float(p6 & 0x0f00u) + xt[27] * float(p6 & 0xf000u) +
                  xt[28] * float(p7 & 0x000fu) + xt[29] * float(p7 & 0x00f0u) +
                  xt[30] * float(p7 & 0x0f00u) + xt[31] * float(p7 & 0xf000u);
              res0 += s * acc + b * sum;
            }
            {
              uint row = head_row_base + r_base + 1;
              uint4 p = *((const device uint4*)(w + row * row_u32 + k_u32 + w_lane_off));
              uint16_t p0 = uint16_t(p.x & 0xffffu), p1 = uint16_t(p.x >> 16);
              uint16_t p2 = uint16_t(p.y & 0xffffu), p3 = uint16_t(p.y >> 16);
              uint16_t p4 = uint16_t(p.z & 0xffffu), p5 = uint16_t(p.z >> 16);
              uint16_t p6 = uint16_t(p.w & 0xffffu), p7 = uint16_t(p.w >> 16);
              float s = float(scales[row * row_g + k_g + g_lane_off]);
              float b = float(biases[row * row_g + k_g + g_lane_off]);
              float acc =
                  xt[0] * float(p0 & 0x000fu) + xt[1] * float(p0 & 0x00f0u) +
                  xt[2] * float(p0 & 0x0f00u) + xt[3] * float(p0 & 0xf000u) +
                  xt[4] * float(p1 & 0x000fu) + xt[5] * float(p1 & 0x00f0u) +
                  xt[6] * float(p1 & 0x0f00u) + xt[7] * float(p1 & 0xf000u) +
                  xt[8] * float(p2 & 0x000fu) + xt[9] * float(p2 & 0x00f0u) +
                  xt[10] * float(p2 & 0x0f00u) + xt[11] * float(p2 & 0xf000u) +
                  xt[12] * float(p3 & 0x000fu) + xt[13] * float(p3 & 0x00f0u) +
                  xt[14] * float(p3 & 0x0f00u) + xt[15] * float(p3 & 0xf000u) +
                  xt[16] * float(p4 & 0x000fu) + xt[17] * float(p4 & 0x00f0u) +
                  xt[18] * float(p4 & 0x0f00u) + xt[19] * float(p4 & 0xf000u) +
                  xt[20] * float(p5 & 0x000fu) + xt[21] * float(p5 & 0x00f0u) +
                  xt[22] * float(p5 & 0x0f00u) + xt[23] * float(p5 & 0xf000u) +
                  xt[24] * float(p6 & 0x000fu) + xt[25] * float(p6 & 0x00f0u) +
                  xt[26] * float(p6 & 0x0f00u) + xt[27] * float(p6 & 0xf000u) +
                  xt[28] * float(p7 & 0x000fu) + xt[29] * float(p7 & 0x00f0u) +
                  xt[30] * float(p7 & 0x0f00u) + xt[31] * float(p7 & 0xf000u);
              res1 += s * acc + b * sum;
            }
          }
          res0 = simd_sum(res0);
          res1 = simd_sum(res1);
          if (simd_lid == 0) {
            head_buf[simd_gid * 32 + r_base] = res0;
            head_buf[simd_gid * 32 + r_base + 1] = res1;
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (head_global >= H_q + H_kv) {
          uint hv = head_global - H_q - H_kv;
          v_out[hv * 128 + tid] = T(head_buf[tid]);
          return;
        }

        if (simd_gid == 0) {
          uint i0 = simd_lid;
          uint i1 = simd_lid + 32;
          uint i2 = simd_lid + 64;
          uint i3 = simd_lid + 96;
          float v0 = head_buf[i0];
          float v1 = head_buf[i1];
          float v2 = head_buf[i2];
          float v3 = head_buf[i3];
          float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
          float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + params[0]);

          float pos = float(offset[0]);
          float a0 = pos * inv_freq[i0];
          float a1 = pos * inv_freq[i1];
          float c0 = metal::cos(a0), s0 = metal::sin(a0);
          float c1 = metal::cos(a1), s1 = metal::sin(a1);

          if (head_global < H_q) {
            v0 = v0 * inv_rms * float(q_norm_w[i0]);
            v1 = v1 * inv_rms * float(q_norm_w[i1]);
            v2 = v2 * inv_rms * float(q_norm_w[i2]);
            v3 = v3 * inv_rms * float(q_norm_w[i3]);
            uint out_base = head_global * 128;
            q_out[out_base + i0] = T(v0 * c0 - v2 * s0);
            q_out[out_base + i2] = T(v2 * c0 + v0 * s0);
            q_out[out_base + i1] = T(v1 * c1 - v3 * s1);
            q_out[out_base + i3] = T(v3 * c1 + v1 * s1);
          } else {
            uint hk = head_global - H_q;
            v0 = v0 * inv_rms * float(k_norm_w[i0]);
            v1 = v1 * inv_rms * float(k_norm_w[i1]);
            v2 = v2 * inv_rms * float(k_norm_w[i2]);
            v3 = v3 * inv_rms * float(k_norm_w[i3]);
            uint out_base = hk * 128;
            k_out[out_base + i0] = T(v0 * c0 - v2 * s0);
            k_out[out_base + i2] = T(v2 * c0 + v0 * s0);
            k_out[out_base + i1] = T(v1 * c1 - v3 * s1);
            k_out[out_base + i3] = T(v3 * c1 + v1 * s1);
          }
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &FusedGateUpSwigluQmv4BitKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_fused_gate_up_swiglu_qmv4_u4",
                             {"x", "w", "scales", "biases"}, {"y"},
                             R"(
        constexpr int num_simds = 4;
        constexpr int results_per_simd = 2;

        uint simd_lid = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint out_row =
            threadgroup_position_in_grid.y * (num_simds * results_per_simd) +
            simd_gid * results_per_simd;

        constexpr int row_u32 = K / 8;
        constexpr int row_g = K / 64;
        uint w_lane_off = simd_lid * 4;
        uint g_lane_off = simd_lid / 2;

        float g_res[2] = {0.0f, 0.0f};
        float u_res[2] = {0.0f, 0.0f};
        float xt[32];

        for (int k = 0; k < K; k += 1024) {
          float sum = 0.0f;
          uint x_base = k + simd_lid * 32;
          for (int i = 0; i < 32; i += 4) {
            float a0 = float(x[x_base + i + 0]);
            float a1 = float(x[x_base + i + 1]);
            float a2 = float(x[x_base + i + 2]);
            float a3 = float(x[x_base + i + 3]);
            sum += a0 + a1 + a2 + a3;
            xt[i + 0] = a0;
            xt[i + 1] = a1 * (1.0f / 16.0f);
            xt[i + 2] = a2 * (1.0f / 256.0f);
            xt[i + 3] = a3 * (1.0f / 4096.0f);
          }

          int k_u32 = k / 8;
          int k_g = k / 64;
          for (int r = 0; r < 2; ++r) {
            int g_row = out_row + r;
            uint4 gp = *((const device uint4*)(w + g_row * row_u32 + k_u32 + w_lane_off));
            uint16_t p0 = uint16_t(gp.x & 0xffffu), p1 = uint16_t(gp.x >> 16);
            uint16_t p2 = uint16_t(gp.y & 0xffffu), p3 = uint16_t(gp.y >> 16);
            uint16_t p4 = uint16_t(gp.z & 0xffffu), p5 = uint16_t(gp.z >> 16);
            uint16_t p6 = uint16_t(gp.w & 0xffffu), p7 = uint16_t(gp.w >> 16);
            float gs = float(scales[g_row * row_g + k_g + g_lane_off]);
            float gb = float(biases[g_row * row_g + k_g + g_lane_off]);
            float gacc =
                xt[0] * float(p0 & 0x000fu) + xt[1] * float(p0 & 0x00f0u) +
                xt[2] * float(p0 & 0x0f00u) + xt[3] * float(p0 & 0xf000u) +
                xt[4] * float(p1 & 0x000fu) + xt[5] * float(p1 & 0x00f0u) +
                xt[6] * float(p1 & 0x0f00u) + xt[7] * float(p1 & 0xf000u) +
                xt[8] * float(p2 & 0x000fu) + xt[9] * float(p2 & 0x00f0u) +
                xt[10] * float(p2 & 0x0f00u) + xt[11] * float(p2 & 0xf000u) +
                xt[12] * float(p3 & 0x000fu) + xt[13] * float(p3 & 0x00f0u) +
                xt[14] * float(p3 & 0x0f00u) + xt[15] * float(p3 & 0xf000u) +
                xt[16] * float(p4 & 0x000fu) + xt[17] * float(p4 & 0x00f0u) +
                xt[18] * float(p4 & 0x0f00u) + xt[19] * float(p4 & 0xf000u) +
                xt[20] * float(p5 & 0x000fu) + xt[21] * float(p5 & 0x00f0u) +
                xt[22] * float(p5 & 0x0f00u) + xt[23] * float(p5 & 0xf000u) +
                xt[24] * float(p6 & 0x000fu) + xt[25] * float(p6 & 0x00f0u) +
                xt[26] * float(p6 & 0x0f00u) + xt[27] * float(p6 & 0xf000u) +
                xt[28] * float(p7 & 0x000fu) + xt[29] * float(p7 & 0x00f0u) +
                xt[30] * float(p7 & 0x0f00u) + xt[31] * float(p7 & 0xf000u);
            g_res[r] += gs * gacc + gb * sum;

            int u_row = D + out_row + r;
            uint4 up = *((const device uint4*)(w + u_row * row_u32 + k_u32 + w_lane_off));
            uint16_t q0 = uint16_t(up.x & 0xffffu), q1 = uint16_t(up.x >> 16);
            uint16_t q2 = uint16_t(up.y & 0xffffu), q3 = uint16_t(up.y >> 16);
            uint16_t q4 = uint16_t(up.z & 0xffffu), q5 = uint16_t(up.z >> 16);
            uint16_t q6 = uint16_t(up.w & 0xffffu), q7 = uint16_t(up.w >> 16);
            float us = float(scales[u_row * row_g + k_g + g_lane_off]);
            float ub = float(biases[u_row * row_g + k_g + g_lane_off]);
            float uacc =
                xt[0] * float(q0 & 0x000fu) + xt[1] * float(q0 & 0x00f0u) +
                xt[2] * float(q0 & 0x0f00u) + xt[3] * float(q0 & 0xf000u) +
                xt[4] * float(q1 & 0x000fu) + xt[5] * float(q1 & 0x00f0u) +
                xt[6] * float(q1 & 0x0f00u) + xt[7] * float(q1 & 0xf000u) +
                xt[8] * float(q2 & 0x000fu) + xt[9] * float(q2 & 0x00f0u) +
                xt[10] * float(q2 & 0x0f00u) + xt[11] * float(q2 & 0xf000u) +
                xt[12] * float(q3 & 0x000fu) + xt[13] * float(q3 & 0x00f0u) +
                xt[14] * float(q3 & 0x0f00u) + xt[15] * float(q3 & 0xf000u) +
                xt[16] * float(q4 & 0x000fu) + xt[17] * float(q4 & 0x00f0u) +
                xt[18] * float(q4 & 0x0f00u) + xt[19] * float(q4 & 0xf000u) +
                xt[20] * float(q5 & 0x000fu) + xt[21] * float(q5 & 0x00f0u) +
                xt[22] * float(q5 & 0x0f00u) + xt[23] * float(q5 & 0xf000u) +
                xt[24] * float(q6 & 0x000fu) + xt[25] * float(q6 & 0x00f0u) +
                xt[26] * float(q6 & 0x0f00u) + xt[27] * float(q6 & 0xf000u) +
                xt[28] * float(q7 & 0x000fu) + xt[29] * float(q7 & 0x00f0u) +
                xt[30] * float(q7 & 0x0f00u) + xt[31] * float(q7 & 0xf000u);
            u_res[r] += us * uacc + ub * sum;
          }
        }

        for (int r = 0; r < 2; ++r) {
          float gv = simd_sum(g_res[r]);
          float uv = simd_sum(u_res[r]);
          if (simd_lid == 0) {
            float sig = 1.0f / (1.0f + metal::exp(-gv));
            y[out_row + r] = T(gv * sig * uv);
          }
        }
      )");
  return kernel;
}

bool CanUseFusedQmv4Bit(const mx::array &x, const QuantizationConfig &quant,
                        bool has_scales, bool has_biases, bool has_bias,
                        int out_rows, int k_divisor = 512) {
  const int in_cols = x.shape(-1);
  return UseMetalFusedKernels() && x.ndim() == 3 && x.shape(0) == 1 &&
         x.shape(1) == 1 && has_scales && has_biases && !has_bias &&
         quant.bits == 4 && quant.group_size == 64 && quant.mode == "affine" &&
         in_cols % k_divisor == 0 && out_rows % 8 == 0;
}

const mx::fast::CustomKernelFunction &FusedLmHeadArgmaxStage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_lm_head_argmax_stage1_u4", {"x", "w", "scales", "biases"},
      {"partial_vals", "partial_idxs"},
      R"(
        constexpr int num_simds = 4;
        constexpr int rows_per_simd = 8;

        uint simd_lid = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint tg_id = threadgroup_position_in_grid.y;
        uint base_row =
            tg_id * (num_simds * rows_per_simd) + simd_gid * rows_per_simd;

        constexpr int row_u32 = K / 8;
        constexpr int row_g = K / 64;
        uint w_lane_off = simd_lid * 4;
        uint g_lane_off = simd_lid / 2;

        float best_val = -INFINITY;
        uint best_idx = 0;

        for (int r = 0; r < rows_per_simd; ++r) {
          uint row = base_row + r;
          if (row < N) {
            float total = 0.0f;
            for (int k = 0; k < K; k += 1024) {
              float xt[32];
              float sum = 0.0f;
              uint x_base = k + simd_lid * 32;
              for (int i = 0; i < 32; i += 4) {
                float a0 = float(x[x_base + i + 0]);
                float a1 = float(x[x_base + i + 1]);
                float a2 = float(x[x_base + i + 2]);
                float a3 = float(x[x_base + i + 3]);
                sum += a0 + a1 + a2 + a3;
                xt[i + 0] = a0;
                xt[i + 1] = a1 * (1.0f / 16.0f);
                xt[i + 2] = a2 * (1.0f / 256.0f);
                xt[i + 3] = a3 * (1.0f / 4096.0f);
              }
              int k_u32 = k / 8;
              int k_g = k / 64;
              uint4 p = *((const device uint4*)(w + row * row_u32 + k_u32 + w_lane_off));
              uint16_t p0 = uint16_t(p.x & 0xffffu), p1 = uint16_t(p.x >> 16);
              uint16_t p2 = uint16_t(p.y & 0xffffu), p3 = uint16_t(p.y >> 16);
              uint16_t p4 = uint16_t(p.z & 0xffffu), p5 = uint16_t(p.z >> 16);
              uint16_t p6 = uint16_t(p.w & 0xffffu), p7 = uint16_t(p.w >> 16);
              float s = float(scales[row * row_g + k_g + g_lane_off]);
              float b = float(biases[row * row_g + k_g + g_lane_off]);
              float acc =
                  xt[0] * float(p0 & 0x000fu) + xt[1] * float(p0 & 0x00f0u) +
                  xt[2] * float(p0 & 0x0f00u) + xt[3] * float(p0 & 0xf000u) +
                  xt[4] * float(p1 & 0x000fu) + xt[5] * float(p1 & 0x00f0u) +
                  xt[6] * float(p1 & 0x0f00u) + xt[7] * float(p1 & 0xf000u) +
                  xt[8] * float(p2 & 0x000fu) + xt[9] * float(p2 & 0x00f0u) +
                  xt[10] * float(p2 & 0x0f00u) + xt[11] * float(p2 & 0xf000u) +
                  xt[12] * float(p3 & 0x000fu) + xt[13] * float(p3 & 0x00f0u) +
                  xt[14] * float(p3 & 0x0f00u) + xt[15] * float(p3 & 0xf000u) +
                  xt[16] * float(p4 & 0x000fu) + xt[17] * float(p4 & 0x00f0u) +
                  xt[18] * float(p4 & 0x0f00u) + xt[19] * float(p4 & 0xf000u) +
                  xt[20] * float(p5 & 0x000fu) + xt[21] * float(p5 & 0x00f0u) +
                  xt[22] * float(p5 & 0x0f00u) + xt[23] * float(p5 & 0xf000u) +
                  xt[24] * float(p6 & 0x000fu) + xt[25] * float(p6 & 0x00f0u) +
                  xt[26] * float(p6 & 0x0f00u) + xt[27] * float(p6 & 0xf000u) +
                  xt[28] * float(p7 & 0x000fu) + xt[29] * float(p7 & 0x00f0u) +
                  xt[30] * float(p7 & 0x0f00u) + xt[31] * float(p7 & 0xf000u);
              total += s * acc + b * sum;
            }
            float val_t = float(T(simd_sum(total)));
            if (simd_lid == 0 && val_t > best_val) {
              best_val = val_t;
              best_idx = row;
            }
          }
        }

        threadgroup float s_vals[4];
        threadgroup uint s_idxs[4];
        if (simd_lid == 0) {
          s_vals[simd_gid] = best_val;
          s_idxs[simd_gid] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0 && simd_lid == 0) {
          float mv = s_vals[0];
          uint mi = s_idxs[0];
          for (int i = 1; i < 4; ++i) {
            if (s_vals[i] > mv) {
              mv = s_vals[i];
              mi = s_idxs[i];
            }
          }
          partial_vals[tg_id] = mv;
          partial_idxs[tg_id] = mi;
        }
      )");
  return kernel;
}

const mx::fast::CustomKernelFunction &FusedLmHeadArgmaxStage2Kernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_lm_head_argmax_stage2",
                             {"partial_vals", "partial_idxs"}, {"out_id"},
                             R"(
        uint tid = thread_position_in_threadgroup.x;
        float best_val = -INFINITY;
        uint best_idx = 0;
        for (uint i = tid; i < COUNT; i += 256) {
          float v = partial_vals[i];
          uint idx = partial_idxs[i];
          if (v > best_val || (v == best_val && idx < best_idx)) {
            best_val = v;
            best_idx = idx;
          }
        }

        threadgroup float s_vals[256];
        threadgroup uint s_idxs[256];
        s_vals[tid] = best_val;
        s_idxs[tid] = best_idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128; stride > 0; stride >>= 1) {
          if (tid < stride) {
            float ov = s_vals[tid + stride];
            uint oi = s_idxs[tid + stride];
            if (ov > s_vals[tid] || (ov == s_vals[tid] && oi < s_idxs[tid])) {
              s_vals[tid] = ov;
              s_idxs[tid] = oi;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
          out_id[0] = s_idxs[0];
        }
      )");
  return kernel;
}

mx::array MakeRopeInvFreq(float rope_theta) {
  std::vector<float> inv_freq(kFusedHeadDim / 2);
  for (int i = 0; i < kFusedHeadDim / 2; ++i) {
    inv_freq[i] = static_cast<float>(std::pow(
        static_cast<double>(rope_theta),
        -static_cast<double>(2 * i) / static_cast<double>(kFusedHeadDim)));
  }
  return mx::array(inv_freq.data(), {kFusedHeadDim / 2}, mx::float32);
}

mx::array ScaledDotProductAttentionRow(const mx::array &queries,
                                       const mx::array &keys,
                                       const mx::array &values, float scale,
                                       int query_length) {
  const int key_length = keys.shape(2);
  if (query_length >= kSdpaSteelPadMinQueries &&
      query_length <= kSdpaSteelPadMaxQueries &&
      key_length >= kSdpaSteelPadTargetQueries &&
      key_length <= kSdpaSteelPadMaxKeys) {
    const int pad_count = kSdpaSteelPadTargetQueries - query_length;
    const mx::array padded_queries =
        mx::concatenate({mx::zeros({queries.shape(0), queries.shape(1),
                                    pad_count, queries.shape(3)},
                                   queries.dtype()),
                         queries},
                        2);
    const mx::array padded_output = mx::fast::scaled_dot_product_attention(
        padded_queries, keys, values, scale, /*window_size=*/-1, "causal");
    return mx::slice(padded_output, {0, 0, pad_count, 0},
                     {padded_output.shape(0), padded_output.shape(1),
                      kSdpaSteelPadTargetQueries, padded_output.shape(3)});
  } else {
    return mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, /*window_size=*/-1,
        query_length > 1 ? "causal" : "");
  }
}

} // namespace

Qwen3DecoderConfig
Qwen3DecoderConfig::FromJson(const nlohmann::json &text_config) {
  // note (wilsonzheng0327): newer configs keep rope_theta under
  // rope_parameters.
  const nlohmann::json &rope = text_config.contains("rope_parameters")
                                   ? text_config.at("rope_parameters")
                                   : text_config;
  Qwen3DecoderConfig config{text_config.at("num_hidden_layers").get<int>(),
                            text_config.at("num_attention_heads").get<int>(),
                            text_config.at("num_key_value_heads").get<int>(),
                            text_config.at("head_dim").get<int>(),
                            text_config.at("rms_norm_eps").get<float>(),
                            rope.at("rope_theta").get<float>()};
  config.hidden_size = text_config.at("hidden_size").get<int>();
  config.vocab_size = text_config.at("vocab_size").get<int>();
  return config;
}

namespace {

// Left-pads each row to the longest and stacks the rows.
mx::array StackRows(const std::vector<mx::array> &rows) {
  int longest = 0;
  for (const mx::array &row : rows) {
    longest = std::max(longest, row.shape(2));
  }
  std::vector<mx::array> padded;
  for (const mx::array &row : rows) {
    const int pad = longest - row.shape(2);
    if (pad > 0) {
      padded.push_back(mx::concatenate(
          {mx::zeros({1, row.shape(1), pad, row.shape(3)}, row.dtype()), row},
          2));
    } else {
      padded.push_back(row);
    }
  }
  return mx::concatenate(padded, 0);
}

} // namespace

BatchedKVCache::BatchedKVCache(
    const std::vector<std::pair<mx::array, mx::array>> &rows)
    : keys_(StackRows([&] {
        std::vector<mx::array> keys;
        for (const auto &row : rows) {
          keys.push_back(row.first);
        }
        return keys;
      }())),
      values_(StackRows([&] {
        std::vector<mx::array> values;
        for (const auto &row : rows) {
          values.push_back(row.second);
        }
        return values;
      }())) {
  int longest = 0;
  for (const auto &row : rows) {
    longest = std::max(longest, row.first.shape(2));
  }
  end_ = longest;
}

std::pair<mx::array, mx::array>
BatchedKVCache::Append(const mx::array &keys, const mx::array &values) {
  // Grown a step at a time, like KVCache, so the reservation follows the
  // tokens decoded rather than the largest budget in the batch.
  if (end_ + 1 > capacity()) {
    const auto grown = [](const mx::array &heads) {
      return mx::concatenate(
          {heads, mx::zeros({heads.shape(0), heads.shape(1),
                             omni_common::kKvCacheStepTokens, heads.shape(3)},
                            heads.dtype())},
          2);
    };
    keys_ = grown(keys_);
    values_ = grown(values_);
  } else {
  }
  const mx::Shape start = {0, 0, end_, 0};
  const mx::Shape stop = {keys.shape(0), keys.shape(1), end_ + 1,
                          keys.shape(3)};
  keys_ = mx::slice_update(keys_, keys, start, stop);
  values_ = mx::slice_update(values_, values, start, stop);
  end_ += 1;
  const mx::Shape fetched = {keys_.shape(0), keys_.shape(1), end_,
                             keys_.shape(3)};
  return {mx::slice(keys_, {0, 0, 0, 0}, fetched),
          mx::slice(values_, {0, 0, 0, 0}, fetched)};
}

Qwen3Decoder::Qwen3Decoder(omni_common::Checkpoint &checkpoint,
                           std::string prefix, Qwen3DecoderConfig config)
    : checkpoint_(checkpoint), prefix_(std::move(prefix)), config_(config),
      kernel_params_(
          mx::array({config.rms_norm_eps, config.rope_theta}, mx::float32)),
      rope_inv_freq_(MakeRopeInvFreq(config.rope_theta)) {
  fused_qkv_.reserve(config_.num_hidden_layers);
  fused_gate_up_.reserve(config_.num_hidden_layers);
  mx::async_eval({kernel_params_, rope_inv_freq_});
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const std::string layer_prefix = Name("layers." + std::to_string(layer));
    const std::vector<std::string> qkv_prefixes = {
        layer_prefix + ".self_attn.q_proj", layer_prefix + ".self_attn.k_proj",
        layer_prefix + ".self_attn.v_proj"};
    auto qkv = TryFuseLinear(checkpoint, qkv_prefixes);
    if (qkv.has_value()) {
      std::vector<mx::array> eval_list = {qkv->weight};
      if (qkv->scales.has_value()) {
        eval_list.push_back(*qkv->scales);
      } else {
      }
      if (qkv->biases.has_value()) {
        eval_list.push_back(*qkv->biases);
      } else {
      }
      if (qkv->bias.has_value()) {
        eval_list.push_back(*qkv->bias);
      } else {
      }
      mx::eval(eval_list);
      for (const std::string &item_prefix : qkv_prefixes) {
        checkpoint.EraseLinear(item_prefix);
      }
    } else {
    }
    fused_qkv_.push_back(std::move(qkv));

    const std::vector<std::string> gate_up_prefixes = {
        layer_prefix + ".mlp.gate_proj", layer_prefix + ".mlp.up_proj"};
    auto gate_up = TryFuseLinear(checkpoint, gate_up_prefixes);
    if (gate_up.has_value()) {
      std::vector<mx::array> eval_list = {gate_up->weight};
      if (gate_up->scales.has_value()) {
        eval_list.push_back(*gate_up->scales);
      } else {
      }
      if (gate_up->biases.has_value()) {
        eval_list.push_back(*gate_up->biases);
      } else {
      }
      if (gate_up->bias.has_value()) {
        eval_list.push_back(*gate_up->bias);
      } else {
      }
      mx::eval(eval_list);
      for (const std::string &item_prefix : gate_up_prefixes) {
        checkpoint.EraseLinear(item_prefix);
      }
    } else {
    }
    fused_gate_up_.push_back(std::move(gate_up));
  }
}

std::optional<Qwen3Decoder::FusedLinear>
Qwen3Decoder::TryFuseLinear(const omni_common::Checkpoint &checkpoint,
                            const std::vector<std::string> &prefixes) {
  if (prefixes.empty()) {
    return std::nullopt;
  } else {
  }
  const bool quantized = checkpoint.Has(prefixes[0] + ".scales");
  const bool has_biases = checkpoint.Has(prefixes[0] + ".biases");
  const bool has_bias = checkpoint.Has(prefixes[0] + ".bias");
  const QuantizationConfig quantization = checkpoint.Quantization(prefixes[0]);

  std::vector<mx::array> weights;
  std::vector<mx::array> scales;
  std::vector<mx::array> biases;
  std::vector<mx::array> linear_biases;
  weights.reserve(prefixes.size());
  for (const std::string &item_prefix : prefixes) {
    if (!checkpoint.Has(item_prefix + ".weight")) {
      return std::nullopt;
    } else if (checkpoint.Has(item_prefix + ".scales") != quantized ||
               checkpoint.Has(item_prefix + ".biases") != has_biases ||
               checkpoint.Has(item_prefix + ".bias") != has_bias) {
      return std::nullopt;
    } else {
    }
    if (quantized) {
      const QuantizationConfig &item_quant =
          checkpoint.Quantization(item_prefix);
      if (item_quant.group_size != quantization.group_size ||
          item_quant.bits != quantization.bits ||
          item_quant.mode != quantization.mode) {
        return std::nullopt;
      } else {
      }
      scales.push_back(checkpoint.Weight(item_prefix + ".scales"));
      if (has_biases) {
        biases.push_back(checkpoint.Weight(item_prefix + ".biases"));
      } else {
      }
    } else {
    }
    weights.push_back(checkpoint.Weight(item_prefix + ".weight"));
    if (has_bias) {
      linear_biases.push_back(checkpoint.Weight(item_prefix + ".bias"));
    } else {
    }
  }

  FusedLinear fused{mx::concatenate(weights, 0), std::nullopt, std::nullopt,
                    std::nullopt, quantization};
  if (quantized) {
    fused.scales = mx::concatenate(scales, 0);
    if (has_biases) {
      fused.biases = mx::concatenate(biases, 0);
    } else {
    }
  } else {
  }
  if (has_bias) {
    fused.bias = mx::concatenate(linear_biases, 0);
  } else {
  }
  return fused;
}

Qwen3Decoder::FusedLinear Qwen3Decoder::SliceFusedRows(const FusedLinear &fused,
                                                       int start_row,
                                                       int stop_row) {
  FusedLinear sliced{mx::slice(fused.weight, {start_row, 0},
                               {stop_row, fused.weight.shape(1)}),
                     std::nullopt, std::nullopt, std::nullopt,
                     fused.quantization};
  if (fused.scales.has_value()) {
    sliced.scales = mx::slice(*fused.scales, {start_row, 0},
                              {stop_row, fused.scales->shape(1)});
  } else {
  }
  if (fused.biases.has_value()) {
    sliced.biases = mx::slice(*fused.biases, {start_row, 0},
                              {stop_row, fused.biases->shape(1)});
  } else {
  }
  if (fused.bias.has_value()) {
    sliced.bias = mx::slice(*fused.bias, {start_row}, {stop_row});
  } else {
  }
  return sliced;
}

mx::array Qwen3Decoder::ProjectFused(const mx::array &x,
                                     const FusedLinear &fused) {
  if (fused.scales.has_value()) {
    mx::array y =
        mx::quantized_matmul(x, fused.weight, *fused.scales, fused.biases, true,
                             fused.quantization.group_size,
                             fused.quantization.bits, fused.quantization.mode);
    if (fused.bias.has_value()) {
      return mx::add(y, *fused.bias);
    } else {
      return y;
    }
  } else if (fused.bias.has_value()) {
    return mx::addmm(*fused.bias, x, mx::transpose(fused.weight));
  } else {
    return mx::matmul(x, mx::transpose(fused.weight));
  }
}

std::string Qwen3Decoder::Name(const std::string &suffix) const {
  return prefix_.empty() ? suffix : prefix_ + "." + suffix;
}

mx::array Qwen3Decoder::ProjectionInput(const mx::array &x,
                                        const std::string &norm_prefix) const {
  const mx::array normed =
      checkpoint_.RmsNorm(x, norm_prefix, config_.rms_norm_eps);
  return config_.projection_dtype
             ? mx::astype(normed, *config_.projection_dtype)
             : normed;
}

mx::array Qwen3Decoder::Project(const mx::array &x,
                                const std::string &prefix) const {
  return checkpoint_.Linear(x, prefix);
}

mx::array Qwen3Decoder::OutputProjection(const mx::array &x) const {
  const std::string projection = Name("output_projection");
  return checkpoint_.Has(projection + ".weight")
             ? checkpoint_.Linear(x, projection)
             : checkpoint_.TiedProjection(x, Name("embed_tokens"));
}

mx::array Qwen3Decoder::EmbedTokens(const mx::array &ids) const {
  return checkpoint_.Embed(ids, Name("embed_tokens"));
}

mx::array Qwen3Decoder::Queries(const mx::array &normed, int layer,
                                const std::string &prefix) const {
  const int query_dim = config_.num_attention_heads * config_.head_dim;
  const mx::array projected =
      fused_qkv_[layer].has_value()
          ? ProjectFused(normed,
                         SliceFusedRows(*fused_qkv_[layer], 0, query_dim))
          : Project(normed, prefix + ".self_attn.q_proj");
  mx::array queries =
      mx::reshape(projected, {normed.shape(0), normed.shape(1),
                              config_.num_attention_heads, config_.head_dim});
  if (config_.has_query_key_norm) {
    queries = checkpoint_.RmsNorm(queries, prefix + ".self_attn.q_norm",
                                  config_.rms_norm_eps);
  } else {
  }
  return mx::transpose(queries, {0, 2, 1, 3});
}

float Qwen3Decoder::AttentionScale() const {
  return static_cast<float>(
      std::pow(static_cast<double>(config_.head_dim), -0.5));
}

mx::array Qwen3Decoder::AttentionOutputAndMlp(const mx::array &x,
                                              const mx::array &attended,
                                              int layer,
                                              const std::string &prefix) const {
  const mx::array attn_flat = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                          {x.shape(0), x.shape(1), -1});
  const std::string o_proj_prefix = prefix + ".self_attn.o_proj";
  const mx::array &o_weight = checkpoint_.Weight(o_proj_prefix + ".weight");
  const bool use_fused_o_add =
      !config_.projection_dtype.has_value() && x.dtype() == attn_flat.dtype() &&
      CanUseFusedQmv4Bit(attn_flat, checkpoint_.Quantization(o_proj_prefix),
                         checkpoint_.Has(o_proj_prefix + ".scales"),
                         checkpoint_.Has(o_proj_prefix + ".biases"),
                         checkpoint_.Has(o_proj_prefix + ".bias"),
                         o_weight.shape(0), /*k_divisor=*/1024);
  mx::array hidden = x;
  mx::array mlp_input = x;
  if (use_fused_o_add) {
    const int out_rows = o_weight.shape(0);
    hidden = FusedQmvAdd4BitKernel()(
        {attn_flat, o_weight, checkpoint_.Weight(o_proj_prefix + ".scales"),
         checkpoint_.Weight(o_proj_prefix + ".biases"), x},
        {x.shape()}, {x.dtype()}, {32, out_rows / 2, 1}, {32, 4, 1},
        {{"T", x.dtype()}, {"K", attn_flat.shape(-1)}}, std::nullopt, false,
        {})[0];
    mlp_input = ProjectionInput(hidden, prefix + ".post_attention_layernorm");
  } else {
    const mx::array projected_attn = Project(attn_flat, o_proj_prefix);
    const int hidden_dim = x.shape(-1);
    if (UseMetalFusedKernels() && !config_.projection_dtype.has_value() &&
        x.dtype() == projected_attn.dtype() &&
        hidden_dim <= kFusedRmsThreads * kFusedRmsMaxRegisterElements) {
      const int row_count = x.shape(0) * x.shape(1);
      const std::vector<mx::array> fused_norm = FusedAddRmsNormKernel()(
          {x, projected_attn,
           checkpoint_.Weight(prefix + ".post_attention_layernorm.weight"),
           kernel_params_},
          {x.shape(), x.shape()}, {x.dtype(), x.dtype()},
          {kFusedRmsThreads, row_count, 1}, {kFusedRmsThreads, 1, 1},
          {{"T", x.dtype()}, {"D", hidden_dim}}, std::nullopt, false, {});
      hidden = fused_norm[0];
      mlp_input = fused_norm[1];
    } else {
      hidden = mx::add(x, projected_attn);
      mlp_input = ProjectionInput(hidden, prefix + ".post_attention_layernorm");
    }
  }

  mx::array activated = mlp_input;
  if (fused_gate_up_[layer].has_value()) {
    const FusedLinear &gu = *fused_gate_up_[layer];
    const int intermediate_dim = gu.weight.shape(0) / 2;
    if (CanUseFusedQmv4Bit(mlp_input, gu.quantization, gu.scales.has_value(),
                           gu.biases.has_value(), gu.bias.has_value(),
                           intermediate_dim, /*k_divisor=*/1024)) {
      activated = FusedGateUpSwigluQmv4BitKernel()(
          {mlp_input, gu.weight, *gu.scales, *gu.biases},
          {{1, 1, intermediate_dim}}, {mlp_input.dtype()},
          {32, intermediate_dim / 2, 1}, {32, 4, 1},
          {{"T", mlp_input.dtype()},
           {"K", mlp_input.shape(-1)},
           {"D", intermediate_dim}},
          std::nullopt, false, {})[0];
    } else {
      const mx::array gate_up = ProjectFused(mlp_input, gu);
      if (UseMetalFusedKernels()) {
        const int total_elements =
            gate_up.shape(0) * gate_up.shape(1) * intermediate_dim;
        activated = FusedSwigluCatKernel()(
            {gate_up}, {{gate_up.shape(0), gate_up.shape(1), intermediate_dim}},
            {gate_up.dtype()}, {total_elements, 1, 1}, {kFusedRmsThreads, 1, 1},
            {{"T", gate_up.dtype()}, {"D", intermediate_dim}}, std::nullopt,
            false, {})[0];
      } else {
        const mx::array gate =
            mx::slice(gate_up, {0, 0, 0},
                      {gate_up.shape(0), gate_up.shape(1), intermediate_dim});
        const mx::array up =
            mx::slice(gate_up, {0, 0, intermediate_dim},
                      {gate_up.shape(0), gate_up.shape(1), gate_up.shape(2)});
        activated = omni_common::Swiglu(gate, up);
      }
    }
  } else {
    activated =
        omni_common::Swiglu(Project(mlp_input, prefix + ".mlp.gate_proj"),
                            Project(mlp_input, prefix + ".mlp.up_proj"));
  }

  const std::string down_proj_prefix = prefix + ".mlp.down_proj";
  const mx::array &down_weight =
      checkpoint_.Weight(down_proj_prefix + ".weight");
  if (!config_.projection_dtype.has_value() &&
      hidden.dtype() == activated.dtype() &&
      CanUseFusedQmv4Bit(activated, checkpoint_.Quantization(down_proj_prefix),
                         checkpoint_.Has(down_proj_prefix + ".scales"),
                         checkpoint_.Has(down_proj_prefix + ".biases"),
                         checkpoint_.Has(down_proj_prefix + ".bias"),
                         down_weight.shape(0), /*k_divisor=*/1024)) {
    const int out_rows = down_weight.shape(0);
    return FusedQmvAdd4BitKernel()(
        {activated, down_weight,
         checkpoint_.Weight(down_proj_prefix + ".scales"),
         checkpoint_.Weight(down_proj_prefix + ".biases"), hidden},
        {hidden.shape()}, {hidden.dtype()}, {32, out_rows / 2, 1}, {32, 4, 1},
        {{"T", hidden.dtype()}, {"K", activated.shape(-1)}}, std::nullopt,
        false, {})[0];
  } else {
    return mx::add(hidden, Project(activated, down_proj_prefix));
  }
}

mx::array Qwen3Decoder::Layer(
    const mx::array &x, int layer, const std::vector<int> &row_lengths,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  const std::string prefix = Name("layers." + std::to_string(layer));

  if (UseMetalFusedKernels() && row_lengths.size() == 1 &&
      fused_qkv_[layer].has_value() && config_.head_dim == kFusedHeadDim &&
      config_.has_query_key_norm && !config_.traditional_rope) {
    const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
    const FusedLinear &fused_qkv = *fused_qkv_[layer];
    const int batch_size = x.shape(0);
    const int seq_len = x.shape(1);
    KVCache &cache = (*row_caches[0])[layer];
    const int32_t cache_offset = cache.offset();
    const mx::array offset_array(&cache_offset, {1}, mx::int32);
    const int total_heads =
        config_.num_attention_heads + 2 * config_.num_key_value_heads;
    std::vector<mx::array> qkv_heads;
    if (CanUseFusedQmv4Bit(
            normed, fused_qkv.quantization, fused_qkv.scales.has_value(),
            fused_qkv.biases.has_value(), fused_qkv.bias.has_value(),
            fused_qkv.weight.shape(0), /*k_divisor=*/1024)) {
      qkv_heads = MegaFusedQkvQmv4NormRopeKernel()(
          {normed, fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
           checkpoint_.Weight(prefix + ".self_attn.q_norm.weight"),
           checkpoint_.Weight(prefix + ".self_attn.k_norm.weight"),
           offset_array, kernel_params_, rope_inv_freq_},
          {{1, config_.num_attention_heads, 1, kFusedHeadDim},
           {1, config_.num_key_value_heads, 1, kFusedHeadDim},
           {1, config_.num_key_value_heads, 1, kFusedHeadDim}},
          {normed.dtype(), normed.dtype(), normed.dtype()},
          {32, total_heads * 4, 1}, {32, 4, 1},
          {{"T", normed.dtype()},
           {"K", normed.shape(-1)},
           {"H_q", config_.num_attention_heads},
           {"H_kv", config_.num_key_value_heads}},
          std::nullopt, false, {});
    } else {
      const mx::array qkv = ProjectFused(normed, fused_qkv);
      qkv_heads = FusedQkvNormRopeKernel()(
          {qkv, checkpoint_.Weight(prefix + ".self_attn.q_norm.weight"),
           checkpoint_.Weight(prefix + ".self_attn.k_norm.weight"),
           offset_array, kernel_params_, rope_inv_freq_},
          {{batch_size, config_.num_attention_heads, seq_len, kFusedHeadDim},
           {batch_size, config_.num_key_value_heads, seq_len, kFusedHeadDim},
           {batch_size, config_.num_key_value_heads, seq_len, kFusedHeadDim}},
          {qkv.dtype(), qkv.dtype(), qkv.dtype()},
          {32, total_heads * seq_len, batch_size}, {32, 1, 1},
          {{"T", qkv.dtype()},
           {"H_q", config_.num_attention_heads},
           {"H_kv", config_.num_key_value_heads}},
          std::nullopt, false, {});
    }
    const auto [filled_keys, filled_values] =
        cache.UpdateAndFetch(qkv_heads[1], qkv_heads[2]);
    const mx::array attended =
        ScaledDotProductAttentionRow(qkv_heads[0], filled_keys, filled_values,
                                     AttentionScale(), row_lengths[0]);
    return AttentionOutputAndMlp(x, attended, layer, prefix);
  } else {
  }

  const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
  const mx::array queries = Queries(normed, layer, prefix);
  // Each row's queries rotate at its cache's positions before the row's keys
  // extend it. A slice over a whole axis is the array itself, so one row
  // builds no extra operations.
  std::vector<mx::array> row_queries;
  int start = 0;
  for (size_t row = 0; row < row_lengths.size(); ++row) {
    row_queries.push_back(
        Rotated(mx::slice(queries, {0, 0, start, 0},
                          {queries.shape(0), queries.shape(1),
                           start + row_lengths[row], queries.shape(3)}),
                (*row_caches[row])[layer]));
    start += row_lengths[row];
  }
  const auto [keys, values] = UnrotatedKeysValues(normed, layer, prefix);
  const auto filled = AppendRows(keys, values, layer, row_lengths, row_caches);
  std::vector<mx::array> attended;
  for (size_t row = 0; row < row_lengths.size(); ++row) {
    attended.push_back(ScaledDotProductAttentionRow(
        row_queries[row], filled[row].first, filled[row].second,
        AttentionScale(), row_lengths[row]));
  }
  return AttentionOutputAndMlp(x, mx::concatenate(attended, 2), layer, prefix);
}

mx::array Qwen3Decoder::Forward(const mx::array &embeddings,
                                std::vector<KVCache> &caches,
                                const std::vector<int> &capture_layers,
                                std::vector<mx::array> *captured,
                                const std::atomic<bool> *cancel) const {
  mx::array hidden = embeddings;
  // Note (Yucheng Hu): MLX frees temporaries per buffer, so eval per layer.
  // Note (XXXXRT666): only past kSingleGraphTokens, so a short input such as a
  // draft block or a code predictor's first step builds without waiting.
  const bool is_prefill = embeddings.shape(1) > kSingleGraphTokens;
  const std::vector<int> row_lengths = {embeddings.shape(1)};
  const std::vector<std::vector<KVCache> *> row_caches = {&caches};
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    if (std::count(capture_layers.begin(), capture_layers.end(), layer) > 0) {
      captured->push_back(hidden);
    } else {
    }
    const mx::array layer_input = hidden;
    hidden = Layer(hidden, layer, row_lengths, row_caches);
    if (is_prefill) {
      mx::async_eval(hidden);
      mx::eval(layer_input);
      // Note (XXXXRT666): a background decode stops within a layer when a
      // request needs the GPU (a session's shadow Final).
      if (cancel != nullptr && cancel->load()) {
        throw GenerationCancelled();
      } else {
      }
    } else {
    }
  }
  return hidden;
}

mx::array
Qwen3Decoder::ForwardRows(const mx::array &embeddings,
                          const std::vector<int> &row_lengths,
                          const std::vector<std::vector<KVCache> *> &row_caches,
                          const std::vector<int> &capture_layers,
                          std::vector<mx::array> *captured) const {
  mx::array hidden = embeddings;
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    if (std::count(capture_layers.begin(), capture_layers.end(), layer) > 0) {
      captured->push_back(hidden);
    } else {
    }
    hidden = Layer(hidden, layer, row_lengths, row_caches);
  }
  return hidden;
}

std::pair<mx::array, mx::array>
Qwen3Decoder::UnrotatedKeysValues(const mx::array &x, int layer,
                                  const std::string &prefix) const {
  const int batch = x.shape(0);
  const int length = x.shape(1);
  const int kv_head_count = config_.num_key_value_heads;
  const int head_dim = config_.head_dim;
  const int kv_dim = kv_head_count * head_dim;
  mx::array keys_flat = x;
  mx::array values_flat = x;
  if (fused_qkv_[layer].has_value()) {
    const int query_dim = config_.num_attention_heads * head_dim;
    const mx::array kv =
        ProjectFused(x, SliceFusedRows(*fused_qkv_[layer], query_dim,
                                       query_dim + 2 * kv_dim));
    keys_flat = mx::slice(kv, {0, 0, 0}, {batch, length, kv_dim});
    values_flat = mx::slice(kv, {0, 0, kv_dim}, {batch, length, 2 * kv_dim});
  } else {
    keys_flat = Project(x, prefix + ".self_attn.k_proj");
    values_flat = Project(x, prefix + ".self_attn.v_proj");
  }
  mx::array keys =
      mx::reshape(keys_flat, {batch, length, kv_head_count, head_dim});
  if (config_.has_query_key_norm) {
    keys = checkpoint_.RmsNorm(keys, prefix + ".self_attn.k_norm",
                               config_.rms_norm_eps);
  } else {
  }
  const mx::array values =
      mx::reshape(values_flat, {batch, length, kv_head_count, head_dim});
  return {mx::transpose(keys, {0, 2, 1, 3}),
          mx::transpose(values, {0, 2, 1, 3})};
}

std::vector<std::pair<mx::array, mx::array>> Qwen3Decoder::AppendRows(
    const mx::array &keys, const mx::array &values, int layer,
    const std::vector<int> &row_lengths,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  std::vector<std::pair<mx::array, mx::array>> filled;
  int start = 0;
  for (size_t row = 0; row < row_lengths.size(); ++row) {
    const int stop = start + row_lengths[row];
    const auto positions = [&](const mx::array &heads) {
      return mx::slice(heads, {0, 0, start, 0},
                       {heads.shape(0), heads.shape(1), stop, heads.shape(3)});
    };
    KVCache &cache = (*row_caches[row])[layer];
    filled.push_back(cache.UpdateAndFetch(Rotated(positions(keys), cache),
                                          positions(values)));
    start = stop;
  }
  return filled;
}

void Qwen3Decoder::AppendKeysValuesRows(
    const mx::array &hidden_states, const std::vector<int> &row_lengths,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto [keys, values] = UnrotatedKeysValues(
        hidden_states, layer, Name("layers." + std::to_string(layer)));
    AppendRows(keys, values, layer, row_lengths, row_caches);
  }
}

mx::array Qwen3Decoder::LastLogits(const mx::array &hidden_states) const {
  const int length = hidden_states.shape(1);
  const mx::array last = checkpoint_.RmsNorm(
      mx::slice(hidden_states, {0, length - 1, 0},
                {hidden_states.shape(0), length, hidden_states.shape(2)}),
      Name("norm"), config_.rms_norm_eps);
  const mx::array logits = OutputProjection(last);
  return mx::reshape(logits, {logits.shape(-1)});
}

mx::array Qwen3Decoder::ArgmaxLastLogits(const mx::array &hidden_states) const {
  const int length = hidden_states.shape(1);
  const mx::array last = checkpoint_.RmsNorm(
      mx::slice(hidden_states, {0, length - 1, 0},
                {hidden_states.shape(0), length, hidden_states.shape(2)}),
      Name("norm"), config_.rms_norm_eps);
  const std::string out_prefix =
      checkpoint_.Has(Name("output_projection.weight"))
          ? Name("output_projection")
          : Name("embed_tokens");
  const mx::array &out_weight = checkpoint_.Weight(out_prefix + ".weight");
  if (CanUseFusedQmv4Bit(last, checkpoint_.Quantization(out_prefix),
                         checkpoint_.Has(out_prefix + ".scales"),
                         checkpoint_.Has(out_prefix + ".biases"),
                         checkpoint_.Has(out_prefix + ".bias"),
                         out_weight.shape(0), /*k_divisor=*/1024)) {
    const int vocab_size = out_weight.shape(0);
    const int num_tgs = (vocab_size + 31) / 32;
    const std::vector<mx::array> stage1 = FusedLmHeadArgmaxStage1Kernel()(
        {last, out_weight, checkpoint_.Weight(out_prefix + ".scales"),
         checkpoint_.Weight(out_prefix + ".biases")},
        {{num_tgs}, {num_tgs}}, {mx::float32, mx::uint32}, {32, num_tgs * 4, 1},
        {32, 4, 1},
        {{"T", last.dtype()}, {"K", last.shape(-1)}, {"N", vocab_size}},
        std::nullopt, false, {});
    return FusedLmHeadArgmaxStage2Kernel()(
        {stage1[0], stage1[1]}, {{}}, {mx::uint32}, {256, 1, 1}, {256, 1, 1},
        {{"COUNT", num_tgs}}, std::nullopt, false, {})[0];
  } else {
    const mx::array logits = OutputProjection(last);
    return mx::argmax(mx::reshape(logits, {logits.shape(-1)}));
  }
}

mx::array Qwen3Decoder::Rotated(const mx::array &heads,
                                const KVCache &cache) const {
  return mx::fast::rope(heads, config_.head_dim, config_.traditional_rope,
                        config_.rope_theta, 1.0f, cache.offset());
}

mx::array Qwen3Decoder::Logits(const mx::array &hidden_states) const {
  const mx::array logits = OutputProjection(
      checkpoint_.RmsNorm(hidden_states, Name("norm"), config_.rms_norm_eps));
  return mx::reshape(logits, {hidden_states.shape(1), logits.shape(-1)});
}

mx::array Qwen3Decoder::BatchLayer(const mx::array &x, int layer,
                                   BatchedKVCache &cache,
                                   const mx::array &offsets,
                                   const mx::array &mask) const {
  const std::string prefix = Name("layers." + std::to_string(layer));
  const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
  // Each row rotates at its own position.
  const auto rotated = [&](const mx::array &heads) {
    return mx::fast::rope(heads, config_.head_dim, config_.traditional_rope,
                          config_.rope_theta, 1.0f, offsets);
  };
  const auto [keys, values] = UnrotatedKeysValues(normed, layer, prefix);
  auto [cached_keys, cached_values] = cache.Append(rotated(keys), values);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      rotated(Queries(normed, layer, prefix)), cached_keys, cached_values,
      AttentionScale(), /*window_size=*/-1, "array", mask);
  return AttentionOutputAndMlp(x, attended, layer, prefix);
}

void Qwen3Decoder::DecodeGreedyBatch(
    std::vector<PrefilledSequence> &sequences,
    const std::function<bool(size_t, int)> &accept) const {
  const int batch = static_cast<int>(sequences.size());
  int longest_prompt = 0;
  std::vector<mx::array> first_tokens;
  // Each row's true position, which differs from the shared cache index.
  std::vector<int32_t> positions;
  for (const PrefilledSequence &sequence : sequences) {
    longest_prompt = std::max(longest_prompt, sequence.prompt_length);
    first_tokens.push_back(mx::reshape(sequence.first_token, {1}));
    positions.push_back(sequence.prompt_length);
  }
  // Rows are left-padded to the longest prompt; the pad slots are masked out.
  std::vector<int32_t> pads;
  for (const PrefilledSequence &sequence : sequences) {
    pads.push_back(longest_prompt - sequence.prompt_length);
  }
  std::vector<BatchedKVCache> caches;
  caches.reserve(config_.num_hidden_layers);
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    std::vector<std::pair<mx::array, mx::array>> filled;
    for (const PrefilledSequence &sequence : sequences) {
      filled.push_back(sequence.caches[layer].Filled());
    }
    caches.emplace_back(filled);
  }
  // The stacked caches hold the prefill keys and values; drop the
  // per-sequence copies so the decode does not keep both alive.
  for (PrefilledSequence &sequence : sequences) {
    sequence.caches.clear();
  }
  const mx::array pad_counts(pads.data(), {batch, 1}, mx::int32);
  mx::array next_tokens = mx::concatenate(first_tokens, 0);
  mx::async_eval({next_tokens});
  std::vector<bool> is_done(batch, false);
  int active_count = batch;
  while (active_count > 0) {
    const mx::array tokens = next_tokens;
    // Queue the next step for the whole batch before reading this one, as the
    // single-sequence loop does.
    next_tokens = mx::argmax(
        DecodeBatch(EmbedTokens(mx::reshape(tokens, {batch, 1})), caches,
                    mx::array(positions.data(), {batch}, mx::int32),
                    pad_counts),
        -1);
    mx::async_eval({next_tokens});
    mx::eval(tokens);
    const uint32_t *token_ids = tokens.data<uint32_t>();
    for (int row = 0; row < batch; ++row) {
      ++positions[row];
      if (is_done[row]) {
        continue;
      } else if (accept(row, static_cast<int>(token_ids[row]))) {
        is_done[row] = true;
        --active_count;
      } else {
      }
    }
  }
}

mx::array Qwen3Decoder::DecodeBatch(const mx::array &embeddings,
                                    std::vector<BatchedKVCache> &caches,
                                    const mx::array &offsets,
                                    const mx::array &pads) const {
  // The step appends one slot to every layer; attention covers them all, bar
  // each row's left padding.
  const int attended = caches[0].length() + 1;
  const mx::array mask =
      mx::reshape(mx::greater_equal(mx::arange(attended, mx::int32), pads),
                  {pads.shape(0), 1, 1, attended});
  mx::array hidden = embeddings;
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    hidden = BatchLayer(hidden, layer, caches[layer], offsets, mask);
  }
  const mx::array normed =
      checkpoint_.RmsNorm(hidden, Name("norm"), config_.rms_norm_eps);
  const mx::array logits = OutputProjection(normed);
  return mx::reshape(logits, {logits.shape(0), logits.shape(-1)});
}

void Qwen3Decoder::DecodePlain(
    mx::array &next_token, std::vector<KVCache> &caches,
    float repetition_penalty, const std::function<bool(int)> &commit,
    const std::atomic<bool> &cancel, const std::vector<int> &capture_layers,
    std::vector<std::vector<mx::array>> *captured) const {
  // Note (Minyi Tang): only generated tokens are penalized, as on CUDA; the
  // scales stay lazy so penalizing adds no host sync to the queued step.
  mx::array penalty_by_token_id = mx::ones({config_.vocab_size}, mx::float32);
  bool finished = false;
  while (!finished) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    const mx::array token = next_token;
    // Note (Jiaxin Deng): queue the next step before reading this token, so
    // the GPU decodes while the stop rules are checked.
    const mx::array embeddings = EmbedTokens(mx::reshape(token, {1, 1}));
    const mx::array hidden =
        Forward(embeddings, caches, capture_layers,
                captured == nullptr ? nullptr : &captured->emplace_back());
    if (repetition_penalty != 1.0f) {
      mx::array logits = LastLogits(hidden);
      penalty_by_token_id =
          mx::put_along_axis(penalty_by_token_id, mx::reshape(token, {1}),
                             mx::array(repetition_penalty), 0);
      logits = mx::astype(logits, mx::float32);
      logits = mx::where(mx::less(logits, mx::array(0.0f)),
                         mx::multiply(logits, penalty_by_token_id),
                         mx::divide(logits, penalty_by_token_id));
      next_token = mx::argmax(logits);
    } else {
      next_token = ArgmaxLastLogits(hidden);
    }
    mx::async_eval({next_token});
    finished = commit(static_cast<int>(token.item<uint32_t>()));
  }
}

std::vector<KVCache> Qwen3Decoder::NewCaches() const {
  return std::vector<KVCache>(config_.num_hidden_layers);
}

} // namespace omni_common
