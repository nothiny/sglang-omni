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

          int base_offset =
              (offset_shape[0] > 1) ? offset[batch_index] : offset[0];
          float position = float(base_offset + int(token_index));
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

          int base_offset =
              (offset_shape[0] > 1) ? offset[batch_index] : offset[0];
          float position = float(base_offset + int(token_index));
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
  static const auto kernel = mx::fast::metal_kernel(
      "omni_mega_qkv_qmv4_norm_rope",
      {"x", "in_norm_w", "w", "scales", "biases", "q_norm_w", "k_norm_w",
       "offset", "params", "inv_freq"},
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

        // When K == 1024, hoist input vector load (and optional RMSNorm) out of
        // the 16-row loop so x is read and normalized once per simdgroup.
        float cached_xt[32];
        float cached_sum = 0.0f;
        if (K == 1024) {
          uint x_base = simd_lid * 32;
          if (FUSE_RMS) {
            float raw[32];
            float sum_sq = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) {
              float v = float(x[x_base + i]);
              raw[i] = v;
              sum_sq = fma(v, v, sum_sq);
            }
            float inv_rms = metal::rsqrt(simd_sum(sum_sq) / 1024.0f + params[0]);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; i += 4) {
              float a0 = float(T(raw[i + 0] * inv_rms) * in_norm_w[x_base + i + 0]);
              float a1 = float(T(raw[i + 1] * inv_rms) * in_norm_w[x_base + i + 1]);
              float a2 = float(T(raw[i + 2] * inv_rms) * in_norm_w[x_base + i + 2]);
              float a3 = float(T(raw[i + 3] * inv_rms) * in_norm_w[x_base + i + 3]);
              cached_sum += a0 + a1 + a2 + a3;
              cached_xt[i + 0] = a0;
              cached_xt[i + 1] = a1 * (1.0f / 16.0f);
              cached_xt[i + 2] = a2 * (1.0f / 256.0f);
              cached_xt[i + 3] = a3 * (1.0f / 4096.0f);
            }
          } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; i += 4) {
              float a0 = float(x[x_base + i + 0]);
              float a1 = float(x[x_base + i + 1]);
              float a2 = float(x[x_base + i + 2]);
              float a3 = float(x[x_base + i + 3]);
              cached_sum += a0 + a1 + a2 + a3;
              cached_xt[i + 0] = a0;
              cached_xt[i + 1] = a1 * (1.0f / 16.0f);
              cached_xt[i + 2] = a2 * (1.0f / 256.0f);
              cached_xt[i + 3] = a3 * (1.0f / 4096.0f);
            }
          }
        }

        for (uint r_base = 0; r_base < 32; r_base += 2) {
          float res0 = 0.0f;
          float res1 = 0.0f;
          for (int k = 0; k < K; k += 1024) {
            float xt[32];
            float sum = 0.0f;
            if (K == 1024) {
              #pragma clang loop unroll(full)
              for (int i = 0; i < 32; ++i) {
                xt[i] = cached_xt[i];
              }
              sum = cached_sum;
            } else {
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
  static const auto kernel = mx::fast::metal_kernel(
      "omni_fused_gate_up_swiglu_qmv4_u4",
      {"x", "in_norm_w", "w", "scales", "biases", "params"}, {"y"},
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
          if (FUSE_RMS && K == 1024) {
            float raw[32];
            float sum_sq = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) {
              float v = float(x[x_base + i]);
              raw[i] = v;
              sum_sq = fma(v, v, sum_sq);
            }
            float inv_rms = metal::rsqrt(simd_sum(sum_sq) / 1024.0f + params[0]);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; i += 4) {
              float a0 = float(T(raw[i + 0] * inv_rms) * in_norm_w[x_base + i + 0]);
              float a1 = float(T(raw[i + 1] * inv_rms) * in_norm_w[x_base + i + 1]);
              float a2 = float(T(raw[i + 2] * inv_rms) * in_norm_w[x_base + i + 2]);
              float a3 = float(T(raw[i + 3] * inv_rms) * in_norm_w[x_base + i + 3]);
              sum += a0 + a1 + a2 + a3;
              xt[i + 0] = a0;
              xt[i + 1] = a1 * (1.0f / 16.0f);
              xt[i + 2] = a2 * (1.0f / 256.0f);
              xt[i + 3] = a3 * (1.0f / 4096.0f);
            }
          } else {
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

const char *kDecoderMmaHeader = R"(
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

inline constexpr short2 omni_qmv_mma_coord(ushort simd_lane_id) {
  const short qid = simd_lane_id / 4;
  const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
  const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
  return short2{fn, fm};
}

inline void omni_qmv_mma_f32(
    thread float2 &d,
    thread const float2 &a,
    thread const float2 &b,
    thread const float2 &c) {
  metal::simdgroup_float8x8 D_mat;
  metal::simdgroup_float8x8 A_mat;
  metal::simdgroup_float8x8 B_mat;
  metal::simdgroup_float8x8 C_mat;
  reinterpret_cast<thread float2 &>(A_mat.thread_elements()) = a;
  reinterpret_cast<thread float2 &>(B_mat.thread_elements()) = b;
  reinterpret_cast<thread float2 &>(C_mat.thread_elements()) = c;
  metal::simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
  d = reinterpret_cast<thread float2 &>(D_mat.thread_elements());
}

inline void omni_mma_t_f32(
    thread float2 &d,
    metal::vec<half, 2> a,
    metal::vec<half, 2> b,
    float2 c) {
  metal::simdgroup_float8x8 D_mat;
  metal::simdgroup_half8x8 A_mat;
  metal::simdgroup_half8x8 B_mat;
  metal::simdgroup_float8x8 C_mat;
  reinterpret_cast<thread half2 &>(A_mat.thread_elements()) = a;
  reinterpret_cast<thread half2 &>(B_mat.thread_elements()) = b;
  reinterpret_cast<thread float2 &>(C_mat.thread_elements()) = c;
  metal::simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
  d = reinterpret_cast<thread float2 &>(D_mat.thread_elements());
}

inline void omni_mma_t_f32(
    thread float2 &d,
    metal::vec<bfloat16_t, 2> a,
    metal::vec<bfloat16_t, 2> b,
    float2 c) {
  metal::simdgroup_float8x8 D_mat;
  metal::simdgroup_bfloat8x8 A_mat;
  metal::simdgroup_bfloat8x8 B_mat;
  metal::simdgroup_float8x8 C_mat;
  reinterpret_cast<thread bfloat2 &>(A_mat.thread_elements()) = a;
  reinterpret_cast<thread bfloat2 &>(B_mat.thread_elements()) = b;
  reinterpret_cast<thread float2 &>(C_mat.thread_elements()) = c;
  metal::simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
  d = reinterpret_cast<thread float2 &>(D_mat.thread_elements());
}
)";

// Single-pass 4-bit (gs=64) QMM with optional residual add using Zero-Ws
// direct register-dequantized MMA (C^T = W * X^T, BM=32, BK=64, 4x1 simdgroups)
// so each dequantized weight pair reuses across TM=4 M-tiles with 1 scale/bias
// load per 64-element group and half the threadgroup barriers.
const mx::fast::CustomKernelFunction &SinglePassQmm4OptResKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_qmm4_single_pass_opt_res",
                             {"x", "w", "scales", "biases", "res"}, {"out"},
                             R"(
        using Vec2T = metal::vec<T, 2>;
        constexpr int BM = 32;
        constexpr int BM_PAD = BM + 8;
        constexpr int BK = 64;
        constexpr int GS = 64;
        constexpr int WN_SG = 4;
        constexpr int WM_SG = 1;
        constexpr int TN = BN / (8 * WN_SG);
        constexpr int TM = BM / (8 * WM_SG);
        constexpr int K_STEPS = BK / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int N = w_shape[0];
        const int K_w_bytes = K / 2;
        const int K_g = K / GS;

        threadgroup T Xs[BK * BM_PAD];

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const uint tid_idx = sg_id * 32 + sg_lane;

        const int y_row = static_cast<int>(threadgroup_position_in_grid.y) * BM;
        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_row >= M || y_col >= N) {
          return;
        }
        const int num_m = metal::min(BM, M - y_row);

        const short n_sg_off = 8 * sg_id;
        const short2 coord = omni_qmv_mma_coord(sg_lane);
        const short sm = coord.y;
        const short sn = coord.x;

        float2 C[TN][TM];
        #pragma clang loop unroll(full)
        for (short n = 0; n < TN; ++n) {
          #pragma clang loop unroll(full)
          for (short m = 0; m < TM; ++m) {
            C[n][m] = float2(0.0f);
          }
        }

        const int x_r = static_cast<int>(tid_idx) / 8;
        const int x_k = (static_cast<int>(tid_idx) % 8) * 8;
        const int byte_off = sn / 2;

        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          #pragma clang loop unroll(full)
          for (int rm = 0; rm < BM; rm += 16) {
            const int r = x_r + rm;
            if (r < num_m) {
              const metal::vec<T, 8> xv =
                  *reinterpret_cast<const device metal::vec<T, 8> *>(
                      x + (y_row + r) * K + k + x_k);
              #pragma clang loop unroll(full)
              for (int j = 0; j < 8; ++j) {
                Xs[(x_k + j) * BM_PAD + r] = xv[j];
              }
            } else {
              #pragma clang loop unroll(full)
              for (int j = 0; j < 8; ++j) {
                Xs[(x_k + j) * BM_PAD + r] = T(0);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const int g_idx = k / GS;
          uint8_t wb[TN][K_STEPS];
          Vec2T ws_s[TN];
          Vec2T ws_b[TN];
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            const int w_row = y_col + n_sg_off + n * (8 * WN_SG) + sm;
            const device uint8_t *wp =
                reinterpret_cast<const device uint8_t *>(w) +
                w_row * K_w_bytes + (k / 2) + byte_off;
            ws_s[n] = Vec2T(scales[w_row * K_g + g_idx]);
            ws_b[n] = Vec2T(biases[w_row * K_g + g_idx]);
            #pragma clang loop unroll(full)
            for (short s = 0; s < K_STEPS; ++s) {
              wb[n][s] = wp[s * 4];
            }
          }

          #pragma clang loop unroll(full)
          for (short s = 0; s < K_STEPS; ++s) {
            const short rk = s * 8 + sm;
            Vec2T B_frag[TM];
            #pragma clang loop unroll(full)
            for (short m = 0; m < TM; ++m) {
              B_frag[m] = *reinterpret_cast<const threadgroup Vec2T *>(
                  Xs + rk * BM_PAD + m * 8 + sn);
            }
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const uint bval = static_cast<uint>(wb[n][s]);
              const uint p = (bval & 0xfu) | ((bval >> 4) << 16);
              Vec2T A_frag;
              if (IS_BF16) {
                A_frag = Vec2T((as_type<bfloat2>(p | 0x43004300u) -
                                bfloat2(128.0bf)) *
                                   bfloat2(ws_s[n]) +
                               bfloat2(ws_b[n]));
              } else {
                A_frag = Vec2T(fma(
                    as_type<half2>(p | 0x64006400u) - half2(1024.0h),
                    half2(ws_s[n]), half2(ws_b[n])));
              }
              #pragma clang loop unroll(full)
              for (short m = 0; m < TM; ++m) {
                omni_mma_t_f32(C[n][m], A_frag, B_frag[m], C[n][m]);
              }
            }
          }
        }

        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          const int m0 = y_row + m * 8 + sn;
          const int m1 = m0 + 1;
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            const int n_idx = y_col + n_sg_off + n * (8 * WN_SG) + sm;
            if (m0 < M) {
              float v0 = C[n][m].x;
              if (HAS_RES) {
                v0 += float(res[m0 * N + n_idx]);
              }
              out[m0 * N + n_idx] = T(v0);
            }
            if (m1 < M) {
              float v1 = C[n][m].y;
              if (HAS_RES) {
                v1 += float(res[m1 * N + n_idx]);
              }
              out[m1 * N + n_idx] = T(v1);
            }
          }
        }
      )",
                             kDecoderMmaHeader);
  return kernel;
}

// Fuses Prefill 4-bit (gs=64) gate + up QMM and SwiGLU into one Zero-Ws
// register-dequantized MMA kernel (BM=32, BK=64, 4x1 simdgroups).
const mx::fast::CustomKernelFunction &PrefillGateUpSwigluQmm4Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_qmm4_gate_up_swiglu", {"x", "w", "scales", "biases"}, {"out"},
      R"(
        using Vec2T = metal::vec<T, 2>;
        constexpr int BM = 32;
        constexpr int BM_PAD = BM + 8;
        constexpr int BK = 64;
        constexpr int GS = 64;
        constexpr int WN_SG = 4;
        constexpr int WM_SG = 1;
        constexpr int TN = BN / (8 * WN_SG);
        constexpr int TM = BM / (8 * WM_SG);
        constexpr int K_STEPS = BK / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int D = w_shape[0] / 2;
        const int K_w_bytes = K / 2;
        const int K_g = K / GS;

        threadgroup T Xs[BK * BM_PAD];

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const uint tid_idx = sg_id * 32 + sg_lane;

        const int y_row = static_cast<int>(threadgroup_position_in_grid.y) * BM;
        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_row >= M || y_col >= D) {
          return;
        }
        const int num_m = metal::min(BM, M - y_row);

        const short n_sg_off = 8 * sg_id;
        const short2 coord = omni_qmv_mma_coord(sg_lane);
        const short sm = coord.y;
        const short sn = coord.x;

        float2 Cg[TN][TM];
        float2 Cu[TN][TM];
        #pragma clang loop unroll(full)
        for (short n = 0; n < TN; ++n) {
          #pragma clang loop unroll(full)
          for (short m = 0; m < TM; ++m) {
            Cg[n][m] = float2(0.0f);
            Cu[n][m] = float2(0.0f);
          }
        }

        const int x_r = static_cast<int>(tid_idx) / 8;
        const int x_k = (static_cast<int>(tid_idx) % 8) * 8;
        const int byte_off = sn / 2;

        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          #pragma clang loop unroll(full)
          for (int rm = 0; rm < BM; rm += 16) {
            const int r = x_r + rm;
            if (r < num_m) {
              const metal::vec<T, 8> xv =
                  *reinterpret_cast<const device metal::vec<T, 8> *>(
                      x + (y_row + r) * K + k + x_k);
              #pragma clang loop unroll(full)
              for (int j = 0; j < 8; ++j) {
                Xs[(x_k + j) * BM_PAD + r] = xv[j];
              }
            } else {
              #pragma clang loop unroll(full)
              for (int j = 0; j < 8; ++j) {
                Xs[(x_k + j) * BM_PAD + r] = T(0);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const int g_idx = k / GS;
          uint8_t wbg[TN][K_STEPS], wbu[TN][K_STEPS];
          Vec2T sg_s[TN], sg_b[TN], su_s[TN], su_b[TN];
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            const int rg = y_col + n_sg_off + n * (8 * WN_SG) + sm;
            const int ru = rg + D;
            const device uint8_t *wpg =
                reinterpret_cast<const device uint8_t *>(w) + rg * K_w_bytes +
                (k / 2) + byte_off;
            const device uint8_t *wpu =
                reinterpret_cast<const device uint8_t *>(w) + ru * K_w_bytes +
                (k / 2) + byte_off;
            sg_s[n] = Vec2T(scales[rg * K_g + g_idx]);
            sg_b[n] = Vec2T(biases[rg * K_g + g_idx]);
            su_s[n] = Vec2T(scales[ru * K_g + g_idx]);
            su_b[n] = Vec2T(biases[ru * K_g + g_idx]);
            #pragma clang loop unroll(full)
            for (short s = 0; s < K_STEPS; ++s) {
              wbg[n][s] = wpg[s * 4];
              wbu[n][s] = wpu[s * 4];
            }
          }

          #pragma clang loop unroll(full)
          for (short s = 0; s < K_STEPS; ++s) {
            const short rk = s * 8 + sm;
            Vec2T B_frag[TM];
            #pragma clang loop unroll(full)
            for (short m = 0; m < TM; ++m) {
              B_frag[m] = *reinterpret_cast<const threadgroup Vec2T *>(
                  Xs + rk * BM_PAD + m * 8 + sn);
            }
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const uint bg = static_cast<uint>(wbg[n][s]);
              const uint pg = (bg & 0xfu) | ((bg >> 4) << 16);
              const uint bu = static_cast<uint>(wbu[n][s]);
              const uint pu = (bu & 0xfu) | ((bu >> 4) << 16);
              Vec2T Ag, Au;
              if (IS_BF16) {
                Ag = Vec2T((as_type<bfloat2>(pg | 0x43004300u) -
                            bfloat2(128.0bf)) *
                               bfloat2(sg_s[n]) +
                           bfloat2(sg_b[n]));
                Au = Vec2T((as_type<bfloat2>(pu | 0x43004300u) -
                            bfloat2(128.0bf)) *
                               bfloat2(su_s[n]) +
                           bfloat2(su_b[n]));
              } else {
                Ag = Vec2T(fma(
                    as_type<half2>(pg | 0x64006400u) - half2(1024.0h),
                    half2(sg_s[n]), half2(sg_b[n])));
                Au = Vec2T(fma(
                    as_type<half2>(pu | 0x64006400u) - half2(1024.0h),
                    half2(su_s[n]), half2(su_b[n])));
              }
              #pragma clang loop unroll(full)
              for (short m = 0; m < TM; ++m) {
                omni_mma_t_f32(Cg[n][m], Ag, B_frag[m], Cg[n][m]);
                omni_mma_t_f32(Cu[n][m], Au, B_frag[m], Cu[n][m]);
              }
            }
          }
        }

        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          const int m0 = y_row + m * 8 + sn;
          const int m1 = m0 + 1;
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            const int n_idx = y_col + n_sg_off + n * (8 * WN_SG) + sm;
            if (m0 < M) {
              const float g0 = float(T(Cg[n][m].x));
              const float u0 = float(T(Cu[n][m].x));
              out[m0 * D + n_idx] = T((g0 / (1.0f + metal::exp(-g0))) * u0);
            }
            if (m1 < M) {
              const float g1 = float(T(Cg[n][m].y));
              const float u1 = float(T(Cu[n][m].y));
              out[m1 * D + n_idx] = T((g1 / (1.0f + metal::exp(-g1))) * u1);
            }
          }
        }
      )",
      kDecoderMmaHeader);
  return kernel;
}

// Fuses 8-bit (gs=64) gate + up MMA projections and SwiGLU for 2 <= M <= 16
// (used by 8-bit DFlash draft models).
const mx::fast::CustomKernelFunction &FusedGateUpSwigluMma8BitKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_gate_up_swiglu_mma_8bit", {"x", "w", "scales", "biases"}, {"out"},
      R"(
        constexpr int WK = 4;
        constexpr int BK = 128;
        constexpr int GS = 64;
        constexpr short TN = BN / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int D = w_shape[0] / 2;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const short2 coord = omni_qmv_mma_coord(sg_lane);
        const short fn = coord.x;
        const short fm = coord.y;

        const int row_bytes = K;
        const int row_scales = K / GS;
        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_col >= D) {
          return;
        }

        const device uint8_t *wl_g = reinterpret_cast<const device uint8_t *>(w) +
            (y_col + fm) * static_cast<int64_t>(row_bytes) + 16 * fn;
        const device uint8_t *wl_u = wl_g + D * static_cast<int64_t>(row_bytes);

        const int64_t s_off_g =
            (y_col + fm) * static_cast<int64_t>(row_scales) + (16 * fn) / GS;
        const int64_t s_off_u = s_off_g + D * static_cast<int64_t>(row_scales);
        const device T *sl_g = scales + s_off_g;
        const device T *bl_g = biases + s_off_g;
        const device T *sl_u = scales + s_off_u;
        const device T *bl_u = biases + s_off_u;
        const device T *xl = x + fn * static_cast<int64_t>(K) + 16 * fm;

        bool x_rows[TM][2];
        float2 Cg[TN][TM];
        float2 Cu[TN][TM];
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; ++mt) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; ++j) {
            x_rows[mt][j] = (8 * mt + fn + j) < M;
          }
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            Cg[t][mt] = float2(0.0f);
            Cu[t][mt] = float2(0.0f);
          }
        }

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
                    ? *reinterpret_cast<const device metal::vec<T, 8> *>(
                          xr + 8 * h)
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
                wl_g + 8 * t * static_cast<int64_t>(row_bytes) + k);
            const uint4 w0 = wp[0];
            const uint4 w1 = wp[1];
            const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const int64_t si =
                8 * t * static_cast<int64_t>(row_scales) + (k / GS);
            const float sc = static_cast<float>(sl_g[si]);
            const float bs = static_cast<float>(bl_g[si]);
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
                  omni_qmv_mma_f32(Cg[t][mt], a_frag, b_all[g][i][mt],
                                   Cg[t][mt]);
                }
              }
            }
          }

          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            const device uint4 *wp = reinterpret_cast<const device uint4 *>(
                wl_u + 8 * t * static_cast<int64_t>(row_bytes) + k);
            const uint4 w0 = wp[0];
            const uint4 w1 = wp[1];
            const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const int64_t si =
                8 * t * static_cast<int64_t>(row_scales) + (k / GS);
            const float sc = static_cast<float>(sl_u[si]);
            const float bs = static_cast<float>(bl_u[si]);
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
                  omni_qmv_mma_f32(Cu[t][mt], a_frag, b_all[g][i][mt],
                                   Cu[t][mt]);
                }
              }
            }
          }
        }

        constexpr int kTileElems = TN * TM * 4;
        threadgroup float Ps[(WK - 1) * kTileElems * 32];
        if (sg_id > 0) {
          threadgroup float *p = Ps + (sg_id - 1) * kTileElems * 32 + sg_lane;
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                const int base = ((t * TM + mt) * 4 + 2 * j) * 32;
                p[base] = Cg[t][mt][j];
                p[base + 32] = Cu[t][mt][j];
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
                  const int base = ((t * TM + mt) * 4 + 2 * j) * 32;
                  Cg[t][mt][j] += p[base];
                  Cu[t][mt][j] += p[base + 32];
                }
              }
            }
          }
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; ++mt) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
              if (x_rows[mt][j]) {
                device T *yr = out +
                    (8 * mt + fn + j) * static_cast<int64_t>(D) + y_col + fm;
                #pragma clang loop unroll(full)
                for (short t = 0; t < TN; ++t) {
                  const float gv =
                      static_cast<float>(static_cast<T>(Cg[t][mt][j]));
                  const float uv =
                      static_cast<float>(static_cast<T>(Cu[t][mt][j]));
                  const float silu_g = gv / (1.0f + metal::exp(-gv));
                  yr[8 * t] = static_cast<T>(silu_g * uv);
                }
              }
            }
          }
        }
      )",
      kDecoderMmaHeader);
  return kernel;
}

// Fuses 4-bit (gs=64) gate + up MMA projections and SwiGLU for 2 <= M <= 16,
// reusing loaded activations across gate and up and eliding [M, 2*D] staging.
const mx::fast::CustomKernelFunction &FusedGateUpSwigluMma4BitKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_gate_up_swiglu_mma_4bit", {"x", "w", "scales", "biases"}, {"out"},
      R"(
        constexpr int WK = 4;
        constexpr int BK = 128;
        constexpr int GS = 64;
        constexpr short TN = BN / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int D = w_shape[0] / 2;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const short2 coord = omni_qmv_mma_coord(sg_lane);
        const short fn = coord.x;
        const short fm = coord.y;

        const int row_bytes = K / 2;
        const int row_scales = K / GS;
        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_col >= D) {
          return;
        }

        const device uint8_t *wl_g = reinterpret_cast<const device uint8_t *>(w) +
            (y_col + fm) * static_cast<int64_t>(row_bytes) + 8 * fn;
        const device uint8_t *wl_u = wl_g + D * static_cast<int64_t>(row_bytes);

        const int64_t s_off_g =
            (y_col + fm) * static_cast<int64_t>(row_scales) + (16 * fn) / GS;
        const int64_t s_off_u = s_off_g + D * static_cast<int64_t>(row_scales);
        const device T *sl_g = scales + s_off_g;
        const device T *bl_g = biases + s_off_g;
        const device T *sl_u = scales + s_off_u;
        const device T *bl_u = biases + s_off_u;
        const device T *xl = x + fn * static_cast<int64_t>(K) + 16 * fm;

        bool x_rows[TM][2];
        float2 Cg[TN][TM];
        float2 Cu[TN][TM];
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; ++mt) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; ++j) {
            x_rows[mt][j] = (8 * mt + fn + j) < M;
          }
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            Cg[t][mt] = float2(0.0f);
            Cu[t][mt] = float2(0.0f);
          }
        }

        for (int k = sg_id * BK; k < K; k += WK * BK) {
          metal::vec<T, 8> xs[TM][2][2];
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; ++mt) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
              const device T *xr = xl + (8 * mt + j) * static_cast<int64_t>(K) + k;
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
                wl_g + 8 * t * static_cast<int64_t>(row_bytes) + (k / 2));
            const int64_t si = 8 * t * static_cast<int64_t>(row_scales) + (k / GS);
            const float sc = static_cast<float>(sl_g[si]);
            const float bs = static_cast<float>(bl_g[si]);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              const uint lo = (g < 2) ? wv.x : wv.y;
              const uint hi = (g < 2) ? wv.z : wv.w;
              const uint q = ((g & 1) == 0) ? ((lo & 0xffffu) | (hi << 16))
                                            : ((lo >> 16) | (hi & 0xffff0000u));
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const uint p = (q >> (4 * i)) & 0x000f000fu;
                const half2 v = as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                const float2 a_frag(
                    fma(static_cast<float>(v.x), sc, bs),
                    fma(static_cast<float>(v.y), sc, bs));
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  omni_qmv_mma_f32(Cg[t][mt], a_frag, b_all[g][i][mt], Cg[t][mt]);
                }
              }
            }
          }

          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            const uint4 wv = *reinterpret_cast<const device uint4 *>(
                wl_u + 8 * t * static_cast<int64_t>(row_bytes) + (k / 2));
            const int64_t si = 8 * t * static_cast<int64_t>(row_scales) + (k / GS);
            const float sc = static_cast<float>(sl_u[si]);
            const float bs = static_cast<float>(bl_u[si]);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              const uint lo = (g < 2) ? wv.x : wv.y;
              const uint hi = (g < 2) ? wv.z : wv.w;
              const uint q = ((g & 1) == 0) ? ((lo & 0xffffu) | (hi << 16))
                                            : ((lo >> 16) | (hi & 0xffff0000u));
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const uint p = (q >> (4 * i)) & 0x000f000fu;
                const half2 v = as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                const float2 a_frag(
                    fma(static_cast<float>(v.x), sc, bs),
                    fma(static_cast<float>(v.y), sc, bs));
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  omni_qmv_mma_f32(Cu[t][mt], a_frag, b_all[g][i][mt], Cu[t][mt]);
                }
              }
            }
          }
        }

        constexpr int kTileElems = TN * TM * 4;
        threadgroup float Ps[(WK - 1) * kTileElems * 32];
        if (sg_id > 0) {
          threadgroup float *p = Ps + (sg_id - 1) * kTileElems * 32 + sg_lane;
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 2; ++j) {
                const int base = ((t * TM + mt) * 4 + 2 * j) * 32;
                p[base] = Cg[t][mt][j];
                p[base + 32] = Cu[t][mt][j];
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
                  const int base = ((t * TM + mt) * 4 + 2 * j) * 32;
                  Cg[t][mt][j] += p[base];
                  Cu[t][mt][j] += p[base + 32];
                }
              }
            }
          }
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; ++mt) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
              if (x_rows[mt][j]) {
                device T *yr = out +
                    (8 * mt + fn + j) * static_cast<int64_t>(D) + y_col + fm;
                #pragma clang loop unroll(full)
                for (short t = 0; t < TN; ++t) {
                  const float gv = static_cast<float>(static_cast<T>(Cg[t][mt][j]));
                  const float uv = static_cast<float>(static_cast<T>(Cu[t][mt][j]));
                  const float silu_g = gv / (1.0f + metal::exp(-gv));
                  yr[8 * t] = static_cast<T>(silu_g * uv);
                }
              }
            }
          }
        }
      )",
      kDecoderMmaHeader);
  return kernel;
}

// Fuses 4-bit (gs=64) LM head MMA projection with per-row block argmax for
// 2 <= M <= 16 using 3 simd_shuffle_xor ops over {b1, b2, b4} (all 8 fm lanes).
const mx::fast::CustomKernelFunction &LmHeadArgmaxMmaStage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_lm_head_argmax_mma_stage1", {"x", "w", "scales", "biases"},
      {"block_vals", "block_idxs"},
      R"(
        constexpr int WK = 4;
        constexpr int BK = 128;
        constexpr int GS = 64;
        constexpr short TN = BN / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int N = w_shape[0];
        const int num_blocks = (N + BN - 1) / BN;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const short2 coord = omni_qmv_mma_coord(sg_lane);
        const short fn = coord.x;
        const short fm = coord.y;

        const int row_bytes = K / 2;
        const int row_scales = K / GS;
        const int blk = static_cast<int>(threadgroup_position_in_grid.x);
        const int y_col = blk * BN;
        if (y_col >= N) {
          return;
        }

        const int valid_fm_row0 = metal::min(y_col + fm, N - 1);
        const device uint8_t *wl = reinterpret_cast<const device uint8_t *>(w) +
            valid_fm_row0 * static_cast<int64_t>(row_bytes) + 8 * fn;
        const int64_t s_off =
            valid_fm_row0 * static_cast<int64_t>(row_scales) + (16 * fn) / GS;
        const device T *sl = scales + s_off;
        const device T *bl = biases + s_off;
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

        for (int k = sg_id * BK; k < K; k += WK * BK) {
          metal::vec<T, 8> xs[TM][2][2];
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; ++mt) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
              const device T *xr = xl + (8 * mt + j) * static_cast<int64_t>(K) + k;
              #pragma clang loop unroll(full)
              for (short h = 0; h < 2; ++h) {
                xs[mt][j][h] = x_rows[mt][j]
                    ? *reinterpret_cast<const device metal::vec<T, 8> *>(xr + 8 * h)
                    : metal::vec<T, 8>(T(0));
              }
            }
          }

          uint4 ws[TN];
          float sc[TN];
          float bs[TN];
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; ++t) {
            const int col_t = y_col + 8 * t + fm;
            const int row_delta = (col_t < N) ? (col_t - valid_fm_row0) : 0;
            const device uint8_t *wt =
                wl + row_delta * static_cast<int64_t>(row_bytes) + (k / 2);
            ws[t] = *reinterpret_cast<const device uint4 *>(wt);
            const int64_t si =
                row_delta * static_cast<int64_t>(row_scales) + (k / GS);
            sc[t] = static_cast<float>(sl[si]);
            bs[t] = static_cast<float>(bl[si]);
          }

          #pragma clang loop unroll(full)
          for (short g = 0; g < 4; ++g) {
            float2 b_frag[4][TM];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
              const short f = 4 * g + i;
              #pragma clang loop unroll(full)
              for (short mt = 0; mt < TM; ++mt) {
                b_frag[i][mt] = float2(
                    static_cast<float>(xs[mt][0][f / 8][f % 8]),
                    static_cast<float>(xs[mt][1][f / 8][f % 8]));
              }
            }
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
              const uint lo = (g < 2) ? ws[t].x : ws[t].y;
              const uint hi = (g < 2) ? ws[t].z : ws[t].w;
              const uint q = ((g & 1) == 0) ? ((lo & 0xffffu) | (hi << 16))
                                            : ((lo >> 16) | (hi & 0xffff0000u));
              #pragma clang loop unroll(full)
              for (short i = 0; i < 4; ++i) {
                const uint p = (q >> (4 * i)) & 0x000f000fu;
                const half2 v = as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                const float2 a_frag(
                    fma(static_cast<float>(v.x), sc[t], bs[t]),
                    fma(static_cast<float>(v.y), sc[t], bs[t]));
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                  omni_qmv_mma_f32(C[t][mt], a_frag, b_frag[i][mt], C[t][mt]);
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
              float best_v = -INFINITY;
              uint best_i = 0xffffffffu;
              #pragma clang loop unroll(full)
              for (short t = 0; t < TN; ++t) {
                const int col = y_col + 8 * t + fm;
                if (col < N) {
                  const float v = static_cast<float>(static_cast<T>(C[t][mt][j]));
                  const uint idx = static_cast<uint>(col);
                  if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                  }
                }
              }
              const ushort masks[3] = {2, 4, 16};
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
      kDecoderMmaHeader);
  return kernel;
}

// Zero-Ws 4-bit (gs=64) QMM LM head + in-register block argmax for M >= 17,
// eliding [M, vocab] logits materialization on multi-row batch DFlash verify.
const mx::fast::CustomKernelFunction &LmHeadArgmaxQmm4Stage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_lm_head_argmax_qmm4_stage1", {"x", "w", "scales", "biases"},
      {"block_vals", "block_idxs"},
      R"(
        using Vec2T = metal::vec<T, 2>;
        constexpr int BM = 32;
        constexpr int BM_PAD = BM + 8;
        constexpr int BK = 64;
        constexpr int BN = 64;
        constexpr int GS = 64;
        constexpr int WN_SG = 4;
        constexpr int WM_SG = 1;
        constexpr int TN = BN / (8 * WN_SG);
        constexpr int TM = BM / (8 * WM_SG);
        constexpr int K_STEPS = BK / 8;

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int N = w_shape[0];
        const int num_blocks = (N + BN - 1) / BN;
        const int K_w_bytes = K / 2;
        const int K_g = K / GS;

        threadgroup T Xs[BK * BM_PAD];

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const uint tid_idx = sg_id * 32 + sg_lane;

        const int blk = static_cast<int>(threadgroup_position_in_grid.x);
        const int y_row = static_cast<int>(threadgroup_position_in_grid.y) * BM;
        const int y_col = blk * BN;
        if (y_row >= M || y_col >= N) {
          return;
        }
        const int num_m = metal::min(BM, M - y_row);

        const short n_sg_off = 8 * sg_id;
        const short2 coord = omni_qmv_mma_coord(sg_lane);
        const short sm = coord.y;
        const short sn = coord.x;

        float2 C[TN][TM];
        #pragma clang loop unroll(full)
        for (short n = 0; n < TN; ++n) {
          #pragma clang loop unroll(full)
          for (short m = 0; m < TM; ++m) {
            C[n][m] = float2(0.0f);
          }
        }

        const int x_r = static_cast<int>(tid_idx) / 8;
        const int x_k = (static_cast<int>(tid_idx) % 8) * 8;
        const int byte_off = sn / 2;

        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          #pragma clang loop unroll(full)
          for (int rm = 0; rm < BM; rm += 16) {
            const int r = x_r + rm;
            if (r < num_m) {
              const metal::vec<T, 8> xv =
                  *reinterpret_cast<const device metal::vec<T, 8> *>(
                      x + (y_row + r) * K + k + x_k);
              #pragma clang loop unroll(full)
              for (int j = 0; j < 8; ++j) {
                Xs[(x_k + j) * BM_PAD + r] = xv[j];
              }
            } else {
              #pragma clang loop unroll(full)
              for (int j = 0; j < 8; ++j) {
                Xs[(x_k + j) * BM_PAD + r] = T(0);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const int g_idx = k / GS;
          uint8_t wb[TN][K_STEPS];
          Vec2T ws_s[TN];
          Vec2T ws_b[TN];
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            const int w_row =
                metal::min(y_col + n_sg_off + n * (8 * WN_SG) + sm, N - 1);
            const device uint8_t *wp =
                reinterpret_cast<const device uint8_t *>(w) +
                w_row * K_w_bytes + (k / 2) + byte_off;
            ws_s[n] = Vec2T(scales[w_row * K_g + g_idx]);
            ws_b[n] = Vec2T(biases[w_row * K_g + g_idx]);
            #pragma clang loop unroll(full)
            for (short s = 0; s < K_STEPS; ++s) {
              wb[n][s] = wp[s * 4];
            }
          }

          #pragma clang loop unroll(full)
          for (short s = 0; s < K_STEPS; ++s) {
            const short rk = s * 8 + sm;
            Vec2T B_frag[TM];
            #pragma clang loop unroll(full)
            for (short m = 0; m < TM; ++m) {
              B_frag[m] = *reinterpret_cast<const threadgroup Vec2T *>(
                  Xs + rk * BM_PAD + m * 8 + sn);
            }
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const uint bval = static_cast<uint>(wb[n][s]);
              const uint p = (bval & 0xfu) | ((bval >> 4) << 16);
              Vec2T A_frag;
              if (IS_BF16) {
                A_frag = Vec2T((as_type<bfloat2>(p | 0x43004300u) -
                                bfloat2(128.0bf)) *
                                   bfloat2(ws_s[n]) +
                               bfloat2(ws_b[n]));
              } else {
                A_frag = Vec2T(fma(
                    as_type<half2>(p | 0x64006400u) - half2(1024.0h),
                    half2(ws_s[n]), half2(ws_b[n])));
              }
              #pragma clang loop unroll(full)
              for (short m = 0; m < TM; ++m) {
                omni_mma_t_f32(C[n][m], A_frag, B_frag[m], C[n][m]);
              }
            }
          }
        }

        threadgroup float sg_vals[WN_SG][BM];
        threadgroup uint sg_idxs[WN_SG][BM];
        const ushort sm_masks[3] = {2, 4, 16};
        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; ++j) {
            const int r = m * 8 + sn + j;
            float best_v = -INFINITY;
            uint best_i = 0xffffffffu;
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const int col = y_col + n_sg_off + n * (8 * WN_SG) + sm;
              if (col < N) {
                const float v = static_cast<float>(
                    static_cast<T>(j == 0 ? C[n][m].x : C[n][m].y));
                const uint idx = static_cast<uint>(col);
                if (v > best_v || (v == best_v && idx < best_i)) {
                  best_v = v;
                  best_i = idx;
                }
              }
            }
            #pragma clang loop unroll(full)
            for (short k_m = 0; k_m < 3; ++k_m) {
              const float ov = simd_shuffle_xor(best_v, sm_masks[k_m]);
              const uint oi = simd_shuffle_xor(best_i, sm_masks[k_m]);
              if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
              }
            }
            if (sm == 0 && r < num_m) {
              sg_vals[sg_id][r] = best_v;
              sg_idxs[sg_id][r] = best_i;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0 && static_cast<int>(sg_lane) < num_m) {
          const int r = static_cast<int>(sg_lane);
          float mv = sg_vals[0][r];
          uint mi = sg_idxs[0][r];
          #pragma clang loop unroll(full)
          for (int s = 1; s < WN_SG; ++s) {
            const float ov = sg_vals[s][r];
            const uint oi = sg_idxs[s][r];
            if (ov > mv || (ov == mv && oi < mi)) {
              mv = ov;
              mi = oi;
            }
          }
          const int out_offset = (y_row + r) * num_blocks + blk;
          block_vals[out_offset] = mv;
          block_idxs[out_offset] = mi;
        }
      )",
      kDecoderMmaHeader);
  return kernel;
}

const mx::fast::CustomKernelFunction &LmHeadArgmaxMmaStage2Kernel() {
  static const auto kernel =
      mx::fast::metal_kernel("omni_lm_head_argmax_mma_stage2",
                             {"block_vals", "block_idxs"}, {"out_idx"},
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

bool CanUseFusedMmaQmv(const mx::array &x, const QuantizationConfig &quant,
                       bool has_scales, bool has_biases, bool has_bias,
                       int out_rows, int bn_divisor, int expected_bits) {
  const int in_cols = x.shape(-1);
  const int row_count = in_cols > 0 ? static_cast<int>(x.size() / in_cols) : 0;
  return UseMetalFusedKernels() &&
         (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
         row_count >= 2 && row_count <= 16 && has_scales && has_biases &&
         !has_bias && quant.bits == expected_bits && quant.group_size == 64 &&
         quant.mode == "affine" && (in_cols % 128) == 0 && out_rows >= 16 &&
         (bn_divisor <= 1 || (out_rows % bn_divisor) == 0);
}

bool CanUseFusedMmaQmv4Bit(const mx::array &x, const QuantizationConfig &quant,
                           bool has_scales, bool has_biases, bool has_bias,
                           int out_rows, int bn_divisor) {
  return CanUseFusedMmaQmv(x, quant, has_scales, has_biases, has_bias, out_rows,
                           bn_divisor, /*expected_bits=*/4);
}

bool CanUseSinglePassQmm4Bit(const mx::array &x,
                             const QuantizationConfig &quant, bool has_scales,
                             bool has_biases, bool has_bias, int out_rows,
                             bool splitk_only = true) {
  const int in_cols = x.shape(-1);
  const int row_count = in_cols > 0 ? static_cast<int>(x.size() / in_cols) : 0;
  const int m_tiles_32 = (row_count + 31) / 32;
  const int n_tiles_32 = (out_rows + 31) / 32;
  return UseMetalFusedKernels() &&
         (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
         row_count >= 17 &&
         (!splitk_only || (m_tiles_32 * n_tiles_32) <= 256) && has_scales &&
         has_biases && !has_bias && quant.bits == 4 && quant.group_size == 64 &&
         quant.mode == "affine" && (in_cols % 64) == 0 && (out_rows % 64) == 0;
}

bool CanUsePrefillGateUpSwigluQmm4(const mx::array &x,
                                   const QuantizationConfig &quant,
                                   bool has_scales, bool has_biases,
                                   bool has_bias, int intermediate_dim) {
  const int in_cols = x.shape(-1);
  const int row_count = in_cols > 0 ? static_cast<int>(x.size() / in_cols) : 0;
  return UseMetalFusedKernels() &&
         (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
         row_count >= 17 && has_scales && has_biases && !has_bias &&
         quant.bits == 4 && quant.group_size == 64 && quant.mode == "affine" &&
         (in_cols % 64) == 0 && (intermediate_dim % 32) == 0;
}

int PickPrefillQmmTileN(int row_count, int out_rows) {
  return ((out_rows % 128) == 0 && (out_rows >= 2048 || row_count >= 96)) ? 128
                                                                          : 64;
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

// Dedicated multi-query causal SDPA for 2 <= M <= 8 (Verify and Draft blocks):
// loads each K/V token once across all M queries directly from KVCache capacity
// buffers and writes [1, M, H_q * 128] row-major, avoiding Q->9 padding,
// steel_attention bq=32 lane waste, and post-attention transpose/copy.
const mx::fast::CustomKernelFunction &MultiQSdpaKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_sdpa_multi_q", {"q", "k", "v", "kv_len_in", "scale_in"}, {"out"},
      R"(
        constexpr int kHeadDim = 128;
        constexpr float kLog2E = 1.4426950408889634f;
        const int q_head = static_cast<int>(threadgroup_position_in_grid.y);
        const int kv_head = q_head / GQA;
        const int H_q = q_shape[1];
        const int M = q_shape[2];
        const int cap = k_shape[2];
        const int L = kv_len_in[0];
        const int prefix_len = L - M;
        const float scale_log2 = scale_in[0] * kLog2E;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        float4 qv[MQ];
        float max_s[MQ];
        float sum_e[MQ];
        float4 acc[MQ];
        #pragma clang loop unroll(full)
        for (int qi = 0; qi < MQ; ++qi) {
          if (qi < M) {
            const device T *qp = q + (q_head * M + qi) * kHeadDim + lane * 4;
            qv[qi] = float4(static_cast<float>(qp[0]) * scale_log2,
                            static_cast<float>(qp[1]) * scale_log2,
                            static_cast<float>(qp[2]) * scale_log2,
                            static_cast<float>(qp[3]) * scale_log2);
          } else {
            qv[qi] = float4(0.0f);
          }
          max_s[qi] = -INFINITY;
          sum_e[qi] = 0.0f;
          acc[qi] = float4(0.0f);
        }

        const int64_t kv_base = static_cast<int64_t>(kv_head) * cap;
        for (int t = static_cast<int>(sg_id); t < L; t += NSG) {
          const int64_t tok_off = (kv_base + t) * kHeadDim + lane * 4;
          const float4 kv = float4(
              *reinterpret_cast<const device metal::vec<T, 4> *>(k + tok_off));
          const float4 vv = float4(
              *reinterpret_cast<const device metal::vec<T, 4> *>(v + tok_off));

          #pragma clang loop unroll(full)
          for (int qi = 0; qi < MQ; ++qi) {
            if (qi < M && t <= prefix_len + qi) {
              const float score = simd_sum(metal::dot(qv[qi], kv));
              const float nm = metal::max(max_s[qi], score);
              const float pf = (max_s[qi] == -INFINITY)
                                   ? 0.0f
                                   : metal::fast::exp2(max_s[qi] - nm);
              const float cf = metal::fast::exp2(score - nm);
              max_s[qi] = nm;
              sum_e[qi] = fma(sum_e[qi], pf, cf);
              acc[qi] = fma(acc[qi], pf, vv * cf);
            }
          }
        }

        threadgroup float s_max[NSG][MQ];
        threadgroup float s_sum[NSG][MQ];
        threadgroup float4 s_acc[NSG][32];
        if (lane == 0) {
          #pragma clang loop unroll(full)
          for (int qi = 0; qi < MQ; ++qi) {
            s_max[sg_id][qi] = max_s[qi];
            s_sum[sg_id][qi] = sum_e[qi];
          }
        }
        #pragma clang loop unroll(full)
        for (int qi = 0; qi < MQ; ++qi) {
          if (qi < M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_acc[sg_id][lane] = acc[qi];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
              float gm = s_max[0][qi];
              #pragma clang loop unroll(full)
              for (int s = 1; s < NSG; ++s) {
                gm = metal::max(gm, s_max[s][qi]);
              }
              float gs = 0.0f;
              float4 ga(0.0f);
              #pragma clang loop unroll(full)
              for (int s = 0; s < NSG; ++s) {
                const float f = (s_max[s][qi] == -INFINITY)
                                    ? 0.0f
                                    : metal::fast::exp2(s_max[s][qi] - gm);
                gs = fma(s_sum[s][qi], f, gs);
                ga = fma(s_acc[s][lane], f, ga);
              }
              const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
              const float4 ov = ga * inv;
              device T *op = out + (qi * H_q + q_head) * kHeadDim + lane * 4;
              op[0] = static_cast<T>(ov.x);
              op[1] = static_cast<T>(ov.y);
              op[2] = static_cast<T>(ov.z);
              op[3] = static_cast<T>(ov.w);
            }
          }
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

void BatchedKVCache::KeepRows(const mx::array &rows) {
  keys_ = mx::take(keys_, rows, 0);
  values_ = mx::take(values_, rows, 0);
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
  constexpr int kFuseEvalChunkLayers = 7;
  std::vector<mx::array> pending_eval;
  std::vector<std::string> pending_erase;
  const auto append_fused_eval = [&](const FusedLinear &fused) {
    pending_eval.push_back(fused.weight);
    if (fused.scales.has_value()) {
      pending_eval.push_back(*fused.scales);
    } else {
    }
    if (fused.biases.has_value()) {
      pending_eval.push_back(*fused.biases);
    } else {
    }
    if (fused.bias.has_value()) {
      pending_eval.push_back(*fused.bias);
    } else {
    }
  };
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const std::string layer_prefix = Name("layers." + std::to_string(layer));
    const std::vector<std::string> qkv_prefixes = {
        layer_prefix + ".self_attn.q_proj", layer_prefix + ".self_attn.k_proj",
        layer_prefix + ".self_attn.v_proj"};
    auto qkv = TryFuseLinear(checkpoint, qkv_prefixes);
    if (qkv.has_value()) {
      append_fused_eval(*qkv);
      pending_erase.insert(pending_erase.end(), qkv_prefixes.begin(),
                           qkv_prefixes.end());
    } else {
    }
    fused_qkv_.push_back(std::move(qkv));

    const std::vector<std::string> gate_up_prefixes = {
        layer_prefix + ".mlp.gate_proj", layer_prefix + ".mlp.up_proj"};
    auto gate_up = TryFuseLinear(checkpoint, gate_up_prefixes);
    if (gate_up.has_value()) {
      append_fused_eval(*gate_up);
      pending_erase.insert(pending_erase.end(), gate_up_prefixes.begin(),
                           gate_up_prefixes.end());
    } else {
    }
    fused_gate_up_.push_back(std::move(gate_up));

    if (!pending_eval.empty() && (((layer + 1) % kFuseEvalChunkLayers) == 0 ||
                                  layer + 1 == config_.num_hidden_layers)) {
      mx::eval(pending_eval);
      for (const std::string &item_prefix : pending_erase) {
        checkpoint.EraseLinear(item_prefix);
      }
      pending_eval.clear();
      pending_erase.clear();
    } else {
    }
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
  const std::string o_proj_prefix = prefix + ".self_attn.o_proj";
  const mx::array &o_weight = checkpoint_.Weight(o_proj_prefix + ".weight");
  const int o_rows = o_weight.shape(0);
  const int row_count = x.shape(0) * x.shape(1);
  const QuantizationConfig o_quant = checkpoint_.Quantization(o_proj_prefix);
  const bool o_has_scales = checkpoint_.Has(o_proj_prefix + ".scales");
  const bool o_has_biases = checkpoint_.Has(o_proj_prefix + ".biases");
  const bool o_has_bias = checkpoint_.Has(o_proj_prefix + ".bias");

  mx::array hidden = x;
  mx::array mlp_input = x;
  bool deferred_post_rms = false;
  const mx::array attn_flat =
      attended.ndim() == 3 ? attended
                           : mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                         {x.shape(0), x.shape(1), -1});
  const bool use_fused_o_add =
      !config_.projection_dtype.has_value() && x.dtype() == attn_flat.dtype() &&
      CanUseFusedQmv4Bit(attn_flat, o_quant, o_has_scales, o_has_biases,
                         o_has_bias, o_rows, /*k_divisor=*/1024);
  if (use_fused_o_add) {
    hidden = FusedQmvAdd4BitKernel()(
        {attn_flat, o_weight, checkpoint_.Weight(o_proj_prefix + ".scales"),
         checkpoint_.Weight(o_proj_prefix + ".biases"), x},
        {x.shape()}, {x.dtype()}, {32, o_rows / 2, 1}, {32, 4, 1},
        {{"T", x.dtype()}, {"K", attn_flat.shape(-1)}}, std::nullopt, false,
        {})[0];
    if (fused_gate_up_[layer].has_value() && hidden.shape(-1) == 1024 &&
        CanUseFusedQmv4Bit(hidden, fused_gate_up_[layer]->quantization,
                           fused_gate_up_[layer]->scales.has_value(),
                           fused_gate_up_[layer]->biases.has_value(),
                           fused_gate_up_[layer]->bias.has_value(),
                           fused_gate_up_[layer]->weight.shape(0) / 2,
                           /*k_divisor=*/1024)) {
      deferred_post_rms = true;
      mlp_input = hidden;
    } else {
      mlp_input = ProjectionInput(hidden, prefix + ".post_attention_layernorm");
    }
  } else {
    mx::array projected_attn = attn_flat;
    if (!config_.projection_dtype.has_value() &&
        CanUseSinglePassQmm4Bit(attn_flat, o_quant, o_has_scales, o_has_biases,
                                o_has_bias, o_rows, /*splitk_only=*/false)) {
      constexpr int bm = 32;
      const int bn = PickPrefillQmmTileN(row_count, o_rows);
      const int grid_x = (o_rows / bn) * 32;
      const int grid_y = ((row_count + bm - 1) / bm) * 4;
      projected_attn = SinglePassQmm4OptResKernel()(
          {attn_flat, o_weight, checkpoint_.Weight(o_proj_prefix + ".scales"),
           checkpoint_.Weight(o_proj_prefix + ".biases"), attn_flat},
          {x.shape()}, {attn_flat.dtype()}, {grid_x, grid_y, 1}, {32, 4, 1},
          {{"T", attn_flat.dtype()},
           {"BN", bn},
           {"HAS_RES", false},
           {"IS_BF16", attn_flat.dtype() == mx::bfloat16}},
          std::nullopt, false, {})[0];
    } else {
      projected_attn = Project(attn_flat, o_proj_prefix);
    }
    const int hidden_dim = x.shape(-1);
    if (UseMetalFusedKernels() && !config_.projection_dtype.has_value() &&
        x.dtype() == projected_attn.dtype() &&
        hidden_dim <= kFusedRmsThreads * kFusedRmsMaxRegisterElements) {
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
      const mx::array &post_norm_w =
          checkpoint_.Weight(prefix + ".post_attention_layernorm.weight");
      activated = FusedGateUpSwigluQmv4BitKernel()(
          {mlp_input, post_norm_w, gu.weight, *gu.scales, *gu.biases,
           kernel_params_},
          {{1, 1, intermediate_dim}}, {mlp_input.dtype()},
          {32, intermediate_dim / 2, 1}, {32, 4, 1},
          {{"T", mlp_input.dtype()},
           {"K", mlp_input.shape(-1)},
           {"D", intermediate_dim},
           {"FUSE_RMS", deferred_post_rms}},
          std::nullopt, false, {})[0];
    } else if (CanUseFusedMmaQmv4Bit(
                   mlp_input, gu.quantization, gu.scales.has_value(),
                   gu.biases.has_value(), gu.bias.has_value(), intermediate_dim,
                   /*bn_divisor=*/16)) {
      const int tm = row_count > 8 ? 2 : 1;
      activated = FusedGateUpSwigluMma4BitKernel()(
          {mlp_input, gu.weight, *gu.scales, *gu.biases},
          {{mlp_input.shape(0), mlp_input.shape(1), intermediate_dim}},
          {mlp_input.dtype()}, {(intermediate_dim / 16) * 32, 4, 1}, {32, 4, 1},
          {{"T", mlp_input.dtype()}, {"BN", 16}, {"TM", tm}}, std::nullopt,
          false, {})[0];
    } else if (CanUseFusedMmaQmv(mlp_input, gu.quantization,
                                 gu.scales.has_value(), gu.biases.has_value(),
                                 gu.bias.has_value(), intermediate_dim,
                                 /*bn_divisor=*/16, /*expected_bits=*/8)) {
      const int tm = row_count > 8 ? 2 : 1;
      activated = FusedGateUpSwigluMma8BitKernel()(
          {mlp_input, gu.weight, *gu.scales, *gu.biases},
          {{mlp_input.shape(0), mlp_input.shape(1), intermediate_dim}},
          {mlp_input.dtype()}, {(intermediate_dim / 16) * 32, 4, 1}, {32, 4, 1},
          {{"T", mlp_input.dtype()}, {"BN", 16}, {"TM", tm}}, std::nullopt,
          false, {})[0];
    } else if (CanUsePrefillGateUpSwigluQmm4(
                   mlp_input, gu.quantization, gu.scales.has_value(),
                   gu.biases.has_value(), gu.bias.has_value(),
                   intermediate_dim)) {
      constexpr int bm = 32;
      const int bn = (intermediate_dim % 64) == 0 ? 64 : 32;
      const int grid_x = (intermediate_dim / bn) * 32;
      const int grid_y = ((row_count + bm - 1) / bm) * 4;
      activated = PrefillGateUpSwigluQmm4Kernel()(
          {mlp_input, gu.weight, *gu.scales, *gu.biases},
          {{mlp_input.shape(0), mlp_input.shape(1), intermediate_dim}},
          {mlp_input.dtype()}, {grid_x, grid_y, 1}, {32, 4, 1},
          {{"T", mlp_input.dtype()},
           {"BN", bn},
           {"IS_BF16", mlp_input.dtype() == mx::bfloat16}},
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
  } else if (!config_.projection_dtype.has_value() &&
             hidden.dtype() == activated.dtype() &&
             CanUseSinglePassQmm4Bit(
                 activated, checkpoint_.Quantization(down_proj_prefix),
                 checkpoint_.Has(down_proj_prefix + ".scales"),
                 checkpoint_.Has(down_proj_prefix + ".biases"),
                 checkpoint_.Has(down_proj_prefix + ".bias"),
                 down_weight.shape(0), /*splitk_only=*/false)) {
    const int out_rows = down_weight.shape(0);
    constexpr int bm = 32;
    const int bn = PickPrefillQmmTileN(row_count, out_rows);
    const int grid_x = (out_rows / bn) * 32;
    const int grid_y = ((row_count + bm - 1) / bm) * 4;
    return SinglePassQmm4OptResKernel()(
        {activated, down_weight,
         checkpoint_.Weight(down_proj_prefix + ".scales"),
         checkpoint_.Weight(down_proj_prefix + ".biases"), hidden},
        {hidden.shape()}, {hidden.dtype()}, {grid_x, grid_y, 1}, {32, 4, 1},
        {{"T", hidden.dtype()},
         {"BN", bn},
         {"HAS_RES", true},
         {"IS_BF16", hidden.dtype() == mx::bfloat16}},
        std::nullopt, false, {})[0];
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
    const FusedLinear &fused_qkv = *fused_qkv_[layer];
    const int batch_size = x.shape(0);
    const int seq_len = x.shape(1);
    KVCache &cache = (*row_caches[0])[layer];
    const int32_t cache_offset = cache.offset();
    const mx::array offset_array(&cache_offset, {1}, mx::int32);
    const int total_heads =
        config_.num_attention_heads + 2 * config_.num_key_value_heads;
    std::vector<mx::array> qkv_heads;
    const bool fuse_in_rms =
        !config_.projection_dtype.has_value() && x.shape(-1) == 1024 &&
        CanUseFusedQmv4Bit(
            x, fused_qkv.quantization, fused_qkv.scales.has_value(),
            fused_qkv.biases.has_value(), fused_qkv.bias.has_value(),
            fused_qkv.weight.shape(0), /*k_divisor=*/1024);
    if (fuse_in_rms) {
      qkv_heads = MegaFusedQkvQmv4NormRopeKernel()(
          {x, checkpoint_.Weight(prefix + ".input_layernorm.weight"),
           fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
           checkpoint_.Weight(prefix + ".self_attn.q_norm.weight"),
           checkpoint_.Weight(prefix + ".self_attn.k_norm.weight"),
           offset_array, kernel_params_, rope_inv_freq_},
          {{1, config_.num_attention_heads, 1, kFusedHeadDim},
           {1, config_.num_key_value_heads, 1, kFusedHeadDim},
           {1, config_.num_key_value_heads, 1, kFusedHeadDim}},
          {x.dtype(), x.dtype(), x.dtype()}, {32, total_heads * 4, 1},
          {32, 4, 1},
          {{"T", x.dtype()},
           {"K", x.shape(-1)},
           {"H_q", config_.num_attention_heads},
           {"H_kv", config_.num_key_value_heads},
           {"FUSE_RMS", true}},
          std::nullopt, false, {});
    } else {
      const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
      if (CanUseFusedQmv4Bit(
              normed, fused_qkv.quantization, fused_qkv.scales.has_value(),
              fused_qkv.biases.has_value(), fused_qkv.bias.has_value(),
              fused_qkv.weight.shape(0), /*k_divisor=*/1024)) {
        qkv_heads = MegaFusedQkvQmv4NormRopeKernel()(
            {normed, checkpoint_.Weight(prefix + ".input_layernorm.weight"),
             fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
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
             {"H_kv", config_.num_key_value_heads},
             {"FUSE_RMS", false}},
            std::nullopt, false, {});
      } else {
        const int qkv_rows = fused_qkv.weight.shape(0);
        mx::array qkv = normed;
        if (CanUseSinglePassQmm4Bit(normed, fused_qkv.quantization,
                                    fused_qkv.scales.has_value(),
                                    fused_qkv.biases.has_value(),
                                    fused_qkv.bias.has_value(), qkv_rows,
                                    /*splitk_only=*/false)) {
          const int row_count = batch_size * seq_len;
          constexpr int bm = 32;
          const int bn = PickPrefillQmmTileN(row_count, qkv_rows);
          const int grid_x = (qkv_rows / bn) * 32;
          const int grid_y = ((row_count + bm - 1) / bm) * 4;
          qkv = SinglePassQmm4OptResKernel()(
              {normed, fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
               normed},
              {{batch_size, seq_len, qkv_rows}}, {normed.dtype()},
              {grid_x, grid_y, 1}, {32, 4, 1},
              {{"T", normed.dtype()},
               {"BN", bn},
               {"HAS_RES", false},
               {"IS_BF16", normed.dtype() == mx::bfloat16}},
              std::nullopt, false, {})[0];
        } else {
          qkv = ProjectFused(normed, fused_qkv);
        }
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
    }
    const auto [filled_keys, filled_values] =
        cache.UpdateAndFetch(qkv_heads[1], qkv_heads[2]);
    if (batch_size == 1 && seq_len >= 2 && seq_len <= 8 &&
        cache.raw_keys().has_value() && cache.raw_values().has_value() &&
        (qkv_heads[0].dtype() == mx::bfloat16 ||
         qkv_heads[0].dtype() == mx::float16) &&
        (config_.num_attention_heads % config_.num_key_value_heads) == 0) {
      constexpr int kNsg = 8;
      const int32_t kv_len_val = cache.offset();
      const mx::array kv_len_arr(&kv_len_val, {1}, mx::int32);
      const float scale_val = AttentionScale();
      const mx::array scale_arr(&scale_val, {1}, mx::float32);
      const int gqa = config_.num_attention_heads / config_.num_key_value_heads;
      const mx::array attended_flat = MultiQSdpaKernel()(
          {qkv_heads[0], *cache.raw_keys(), *cache.raw_values(), kv_len_arr,
           scale_arr},
          {{1, seq_len, config_.num_attention_heads * kFusedHeadDim}},
          {qkv_heads[0].dtype()}, {kNsg * 32, config_.num_attention_heads, 1},
          {kNsg * 32, 1, 1},
          {{"T", qkv_heads[0].dtype()}, {"GQA", gqa}, {"MQ", 8}, {"NSG", kNsg}},
          std::nullopt, false, {})[0];
      return AttentionOutputAndMlp(x, attended_flat, layer, prefix);
    } else {
      const mx::array attended =
          ScaledDotProductAttentionRow(qkv_heads[0], filled_keys, filled_values,
                                       AttentionScale(), row_lengths[0]);
      return AttentionOutputAndMlp(x, attended, layer, prefix);
    }
  } else if (UseMetalFusedKernels() && row_lengths.size() > 1 &&
             x.shape(0) == 1 && fused_qkv_[layer].has_value() &&
             config_.head_dim == kFusedHeadDim && config_.has_query_key_norm &&
             !config_.traditional_rope) {
    const FusedLinear &fused_qkv = *fused_qkv_[layer];
    const int total_tokens = x.shape(1);
    const int qkv_rows = fused_qkv.weight.shape(0);
    const int total_heads =
        config_.num_attention_heads + 2 * config_.num_key_value_heads;
    const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
    mx::array qkv = normed;
    if (CanUseSinglePassQmm4Bit(
            normed, fused_qkv.quantization, fused_qkv.scales.has_value(),
            fused_qkv.biases.has_value(), fused_qkv.bias.has_value(), qkv_rows,
            /*splitk_only=*/false)) {
      constexpr int bm = 32;
      const int bn = PickPrefillQmmTileN(total_tokens, qkv_rows);
      const int grid_x = (qkv_rows / bn) * 32;
      const int grid_y = ((total_tokens + bm - 1) / bm) * 4;
      qkv = SinglePassQmm4OptResKernel()(
          {normed, fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
           normed},
          {{1, total_tokens, qkv_rows}}, {normed.dtype()}, {grid_x, grid_y, 1},
          {32, 4, 1},
          {{"T", normed.dtype()},
           {"BN", bn},
           {"HAS_RES", false},
           {"IS_BF16", normed.dtype() == mx::bfloat16}},
          std::nullopt, false, {})[0];
    } else {
      qkv = ProjectFused(normed, fused_qkv);
    }

    const int flat_width = config_.num_attention_heads * kFusedHeadDim;
    const bool gqa_divisible =
        (config_.num_attention_heads % config_.num_key_value_heads) == 0;
    const int gqa = gqa_divisible ? config_.num_attention_heads /
                                        config_.num_key_value_heads
                                  : 1;
    const float scale_val = AttentionScale();
    const mx::array scale_arr(&scale_val, {1}, mx::float32);

    std::vector<mx::array> attended_rows;
    attended_rows.reserve(row_lengths.size());
    int start = 0;
    for (size_t row = 0; row < row_lengths.size(); ++row) {
      const int row_len = row_lengths[row];
      const int stop = start + row_len;
      const mx::array qkv_row =
          mx::slice(qkv, {0, start, 0}, {1, stop, qkv_rows});
      KVCache &cache = (*row_caches[row])[layer];
      const int32_t cache_offset = cache.offset();
      const mx::array offset_array(&cache_offset, {1}, mx::int32);
      const std::vector<mx::array> qkv_heads = FusedQkvNormRopeKernel()(
          {qkv_row, checkpoint_.Weight(prefix + ".self_attn.q_norm.weight"),
           checkpoint_.Weight(prefix + ".self_attn.k_norm.weight"),
           offset_array, kernel_params_, rope_inv_freq_},
          {{1, config_.num_attention_heads, row_len, kFusedHeadDim},
           {1, config_.num_key_value_heads, row_len, kFusedHeadDim},
           {1, config_.num_key_value_heads, row_len, kFusedHeadDim}},
          {qkv_row.dtype(), qkv_row.dtype(), qkv_row.dtype()},
          {32, total_heads * row_len, 1}, {32, 1, 1},
          {{"T", qkv_row.dtype()},
           {"H_q", config_.num_attention_heads},
           {"H_kv", config_.num_key_value_heads}},
          std::nullopt, false, {});
      const auto [filled_keys, filled_values] =
          cache.UpdateAndFetch(qkv_heads[1], qkv_heads[2]);
      if (row_len >= 2 && row_len <= 8 && cache.raw_keys().has_value() &&
          cache.raw_values().has_value() && gqa_divisible &&
          (qkv_heads[0].dtype() == mx::bfloat16 ||
           qkv_heads[0].dtype() == mx::float16)) {
        constexpr int kNsg = 8;
        const int32_t kv_len_val = cache.offset();
        const mx::array kv_len_arr(&kv_len_val, {1}, mx::int32);
        attended_rows.push_back(MultiQSdpaKernel()(
            {qkv_heads[0], *cache.raw_keys(), *cache.raw_values(), kv_len_arr,
             scale_arr},
            {{1, row_len, flat_width}}, {qkv_heads[0].dtype()},
            {kNsg * 32, config_.num_attention_heads, 1}, {kNsg * 32, 1, 1},
            {{"T", qkv_heads[0].dtype()},
             {"GQA", gqa},
             {"MQ", 8},
             {"NSG", kNsg}},
            std::nullopt, false, {})[0]);
      } else {
        const mx::array row_attn = ScaledDotProductAttentionRow(
            qkv_heads[0], filled_keys, filled_values, scale_val, row_len);
        attended_rows.push_back(mx::reshape(
            mx::transpose(row_attn, {0, 2, 1, 3}), {1, row_len, flat_width}));
      }
      start = stop;
    }
    return AttentionOutputAndMlp(x, mx::concatenate(attended_rows, 1), layer,
                                 prefix);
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

mx::array Qwen3Decoder::LastLayerTailOnly(const mx::array &x, int layer,
                                          KVCache &cache,
                                          int output_tail_tokens) const {
  const std::string prefix = Name("layers." + std::to_string(layer));
  const int seq_len = x.shape(1);
  const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
  const auto [keys, values] = UnrotatedKeysValues(normed, layer, prefix);
  const auto [filled_keys, filled_values] =
      cache.UpdateAndFetch(Rotated(keys, cache), values);
  if (output_tail_tokens < 0) {
    mx::async_eval(cache.Arrays());
    return mx::slice(x, {0, seq_len - 1, 0}, x.shape());
  } else {
  }
  const int tail_start = seq_len - output_tail_tokens;
  const mx::array x_tail = mx::slice(x, {0, tail_start, 0}, x.shape());
  const mx::array normed_tail =
      mx::slice(normed, {0, tail_start, 0}, normed.shape());
  const int tail_offset = cache.offset() - output_tail_tokens;
  const mx::array queries = mx::fast::rope(
      Queries(normed_tail, layer, prefix), config_.head_dim,
      config_.traditional_rope, config_.rope_theta, 1.0f, tail_offset);
  if (UseMetalFusedKernels() && output_tail_tokens >= 2 &&
      output_tail_tokens <= 8 && cache.raw_keys().has_value() &&
      cache.raw_values().has_value() &&
      (queries.dtype() == mx::bfloat16 || queries.dtype() == mx::float16) &&
      config_.head_dim == kFusedHeadDim &&
      (config_.num_attention_heads % config_.num_key_value_heads) == 0) {
    constexpr int kNsg = 8;
    const int32_t kv_len_val = cache.offset();
    const mx::array kv_len_arr(&kv_len_val, {1}, mx::int32);
    const float scale_val = AttentionScale();
    const mx::array scale_arr(&scale_val, {1}, mx::float32);
    const int gqa = config_.num_attention_heads / config_.num_key_value_heads;
    const mx::array attended_flat = MultiQSdpaKernel()(
        {queries, *cache.raw_keys(), *cache.raw_values(), kv_len_arr,
         scale_arr},
        {{1, output_tail_tokens, config_.num_attention_heads * kFusedHeadDim}},
        {queries.dtype()}, {kNsg * 32, config_.num_attention_heads, 1},
        {kNsg * 32, 1, 1},
        {{"T", queries.dtype()}, {"GQA", gqa}, {"MQ", 8}, {"NSG", kNsg}},
        std::nullopt, false, {})[0];
    return AttentionOutputAndMlp(x_tail, attended_flat, layer, prefix);
  } else {
    const mx::array attended =
        ScaledDotProductAttentionRow(queries, filled_keys, filled_values,
                                     AttentionScale(), output_tail_tokens);
    return AttentionOutputAndMlp(x_tail, attended, layer, prefix);
  }
}

mx::array Qwen3Decoder::Forward(const mx::array &embeddings,
                                std::vector<KVCache> &caches,
                                const std::vector<int> &capture_layers,
                                std::vector<mx::array> *captured,
                                const std::atomic<bool> *cancel,
                                int output_tail_tokens) const {
  mx::array hidden = embeddings;
  // Note (Yucheng Hu): MLX frees temporaries per buffer, so eval per layer.
  // Note (XXXXRT666): only past kSingleGraphTokens, so a short input such as a
  // draft block or a code predictor's first step builds without waiting.
  const bool is_prefill = embeddings.shape(1) > kSingleGraphTokens;
  const std::vector<int> row_lengths = {embeddings.shape(1)};
  const std::vector<std::vector<KVCache> *> row_caches = {&caches};
  const int last_layer = config_.num_hidden_layers - 1;
  const bool use_last_layer_tail =
      embeddings.shape(0) == 1 && embeddings.shape(1) > 1 &&
      (output_tail_tokens < 0 ||
       (output_tail_tokens > 0 && output_tail_tokens < embeddings.shape(1)));
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    if (std::count(capture_layers.begin(), capture_layers.end(), layer) > 0) {
      captured->push_back(hidden);
    } else {
    }
    const mx::array layer_input = hidden;
    if (layer == last_layer && use_last_layer_tail) {
      hidden =
          LastLayerTailOnly(hidden, layer, caches[layer], output_tail_tokens);
    } else {
      hidden = Layer(hidden, layer, row_lengths, row_caches);
    }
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
    const FusedLinear kv_linear =
        SliceFusedRows(*fused_qkv_[layer], query_dim, query_dim + 2 * kv_dim);
    const int row_count = batch * length;
    mx::array kv = x;
    if (CanUseSinglePassQmm4Bit(x, kv_linear.quantization,
                                kv_linear.scales.has_value(),
                                kv_linear.biases.has_value(),
                                kv_linear.bias.has_value(), 2 * kv_dim,
                                /*splitk_only=*/false)) {
      constexpr int bm = 32;
      const int bn = PickPrefillQmmTileN(row_count, 2 * kv_dim);
      const int grid_x = ((2 * kv_dim) / bn) * 32;
      const int grid_y = ((row_count + bm - 1) / bm) * 4;
      kv = SinglePassQmm4OptResKernel()(
          {x, kv_linear.weight, *kv_linear.scales, *kv_linear.biases, x},
          {{batch, length, 2 * kv_dim}}, {x.dtype()}, {grid_x, grid_y, 1},
          {32, 4, 1},
          {{"T", x.dtype()},
           {"BN", bn},
           {"HAS_RES", false},
           {"IS_BF16", x.dtype() == mx::bfloat16}},
          std::nullopt, false, {})[0];
    } else {
      kv = ProjectFused(x, kv_linear);
    }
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

mx::array Qwen3Decoder::ArgmaxLogits(const mx::array &hidden_states) const {
  const int hidden_dim = hidden_states.shape(-1);
  const int row_count =
      hidden_dim > 0 ? static_cast<int>(hidden_states.size() / hidden_dim) : 0;
  if (row_count == 1) {
    return mx::reshape(
        ArgmaxLastLogits(mx::reshape(hidden_states, {1, 1, hidden_dim})), {1});
  } else {
  }
  const mx::array normed =
      checkpoint_.RmsNorm(hidden_states, Name("norm"), config_.rms_norm_eps);
  const std::string out_prefix =
      checkpoint_.Has(Name("output_projection.weight"))
          ? Name("output_projection")
          : Name("embed_tokens");
  const mx::array &out_weight = checkpoint_.Weight(out_prefix + ".weight");
  const QuantizationConfig out_quant = checkpoint_.Quantization(out_prefix);
  const bool out_has_scales = checkpoint_.Has(out_prefix + ".scales");
  const bool out_has_biases = checkpoint_.Has(out_prefix + ".biases");
  const bool out_has_bias = checkpoint_.Has(out_prefix + ".bias");
  if (CanUseFusedMmaQmv4Bit(normed, out_quant, out_has_scales, out_has_biases,
                            out_has_bias, out_weight.shape(0),
                            /*bn_divisor=*/1)) {
    constexpr int kBn = 32;
    const int vocab_size = out_weight.shape(0);
    const int num_blocks = (vocab_size + kBn - 1) / kBn;
    const int tm = row_count > 8 ? 2 : 1;
    const std::vector<mx::array> stage1 = LmHeadArgmaxMmaStage1Kernel()(
        {normed, out_weight, checkpoint_.Weight(out_prefix + ".scales"),
         checkpoint_.Weight(out_prefix + ".biases")},
        {{row_count, num_blocks}, {row_count, num_blocks}},
        {mx::float32, mx::uint32}, {num_blocks * 32, 4, 1}, {32, 4, 1},
        {{"T", normed.dtype()}, {"BN", kBn}, {"TM", tm}}, std::nullopt, false,
        {});
    return LmHeadArgmaxMmaStage2Kernel()(
        {stage1[0], stage1[1]}, {{row_count}}, {mx::uint32},
        {256, row_count, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
  } else if (UseMetalFusedKernels() &&
             (normed.dtype() == mx::bfloat16 ||
              normed.dtype() == mx::float16) &&
             row_count >= 17 && out_has_scales && out_has_biases &&
             !out_has_bias && out_quant.bits == 4 &&
             out_quant.group_size == 64 && out_quant.mode == "affine" &&
             (hidden_dim % 64) == 0 && out_weight.shape(0) >= 64) {
    constexpr int kBm = 32;
    constexpr int kBn = 64;
    const int vocab_size = out_weight.shape(0);
    const int num_blocks = (vocab_size + kBn - 1) / kBn;
    const int grid_y = ((row_count + kBm - 1) / kBm) * 4;
    const std::vector<mx::array> stage1 = LmHeadArgmaxQmm4Stage1Kernel()(
        {normed, out_weight, checkpoint_.Weight(out_prefix + ".scales"),
         checkpoint_.Weight(out_prefix + ".biases")},
        {{row_count, num_blocks}, {row_count, num_blocks}},
        {mx::float32, mx::uint32}, {num_blocks * 32, grid_y, 1}, {32, 4, 1},
        {{"T", normed.dtype()}, {"IS_BF16", normed.dtype() == mx::bfloat16}},
        std::nullopt, false, {});
    return LmHeadArgmaxMmaStage2Kernel()(
        {stage1[0], stage1[1]}, {{row_count}}, {mx::uint32},
        {256, row_count, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
  } else {
    const mx::array logits = OutputProjection(normed);
    return mx::argmax(mx::reshape(logits, {row_count, logits.shape(-1)}), -1);
  }
}

mx::array Qwen3Decoder::BatchLayer(const mx::array &x, int layer,
                                   BatchedKVCache &cache,
                                   const mx::array &offsets,
                                   const std::optional<mx::array> &mask) const {
  const std::string prefix = Name("layers." + std::to_string(layer));
  const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
  if (UseMetalFusedKernels() && fused_qkv_[layer].has_value() &&
      config_.head_dim == kFusedHeadDim && config_.has_query_key_norm &&
      !config_.traditional_rope) {
    const FusedLinear &fused_qkv = *fused_qkv_[layer];
    const int batch_size = x.shape(0);
    const int seq_len = x.shape(1);
    const int total_heads =
        config_.num_attention_heads + 2 * config_.num_key_value_heads;
    std::vector<mx::array> qkv_heads;
    if (CanUseFusedQmv4Bit(
            normed, fused_qkv.quantization, fused_qkv.scales.has_value(),
            fused_qkv.biases.has_value(), fused_qkv.bias.has_value(),
            fused_qkv.weight.shape(0), /*k_divisor=*/1024)) {
      qkv_heads = MegaFusedQkvQmv4NormRopeKernel()(
          {normed, checkpoint_.Weight(prefix + ".input_layernorm.weight"),
           fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
           checkpoint_.Weight(prefix + ".self_attn.q_norm.weight"),
           checkpoint_.Weight(prefix + ".self_attn.k_norm.weight"), offsets,
           kernel_params_, rope_inv_freq_},
          {{1, config_.num_attention_heads, 1, kFusedHeadDim},
           {1, config_.num_key_value_heads, 1, kFusedHeadDim},
           {1, config_.num_key_value_heads, 1, kFusedHeadDim}},
          {normed.dtype(), normed.dtype(), normed.dtype()},
          {32, total_heads * 4, 1}, {32, 4, 1},
          {{"T", normed.dtype()},
           {"K", normed.shape(-1)},
           {"H_q", config_.num_attention_heads},
           {"H_kv", config_.num_key_value_heads},
           {"FUSE_RMS", false}},
          std::nullopt, false, {});
    } else {
      const int qkv_rows = fused_qkv.weight.shape(0);
      mx::array qkv = normed;
      if (CanUseSinglePassQmm4Bit(normed, fused_qkv.quantization,
                                  fused_qkv.scales.has_value(),
                                  fused_qkv.biases.has_value(),
                                  fused_qkv.bias.has_value(), qkv_rows,
                                  /*splitk_only=*/false)) {
        const int row_count = batch_size * seq_len;
        constexpr int bm = 32;
        const int bn = PickPrefillQmmTileN(row_count, qkv_rows);
        const int grid_x = (qkv_rows / bn) * 32;
        const int grid_y = ((row_count + bm - 1) / bm) * 4;
        qkv = SinglePassQmm4OptResKernel()(
            {normed, fused_qkv.weight, *fused_qkv.scales, *fused_qkv.biases,
             normed},
            {{batch_size, seq_len, qkv_rows}}, {normed.dtype()},
            {grid_x, grid_y, 1}, {32, 4, 1},
            {{"T", normed.dtype()},
             {"BN", bn},
             {"HAS_RES", false},
             {"IS_BF16", normed.dtype() == mx::bfloat16}},
            std::nullopt, false, {})[0];
      } else {
        qkv = ProjectFused(normed, fused_qkv);
      }
      qkv_heads = FusedQkvNormRopeKernel()(
          {qkv, checkpoint_.Weight(prefix + ".self_attn.q_norm.weight"),
           checkpoint_.Weight(prefix + ".self_attn.k_norm.weight"), offsets,
           kernel_params_, rope_inv_freq_},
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
    auto [cached_keys, cached_values] =
        cache.Append(qkv_heads[1], qkv_heads[2]);
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        qkv_heads[0], cached_keys, cached_values, AttentionScale(),
        /*window_size=*/-1, mask.has_value() ? "array" : "", mask);
    return AttentionOutputAndMlp(x, attended, layer, prefix);
  } else {
  }

  // Each row rotates at its own position.
  const auto rotated = [&](const mx::array &heads) {
    return mx::fast::rope(heads, config_.head_dim, config_.traditional_rope,
                          config_.rope_theta, 1.0f, offsets);
  };
  const auto [keys, values] = UnrotatedKeysValues(normed, layer, prefix);
  auto [cached_keys, cached_values] = cache.Append(rotated(keys), values);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      rotated(Queries(normed, layer, prefix)), cached_keys, cached_values,
      AttentionScale(), /*window_size=*/-1, mask.has_value() ? "array" : "",
      mask);
  return AttentionOutputAndMlp(x, attended, layer, prefix);
}

void Qwen3Decoder::DecodeGreedyBatch(
    std::vector<PrefilledSequence> &sequences,
    const std::function<bool(size_t, int)> &accept) const {
  if (sequences.empty()) {
    return;
  } else {
  }
  const int initial_batch = static_cast<int>(sequences.size());
  int longest_prompt = 0;
  std::vector<mx::array> first_tokens;
  // Each active row's index in sequences and true position.
  std::vector<size_t> active_indices;
  std::vector<int32_t> positions;
  first_tokens.reserve(sequences.size());
  active_indices.reserve(sequences.size());
  positions.reserve(sequences.size());
  for (size_t i = 0; i < sequences.size(); ++i) {
    const PrefilledSequence &sequence = sequences[i];
    longest_prompt = std::max(longest_prompt, sequence.prompt_length);
    first_tokens.push_back(
        mx::astype(mx::reshape(sequence.first_token, {1}), mx::uint32));
    active_indices.push_back(i);
    positions.push_back(sequence.prompt_length);
  }
  // Rows are left-padded to the longest prompt; the pad slots are masked out.
  std::vector<int32_t> active_pads;
  active_pads.reserve(sequences.size());
  int32_t max_pad = 0;
  for (const PrefilledSequence &sequence : sequences) {
    const int32_t pad = longest_prompt - sequence.prompt_length;
    active_pads.push_back(pad);
    max_pad = std::max(max_pad, pad);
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
  mx::array pad_counts(active_pads.data(), {initial_batch, 1}, mx::int32);
  mx::array next_tokens = mx::concatenate(first_tokens, 0);
  mx::async_eval({next_tokens});
  while (!active_indices.empty()) {
    const int active_batch = static_cast<int>(active_indices.size());
    const mx::array tokens = next_tokens;
    // Queue the next step for all active rows before reading this one, as the
    // single-sequence loop does.
    const mx::array hidden = DecodeBatchHidden(
        EmbedTokens(mx::reshape(tokens, {active_batch, 1})), caches,
        mx::array(positions.data(), {active_batch}, mx::int32), pad_counts,
        max_pad > 0);
    next_tokens = ArgmaxLogits(hidden);
    mx::async_eval({next_tokens});
    mx::eval(tokens);
    const uint32_t *token_ids = tokens.data<uint32_t>();
    std::vector<size_t> next_active_indices;
    std::vector<int32_t> next_positions;
    std::vector<int32_t> next_pads;
    std::vector<int32_t> kept_rows;
    next_active_indices.reserve(active_indices.size());
    next_positions.reserve(active_indices.size());
    next_pads.reserve(active_indices.size());
    kept_rows.reserve(active_indices.size());
    int32_t next_max_pad = 0;
    for (int row = 0; row < active_batch; ++row) {
      const int32_t next_pos = positions[row] + 1;
      if (!accept(active_indices[row], static_cast<int>(token_ids[row]))) {
        next_active_indices.push_back(active_indices[row]);
        next_positions.push_back(next_pos);
        next_pads.push_back(active_pads[row]);
        next_max_pad = std::max(next_max_pad, active_pads[row]);
        kept_rows.push_back(row);
      } else {
      }
    }
    if (!kept_rows.empty() && kept_rows.size() < active_indices.size()) {
      const mx::array keep(kept_rows.data(),
                           {static_cast<int>(kept_rows.size())}, mx::int32);
      next_tokens = mx::take(next_tokens, keep, 0);
      if (next_max_pad > 0) {
        pad_counts = mx::take(pad_counts, keep, 0);
      } else {
      }
      if (active_batch >= 6) {
        constexpr size_t kCompactEvalChunkLayers = 7;
        std::vector<mx::array> compact_eval;
        compact_eval.reserve(kCompactEvalChunkLayers * 2);
        for (size_t layer_idx = 0; layer_idx < caches.size(); ++layer_idx) {
          caches[layer_idx].KeepRows(keep);
          compact_eval.push_back(caches[layer_idx].keys());
          compact_eval.push_back(caches[layer_idx].values());
          if (compact_eval.size() >= kCompactEvalChunkLayers * 2 ||
              layer_idx + 1 == caches.size()) {
            mx::eval(compact_eval);
            compact_eval.clear();
          } else {
          }
        }
      } else {
        for (BatchedKVCache &cache : caches) {
          cache.KeepRows(keep);
        }
      }
    } else {
    }
    active_indices = std::move(next_active_indices);
    positions = std::move(next_positions);
    active_pads = std::move(next_pads);
    max_pad = next_max_pad;
  }
}

mx::array Qwen3Decoder::DecodeBatchHidden(const mx::array &embeddings,
                                          std::vector<BatchedKVCache> &caches,
                                          const mx::array &offsets,
                                          const mx::array &pads,
                                          bool has_padding) const {
  const int attended = caches[0].length() + 1;
  std::optional<mx::array> mask;
  if (has_padding) {
    mask = mx::reshape(mx::greater_equal(mx::arange(attended, mx::int32), pads),
                       {pads.shape(0), 1, 1, attended});
  } else {
  }
  mx::array hidden = embeddings;
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    hidden = BatchLayer(hidden, layer, caches[layer], offsets, mask);
  }
  return hidden;
}

mx::array Qwen3Decoder::DecodeBatch(const mx::array &embeddings,
                                    std::vector<BatchedKVCache> &caches,
                                    const mx::array &offsets,
                                    const mx::array &pads) const {
  // The step appends one slot to every layer; attention covers them all, bar
  // each row's left padding.
  const mx::array hidden =
      DecodeBatchHidden(embeddings, caches, offsets, pads, true);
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
