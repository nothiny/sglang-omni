// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_model.h"

#include "common/kv_cache.h"
#include "qwen3_asr/qwen3_asr_ane_encoder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace qwen3_asr {

using omni_common::Qwen3DecoderConfig;

using omni_common::KVCache;

namespace mx = mlx::core;

namespace {

constexpr float kLayerNormEps = 1e-5f;
// Chunks, a second of audio each, that the convolutions take at a time.
constexpr int kConvolutionBlockChunks = 64;
constexpr int kAudioLayerNormThreads = 256;
constexpr int kAudioLayerNormMaxRegisterElements = 4;
constexpr int kAudioGemmTileM = 32;
constexpr int kAudioGemmTileN = 64;
constexpr int kAudioGemmTileK = 32;
constexpr int kAudioOutProjSinglePassMinTokens = 32;
constexpr int kAudioFc2SinglePassMinTokens = 96;

bool UseAudioMetalKernels() {
  return mx::default_device().type == mx::Device::DeviceType::gpu;
}

const char *kAudioMmaHeader = R"(
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

inline constexpr short2 omni_audio_mma_coord(ushort simd_lane_id) {
  const short qid = simd_lane_id / 4;
  const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
  const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
  return short2{fn, fm};
}

inline void omni_audio_mma_f16_f32(
    thread float2 &d,
    half2 a,
    half2 b,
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

inline float omni_audio_erf(float a) {
  float t = metal::abs(a);
  float s = a * a;
  float r;
  if (t > 0.927734375f) {
    r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
    float u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
    r = metal::fma(r, s, u);
    r = metal::fma(r, t, -1.06777877e-1f);
    r = metal::fma(r, t, -6.34846687e-1f);
    r = metal::fma(r, t, -1.28717512e-1f);
    r = metal::fma(r, t, -t);
    r = 1.0f - metal::exp(r);
    r = metal::copysign(r, a);
  } else {
    r = -5.96761703e-4f;
    r = metal::fma(r, s, 4.99119423e-3f);
    r = metal::fma(r, s, -2.67681349e-2f);
    r = metal::fma(r, s, 1.12819925e-1f);
    r = metal::fma(r, s, -3.76125336e-1f);
    r = metal::fma(r, s, 1.28379166e-1f);
    r = metal::fma(r, a, a);
  }
  return r;
}

inline float omni_audio_gelu(float x) {
  return 0.5f * x * (1.0f + omni_audio_erf(x * 0.7071067811865475f));
}
)";

// Fuses 3x3 stride-2 pad-1 FP16 Conv2d (Cin=1) + Bias + GELU, eliding the large
// pre-GELU activation buffer of conv2d1.
const mx::fast::CustomKernelFunction &Conv2dC1GeluKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_conv2d_3x3_s2_c1_gelu", {"x", "w", "bias"}, {"out"},
      R"(
        const int N = x_shape[0];
        const int H_in = x_shape[1];
        const int W_in = x_shape[2];
        const int Cout = w_shape[0];
        const int H_out = (H_in + 1) / 2;
        const int W_out = (W_in + 1) / 2;
        const int total_pixels = N * H_out * W_out;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int pix = static_cast<int>(threadgroup_position_in_grid.y) * 4 +
            static_cast<int>(sg_id);
        const int oc_base = static_cast<int>(threadgroup_position_in_grid.x) * 64;
        if (pix >= total_pixels) {
          return;
        }

        const int hw_out = H_out * W_out;
        const int n = pix / hw_out;
        const int rem = pix - n * hw_out;
        const int oh = rem / W_out;
        const int ow = rem - oh * W_out;

        const int ih0 = oh * 2 - 1;
        const int iw0 = ow * 2 - 1;
        const device half *x_n = x + n * H_in * W_in;

        float p[9];
        #pragma clang loop unroll(full)
        for (int kh = 0; kh < 3; ++kh) {
          const int ih = ih0 + kh;
          const bool h_ok = (ih >= 0 && ih < H_in);
          const device half *x_row = h_ok ? (x_n + ih * W_in) : x_n;
          #pragma clang loop unroll(full)
          for (int kw = 0; kw < 3; ++kw) {
            const int iw = iw0 + kw;
            p[kh * 3 + kw] =
                (h_ok && iw >= 0 && iw < W_in) ? float(x_row[iw]) : 0.0f;
          }
        }

        device half *out_pix = out + static_cast<int64_t>(pix) * Cout;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
          const int oc = oc_base + j * 32 + static_cast<int>(lane);
          if (oc < Cout) {
            const device half *w_oc = w + oc * 9;
            float acc = float(bias[oc]);
            #pragma clang loop unroll(full)
            for (int k = 0; k < 9; ++k) {
              acc = metal::fma(p[k], float(w_oc[k]), acc);
            }
            out_pix[oc] = half(omni_audio_gelu(acc));
          }
        }
      )",
      kAudioMmaHeader);
  return kernel;
}

// Fuses 3x3 stride-2 pad-1 FP16 Conv2d (Cin % 32 == 0) + Bias + GELU using
// half8x8 -> float8x8 MMA with compile-time unrolled 3x3 taps and exact BN=48
// tiling for Cout=480 (or BN=32 fallback).
const mx::fast::CustomKernelFunction &Conv2d3x3S2GeluKernel() {
  static const auto kernel = mx::fast::metal_kernel("omni_conv2d_3x3_s2_gelu",
                                                    {"x", "w", "bias"}, {"out"},
                                                    R"(
        constexpr int BM = 64;
        constexpr int WM = 2;
        constexpr int WN = 2;
        constexpr int BK = 32;
        constexpr int BK_PAD = 32 + 8;
        constexpr int TM = BM / (8 * WM);
        constexpr int TN = BN / (8 * WN);

        const int N = x_shape[0];
        const int H_in = x_shape[1];
        const int W_in = x_shape[2];
        const int Cin = x_shape[3];
        const int Cout = w_shape[0];
        const int H_out = (H_in + 1) / 2;
        const int W_out = (W_in + 1) / 2;
        const int hw_out = H_out * W_out;
        const int M = N * hw_out;

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const uint tid_idx = sg_id * 32 + sg_lane;

        const int y_row = static_cast<int>(threadgroup_position_in_grid.y) * BM;
        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_row >= M || y_col >= Cout) {
          return;
        }
        const int num_m = metal::min(BM, M - y_row);

        threadgroup half As[BM * BK_PAD];
        threadgroup half Bs[BN * BK_PAD];

        const short tm_off = 8 * (sg_id / WN);
        const short tn_off = 8 * (sg_id % WN);
        const short2 coord = omni_audio_mma_coord(sg_lane);
        const short sm = coord.y;
        const short sn = coord.x;

        float2 C[TM][TN];
        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            C[m][n] = float2(0.0f);
          }
        }

        const int row_t = static_cast<int>(tid_idx) / 4;
        const int col_t = (static_cast<int>(tid_idx) % 4) * 8;

        int pix_n[2];
        int pix_ih0[2];
        int pix_iw0[2];
        bool pix_in_m[2];
        #pragma clang loop unroll(full)
        for (int rp = 0; rp < 2; ++rp) {
          const int r = row_t + rp * 32;
          pix_in_m[rp] = (r < num_m);
          const int pix = y_row + r;
          const int n_idx = pix / hw_out;
          const int rem = pix - n_idx * hw_out;
          const int oh = rem / W_out;
          const int ow = rem - oh * W_out;
          pix_n[rp] = n_idx;
          pix_ih0[rp] = oh * 2 - 1;
          pix_iw0[rp] = ow * 2 - 1;
        }

        const int64_t in_n_stride = static_cast<int64_t>(H_in) * W_in * Cin;
        const int64_t in_h_stride = static_cast<int64_t>(W_in) * Cin;
        const int64_t w_oc_stride = static_cast<int64_t>(9) * Cin;

        for (int kh = 0; kh < 3; ++kh) {
          for (int kw = 0; kw < 3; ++kw) {
            const int tap = kh * 3 + kw;
            const device half *x_ptrs[2];
            bool x_ok[2];
            #pragma clang loop unroll(full)
            for (int rp = 0; rp < 2; ++rp) {
              const int ih = pix_ih0[rp] + kh;
              const int iw = pix_iw0[rp] + kw;
              x_ok[rp] =
                  pix_in_m[rp] && (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in);
              x_ptrs[rp] = x_ok[rp]
                  ? (x + pix_n[rp] * in_n_stride + ih * in_h_stride +
                     iw * Cin + col_t)
                  : x;
            }
            const int64_t w_tap_off = static_cast<int64_t>(tap) * Cin + col_t;

            for (int ci = 0; ci < Cin; ci += BK) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              #pragma clang loop unroll(full)
              for (int rp = 0; rp < 2; ++rp) {
                const int r = row_t + rp * 32;
                if (x_ok[rp]) {
                  *reinterpret_cast<threadgroup uint4 *>(
                      As + r * BK_PAD + col_t) =
                      *reinterpret_cast<const device uint4 *>(x_ptrs[rp] + ci);
                } else {
                  *reinterpret_cast<threadgroup uint4 *>(
                      As + r * BK_PAD + col_t) = uint4(0);
                }
              }
              *reinterpret_cast<threadgroup uint4 *>(
                  Bs + row_t * BK_PAD + col_t) =
                  *reinterpret_cast<const device uint4 *>(
                      w + (y_col + row_t) * w_oc_stride + w_tap_off + ci);
              if (BN == 48 && row_t < 16) {
                *reinterpret_cast<threadgroup uint4 *>(
                    Bs + (row_t + 32) * BK_PAD + col_t) =
                    *reinterpret_cast<const device uint4 *>(
                        w + (y_col + row_t + 32) * w_oc_stride + w_tap_off + ci);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);

              #pragma clang loop unroll(full)
              for (short kk = 0; kk < BK; kk += 8) {
                simdgroup_barrier(mem_flags::mem_none);
                half2 A_frag[TM];
                #pragma clang loop unroll(full)
                for (short m = 0; m < TM; ++m) {
                  const short r = tm_off + m * (8 * WM) + sm;
                  A_frag[m] = *reinterpret_cast<const threadgroup half2 *>(
                      As + r * BK_PAD + kk + sn);
                }
                simdgroup_barrier(mem_flags::mem_none);
                half2 B_frag[TN];
                #pragma clang loop unroll(full)
                for (short n = 0; n < TN; ++n) {
                  const short c0 = tn_off + n * (8 * WN) + sn;
                  const short rk = kk + sm;
                  B_frag[n] =
                      half2(Bs[c0 * BK_PAD + rk], Bs[(c0 + 1) * BK_PAD + rk]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (short m = 0; m < TM; ++m) {
                  #pragma clang loop unroll(full)
                  for (short n = 0; n < TN; ++n) {
                    const short ns = (m % 2) ? (TN - 1 - n) : n;
                    omni_audio_mma_f16_f32(
                        C[m][ns], A_frag[m], B_frag[ns], C[m][ns]);
                  }
                }
              }
            }
          }
        }

        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          const int r = y_row + tm_off + m * (8 * WM) + sm;
          if (r < M) {
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const int c = y_col + tn_off + n * (8 * WN) + sn;
              const half2 bv = *reinterpret_cast<const device half2 *>(bias + c);
              const float v0 = omni_audio_gelu(C[m][n].x + float(bv.x));
              const float v1 = omni_audio_gelu(C[m][n].y + float(bv.y));
              *reinterpret_cast<device half2 *>(
                  out + static_cast<int64_t>(r) * Cout + c) =
                  half2(half(v0), half(v1));
            }
          }
        }
      )",
                                                    kAudioMmaHeader);
  return kernel;
}

// Single-pass FP16 GEMM (x @ w^T + bias [+ res]) avoiding MLX's 2-pass split-K
// and FP32 staging buffer on medium token counts where 98+ tiles already fill
// an M-series GPU.
const mx::fast::CustomKernelFunction &Fp16GemmBiasOptResKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_audio_fp16_gemm_bias_opt_res", {"x", "w", "bias", "res"}, {"out"},
      R"(
        constexpr int BM = 32;
        constexpr int BN = 64;
        constexpr int BK = 32;
        constexpr int WM = 2;
        constexpr int WN = 2;
        constexpr int BK_PAD = BK + 8;
        constexpr int TM = BM / (8 * WM);
        constexpr int TN = BN / (8 * WN);

        const int K = x_shape[x_ndim - 1];
        int M = 1;
        for (uint d = 0; d + 1 < x_ndim; ++d) {
          M *= x_shape[d];
        }
        const int N = w_shape[0];

        threadgroup half As[BM * BK_PAD];
        threadgroup half Bs[BN * BK_PAD];

        const uint sg_id = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const uint tid_idx = sg_id * 32 + sg_lane;

        const int y_row = static_cast<int>(threadgroup_position_in_grid.y) * BM;
        const int y_col = static_cast<int>(threadgroup_position_in_grid.x) * BN;
        if (y_row >= M || y_col >= N) {
          return;
        }
        const int num_m = metal::min(BM, M - y_row);

        const short tm_off = 8 * (sg_id / WN);
        const short tn_off = 8 * (sg_id % WN);
        const short2 coord = omni_audio_mma_coord(sg_lane);
        const short sm = coord.y;
        const short sn = coord.x;

        float2 C[TM][TN];
        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          #pragma clang loop unroll(full)
          for (short n = 0; n < TN; ++n) {
            C[m][n] = float2(0.0f);
          }
        }

        const int row_t = tid_idx / 4;
        const int col_t = (tid_idx % 4) * 8;
        const bool a_valid = (row_t < num_m);

        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (a_valid) {
            *reinterpret_cast<threadgroup uint4 *>(As + row_t * BK_PAD + col_t) =
                *reinterpret_cast<const device uint4 *>(x + (y_row + row_t) * K + k + col_t);
          } else {
            *reinterpret_cast<threadgroup uint4 *>(As + row_t * BK_PAD + col_t) = uint4(0);
          }
          *reinterpret_cast<threadgroup uint4 *>(Bs + row_t * BK_PAD + col_t) =
              *reinterpret_cast<const device uint4 *>(w + (y_col + row_t) * K + k + col_t);
          *reinterpret_cast<threadgroup uint4 *>(Bs + (row_t + 32) * BK_PAD + col_t) =
              *reinterpret_cast<const device uint4 *>(w + (y_col + row_t + 32) * K + k + col_t);
          threadgroup_barrier(mem_flags::mem_threadgroup);

          #pragma clang loop unroll(full)
          for (short kk = 0; kk < BK; kk += 8) {
            simdgroup_barrier(mem_flags::mem_none);
            half2 A_frag[TM];
            #pragma clang loop unroll(full)
            for (short m = 0; m < TM; ++m) {
              const short r = tm_off + m * (8 * WM) + sm;
              A_frag[m] = *reinterpret_cast<const threadgroup half2 *>(
                  As + r * BK_PAD + kk + sn);
            }
            simdgroup_barrier(mem_flags::mem_none);
            half2 B_frag[TN];
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const short c0 = tn_off + n * (8 * WN) + sn;
              const short rk = kk + sm;
              B_frag[n] = half2(Bs[c0 * BK_PAD + rk], Bs[(c0 + 1) * BK_PAD + rk]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (short m = 0; m < TM; ++m) {
              #pragma clang loop unroll(full)
              for (short n = 0; n < TN; ++n) {
                const short ns = (m % 2) ? (TN - 1 - n) : n;
                omni_audio_mma_f16_f32(C[m][ns], A_frag[m], B_frag[ns], C[m][ns]);
              }
            }
          }
        }

        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m) {
          const int r = y_row + tm_off + m * (8 * WM) + sm;
          if (r < M) {
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; ++n) {
              const int c = y_col + tn_off + n * (8 * WN) + sn;
              const int idx = r * N + c;
              float v0 = C[m][n].x;
              float v1 = C[m][n].y;
              if (HAS_BIAS) {
                const half2 bv =
                    *reinterpret_cast<const device half2 *>(bias + c);
                v0 += float(bv.x);
                v1 += float(bv.y);
              }
              if (HAS_RES) {
                const half2 rv = *reinterpret_cast<const device half2 *>(res + idx);
                v0 += float(rv.x);
                v1 += float(rv.y);
              }
              if (APPLY_GELU) {
                v0 = omni_audio_gelu(v0);
                v1 = omni_audio_gelu(v1);
              }
              *reinterpret_cast<device half2 *>(out + idx) =
                  half2(half(v0), half(v1));
            }
          }
        }
      )",
      kAudioMmaHeader);
  return kernel;
}

bool CanUseFp16SinglePassGemm(const mx::array &x,
                              const omni_common::Checkpoint &checkpoint,
                              const std::string &prefix, int min_tokens,
                              bool splitk_only = true) {
  const bool valid_shape =
      (x.ndim() == 3 && x.shape(0) == 1) || (x.ndim() == 2);
  if (!UseAudioMetalKernels() || x.dtype() != mx::float16 || !valid_shape ||
      checkpoint.Has(prefix + ".scales") || !checkpoint.Has(prefix + ".bias")) {
    return false;
  } else {
    const int tokens = x.ndim() == 3 ? x.shape(1) : x.shape(0);
    const int in_cols = x.shape(-1);
    if (tokens < min_tokens || (in_cols % kAudioGemmTileK) != 0) {
      return false;
    } else {
      const mx::array &w = checkpoint.Weight(prefix + ".weight");
      const mx::array &b = checkpoint.Weight(prefix + ".bias");
      const int m_tiles_16 = (tokens + 15) / 16;
      const int n_tiles_16 = (w.shape(0) + 15) / 16;
      return w.dtype() == mx::float16 && b.dtype() == mx::float16 &&
             (w.shape(0) % kAudioGemmTileN) == 0 &&
             (!splitk_only || (m_tiles_16 * n_tiles_16) <= 1024);
    }
  }
}

// Compiled shapeless so bias add and GELU fuse into one Metal kernel while
// letting MLX donate the conv2d output buffer.
std::vector<mx::array> BiasGeluGraph(const std::vector<mx::array> &inputs) {
  const mx::array x = mx::add(inputs[0], inputs[1]);
  const mx::Dtype dtype = x.dtype();
  return {mx::divide(
      mx::multiply(
          x, mx::add(mx::array(1.0f, dtype),
                     mx::erf(mx::divide(
                         x, mx::array(static_cast<float>(M_SQRT2), dtype))))),
      mx::array(2.0f, dtype))};
}

const mx::fast::CustomKernelFunction &FusedAddLayerNormKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_fused_add_layer_norm",
      {"x", "residual", "weight", "bias", "params"}, {"sum_out", "norm_out"},
      R"(
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.y;
        uint base = row * D;
        float eps = params[0];

        float cached[4];
        float local_sum = 0.0f;
        uint count = 0;
        for (uint i = tid; i < D; i += 256) {
          float sum_val = float(x[base + i]) + float(residual[base + i]);
          sum_out[base + i] = T(sum_val);
          cached[count++] = sum_val;
          local_sum += sum_val;
        }

        threadgroup float shared[8];
        float simd_total = simd_sum(local_sum);
        if (thread_index_in_simdgroup == 0) {
          shared[simdgroup_index_in_threadgroup] = simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sum = tid < 8 ? shared[tid] : 0.0f;
        total_sum = simd_sum(total_sum);
        if (tid == 0) {
          shared[0] = total_sum / float(D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = shared[0];

        float local_var = 0.0f;
        for (uint j = 0; j < count; ++j) {
          float diff = cached[j] - mean;
          local_var += diff * diff;
        }
        float simd_var = simd_sum(local_var);
        if (thread_index_in_simdgroup == 0) {
          shared[simdgroup_index_in_threadgroup] = simd_var;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_var = tid < 8 ? shared[tid] : 0.0f;
        total_var = simd_sum(total_var);
        if (tid == 0) {
          shared[0] = metal::rsqrt(total_var / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = shared[0];

        uint j = 0;
        for (uint i = tid; i < D; i += 256) {
          float norm_val = (cached[j++] - mean) * inv_std;
          norm_out[base + i] = T(norm_val * float(weight[i]) + float(bias[i]));
        }
      )");
  return kernel;
}

mx::array ApplyBiasGelu(const mx::array &x, const mx::array &bias) {
  static const auto compiled = mx::compile(BiasGeluGraph, true);
  return compiled({x, bias})[0];
}

mx::array SinusoidalPositions(int length, int channels) {
  const double timescale_step = std::log(10000.0) / (channels / 2 - 1);
  const mx::array inverse_timescales =
      mx::exp(mx::multiply(mx::array(static_cast<float>(-timescale_step)),
                           mx::arange(channels / 2, mx::float32)));
  const mx::array scaled_time =
      mx::multiply(mx::expand_dims(mx::arange(length, mx::float32), 1),
                   mx::expand_dims(inverse_timescales, 0));
  return mx::concatenate({mx::sin(scaled_time), mx::cos(scaled_time)}, 1);
}

// Note (XXXXRT666): the audio tower runs in float16. Its bfloat16 weights
// would otherwise be promoted to the float32 log-mel's dtype, recast on every
// call, and keep the convolutions and GEMMs in float32.
omni_common::WeightMap HalfPrecisionAudioTower(omni_common::WeightMap weights) {
  for (auto &[name, weight] : weights) {
    if (name.starts_with("audio_tower.") &&
        mx::issubdtype(weight.dtype(), mx::floating)) {
      weight = mx::astype(weight, mx::float16);
    } else {
    }
  }
  return weights;
}

} // namespace

Qwen3ASR::Qwen3ASR(const std::filesystem::path &model_directory)
    : Qwen3ASR(omni_common::ReadJson(model_directory / "config.json"),
               model_directory) {}

Qwen3ASR::~Qwen3ASR() = default;

Qwen3ASR::Qwen3ASR(const nlohmann::json &config,
                   const std::filesystem::path &model_directory)
    : checkpoint_(HalfPrecisionAudioTower(
                      omni_common::LoadSafetensors(model_directory)),
                  config),
      decoder_(checkpoint_, "model",
               Qwen3DecoderConfig::FromJson(
                   config.at("thinker_config").at("text_config"))),
      layer_norm_params_(mx::array(&kLayerNormEps, {1}, mx::float32)),
      sinusoidal_positions_(mx::zeros({1, 1, 1}, mx::float16)) {
  const nlohmann::json &audio = config.at("thinker_config").at("audio_config");
  audio_ = {audio.at("num_mel_bins").get<int>(),
            audio.at("encoder_layers").get<int>(),
            audio.at("encoder_attention_heads").get<int>(),
            audio.at("d_model").get<int>(),
            audio.at("n_window").get<int>(),
            audio.at("n_window_infer").get<int>()};
  const int max_conv_frames = ConvOutputFrames(audio_.n_window * 2);
  sinusoidal_positions_ = mx::expand_dims(
      mx::astype(SinusoidalPositions(max_conv_frames, audio_.d_model),
                 mx::float16),
      0);
  mx::async_eval({layer_norm_params_, sinusoidal_positions_});

  if (AneAudioEncoderEnabled()) {
    ane_encoder_ =
        AneAudioEncoder::Create(audio_, checkpoint_, sinusoidal_positions_);
  } else {
  }

  fused_audio_qkv_.reserve(audio_.encoder_layers);
  constexpr int kAudioFuseEvalChunk = 6;
  std::vector<mx::array> pending_eval;
  pending_eval.reserve(kAudioFuseEvalChunk * 2);
  std::vector<std::string> pending_erase;
  pending_erase.reserve(kAudioFuseEvalChunk * 3);
  const auto flush_fused_audio = [&]() {
    if (pending_eval.empty()) {
      return;
    } else {
    }
    mx::eval(pending_eval);
    pending_eval.clear();
    for (const std::string &prefix : pending_erase) {
      checkpoint_.EraseLinear(prefix);
    }
    pending_erase.clear();
  };
  for (int layer = 0; layer < audio_.encoder_layers; ++layer) {
    const std::string base =
        "audio_tower.layers." + std::to_string(layer) + ".self_attn.";
    const std::string q_prefix = base + "q_proj";
    const std::string k_prefix = base + "k_proj";
    const std::string v_prefix = base + "v_proj";
    mx::array weight =
        mx::concatenate({checkpoint_.Weight(q_prefix + ".weight"),
                         checkpoint_.Weight(k_prefix + ".weight"),
                         checkpoint_.Weight(v_prefix + ".weight")},
                        0);
    mx::array bias = mx::concatenate({checkpoint_.Weight(q_prefix + ".bias"),
                                      checkpoint_.Weight(k_prefix + ".bias"),
                                      checkpoint_.Weight(v_prefix + ".bias")},
                                     0);
    pending_eval.push_back(weight);
    pending_eval.push_back(bias);
    pending_erase.push_back(q_prefix);
    pending_erase.push_back(k_prefix);
    pending_erase.push_back(v_prefix);
    fused_audio_qkv_.push_back({std::move(weight), std::move(bias)});
    if ((layer + 1) % kAudioFuseEvalChunk == 0) {
      flush_fused_audio();
    } else {
    }
  }
  flush_fused_audio();
}

mx::array Qwen3ASR::Conv2dGelu(const mx::array &x,
                               const std::string &prefix) const {
  const mx::array &w = checkpoint_.Weight(prefix + ".weight");
  const mx::array &b = checkpoint_.Weight(prefix + ".bias");
  if (UseAudioMetalKernels() && x.dtype() == mx::float16 &&
      w.dtype() == mx::float16 && b.dtype() == mx::float16 && x.ndim() == 4 &&
      w.ndim() == 4 && w.shape(1) == 3 && w.shape(2) == 3 &&
      w.shape(3) == x.shape(3)) {
    const int n_batch = x.shape(0);
    const int h_out = (x.shape(1) + 1) / 2;
    const int w_out = (x.shape(2) + 1) / 2;
    const int c_in = x.shape(3);
    const int c_out = w.shape(0);
    const int total_pixels = n_batch * h_out * w_out;
    if (c_in == 1 && (c_out % 16) == 0) {
      const int grid_x = ((c_out + 63) / 64) * 32;
      const int grid_y = ((total_pixels + 3) / 4) * 4;
      return Conv2dC1GeluKernel()({x, w, b}, {{n_batch, h_out, w_out, c_out}},
                                  {mx::float16}, {grid_x, grid_y, 1},
                                  {32, 4, 1}, {}, std::nullopt, false, {})[0];
    } else if ((c_in % 32) == 0 && ((c_out % 48) == 0 || (c_out % 32) == 0)) {
      const int bn = (c_out % 48) == 0 ? 48 : 32;
      const int grid_x = (c_out / bn) * 32;
      const int grid_y = ((total_pixels + 63) / 64) * 4;
      return Conv2d3x3S2GeluKernel()(
          {x, w, b}, {{n_batch, h_out, w_out, c_out}}, {mx::float16},
          {grid_x, grid_y, 1}, {32, 4, 1}, {{"BN", bn}}, std::nullopt, false,
          {})[0];
    } else {
    }
  } else {
  }
  const mx::array conv_out = mx::conv2d(x, w, {2, 2}, {1, 1});
  return ApplyBiasGelu(conv_out, b);
}

mx::array Qwen3ASR::AudioEncoderLayer(
    const mx::array &x, int layer,
    const std::vector<std::pair<int, int>> &window_bounds) const {
  const std::string prefix = "audio_tower.layers." + std::to_string(layer);
  const int token_count = x.shape(1);
  const int width = x.shape(2);
  const int head_count = audio_.encoder_attention_heads;
  const int head_dim = audio_.d_model / head_count;
  const float scale =
      static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5));

  const mx::array normed =
      checkpoint_.LayerNorm(x, prefix + ".self_attn_layer_norm", kLayerNormEps);
  const FusedAudioQkv &qkv_proj = fused_audio_qkv_[layer];
  const mx::array qkv =
      mx::addmm(qkv_proj.bias, normed, mx::transpose(qkv_proj.weight));
  const mx::array q_all = mx::slice(qkv, {0, 0, 0}, {1, token_count, width});
  const mx::array k_all =
      mx::slice(qkv, {0, 0, width}, {1, token_count, 2 * width});
  const mx::array v_all =
      mx::slice(qkv, {0, 0, 2 * width}, {1, token_count, 3 * width});

  const auto attend_contiguous = [&](int start, int window_count,
                                     int window_length) {
    const int stop = start + window_count * window_length;
    const auto to_heads = [&](const mx::array &tensor) {
      return mx::transpose(
          mx::reshape(mx::slice(tensor, {0, start, 0}, {1, stop, width}),
                      {window_count, window_length, head_count, head_dim}),
          {0, 2, 1, 3});
    };
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        to_heads(q_all), to_heads(k_all), to_heads(v_all), scale);
    return mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                       {1, window_count * window_length, width});
  };

  mx::array attended_flat = x;
  if (window_bounds.size() == 1) {
    attended_flat = attend_contiguous(0, 1, token_count);
  } else {
    // Group runs of equal-length contiguous windows (typically full windows
    // followed by at most one shorter tail window).
    std::vector<mx::array> parts;
    size_t idx = 0;
    while (idx < window_bounds.size()) {
      const int start = window_bounds[idx].first;
      const int length = window_bounds[idx].second - start;
      int run_count = 1;
      while (idx + run_count < window_bounds.size() &&
             window_bounds[idx + run_count].first ==
                 window_bounds[idx + run_count - 1].second &&
             window_bounds[idx + run_count].second -
                     window_bounds[idx + run_count].first ==
                 length) {
        ++run_count;
      }
      parts.push_back(attend_contiguous(start, run_count, length));
      idx += run_count;
    }
    attended_flat = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 1);
  }

  const std::string out_proj_prefix = prefix + ".self_attn.out_proj";
  mx::array projected_attn = attended_flat;
  if (CanUseFp16SinglePassGemm(attended_flat, checkpoint_, out_proj_prefix,
                               kAudioOutProjSinglePassMinTokens)) {
    const mx::array &out_w = checkpoint_.Weight(out_proj_prefix + ".weight");
    const mx::array &out_b = checkpoint_.Weight(out_proj_prefix + ".bias");
    const int out_cols = out_w.shape(0);
    const int grid_x = (out_cols / kAudioGemmTileN) * 32;
    const int grid_y =
        ((token_count + kAudioGemmTileM - 1) / kAudioGemmTileM) * 4;
    projected_attn = Fp16GemmBiasOptResKernel()(
        {attended_flat, out_w, out_b, attended_flat},
        {{1, token_count, out_cols}}, {mx::float16}, {grid_x, grid_y, 1},
        {32, 4, 1},
        {{"HAS_BIAS", true}, {"HAS_RES", false}, {"APPLY_GELU", false}},
        std::nullopt, false, {})[0];
  } else {
    projected_attn = checkpoint_.Linear(attended_flat, out_proj_prefix);
  }
  mx::array hidden = x;
  mx::array mlp_input = x;
  if (UseAudioMetalKernels() && x.dtype() == projected_attn.dtype() &&
      width <= kAudioLayerNormThreads * kAudioLayerNormMaxRegisterElements) {
    const std::vector<mx::array> fused_norm = FusedAddLayerNormKernel()(
        {x, projected_attn,
         checkpoint_.Weight(prefix + ".final_layer_norm.weight"),
         checkpoint_.Weight(prefix + ".final_layer_norm.bias"),
         layer_norm_params_},
        {x.shape(), x.shape()}, {x.dtype(), x.dtype()},
        {kAudioLayerNormThreads, token_count, 1},
        {kAudioLayerNormThreads, 1, 1}, {{"T", x.dtype()}, {"D", width}},
        std::nullopt, false, {});
    hidden = fused_norm[0];
    mlp_input = fused_norm[1];
  } else {
    hidden = mx::add(x, projected_attn);
    mlp_input = checkpoint_.LayerNorm(hidden, prefix + ".final_layer_norm",
                                      kLayerNormEps);
  }

  const std::string fc1_prefix = prefix + ".fc1";
  mx::array fc1_act = mlp_input;
  if (CanUseFp16SinglePassGemm(mlp_input, checkpoint_, fc1_prefix,
                               kAudioOutProjSinglePassMinTokens,
                               /*splitk_only=*/false)) {
    const mx::array &fc1_w = checkpoint_.Weight(fc1_prefix + ".weight");
    const mx::array &fc1_b = checkpoint_.Weight(fc1_prefix + ".bias");
    const int out_cols = fc1_w.shape(0);
    const int grid_x = (out_cols / kAudioGemmTileN) * 32;
    const int grid_y =
        ((token_count + kAudioGemmTileM - 1) / kAudioGemmTileM) * 4;
    fc1_act = Fp16GemmBiasOptResKernel()(
        {mlp_input, fc1_w, fc1_b, mlp_input}, {{1, token_count, out_cols}},
        {mx::float16}, {grid_x, grid_y, 1}, {32, 4, 1},
        {{"HAS_BIAS", true}, {"HAS_RES", false}, {"APPLY_GELU", true}},
        std::nullopt, false, {})[0];
  } else {
    fc1_act = omni_common::Gelu(checkpoint_.Linear(mlp_input, fc1_prefix));
  }
  const std::string fc2_prefix = prefix + ".fc2";
  if (CanUseFp16SinglePassGemm(fc1_act, checkpoint_, fc2_prefix,
                               kAudioFc2SinglePassMinTokens) &&
      hidden.dtype() == mx::float16) {
    const mx::array &fc2_w = checkpoint_.Weight(fc2_prefix + ".weight");
    const mx::array &fc2_b = checkpoint_.Weight(fc2_prefix + ".bias");
    const int out_cols = fc2_w.shape(0);
    const int grid_x = (out_cols / kAudioGemmTileN) * 32;
    const int grid_y =
        ((token_count + kAudioGemmTileM - 1) / kAudioGemmTileM) * 4;
    return Fp16GemmBiasOptResKernel()(
        {fc1_act, fc2_w, fc2_b, hidden}, {{1, token_count, out_cols}},
        {mx::float16}, {grid_x, grid_y, 1}, {32, 4, 1},
        {{"HAS_BIAS", true}, {"HAS_RES", true}, {"APPLY_GELU", false}},
        std::nullopt, false, {})[0];
  } else {
    return mx::add(hidden, checkpoint_.Linear(fc1_act, fc2_prefix));
  }
}

mx::array Qwen3ASR::EncodeAudio(const mx::array &mel, AudioLayout layout,
                                bool has_earlier_chunks) const {
  if (ane_encoder_ != nullptr) {
    if (std::optional<mx::array> ane_encoded =
            ane_encoder_->Encode(mel, layout, has_earlier_chunks);
        ane_encoded.has_value()) {
      return *ane_encoded;
    } else {
    }
  } else {
  }
  const int chunk_frame_count = audio_.n_window * 2;
  const int frame_count = mel.shape(-1);
  const int mel_bins = mel.shape(0);
  const mx::array half_mel = mx::astype(mel, mx::float16);
  std::vector<int> chunk_starts;
  std::vector<int> chunk_lengths;
  for (int start = 0; start < frame_count; start += chunk_frame_count) {
    chunk_starts.push_back(start);
    chunk_lengths.push_back(std::min(chunk_frame_count, frame_count - start));
  }
  const int longest_chunk =
      has_earlier_chunks
          ? chunk_frame_count
          : *std::max_element(chunk_lengths.begin(), chunk_lengths.end());
  const int chunk_count = static_cast<int>(chunk_starts.size());
  // The convolutions take one block of chunks at a time, so a long clip holds
  // two blocks' activations at most: each block but the last starts on the GPU
  // once built, after which the block before it is waited for. conv_out takes
  // every chunk at once, since splitting its matmul changes the GEMM kernel and
  // with it the output bits.
  std::vector<mx::array> conv_blocks;
  for (int block_start = 0; block_start < chunk_count;
       block_start += kConvolutionBlockChunks) {
    const int block_end =
        std::min(block_start + kConvolutionBlockChunks, chunk_count);
    std::vector<mx::array> padded_chunks;
    for (int i = block_start; i < block_end; ++i) {
      const mx::array chunk =
          mx::slice(half_mel, {0, chunk_starts[i]},
                    {mel_bins, chunk_starts[i] + chunk_lengths[i]});
      padded_chunks.push_back(
          mx::pad(chunk, {{0, 0}, {0, longest_chunk - chunk_lengths[i]}}));
    }
    mx::array x = mx::expand_dims(mx::stack(padded_chunks), -1);
    x = Conv2dGelu(x, "audio_tower.conv2d1");
    x = Conv2dGelu(x, "audio_tower.conv2d2");
    x = Conv2dGelu(x, "audio_tower.conv2d3");
    const int block_chunk_count = x.shape(0);
    const int frequency_bins = x.shape(1);
    const int conv_frames = x.shape(2);
    const int channels = x.shape(3);
    conv_blocks.push_back(mx::reshape(
        mx::transpose(x, {0, 2, 3, 1}),
        {block_chunk_count, conv_frames, channels * frequency_bins}));
    if (block_end < chunk_count) {
      mx::async_eval(conv_blocks.back());
      if (conv_blocks.size() > 1) {
        mx::eval(conv_blocks[conv_blocks.size() - 2]);
      } else {
      }
    } else {
    }
  }
  const mx::array conv_in = conv_blocks.size() == 1
                                ? conv_blocks[0]
                                : mx::concatenate(conv_blocks, 0);
  mx::array x = conv_in;
  if (UseAudioMetalKernels() && conv_in.dtype() == mx::float16 &&
      conv_in.ndim() == 3 && !checkpoint_.Has("audio_tower.conv_out.scales") &&
      !checkpoint_.Has("audio_tower.conv_out.bias") &&
      (conv_in.shape(2) % kAudioGemmTileK) == 0) {
    const mx::array &co_w = checkpoint_.Weight("audio_tower.conv_out.weight");
    const int total_rows = conv_in.shape(0) * conv_in.shape(1);
    const int out_cols = co_w.shape(0);
    if (co_w.dtype() == mx::float16 && total_rows >= 32 &&
        (out_cols % kAudioGemmTileN) == 0) {
      const int grid_x = (out_cols / kAudioGemmTileN) * 32;
      const int grid_y =
          ((total_rows + kAudioGemmTileM - 1) / kAudioGemmTileM) * 4;
      x = Fp16GemmBiasOptResKernel()(
          {conv_in, co_w, conv_in, conv_in},
          {{conv_in.shape(0), conv_in.shape(1), out_cols}}, {mx::float16},
          {grid_x, grid_y, 1}, {32, 4, 1},
          {{"HAS_BIAS", false}, {"HAS_RES", false}, {"APPLY_GELU", false}},
          std::nullopt, false, {})[0];
    } else {
      x = checkpoint_.Linear(conv_in, "audio_tower.conv_out");
    }
  } else {
    x = checkpoint_.Linear(conv_in, "audio_tower.conv_out");
  }
  const int conv_frames = x.shape(1);
  const mx::array pos_emb =
      conv_frames <= sinusoidal_positions_.shape(1)
          ? mx::slice(sinusoidal_positions_, {0, 0, 0},
                      {1, conv_frames, audio_.d_model})
          : mx::expand_dims(
                mx::astype(SinusoidalPositions(conv_frames, audio_.d_model),
                           x.dtype()),
                0);
  x = mx::add(x, pos_emb);

  std::vector<int> credited_lengths;
  for (const int length : chunk_lengths) {
    credited_lengths.push_back(layout == AudioLayout::kReference
                                   ? ConvOutputFrames(length)
                                   : SwiftTokenCount(length));
  }
  // Note (Jiaxin Deng): the Swift port credits each chunk by its own length
  // formula and keeps that many rows of the padded conv output.
  std::vector<mx::array> kept_rows;
  for (int i = 0; i < chunk_count; ++i) {
    const int kept = std::min(credited_lengths[i], conv_frames);
    kept_rows.push_back(
        mx::reshape(mx::slice(x, {i, 0, 0}, {i + 1, kept, x.shape(2)}),
                    {kept, x.shape(2)}));
  }
  mx::array hidden_states = mx::concatenate(kept_rows, 0);

  // Note (Jiaxin Deng): attention stays within windows of chunks, equal-length
  // windows batched together, as in the Swift encoder.
  const int chunks_per_window =
      std::max(1, audio_.n_window_infer / chunk_frame_count);
  std::vector<int> window_lengths;
  for (int start = 0; start < chunk_count; start += chunks_per_window) {
    int total = 0;
    for (int i = start; i < std::min(start + chunks_per_window, chunk_count);
         ++i) {
      total += credited_lengths[i];
    }
    window_lengths.push_back(total);
  }
  const int token_count = hidden_states.shape(0);
  std::vector<std::pair<int, int>> window_bounds;
  int window_start = 0;
  for (const int window_length : window_lengths) {
    const int window_end = std::min(window_start + window_length, token_count);
    if (window_end > window_start) {
      window_bounds.emplace_back(window_start, window_end);
    } else {
    }
    window_start = window_end;
  }
  if (window_start < token_count) {
    window_bounds.emplace_back(window_start, token_count);
  } else {
  }
  const int width = hidden_states.shape(1);
  mx::array encoded = mx::reshape(hidden_states, {1, token_count, width});
  for (int layer = 0; layer < audio_.encoder_layers; ++layer) {
    encoded = AudioEncoderLayer(encoded, layer, window_bounds);
  }
  hidden_states =
      checkpoint_.LayerNorm(mx::reshape(encoded, {token_count, width}),
                            "audio_tower.ln_post", kLayerNormEps);
  mx::array proj1_act = hidden_states;
  if (CanUseFp16SinglePassGemm(hidden_states, checkpoint_, "audio_tower.proj1",
                               kAudioOutProjSinglePassMinTokens,
                               /*splitk_only=*/false)) {
    const mx::array &p1_w = checkpoint_.Weight("audio_tower.proj1.weight");
    const mx::array &p1_b = checkpoint_.Weight("audio_tower.proj1.bias");
    const int out_cols = p1_w.shape(0);
    const int grid_x = (out_cols / kAudioGemmTileN) * 32;
    const int grid_y =
        ((token_count + kAudioGemmTileM - 1) / kAudioGemmTileM) * 4;
    proj1_act = Fp16GemmBiasOptResKernel()(
        {hidden_states, p1_w, p1_b, hidden_states}, {{token_count, out_cols}},
        {mx::float16}, {grid_x, grid_y, 1}, {32, 4, 1},
        {{"HAS_BIAS", true}, {"HAS_RES", false}, {"APPLY_GELU", true}},
        std::nullopt, false, {})[0];
  } else {
    proj1_act = omni_common::Gelu(
        checkpoint_.Linear(hidden_states, "audio_tower.proj1"));
  }
  if (CanUseFp16SinglePassGemm(proj1_act, checkpoint_, "audio_tower.proj2",
                               kAudioOutProjSinglePassMinTokens,
                               /*splitk_only=*/false)) {
    const mx::array &p2_w = checkpoint_.Weight("audio_tower.proj2.weight");
    const mx::array &p2_b = checkpoint_.Weight("audio_tower.proj2.bias");
    const int out_cols = p2_w.shape(0);
    const int grid_x = (out_cols / kAudioGemmTileN) * 32;
    const int grid_y =
        ((token_count + kAudioGemmTileM - 1) / kAudioGemmTileM) * 4;
    return Fp16GemmBiasOptResKernel()(
        {proj1_act, p2_w, p2_b, proj1_act}, {{token_count, out_cols}},
        {mx::float16}, {grid_x, grid_y, 1}, {32, 4, 1},
        {{"HAS_BIAS", true}, {"HAS_RES", false}, {"APPLY_GELU", false}},
        std::nullopt, false, {})[0];
  } else {
    return checkpoint_.Linear(proj1_act, "audio_tower.proj2");
  }
}

mx::array Qwen3ASR::EmbedTokens(const mx::array &ids) const {
  return decoder_.EmbedTokens(ids);
}

mx::array Qwen3ASR::Decode(const mx::array &embeddings,
                           std::vector<KVCache> &caches) const {
  return decoder_.LastLogits(decoder_.Forward(
      embeddings, caches, {}, nullptr, nullptr, /*output_tail_tokens=*/1));
}

std::vector<KVCache> Qwen3ASR::NewCaches() const {
  return decoder_.NewCaches();
}

int Qwen3ASR::WindowFrameCount() const {
  const int chunk_frame_count = audio_.n_window * 2;
  return std::max(1, audio_.n_window_infer / chunk_frame_count) *
         chunk_frame_count;
}

std::optional<AneEncodedBuffer> Qwen3ASR::EncodeAudioAneBuffer(
    const float *mel_data, int mel_bins, int frame_count, int frame_stride,
    int start_frame, AudioLayout layout, bool has_earlier_chunks) const {
  if (ane_encoder_ == nullptr) {
    return std::nullopt;
  } else {
    return ane_encoder_->EncodeFloat32Buffer(mel_data, mel_bins, frame_count,
                                             frame_stride, start_frame, layout,
                                             has_earlier_chunks);
  }
}

} // namespace qwen3_asr
