// SPDX-License-Identifier: Apache-2.0
#include "common/dflash_draft.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/draft_backoff.h"
#include "common/generation.h"
#include "common/kv_cache.h"

namespace omni_common {

namespace mx = mlx::core;

struct LoadedDraft {
  nlohmann::json config;
  omni_common::WeightMap weights;
};

namespace {

constexpr int kQuantizationGroupSize = 64;
// note (ZaneZhang-67): warm one useful plain token, then time four pipelined
// steps.
constexpr int kPlainProbeTokenCount = 5;
// Note (XXXXRT666): the prompt's pass checks this many guesses and, as every
// row after a mismatch is wasted, no more than fill its last tile of
// kProductTileRows rows (MLX's matrix products take rows a tile at a time, so
// the rest of the tile costs little); later guesses are proposed this many
// at a time, which with the anchor fills the 16 rows MLX's few-row products
// take (17 rows take about 1.7x as long on an M4). They are proposed once
// the last two committed tokens occur within this many positions of where
// the guesses were expected to continue; until then the draft proposes.
constexpr int kPromptGuessTokens = 32;
constexpr int kProductTileRows = 32;
constexpr int kGuessRoundTokens = 15;
constexpr int kGuessRealignTokens = 16;

const char *kDraftMmaHeader = R"(
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

inline constexpr short2 omni_draft_mma_coord(ushort simd_lane_id) {
  const short qid = simd_lane_id / 4;
  const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
  const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
  return short2{fn, fm};
}

inline void omni_draft_mma_f32(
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

inline void omni_draft_mma_t_f32(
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

inline void omni_draft_mma_t_f32(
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

// Fuses 8-bit (gs=64) Draft LM head MMA projection with per-row block argmax
// for 2 <= M <= 16, eliding [M, draft_vocab] logits materialization.
const mx::fast::CustomKernelFunction &DraftLmHeadArgmax8BitStage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_draft_lm_head_argmax_mma_8bit_s1", {"x", "w", "scales", "biases"},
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
        const short2 coord = omni_draft_mma_coord(sg_lane);
        const short fn = coord.x;
        const short fm = coord.y;

        const int row_bytes = K;
        const int row_scales = K / GS;
        const int blk = static_cast<int>(threadgroup_position_in_grid.x);
        const int y_col = blk * BN;
        if (y_col >= N) {
          return;
        }

        const int valid_fm_row0 = metal::min(y_col + fm, N - 1);
        const device uint8_t *wl = reinterpret_cast<const device uint8_t *>(w) +
            valid_fm_row0 * static_cast<int64_t>(row_bytes) + 16 * fn;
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
            const int col_t = y_col + 8 * t + fm;
            const int row_delta = (col_t < N) ? (col_t - valid_fm_row0) : 0;
            const device uint4 *wp = reinterpret_cast<const device uint4 *>(
                wl + row_delta * static_cast<int64_t>(row_bytes) + k);
            const uint4 w0 = wp[0];
            const uint4 w1 = wp[1];
            const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const int64_t si =
                row_delta * static_cast<int64_t>(row_scales) + (k / GS);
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
                  omni_draft_mma_f32(C[t][mt], a_frag, b_all[g][i][mt],
                                     C[t][mt]);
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
                  const float v =
                      static_cast<float>(static_cast<T>(C[t][mt][j]));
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
      kDraftMmaHeader);
  return kernel;
}

// Fuses 4-bit (gs=64) Draft LM head MMA projection with per-row block argmax
// for 2 <= M <= 16, eliding [M, draft_vocab] logits materialization.
const mx::fast::CustomKernelFunction &DraftLmHeadArgmax4BitStage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_draft_lm_head_argmax_mma_4bit_s1", {"x", "w", "scales", "biases"},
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
        const short2 coord = omni_draft_mma_coord(sg_lane);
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
            const int col_t = y_col + 8 * t + fm;
            const int row_delta = (col_t < N) ? (col_t - valid_fm_row0) : 0;
            const uint4 wv = *reinterpret_cast<const device uint4 *>(
                wl + row_delta * static_cast<int64_t>(row_bytes) + (k / 2));
            const int64_t si =
                row_delta * static_cast<int64_t>(row_scales) + (k / GS);
            const float sc = static_cast<float>(sl[si]);
            const float bs = static_cast<float>(bl[si]);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
              const uint lo = (g < 2) ? wv.x : wv.y;
              const uint hi = (g < 2) ? wv.z : wv.w;
              const uint q = ((g & 1) == 0) ? ((lo & 0xffffu) | (hi << 16))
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
                  omni_draft_mma_f32(C[t][mt], a_frag, b_all[g][i][mt],
                                     C[t][mt]);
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
                  const float v =
                      static_cast<float>(static_cast<T>(C[t][mt][j]));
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
      kDraftMmaHeader);
  return kernel;
}

// Zero-Ws 4-bit (gs=64) QMM Draft LM head + in-register block argmax for
// M >= 17, eliding [M, draft_vocab] logits materialization on batch DFlash.
const mx::fast::CustomKernelFunction &DraftLmHeadArgmaxQmm4Stage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_draft_lm_head_argmax_qmm4_s1", {"x", "w", "scales", "biases"},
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
        const short2 coord = omni_draft_mma_coord(sg_lane);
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
                omni_draft_mma_t_f32(C[n][m], A_frag, B_frag[m], C[n][m]);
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
      kDraftMmaHeader);
  return kernel;
}

const mx::fast::CustomKernelFunction &DraftArgmaxD2tStage2Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_draft_argmax_d2t_s2", {"block_vals", "block_idxs", "d2t"},
      {"target_ids"},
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
            target_ids[row] = static_cast<int32_t>(best_i) +
                              static_cast<int32_t>(d2t[best_i]);
          }
        }
      )");
  return kernel;
}

// The position in guessed_ids after the last two committed tokens, when they
// occur within kGuessRealignTokens of cursor (the nearest such place).
std::optional<int> RealignGuesses(const std::vector<int> &guessed_ids,
                                  const std::vector<int> &committed_ids,
                                  int cursor) {
  const int guessed_count = static_cast<int>(guessed_ids.size());
  const size_t n = committed_ids.size();
  if (n < 2 || guessed_count < 2) {
    return std::nullopt;
  } else {
  }
  const int last = committed_ids[n - 1];
  const int before_last = committed_ids[n - 2];
  std::optional<int> best;
  for (int end = std::max(2, cursor - kGuessRealignTokens);
       end <= std::min(guessed_count, cursor + kGuessRealignTokens); ++end) {
    if (guessed_ids[end - 2] == before_last && guessed_ids[end - 1] == last &&
        (!best.has_value() ||
         std::abs(end - cursor) < std::abs(*best - cursor))) {
      best = end;
    } else {
    }
  }
  return best;
}

std::string ShapeText(const mx::Shape &shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  }
  return text + "]";
}

// The draft's config and weights once they are known to fit the target, whose
// hidden states it reads and whose tokens it embeds and predicts.
LoadedDraft CheckedDraft(const std::filesystem::path &directory,
                         const Qwen3DecoderConfig &target) {
  const std::string draft = "the draft at " + directory.string();
  nlohmann::json config = omni_common::ReadJson(directory / "config.json");
  const int hidden_size =
      config.at("transformer_layer_config").at("hidden_size").get<int>();
  const int mask_token_id = config.at("mask_token_id").get<int>();
  const int block_size = config.at("block_size").get<int>();
  const int draft_vocab_size = config.at("draft_vocab_size").get<int>();
  const std::vector<int> aux_layers =
      config.at("aux_hidden_state_layer_ids").get<std::vector<int>>();
  if (hidden_size != target.hidden_size) {
    throw std::runtime_error(
        draft + " has hidden size " + std::to_string(hidden_size) +
        ", the target's is " + std::to_string(target.hidden_size));
  } else if (mask_token_id >= target.vocab_size) {
    throw std::runtime_error(draft + " masks with token " +
                             std::to_string(mask_token_id) +
                             ", past the target's vocabulary of " +
                             std::to_string(target.vocab_size));
  } else if (config.at("sample_from_anchor").get<bool>()) {
    throw std::runtime_error(draft + " samples from the anchor");
  } else if (config.at("sliding_window_non_causal").get<bool>()) {
    throw std::runtime_error(
        draft + " was trained with a bidirectional block; blocks are decoded "
                "causally");
  } else if (block_size < 2) {
    throw std::runtime_error(draft + " has block size " +
                             std::to_string(block_size) +
                             ", the anchor needs a proposal after it");
  } else if (aux_layers.empty()) {
    throw std::runtime_error(draft + " reads no target layer");
  } else if (std::adjacent_find(aux_layers.begin(), aux_layers.end(),
                                std::greater_equal<int>()) !=
             aux_layers.end()) {
    // note (wilsonzheng0327): the target captures hidden states in layer
    // order, which is the order fc was trained on.
    throw std::runtime_error(draft + " lists its target layers out of order");
  } else {
  }
  for (const int layer : aux_layers) {
    if (layer < 0 || layer >= target.num_hidden_layers) {
      throw std::runtime_error(draft + " reads target layer " +
                               std::to_string(layer) + " of " +
                               std::to_string(target.num_hidden_layers));
    } else {
    }
  }
  omni_common::WeightMap weights = omni_common::LoadSafetensors(directory);
  const auto expect_shape = [&](const std::string &name,
                                const mx::Shape &expected) {
    const auto found = weights.find(name);
    if (found == weights.end()) {
      throw std::runtime_error(draft + " lacks " + name);
    } else if (found->second.shape() != expected) {
      throw std::runtime_error(draft + " stores " + name + " as " +
                               ShapeText(found->second.shape()) +
                               ", the target needs " + ShapeText(expected));
    } else {
    }
  };
  expect_shape("fc.weight", {hidden_size, static_cast<int>(aux_layers.size()) *
                                              hidden_size});
  expect_shape("lm_head.weight", {draft_vocab_size, hidden_size});
  expect_shape("d2t", {draft_vocab_size});
  const mx::array target_ids = mx::astype(
      mx::add(weights.at("d2t"), mx::arange(draft_vocab_size)), mx::int32);
  mx::eval(target_ids);
  const auto [lowest, highest] =
      std::minmax_element(target_ids.data<int32_t>(),
                          target_ids.data<int32_t>() + target_ids.size());
  if (*lowest < 0 || *highest >= target.vocab_size) {
    throw std::runtime_error(draft + " maps its vocabulary to target tokens " +
                             std::to_string(*lowest) + " to " +
                             std::to_string(*highest) +
                             ", outside the target's vocabulary of " +
                             std::to_string(target.vocab_size));
  } else {
  }
  return {std::move(config), std::move(weights)};
}

struct VerifiedBlock {
  int accepted_count = 0;
  // The target's token after the last accepted proposal, the next anchor.
  int next_id = 0;
  bool finished = false;
};

// note (wilsonzheng0327): prediction i follows block token i, so proposal i
// is accepted while every earlier one was and it matches prediction i; the
// prediction after the last accepted token is committed as well.
VerifiedBlock AcceptVerified(const int32_t *proposed, const uint32_t *predicted,
                             int verify_count,
                             const std::function<bool(int)> &commit) {
  VerifiedBlock block;
  while (!block.finished && block.accepted_count < verify_count - 1 &&
         proposed[block.accepted_count] ==
             static_cast<int>(predicted[block.accepted_count])) {
    block.finished = commit(proposed[block.accepted_count]);
    ++block.accepted_count;
  }
  block.next_id = static_cast<int>(predicted[block.accepted_count]);
  if (!block.finished) {
    block.finished = commit(block.next_id);
  } else {
  }
  return block;
}

// note (wilsonzheng0327): both caches hold the prompt and every committed
// token but the last; a miscounted trim need not show in the outputs.
void CheckAlignment(const std::vector<KVCache> &caches,
                    const std::vector<KVCache> &draft_caches,
                    int expected_offset) {
  if (caches[0].offset() != expected_offset ||
      draft_caches[0].offset() != expected_offset) {
    throw std::runtime_error("DFlash caches out of step: the target's at " +
                             std::to_string(caches[0].offset()) +
                             ", the draft's at " +
                             std::to_string(draft_caches[0].offset()) +
                             ", expected " + std::to_string(expected_offset));
  } else {
  }
}

} // namespace

std::map<std::string, std::function<void(const std::string &)>>
DraftOptions::Flags() {
  return {
      {"--draft-model-path",
       [this](const std::string &value) { directory = value; }},
      {"--draft-bits",
       [this](const std::string &value) {
         quantization_bits = std::stoi(value);
       }},
      {"--draft-block-size",
       [this](const std::string &value) { block_size = std::stoi(value); }},
      {"--draft-policy",
       [this](const std::string &value) { policy = ParseDraftPolicy(value); }},
  };
}

void DraftOptions::Check() const {
  if (quantization_bits != 0 && quantization_bits != 4 &&
      quantization_bits != 6 && quantization_bits != 8) {
    throw std::invalid_argument("--draft-bits must be 4, 6 or 8");
  } else if (quantization_bits != 0 && directory.empty()) {
    throw std::invalid_argument("--draft-bits needs --draft-model-path");
  } else if (block_size != 0 && (block_size < 2 || block_size > 16)) {
    throw std::invalid_argument("--draft-block-size must be between 2 and 16");
  } else if (block_size != 0 && directory.empty()) {
    throw std::invalid_argument("--draft-block-size needs --draft-model-path");
  } else {
  }
}

DFlashDraft::DFlashDraft(const DraftOptions &options,
                         const Qwen3DecoderConfig &target)
    : DFlashDraft(CheckedDraft(options.directory, target),
                  options.quantization_bits, options.block_size,
                  options.policy) {}

DFlashDraft::DFlashDraft(LoadedDraft draft, int quantization_bits,
                         int block_size_override, DraftPolicy policy)
    : checkpoint_(omni_common::QuantizedCheckpoint(
          std::move(draft.weights), nlohmann::json::object(),
          kQuantizationGroupSize,
          [quantization_bits](const std::string &) {
            return quantization_bits;
          })),
      decoder_(checkpoint_, "",
               Qwen3DecoderConfig::FromJson(
                   draft.config.at("transformer_layer_config"))),
      aux_layers_(draft.config.at("aux_hidden_state_layer_ids")
                      .get<std::vector<int>>()),
      block_size_(block_size_override > 0
                      ? block_size_override
                      : draft.config.at("block_size").get<int>()),
      mask_token_id_(draft.config.at("mask_token_id").get<int>()),
      policy_(policy) {}

// note (wilsonzheng0327): the draft's trained sliding window is not enforced:
// on a 194 s recording a 1.7B draft trained with a 2,048 window accepts 3.8
// tokens a round with the whole context and 3.2 with the window, and the
// transcript is the target's either way.
void DFlashDraft::AppendContext(const std::vector<mx::array> &aux_hidden_states,
                                int token_count,
                                std::vector<KVCache> &caches) const {
  AppendContext(aux_hidden_states, {0}, {token_count}, {&caches});
}

void DFlashDraft::AppendContext(
    const std::vector<mx::array> &aux_hidden_states,
    const std::vector<int> &row_starts, const std::vector<int> &token_counts,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  std::vector<mx::array> committed;
  for (const mx::array &hidden_states : aux_hidden_states) {
    std::vector<mx::array> rows;
    for (size_t row = 0; row < row_starts.size(); ++row) {
      rows.push_back(mx::slice(
          hidden_states, {0, row_starts[row], 0},
          {1, row_starts[row] + token_counts[row], hidden_states.shape(2)}));
    }
    committed.push_back(mx::concatenate(rows, 1));
  }
  const mx::array context = checkpoint_.RmsNorm(
      checkpoint_.Linear(mx::concatenate(committed, -1), "fc"), "hidden_norm",
      decoder_.config().rms_norm_eps);
  decoder_.AppendKeysValuesRows(context, token_counts, row_caches);
}

mx::array DFlashDraft::ProposeBlocks(
    const Qwen3Decoder &target, const std::vector<int> &anchor_ids,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  const int row_count = static_cast<int>(anchor_ids.size());
  std::vector<int> block_ids;
  for (const int anchor_id : anchor_ids) {
    block_ids.push_back(anchor_id);
    block_ids.insert(block_ids.end(), block_size_ - 1, mask_token_id_);
  }
  // note (wilsonzheng0327): the block attends causally, as the pinned drafts
  // were trained (sliding_window_non_causal is false, checked at load). A
  // bidirectional block, as in the DFlash reference, lowers the acceptance on
  // the 392-clip corpus: 4.86 to 4.42 a round on the 0.6B draft and 5.50 to
  // 4.95 on the 1.7B (measured by Jiaxin Deng), with the same transcripts.
  const mx::array hidden = decoder_.ForwardRows(
      target.EmbedTokens(
          mx::array(block_ids.data(), {1, row_count * block_size_}, mx::int32)),
      std::vector<int>(row_count, block_size_), row_caches);
  // note (wilsonzheng0327): only context keys and values stay in the draft
  // caches; the block's own are dropped once it has been proposed.
  for (std::vector<KVCache> *caches : row_caches) {
    for (KVCache &cache : *caches) {
      cache.Trim(block_size_);
    }
  }
  const mx::array blocks =
      mx::reshape(hidden, {row_count, block_size_, hidden.shape(2)});
  const mx::array normed =
      checkpoint_.RmsNorm(mx::slice(blocks, {0, 1, 0}, blocks.shape()), "norm",
                          decoder_.config().rms_norm_eps);
  const int proposal_rows = row_count * (block_size_ - 1);
  const mx::array &d2t = checkpoint_.Weight("d2t");
  const QuantizationConfig lm_quant = checkpoint_.Quantization("lm_head");
  if (mx::default_device().type == mx::Device::DeviceType::gpu &&
      proposal_rows >= 2 && proposal_rows <= 16 &&
      (normed.dtype() == mx::bfloat16 || normed.dtype() == mx::float16) &&
      (normed.shape(-1) % 128) == 0 && checkpoint_.Has("lm_head.scales") &&
      checkpoint_.Has("lm_head.biases") && !checkpoint_.Has("lm_head.bias") &&
      (lm_quant.bits == 8 || lm_quant.bits == 4) && lm_quant.group_size == 64 &&
      lm_quant.mode == "affine" && d2t.ndim() == 1 &&
      (d2t.dtype() == mx::int32 || d2t.dtype() == mx::int64)) {
    constexpr int kBn = 32;
    const mx::array &lm_w = checkpoint_.Weight("lm_head.weight");
    const int vocab_size = lm_w.shape(0);
    const int num_blocks = (vocab_size + kBn - 1) / kBn;
    const int tm = proposal_rows > 8 ? 2 : 1;
    const auto &stage1_kernel = lm_quant.bits == 8
                                    ? DraftLmHeadArgmax8BitStage1Kernel()
                                    : DraftLmHeadArgmax4BitStage1Kernel();
    const std::vector<mx::array> stage1 = stage1_kernel(
        {normed, lm_w, checkpoint_.Weight("lm_head.scales"),
         checkpoint_.Weight("lm_head.biases")},
        {{proposal_rows, num_blocks}, {proposal_rows, num_blocks}},
        {mx::float32, mx::uint32}, {num_blocks * 32, 4, 1}, {32, 4, 1},
        {{"T", normed.dtype()}, {"BN", kBn}, {"TM", tm}}, std::nullopt, false,
        {});
    return DraftArgmaxD2tStage2Kernel()(
        {stage1[0], stage1[1], d2t}, {{row_count, block_size_ - 1}},
        {mx::int32}, {256, proposal_rows, 1}, {256, 1, 1}, {}, std::nullopt,
        false, {})[0];
  } else if (mx::default_device().type == mx::Device::DeviceType::gpu &&
             proposal_rows >= 17 &&
             (normed.dtype() == mx::bfloat16 ||
              normed.dtype() == mx::float16) &&
             (normed.shape(-1) % 64) == 0 &&
             checkpoint_.Has("lm_head.scales") &&
             checkpoint_.Has("lm_head.biases") &&
             !checkpoint_.Has("lm_head.bias") && lm_quant.bits == 4 &&
             lm_quant.group_size == 64 && lm_quant.mode == "affine" &&
             d2t.ndim() == 1 &&
             (d2t.dtype() == mx::int32 || d2t.dtype() == mx::int64) &&
             checkpoint_.Weight("lm_head.weight").shape(0) >= 64) {
    constexpr int kBm = 32;
    constexpr int kBn = 64;
    const mx::array &lm_w = checkpoint_.Weight("lm_head.weight");
    const int vocab_size = lm_w.shape(0);
    const int num_blocks = (vocab_size + kBn - 1) / kBn;
    const int grid_y = ((proposal_rows + kBm - 1) / kBm) * 4;
    const std::vector<mx::array> stage1 = DraftLmHeadArgmaxQmm4Stage1Kernel()(
        {normed, lm_w, checkpoint_.Weight("lm_head.scales"),
         checkpoint_.Weight("lm_head.biases")},
        {{proposal_rows, num_blocks}, {proposal_rows, num_blocks}},
        {mx::float32, mx::uint32}, {num_blocks * 32, grid_y, 1}, {32, 4, 1},
        {{"T", normed.dtype()}, {"IS_BF16", normed.dtype() == mx::bfloat16}},
        std::nullopt, false, {});
    return DraftArgmaxD2tStage2Kernel()(
        {stage1[0], stage1[1], d2t}, {{row_count, block_size_ - 1}},
        {mx::int32}, {256, proposal_rows, 1}, {256, 1, 1}, {}, std::nullopt,
        false, {})[0];
  } else {
    const mx::array draft_ids =
        mx::argmax(checkpoint_.Linear(normed, "lm_head"), -1);
    // note (wilsonzheng0327): the draft predicts a reduced vocabulary; d2t
    // holds each draft id's offset to its target id.
    return mx::astype(mx::add(draft_ids, mx::take(d2t, draft_ids, 0)),
                      mx::int32);
  }
}

DraftPolicy ParseDraftPolicy(const std::string &value) {
  if (value == "adaptive") {
    return DraftPolicy::kAdaptive;
  } else if (value == "fixed") {
    return DraftPolicy::kFixed;
  } else {
    throw std::invalid_argument("--draft-policy must be adaptive or fixed");
  }
}

DraftStatistics DFlashDraft::Decode(const Qwen3Decoder &target,
                                    const mx::array &embeddings,
                                    int max_new_tokens, int prefill_step_tokens,
                                    const std::function<bool(int)> &commit,
                                    const std::atomic<bool> &cancel) const {
  std::vector<KVCache> caches = target.NewCaches();
  std::vector<KVCache> draft_caches = decoder_.NewCaches();
  return Decode(target, embeddings, {}, max_new_tokens, prefill_step_tokens,
                commit, cancel, caches, draft_caches);
}

mx::array DFlashDraft::Prefill(const Qwen3Decoder &target,
                               const mx::array &embeddings,
                               std::vector<KVCache> &caches,
                               std::vector<KVCache> &draft_caches,
                               bool need_output) const {
  std::vector<mx::array> aux_hidden_states;
  const mx::array hidden = target.Forward(
      embeddings, caches, aux_layers_, &aux_hidden_states, nullptr,
      /*output_tail_tokens=*/need_output ? 1 : -1);
  AppendContext(aux_hidden_states, embeddings.shape(1), draft_caches);
  std::vector<mx::array> evaluated = {hidden};
  for (const KVCache &cache : draft_caches) {
    const auto arrays = cache.Arrays();
    evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
  }
  if (!need_output) {
    const auto last_arrays = caches.back().Arrays();
    evaluated.insert(evaluated.end(), last_arrays.begin(), last_arrays.end());
  } else {
  }
  mx::eval(evaluated);
  return hidden;
}

mx::array DFlashDraft::PrefillAndVerifyGuess(const Qwen3Decoder &target,
                                             const mx::array &embeddings,
                                             int guess_token_id,
                                             std::vector<KVCache> &caches,
                                             std::vector<KVCache> &draft_caches,
                                             bool &accepted_guess) const {
  const int prompt_len = embeddings.shape(1);
  const mx::array prompt = mx::concatenate(
      {embeddings,
       target.EmbedTokens(mx::array(&guess_token_id, {1, 1}, mx::int32))},
      1);
  std::vector<mx::array> aux_hidden_states;
  const mx::array hidden =
      target.Forward(prompt, caches, aux_layers_, &aux_hidden_states, nullptr,
                     /*output_tail_tokens=*/2);
  const mx::array predicted = target.ArgmaxLogits(hidden);
  mx::eval(predicted);
  const uint32_t *predicted_ids = predicted.data<uint32_t>();
  accepted_guess = static_cast<int>(predicted_ids[0]) == guess_token_id;
  if (!accepted_guess) {
    for (KVCache &cache : caches) {
      cache.Trim(1);
    }
  } else {
  }
  AppendContext(aux_hidden_states, prompt_len + (accepted_guess ? 1 : 0),
                draft_caches);
  std::vector<mx::array> evaluated;
  for (const KVCache &cache : draft_caches) {
    const auto arrays = cache.Arrays();
    evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
  }
  mx::async_eval(evaluated);
  const int next_idx = accepted_guess ? 1 : 0;
  return mx::reshape(mx::slice(predicted, {next_idx}, {next_idx + 1}), {});
}

void DFlashDraft::DecodeGreedyBatch(
    const Qwen3Decoder &target, std::vector<DraftSequence> &sequences,
    const std::function<bool(size_t, int)> &commit,
    const std::function<void(size_t, const DraftStatistics &)> &on_finished)
    const {
  std::vector<mx::array> first_tokens;
  for (const DraftSequence &sequence : sequences) {
    first_tokens.push_back(
        mx::astype(mx::reshape(sequence.target.first_token, {1}), mx::int32));
  }
  const mx::array first_ids = mx::concatenate(first_tokens, 0);
  mx::eval(first_ids);
  std::vector<int> anchor_ids(first_ids.data<int32_t>(),
                              first_ids.data<int32_t>() + sequences.size());
  std::vector<int> committed_token_counts(sequences.size(), 1);
  std::vector<DraftStatistics> statistics(sequences.size());
  // Each sequence's caches hold its prompt on entry.
  std::vector<int> entry_offsets;
  for (const DraftSequence &sequence : sequences) {
    entry_offsets.push_back(sequence.target.caches[0].offset());
  }
  // Nothing reads a finished sequence's caches again, so they go at once
  // rather than when the whole batch ends.
  const auto finish = [&](size_t i) {
    on_finished(i, statistics[i]);
    sequences[i].target.caches.clear();
    sequences[i].draft_caches.clear();
  };
  // The indices of the sequences still decoding.
  std::vector<size_t> active;
  for (size_t i = 0; i < sequences.size(); ++i) {
    if (commit(i, anchor_ids[i])) {
      finish(i);
    } else {
      active.push_back(i);
    }
  }
  while (!active.empty()) {
    const int row_count = static_cast<int>(active.size());
    std::vector<int> row_anchor_ids;
    std::vector<std::vector<KVCache> *> row_caches;
    std::vector<std::vector<KVCache> *> row_draft_caches;
    for (const size_t i : active) {
      row_anchor_ids.push_back(anchor_ids[i]);
      row_caches.push_back(&sequences[i].target.caches);
      row_draft_caches.push_back(&sequences[i].draft_caches);
    }
    const mx::array proposed_ids =
        ProposeBlocks(target, row_anchor_ids, row_draft_caches);
    // The draft runs while the target's verify pass is built.
    mx::async_eval(proposed_ids);
    // As in Decode, each block is cut to the tokens its budget still allows.
    std::vector<int> verify_counts;
    std::vector<mx::array> verify_ids;
    for (int row = 0; row < row_count; ++row) {
      const size_t i = active[row];
      const int verify_count = std::min(
          block_size_, sequences[i].max_new_tokens - committed_token_counts[i]);
      // commit ends a sequence at its budget, so one still decoding verifies
      // at least its anchor.
      verify_counts.push_back(verify_count);
      verify_ids.push_back(mx::array(&anchor_ids[i], {1}, mx::int32));
      if (verify_count > 1) {
        verify_ids.push_back(mx::reshape(
            mx::slice(proposed_ids, {row, 0}, {row + 1, verify_count - 1}),
            {verify_count - 1}));
      } else {
      }
    }
    const mx::array all_verify_ids = mx::concatenate(verify_ids, 0);
    std::vector<mx::array> aux_hidden_states;
    const mx::array hidden = target.ForwardRows(
        target.EmbedTokens(
            mx::reshape(all_verify_ids, {1, all_verify_ids.shape(0)})),
        verify_counts, row_caches, aux_layers_, &aux_hidden_states);
    const mx::array predictions = target.ArgmaxLogits(hidden);
    mx::eval({proposed_ids, predictions});
    std::vector<int> row_starts;
    std::vector<int> context_token_counts;
    std::vector<std::vector<KVCache> *> context_caches;
    std::vector<size_t> still_active;
    int row_start = 0;
    for (int row = 0; row < row_count; ++row) {
      const size_t i = active[row];
      const int verify_count = verify_counts[row];
      const int32_t *proposed =
          proposed_ids.data<int32_t>() + row * (block_size_ - 1);
      const uint32_t *predicted = predictions.data<uint32_t>() + row_start;
      const VerifiedBlock block =
          AcceptVerified(proposed, predicted, verify_count,
                         [&](int token_id) { return commit(i, token_id); });
      anchor_ids[i] = block.next_id;
      committed_token_counts[i] += block.accepted_count + 1;
      ++statistics[i].verify_round_count;
      statistics[i].proposed_token_count += verify_count - 1;
      statistics[i].accepted_token_count += block.accepted_count;
      for (KVCache &cache : sequences[i].target.caches) {
        cache.Trim(verify_count - 1 - block.accepted_count);
      }
      if (block.finished) {
        finish(i);
      } else {
        row_starts.push_back(row_start);
        context_token_counts.push_back(block.accepted_count + 1);
        context_caches.push_back(&sequences[i].draft_caches);
        still_active.push_back(i);
      }
      row_start += verify_count;
    }
    if (still_active.empty()) {
      break;
    } else {
    }
    AppendContext(aux_hidden_states, row_starts, context_token_counts,
                  context_caches);
    for (const size_t i : still_active) {
      CheckAlignment(sequences[i].target.caches, sequences[i].draft_caches,
                     entry_offsets[i] + committed_token_counts[i] - 1);
    }
    active = std::move(still_active);
  }
}

DraftStatistics DFlashDraft::Decode(
    const Qwen3Decoder &target, const mx::array &embeddings,
    const std::vector<int> &guessed_ids, int max_new_tokens,
    int prefill_step_tokens, const std::function<bool(int)> &commit,
    const std::atomic<bool> &cancel, std::vector<KVCache> &caches,
    std::vector<KVCache> &draft_caches, int *accepted_guess_count,
    int *verified_guess_count) const {
  if (accepted_guess_count != nullptr) {
    *accepted_guess_count = 0;
  }
  const int entry_offset = caches[0].offset();
  std::vector<mx::array> aux_hidden_states;
  int processed = 0;
  while (prefill_step_tokens > 0 && embeddings.shape(1) - processed > 1) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const int token_count =
        std::min(prefill_step_tokens, embeddings.shape(1) - processed - 1);
    const mx::array hidden = target.Forward(
        mx::slice(embeddings, {0, processed, 0},
                  {1, processed + token_count, embeddings.shape(2)}),
        caches, aux_layers_, &aux_hidden_states, &cancel,
        /*output_tail_tokens=*/-1);
    AppendContext(aux_hidden_states, token_count, draft_caches);
    std::vector<mx::array> evaluated = {hidden};
    for (const KVCache &cache : draft_caches) {
      const auto arrays = cache.Arrays();
      evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
    }
    mx::async_eval(evaluated);
    aux_hidden_states.clear();
    processed += token_count;
  }
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  const int guessed_count = static_cast<int>(guessed_ids.size());
  const int prompt_count = embeddings.shape(1) - processed;
  const int prompt_guess_count =
      std::min(guessed_count,
               (prompt_count + kPromptGuessTokens + kProductTileRows - 1) /
                       kProductTileRows * kProductTileRows -
                   prompt_count);
  if (verified_guess_count != nullptr) {
    *verified_guess_count = prompt_guess_count;
  } else {
  }
  bool finished = false;
  int committed_token_count = 0;
  int anchor_id;
  // The tokens committed so far, to realign the guesses on.
  std::vector<int> committed_ids;
  const auto check_alignment = [&]() {
    CheckAlignment(caches, draft_caches,
                   entry_offset + embeddings.shape(1) + committed_token_count -
                       1);
  };
  {
    mx::array prompt =
        mx::slice(embeddings, {0, processed, 0}, embeddings.shape());
    if (prompt_guess_count > 0) {
      prompt = mx::concatenate(
          {prompt,
           target.EmbedTokens(mx::array(guessed_ids.data(),
                                        {1, prompt_guess_count}, mx::int32))},
          1);
    } else {
    }
    const mx::array prompt_hidden =
        target.Forward(prompt, caches, aux_layers_, &aux_hidden_states, &cancel,
                       /*output_tail_tokens=*/1 + prompt_guess_count);
    // The prediction after the prompt, then after each guess.
    const mx::array predicted = target.ArgmaxLogits(prompt_hidden);
    mx::eval(predicted);
    const uint32_t *predicted_ids = predicted.data<uint32_t>();
    int accepted_count = 0;
    while (!finished && accepted_count < prompt_guess_count &&
           static_cast<int>(predicted_ids[accepted_count]) ==
               guessed_ids[accepted_count]) {
      finished = commit(guessed_ids[accepted_count]);
      ++accepted_count;
    }
    if (accepted_guess_count != nullptr) {
      *accepted_guess_count = accepted_count;
    }
    for (KVCache &cache : caches) {
      cache.Trim(prompt_guess_count - accepted_count);
    }
    AppendContext(aux_hidden_states, prompt_count + accepted_count,
                  draft_caches);
    committed_token_count = accepted_count;
    anchor_id = static_cast<int>(predicted_ids[accepted_count]);
    committed_ids.assign(guessed_ids.begin(),
                         guessed_ids.begin() + accepted_count);
  }
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  // The anchor took the place of the guess at committed_token_count, so the
  // guesses would go on after it.
  int guess_cursor = committed_token_count + 1;
  if (!finished) {
    finished = commit(anchor_id);
    ++committed_token_count;
    committed_ids.push_back(anchor_id);
    check_alignment();
  } else {
  }
  DraftBackoff backoff(plain_seconds_per_token_);
  DraftStatistics statistics;
  while (!finished) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const auto round_started = std::chrono::steady_clock::now();
    // Note (XXXXRT666): after a mismatch the guesses usually go on matching a
    // few tokens later (a punctuation mark differs, then the same words), so
    // once realigned their continuation is proposed instead of the draft's.
    const std::optional<int> realigned =
        RealignGuesses(guessed_ids, committed_ids, guess_cursor);
    if (realigned.has_value()) {
      guess_cursor = *realigned;
    } else {
    }
    const int guess_room = guessed_count - guess_cursor;
    const bool from_guesses = realigned.has_value() && guess_room > 0;
    mx::array proposed_ids = mx::array(0, mx::int32);
    int proposal_count;
    if (from_guesses) {
      proposal_count = std::min(kGuessRoundTokens, guess_room);
      proposed_ids = mx::array(guessed_ids.data() + guess_cursor,
                               {proposal_count}, mx::int32);
    } else {
      proposed_ids =
          mx::reshape(ProposeBlocks(target, {anchor_id}, {&draft_caches}),
                      {block_size_ - 1});
      // The draft runs while the target's verify pass is built.
      mx::async_eval(proposed_ids);
      proposal_count = block_size_ - 1;
    }
    // note (wilsonzheng0327): the block is cut to the tokens the budget still
    // allows, so the caches never hold a position plain decoding would not
    // have reached.
    const int verify_count =
        std::min(proposal_count + 1, max_new_tokens - committed_token_count);
    const mx::array verify_ids =
        mx::slice(mx::concatenate(
                      {mx::array(&anchor_id, {1}, mx::int32), proposed_ids}, 0),
                  {0}, {verify_count});
    aux_hidden_states.clear();
    const mx::array hidden = target.Forward(
        target.EmbedTokens(mx::reshape(verify_ids, {1, verify_count})), caches,
        aux_layers_, &aux_hidden_states);
    const mx::array predictions = target.ArgmaxLogits(hidden);
    mx::eval({proposed_ids, predictions});
    const VerifiedBlock block = AcceptVerified(
        proposed_ids.data<int32_t>(), predictions.data<uint32_t>(),
        verify_count, [&](int token_id) {
          committed_ids.push_back(token_id);
          return commit(token_id);
        });
    const int accepted_count = block.accepted_count;
    anchor_id = block.next_id;
    finished = block.finished;
    committed_token_count += accepted_count + 1;
    guess_cursor += accepted_count + 1;
    if (!from_guesses) {
      ++statistics.verify_round_count;
      statistics.proposed_token_count += verify_count - 1;
      statistics.accepted_token_count += accepted_count;
    } else {
    }
    // note (wilsonzheng0327): the caches keep the anchor and the accepted
    // proposals; the committed positions' hidden states become the draft's
    // context.
    for (KVCache &cache : caches) {
      cache.Trim(verify_count - 1 - accepted_count);
    }
    AppendContext(aux_hidden_states, accepted_count + 1, draft_caches);
    check_alignment();
    // The backoff weighs the draft's rounds against plain decoding; a round
    // of guesses says nothing about the draft.
    if (policy_ == DraftPolicy::kFixed || finished || from_guesses) {
      continue;
    } else {
    }
    backoff.RecordRound(accepted_count + 1,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - round_started)
                            .count());
    if (!backoff.ShouldMeasurePlain() ||
        max_new_tokens - committed_token_count <= kPlainProbeTokenCount) {
      continue;
    } else {
    }

    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    std::vector<std::vector<mx::array>> probe_hidden_states;
    const uint32_t warm_anchor_id = static_cast<uint32_t>(anchor_id);
    const mx::array warm_hidden = target.Forward(
        target.EmbedTokens(mx::array(&warm_anchor_id, {1, 1}, mx::uint32)),
        caches, aux_layers_, &probe_hidden_states.emplace_back());
    anchor_id =
        static_cast<int>(target.ArgmaxLastLogits(warm_hidden).item<uint32_t>());
    finished = commit(anchor_id);
    ++committed_token_count;
    committed_ids.push_back(anchor_id);
    ++guess_cursor;
    if (finished) {
      break;
    } else if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const uint32_t probe_anchor_id = static_cast<uint32_t>(anchor_id);
    const mx::array probe_hidden = target.Forward(
        target.EmbedTokens(mx::array(&probe_anchor_id, {1, 1}, mx::uint32)),
        caches, aux_layers_, &probe_hidden_states.emplace_back());
    mx::array next_token = target.ArgmaxLastLogits(probe_hidden);
    mx::eval({next_token});
    int measured_token_count = 0;
    const auto probe_commit = [&](int token_id) {
      anchor_id = token_id;
      finished = commit(token_id);
      committed_ids.push_back(token_id);
      ++guess_cursor;
      ++measured_token_count;
      ++committed_token_count;
      return finished || measured_token_count == kPlainProbeTokenCount - 1;
    };
    const auto probe_started = std::chrono::steady_clock::now();
    target.DecodePlain(next_token, caches, 1.0f, probe_commit, cancel,
                       aux_layers_, &probe_hidden_states);
    // note (ZaneZhang-67): measure completed work with the same queued
    // lookahead as ordinary decoding, not the host's lazy graph construction.
    mx::eval({next_token});
    const double plain_seconds_per_token =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      probe_started)
            .count() /
        measured_token_count;
    if (finished) {
      break;
    } else {
    }
    plain_seconds_per_token_ = plain_seconds_per_token;
    if (backoff.ObservePlain(plain_seconds_per_token)) {
      std::cerr << "DFlash backoff after " << statistics.verify_round_count
                << " rounds: plain " << plain_seconds_per_token * 1000.0
                << " ms/token; continuing with target KV cache\n";
      probe_hidden_states.clear();
      aux_hidden_states.clear();
      draft_caches.clear();
      target.DecodePlain(next_token, caches, 1.0f, commit, cancel);
      break;
    } else {
      // note (ZaneZhang-67): plain queued the committed anchor's successor;
      // speculation needs that anchor uncached, and must not append its aux.
      for (KVCache &cache : caches) {
        cache.Trim(1);
      }
      probe_hidden_states.pop_back();
      for (const auto &captured : probe_hidden_states) {
        AppendContext(captured, 1, draft_caches);
      }
      check_alignment();
    }
  }
  return statistics;
}

} // namespace omni_common
