// SPDX-License-Identifier: Apache-2.0
// Custom Metal kernels for Whisper encoder and decoder on Apple Silicon.
#pragma once

#include <optional>
#include <tuple>
#include <utility>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace whisper {

struct QuantizedCrossKv {
  mlx::core::array key_int8;
  mlx::core::array key_scales;
  mlx::core::array value_int8;
  mlx::core::array value_scales;
};

bool UseWhisperMetalKernels();

// Splits fused [B, S, 3 * H * 64] into (Q, K, V) each [B, H, S, 64].
std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>
SplitQkvHeads64(const mlx::core::array &qkv, int head_count);

// Splits fused [B, S, 2 * H * 64] into (K, V) each [B, H, S, 64].
std::pair<mlx::core::array, mlx::core::array>
SplitCrossKvHeads64(const mlx::core::array &kv, int head_count);

// Splits and symmetrically INT8-quantizes fused [B, S, 2 * H * 64] cross KV
// into [B, H, S, 64] int8 tensors plus [B, H, S] float16 per-token scales.
QuantizedCrossKv SplitCrossKvInt864(const mlx::core::array &kv, int head_count);

// Single-step (M = 1) direct [B, 1, H * 64] causal self-attention reading
// preallocated KVCache buffers [B, H, capacity, 64] up to valid_length.
mlx::core::array SelfSdpaM164(const mlx::core::array &q,
                              const mlx::core::array &k_cache,
                              const mlx::core::array &v_cache, int valid_length,
                              float scale);

// Single-step (M = 1) or multi-query (2 <= M <= 16) split-K INT8
// cross-attention taking q [B, M, H * 64] and returning [B, M, H * 64].
mlx::core::array CrossSdpaInt864(const mlx::core::array &q,
                                 const QuantizedCrossKv &cross_kv, float scale);

// Single-step (M = 1) split-K FP16 cross-attention taking q [B, 1, H * 64] and
// returning [B, 1, H * 64] directly without head transposes.
mlx::core::array CrossSdpaM1Float1664(const mlx::core::array &q,
                                      const mlx::core::array &keys,
                                      const mlx::core::array &values,
                                      float scale);

// Checks whether a quantized linear layer matches the custom fused QMV / MMA
// requirements (8-bit or 4-bit affine, group_size = 64, float16/bfloat16).
bool CanUseQuantizedWhisperLinear(const mlx::core::array &x,
                                  const omni_common::QuantizationConfig &quant,
                                  int out_rows);

// Fused LayerNorm + 8-bit/4-bit QMV + bias (+ optional exact GELU) for M = 1.
mlx::core::array FusedLayerNormQmv(
    const mlx::core::array &x, const mlx::core::array &ln_weight,
    const mlx::core::array &ln_bias, float eps, const mlx::core::array &weight,
    const mlx::core::array &scales, const mlx::core::array &q_biases,
    const mlx::core::array &out_bias, int bits, bool apply_gelu);

// Fused 8-bit/4-bit QMV + bias + residual add for M = 1.
mlx::core::array FusedQmvBiasResidual(const mlx::core::array &x,
                                      const mlx::core::array &weight,
                                      const mlx::core::array &scales,
                                      const mlx::core::array &q_biases,
                                      const mlx::core::array &out_bias,
                                      const mlx::core::array &residual,
                                      int bits);

enum class WhisperMmaPostOp {
  kNone = 0,
  kGelu = 1,
  kResidual = 2,
};

// Fused 8-bit/4-bit MMA + bias (+ optional exact GELU or residual) for
// 2 <= M <= 16.
mlx::core::array FusedMmaLinear(const mlx::core::array &x,
                                const mlx::core::array &weight,
                                const mlx::core::array &scales,
                                const mlx::core::array &q_biases,
                                const mlx::core::array &out_bias,
                                const std::optional<mlx::core::array> &residual,
                                int bits, WhisperMmaPostOp post_op);

// Fused (optional LayerNorm for M = 1) + 8-bit/4-bit LM head + suppression
// mask + argmax for 1 <= M <= 16, returning uint32 [M] token ids directly.
mlx::core::array
FusedLmHeadMaskArgmax(const mlx::core::array &hidden_rows,
                      const std::optional<mlx::core::array> &ln_weight,
                      const std::optional<mlx::core::array> &ln_bias, float eps,
                      const mlx::core::array &weight,
                      const mlx::core::array &scales,
                      const mlx::core::array &q_biases,
                      const mlx::core::array &suppression_mask, int bits);

} // namespace whisper
