// SPDX-License-Identifier: Apache-2.0
// CoreML Apple Neural Engine backend for Qwen3-ASR's FP16 audio encoder.
#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"
#include "qwen3_asr/qwen3_audio.h"

namespace qwen3_asr {

struct AudioEncoderConfig;

class AneAudioEncoder {
public:
  // Builds or loads a cached CoreML .mlmodelc for the audio encoder's fixed
  // attention windows on Apple Neural Engine, returning nullptr if unsupported
  // or unavailable so the caller falls back to the Metal GPU encoder.
  static std::unique_ptr<AneAudioEncoder>
  Create(const AudioEncoderConfig &audio_config,
         const omni_common::Checkpoint &checkpoint,
         const mlx::core::array &sinusoidal_positions);

  ~AneAudioEncoder();

  // Encodes log-mel [mel_bins, frames] on ANE when the chunk geometry matches
  // the static window graph, else returns std::nullopt for GPU fallback.
  std::optional<mlx::core::array> Encode(const mlx::core::array &mel,
                                         AudioLayout layout,
                                         bool has_earlier_chunks) const;

private:
  struct Impl;
  explicit AneAudioEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Enables CoreML Apple Neural Engine audio encoding for subsequently loaded
// Qwen3ASR models (also enabled when SGLANG_OMNI_ANE_AUDIO_ENCODER=1).
void SetAneAudioEncoderEnabled(bool enabled);
bool AneAudioEncoderEnabled();

} // namespace qwen3_asr
