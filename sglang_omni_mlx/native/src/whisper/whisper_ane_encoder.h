// SPDX-License-Identifier: Apache-2.0
// CoreML Apple Neural Engine backend for Whisper's audio encoder.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace whisper {

struct WhisperConfig;

struct WhisperAneEncodedBuffer {
  std::vector<uint16_t> float16_data;
  int frame_count = 0;
  int audio_width = 0;
};

class WhisperAneEncoder {
public:
  // Builds or loads a cached CoreML .mlmodelc for Whisper's fixed 30 s audio
  // encoder on Apple Neural Engine, returning nullptr when unsupported or
  // unavailable so the caller falls back to the Metal GPU encoder.
  static std::unique_ptr<WhisperAneEncoder>
  Create(const WhisperConfig &config, const omni_common::WeightMap &weights);

  ~WhisperAneEncoder();

  // Pure CPU + ANE entry point (no MLX calls) safe to run on a background
  // thread concurrently with Metal GPU decoder execution.
  std::optional<WhisperAneEncodedBuffer>
  EncodeWindowBuffer(std::span<const float> window_samples) const;

  // Encodes one 30 s window into float16 [1, audio_context_length, width].
  std::optional<mlx::core::array>
  EncodeWindow(std::span<const float> window_samples) const;

private:
  struct Impl;
  explicit WhisperAneEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Enables CoreML Apple Neural Engine audio encoding for subsequently loaded
// Whisper models (also enabled when SGLANG_OMNI_ANE_AUDIO_ENCODER=1).
void SetAneAudioEncoderEnabled(bool enabled);
bool AneAudioEncoderEnabled();

} // namespace whisper
