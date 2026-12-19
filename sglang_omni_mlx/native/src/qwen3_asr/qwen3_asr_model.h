// SPDX-License-Identifier: Apache-2.0
// Qwen3-ASR on MLX: audio encoder, Qwen3 text decoder and checkpoint loading.
#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"
#include "qwen3_asr/qwen3_asr_ane_encoder.h"
#include "qwen3_asr/qwen3_audio.h"

namespace qwen3_asr {

struct AudioEncoderConfig {
  int num_mel_bins = 0;
  int encoder_layers = 0;
  int encoder_attention_heads = 0;
  int d_model = 0;
  int n_window = 0;
  int n_window_infer = 0;
};

class Qwen3ASR {
public:
  // Builds the model from an MLX checkpoint directory; layers stored with
  // .scales are quantized as the checkpoint was.
  explicit Qwen3ASR(const std::filesystem::path &model_directory);
  ~Qwen3ASR();

  // [mel_bins, frames] to [audio_tokens, output_dim]. When earlier chunks come
  // before mel, its last chunk is padded to a whole one, as it would be were
  // they in the same call.
  mlx::core::array EncodeAudio(const mlx::core::array &mel, AudioLayout layout,
                               bool has_earlier_chunks = false) const;
  // Token ids [1, length] to embeddings [1, length, hidden].
  mlx::core::array EmbedTokens(const mlx::core::array &ids) const;
  // Logits for the last position only, [vocab].
  mlx::core::array Decode(const mlx::core::array &embeddings,
                          std::vector<omni_common::KVCache> &caches) const;
  std::vector<omni_common::KVCache> NewCaches() const;
  // Mel frames per attention window of the encoder. A mel cut at a multiple
  // of it encodes to the rows its windows get in the whole mel, but for the
  // rounding of matrices with other row counts.
  int WindowFrameCount() const;
  bool UsesAneAudioEncoder() const { return ane_encoder_ != nullptr; }
  std::optional<AneEncodedBuffer>
  EncodeAudioAneBuffer(const float *mel_data, int mel_bins, int frame_count,
                       int frame_stride, int start_frame, AudioLayout layout,
                       bool has_earlier_chunks = false) const;
  const omni_common::Qwen3Decoder &decoder() const { return decoder_; }

private:
  Qwen3ASR(const nlohmann::json &config,
           const std::filesystem::path &model_directory);
  mlx::core::array Conv2dGelu(const mlx::core::array &x,
                              const std::string &prefix) const;
  mlx::core::array AudioEncoderLayer(
      const mlx::core::array &x, int layer,
      const std::vector<std::pair<int, int>> &window_bounds) const;

  struct FusedAudioQkv {
    mlx::core::array weight;
    mlx::core::array bias;
  };

  AudioEncoderConfig audio_;
  omni_common::Checkpoint checkpoint_;
  omni_common::Qwen3Decoder decoder_;
  std::vector<FusedAudioQkv> fused_audio_qkv_;
  mlx::core::array layer_norm_params_;
  mlx::core::array sinusoidal_positions_;
  std::unique_ptr<AneAudioEncoder> ane_encoder_;
};

} // namespace qwen3_asr
