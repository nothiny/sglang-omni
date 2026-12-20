// SPDX-License-Identifier: Apache-2.0
#include "whisper/whisper_model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "common/audio.h"
#include "common/generation.h"
#include "common/npz.h"
#include "nlohmann/json.hpp"

namespace whisper {

namespace mx = mlx::core;
using omni_common::Gelu;

namespace {

constexpr int kTargetMlpQuantizationBits = 8;
constexpr int kTargetAttnQuantizationBits = 8;
constexpr int kTargetHeadQuantizationBits = 8;
constexpr int kDraftQuantizationBits = 4;
constexpr int kQuantizationGroupSize = 64;
constexpr int kFusedHeadDim = 64;
// Padding M in [6, 8] up to 9 switches MLX cross-attention on L=1500 from
// sdpa_vector to steel_attention.
constexpr int kCrossSteelPadMinQueries = 6;
constexpr int kCrossSteelPadMaxQueries = 8;
constexpr int kCrossSteelPadTargetQueries = 9;
// The tied output projection under its own name, so it can be quantized while
// the token embedding's rows stay as stored.
constexpr const char *kOutputProjection = "decoder.output_projection";

// Target decoder linears run in 8 bits except cross_attn.kv, which executes
// once per window at M = 1500 where FP16 GEMM is both faster and exact.
int TargetDecoderQuantizationBits(const std::string &name) {
  if (name == std::string(kOutputProjection) + ".weight") {
    return kTargetHeadQuantizationBits;
  } else if (name.starts_with("decoder.blocks.") &&
             name.find(".mlp") != std::string::npos) {
    return kTargetMlpQuantizationBits;
  } else if (name.starts_with("decoder.blocks.") &&
             name.find(".cross_attn.kv.") == std::string::npos &&
             name.find("attn.") != std::string::npos) {
    return kTargetAttnQuantizationBits;
  } else {
    return 0;
  }
}

// Draft decoder linears (except M = 1500 cross_attn.kv) run in 4 bits; target
// verification guarantees identical final transcripts.
int DraftDecoderQuantizationBits(const std::string &name) {
  if (name == std::string(kOutputProjection) + ".weight") {
    return kDraftQuantizationBits;
  } else if (name.starts_with("decoder.blocks.") &&
             name.find(".cross_attn.kv.") == std::string::npos &&
             (name.find(".mlp") != std::string::npos ||
              name.find("attn.") != std::string::npos)) {
    return kDraftQuantizationBits;
  } else {
    return 0;
  }
}

constexpr float kLayerNormEpsilon = 1e-5f;

// Note (khazic): fixed sinusoids of the encoder positions, computed in double
// precision.
mx::array Sinusoids(int length, int channels) {
  const int half = channels / 2;
  const double log_timescale_increment =
      std::log(10000.0) / static_cast<double>(std::max(half - 1, 1));
  std::vector<double> inverse_timescales(half);
  for (int i = 0; i < half; ++i) {
    inverse_timescales[i] =
        std::exp(-log_timescale_increment * static_cast<double>(i));
  }
  std::vector<float> values(static_cast<size_t>(length) * channels);
  for (int position = 0; position < length; ++position) {
    for (int i = 0; i < half; ++i) {
      const double scaled_time =
          static_cast<double>(position) * inverse_timescales[i];
      values[static_cast<size_t>(position) * channels + i] =
          static_cast<float>(std::sin(scaled_time));
      values[static_cast<size_t>(position) * channels + half + i] =
          static_cast<float>(std::cos(scaled_time));
    }
  }
  return mx::array(values.data(), {length, channels}, mx::float32);
}

WhisperConfig ReadConfig(const std::filesystem::path &model_directory,
                         bool draft = false) {
  const nlohmann::json config =
      omni_common::ReadJson(model_directory / "config.json");
  if (config.contains("quantization") ||
      config.contains("quantization_config")) {
    throw std::runtime_error("quantized Whisper checkpoints are not served");
  } else if (draft && !config.contains("n_mels") &&
             config.value("model_type", "") == "whisper") {
    if (!config.value("tie_word_embeddings", true) ||
        config.value("scale_embedding", false)) {
      throw std::runtime_error(
          "the Whisper draft needs tied, unscaled token embeddings");
    } else {
    }
    return {config.at("num_mel_bins").get<int>(),
            config.at("max_source_positions").get<int>(),
            config.at("d_model").get<int>(),
            config.at("encoder_attention_heads").get<int>(),
            config.at("encoder_layers").get<int>(),
            config.at("vocab_size").get<int>(),
            config.at("max_target_positions").get<int>(),
            config.at("decoder_attention_heads").get<int>(),
            config.at("decoder_layers").get<int>()};
  } else {
  }
  return {config.at("n_mels").get<int>(),
          config.at("n_audio_ctx").get<int>(),
          config.at("n_audio_state").get<int>(),
          config.at("n_audio_head").get<int>(),
          config.at("n_audio_layer").get<int>(),
          config.at("n_vocab").get<int>(),
          config.at("n_text_ctx").get<int>(),
          config.at("n_text_head").get<int>(),
          config.at("n_text_layer").get<int>()};
}

std::string NativeDraftWeightName(std::string name) {
  name.erase(0, std::string_view("model.").size());
  constexpr std::pair<std::string_view, std::string_view> replacements[] = {
      {"decoder.layers.", "decoder.blocks."},
      {".embed_tokens.weight", ".token_embedding.weight"},
      {".embed_positions.weight", ".positional_embedding"},
      {".self_attn_layer_norm.", ".attn_ln."},
      {".encoder_attn_layer_norm.", ".cross_attn_ln."},
      {".final_layer_norm.", ".mlp_ln."},
      {".self_attn.", ".attn."},
      {".encoder_attn.", ".cross_attn."},
      {".q_proj.", ".query."},
      {".k_proj.", ".key."},
      {".v_proj.", ".value."},
      {".out_proj.", ".out."},
      {".fc1.", ".mlp1."},
      {".fc2.", ".mlp2."},
      {"decoder.layer_norm.", "decoder.ln."},
  };
  for (const auto &[source, destination] : replacements) {
    if (const auto offset = name.find(source); offset != std::string::npos) {
      name.replace(offset, source.size(), destination);
    } else {
    }
  }
  return name;
}

// The tensors of a checkpoint's *.safetensors, else of its weights.npz; the
// safetensors ones stay unread until evaluated.
std::unordered_map<std::string, mx::array>
LoadWeights(const std::filesystem::path &model_directory,
            bool decoder_only = false) {
  std::vector<std::filesystem::path> weight_files;
  for (const auto &entry :
       std::filesystem::directory_iterator(model_directory)) {
    if (entry.path().extension() == ".safetensors") {
      weight_files.push_back(entry.path());
    } else {
    }
  }
  std::sort(weight_files.begin(), weight_files.end());
  std::unordered_map<std::string, mx::array> weights;
  // Note (khazic): mlx-community converted the older checkpoints to weights.npz
  // only.
  if (!weight_files.empty()) {
    for (const auto &path : weight_files) {
      auto [loaded, metadata] = mx::load_safetensors(path.string());
      for (auto &[name, array] : loaded) {
        if (!decoder_only || name.starts_with("decoder.")) {
          weights.insert_or_assign(name, array);
        } else if (name.starts_with("model.decoder.")) {
          weights.insert_or_assign(NativeDraftWeightName(name), array);
        } else {
        }
      }
    }
  } else if (std::filesystem::exists(model_directory / "weights.npz")) {
    weights = npz::Load(model_directory / "weights.npz");
    if (decoder_only) {
      std::erase_if(weights, [](const auto &entry) {
        return !entry.first.starts_with("decoder.");
      });
    } else {
    }
  } else {
    throw std::runtime_error("no Whisper weights in " +
                             model_directory.string());
  }
  return weights;
}

// [batch, length, width] to [batch, heads, length, width / heads].
mx::array SplitHeads(const mx::array &x, int head_count) {
  return mx::transpose(mx::reshape(x, {x.shape(0), x.shape(1), head_count,
                                       x.shape(2) / head_count}),
                       {0, 2, 1, 3});
}

void FuseQkvWeights(omni_common::WeightMap &weights,
                    const std::string &prefix) {
  const std::string q_w = prefix + ".query.weight";
  const std::string k_w = prefix + ".key.weight";
  const std::string v_w = prefix + ".value.weight";
  if (weights.count(q_w) == 0 || weights.count(k_w) == 0 ||
      weights.count(v_w) == 0) {
    return;
  } else {
  }
  const mx::array &wq = weights.at(q_w);
  const mx::array &wk = weights.at(k_w);
  const mx::array &wv = weights.at(v_w);
  const int width = wq.shape(0);
  weights.insert_or_assign(prefix + ".qkv.weight",
                           mx::concatenate({wq, wk, wv}, 0));
  const std::string q_b = prefix + ".query.bias";
  const std::string k_b = prefix + ".key.bias";
  const std::string v_b = prefix + ".value.bias";
  if (weights.count(q_b) > 0 || weights.count(k_b) > 0 ||
      weights.count(v_b) > 0) {
    const mx::array zeros = mx::zeros({width}, wq.dtype());
    const mx::array bq = weights.count(q_b) > 0 ? weights.at(q_b) : zeros;
    const mx::array bk = weights.count(k_b) > 0 ? weights.at(k_b) : zeros;
    const mx::array bv = weights.count(v_b) > 0 ? weights.at(v_b) : zeros;
    weights.insert_or_assign(prefix + ".qkv.bias",
                             mx::concatenate({bq, bk, bv}, 0));
  } else {
  }
  weights.erase(q_w);
  weights.erase(k_w);
  weights.erase(v_w);
  weights.erase(q_b);
  weights.erase(k_b);
  weights.erase(v_b);
}

void FuseCrossKvWeights(omni_common::WeightMap &weights,
                        const std::string &prefix) {
  const std::string k_w = prefix + ".key.weight";
  const std::string v_w = prefix + ".value.weight";
  if (weights.count(k_w) == 0 || weights.count(v_w) == 0) {
    return;
  } else {
  }
  const mx::array &wk = weights.at(k_w);
  const mx::array &wv = weights.at(v_w);
  const int width = wk.shape(0);
  weights.insert_or_assign(prefix + ".kv.weight", mx::concatenate({wk, wv}, 0));
  const std::string k_b = prefix + ".key.bias";
  const std::string v_b = prefix + ".value.bias";
  if (weights.count(k_b) > 0 || weights.count(v_b) > 0) {
    const mx::array zeros = mx::zeros({width}, wk.dtype());
    const mx::array bk = weights.count(k_b) > 0 ? weights.at(k_b) : zeros;
    const mx::array bv = weights.count(v_b) > 0 ? weights.at(v_b) : zeros;
    weights.insert_or_assign(prefix + ".kv.bias", mx::concatenate({bk, bv}, 0));
  } else {
  }
  weights.erase(k_w);
  weights.erase(v_w);
  weights.erase(k_b);
  weights.erase(v_b);
}

void FuseWhisperProjections(omni_common::WeightMap &weights,
                            const WhisperConfig &config, bool include_encoder) {
  if (include_encoder) {
    for (int layer = 0; layer < config.audio_layer_count; ++layer) {
      FuseQkvWeights(weights,
                     "encoder.blocks." + std::to_string(layer) + ".attn");
    }
  } else {
  }
  for (int layer = 0; layer < config.text_layer_count; ++layer) {
    const std::string prefix = "decoder.blocks." + std::to_string(layer);
    FuseQkvWeights(weights, prefix + ".attn");
    FuseCrossKvWeights(weights, prefix + ".cross_attn");
  }
}

struct PreparedTarget {
  std::unique_ptr<WhisperAneEncoder> ane_encoder;
  omni_common::WeightMap weights;
};

// Loads the target's lazy weight map, initializes the optional CoreML ANE
// encoder (dropping GPU encoder weights on success to save ~1.27 GiB RAM and
// startup time), and pre-fuses attention projections.
PreparedTarget
PrepareTargetWeights(const std::filesystem::path &model_directory,
                     const WhisperConfig &config) {
  omni_common::WeightMap weights = LoadWeights(model_directory);
  weights.erase("alignment_heads");
  if (weights.count("encoder.positional_embedding") == 0) {
    weights.insert_or_assign(
        "encoder.positional_embedding",
        mx::astype(Sinusoids(config.audio_context_length, config.audio_width),
                   weights.at("encoder.conv1.weight").dtype()));
  } else {
  }
  weights.insert_or_assign(std::string(kOutputProjection) + ".weight",
                           weights.at("decoder.token_embedding.weight"));

  std::unique_ptr<WhisperAneEncoder> ane_encoder;
  if (AneAudioEncoderEnabled()) {
    ane_encoder = WhisperAneEncoder::Create(config, weights);
    if (ane_encoder != nullptr) {
      std::erase_if(weights, [](const auto &entry) {
        return entry.first.starts_with("encoder.");
      });
    } else {
    }
  } else {
  }
  FuseWhisperProjections(weights, config, /*include_encoder=*/!ane_encoder);
  return {std::move(ane_encoder), std::move(weights)};
}

// A draft's decoder weights in the target's dtype; refuses a draft whose
// decoder cannot read the target's encoder states.
omni_common::WeightMap
DraftWeights(const std::filesystem::path &draft_directory,
             const WhisperConfig &config, const WhisperConfig &target_config,
             mx::Dtype dtype) {
  const std::string draft = "the Whisper draft at " + draft_directory.string();
  if (config.audio_width != target_config.audio_width) {
    throw std::runtime_error(draft + " reads encoder states of width " +
                             std::to_string(config.audio_width) +
                             ", the target's are " +
                             std::to_string(target_config.audio_width));
  } else if (config.vocabulary_size != target_config.vocabulary_size) {
    throw std::runtime_error(draft + " has a vocabulary of " +
                             std::to_string(config.vocabulary_size) +
                             ", the target's is " +
                             std::to_string(target_config.vocabulary_size));
  } else if (config.text_context_length < target_config.text_context_length) {
    throw std::runtime_error(draft + " places " +
                             std::to_string(config.text_context_length) +
                             " text positions, fewer than the target's " +
                             std::to_string(target_config.text_context_length));
  } else {
  }
  omni_common::WeightMap weights =
      LoadWeights(draft_directory, /*decoder_only=*/true);
  for (auto &[name, weight] : weights) {
    weight = mx::astype(weight, dtype);
  }
  weights.insert_or_assign(std::string(kOutputProjection) + ".weight",
                           weights.at("decoder.token_embedding.weight"));
  FuseWhisperProjections(weights, config, /*include_encoder=*/false);
  return weights;
}

} // namespace

WhisperModel::WhisperModel(const std::filesystem::path &model_directory)
    : config_(ReadConfig(model_directory)),
      checkpoint_(omni_common::WeightMap{}, nlohmann::json::object()) {
  PreparedTarget prepared = PrepareTargetWeights(model_directory, config_);
  ane_encoder_ = std::move(prepared.ane_encoder);
  checkpoint_ = omni_common::QuantizedCheckpoint(
      std::move(prepared.weights), nlohmann::json::object(),
      kQuantizationGroupSize, TargetDecoderQuantizationBits);
}

WhisperModel::WhisperModel(const std::filesystem::path &draft_directory,
                           const WhisperModel &target)
    : config_(ReadConfig(draft_directory, /*draft=*/true)),
      checkpoint_(omni_common::QuantizedCheckpoint(
          DraftWeights(
              draft_directory, config_, target.config_,
              target.checkpoint_.Weight("decoder.token_embedding.weight")
                  .dtype()),
          nlohmann::json::object(), kQuantizationGroupSize,
          DraftDecoderQuantizationBits)) {}

std::optional<WhisperAneEncodedBuffer> WhisperModel::EncodeWindowAneBuffer(
    std::span<const float> window_samples) const {
  if (ane_encoder_ == nullptr) {
    return std::nullopt;
  } else {
    return ane_encoder_->EncodeWindowBuffer(window_samples);
  }
}

mx::array
WhisperModel::AneBufferToArray(const WhisperAneEncodedBuffer &buffer) {
  return mx::array(
      reinterpret_cast<const mx::float16_t *>(buffer.float16_data.data()),
      {1, buffer.frame_count, buffer.audio_width}, mx::float16);
}

mx::array WhisperModel::Attention(const mx::array &queries_input,
                                  const mx::array &keys,
                                  const mx::array &values,
                                  const std::string &prefix, int head_count,
                                  bool is_causal) const {
  const int batch = queries_input.shape(0);
  const int length = queries_input.shape(1);
  const int width = queries_input.shape(2);
  const mx::array queries = SplitHeads(
      checkpoint_.Linear(queries_input, prefix + ".query"), head_count);
  const float scale = std::pow(static_cast<float>(width / head_count), -0.5f);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, keys, values, scale, /*window_size=*/-1,
      is_causal ? "causal" : "");
  return checkpoint_.Linear(mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                        {batch, length, width}),
                            prefix + ".out");
}

mx::array WhisperModel::EncoderLayer(const mx::array &x, int layer) const {
  const std::string prefix = "encoder.blocks." + std::to_string(layer);
  const int head_count = config_.audio_head_count;
  const int batch = x.shape(0);
  const int seq_len = x.shape(1);
  const int width = x.shape(2);
  const int head_dim = width / head_count;
  const float scale = std::pow(static_cast<float>(head_dim), -0.5f);
  const mx::array normed =
      checkpoint_.LayerNorm(x, prefix + ".attn_ln", kLayerNormEpsilon);

  const bool use_fused =
      UseWhisperMetalKernels() && head_dim == kFusedHeadDim &&
      (x.dtype() == mx::float16 || x.dtype() == mx::bfloat16);
  mx::array hidden = x;
  if (checkpoint_.Has(prefix + ".attn.qkv.weight")) {
    const mx::array qkv = checkpoint_.Linear(normed, prefix + ".attn.qkv");
    mx::array queries = x;
    mx::array keys = x;
    mx::array values = x;
    if (use_fused) {
      std::tie(queries, keys, values) = SplitQkvHeads64(qkv, head_count);
    } else {
      queries = SplitHeads(mx::slice(qkv, {0, 0, 0}, {batch, seq_len, width}),
                           head_count);
      keys =
          SplitHeads(mx::slice(qkv, {0, 0, width}, {batch, seq_len, 2 * width}),
                     head_count);
      values = SplitHeads(
          mx::slice(qkv, {0, 0, 2 * width}, {batch, seq_len, 3 * width}),
          head_count);
    }
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, /*window_size=*/-1, "");
    const mx::array merged = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                         {batch, seq_len, width});
    hidden = mx::add(x, checkpoint_.Linear(merged, prefix + ".attn.out"));
  } else {
    const mx::array keys = SplitHeads(
        checkpoint_.Linear(normed, prefix + ".attn.key"), head_count);
    const mx::array values = SplitHeads(
        checkpoint_.Linear(normed, prefix + ".attn.value"), head_count);
    hidden = mx::add(x, Attention(normed, keys, values, prefix + ".attn",
                                  head_count, false));
  }

  const mx::array mlp_normed =
      checkpoint_.LayerNorm(hidden, prefix + ".mlp_ln", kLayerNormEpsilon);
  return mx::add(
      hidden,
      checkpoint_.Linear(Gelu(checkpoint_.Linear(mlp_normed, prefix + ".mlp1")),
                         prefix + ".mlp2"));
}

mx::array WhisperModel::Encode(std::span<const float> padded_samples,
                               const std::atomic<bool> &cancel) const {
  if (ane_encoder_ != nullptr) {
    std::vector<mx::array> encoded_windows;
    for (size_t offset = 0; offset < padded_samples.size();
         offset += kWindowSampleCount) {
      if (cancel.load()) {
        throw omni_common::GenerationCancelled();
      } else {
      }
      const std::optional<mx::array> window_states = ane_encoder_->EncodeWindow(
          padded_samples.subspan(offset, kWindowSampleCount));
      if (!window_states.has_value()) {
        throw std::runtime_error("Whisper ANE encoder failed during inference");
      } else {
        encoded_windows.push_back(*window_states);
      }
    }
    return encoded_windows.size() == 1 ? encoded_windows.front()
                                       : mx::concatenate(encoded_windows, 0);
  } else {
  }

  std::vector<mx::array> mel_windows;
  for (size_t offset = 0; offset < padded_samples.size();
       offset += kWindowSampleCount) {
    mel_windows.push_back(omni_common::WhisperWindowFeatures(
        padded_samples.data() + offset, kWindowSampleCount,
        config_.mel_bin_count));
  }
  const mx::array mel_batch = mel_windows.size() == 1
                                  ? mx::expand_dims(mel_windows.front(), 0)
                                  : mx::stack(mel_windows);
  // Note (Jiaxin Deng): the float32 log-mel is cast to the weights' dtype, as
  // the reference Whisper does; fed as float32 it promotes the whole encoder,
  // and through the cross-attention the decoder, to float32.
  mx::array x =
      mx::astype(mel_batch, checkpoint_.Weight("encoder.conv1.weight").dtype());
  x = Gelu(checkpoint_.Conv1d(x, "encoder.conv1", 1, 1));
  x = Gelu(checkpoint_.Conv1d(x, "encoder.conv2", 2, 1));
  x = mx::add(x, mx::slice(checkpoint_.Weight("encoder.positional_embedding"),
                           {0, 0}, {x.shape(1), x.shape(2)}));
  for (int layer = 0; layer < config_.audio_layer_count; ++layer) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    x = EncoderLayer(x, layer);
    // Note (Jiaxin Deng): evaluated layer by layer; as one graph the whole
    // encoder keeps each layer's temporaries until it finishes, about 0.6 GB
    // more at its peak for large-v3-turbo, at no measurable speed gain.
    mx::async_eval(x);
  }
  return checkpoint_.LayerNorm(x, "encoder.ln_post", kLayerNormEpsilon);
}

mx::array WhisperModel::DecoderNormLinear(const mx::array &x,
                                          const std::string &ln_prefix,
                                          const std::string &linear_prefix,
                                          bool apply_gelu) const {
  const int in_cols = x.shape(-1);
  const int row_count = static_cast<int>(x.size() / in_cols);
  const bool is_quantized = checkpoint_.Has(linear_prefix + ".scales") &&
                            checkpoint_.Has(linear_prefix + ".biases") &&
                            checkpoint_.Has(linear_prefix + ".bias");
  if (is_quantized) {
    const mx::array &weight = checkpoint_.Weight(linear_prefix + ".weight");
    const omni_common::QuantizationConfig &quant =
        checkpoint_.Quantization(linear_prefix);
    if (CanUseQuantizedWhisperLinear(x, quant, weight.shape(0))) {
      if (row_count == 1) {
        return FusedLayerNormQmv(x, checkpoint_.Weight(ln_prefix + ".weight"),
                                 checkpoint_.Weight(ln_prefix + ".bias"),
                                 kLayerNormEpsilon, weight,
                                 checkpoint_.Weight(linear_prefix + ".scales"),
                                 checkpoint_.Weight(linear_prefix + ".biases"),
                                 checkpoint_.Weight(linear_prefix + ".bias"),
                                 quant.bits, apply_gelu);
      } else if (row_count >= 2 && row_count <= 16) {
        const mx::array normed =
            checkpoint_.LayerNorm(x, ln_prefix, kLayerNormEpsilon);
        return FusedMmaLinear(
            normed, weight, checkpoint_.Weight(linear_prefix + ".scales"),
            checkpoint_.Weight(linear_prefix + ".biases"),
            checkpoint_.Weight(linear_prefix + ".bias"), std::nullopt,
            quant.bits,
            apply_gelu ? WhisperMmaPostOp::kGelu : WhisperMmaPostOp::kNone);
      } else {
      }
    } else {
    }
  } else {
  }
  const mx::array normed =
      checkpoint_.LayerNorm(x, ln_prefix, kLayerNormEpsilon);
  const mx::array projected = checkpoint_.Linear(normed, linear_prefix);
  return apply_gelu ? Gelu(projected) : projected;
}

mx::array
WhisperModel::DecoderLinear(const mx::array &x, const std::string &prefix,
                            const std::optional<mlx::core::array> &residual,
                            WhisperMmaPostOp post_op) const {
  const int in_cols = x.shape(-1);
  const int row_count = static_cast<int>(x.size() / in_cols);
  const bool is_quantized = checkpoint_.Has(prefix + ".scales") &&
                            checkpoint_.Has(prefix + ".biases") &&
                            checkpoint_.Has(prefix + ".bias");
  if (is_quantized) {
    const mx::array &weight = checkpoint_.Weight(prefix + ".weight");
    const omni_common::QuantizationConfig &quant =
        checkpoint_.Quantization(prefix);
    if (CanUseQuantizedWhisperLinear(x, quant, weight.shape(0))) {
      if (row_count == 1 && post_op == WhisperMmaPostOp::kResidual &&
          residual.has_value()) {
        return FusedQmvBiasResidual(
            x, weight, checkpoint_.Weight(prefix + ".scales"),
            checkpoint_.Weight(prefix + ".biases"),
            checkpoint_.Weight(prefix + ".bias"), *residual, quant.bits);
      } else if (row_count >= 2 && row_count <= 16) {
        return FusedMmaLinear(x, weight, checkpoint_.Weight(prefix + ".scales"),
                              checkpoint_.Weight(prefix + ".biases"),
                              checkpoint_.Weight(prefix + ".bias"), residual,
                              quant.bits, post_op);
      } else {
      }
    } else {
    }
  } else {
  }
  mx::array out = checkpoint_.Linear(x, prefix);
  if (post_op == WhisperMmaPostOp::kGelu) {
    return Gelu(out);
  } else if (post_op == WhisperMmaPostOp::kResidual && residual.has_value()) {
    return mx::add(*residual, out);
  } else {
    return out;
  }
}

mx::array WhisperModel::DecoderLayer(const mx::array &x, int layer,
                                     const mx::array &encoder_states,
                                     bool is_causal, DecoderLayerCache &cache,
                                     bool quantize_cross_kv) const {
  const std::string prefix = "decoder.blocks." + std::to_string(layer);
  const int head_count = config_.text_head_count;
  const int batch = x.shape(0);
  const int seq_len = x.shape(1);
  const int width = x.shape(2);
  const int head_dim = width / head_count;
  const float scale = std::pow(static_cast<float>(head_dim), -0.5f);
  const bool use_fused =
      UseWhisperMetalKernels() && head_dim == kFusedHeadDim &&
      (x.dtype() == mx::float16 || x.dtype() == mx::bfloat16);

  // 1. Self-attention (pre-fused QKV + direct M=1 self-SDPA)
  mx::array self_attended = x;
  if (checkpoint_.Has(prefix + ".attn.qkv.weight")) {
    const mx::array qkv =
        DecoderNormLinear(x, prefix + ".attn_ln", prefix + ".attn.qkv", false);
    mx::array q_heads = x;
    mx::array k_new = x;
    mx::array v_new = x;
    if (use_fused) {
      std::tie(q_heads, k_new, v_new) = SplitQkvHeads64(qkv, head_count);
    } else {
      q_heads = SplitHeads(mx::slice(qkv, {0, 0, 0}, {batch, seq_len, width}),
                           head_count);
      k_new =
          SplitHeads(mx::slice(qkv, {0, 0, width}, {batch, seq_len, 2 * width}),
                     head_count);
      v_new = SplitHeads(
          mx::slice(qkv, {0, 0, 2 * width}, {batch, seq_len, 3 * width}),
          head_count);
    }
    const auto [keys, values] =
        cache.self_attention.UpdateAndFetch(k_new, v_new);
    if (use_fused && seq_len == 1 &&
        cache.self_attention.raw_keys().has_value() &&
        cache.self_attention.raw_values().has_value()) {
      const mx::array q_flat = mx::reshape(q_heads, {batch, 1, width});
      self_attended = SelfSdpaM164(q_flat, *cache.self_attention.raw_keys(),
                                   *cache.self_attention.raw_values(),
                                   cache.self_attention.offset(), scale);
    } else {
      const mx::array attended = mx::fast::scaled_dot_product_attention(
          q_heads, keys, values, scale, /*window_size=*/-1,
          is_causal ? "causal" : "");
      self_attended = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                  {batch, seq_len, width});
    }
  } else {
    const mx::array normed =
        checkpoint_.LayerNorm(x, prefix + ".attn_ln", kLayerNormEpsilon);
    const auto [keys, values] = cache.self_attention.UpdateAndFetch(
        SplitHeads(checkpoint_.Linear(normed, prefix + ".attn.key"),
                   head_count),
        SplitHeads(checkpoint_.Linear(normed, prefix + ".attn.value"),
                   head_count));
    const mx::array queries = SplitHeads(
        checkpoint_.Linear(normed, prefix + ".attn.query"), head_count);
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, /*window_size=*/-1,
        is_causal ? "causal" : "");
    self_attended = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                {batch, seq_len, width});
  }
  mx::array hidden = DecoderLinear(self_attended, prefix + ".attn.out", x,
                                   WhisperMmaPostOp::kResidual);

  // 2. Cross-attention (pre-fused FP16 KV + optional INT8 Cross-KV cache)
  const bool want_int8_cross_kv = quantize_cross_kv && use_fused &&
                                  encoder_states.dtype() == mx::float16 &&
                                  omni_common::LoadTimeQuantization();
  if (!cache.cross_keys.has_value() && !cache.cross_kv_int8.has_value()) {
    if (checkpoint_.Has(prefix + ".cross_attn.kv.weight")) {
      const mx::array kv =
          checkpoint_.Linear(encoder_states, prefix + ".cross_attn.kv");
      if (want_int8_cross_kv) {
        cache.cross_kv_int8 = SplitCrossKvInt864(kv, head_count);
      } else if (use_fused) {
        auto [k_fp, v_fp] = SplitCrossKvHeads64(kv, head_count);
        cache.cross_keys = std::move(k_fp);
        cache.cross_values = std::move(v_fp);
      } else {
        const int enc_batch = encoder_states.shape(0);
        const int enc_len = encoder_states.shape(1);
        cache.cross_keys = SplitHeads(
            mx::slice(kv, {0, 0, 0}, {enc_batch, enc_len, width}), head_count);
        cache.cross_values = SplitHeads(
            mx::slice(kv, {0, 0, width}, {enc_batch, enc_len, 2 * width}),
            head_count);
      }
    } else {
      cache.cross_keys = SplitHeads(
          checkpoint_.Linear(encoder_states, prefix + ".cross_attn.key"),
          head_count);
      cache.cross_values = SplitHeads(
          checkpoint_.Linear(encoder_states, prefix + ".cross_attn.value"),
          head_count);
    }
  } else {
  }

  const mx::array cross_q_flat = DecoderNormLinear(
      hidden, prefix + ".cross_attn_ln", prefix + ".cross_attn.query", false);
  mx::array cross_attended = hidden;
  if (cache.cross_kv_int8.has_value()) {
    cross_attended = CrossSdpaInt864(cross_q_flat, *cache.cross_kv_int8, scale);
  } else if (use_fused && seq_len == 1 &&
             cache.cross_keys->dtype() == mx::float16) {
    cross_attended = CrossSdpaM1Float1664(cross_q_flat, *cache.cross_keys,
                                          *cache.cross_values, scale);
  } else {
    mx::array cq = SplitHeads(cross_q_flat, head_count);
    if (use_fused && batch == 1 && seq_len >= kCrossSteelPadMinQueries &&
        seq_len <= kCrossSteelPadMaxQueries &&
        cache.cross_keys->shape(2) >= 1024) {
      const int pad_rows = kCrossSteelPadTargetQueries - seq_len;
      const mx::array zeros =
          mx::zeros({batch, head_count, pad_rows, head_dim}, cq.dtype());
      const mx::array padded_q = mx::concatenate({cq, zeros}, 2);
      const mx::array padded_att = mx::fast::scaled_dot_product_attention(
          padded_q, *cache.cross_keys, *cache.cross_values, scale, -1, "");
      const mx::array attended = mx::slice(
          padded_att, {0, 0, 0, 0}, {batch, head_count, seq_len, head_dim});
      cross_attended = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                   {batch, seq_len, width});
    } else {
      const mx::array attended = mx::fast::scaled_dot_product_attention(
          cq, *cache.cross_keys, *cache.cross_values, scale, -1, "");
      cross_attended = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                   {batch, seq_len, width});
    }
  }
  hidden = DecoderLinear(cross_attended, prefix + ".cross_attn.out", hidden,
                         WhisperMmaPostOp::kResidual);

  // 3. Feed-forward network (fused LN+MLP1+GELU and MLP2+Residual)
  const mx::array mlp_hidden =
      DecoderNormLinear(hidden, prefix + ".mlp_ln", prefix + ".mlp1", true);
  return DecoderLinear(mlp_hidden, prefix + ".mlp2", hidden,
                       WhisperMmaPostOp::kResidual);
}

mx::array WhisperModel::RunDecoderBlocks(const mx::array &token_ids,
                                         int start_position,
                                         const mx::array &encoder_states,
                                         std::vector<DecoderLayerCache> &caches,
                                         bool quantize_cross_kv) const {
  const int length = token_ids.shape(1);
  std::vector<int32_t> position_values(length);
  for (int i = 0; i < length; ++i) {
    position_values[i] = start_position + i;
  }
  const mx::array position_ids(position_values.data(), {length}, mx::int32);
  mx::array hidden =
      mx::add(mx::take(checkpoint_.Weight("decoder.token_embedding.weight"),
                       token_ids, 0),
              mx::expand_dims(
                  mx::take(checkpoint_.Weight("decoder.positional_embedding"),
                           position_ids, 0),
                  0));
  for (int layer = 0; layer < config_.text_layer_count; ++layer) {
    hidden = DecoderLayer(hidden, layer, encoder_states, length > 1,
                          caches[layer], quantize_cross_kv);
  }
  return hidden;
}

mx::array WhisperModel::Decode(const mx::array &token_ids, int start_position,
                               const mx::array &encoder_states,
                               std::vector<DecoderLayerCache> &caches,
                               int logit_count, bool quantize_cross_kv) const {
  mx::array hidden = RunDecoderBlocks(token_ids, start_position, encoder_states,
                                      caches, quantize_cross_kv);
  if (logit_count <= 0) {
    return mx::zeros({0, config_.vocabulary_size}, hidden.dtype());
  } else {
  }
  hidden = checkpoint_.LayerNorm(hidden, "decoder.ln", kLayerNormEpsilon);
  const int batch_size = hidden.shape(0);
  const int length = hidden.shape(1);
  const int width = hidden.shape(2);
  const mx::array rows =
      mx::reshape(mx::slice(hidden, {0, length - logit_count, 0},
                            {batch_size, length, width}),
                  {batch_size * logit_count, width});
  if (checkpoint_.Has(std::string(kOutputProjection) + ".weight")) {
    return checkpoint_.Linear(rows, kOutputProjection);
  } else {
    return mx::matmul(rows, mx::transpose(checkpoint_.Weight(
                                "decoder.token_embedding.weight")));
  }
}

mx::array WhisperModel::DecodeTokens(const mx::array &token_ids,
                                     int start_position,
                                     const mx::array &encoder_states,
                                     std::vector<DecoderLayerCache> &caches,
                                     int logit_count,
                                     const mx::array &suppression_mask,
                                     bool quantize_cross_kv) const {
  mx::array hidden = RunDecoderBlocks(token_ids, start_position, encoder_states,
                                      caches, quantize_cross_kv);
  const int batch_size = hidden.shape(0);
  const int length = hidden.shape(1);
  const int width = hidden.shape(2);
  const int row_count = batch_size * logit_count;
  const std::string out_prefix(kOutputProjection);
  const bool can_fuse_head =
      UseWhisperMetalKernels() && row_count >= 1 && row_count <= 16 &&
      (hidden.dtype() == mx::float16 || hidden.dtype() == mx::bfloat16) &&
      (width % 256) == 0 && width <= 5120 &&
      checkpoint_.Has(out_prefix + ".scales") &&
      checkpoint_.Has(out_prefix + ".biases") &&
      suppression_mask.dtype() == mx::float32;
  if (can_fuse_head) {
    const omni_common::QuantizationConfig &quant =
        checkpoint_.Quantization(out_prefix);
    if ((quant.bits == 8 || quant.bits == 4) && quant.group_size == 64 &&
        quant.mode == "affine") {
      const mx::array sliced =
          mx::reshape(mx::slice(hidden, {0, length - logit_count, 0},
                                {batch_size, length, width}),
                      {row_count, width});
      if (row_count == 1) {
        return FusedLmHeadMaskArgmax(
            sliced, checkpoint_.Weight("decoder.ln.weight"),
            checkpoint_.Weight("decoder.ln.bias"), kLayerNormEpsilon,
            checkpoint_.Weight(out_prefix + ".weight"),
            checkpoint_.Weight(out_prefix + ".scales"),
            checkpoint_.Weight(out_prefix + ".biases"), suppression_mask,
            quant.bits);
      } else {
        const mx::array normed =
            checkpoint_.LayerNorm(sliced, "decoder.ln", kLayerNormEpsilon);
        return FusedLmHeadMaskArgmax(normed, std::nullopt, std::nullopt,
                                     kLayerNormEpsilon,
                                     checkpoint_.Weight(out_prefix + ".weight"),
                                     checkpoint_.Weight(out_prefix + ".scales"),
                                     checkpoint_.Weight(out_prefix + ".biases"),
                                     suppression_mask, quant.bits);
      }
    } else {
    }
  } else {
  }
  hidden = checkpoint_.LayerNorm(hidden, "decoder.ln", kLayerNormEpsilon);
  const mx::array rows =
      mx::reshape(mx::slice(hidden, {0, length - logit_count, 0},
                            {batch_size, length, width}),
                  {row_count, width});
  const mx::array logits =
      checkpoint_.Has(out_prefix + ".weight")
          ? checkpoint_.Linear(rows, out_prefix)
          : mx::matmul(rows, mx::transpose(checkpoint_.Weight(
                                 "decoder.token_embedding.weight")));
  return mx::argmax(mx::add(mx::astype(logits, mx::float32), suppression_mask),
                    -1);
}

void KeepCacheRows(std::vector<DecoderLayerCache> &caches,
                   const mx::array &rows) {
  for (auto &cache : caches) {
    cache.self_attention.KeepRows(rows);
    if (cache.cross_keys.has_value()) {
      cache.cross_keys = mx::take(*cache.cross_keys, rows, 0);
      cache.cross_values = mx::take(*cache.cross_values, rows, 0);
    } else {
    }
    if (cache.cross_kv_int8.has_value()) {
      cache.cross_kv_int8->key_int8 =
          mx::take(cache.cross_kv_int8->key_int8, rows, 0);
      cache.cross_kv_int8->key_scales =
          mx::take(cache.cross_kv_int8->key_scales, rows, 0);
      cache.cross_kv_int8->value_int8 =
          mx::take(cache.cross_kv_int8->value_int8, rows, 0);
      cache.cross_kv_int8->value_scales =
          mx::take(cache.cross_kv_int8->value_scales, rows, 0);
    } else {
    }
  }
}

void TruncateCaches(std::vector<DecoderLayerCache> &caches, int token_count) {
  for (auto &cache : caches) {
    cache.self_attention.Trim(
        std::max(0, cache.self_attention.offset() - token_count));
  }
}

} // namespace whisper
