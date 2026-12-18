// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_model.h"
#include "common/kv_cache.h"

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

bool UseAudioMetalKernels() {
  return mx::default_device().type == mx::Device::DeviceType::gpu;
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

  fused_audio_qkv_.reserve(audio_.encoder_layers);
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
    mx::eval({weight, bias});
    checkpoint_.EraseLinear(q_prefix);
    checkpoint_.EraseLinear(k_prefix);
    checkpoint_.EraseLinear(v_prefix);
    fused_audio_qkv_.push_back({std::move(weight), std::move(bias)});
  }
}

mx::array Qwen3ASR::Conv2dGelu(const mx::array &x,
                               const std::string &prefix) const {
  const mx::array conv_out =
      mx::conv2d(x, checkpoint_.Weight(prefix + ".weight"), {2, 2}, {1, 1});
  return ApplyBiasGelu(conv_out, checkpoint_.Weight(prefix + ".bias"));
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

  const mx::array projected_attn =
      checkpoint_.Linear(attended_flat, prefix + ".self_attn.out_proj");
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

  return mx::add(hidden,
                 checkpoint_.Linear(omni_common::Gelu(checkpoint_.Linear(
                                        mlp_input, prefix + ".fc1")),
                                    prefix + ".fc2"));
}

mx::array Qwen3ASR::EncodeAudio(const mx::array &mel, AudioLayout layout,
                                bool has_earlier_chunks) const {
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
  mx::array x = checkpoint_.Linear(conv_blocks.size() == 1
                                       ? conv_blocks[0]
                                       : mx::concatenate(conv_blocks, 0),
                                   "audio_tower.conv_out");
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
  return checkpoint_.Linear(
      omni_common::Gelu(checkpoint_.Linear(hidden_states, "audio_tower.proj1")),
      "audio_tower.proj2");
}

mx::array Qwen3ASR::EmbedTokens(const mx::array &ids) const {
  return decoder_.EmbedTokens(ids);
}

mx::array Qwen3ASR::Decode(const mx::array &embeddings,
                           std::vector<KVCache> &caches) const {
  return decoder_.LastLogits(decoder_.Forward(embeddings, caches));
}

std::vector<KVCache> Qwen3ASR::NewCaches() const {
  return decoder_.NewCaches();
}

int Qwen3ASR::WindowFrameCount() const {
  const int chunk_frame_count = audio_.n_window * 2;
  return std::max(1, audio_.n_window_infer / chunk_frame_count) *
         chunk_frame_count;
}

} // namespace qwen3_asr
