// SPDX-License-Identifier: Apache-2.0
#include "common/dflash_draft.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;

constexpr int kTargetLayers = 2;
constexpr int kDraftLayers = 1;
constexpr int kHeads = 2;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 8;
constexpr int kHiddenSize = kHeads * kHeadDim;
constexpr int kIntermediateSize = 32;
constexpr int kVocabSize = 32;
constexpr int kBlockSize = 4;
constexpr int kMaskTokenId = 0;
constexpr float kRmsNormEps = 1e-6f;
constexpr float kRopeTheta = 10000.0f;
constexpr float kMinLogitGap = 0.02f;

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

std::string FormatTokens(const std::vector<int> &tokens) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (i > 0) {
      out << ", ";
    } else {
    }
    out << tokens[i];
  }
  out << "]";
  return out.str();
}

void RequireTokensEqual(const std::vector<int> &actual,
                        const std::vector<int> &expected,
                        std::string_view label) {
  if (actual != expected) {
    throw std::runtime_error(std::string(label) + ": got tokens " +
                             FormatTokens(actual) + ", expected " +
                             FormatTokens(expected));
  } else {
  }
}

void RequireClose(const mx::array &actual, const mx::array &expected,
                  float atol, std::string_view label) {
  if (actual.shape() != expected.shape()) {
    throw std::runtime_error(std::string(label) + ": shape mismatch");
  } else {
  }
  const mx::array diff = mx::max(mx::abs(mx::subtract(
      mx::astype(actual, mx::float32), mx::astype(expected, mx::float32))));
  mx::eval(diff);
  const float max_diff = diff.item<float>();
  if (!(max_diff <= atol)) {
    throw std::runtime_error(std::string(label) + ": max abs diff " +
                             std::to_string(max_diff) + " exceeds " +
                             std::to_string(atol));
  } else {
  }
}

mx::array RandomMatrix(std::mt19937 &rng, const mx::Shape &shape, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  size_t count = 1;
  for (int dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  std::vector<float> values(count);
  for (float &v : values) {
    v = dist(rng);
  }
  return mx::array(values.data(), shape, mx::float32);
}

mx::array NormWeights(std::mt19937 &rng, int size) {
  std::uniform_real_distribution<float> dist(0.8f, 1.2f);
  std::vector<float> values(static_cast<size_t>(size));
  for (float &v : values) {
    v = dist(rng);
  }
  return mx::array(values.data(), {size}, mx::float32);
}

void AddQwen3Layers(omni_common::WeightMap &weights, std::mt19937 &rng,
                    int num_layers, float weight_scale) {
  for (int layer = 0; layer < num_layers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer);
    weights.emplace(prefix + ".input_layernorm.weight",
                    NormWeights(rng, kHiddenSize));
    weights.emplace(prefix + ".post_attention_layernorm.weight",
                    NormWeights(rng, kHiddenSize));
    weights.emplace(
        prefix + ".self_attn.q_proj.weight",
        RandomMatrix(rng, {kHeads * kHeadDim, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".self_attn.k_proj.weight",
        RandomMatrix(rng, {kKvHeads * kHeadDim, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".self_attn.v_proj.weight",
        RandomMatrix(rng, {kKvHeads * kHeadDim, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".self_attn.o_proj.weight",
        RandomMatrix(rng, {kHiddenSize, kHeads * kHeadDim}, weight_scale));
    weights.emplace(prefix + ".self_attn.q_norm.weight",
                    NormWeights(rng, kHeadDim));
    weights.emplace(prefix + ".self_attn.k_norm.weight",
                    NormWeights(rng, kHeadDim));
    weights.emplace(
        prefix + ".mlp.gate_proj.weight",
        RandomMatrix(rng, {kIntermediateSize, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".mlp.up_proj.weight",
        RandomMatrix(rng, {kIntermediateSize, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".mlp.down_proj.weight",
        RandomMatrix(rng, {kHiddenSize, kIntermediateSize}, weight_scale));
  }
}

omni_common::Qwen3DecoderConfig MakeDecoderConfig(int num_layers) {
  omni_common::Qwen3DecoderConfig config;
  config.num_hidden_layers = num_layers;
  config.num_attention_heads = kHeads;
  config.num_key_value_heads = kKvHeads;
  config.head_dim = kHeadDim;
  config.rms_norm_eps = kRmsNormEps;
  config.rope_theta = kRopeTheta;
  config.has_query_key_norm = true;
  config.traditional_rope = false;
  config.hidden_size = kHiddenSize;
  config.vocab_size = kVocabSize;
  return config;
}

omni_common::Checkpoint MakeRandomTargetCheckpoint(uint32_t seed) {
  std::mt19937 rng(seed);
  omni_common::WeightMap weights;
  weights.emplace("embed_tokens.weight",
                  RandomMatrix(rng, {kVocabSize, kHiddenSize}, 0.6f));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  AddQwen3Layers(weights, rng, kTargetLayers, 0.35f);
  weights.emplace("output_projection.weight",
                  RandomMatrix(rng, {kVocabSize, kHiddenSize}, 0.6f));
  return omni_common::Checkpoint(std::move(weights), nlohmann::json::object());
}

omni_common::Checkpoint MakeRepeatingTargetCheckpoint(uint32_t seed,
                                                      int repeat_token) {
  constexpr int kDominantChannel = 0;
  constexpr float kDominantEmbedding = 2.5f;
  constexpr float kDominantProjection = 8.0f;

  std::mt19937 rng(seed);
  omni_common::WeightMap weights;
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  AddQwen3Layers(weights, rng, kTargetLayers, 0.35f);

  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> embed_vals(static_cast<size_t>(kVocabSize * kHiddenSize));
  for (int t = 0; t < kVocabSize; ++t) {
    for (int d = 0; d < kHiddenSize; ++d) {
      embed_vals[static_cast<size_t>(t * kHiddenSize + d)] =
          (d == kDominantChannel) ? kDominantEmbedding : dist(rng);
    }
  }
  weights.emplace(
      "embed_tokens.weight",
      mx::array(embed_vals.data(), {kVocabSize, kHiddenSize}, mx::float32));

  std::vector<float> proj_vals(static_cast<size_t>(kVocabSize * kHiddenSize),
                               0.0f);
  for (int t = 0; t < kVocabSize; ++t) {
    for (int d = 0; d < kHiddenSize; ++d) {
      proj_vals[static_cast<size_t>(t * kHiddenSize + d)] = dist(rng) * 0.1f;
    }
  }
  proj_vals[static_cast<size_t>(repeat_token * kHiddenSize +
                                kDominantChannel)] = kDominantProjection;
  weights.emplace(
      "output_projection.weight",
      mx::array(proj_vals.data(), {kVocabSize, kHiddenSize}, mx::float32));
  return omni_common::Checkpoint(std::move(weights), nlohmann::json::object());
}

struct TargetModel {
  explicit TargetModel(uint32_t seed)
      : checkpoint(MakeRandomTargetCheckpoint(seed)),
        decoder(checkpoint, "", MakeDecoderConfig(kTargetLayers)) {}

  TargetModel(uint32_t seed, int repeat_token)
      : checkpoint(MakeRepeatingTargetCheckpoint(seed, repeat_token)),
        decoder(checkpoint, "", MakeDecoderConfig(kTargetLayers)) {}

  TargetModel(const TargetModel &) = delete;
  TargetModel &operator=(const TargetModel &) = delete;

  omni_common::Checkpoint checkpoint;
  omni_common::Qwen3Decoder decoder;
};

class TempDir {
public:
  explicit TempDir(std::string_view tag) {
    static std::atomic<int> counter{0};
    path_ = std::filesystem::temp_directory_path() /
            ("sglang_omni_dflash_test_" + std::string(tag) + "_" +
             std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;

  const std::filesystem::path &path() const { return path_; }

private:
  std::filesystem::path path_;
};

omni_common::DFlashDraft MakeConstantDraft(
    const omni_common::Qwen3Decoder &target, int proposed_token_id,
    int block_size, uint32_t seed,
    omni_common::DraftPolicy policy = omni_common::DraftPolicy::kFixed) {
  TempDir dir("draft");
  const nlohmann::json config = {
      {"block_size", block_size},
      {"mask_token_id", kMaskTokenId},
      {"draft_vocab_size", 1},
      {"aux_hidden_state_layer_ids", {0, 1}},
      {"sample_from_anchor", false},
      {"sliding_window_non_causal", false},
      {"transformer_layer_config",
       {
           {"num_hidden_layers", kDraftLayers},
           {"num_attention_heads", kHeads},
           {"num_key_value_heads", kKvHeads},
           {"head_dim", kHeadDim},
           {"hidden_size", kHiddenSize},
           {"vocab_size", kVocabSize},
           {"rms_norm_eps", kRmsNormEps},
           {"rope_theta", kRopeTheta},
       }},
  };
  {
    std::ofstream out(dir.path() / "config.json");
    out << config.dump(2);
  }

  std::mt19937 rng(seed);
  std::unordered_map<std::string, mx::array> weights;
  weights.emplace("fc.weight",
                  RandomMatrix(rng, {kHiddenSize, 2 * kHiddenSize}, 0.3f));
  weights.emplace("hidden_norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("lm_head.weight", RandomMatrix(rng, {1, kHiddenSize}, 0.4f));
  const int32_t d2t_value = static_cast<int32_t>(proposed_token_id);
  weights.emplace("d2t", mx::array(&d2t_value, {1}, mx::int32));
  AddQwen3Layers(weights, rng, kDraftLayers, 0.3f);

  mx::save_safetensors((dir.path() / "model.safetensors").string(), weights);

  omni_common::DraftOptions options;
  options.directory = dir.path();
  options.policy = policy;
  return omni_common::DFlashDraft(options, target.config());
}

mx::array PromptEmbeddings(const omni_common::Qwen3Decoder &target,
                           const std::vector<int> &prompt_ids) {
  const mx::array ids(prompt_ids.data(),
                      {1, static_cast<int>(prompt_ids.size())}, mx::int32);
  mx::array embeddings = target.EmbedTokens(ids);
  mx::eval(embeddings);
  return embeddings;
}

void RequireLogitMargin(const mx::array &logits, int step,
                        std::string_view label) {
  mx::eval(logits);
  const float *data = logits.data<float>();
  float top1 = -INFINITY;
  float top2 = -INFINITY;
  for (int i = 0; i < logits.shape(0); ++i) {
    const float v = data[i];
    if (v > top1) {
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    } else {
    }
  }
  const float gap = top1 - top2;
  if (!(gap >= kMinLogitGap)) {
    throw std::runtime_error(
        std::string(label) + ": fixture near-tie at plain step " +
        std::to_string(step) + " (top-1/top-2 logit gap " +
        std::to_string(gap) + " < " + std::to_string(kMinLogitGap) + ")");
  } else {
  }
}

std::vector<int> RunPlainDecode(const omni_common::Qwen3Decoder &target,
                                const mx::array &embeddings, int max_new_tokens,
                                std::string_view label) {
  std::vector<omni_common::KVCache> margin_caches = target.NewCaches();
  mx::array step_hidden = target.Forward(embeddings, margin_caches);
  std::vector<int> margin_tokens;
  margin_tokens.reserve(static_cast<size_t>(max_new_tokens));
  for (int step = 0; step < max_new_tokens; ++step) {
    const mx::array logits = target.LastLogits(step_hidden);
    RequireLogitMargin(logits, step, label);
    const int token_id = static_cast<int>(mx::argmax(logits).item<uint32_t>());
    margin_tokens.push_back(token_id);
    if (step + 1 < max_new_tokens) {
      const mx::array tok(&token_id, {1, 1}, mx::int32);
      step_hidden = target.Forward(target.EmbedTokens(tok), margin_caches);
    } else {
    }
  }

  std::vector<omni_common::KVCache> caches = target.NewCaches();
  const mx::array hidden = target.Forward(embeddings, caches);
  mx::array next_token = mx::argmax(target.LastLogits(hidden));
  std::vector<int> tokens;
  const std::atomic<bool> cancel{false};
  target.DecodePlain(
      next_token, caches, 1.0f,
      [&](int token_id) {
        tokens.push_back(token_id);
        return static_cast<int>(tokens.size()) >= max_new_tokens;
      },
      cancel);
  RequireTokensEqual(tokens, margin_tokens,
                     std::string(label) + " DecodePlain parity");
  return tokens;
}

void VerifyCaches(const omni_common::Qwen3Decoder &target,
                  const omni_common::DFlashDraft &draft,
                  const mx::array &full_prompt_embeddings,
                  const std::vector<int> &committed_tokens,
                  const std::vector<omni_common::KVCache> &target_caches,
                  const std::vector<omni_common::KVCache> &draft_caches,
                  int expected_offset, std::string_view label) {
  const int prompt_len = full_prompt_embeddings.shape(1);
  Require(static_cast<int>(target_caches.size()) == kTargetLayers,
          std::string(label) + ": unexpected target cache count");
  Require(static_cast<int>(draft_caches.size()) == kDraftLayers,
          std::string(label) + ": unexpected draft cache count");
  for (int layer = 0; layer < kTargetLayers; ++layer) {
    if (target_caches[layer].offset() != expected_offset) {
      throw std::runtime_error(
          std::string(label) + ": target cache layer " + std::to_string(layer) +
          " offset " + std::to_string(target_caches[layer].offset()) +
          " != expected " + std::to_string(expected_offset));
    } else {
    }
  }
  for (int layer = 0; layer < kDraftLayers; ++layer) {
    if (draft_caches[layer].offset() != expected_offset) {
      throw std::runtime_error(
          std::string(label) + ": draft cache layer " + std::to_string(layer) +
          " offset " + std::to_string(draft_caches[layer].offset()) +
          " != expected " + std::to_string(expected_offset));
    } else {
    }
  }
  const int cached_generated = expected_offset - prompt_len;
  Require(cached_generated >= 0 &&
              cached_generated <= static_cast<int>(committed_tokens.size()),
          std::string(label) + ": invalid cached_generated count");
  mx::array reference_embeddings = full_prompt_embeddings;
  if (cached_generated > 0) {
    const mx::array cached_ids(committed_tokens.data(), {1, cached_generated},
                               mx::int32);
    reference_embeddings = mx::concatenate(
        {full_prompt_embeddings, target.EmbedTokens(cached_ids)}, 1);
  } else {
  }
  auto expected_target_caches = target.NewCaches();
  auto expected_draft_caches = draft.NewCaches();
  draft.Prefill(target, reference_embeddings, expected_target_caches,
                expected_draft_caches);
  for (int layer = 0; layer < kTargetLayers; ++layer) {
    const auto [actual_k, actual_v] = target_caches[layer].Filled();
    const auto [expected_k, expected_v] =
        expected_target_caches[layer].Filled();
    RequireClose(actual_k, expected_k, 1e-4f,
                 std::string(label) + " target layer " + std::to_string(layer) +
                     " keys");
    RequireClose(actual_v, expected_v, 1e-4f,
                 std::string(label) + " target layer " + std::to_string(layer) +
                     " values");
  }
  for (int layer = 0; layer < kDraftLayers; ++layer) {
    const auto [actual_k, actual_v] = draft_caches[layer].Filled();
    const auto [expected_k, expected_v] = expected_draft_caches[layer].Filled();
    RequireClose(actual_k, expected_k, 1e-4f,
                 std::string(label) + " draft layer " + std::to_string(layer) +
                     " keys");
    RequireClose(actual_v, expected_v, 1e-4f,
                 std::string(label) + " draft layer " + std::to_string(layer) +
                     " values");
  }
}

int PickAbsentToken(const std::vector<int> &tokens) {
  for (int id = 1; id < kVocabSize; ++id) {
    bool found = false;
    for (int t : tokens) {
      if (t == id) {
        found = true;
        break;
      } else {
      }
    }
    if (!found) {
      return id;
    } else {
    }
  }
  throw std::runtime_error("no absent token id found");
}

void TestRejectedRounds() {
  const TargetModel model(106);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, embeddings, kMaxNewTokens, "rejected rounds");
  const int never_id = PickAbsentToken(plain);
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, never_id, kBlockSize, 201);

  std::vector<int> committed;
  auto caches = model.decoder.NewCaches();
  auto draft_caches = draft.NewCaches();
  const std::atomic<bool> cancel{false};
  const omni_common::DraftStatistics stats = draft.Decode(
      model.decoder, embeddings, {}, kMaxNewTokens, 0,
      [&](int token_id) {
        committed.push_back(token_id);
        return static_cast<int>(committed.size()) >= kMaxNewTokens;
      },
      cancel, caches, draft_caches);

  RequireTokensEqual(committed, plain, "rejected rounds");
  Require(stats.accepted_token_count == 0,
          "rejected rounds must accept 0 proposals");
  Require(stats.verify_round_count == kMaxNewTokens - 1,
          "rejected rounds must run one verify round per post-anchor token");
  // note (BenYao21): 7 rounds propose 3, then budget-clamped rounds 2, 1, 0.
  Require(stats.proposed_token_count == 24,
          "rejected rounds proposed_token_count must reflect budget clamping");
  VerifyCaches(model.decoder, draft, embeddings, committed, caches,
               draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "rejected rounds");

  std::vector<int> internal_committed;
  const omni_common::DraftStatistics internal_stats = draft.Decode(
      model.decoder, embeddings, kMaxNewTokens, 0,
      [&](int token_id) {
        internal_committed.push_back(token_id);
        return static_cast<int>(internal_committed.size()) >= kMaxNewTokens;
      },
      cancel);
  RequireTokensEqual(internal_committed, plain,
                     "rejected rounds (internal caches)");
  Require(internal_stats.verify_round_count == stats.verify_round_count &&
              internal_stats.proposed_token_count ==
                  stats.proposed_token_count &&
              internal_stats.accepted_token_count == stats.accepted_token_count,
          "7-arg Decode must match 10-arg Decode statistics");
}

void TestAcceptedRounds() {
  constexpr int kRepeatToken = 5;
  const TargetModel model(102, kRepeatToken);
  const std::vector<int> prompt_ids = {2, 6, 11, 15, 3};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, embeddings, kMaxNewTokens, "accepted rounds");
  for (int token_id : plain) {
    Require(token_id == kRepeatToken,
            "repeating target must greedily emit kRepeatToken");
  }

  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, kRepeatToken, kBlockSize, 202);
  std::vector<int> committed;
  auto caches = model.decoder.NewCaches();
  auto draft_caches = draft.NewCaches();
  const std::atomic<bool> cancel{false};
  const omni_common::DraftStatistics stats = draft.Decode(
      model.decoder, embeddings, {}, kMaxNewTokens, 0,
      [&](int token_id) {
        committed.push_back(token_id);
        return static_cast<int>(committed.size()) >= kMaxNewTokens;
      },
      cancel, caches, draft_caches);

  RequireTokensEqual(committed, plain, "accepted rounds");
  // note (BenYao21): rounds commit 4, 4, then a budget-clamped 2 (1 + 1).
  Require(stats.verify_round_count == 3,
          "accepted rounds must finish in 3 verify rounds");
  Require(stats.proposed_token_count == 7,
          "accepted rounds must propose 3 + 3 + 1 = 7 tokens");
  Require(stats.accepted_token_count == 7,
          "accepted rounds must accept every proposed token");
  VerifyCaches(model.decoder, draft, embeddings, committed, caches,
               draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "accepted rounds");
}

void TestChunkedPrefill() {
  const TargetModel model(103);
  const std::vector<int> prompt_ids = {3, 8, 14, 2, 19, 5, 11};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 10;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, embeddings, kMaxNewTokens, "chunked prefill");
  Require(plain[1] != plain[2],
          "chunked-prefill fixture needs plain[1] != plain[2]");
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, plain[1], kBlockSize, 204);

  omni_common::DraftStatistics baseline_stats;
  bool has_baseline = false;
  for (int step : {0, 1, 2, 3, 6}) {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const std::atomic<bool> cancel{false};
    const omni_common::DraftStatistics stats = draft.Decode(
        model.decoder, embeddings, {}, kMaxNewTokens, step,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches);

    const std::string label = "chunked prefill step=" + std::to_string(step);
    RequireTokensEqual(committed, plain, label);
    if (!has_baseline) {
      Require(stats.accepted_token_count >= 1 &&
                  stats.accepted_token_count < stats.proposed_token_count,
              "mixed rounds must have both accepted and rejected proposals");
      Require(stats.verify_round_count >= 2,
              "mixed rounds must span multiple verify rounds");
      baseline_stats = stats;
      has_baseline = true;
    } else {
      Require(stats.verify_round_count == baseline_stats.verify_round_count &&
                  stats.proposed_token_count ==
                      baseline_stats.proposed_token_count &&
                  stats.accepted_token_count ==
                      baseline_stats.accepted_token_count,
              label + ": stats diverged from unchunked prefill");
    }
    VerifyCaches(
        model.decoder, draft, embeddings, committed, caches, draft_caches,
        static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1, label);
  }
}

void TestStopTokens() {
  const TargetModel model(101);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  const int prompt_len = static_cast<int>(prompt_ids.size());
  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, 8, "stop tokens");
  Require(plain[1] != plain[2],
          "stop-token fixture needs plain[1] != plain[2]");
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, plain[1], kBlockSize, 205);
  const std::atomic<bool> cancel{false};

  {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const auto stats = draft.Decode(
        model.decoder, embeddings, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return true;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0]}, "stop on prompt anchor");
    Require(stats.verify_round_count == 0,
            "stop on prompt anchor must not run a verify round");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches, prompt_len, "stop on prompt anchor");
  }

  {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const auto stats = draft.Decode(
        model.decoder, embeddings, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 2;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0], plain[1]},
                       "stop mid-block on accepted proposal");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 1,
            "stop mid-block must accept 1 proposal in 1 round");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches, prompt_len + 2,
                 "stop mid-block on accepted proposal");
  }

  {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const auto stats = draft.Decode(
        model.decoder, embeddings, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 3;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0], plain[1], plain[2]},
                       "stop on bonus token");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 1,
            "stop on bonus token must finish in 1 mixed round");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches, prompt_len + 2, "stop on bonus token");
  }

  {
    constexpr int kRepeatToken = 5;
    const TargetModel repeat_model(102, kRepeatToken);
    const mx::array repeat_emb =
        PromptEmbeddings(repeat_model.decoder, prompt_ids);
    const omni_common::DFlashDraft repeat_draft =
        MakeConstantDraft(repeat_model.decoder, kRepeatToken, kBlockSize, 206);
    std::vector<int> committed;
    auto caches = repeat_model.decoder.NewCaches();
    auto draft_caches = repeat_draft.NewCaches();
    const auto stats = repeat_draft.Decode(
        repeat_model.decoder, repeat_emb, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 3;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {kRepeatToken, kRepeatToken, kRepeatToken},
                       "stop mid-block all-accepted");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 2,
            "stop mid-block all-accepted must accept 2 proposals");
    VerifyCaches(repeat_model.decoder, repeat_draft, repeat_emb, committed,
                 caches, draft_caches, prompt_len + 3,
                 "stop mid-block all-accepted");
  }
}

void TestPrefillAndPromptGuesses() {
  const TargetModel model(104);
  const std::vector<int> prompt_ids = {4, 7, 1, 13, 9, 2, 16};
  const mx::array full_embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  const mx::array prefix_embeddings =
      mx::slice(full_embeddings, {0, 0, 0}, {1, 3, kHiddenSize});
  const mx::array suffix_embeddings =
      mx::slice(full_embeddings, {0, 3, 0}, {1, 7, kHiddenSize});
  constexpr int kMaxNewTokens = 10;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, full_embeddings, kMaxNewTokens, "prefill and guesses");
  const int wrong_id = PickAbsentToken(plain);
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, wrong_id, kBlockSize, 207);
  const std::atomic<bool> cancel{false};

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    draft.Prefill(model.decoder, prefix_embeddings, caches, draft_caches);
    Require(caches[0].offset() == 3 && draft_caches[0].offset() == 3,
            "Prefill must advance target and draft caches equally");

    const std::vector<int> guesses = {wrong_id, wrong_id, wrong_id};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    draft.Decode(
        model.decoder, suffix_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 0 && verified_guesses == 3,
            "all-rejected prompt guesses must report 0 accepted of 3 verified");
    RequireTokensEqual(committed, plain, "prefill + all-rejected guesses");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "prefill + all-rejected guesses");
  }

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    draft.Prefill(model.decoder, prefix_embeddings, caches, draft_caches);

    std::vector<int> guesses = {plain[0], plain[1], wrong_id, plain[3],
                                plain[4], plain[5], plain[6], plain[7]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    const auto stats = draft.Decode(
        model.decoder, suffix_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 2 &&
                verified_guesses == static_cast<int>(guesses.size()),
            "partially-accepted prompt guesses must report 2 accepted");
    Require(stats.verify_round_count < kMaxNewTokens - 3,
            "realigned guesses must reduce draft verify rounds");
    RequireTokensEqual(committed, plain,
                       "prefill + partially-accepted guesses");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "prefill + partially-accepted guesses");
  }

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const std::vector<int> guesses = {plain[0], plain[1], plain[2], plain[3]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    const auto stats = draft.Decode(
        model.decoder, full_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 2;
        },
        cancel, caches, draft_caches, &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 2 && verified_guesses == 4,
            "stop-on-guess must report 2 accepted of 4 verified");
    Require(stats.verify_round_count == 0,
            "stop-on-guess must not enter verify rounds");
    RequireTokensEqual(committed, {plain[0], plain[1]}, "stop on prompt guess");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches, static_cast<int>(prompt_ids.size()) + 2,
                 "stop on prompt guess");
  }

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const std::vector<int> guesses = {plain[0], plain[1], plain[2]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    const auto stats = draft.Decode(
        model.decoder, full_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 3 && verified_guesses == 3,
            "all-accepted prompt guesses must report 3 accepted of 3 verified");
    Require(stats.verify_round_count > 0,
            "all-accepted prompt guesses must continue into draft rounds");
    RequireTokensEqual(committed, plain, "all-accepted prompt guesses");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "all-accepted prompt guesses");
  }
}

void TestAdaptiveProbeResumes() {
  const TargetModel model(108);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 20;
  constexpr int kPlainProbeTokenCount = 5;
  // note (wilsonzheng0327): with no plain timing stored the backoff probes
  // after its ninth round, and rejected rounds commit a token each, so the
  // probe's tokens follow the first ten. Slow commits there make plain
  // decoding measure slower than the draft, which then resumes.
  constexpr size_t kTokensBeforeProbe = 10;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, embeddings, kMaxNewTokens, "adaptive probe");
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, PickAbsentToken(plain), kBlockSize, 208,
                        omni_common::DraftPolicy::kAdaptive);
  std::vector<int> committed;
  auto caches = model.decoder.NewCaches();
  auto draft_caches = draft.NewCaches();
  const std::atomic<bool> cancel{false};
  const omni_common::DraftStatistics stats = draft.Decode(
      model.decoder, embeddings, {}, kMaxNewTokens, 0,
      [&](int token_id) {
        committed.push_back(token_id);
        if (committed.size() > kTokensBeforeProbe) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else {
        }
        return static_cast<int>(committed.size()) >= kMaxNewTokens;
      },
      cancel, caches, draft_caches);

  RequireTokensEqual(committed, plain, "adaptive probe");
  Require(stats.verify_round_count == kMaxNewTokens - 1 - kPlainProbeTokenCount,
          "the draft must resume after the probe, one round per token");
  VerifyCaches(model.decoder, draft, embeddings, committed, caches,
               draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "adaptive probe");
}

// One sequence of a batched decode: its prompt, its token budget, and the
// committed token count its commit stops at.
struct BatchRowCase {
  std::vector<int> prompt_ids;
  int max_new_tokens;
  int stop_token_count;
};

// Requires every layer of actual to hold the first positions of expected's, all
// of them when is_whole.
void RequireCachePrefix(const std::vector<omni_common::KVCache> &actual,
                        const std::vector<omni_common::KVCache> &expected,
                        bool is_whole, const std::string &label) {
  Require(actual.size() == expected.size(), label + ": cache count differs");
  for (size_t layer = 0; layer < actual.size(); ++layer) {
    const std::string layer_label = label + " layer " + std::to_string(layer);
    const int length = actual[layer].offset();
    Require(is_whole ? length == expected[layer].offset()
                     : length <= expected[layer].offset(),
            layer_label + ": holds " + std::to_string(length) + " of " +
                std::to_string(expected[layer].offset()) + " positions");
    const auto first = [&](const mx::array &heads) {
      return mx::slice(
          heads, {0, 0, 0, 0},
          {heads.shape(0), heads.shape(1), length, heads.shape(3)});
    };
    const auto [actual_keys, actual_values] = actual[layer].Filled();
    const auto [expected_keys, expected_values] = expected[layer].Filled();
    RequireClose(actual_keys, first(expected_keys), 1e-4f,
                 layer_label + " keys");
    RequireClose(actual_values, first(expected_values), 1e-4f,
                 layer_label + " values");
  }
}

// Each row of DecodeGreedyBatch commits the tokens, reports the statistics and
// finishes with the target caches Decode leaves for the same sequence, and the
// first positions of its draft caches, which then go.
void RequireBatchMatchesSerial(const TargetModel &model,
                               const omni_common::DFlashDraft &draft,
                               const std::vector<BatchRowCase> &cases,
                               std::string_view label) {
  const std::atomic<bool> cancel{false};
  std::vector<mx::array> embeddings;
  std::vector<std::vector<int>> serial_tokens(cases.size());
  std::vector<omni_common::DraftStatistics> serial_statistics;
  std::vector<std::vector<omni_common::KVCache>> serial_caches;
  std::vector<std::vector<omni_common::KVCache>> serial_draft_caches;
  std::vector<omni_common::DraftSequence> sequences;
  for (size_t i = 0; i < cases.size(); ++i) {
    embeddings.push_back(PromptEmbeddings(model.decoder, cases[i].prompt_ids));
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    serial_statistics.push_back(draft.Decode(
        model.decoder, embeddings[i], {}, cases[i].max_new_tokens, 0,
        [&](int token_id) {
          serial_tokens[i].push_back(token_id);
          return static_cast<int>(serial_tokens[i].size()) >=
                 cases[i].stop_token_count;
        },
        cancel, caches, draft_caches));
    VerifyCaches(model.decoder, draft, embeddings[i], serial_tokens[i], caches,
                 draft_caches, caches[0].offset(),
                 std::string(label) + " serial row " + std::to_string(i));
    serial_caches.push_back(std::move(caches));
    serial_draft_caches.push_back(std::move(draft_caches));

    auto batch_caches = model.decoder.NewCaches();
    auto batch_draft_caches = draft.NewCaches();
    const mx::array first_token =
        mx::argmax(model.decoder.LastLogits(draft.Prefill(
            model.decoder, embeddings[i], batch_caches, batch_draft_caches)));
    sequences.push_back(
        {{std::move(batch_caches), embeddings[i].shape(1), first_token},
         std::move(batch_draft_caches),
         cases[i].max_new_tokens});
  }

  std::vector<std::vector<int>> batch_tokens(cases.size());
  std::vector<std::optional<omni_common::DraftStatistics>> batch_statistics(
      cases.size());
  draft.DecodeGreedyBatch(
      model.decoder, sequences,
      [&](size_t i, int token_id) {
        Require(!batch_statistics[i].has_value(),
                std::string(label) + ": a finished row took another token");
        batch_tokens[i].push_back(token_id);
        return static_cast<int>(batch_tokens[i].size()) >=
               cases[i].stop_token_count;
      },
      [&](size_t i, const omni_common::DraftStatistics &statistics) {
        const std::string row_label =
            std::string(label) + " row " + std::to_string(i);
        Require(!batch_statistics[i].has_value(),
                row_label + ": finished twice");
        batch_statistics[i] = statistics;
        RequireCachePrefix(sequences[i].target.caches, serial_caches[i], true,
                           row_label + " target");
        RequireCachePrefix(sequences[i].draft_caches, serial_draft_caches[i],
                           false, row_label + " draft");
      });

  for (size_t i = 0; i < cases.size(); ++i) {
    const std::string row_label =
        std::string(label) + " row " + std::to_string(i);
    Require(batch_statistics[i].has_value(), row_label + ": never finished");
    RequireTokensEqual(batch_tokens[i], serial_tokens[i], row_label);
    Require(batch_statistics[i]->verify_round_count ==
                    serial_statistics[i].verify_round_count &&
                batch_statistics[i]->proposed_token_count ==
                    serial_statistics[i].proposed_token_count &&
                batch_statistics[i]->accepted_token_count ==
                    serial_statistics[i].accepted_token_count,
            row_label + ": statistics differ from Decode's");
    Require(sequences[i].target.caches.empty() &&
                sequences[i].draft_caches.empty(),
            row_label + ": caches kept after the row finished");
  }
}

void TestBatchedRows() {
  {
    const TargetModel model(106);
    const std::vector<BatchRowCase> cases = {
        {{1, 4, 9, 12, 7}, 11, 11},
        {{3, 8, 14, 2, 19, 5, 11}, 6, 6},
        {{2, 6}, 9, 4},
    };
    std::vector<int> plain_tokens;
    for (const BatchRowCase &row_case : cases) {
      const std::vector<int> plain = RunPlainDecode(
          model.decoder, PromptEmbeddings(model.decoder, row_case.prompt_ids),
          row_case.max_new_tokens, "batched rejected rounds");
      plain_tokens.insert(plain_tokens.end(), plain.begin(), plain.end());
    }
    const omni_common::DFlashDraft draft = MakeConstantDraft(
        model.decoder, PickAbsentToken(plain_tokens), kBlockSize, 208);
    RequireBatchMatchesSerial(model, draft, cases, "batched rejected rounds");
  }
  {
    constexpr int kRepeatToken = 5;
    const TargetModel model(102, kRepeatToken);
    const omni_common::DFlashDraft draft =
        MakeConstantDraft(model.decoder, kRepeatToken, kBlockSize, 209);
    // The last row's budget leaves its one round the anchor alone.
    RequireBatchMatchesSerial(model, draft,
                              {
                                  {{2, 6, 11, 15, 3}, 11, 11},
                                  {{4, 7, 1}, 16, 3},
                                  {{9, 1, 13, 5, 2, 8}, 2, 2},
                              },
                              "batched accepted rounds");
  }
}

void AddQuantized4BitLinear(omni_common::WeightMap &weights, std::mt19937 &rng,
                            const std::string &prefix, int out_features,
                            int in_features, float scale) {
  const mx::array fp = mx::astype(
      RandomMatrix(rng, {out_features, in_features}, scale), mx::bfloat16);
  const auto quantized = mx::quantize(fp, 64, 4);
  weights.emplace(prefix + ".weight", quantized[0]);
  weights.emplace(prefix + ".scales", quantized[1]);
  weights.emplace(prefix + ".biases", quantized[2]);
}

void VerifyPlainBatchMatchesSerial(
    const omni_common::Qwen3Decoder &decoder,
    const std::vector<std::pair<std::vector<int>, int>> &cases,
    std::string_view label) {
  std::vector<std::vector<int>> expected(cases.size());
  std::vector<omni_common::PrefilledSequence> sequences;
  sequences.reserve(cases.size());
  for (size_t i = 0; i < cases.size(); ++i) {
    const mx::array prompt = PromptEmbeddings(decoder, cases[i].first);
    expected[i] =
        RunPlainDecode(decoder, prompt, cases[i].second,
                       std::string(label) + " serial " + std::to_string(i));
    std::vector<omni_common::KVCache> caches = decoder.NewCaches();
    const mx::array first_token =
        decoder.ArgmaxLastLogits(decoder.Forward(prompt, caches));
    sequences.push_back({std::move(caches), prompt.shape(1), first_token});
  }

  std::vector<std::vector<int>> actual(cases.size());
  std::vector<bool> finished(cases.size(), false);
  decoder.DecodeGreedyBatch(sequences, [&](size_t index, int token_id) {
    Require(!finished[index],
            std::string(label) + ": finished row received extra token");
    actual[index].push_back(token_id);
    const bool done =
        static_cast<int>(actual[index].size()) >= cases[index].second;
    if (done) {
      finished[index] = true;
    } else {
    }
    return done;
  });

  for (size_t i = 0; i < cases.size(); ++i) {
    Require(finished[i],
            std::string(label) + " row " + std::to_string(i) + " unfinished");
    RequireTokensEqual(actual[i], expected[i],
                       std::string(label) + " row " + std::to_string(i));
  }
}

void TestPlainDecodeGreedyBatchCompaction() {
  {
    const TargetModel model(117);
    std::vector<omni_common::PrefilledSequence> empty;
    model.decoder.DecodeGreedyBatch(empty, [](size_t, int) {
      throw std::runtime_error("empty batch invoked accept");
      return true;
    });
    VerifyPlainBatchMatchesSerial(model.decoder,
                                  {
                                      {{1, 5}, 2},
                                      {{3, 8, 14, 2, 19, 5, 11}, 9},
                                      {{2, 6, 4}, 1},
                                      {{9, 1, 13, 7, 3}, 14},
                                  },
                                  "fp32 plain batch compaction");
  }

  {
    constexpr int kQLayers = 2;
    constexpr int kQHeads = 8;
    constexpr int kQKvHeads = 8;
    constexpr int kQHeadDim = 128;
    constexpr int kQHidden = kQHeads * kQHeadDim;
    constexpr int kQIntermediate = 1024;
    constexpr int kQVocab = 160;

    std::mt19937 rng(314);
    omni_common::WeightMap weights;
    weights.emplace(
        "embed_tokens.weight",
        mx::astype(RandomMatrix(rng, {kQVocab, kQHidden}, 0.4f), mx::bfloat16));
    weights.emplace("norm.weight",
                    mx::astype(NormWeights(rng, kQHidden), mx::bfloat16));
    AddQuantized4BitLinear(weights, rng, "output_projection", kQVocab, kQHidden,
                           0.35f);
    for (int layer = 0; layer < kQLayers; ++layer) {
      const std::string prefix = "layers." + std::to_string(layer);
      weights.emplace(prefix + ".input_layernorm.weight",
                      mx::astype(NormWeights(rng, kQHidden), mx::bfloat16));
      weights.emplace(prefix + ".post_attention_layernorm.weight",
                      mx::astype(NormWeights(rng, kQHidden), mx::bfloat16));
      weights.emplace(prefix + ".self_attn.q_norm.weight",
                      mx::astype(NormWeights(rng, kQHeadDim), mx::bfloat16));
      weights.emplace(prefix + ".self_attn.k_norm.weight",
                      mx::astype(NormWeights(rng, kQHeadDim), mx::bfloat16));
      AddQuantized4BitLinear(weights, rng, prefix + ".self_attn.q_proj",
                             kQHeads * kQHeadDim, kQHidden, 0.25f);
      AddQuantized4BitLinear(weights, rng, prefix + ".self_attn.k_proj",
                             kQKvHeads * kQHeadDim, kQHidden, 0.25f);
      AddQuantized4BitLinear(weights, rng, prefix + ".self_attn.v_proj",
                             kQKvHeads * kQHeadDim, kQHidden, 0.25f);
      AddQuantized4BitLinear(weights, rng, prefix + ".self_attn.o_proj",
                             kQHidden, kQHeads * kQHeadDim, 0.25f);
      AddQuantized4BitLinear(weights, rng, prefix + ".mlp.gate_proj",
                             kQIntermediate, kQHidden, 0.25f);
      AddQuantized4BitLinear(weights, rng, prefix + ".mlp.up_proj",
                             kQIntermediate, kQHidden, 0.25f);
      AddQuantized4BitLinear(weights, rng, prefix + ".mlp.down_proj", kQHidden,
                             kQIntermediate, 0.25f);
    }

    const nlohmann::json config_json = {
        {"quantization", {{"group_size", 64}, {"bits", 4}}},
    };
    omni_common::Checkpoint checkpoint(std::move(weights), config_json);
    omni_common::Qwen3DecoderConfig dec_cfg;
    dec_cfg.num_hidden_layers = kQLayers;
    dec_cfg.num_attention_heads = kQHeads;
    dec_cfg.num_key_value_heads = kQKvHeads;
    dec_cfg.head_dim = kQHeadDim;
    dec_cfg.rms_norm_eps = kRmsNormEps;
    dec_cfg.rope_theta = kRopeTheta;
    dec_cfg.has_query_key_norm = true;
    dec_cfg.traditional_rope = false;
    dec_cfg.hidden_size = kQHidden;
    dec_cfg.vocab_size = kQVocab;
    omni_common::Qwen3Decoder qdecoder(checkpoint, "", dec_cfg);

    // Exercise M >= 32 single-pass 4-bit QMM prefill, M = 6 MMA verify
    // ArgmaxLogits, and 4 -> 3 -> 2 -> 1 dynamic batch compaction.
    std::vector<int> long_prompt(36);
    for (int i = 0; i < 36; ++i) {
      long_prompt[static_cast<size_t>(i)] = (i * 7 + 3) % kQVocab;
    }
    {
      std::vector<omni_common::KVCache> caches = qdecoder.NewCaches();
      const mx::array hidden =
          qdecoder.Forward(PromptEmbeddings(qdecoder, long_prompt), caches);
      const mx::array slice6 = mx::slice(hidden, {0, 30, 0}, {1, 36, kQHidden});
      const mx::array ref_ids = mx::argmax(qdecoder.Logits(slice6), -1);
      const mx::array got_ids = qdecoder.ArgmaxLogits(slice6);
      mx::eval({ref_ids, got_ids});
      for (int i = 0; i < 6; ++i) {
        Require(ref_ids.data<uint32_t>()[i] == got_ids.data<uint32_t>()[i],
                "4-bit ArgmaxLogits M=6 mismatch");
      }
    }

    VerifyPlainBatchMatchesSerial(qdecoder,
                                  {
                                      {{4, 11, 23}, 2},
                                      {long_prompt, 7},
                                      {{9, 17}, 1},
                                      {{1, 8, 15, 22, 29, 36}, 11},
                                  },
                                  "4-bit bf16 plain batch compaction");
  }
}

void AddQuantized8BitLinear(omni_common::WeightMap &weights, std::mt19937 &rng,
                            const std::string &prefix, int out_dim, int in_dim,
                            float scale) {
  const mx::array dense =
      mx::astype(RandomMatrix(rng, {out_dim, in_dim}, scale), mx::bfloat16);
  const auto parts = mx::quantize(dense, 64, 8);
  weights.emplace(prefix + ".weight", parts[0]);
  weights.emplace(prefix + ".scales", parts[1]);
  weights.emplace(prefix + ".biases", parts[2]);
}

void TestQuantized8BitGateUpMma() {
  constexpr int kLayers = 2;
  constexpr int kHeads = 8;
  constexpr int kKvHeads = 4;
  constexpr int kHeadDim = 128;
  constexpr int kHidden = kHeads * kHeadDim;
  constexpr int kIntermediate = 1024;
  constexpr int kVocab = 128;

  std::mt19937 rng(777);
  omni_common::WeightMap weights;
  weights.emplace(
      "embed_tokens.weight",
      mx::astype(RandomMatrix(rng, {kVocab, kHidden}, 0.4f), mx::bfloat16));
  weights.emplace("norm.weight",
                  mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  AddQuantized8BitLinear(weights, rng, "output_projection", kVocab, kHidden,
                         0.3f);
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer);
    weights.emplace(prefix + ".input_layernorm.weight",
                    mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
    weights.emplace(prefix + ".post_attention_layernorm.weight",
                    mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
    weights.emplace(prefix + ".self_attn.q_norm.weight",
                    mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
    weights.emplace(prefix + ".self_attn.k_norm.weight",
                    mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
    AddQuantized8BitLinear(weights, rng, prefix + ".self_attn.q_proj",
                           kHeads * kHeadDim, kHidden, 0.05f);
    AddQuantized8BitLinear(weights, rng, prefix + ".self_attn.k_proj",
                           kKvHeads * kHeadDim, kHidden, 0.05f);
    AddQuantized8BitLinear(weights, rng, prefix + ".self_attn.v_proj",
                           kKvHeads * kHeadDim, kHidden, 0.05f);
    AddQuantized8BitLinear(weights, rng, prefix + ".self_attn.o_proj", kHidden,
                           kHeads * kHeadDim, 0.05f);
    AddQuantized8BitLinear(weights, rng, prefix + ".mlp.gate_proj",
                           kIntermediate, kHidden, 0.05f);
    AddQuantized8BitLinear(weights, rng, prefix + ".mlp.up_proj", kIntermediate,
                           kHidden, 0.05f);
    AddQuantized8BitLinear(weights, rng, prefix + ".mlp.down_proj", kHidden,
                           kIntermediate, 0.05f);
  }
  const nlohmann::json config_json = {
      {"quantization", {{"group_size", 64}, {"bits", 8}}},
  };
  omni_common::Checkpoint checkpoint(std::move(weights), config_json);
  omni_common::Qwen3DecoderConfig cfg;
  cfg.num_hidden_layers = kLayers;
  cfg.num_attention_heads = kHeads;
  cfg.num_key_value_heads = kKvHeads;
  cfg.head_dim = kHeadDim;
  cfg.rms_norm_eps = kRmsNormEps;
  cfg.rope_theta = kRopeTheta;
  cfg.has_query_key_norm = true;
  cfg.traditional_rope = false;
  cfg.hidden_size = kHidden;
  cfg.vocab_size = kVocab;
  omni_common::Qwen3Decoder decoder8(checkpoint, "", cfg);

  // Exercise M = 8 (uses omni_gate_up_swiglu_mma_8bit) and verify consistency
  // with step-by-step M = 1 forward on the same prompt tokens.
  const std::vector<int> ids = {3, 17, 5, 42, 9, 61, 12, 88};
  std::vector<omni_common::KVCache> batch_caches = decoder8.NewCaches();
  const mx::array h_batch =
      decoder8.Forward(PromptEmbeddings(decoder8, ids), batch_caches);
  std::vector<omni_common::KVCache> step_caches = decoder8.NewCaches();
  mx::array h_last = h_batch;
  for (const int id : ids) {
    h_last = decoder8.Forward(PromptEmbeddings(decoder8, {id}), step_caches);
  }
  const mx::array h_batch_last = mx::slice(h_batch, {0, 7, 0}, {1, 8, kHidden});
  const mx::array diff = mx::max(mx::abs(mx::subtract(
      mx::astype(h_batch_last, mx::float32), mx::astype(h_last, mx::float32))));
  mx::eval(diff);
  Require(diff.item<float>() < 0.08f,
          "8-bit gate_up_swiglu MMA M=8 vs M=1 diff too large: " +
              std::to_string(diff.item<float>()));
}

void TestDraft4BitAndBlockSizeOverride() {
  constexpr int kLayers = 2;
  constexpr int kHeads = 8;
  constexpr int kKvHeads = 4;
  constexpr int kHeadDim = 128;
  constexpr int kHidden = kHeads * kHeadDim;
  constexpr int kDraftVocab = 256;
  constexpr int kVocab = 512;

  // Verify --draft-block-size flag parsing and validation.
  {
    omni_common::DraftOptions flag_opts;
    const auto flags = flag_opts.Flags();
    Require(flags.count("--draft-block-size") == 1,
            "missing --draft-block-size flag");
    flags.at("--draft-block-size")("6");
    Require(flag_opts.block_size == 6, "parsed --draft-block-size mismatch");
    bool rejected = false;
    try {
      flags.at("--draft-block-size")("1");
      flag_opts.directory = "/tmp/dummy";
      flag_opts.Check();
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "--draft-block-size 1 must be rejected");
  }

  std::mt19937 rng(909);
  omni_common::WeightMap target_weights;
  target_weights.emplace(
      "embed_tokens.weight",
      mx::astype(RandomMatrix(rng, {kVocab, kHidden}, 0.25f), mx::bfloat16));
  target_weights.emplace("norm.weight",
                         mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  AddQuantized8BitLinear(target_weights, rng, "output_projection", kVocab,
                         kHidden, 0.2f);
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer);
    target_weights.emplace(prefix + ".input_layernorm.weight",
                           mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
    target_weights.emplace(prefix + ".post_attention_layernorm.weight",
                           mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
    target_weights.emplace(
        prefix + ".self_attn.q_norm.weight",
        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
    target_weights.emplace(
        prefix + ".self_attn.k_norm.weight",
        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
    AddQuantized8BitLinear(target_weights, rng, prefix + ".self_attn.q_proj",
                           kHeads * kHeadDim, kHidden, 0.05f);
    AddQuantized8BitLinear(target_weights, rng, prefix + ".self_attn.k_proj",
                           kKvHeads * kHeadDim, kHidden, 0.05f);
    AddQuantized8BitLinear(target_weights, rng, prefix + ".self_attn.v_proj",
                           kKvHeads * kHeadDim, kHidden, 0.05f);
    AddQuantized8BitLinear(target_weights, rng, prefix + ".self_attn.o_proj",
                           kHidden, kHeads * kHeadDim, 0.05f);
    AddQuantized8BitLinear(target_weights, rng, prefix + ".mlp.gate_proj",
                           kHidden, kHidden, 0.05f);
    AddQuantized8BitLinear(target_weights, rng, prefix + ".mlp.up_proj",
                           kHidden, kHidden, 0.05f);
    AddQuantized8BitLinear(target_weights, rng, prefix + ".mlp.down_proj",
                           kHidden, kHidden, 0.05f);
  }
  const nlohmann::json target_qjson = {
      {"quantization", {{"group_size", 64}, {"bits", 8}}},
  };
  omni_common::Checkpoint target_ckpt(std::move(target_weights), target_qjson);
  omni_common::Qwen3DecoderConfig cfg;
  cfg.num_hidden_layers = kLayers;
  cfg.num_attention_heads = kHeads;
  cfg.num_key_value_heads = kKvHeads;
  cfg.head_dim = kHeadDim;
  cfg.rms_norm_eps = kRmsNormEps;
  cfg.rope_theta = kRopeTheta;
  cfg.has_query_key_norm = true;
  cfg.traditional_rope = false;
  cfg.hidden_size = kHidden;
  cfg.vocab_size = kVocab;
  omni_common::Qwen3Decoder target(target_ckpt, "", cfg);

  TempDir draft_dir("draft4bit");
  const nlohmann::json draft_cfg = {
      {"block_size", 8},
      {"mask_token_id", 1},
      {"draft_vocab_size", kDraftVocab},
      {"aux_hidden_state_layer_ids", {0, 1}},
      {"sample_from_anchor", false},
      {"sliding_window_non_causal", false},
      {"transformer_layer_config",
       {
           {"num_hidden_layers", 1},
           {"num_attention_heads", kHeads},
           {"num_key_value_heads", kKvHeads},
           {"head_dim", kHeadDim},
           {"hidden_size", kHidden},
           {"vocab_size", kVocab},
           {"rms_norm_eps", kRmsNormEps},
           {"rope_theta", kRopeTheta},
       }},
  };
  {
    std::ofstream out(draft_dir.path() / "config.json");
    out << draft_cfg.dump(2);
  }

  std::unordered_map<std::string, mx::array> draft_weights;
  draft_weights.emplace(
      "fc.weight", mx::astype(RandomMatrix(rng, {kHidden, 2 * kHidden}, 0.1f),
                              mx::bfloat16));
  draft_weights.emplace("hidden_norm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace("norm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace(
      "lm_head.weight",
      mx::astype(RandomMatrix(rng, {kDraftVocab, kHidden}, 0.15f),
                 mx::bfloat16));
  std::vector<int32_t> d2t(kDraftVocab);
  for (int i = 0; i < kDraftVocab; ++i) {
    d2t[i] = i;
  }
  draft_weights.emplace("d2t", mx::array(d2t.data(), {kDraftVocab}, mx::int32));
  const std::string dp = "layers.0";
  draft_weights.emplace(dp + ".input_layernorm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace(dp + ".post_attention_layernorm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace(dp + ".self_attn.q_norm.weight",
                        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
  draft_weights.emplace(dp + ".self_attn.k_norm.weight",
                        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.q_proj.weight",
      mx::astype(RandomMatrix(rng, {kHeads * kHeadDim, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.k_proj.weight",
      mx::astype(RandomMatrix(rng, {kKvHeads * kHeadDim, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.v_proj.weight",
      mx::astype(RandomMatrix(rng, {kKvHeads * kHeadDim, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.o_proj.weight",
      mx::astype(RandomMatrix(rng, {kHidden, kHeads * kHeadDim}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".mlp.gate_proj.weight",
      mx::astype(RandomMatrix(rng, {kHidden, kHidden}, 0.05f), mx::bfloat16));
  draft_weights.emplace(
      dp + ".mlp.up_proj.weight",
      mx::astype(RandomMatrix(rng, {kHidden, kHidden}, 0.05f), mx::bfloat16));
  draft_weights.emplace(
      dp + ".mlp.down_proj.weight",
      mx::astype(RandomMatrix(rng, {kHidden, kHidden}, 0.05f), mx::bfloat16));
  mx::save_safetensors((draft_dir.path() / "model.safetensors").string(),
                       draft_weights);

  omni_common::DraftOptions opts;
  opts.directory = draft_dir.path();
  opts.quantization_bits = 4;
  opts.block_size = 6;
  opts.policy = omni_common::DraftPolicy::kFixed;
  omni_common::DFlashDraft draft(opts, target.config());

  const std::vector<int> prompt_ids = {2, 11, 29, 43, 57, 71};
  const mx::array prompt = PromptEmbeddings(target, prompt_ids);
  std::vector<omni_common::KVCache> plain_caches = target.NewCaches();
  mx::array logits = target.LastLogits(target.Forward(prompt, plain_caches));
  std::vector<int> plain_tokens;
  constexpr int kSteps = 10;
  for (int step = 0; step < kSteps; ++step) {
    const mx::array tok = mx::argmax(logits);
    mx::eval(tok);
    const int token_id = tok.item<int>();
    plain_tokens.push_back(token_id);
    logits = target.LastLogits(
        target.Forward(PromptEmbeddings(target, {token_id}), plain_caches));
  }

  std::vector<int> spec_tokens;
  const std::atomic<bool> cancel(false);
  const omni_common::DraftStatistics stats = draft.Decode(
      target, prompt, /*max_new_tokens=*/kSteps, /*prefill_step_tokens=*/0,
      [&](int token_id) {
        spec_tokens.push_back(token_id);
        return static_cast<int>(spec_tokens.size()) >= kSteps;
      },
      cancel);
  Require(spec_tokens.size() == plain_tokens.size(),
          "4-bit draft token count mismatch");
  Require(stats.verify_round_count > 0,
          "4-bit draft should run at least one verify round");
  Require(stats.proposed_token_count <= stats.verify_round_count * 5,
          "block_size=6 override must propose at most 5 tokens per round");
  for (size_t i = 0; i < plain_tokens.size(); ++i) {
    Require(spec_tokens[i] == plain_tokens[i],
            "4-bit draft bs=6 mismatch at step " + std::to_string(i));
  }
}

void TestLastLayerTailAndLargeBatch4BitKernels() {
  constexpr int kLayers = 2;
  constexpr int kHeads = 2;
  constexpr int kKvHeads = 2;
  constexpr int kHeadDim = 128;
  constexpr int kHidden = kHeads * kHeadDim;
  constexpr int kIntermediate = 256;
  constexpr int kVocab = 256;
  constexpr int kDraftVocab = 128;

  std::mt19937 rng(2026);
  omni_common::WeightMap target_weights;
  target_weights.emplace(
      "embed_tokens.weight",
      mx::astype(RandomMatrix(rng, {kVocab, kHidden}, 0.35f), mx::bfloat16));
  target_weights.emplace("norm.weight",
                         mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  AddQuantized4BitLinear(target_weights, rng, "output_projection", kVocab,
                         kHidden, 0.25f);
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer);
    target_weights.emplace(prefix + ".input_layernorm.weight",
                           mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
    target_weights.emplace(prefix + ".post_attention_layernorm.weight",
                           mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
    target_weights.emplace(
        prefix + ".self_attn.q_norm.weight",
        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
    target_weights.emplace(
        prefix + ".self_attn.k_norm.weight",
        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
    AddQuantized4BitLinear(target_weights, rng, prefix + ".self_attn.q_proj",
                           kHeads * kHeadDim, kHidden, 0.08f);
    AddQuantized4BitLinear(target_weights, rng, prefix + ".self_attn.k_proj",
                           kKvHeads * kHeadDim, kHidden, 0.08f);
    AddQuantized4BitLinear(target_weights, rng, prefix + ".self_attn.v_proj",
                           kKvHeads * kHeadDim, kHidden, 0.08f);
    AddQuantized4BitLinear(target_weights, rng, prefix + ".self_attn.o_proj",
                           kHidden, kHeads * kHeadDim, 0.08f);
    AddQuantized4BitLinear(target_weights, rng, prefix + ".mlp.gate_proj",
                           kIntermediate, kHidden, 0.08f);
    AddQuantized4BitLinear(target_weights, rng, prefix + ".mlp.up_proj",
                           kIntermediate, kHidden, 0.08f);
    AddQuantized4BitLinear(target_weights, rng, prefix + ".mlp.down_proj",
                           kHidden, kIntermediate, 0.08f);
  }
  const nlohmann::json target_qjson = {
      {"quantization", {{"group_size", 64}, {"bits", 4}}},
  };
  omni_common::Checkpoint target_ckpt(std::move(target_weights), target_qjson);
  omni_common::Qwen3DecoderConfig cfg;
  cfg.num_hidden_layers = kLayers;
  cfg.num_attention_heads = kHeads;
  cfg.num_key_value_heads = kKvHeads;
  cfg.head_dim = kHeadDim;
  cfg.rms_norm_eps = kRmsNormEps;
  cfg.rope_theta = kRopeTheta;
  cfg.has_query_key_norm = true;
  cfg.traditional_rope = false;
  cfg.hidden_size = kHidden;
  cfg.vocab_size = kVocab;
  omni_common::Qwen3Decoder target(target_ckpt, "", cfg);

  // 1. Verify LastLayerTailOnly for output_tail_tokens = 1, 2, and -1.
  std::vector<int> prompt_ids(24);
  for (int i = 0; i < 24; ++i) {
    prompt_ids[static_cast<size_t>(i)] = (i * 11 + 5) % kVocab;
  }
  const mx::array prompt = PromptEmbeddings(target, prompt_ids);
  std::vector<omni_common::KVCache> full_caches = target.NewCaches();
  std::vector<mx::array> full_aux;
  const mx::array full_hidden =
      target.Forward(prompt, full_caches, {0}, &full_aux);
  mx::eval(full_hidden);

  {
    std::vector<omni_common::KVCache> tail1_caches = target.NewCaches();
    std::vector<mx::array> tail1_aux;
    const mx::array tail1_hidden =
        target.Forward(prompt, tail1_caches, {0}, &tail1_aux, nullptr,
                       /*output_tail_tokens=*/1);
    Require(tail1_hidden.shape(1) == 1, "tail1 output length mismatch");
    RequireClose(tail1_hidden,
                 mx::slice(full_hidden, {0, 23, 0}, {1, 24, kHidden}), 5e-2f,
                 "tail1 hidden");
    RequireClose(tail1_aux[0], full_aux[0], 1e-4f, "tail1 aux");
    const auto [tail1_k, tail1_v] = tail1_caches[1].Filled();
    const auto [full_k, full_v] = full_caches[1].Filled();
    RequireClose(tail1_k, full_k, 5e-2f, "tail1 last-layer K cache");
    RequireClose(tail1_v, full_v, 5e-2f, "tail1 last-layer V cache");
  }
  {
    std::vector<omni_common::KVCache> tail2_caches = target.NewCaches();
    const mx::array tail2_hidden = target.Forward(
        prompt, tail2_caches, {}, nullptr, nullptr, /*output_tail_tokens=*/2);
    Require(tail2_hidden.shape(1) == 2, "tail2 output length mismatch");
    RequireClose(tail2_hidden,
                 mx::slice(full_hidden, {0, 22, 0}, {1, 24, kHidden}), 5e-2f,
                 "tail2 hidden");
  }
  {
    std::vector<omni_common::KVCache> split_caches = target.NewCaches();
    mx::eval(target.Forward(mx::slice(prompt, {0, 0, 0}, {1, 16, kHidden}),
                            split_caches, {}, nullptr, nullptr,
                            /*output_tail_tokens=*/-1));
    const mx::array tail_after_skip = target.Forward(
        mx::slice(prompt, {0, 16, 0}, {1, 24, kHidden}), split_caches, {},
        nullptr, nullptr, /*output_tail_tokens=*/1);
    RequireClose(tail_after_skip,
                 mx::slice(full_hidden, {0, 23, 0}, {1, 24, kHidden}), 6e-2f,
                 "skip-chunk + tail1 hidden");
  }

  // 2. Verify M = 24 LmHeadArgmaxQmm4Stage1Kernel matches reference Logits.
  {
    const mx::array ref_ids = mx::argmax(target.Logits(full_hidden), -1);
    const mx::array got_ids = target.ArgmaxLogits(full_hidden);
    mx::eval({ref_ids, got_ids});
    for (int i = 0; i < 24; ++i) {
      Require(ref_ids.data<uint32_t>()[i] == got_ids.data<uint32_t>()[i],
              "4-bit ArgmaxLogits M=24 mismatch at row " + std::to_string(i));
    }
  }

  // 3. Verify multi-row ForwardRows (M = 24, 3 rows of 8) matches serial.
  {
    const std::vector<std::vector<int>> prefixes = {
        {1, 2, 3, 4}, {5, 6, 7, 8, 9}, {10, 11, 12}};
    const std::vector<std::vector<int>> blocks = {
        {20, 21, 22, 23, 24, 25, 26, 27},
        {30, 31, 32, 33, 34, 35, 36, 37},
        {40, 41, 42, 43, 44, 45, 46, 47},
    };
    std::vector<std::vector<omni_common::KVCache>> serial_caches;
    std::vector<std::vector<omni_common::KVCache>> batch_caches;
    std::vector<mx::array> serial_outs;
    std::vector<mx::array> block_embs;
    for (size_t r = 0; r < 3; ++r) {
      auto sc = target.NewCaches();
      auto bc = target.NewCaches();
      const mx::array pe = PromptEmbeddings(target, prefixes[r]);
      mx::eval(target.Forward(pe, sc));
      mx::eval(target.Forward(pe, bc));
      const mx::array be = PromptEmbeddings(target, blocks[r]);
      serial_outs.push_back(target.Forward(be, sc));
      block_embs.push_back(be);
      serial_caches.push_back(std::move(sc));
      batch_caches.push_back(std::move(bc));
    }
    std::vector<std::vector<omni_common::KVCache> *> ptrs = {
        &batch_caches[0], &batch_caches[1], &batch_caches[2]};
    const mx::array batch_out =
        target.ForwardRows(mx::concatenate(block_embs, 1), {8, 8, 8}, ptrs);
    const mx::array serial_cat = mx::concatenate(serial_outs, 1);
    RequireClose(batch_out, serial_cat, 0.12f,
                 "multi-row ForwardRows M=24 vs serial");
  }

  // 4. Verify PrefillAndVerifyGuess (hit + miss) and B=3 DFlash
  // DecodeGreedyBatch
  //    (proposal_rows = 21 -> DraftLmHeadArgmaxQmm4Stage1Kernel, verify_rows =
  //    24).
  TempDir draft_dir("draft4bit_large_batch");
  const nlohmann::json draft_cfg = {
      {"block_size", 8},
      {"mask_token_id", 1},
      {"draft_vocab_size", kDraftVocab},
      {"aux_hidden_state_layer_ids", {0, 1}},
      {"sample_from_anchor", false},
      {"sliding_window_non_causal", false},
      {"transformer_layer_config",
       {
           {"num_hidden_layers", 1},
           {"num_attention_heads", kHeads},
           {"num_key_value_heads", kKvHeads},
           {"head_dim", kHeadDim},
           {"hidden_size", kHidden},
           {"vocab_size", kVocab},
           {"rms_norm_eps", kRmsNormEps},
           {"rope_theta", kRopeTheta},
       }},
  };
  {
    std::ofstream out(draft_dir.path() / "config.json");
    out << draft_cfg.dump(2);
  }
  std::unordered_map<std::string, mx::array> draft_weights;
  draft_weights.emplace(
      "fc.weight", mx::astype(RandomMatrix(rng, {kHidden, 2 * kHidden}, 0.1f),
                              mx::bfloat16));
  draft_weights.emplace("hidden_norm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace("norm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace(
      "lm_head.weight",
      mx::astype(RandomMatrix(rng, {kDraftVocab, kHidden}, 0.2f),
                 mx::bfloat16));
  std::vector<int32_t> d2t(kDraftVocab);
  for (int i = 0; i < kDraftVocab; ++i) {
    d2t[static_cast<size_t>(i)] = i;
  }
  draft_weights.emplace("d2t", mx::array(d2t.data(), {kDraftVocab}, mx::int32));
  const std::string dp = "layers.0";
  draft_weights.emplace(dp + ".input_layernorm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace(dp + ".post_attention_layernorm.weight",
                        mx::astype(NormWeights(rng, kHidden), mx::bfloat16));
  draft_weights.emplace(dp + ".self_attn.q_norm.weight",
                        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
  draft_weights.emplace(dp + ".self_attn.k_norm.weight",
                        mx::astype(NormWeights(rng, kHeadDim), mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.q_proj.weight",
      mx::astype(RandomMatrix(rng, {kHeads * kHeadDim, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.k_proj.weight",
      mx::astype(RandomMatrix(rng, {kKvHeads * kHeadDim, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.v_proj.weight",
      mx::astype(RandomMatrix(rng, {kKvHeads * kHeadDim, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".self_attn.o_proj.weight",
      mx::astype(RandomMatrix(rng, {kHidden, kHeads * kHeadDim}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".mlp.gate_proj.weight",
      mx::astype(RandomMatrix(rng, {kIntermediate, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".mlp.up_proj.weight",
      mx::astype(RandomMatrix(rng, {kIntermediate, kHidden}, 0.05f),
                 mx::bfloat16));
  draft_weights.emplace(
      dp + ".mlp.down_proj.weight",
      mx::astype(RandomMatrix(rng, {kHidden, kIntermediate}, 0.05f),
                 mx::bfloat16));
  mx::save_safetensors((draft_dir.path() / "model.safetensors").string(),
                       draft_weights);

  omni_common::DraftOptions opts;
  opts.directory = draft_dir.path();
  opts.quantization_bits = 4;
  opts.policy = omni_common::DraftPolicy::kFixed;
  omni_common::DFlashDraft draft(opts, target.config());

  // 4a. PrefillAndVerifyGuess hit + miss parity vs serial Decode.
  {
    const std::vector<int> p_ids = {3, 19, 41, 67, 89};
    const mx::array p_emb = PromptEmbeddings(target, p_ids);
    std::vector<int> expected;
    const std::atomic<bool> cancel(false);
    draft.Decode(
        target, p_emb, /*max_new_tokens=*/2, /*prefill_step_tokens=*/0,
        [&](int tok) {
          expected.push_back(tok);
          return expected.size() >= 2;
        },
        cancel);

    auto hit_caches = target.NewCaches();
    auto hit_draft_caches = draft.NewCaches();
    bool accepted = false;
    const mx::array hit_next = draft.PrefillAndVerifyGuess(
        target, p_emb, expected[0], hit_caches, hit_draft_caches, accepted);
    mx::eval(hit_next);
    Require(accepted, "PrefillAndVerifyGuess must accept true greedy token");
    Require(static_cast<int>(hit_next.item<uint32_t>()) == expected[1],
            "PrefillAndVerifyGuess hit next token mismatch");
    Require(hit_caches[0].offset() == static_cast<int>(p_ids.size()) + 1 &&
                hit_draft_caches[0].offset() ==
                    static_cast<int>(p_ids.size()) + 1,
            "PrefillAndVerifyGuess hit cache alignment mismatch");

    auto miss_caches = target.NewCaches();
    auto miss_draft_caches = draft.NewCaches();
    const int wrong_guess = (expected[0] + 1) % kVocab;
    bool miss_accepted = true;
    const mx::array miss_next =
        draft.PrefillAndVerifyGuess(target, p_emb, wrong_guess, miss_caches,
                                    miss_draft_caches, miss_accepted);
    mx::eval(miss_next);
    Require(!miss_accepted, "PrefillAndVerifyGuess must reject wrong token");
    Require(static_cast<int>(miss_next.item<uint32_t>()) == expected[0],
            "PrefillAndVerifyGuess miss fallback token mismatch");
    Require(miss_caches[0].offset() == static_cast<int>(p_ids.size()) &&
                miss_draft_caches[0].offset() == static_cast<int>(p_ids.size()),
            "PrefillAndVerifyGuess miss cache alignment mismatch");
  }

  // 4b. B=3 DecodeGreedyBatch (proposal_rows=21, verify_rows=24) completes
  //     cleanly and produces non-empty exact-length outputs.
  {
    const std::vector<std::vector<int>> batch_prompts = {
        {2, 13, 27, 45, 61},
        {7, 19, 31, 53, 71, 83},
        {11, 23, 37, 59},
    };
    constexpr int kSteps = 10;
    std::vector<omni_common::DraftSequence> seqs;
    for (const auto &bp : batch_prompts) {
      auto caches = target.NewCaches();
      auto dcaches = draft.NewCaches();
      const mx::array pe = PromptEmbeddings(target, bp);
      const mx::array first =
          target.ArgmaxLastLogits(draft.Prefill(target, pe, caches, dcaches));
      mx::eval(first);
      seqs.push_back({{std::move(caches), static_cast<int>(bp.size()), first},
                      std::move(dcaches),
                      kSteps});
    }
    std::vector<std::vector<int>> batch_out(3);
    int finished_count = 0;
    draft.DecodeGreedyBatch(
        target, seqs,
        [&](size_t idx, int tok) {
          batch_out[idx].push_back(tok);
          return static_cast<int>(batch_out[idx].size()) >= kSteps;
        },
        [&](size_t, const omni_common::DraftStatistics &stats) {
          Require(stats.verify_round_count > 0,
                  "B=3 batch draft should run at least one verify round");
          ++finished_count;
        });
    Require(finished_count == 3, "B=3 batch draft must finish all 3 sequences");
    for (size_t i = 0; i < 3; ++i) {
      Require(static_cast<int>(batch_out[i].size()) == kSteps,
              "B=3 batch draft sequence length mismatch");
    }
  }
}

} // namespace

int main() {
  try {
    TestRejectedRounds();
    TestAcceptedRounds();
    TestChunkedPrefill();
    TestStopTokens();
    TestPrefillAndPromptGuesses();
    TestAdaptiveProbeResumes();
    TestBatchedRows();
    TestPlainDecodeGreedyBatchCompaction();
    TestQuantized8BitGateUpMma();
    TestDraft4BitAndBlockSizeOverride();
    TestLastLayerTailAndLargeBatch4BitKernels();
  } catch (const std::exception &error) {
    std::cerr << "dflash_draft_test failed: " << error.what() << "\n";
    return 1;
  }
  std::cout << "dflash draft tests passed\n";
  return 0;
}
