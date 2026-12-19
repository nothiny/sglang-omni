// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_transcriber.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <map>
#include <utility>

#include "common/audio.h"
#include "common/audio_chunks.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/text.h"
#include "common/transcription.h"

namespace qwen3_asr {

using omni_common::DraftStatistics;

using omni_common::KVCache;

using omni_common::CollapseTokenLoop;
using omni_common::FinishReason;
using omni_common::GenerationCancelled;
using omni_common::IsTokenLoop;
using omni_common::IsUnicodeSpace;
using omni_common::TranscriptionResult;

namespace mx = mlx::core;

namespace {

constexpr const char *kAsrTextMarker = "<asr_text>";
constexpr const char *kAudioPad = "<|audio_pad|>";
constexpr int kOutputTokensPerAudioSecond = 10;
constexpr int kMinDefaultOutputTokens = 128;
// The last mel frames, whose STFT windows take the reflected tail, change as
// realtime audio arrives.
constexpr int kReflectedTailFrames = 2;
// Tokens of a Final's prompt head one background job prefills, so that a live
// refresh waits for no more than this long.
constexpr int kFinalPrefillChunkTokens = 256;
constexpr size_t kChunkSearchSamples = 5 * omni_common::kSampleRate;
constexpr size_t kChunkEnergyWindowSamples = omni_common::kSampleRate / 10;
constexpr size_t kMinTailSamples = 5 * omni_common::kSampleRate;
constexpr size_t kMaxParallelSegments = 4;

int ParallelSplitSeconds(bool uses_draft) {
  const char *env = std::getenv("SGLANG_OMNI_PARALLEL_SPLIT_SEC");
  if (env != nullptr && env[0] != '\0') {
    const int parsed = std::atoi(env);
    return parsed > 0 ? parsed : 0;
  } else {
    // Pause-split long recordings so multiple segments decode in one batch
    // (amortizing 28-layer weight reads and hiding ANE latency behind GPU
    // prefill). Default 34 s leaves short/mid clips untouched while splitting
    // >34 s audio into 2-4 quiet-boundary segments.
    return uses_draft ? 34 : 24;
  }
}

bool VadPauseTrimEnabled() {
  const char *env = std::getenv("SGLANG_OMNI_VAD_TRIM");
  if (env == nullptr || env[0] == '\0') {
    return true;
  } else {
    const std::string value = omni_common::AsciiLowercase(env);
    return value != "0" && value != "false" && value != "off";
  }
}

const std::map<std::string, std::string> &LanguageCodeToName() {
  static const std::map<std::string, std::string> table = {
      {"ar", "Arabic"},     {"yue", "Cantonese"}, {"zh", "Chinese"},
      {"cs", "Czech"},      {"da", "Danish"},     {"nl", "Dutch"},
      {"en", "English"},    {"fil", "Filipino"},  {"fi", "Finnish"},
      {"fr", "French"},     {"de", "German"},     {"el", "Greek"},
      {"hi", "Hindi"},      {"hu", "Hungarian"},  {"id", "Indonesian"},
      {"it", "Italian"},    {"ja", "Japanese"},   {"ko", "Korean"},
      {"mk", "Macedonian"}, {"ms", "Malay"},      {"fa", "Persian"},
      {"pl", "Polish"},     {"pt", "Portuguese"}, {"ro", "Romanian"},
      {"ru", "Russian"},    {"es", "Spanish"},    {"sv", "Swedish"},
      {"th", "Thai"},       {"tr", "Turkish"},    {"vi", "Vietnamese"},
  };
  return table;
}

std::string Strip(const std::string &text) {
  const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  size_t begin = 0;
  size_t end = text.size();
  while (begin < end && is_space(text[begin]))
    ++begin;
  while (end > begin && is_space(text[end - 1]))
    --end;
  return text.substr(begin, end - begin);
}

std::optional<size_t> FindSubsequence(const std::vector<int> &values,
                                      const std::vector<int> &pattern) {
  if (pattern.size() > values.size()) {
    return std::nullopt;
  } else {
  }
  for (size_t start = 0; start + pattern.size() <= values.size(); ++start) {
    if (std::equal(pattern.begin(), pattern.end(), values.begin() + start)) {
      return start;
    } else {
    }
  }
  return std::nullopt;
}

// The log-mel features the prompt's audio is encoded from.
mx::array PromptMel(const std::vector<float> &samples, AudioLayout layout) {
  return omni_common::LogMel(samples,
                             layout == AudioLayout::kReference
                                 ? omni_common::FinalStftFrame::kDropped
                                 : omni_common::FinalStftFrame::kKept);
}

// Drops the positions after length from reuse's caches and the draft's.
void TrimTo(RefreshReuse &reuse, int length) {
  for (KVCache &cache : reuse.caches) {
    cache.Trim(cache.offset() - length);
  }
  for (KVCache &cache : reuse.draft_caches) {
    cache.Trim(cache.offset() - length);
  }
}

} // namespace

struct Qwen3ASRTranscriber::BatchRow {
  size_t request_index;
  int max_new_tokens;
  omni_common::PrefilledSequence sequence;
  // The draft's context over the prompt; empty without the draft.
  std::vector<KVCache> draft_caches;
  std::vector<int> output_ids;
  // Set once the row is done.
  BatchOutcome outcome;
};

std::optional<std::string> NormalizeLanguage(const std::string &language) {
  const std::string stripped = Strip(language);
  const std::string normalized = omni_common::AsciiLowercase(stripped);
  if (stripped.empty()) {
    return std::nullopt;
  } else if (normalized == "cn" || normalized.rfind("zh-", 0) == 0 ||
             normalized.rfind("zh_", 0) == 0) {
    return std::string("Chinese");
  } else {
  }
  const auto code = LanguageCodeToName().find(normalized);
  if (code != LanguageCodeToName().end()) {
    return code->second;
  } else {
  }
  for (const auto &[unused_code, name] : LanguageCodeToName()) {
    if (omni_common::AsciiLowercase(name) == normalized) {
      return name;
    } else {
    }
  }
  return stripped;
}

Qwen3ASRTranscriber::Qwen3ASRTranscriber(
    const std::filesystem::path &model_directory,
    const omni_common::DraftOptions &draft)
    : model_(model_directory), tokenizer_(model_directory),
      audio_pad_id_(tokenizer_.AddedTokenId(kAudioPad)),
      end_of_text_id_(tokenizer_.AddedTokenId("<|endoftext|>")),
      im_end_id_(tokenizer_.AddedTokenId("<|im_end|>")), language_token_id_(-1),
      asr_text_ids_(tokenizer_.Encode(kAsrTextMarker)) {
  const std::vector<int> lang_ids = tokenizer_.Encode("language");
  if (lang_ids.size() == 1) {
    language_token_id_ = lang_ids[0];
  } else {
  }
  if (!draft.directory.empty()) {
    draft_.emplace(draft, model_.decoder().config());
  } else {
  }
}

std::vector<int>
Qwen3ASRTranscriber::PromptIds(int audio_token_count,
                               const TranscriptionOptions &options) const {
  std::string prompt = "<|im_start|>system\n" +
                       Strip(options.context.value_or("")) +
                       "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
  for (int i = 0; i < audio_token_count; ++i)
    prompt += kAudioPad;
  prompt += "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
  const std::optional<std::string> language =
      NormalizeLanguage(options.language.value_or(""));
  if (language.has_value()) {
    prompt += "language " + *language + kAsrTextMarker;
  } else {
  }
  std::vector<int> ids = tokenizer_.Encode(prompt);
  ids.insert(ids.end(), options.prefix_token_ids.begin(),
             options.prefix_token_ids.end());
  return ids;
}

RetainedText
Qwen3ASRTranscriber::RetainedPrefix(const std::string &text,
                                    int rollback_token_count) const {
  const std::vector<int> token_ids = tokenizer_.Encode(text);
  const size_t keep =
      token_ids.size() > static_cast<size_t>(rollback_token_count)
          ? token_ids.size() - rollback_token_count
          : 0;
  std::vector<int> retained(token_ids.begin(), token_ids.begin() + keep);
  static const std::string replacement = "\xEF\xBF\xBD";
  while (!retained.empty()) {
    const std::string decoded = tokenizer_.Decode(retained, false);
    if (decoded.size() >= replacement.size() &&
        decoded.compare(decoded.size() - replacement.size(), replacement.size(),
                        replacement) == 0) {
      retained.pop_back();
    } else {
      return {retained, decoded,
              std::vector<int>(token_ids.begin() + retained.size(),
                               token_ids.end())};
    }
  }
  return {{}, "", token_ids};
}

std::vector<int>
Qwen3ASRTranscriber::AutoLanguageGuesses(const std::string &language,
                                         const std::string &text) const {
  const auto normalized = NormalizeLanguage(language);
  if (!normalized.has_value() || text.empty()) {
    return {};
  }
  return RetainedPrefix("language " + *normalized + kAsrTextMarker + text, 0)
      .prefix_ids;
}

int Qwen3ASRTranscriber::MaxNewTokens(size_t sample_count,
                                      const TranscriptionOptions &options) {
  // Note (Jiaxin Deng): an unset or zero budget means the default.
  return options.max_new_tokens.value_or(0) != 0
             ? *options.max_new_tokens
             : std::max(kMinDefaultOutputTokens,
                        static_cast<int>(
                            std::ceil(static_cast<double>(sample_count) /
                                      omni_common::kSampleRate *
                                      kOutputTokensPerAudioSecond)));
}

Qwen3ASRTranscriber::Prompt Qwen3ASRTranscriber::BuildPromptFromAudioFeatures(
    const mx::array &audio_features, int mel_frame_count, size_t sample_count,
    const TranscriptionOptions &options) const {
  const int audio_token_count = TokenCount(mel_frame_count, options.layout);
  const std::vector<int> prompt_ids = PromptIds(audio_token_count, options);
  const mx::array input_ids(
      prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())}, mx::int32);
  mx::array embeddings = model_.EmbedTokens(input_ids);
  const int audio_start = static_cast<int>(
      std::find(prompt_ids.begin(), prompt_ids.end(), audio_pad_id_) -
      prompt_ids.begin());
  // Note (Jiaxin Deng): the Swift layout can reserve more placeholders than
  // encoder rows; those keep the audio_pad embedding, surplus rows are dropped.
  const int filled = std::min(audio_token_count, audio_features.shape(0));
  const int hidden = embeddings.shape(2);
  embeddings = mx::slice_update(
      embeddings,
      mx::expand_dims(mx::astype(mx::slice(audio_features, {0, 0},
                                           {filled, audio_features.shape(1)}),
                                 embeddings.dtype()),
                      0),
      {0, audio_start, 0}, {1, audio_start + filled, hidden});
  return {embeddings, MaxNewTokens(sample_count, options)};
}

Qwen3ASRTranscriber::Prompt Qwen3ASRTranscriber::BuildPromptFromMel(
    const mx::array &mel, size_t sample_count,
    const TranscriptionOptions &options) const {
  const mx::array encoded_audio = model_.EncodeAudio(mel, options.layout);
  return BuildPromptFromAudioFeatures(encoded_audio, mel.shape(-1),
                                      sample_count, options);
}

Qwen3ASRTranscriber::Prompt
Qwen3ASRTranscriber::BuildPrompt(const std::vector<float> &samples,
                                 const TranscriptionOptions &options) const {
  if (model_.UsesAneAudioEncoder()) {
    const omni_common::FinalStftFrame final_frame =
        options.layout == AudioLayout::kReference
            ? omni_common::FinalStftFrame::kDropped
            : omni_common::FinalStftFrame::kKept;
    const omni_common::LogMelBuffer mel_cpu = omni_common::ComputeLogMelCpu(
        samples.data(), samples.size(), final_frame);
    if (std::optional<AneEncodedBuffer> encoded = model_.EncodeAudioAneBuffer(
            mel_cpu.data.data(), omni_common::kMelBinCount, mel_cpu.frame_count,
            mel_cpu.frame_count, 0, options.layout, false);
        encoded.has_value()) {
      const mx::array audio_features(
          reinterpret_cast<const mx::float16_t *>(encoded->float16_data.data()),
          {encoded->token_count, encoded->output_dim}, mx::float16);
      return BuildPromptFromAudioFeatures(audio_features, mel_cpu.frame_count,
                                          samples.size(), options);
    } else {
    }
  } else {
  }
  const mx::array mel = PromptMel(samples, options.layout);
  const mx::array audio_features = model_.EncodeAudio(mel, options.layout);
  return BuildPromptFromAudioFeatures(audio_features, mel.shape(-1),
                                      samples.size(), options);
}

Qwen3ASRTranscriber::RefreshPrompt Qwen3ASRTranscriber::BuildRefreshPrompt(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    bool uses_draft, RefreshReuse &held) const {
  const mx::array mel = PromptMel(samples, options.layout);
  const int mel_bins = mel.shape(0);
  const int frame_count = mel.shape(-1);
  const int audio_token_count = TokenCount(frame_count, options.layout);
  const std::vector<int> prompt_ids = PromptIds(audio_token_count, options);
  const int audio_start = static_cast<int>(
      std::find(prompt_ids.begin(), prompt_ids.end(), audio_pad_id_) -
      prompt_ids.begin());
  const std::vector<int> head_ids(prompt_ids.begin(),
                                  prompt_ids.begin() + audio_start);
  int held_frames = held.mel.has_value() ? held.mel->shape(1) : 0;
  int held_rows = held.audio_rows.has_value() ? held.audio_rows->shape(0) : 0;
  // A piece of a recording can end inside the windows held: the whole ones
  // before its end are kept.
  const int window_frame_count = model_.WindowFrameCount();
  const int complete_frames = std::max(0, frame_count - kReflectedTailFrames) /
                              window_frame_count * window_frame_count;
  if (held_frames > complete_frames && complete_frames > 0) {
    const int complete_held_rows = TokenCount(complete_frames, options.layout);
    held.mel = mx::slice(*held.mel, {0, 0}, {mel_bins, complete_frames});
    held.audio_rows =
        mx::slice(*held.audio_rows, {0, 0},
                  {complete_held_rows, held.audio_rows->shape(1)});
    held_frames = complete_frames;
    held_rows = complete_held_rows;
  } else {
  }
  const bool has_held_audio =
      held_frames > 0 && held_frames + kReflectedTailFrames <= frame_count &&
      mx::array_equal(mx::slice(mel, {0, 0}, {mel_bins, held_frames}),
                      *held.mel)
          .item<bool>();
  if (!has_held_audio) {
    held.mel.reset();
    held.audio_rows.reset();
    held_frames = 0;
    held_rows = 0;
  } else {
  }
  const bool has_held_caches =
      held.head_ids == head_ids && !held.caches.empty() &&
      (!uses_draft ||
       (!held.draft_caches.empty() &&
        held.draft_caches[0].offset() == held.caches[0].offset()));
  int reused_length = 0;
  if (has_held_caches) {
    reused_length = std::min(held.caches[0].offset(), audio_start + held_rows);
    TrimTo(held, reused_length);
  } else {
    held.caches = model_.NewCaches();
    held.draft_caches =
        uses_draft ? draft_->NewCaches() : std::vector<KVCache>();
  }
  const mx::array new_rows = model_.EncodeAudio(
      mx::slice(mel, {0, held_frames}, {mel_bins, frame_count}), options.layout,
      held_frames > 0);
  const std::vector<int> rest_ids(prompt_ids.begin() + reused_length,
                                  prompt_ids.end());
  mx::array embeddings = model_.EmbedTokens(mx::array(
      rest_ids.data(), {1, static_cast<int>(rest_ids.size())}, mx::int32));
  // Rows the prompt's pass takes: the new ones, and the held ones there are no
  // keys and values through.
  const int cached_rows = std::max(0, reused_length - audio_start);
  const int pass_held_rows = held_rows - cached_rows;
  const mx::array pass_rows =
      pass_held_rows > 0
          ? mx::concatenate({mx::slice(*held.audio_rows, {cached_rows, 0},
                                       held.audio_rows->shape()),
                             new_rows},
                            0)
          : new_rows;
  // Note (Jiaxin Deng): the Swift layout can reserve more placeholders than
  // encoder rows; those keep the audio_pad embedding, surplus rows are dropped.
  const int filled =
      std::min(audio_token_count, held_rows + new_rows.shape(0)) - held_rows;
  const int rows_start = std::max(audio_start - reused_length, 0);
  const int pass_filled = pass_held_rows + filled;
  const int hidden = embeddings.shape(2);
  embeddings = mx::slice_update(
      embeddings,
      mx::expand_dims(mx::astype(mx::slice(pass_rows, {0, 0},
                                           {pass_filled, pass_rows.shape(1)}),
                                 embeddings.dtype()),
                      0),
      {0, rows_start, 0}, {1, rows_start + pass_filled, hidden});

  const int complete_rows =
      complete_frames > 0 ? TokenCount(complete_frames, options.layout) : 0;
  if (complete_frames > held_frames && complete_rows <= held_rows + filled) {
    const mx::array completed_rows = mx::slice(
        new_rows, {0, 0}, {complete_rows - held_rows, new_rows.shape(1)});
    held.mel = mx::slice(mel, {0, 0}, {mel_bins, complete_frames});
    held.audio_rows =
        held_rows > 0 ? mx::concatenate({*held.audio_rows, completed_rows}, 0)
                      : completed_rows;
  } else {
  }
  held.head_ids = head_ids;
  return {embeddings,
          audio_start +
              (held.audio_rows.has_value() ? held.audio_rows->shape(0) : 0),
          held_rows, reused_length};
}

std::vector<int>
Qwen3ASRTranscriber::HeadIds(const TranscriptionOptions &options) const {
  std::vector<int> ids = PromptIds(1, options);
  ids.erase(std::find(ids.begin(), ids.end(), audio_pad_id_), ids.end());
  return ids;
}

bool Qwen3ASRTranscriber::ExtendFinalPrefill(
    const RefreshReuse &recording_reuse,
    const std::vector<float> &recording_samples, long recording_start_sample,
    const TranscriptionOptions &options, const std::atomic<bool> &cancel,
    RefreshReuse &final_reuse) const {
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  const bool uses_draft =
      draft_.has_value() && options.repetition_penalty == 1.0f;
  const std::vector<int> head_ids = HeadIds(options);
  const int head_length = static_cast<int>(head_ids.size());
  const auto has_caches = [&](const RefreshReuse &reuse) {
    return reuse.head_ids == head_ids && !reuse.caches.empty() &&
           (!uses_draft ||
            (!reuse.draft_caches.empty() &&
             reuse.draft_caches[0].offset() == reuse.caches[0].offset()));
  };
  if (!has_caches(final_reuse)) {
    if (has_caches(recording_reuse)) {
      // note (XXXXRT666): a Final without a dictionary has the prompt of the
      // previews, so it starts from the first segment's keys and values.
      final_reuse = recording_reuse;
    } else {
      final_reuse = RefreshReuse();
      final_reuse.head_ids = head_ids;
      final_reuse.caches = model_.NewCaches();
      final_reuse.draft_caches =
          uses_draft ? draft_->NewCaches() : std::vector<KVCache>();
    }
  } else {
  }
  if (final_reuse.recording_start_sample != recording_start_sample) {
    final_reuse.mel.reset();
    final_reuse.audio_rows.reset();
    TrimTo(final_reuse, std::min(head_length, final_reuse.caches[0].offset()));
    final_reuse.recording_start_sample = recording_start_sample;
  } else {
  }
  const auto extend = [&](const mx::array &embeddings) {
    if (uses_draft) {
      draft_->Prefill(model_.decoder(), embeddings, final_reuse.caches,
                      final_reuse.draft_caches, /*need_output=*/false);
    } else {
      mx::eval(model_.decoder().Forward(embeddings, final_reuse.caches, {},
                                        nullptr, nullptr,
                                        /*output_tail_tokens=*/-1));
      mx::eval(final_reuse.caches.back().Arrays());
    }
  };
  const int cached_length = final_reuse.caches[0].offset();
  if (cached_length < head_length) {
    const int chunk_length =
        std::min(kFinalPrefillChunkTokens, head_length - cached_length);
    extend(model_.EmbedTokens(mx::array(head_ids.data() + cached_length,
                                        {1, chunk_length}, mx::int32)));
    return true;
  } else {
  }

  const int held_frames =
      final_reuse.mel.has_value() ? final_reuse.mel->shape(1) : 0;
  const int window_frame_count = model_.WindowFrameCount();
  const auto complete_frames_of = [&](int frame_count) {
    return std::max(0, frame_count - kReflectedTailFrames) /
           window_frame_count * window_frame_count;
  };
  const int sample_frames =
      static_cast<int>(recording_samples.size()) / omni_common::kHopLength;
  // note (XXXXRT666): a louder frame raises the log-mel floor, which changes
  // the windows already held, so they are compared with the audio's mel even
  // when no window has been completed since.
  if (held_frames == 0 && complete_frames_of(sample_frames) == 0) {
    return false;
  } else {
  }
  const mx::array mel = PromptMel(recording_samples, options.layout);
  const int mel_bins = mel.shape(0);
  const auto matches_mel = [&](const std::optional<mx::array> &held_mel) {
    return held_mel.has_value() && held_mel->shape(1) <= mel.shape(1) &&
           mx::array_equal(
               mx::slice(mel, {0, 0}, {mel_bins, held_mel->shape(1)}),
               *held_mel)
               .item<bool>();
  };
  if (held_frames > 0 && !matches_mel(final_reuse.mel)) {
    final_reuse.mel.reset();
    final_reuse.audio_rows.reset();
    TrimTo(final_reuse, std::min(head_length, final_reuse.caches[0].offset()));
  } else {
  }
  const int complete_frames = complete_frames_of(mel.shape(1));
  const int done_frames =
      final_reuse.mel.has_value() ? final_reuse.mel->shape(1) : 0;
  const int held_rows =
      final_reuse.audio_rows.has_value() ? final_reuse.audio_rows->shape(0) : 0;
  if (complete_frames <= done_frames) {
    return false;
  } else {
  }
  const bool has_encoded_windows =
      recording_reuse.audio_rows.has_value() &&
      recording_reuse.mel.has_value() &&
      recording_reuse.mel->shape(1) > done_frames &&
      matches_mel(recording_reuse.mel);
  const int new_frames = has_encoded_windows
                             ? recording_reuse.mel->shape(1) - done_frames
                             : window_frame_count;
  const mx::array new_rows =
      has_encoded_windows
          ? mx::slice(*recording_reuse.audio_rows, {held_rows, 0},
                      recording_reuse.audio_rows->shape())
          : model_.EncodeAudio(mx::slice(mel, {0, done_frames},
                                         {mel_bins, done_frames + new_frames}),
                               options.layout, done_frames > 0);
  extend(mx::expand_dims(
      mx::astype(
          new_rows,
          model_.EmbedTokens(mx::array(head_ids.data(), {1, 1}, mx::int32))
              .dtype()),
      0));
  final_reuse.mel =
      mx::slice(mel, {0, 0}, {mel_bins, done_frames + new_frames});
  final_reuse.audio_rows =
      final_reuse.audio_rows.has_value()
          ? mx::concatenate({*final_reuse.audio_rows, new_rows}, 0)
          : new_rows;
  mx::eval(*final_reuse.mel, *final_reuse.audio_rows);
  return done_frames + new_frames < complete_frames;
}

TranscriptionResult Qwen3ASRTranscriber::Transcribe(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::atomic<bool> &cancel, RefreshReuse *reuse) const {
  std::optional<std::vector<float>> trimmed_samples;
  if (VadPauseTrimEnabled() && reuse == nullptr &&
      options.prefix_token_ids.empty() && options.guessed_token_ids.empty()) {
    trimmed_samples = omni_common::TrimLongSilencePauses(samples);
  } else {
  }
  const std::vector<float> &active_samples =
      trimmed_samples.has_value() ? *trimmed_samples : samples;
  const int parallel_split_sec = ParallelSplitSeconds(draft_.has_value());
  const size_t parallel_split_samples =
      parallel_split_sec > 0
          ? static_cast<size_t>(parallel_split_sec) * omni_common::kSampleRate
          : 0;
  if (parallel_split_samples > 0 &&
      active_samples.size() > parallel_split_samples && reuse == nullptr &&
      options.prefix_token_ids.empty() && options.guessed_token_ids.empty() &&
      options.repetition_penalty == 1.0f &&
      options.max_new_tokens.value_or(0) == 0) {
    std::vector<std::pair<size_t, size_t>> active_chunks;
    for (const auto &[start_sample, end_sample] :
         omni_common::BoundedEnergyCutChunks(
             active_samples, parallel_split_samples, kChunkSearchSamples,
             kChunkEnergyWindowSamples, kMinTailSamples)) {
      if (!omni_common::PeakIsSilent(active_samples.data() + start_sample,
                                     end_sample - start_sample, kSilentPeak)) {
        active_chunks.emplace_back(start_sample, end_sample);
      } else {
      }
    }
    if (active_chunks.empty()) {
      TranscriptionResult empty;
      empty.language = NormalizeLanguage(options.language.value_or(""));
      empty.finish_reason = FinishReason::kStop;
      return empty;
    } else if (active_chunks.size() == 1) {
      const auto [start_sample, end_sample] = active_chunks[0];
      if (start_sample == 0 && end_sample == active_samples.size()) {
        return TranscribeChunk(active_samples, options, cancel, nullptr);
      } else {
        return TranscribeChunk({active_samples.begin() + start_sample,
                                active_samples.begin() + end_sample},
                               options, cancel, nullptr);
      }
    } else {
      TranscriptionResult merged;
      merged.language = NormalizeLanguage(options.language.value_or(""));
      merged.finish_reason = FinishReason::kStop;
      std::vector<std::string> texts;
      texts.reserve(active_chunks.size());
      for (size_t wave = 0; wave < active_chunks.size();
           wave += kMaxParallelSegments) {
        const size_t wave_end =
            std::min(active_chunks.size(), wave + kMaxParallelSegments);
        const size_t wave_count = wave_end - wave;
        std::vector<std::vector<float>> segments;
        segments.reserve(wave_count);
        for (size_t idx = wave; idx < wave_end; ++idx) {
          const auto [start_sample, end_sample] = active_chunks[idx];
          segments.emplace_back(active_samples.begin() + start_sample,
                                active_samples.begin() + end_sample);
        }
        std::vector<BatchRequest> requests;
        requests.reserve(wave_count);
        for (const auto &seg : segments) {
          requests.push_back({&seg, &options, &cancel});
        }
        std::vector<std::optional<TranscriptionResult>> wave_results(
            wave_count);
        std::exception_ptr first_error;
        const auto on_wave_finished = [&](size_t idx, BatchOutcome outcome) {
          if (outcome.error) {
            if (!first_error) {
              first_error = outcome.error;
            } else {
            }
          } else {
            wave_results[idx] = std::move(outcome.result);
          }
        };
        std::vector<BatchRow> wave_rows =
            PrefillRows(requests, on_wave_finished, /*allow_vad_trim=*/false);
        if (!wave_rows.empty()) {
          DecodeRows(requests, wave_rows, on_wave_finished);
        } else {
        }
        if (first_error) {
          std::rethrow_exception(first_error);
        } else {
        }
        for (size_t idx = 0; idx < wave_count; ++idx) {
          const TranscriptionResult &chunk = *wave_results[idx];
          texts.push_back(chunk.text);
          if (!merged.language.has_value()) {
            merged.language = chunk.language;
          } else {
          }
          merged.generated_token_count += chunk.generated_token_count;
          merged.draft_statistics += chunk.draft_statistics;
          if (chunk.finish_reason == FinishReason::kLength) {
            merged.finish_reason = FinishReason::kLength;
          } else {
          }
        }
      }
      merged.text = omni_common::JoinTranscriptParts(texts);
      return merged;
    }
  } else {
  }
  if (active_samples.size() <= kMaxChunkSamples || reuse != nullptr ||
      !options.prefix_token_ids.empty()) {
    return TranscribeChunk(active_samples, options, cancel, reuse);
  } else {
  }
  TranscriptionResult merged;
  merged.language = NormalizeLanguage(options.language.value_or(""));
  merged.finish_reason = FinishReason::kStop;
  const int max_new_tokens = options.max_new_tokens.value_or(0);
  TranscriptionOptions chunk_options = options;
  // The guesses are the whole recording's text, which no chunk is.
  chunk_options.guessed_token_ids.clear();
  std::vector<std::pair<size_t, size_t>> active_chunks;
  for (const auto &[start_sample, end_sample] :
       omni_common::BoundedEnergyCutChunks(
           active_samples, kMaxChunkSamples, kChunkSearchSamples,
           kChunkEnergyWindowSamples, kMinTailSamples)) {
    if (!omni_common::PeakIsSilent(active_samples.data() + start_sample,
                                   end_sample - start_sample, kSilentPeak)) {
      active_chunks.emplace_back(start_sample, end_sample);
    } else {
    }
  }
  const omni_common::FinalStftFrame final_frame =
      chunk_options.layout == AudioLayout::kReference
          ? omni_common::FinalStftFrame::kDropped
          : omni_common::FinalStftFrame::kKept;
  std::future<omni_common::LogMelBuffer> next_mel_future;
  std::vector<std::string> texts;
  for (size_t idx = 0; idx < active_chunks.size(); ++idx) {
    if (max_new_tokens != 0 && merged.generated_token_count >= max_new_tokens) {
      merged.finish_reason = FinishReason::kLength;
      break;
    } else if (max_new_tokens != 0) {
      chunk_options.max_new_tokens =
          max_new_tokens - merged.generated_token_count;
    } else {
    }
    std::optional<mx::array> precomputed_mel;
    if (next_mel_future.valid()) {
      const omni_common::LogMelBuffer buf = next_mel_future.get();
      precomputed_mel =
          mx::array(buf.data.data(),
                    {omni_common::kMelBinCount, buf.frame_count}, mx::float32);
    } else {
    }
    // Overlap the next chunk's pure-CPU LogMel (Accelerate vDSP + AMX BLAS)
    // while the GPU runs AudioEncoder + Prefill + Decode for the current chunk.
    if (idx + 1 < active_chunks.size()) {
      const auto [next_start, next_end] = active_chunks[idx + 1];
      next_mel_future = std::async(std::launch::async, [&, next_start, next_end,
                                                        final_frame]() {
        return omni_common::ComputeLogMelCpu(active_samples.data() + next_start,
                                             next_end - next_start,
                                             final_frame);
      });
    } else {
    }
    const auto [start_sample, end_sample] = active_chunks[idx];
    const TranscriptionResult chunk = TranscribeChunk(
        {active_samples.begin() + start_sample,
         active_samples.begin() + end_sample},
        chunk_options, cancel, nullptr,
        precomputed_mel.has_value() ? &(*precomputed_mel) : nullptr);
    texts.push_back(chunk.text);
    if (!merged.language.has_value()) {
      merged.language = chunk.language;
    } else {
    }
    merged.generated_token_count += chunk.generated_token_count;
    merged.draft_statistics += chunk.draft_statistics;
    // One truncated chunk cuts the whole transcript short.
    if (chunk.finish_reason == FinishReason::kLength) {
      merged.finish_reason = FinishReason::kLength;
    } else {
    }
  }
  merged.text = omni_common::JoinTranscriptParts(texts);
  return merged;
}

TranscriptionResult Qwen3ASRTranscriber::TranscribeChunk(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::atomic<bool> &cancel, RefreshReuse *reuse,
    const mx::array *precomputed_mel) const {
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  const int max_new_tokens = MaxNewTokens(samples.size(), options);
  std::vector<int> guessed_ids = options.guessed_token_ids;
  guessed_ids.resize(
      std::min(guessed_ids.size(), static_cast<size_t>(max_new_tokens)));
  const auto is_stop = [&](int token_id) {
    return IsStopToken(token_id, options);
  };
  std::vector<int> output_ids;
  FinishReason finish_reason = FinishReason::kLength;
  bool stopped_on_token_loop = false;
  // Adds a token to the output; true once the output is complete.
  const auto commit = [&](int token_id) {
    output_ids.push_back(token_id);
    if (is_stop(token_id)) {
      finish_reason = FinishReason::kStop;
      return true;
    } else if (options.stop_on_token_loop && IsTokenLoop(output_ids)) {
      finish_reason = FinishReason::kStop;
      stopped_on_token_loop = true;
      return true;
    } else {
      return static_cast<int>(output_ids.size()) >= max_new_tokens;
    }
  };
  DraftStatistics draft_statistics;
  int reused_audio_token_count = 0;
  int reused_prompt_token_count = 0;
  int verified_guess_token_count = 0;
  int accepted_guess_token_count = 0;
  // note (wilsonzheng0327): a penalty would have to be applied per block
  // position with the block's own earlier tokens; a request that asks for one
  // decodes without the draft.
  const bool uses_draft =
      draft_.has_value() && options.repetition_penalty == 1.0f;
  const bool injected_language_guess =
      uses_draft && reuse == nullptr && options.prefix_token_ids.empty() &&
      !NormalizeLanguage(options.language.value_or("")).has_value() &&
      guessed_ids.empty() && max_new_tokens >= 2 && language_token_id_ >= 0;
  if (injected_language_guess) {
    guessed_ids.push_back(language_token_id_);
  } else {
  }
  // A failed refresh leaves reuse empty, so the next one starts over.
  RefreshReuse held;
  std::optional<RefreshPrompt> refresh;
  if (reuse != nullptr) {
    held = std::exchange(*reuse, RefreshReuse());
    refresh = BuildRefreshPrompt(samples, options, uses_draft, held);
    reused_audio_token_count = refresh->reused_row_count;
    reused_prompt_token_count = refresh->reused_token_count;
  } else {
    held.caches = model_.NewCaches();
    held.draft_caches =
        uses_draft ? draft_->NewCaches() : std::vector<KVCache>();
  }
  std::vector<KVCache> &caches = held.caches;
  std::optional<mx::array> pipelined_tail_embeddings;
  if (!refresh.has_value() && precomputed_mel == nullptr &&
      model_.UsesAneAudioEncoder()) {
    const omni_common::FinalStftFrame final_frame =
        options.layout == AudioLayout::kReference
            ? omni_common::FinalStftFrame::kDropped
            : omni_common::FinalStftFrame::kKept;
    const omni_common::LogMelBuffer mel_cpu = omni_common::ComputeLogMelCpu(
        samples.data(), samples.size(), final_frame);
    const int window_frames = model_.WindowFrameCount();
    if (mel_cpu.frame_count > window_frames) {
      const int total_windows =
          (mel_cpu.frame_count + window_frames - 1) / window_frames;
      const int stage0_windows = total_windows >= 4 ? 2 : 1;
      const int cut_frames = stage0_windows * window_frames;
      const std::optional<AneEncodedBuffer> stage0 =
          model_.EncodeAudioAneBuffer(
              mel_cpu.data.data(), omni_common::kMelBinCount, cut_frames,
              mel_cpu.frame_count, 0, options.layout, false);
      if (stage0.has_value()) {
        // Overlap remaining ANE windows with GPU causal prefill of stage 0.
        std::future<std::optional<AneEncodedBuffer>> stage1_future =
            std::async(std::launch::async, [&]() {
              return model_.EncodeAudioAneBuffer(
                  mel_cpu.data.data(), omni_common::kMelBinCount,
                  mel_cpu.frame_count - cut_frames, mel_cpu.frame_count,
                  cut_frames, options.layout, true);
            });
        const int audio_token_count =
            TokenCount(mel_cpu.frame_count, options.layout);
        const std::vector<int> prompt_ids =
            PromptIds(audio_token_count, options);
        const int audio_start = static_cast<int>(
            std::find(prompt_ids.begin(), prompt_ids.end(), audio_pad_id_) -
            prompt_ids.begin());
        const int stage0_tokens =
            std::min(stage0->token_count, audio_token_count);
        const mx::array head_emb = model_.EmbedTokens(
            mx::array(prompt_ids.data(), {1, audio_start}, mx::int32));
        const mx::array stage0_audio(reinterpret_cast<const mx::float16_t *>(
                                         stage0->float16_data.data()),
                                     {stage0->token_count, stage0->output_dim},
                                     mx::float16);
        const mx::array stage0_emb = mx::concatenate(
            {head_emb,
             mx::expand_dims(
                 mx::astype(mx::slice(stage0_audio, {0, 0},
                                      {stage0_tokens, stage0_audio.shape(1)}),
                            head_emb.dtype()),
                 0)},
            1);
        if (uses_draft) {
          draft_->Prefill(model_.decoder(), stage0_emb, caches,
                          held.draft_caches, /*need_output=*/false);
        } else {
          mx::eval(model_.decoder().Forward(stage0_emb, caches, {}, nullptr,
                                            &cancel,
                                            /*output_tail_tokens=*/-1));
          mx::eval(caches.back().Arrays());
        }
        const std::optional<AneEncodedBuffer> stage1 = stage1_future.get();
        const int tail_start = audio_start + stage0_tokens;
        const int tail_len = static_cast<int>(prompt_ids.size()) - tail_start;
        mx::array tail_emb = model_.EmbedTokens(mx::array(
            prompt_ids.data() + tail_start, {1, tail_len}, mx::int32));
        const int remaining_slots = audio_token_count - stage0_tokens;
        mx::array stage1_audio = stage0_audio;
        if (stage1.has_value()) {
          stage1_audio =
              mx::array(reinterpret_cast<const mx::float16_t *>(
                            stage1->float16_data.data()),
                        {stage1->token_count, stage1->output_dim}, mx::float16);
        } else {
          const mx::array mel_tail(
              mel_cpu.data.data(),
              {omni_common::kMelBinCount, mel_cpu.frame_count}, mx::float32);
          stage1_audio = model_.EncodeAudio(
              mx::slice(mel_tail, {0, cut_frames},
                        {omni_common::kMelBinCount, mel_cpu.frame_count}),
              options.layout, true);
        }
        const int fill_tail = std::min(remaining_slots, stage1_audio.shape(0));
        if (fill_tail > 0) {
          tail_emb = mx::slice_update(
              tail_emb,
              mx::expand_dims(
                  mx::astype(mx::slice(stage1_audio, {0, 0},
                                       {fill_tail, stage1_audio.shape(1)}),
                             tail_emb.dtype()),
                  0),
              {0, 0, 0}, {1, fill_tail, tail_emb.shape(2)});
        } else {
        }
        pipelined_tail_embeddings = std::move(tail_emb);
      } else {
      }
    } else if (std::optional<AneEncodedBuffer> single_ane =
                   model_.EncodeAudioAneBuffer(
                       mel_cpu.data.data(), omni_common::kMelBinCount,
                       mel_cpu.frame_count, mel_cpu.frame_count, 0,
                       options.layout, false);
               single_ane.has_value()) {
      const mx::array audio_features(
          reinterpret_cast<const mx::float16_t *>(
              single_ane->float16_data.data()),
          {single_ane->token_count, single_ane->output_dim}, mx::float16);
      pipelined_tail_embeddings =
          BuildPromptFromAudioFeatures(audio_features, mel_cpu.frame_count,
                                       samples.size(), options)
              .embeddings;
    } else {
    }
  } else {
  }
  const mx::array embeddings =
      refresh.has_value()
          ? refresh->embeddings
          : (pipelined_tail_embeddings.has_value()
                 ? *pipelined_tail_embeddings
                 : (precomputed_mel != nullptr
                        ? BuildPromptFromMel(*precomputed_mel, samples.size(),
                                             options)
                              .embeddings
                        : BuildPrompt(samples, options).embeddings));
  if (uses_draft) {
    draft_statistics = draft_->Decode(
        model_.decoder(), embeddings, guessed_ids, max_new_tokens, 0, commit,
        cancel, caches, held.draft_caches, &accepted_guess_token_count,
        &verified_guess_token_count);
  } else {
    // A penalty would have to apply to the guesses' logits too.
    const int guessed_count = options.repetition_penalty == 1.0f
                                  ? static_cast<int>(guessed_ids.size())
                                  : 0;
    verified_guess_token_count = guessed_count;
    std::optional<mx::array> next_token;
    bool finished = false;
    if (guessed_count == 0) {
      next_token = model_.decoder().ArgmaxLastLogits(model_.decoder().Forward(
          embeddings, caches, {}, nullptr, nullptr, /*output_tail_tokens=*/1));
    } else {
      // Note (XXXXRT666): the guesses ride in the prompt's pass; the logits
      // of the prompt's last position and of each guess check them.
      const mx::array hidden_states = model_.decoder().Forward(
          mx::concatenate({embeddings, model_.EmbedTokens(mx::array(
                                           guessed_ids.data(),
                                           {1, guessed_count}, mx::int32))},
                          1),
          caches, {}, nullptr, nullptr,
          /*output_tail_tokens=*/guessed_count + 1);
      const mx::array predicted = model_.decoder().ArgmaxLogits(hidden_states);
      mx::eval(predicted);
      const uint32_t *predicted_ids = predicted.data<uint32_t>();
      int accepted_count = 0;
      while (!finished && accepted_count < guessed_count &&
             static_cast<int>(predicted_ids[accepted_count]) ==
                 guessed_ids[accepted_count]) {
        finished = commit(guessed_ids[accepted_count]);
        ++accepted_count;
      }
      accepted_guess_token_count = accepted_count;
      for (KVCache &cache : caches) {
        cache.Trim(guessed_count - accepted_count);
      }
      next_token = mx::reshape(
          mx::slice(predicted, {accepted_count}, {accepted_count + 1}), {});
    }
    mx::async_eval({*next_token});
    if (!finished) {
      model_.decoder().DecodePlain(*next_token, caches,
                                   options.repetition_penalty, commit, cancel);
    } else {
    }
  }
  if (refresh.has_value()) {
    TrimTo(held, refresh->kept_length);
    *reuse = std::move(held);
  } else {
  }
  TranscriptionResult result =
      FinishedResult(output_ids, options, finish_reason, stopped_on_token_loop,
                     draft_statistics);
  result.reused_audio_token_count = reused_audio_token_count;
  result.reused_prompt_token_count = reused_prompt_token_count;
  if (injected_language_guess) {
    verified_guess_token_count = 0;
    accepted_guess_token_count = 0;
  } else {
  }
  result.verified_guess_token_count = verified_guess_token_count;
  result.accepted_guess_token_count = accepted_guess_token_count;
  return result;
}

bool Qwen3ASRTranscriber::IsStopToken(
    int token_id, const TranscriptionOptions &options) const {
  return token_id == im_end_id_ ||
         (options.stop_at_end_of_text && token_id == end_of_text_id_);
}

TranscriptionResult Qwen3ASRTranscriber::FinishedResult(
    const std::vector<int> &output_ids, const TranscriptionOptions &options,
    FinishReason finish_reason, bool stopped_on_token_loop,
    const DraftStatistics &draft_statistics) const {
  const bool ended_on_stop =
      !output_ids.empty() && IsStopToken(output_ids.back(), options);
  // Note (Minyi Tang): the repeats are the model feeding on its own output,
  // not speech, so the transcript keeps one copy of the looping unit.
  auto [text, language] = SplitOutput(
      stopped_on_token_loop ? CollapseTokenLoop(output_ids) : output_ids,
      options);
  TranscriptionResult result;
  result.text = options.prefix_text + text;
  result.language = language;
  result.generated_token_count =
      static_cast<int>(output_ids.size()) - (ended_on_stop ? 1 : 0);
  result.finish_reason = finish_reason;
  result.draft_statistics = draft_statistics;
  return result;
}

void Qwen3ASRTranscriber::TranscribeBatch(
    const std::vector<BatchRequest> &requests,
    const BatchFinished &on_finished) const {
  std::vector<BatchRow> rows = PrefillRows(requests, on_finished);
  if (!rows.empty()) {
    DecodeRows(requests, rows, on_finished);
  } else {
  }
}

// Each request prefills alone: prompts differ in length, and the encoder and
// prefill run once per request either way. A request that fails here ends with
// its error and joins no batch.
std::vector<Qwen3ASRTranscriber::BatchRow>
Qwen3ASRTranscriber::PrefillRows(const std::vector<BatchRequest> &requests,
                                 const BatchFinished &on_finished,
                                 bool allow_vad_trim) const {
  // Declared before next_ane_future so trimmed buffers outlive any background
  // ANE task on early exit or exception.
  std::vector<std::optional<std::vector<float>>> trimmed_storage(
      requests.size());
  std::vector<const std::vector<float> *> effective_samples(requests.size());
  const bool trim_pauses = allow_vad_trim && VadPauseTrimEnabled();
  for (size_t i = 0; i < requests.size(); ++i) {
    const TranscriptionOptions &opts = *requests[i].options;
    if (trim_pauses && !requests[i].cancel->load() &&
        opts.prefix_token_ids.empty() && opts.guessed_token_ids.empty()) {
      trimmed_storage[i] =
          omni_common::TrimLongSilencePauses(*requests[i].samples);
    } else {
    }
    effective_samples[i] = trimmed_storage[i].has_value()
                               ? &(*trimmed_storage[i])
                               : requests[i].samples;
  }

  struct PreparedAneAudio {
    int mel_frame_count = 0;
    std::optional<AneEncodedBuffer> encoded;
  };
  const auto launch_ane_audio =
      [&](size_t index) -> std::future<PreparedAneAudio> {
    return std::async(std::launch::async, [this, &requests, &effective_samples,
                                           index]() {
      PreparedAneAudio out;
      if (requests[index].cancel->load()) {
        return out;
      } else {
      }
      const TranscriptionOptions &opts = *requests[index].options;
      const omni_common::FinalStftFrame final_frame =
          opts.layout == AudioLayout::kReference
              ? omni_common::FinalStftFrame::kDropped
              : omni_common::FinalStftFrame::kKept;
      const std::vector<float> &samples = *effective_samples[index];
      const omni_common::LogMelBuffer mel_cpu = omni_common::ComputeLogMelCpu(
          samples.data(), samples.size(), final_frame);
      out.mel_frame_count = mel_cpu.frame_count;
      out.encoded = model_.EncodeAudioAneBuffer(
          mel_cpu.data.data(), omni_common::kMelBinCount, mel_cpu.frame_count,
          mel_cpu.frame_count, 0, opts.layout, false);
      return out;
    });
  };

  const bool pipeline_ane =
      requests.size() >= 2 && model_.UsesAneAudioEncoder();
  std::future<PreparedAneAudio> next_ane_future;
  size_t next_ane_index = requests.size();
  std::vector<BatchRow> rows;
  for (size_t i = 0; i < requests.size(); ++i) {
    try {
      PreparedAneAudio prepared_audio;
      bool has_prepared_audio = false;
      if (next_ane_future.valid() && next_ane_index == i) {
        prepared_audio = next_ane_future.get();
        has_prepared_audio = true;
      } else {
      }
      if (requests[i].cancel->load()) {
        throw GenerationCancelled();
      } else {
      }
      const TranscriptionOptions &opts = *requests[i].options;
      const std::vector<float> &samples = *effective_samples[i];
      const int max_new_tokens =
          MaxNewTokens(requests[i].samples->size(), opts);
      std::vector<KVCache> caches = model_.NewCaches();
      std::vector<KVCache> draft_caches =
          draft_.has_value() ? draft_->NewCaches() : std::vector<KVCache>();
      std::optional<mx::array> embeddings_opt;
      if (pipeline_ane && i == 0) {
        const omni_common::FinalStftFrame final_frame =
            opts.layout == AudioLayout::kReference
                ? omni_common::FinalStftFrame::kDropped
                : omni_common::FinalStftFrame::kKept;
        const omni_common::LogMelBuffer mel_cpu = omni_common::ComputeLogMelCpu(
            samples.data(), samples.size(), final_frame);
        const int window_frames = model_.WindowFrameCount();
        if (mel_cpu.frame_count > window_frames) {
          const int cut_frames = window_frames;
          const std::optional<AneEncodedBuffer> stage0 =
              model_.EncodeAudioAneBuffer(
                  mel_cpu.data.data(), omni_common::kMelBinCount, cut_frames,
                  mel_cpu.frame_count, 0, opts.layout, false);
          if (stage0.has_value()) {
            std::future<std::optional<AneEncodedBuffer>> stage1_future =
                std::async(std::launch::async, [&]() {
                  return model_.EncodeAudioAneBuffer(
                      mel_cpu.data.data(), omni_common::kMelBinCount,
                      mel_cpu.frame_count - cut_frames, mel_cpu.frame_count,
                      cut_frames, opts.layout, true);
                });
            const int audio_token_count =
                TokenCount(mel_cpu.frame_count, opts.layout);
            const std::vector<int> prompt_ids =
                PromptIds(audio_token_count, opts);
            const int audio_start = static_cast<int>(
                std::find(prompt_ids.begin(), prompt_ids.end(), audio_pad_id_) -
                prompt_ids.begin());
            const int stage0_tokens =
                std::min(stage0->token_count, audio_token_count);
            const mx::array head_emb = model_.EmbedTokens(
                mx::array(prompt_ids.data(), {1, audio_start}, mx::int32));
            const mx::array stage0_audio(
                reinterpret_cast<const mx::float16_t *>(
                    stage0->float16_data.data()),
                {stage0->token_count, stage0->output_dim}, mx::float16);
            const mx::array stage0_emb = mx::concatenate(
                {head_emb,
                 mx::expand_dims(mx::astype(mx::slice(stage0_audio, {0, 0},
                                                      {stage0_tokens,
                                                       stage0_audio.shape(1)}),
                                            head_emb.dtype()),
                                 0)},
                1);
            if (draft_.has_value()) {
              draft_->Prefill(model_.decoder(), stage0_emb, caches,
                              draft_caches, /*need_output=*/false);
            } else {
              mx::eval(model_.decoder().Forward(stage0_emb, caches, {}, nullptr,
                                                nullptr,
                                                /*output_tail_tokens=*/-1));
              mx::eval(caches.back().Arrays());
            }
            const std::optional<AneEncodedBuffer> stage1 = stage1_future.get();
            if (i + 1 < requests.size()) {
              next_ane_future = launch_ane_audio(i + 1);
              next_ane_index = i + 1;
            } else {
            }
            const int tail_start = audio_start + stage0_tokens;
            const int tail_len =
                static_cast<int>(prompt_ids.size()) - tail_start;
            mx::array tail_emb = model_.EmbedTokens(mx::array(
                prompt_ids.data() + tail_start, {1, tail_len}, mx::int32));
            const int remaining_slots = audio_token_count - stage0_tokens;
            mx::array stage1_audio = stage0_audio;
            if (stage1.has_value()) {
              stage1_audio = mx::array(
                  reinterpret_cast<const mx::float16_t *>(
                      stage1->float16_data.data()),
                  {stage1->token_count, stage1->output_dim}, mx::float16);
            } else {
              const mx::array mel_tail(
                  mel_cpu.data.data(),
                  {omni_common::kMelBinCount, mel_cpu.frame_count},
                  mx::float32);
              stage1_audio = model_.EncodeAudio(
                  mx::slice(mel_tail, {0, cut_frames},
                            {omni_common::kMelBinCount, mel_cpu.frame_count}),
                  opts.layout, true);
            }
            const int fill_tail =
                std::min(remaining_slots, stage1_audio.shape(0));
            if (fill_tail > 0) {
              tail_emb = mx::slice_update(
                  tail_emb,
                  mx::expand_dims(
                      mx::astype(mx::slice(stage1_audio, {0, 0},
                                           {fill_tail, stage1_audio.shape(1)}),
                                 tail_emb.dtype()),
                      0),
                  {0, 0, 0}, {1, fill_tail, tail_emb.shape(2)});
            } else {
            }
            embeddings_opt = std::move(tail_emb);
          } else {
          }
        } else {
        }
      } else {
      }
      if (!embeddings_opt.has_value()) {
        if (has_prepared_audio && prepared_audio.encoded.has_value()) {
          const mx::array audio_features(
              reinterpret_cast<const mx::float16_t *>(
                  prepared_audio.encoded->float16_data.data()),
              {prepared_audio.encoded->token_count,
               prepared_audio.encoded->output_dim},
              mx::float16);
          embeddings_opt = BuildPromptFromAudioFeatures(
                               audio_features, prepared_audio.mel_frame_count,
                               samples.size(), opts)
                               .embeddings;
        } else {
          embeddings_opt = BuildPrompt(samples, opts).embeddings;
        }
        // Overlap next request's LogMel + ANE AudioEncoder with current GPU
        // prefill so only the first request's first ANE window is exposed.
        if (pipeline_ane && i + 1 < requests.size()) {
          next_ane_future = launch_ane_audio(i + 1);
          next_ane_index = i + 1;
        } else {
        }
      } else {
      }
      const mx::array &embeddings = *embeddings_opt;
      std::vector<int> precommitted_ids;
      const bool guess_language =
          draft_.has_value() &&
          !NormalizeLanguage(opts.language.value_or("")).has_value() &&
          opts.prefix_token_ids.empty() && max_new_tokens >= 2 &&
          language_token_id_ >= 0;
      mx::array first_token = mx::array(0, mx::uint32);
      if (guess_language) {
        bool accepted_lang = false;
        first_token = draft_->PrefillAndVerifyGuess(
            model_.decoder(), embeddings, language_token_id_, caches,
            draft_caches, accepted_lang);
        if (accepted_lang) {
          precommitted_ids.push_back(language_token_id_);
        } else {
        }
      } else if (draft_.has_value()) {
        first_token = model_.decoder().ArgmaxLastLogits(draft_->Prefill(
            model_.decoder(), embeddings, caches, draft_caches));
      } else {
        first_token = model_.decoder().ArgmaxLastLogits(
            model_.decoder().Forward(embeddings, caches, {}, nullptr, nullptr,
                                     /*output_tail_tokens=*/1));
      }
      mx::async_eval({first_token});
      const int prompt_length = caches[0].offset();
      rows.push_back({i,
                      max_new_tokens,
                      {std::move(caches), prompt_length, first_token},
                      std::move(draft_caches),
                      std::move(precommitted_ids),
                      {}});
    } catch (...) {
      on_finished(i, {std::nullopt, std::current_exception()});
    }
  }
  return rows;
}

bool Qwen3ASRTranscriber::AcceptToken(BatchRow &row, int token_id,
                                      const TranscriptionOptions &options,
                                      BatchOutcome &outcome) const {
  row.output_ids.push_back(token_id);
  if (IsStopToken(token_id, options)) {
    outcome.result =
        FinishedResult(row.output_ids, options, FinishReason::kStop, false);
    return true;
  } else if (options.stop_on_token_loop && IsTokenLoop(row.output_ids)) {
    outcome.result =
        FinishedResult(row.output_ids, options, FinishReason::kStop, true);
    return true;
  } else if (static_cast<int>(row.output_ids.size()) >= row.max_new_tokens) {
    outcome.result =
        FinishedResult(row.output_ids, options, FinishReason::kLength, false);
    return true;
  } else {
    return false;
  }
}

void Qwen3ASRTranscriber::DecodeRows(const std::vector<BatchRequest> &requests,
                                     std::vector<BatchRow> &rows,
                                     const BatchFinished &on_finished) const {
  // Appends the token to its row; true once the row is done, its outcome set.
  const auto accept = [&](size_t index, int token_id) {
    BatchRow &row = rows[index];
    const BatchRequest &request = requests[row.request_index];
    if (request.cancel->load()) {
      row.outcome.error = std::make_exception_ptr(GenerationCancelled());
      return true;
    } else {
      return AcceptToken(row, token_id, *request.options, row.outcome);
    }
  };
  if (draft_.has_value()) {
    std::vector<omni_common::DraftSequence> sequences;
    for (BatchRow &row : rows) {
      sequences.push_back(
          {std::move(row.sequence), std::move(row.draft_caches),
           row.max_new_tokens - static_cast<int>(row.output_ids.size())});
    }
    draft_->DecodeGreedyBatch(
        model_.decoder(), sequences, accept,
        [&](size_t index, const DraftStatistics &statistics) {
          BatchRow &row = rows[index];
          if (row.outcome.result.has_value()) {
            row.outcome.result->draft_statistics = statistics;
          } else {
          }
          on_finished(row.request_index, std::move(row.outcome));
        });
  } else {
    std::vector<omni_common::PrefilledSequence> sequences;
    for (BatchRow &row : rows) {
      sequences.push_back(std::move(row.sequence));
    }
    model_.decoder().DecodeGreedyBatch(sequences, [&](size_t index,
                                                      int token_id) {
      const bool is_done = accept(index, token_id);
      if (is_done) {
        on_finished(rows[index].request_index, std::move(rows[index].outcome));
      } else {
      }
      return is_done;
    });
  }
}

std::pair<std::string, std::optional<std::string>>
Qwen3ASRTranscriber::SplitOutput(const std::vector<int> &output_ids,
                                 const TranscriptionOptions &options) const {
  const std::optional<size_t> marker =
      FindSubsequence(output_ids, asr_text_ids_);
  std::optional<std::string> detected;
  if (!options.language.has_value() && marker.has_value()) {
    const std::string prefix = Strip(tokenizer_.Decode(
        std::vector<int>(output_ids.begin(), output_ids.begin() + *marker),
        true));
    const size_t separator = prefix.find(' ');
    if (separator != std::string::npos &&
        omni_common::AsciiLowercase(prefix.substr(0, separator)) ==
            "language") {
      const std::string value = Strip(prefix.substr(separator + 1));
      if (!value.empty() && omni_common::AsciiLowercase(value) != "none") {
        detected = value;
      } else {
      }
    } else if (!prefix.empty()) {
      detected = prefix;
    } else {
    }
  } else {
  }
  const std::vector<int> transcript_ids =
      marker.has_value() ? std::vector<int>(output_ids.begin() + *marker +
                                                asr_text_ids_.size(),
                                            output_ids.end())
                         : output_ids;
  const std::string text = tokenizer_.Decode(transcript_ids, true);
  std::optional<std::string> language =
      NormalizeLanguage(options.language.value_or(""));
  if (!language.has_value() && detected.has_value()) {
    language = NormalizeLanguage(*detected);
  } else {
  }
  return {text, language};
}

omni_server::BatchRunner BatchableTranscriptionRunner() {
  return {[](const omni_server::Transcription &transcription) {
            return transcription.target<BatchableTranscription>() != nullptr;
          },
          [](const std::vector<omni_server::BatchItem> &items,
             const omni_server::BatchCompletion &finish) {
            std::vector<BatchRequest> requests;
            const Qwen3ASRTranscriber *transcriber = nullptr;
            for (const omni_server::BatchItem &item : items) {
              const auto *batchable =
                  item.transcription->target<BatchableTranscription>();
              transcriber = batchable->transcriber;
              requests.push_back(
                  {&batchable->samples, &batchable->options, item.cancel});
            }
            transcriber->TranscribeBatch(
                requests, [&](size_t i, BatchOutcome outcome) {
                  finish(i, std::move(outcome.result), outcome.error);
                });
          }};
}

} // namespace qwen3_asr
