// SPDX-License-Identifier: Apache-2.0
#include "common/audio.h"
#include "common/audio_chunks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

void TestQuietestWindow() {
  std::vector<float> samples(40, 1.0f);
  std::fill(samples.begin() + 4, samples.begin() + 8, 0.0f);
  std::fill(samples.begin() + 25, samples.begin() + 29, 0.0f);
  Require(omni_common::QuietestAudioPosition(samples, 20, 35, 4) == 27,
          "the search must not use a quieter window outside its range");
  Require(omni_common::QuietestAudioPosition(samples, 0, 40, 4) == 6,
          "equal minima must select the earliest complete window");
  Require(omni_common::QuietestAudioPosition(samples, 25, 29, 4) == 27,
          "one complete window must return its center");
  std::fill(samples.begin() + 31, samples.begin() + 35, 0.0f);
  Require(omni_common::QuietestAudioPosition(samples, 29, 35, 4) == 33,
          "the final complete window must be included in the search");
  Require(omni_common::QuietestAudioPosition(samples, 0, 4, 3) == 1,
          "an odd window center must round down");
}

void TestBackwardQuietCut() {
  std::vector<float> samples(65, 1.0f);
  std::fill(samples.begin() + 26, samples.begin() + 28, 0.5f);
  std::fill(samples.begin() + 30, samples.begin() + 32, 0.0f);
  const auto chunks = omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 0);
  Require(chunks.front().second == 27,
          "a quiet cut must precede the cap, even with quieter audio after it");
  Require(chunks.back().second == samples.size(),
          "quiet cuts must retain the tail of the recording");
}

// Loud audio made float32 rolling sums drift past the gap between two quiet
// spans, so the cut landed in the louder one.
void TestQuietCutAfterLoudAudio() {
  constexpr size_t sample_rate = 16000;
  constexpr size_t max_chunk_samples = 30 * sample_rate;
  constexpr size_t search_samples = 5 * sample_rate;
  constexpr size_t window_samples = sample_rate / 10;
  constexpr size_t search_start_sample = max_chunk_samples - search_samples;
  constexpr std::uint32_t noise_multiplier = 1664525;
  constexpr std::uint32_t noise_increment = 1013904223;
  std::vector<float> samples(32 * sample_rate);
  std::uint32_t noise_state = 2;
  for (size_t i = 0; i < search_samples; ++i) {
    noise_state = noise_state * noise_multiplier + noise_increment;
    int pcm_sample = static_cast<int>(noise_state >> 16) - 32768;
    if (i >= sample_rate / 4 && i < 2 * sample_rate / 5) {
      pcm_sample = 16;
    } else if (i >= 4 * sample_rate && i < 17 * sample_rate / 4) {
      pcm_sample = 32;
    } else {
    }
    samples[search_start_sample + i] =
        static_cast<float>(pcm_sample) / 32768.0f;
  }
  // The earliest window wholly inside the quieter span starts at 0.25 s.
  const size_t expected_cut_sample =
      search_start_sample + sample_rate / 4 + window_samples / 2;
  const size_t cut_sample = omni_common::QuietestAudioPosition(
      samples, search_start_sample, max_chunk_samples, window_samples);
  Require(cut_sample == expected_cut_sample,
          "the quietest window must win after loud audio: expected sample " +
              std::to_string(expected_cut_sample) + ", found " +
              std::to_string(cut_sample));
  const auto chunks = omni_common::BoundedEnergyCutChunks(
      samples, max_chunk_samples, search_samples, window_samples, sample_rate);
  Require(chunks.front().second == expected_cut_sample,
          "bounded chunks must cut at the quietest window after loud audio");
}

void TestFlatAudio() {
  const std::vector<float> samples(61, 0.5f);
  const auto chunks = omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 0);
  Require(chunks.front().second == 26,
          "an energy tie must choose the first complete window");
  const auto no_search =
      omni_common::BoundedEnergyCutChunks(samples, 30, 2, 2, 0);
  Require(no_search.front().second == 30,
          "without multiple candidate windows the cut must stay at the cap");
}

void TestCoverage() {
  for (const size_t max_samples :
       {size_t{1}, size_t{2}, size_t{17}, size_t{30}}) {
    std::vector<size_t> sample_counts(4 * max_samples + 2);
    std::iota(sample_counts.begin(), sample_counts.end(), size_t{0});
    sample_counts.push_back(41 * max_samples + 7);
    for (const size_t sample_count : sample_counts) {
      const std::vector<float> samples(sample_count, 0.5f);
      for (const size_t min_tail_samples :
           {size_t{0}, max_samples / 3, max_samples / 2}) {
        for (const size_t search_samples :
             {std::max(size_t{1}, max_samples / 3), max_samples}) {
          for (const size_t window_samples : {size_t{1}, search_samples}) {
            const auto chunks = omni_common::BoundedEnergyCutChunks(
                samples, max_samples, search_samples, window_samples,
                min_tail_samples);
            size_t next_sample = 0;
            for (const auto &[start_sample, end_sample] : chunks) {
              Require(start_sample == next_sample &&
                          start_sample < end_sample &&
                          end_sample <= sample_count,
                      "chunks must be contiguous without loss or duplication");
              Require(end_sample - start_sample <= max_samples,
                      "no chunk may exceed the encoder's sample limit");
              next_sample = end_sample;
            }
            Require(next_sample == sample_count,
                    "the final sample must be covered");
            if (sample_count > max_samples) {
              Require(chunks.back().second - chunks.back().first >=
                          min_tail_samples,
                      "the final chunk must retain the requested context");
            } else if (sample_count > 0) {
              Require(chunks.size() == 1 && chunks.front().first == 0 &&
                          chunks.front().second == sample_count,
                      "short audio must remain whole and unpadded");
            } else {
              Require(chunks.empty(), "empty audio must not create a chunk");
            }
          }
        }
      }
    }
  }
}

void TestMinimumTail() {
  std::vector<float> samples(31, 1.0f);
  std::fill(samples.begin() + 19, samples.begin() + 21, 0.5f);
  std::fill(samples.begin() + 26, samples.begin() + 28, 0.0f);
  const auto untailed_chunks =
      omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 0);
  Require(untailed_chunks.front().second == 27,
          "without a minimum tail the cut must stay at the quietest window");
  const auto chunks =
      omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 10);
  Require(chunks.size() == 2 && chunks.front().second == 20 &&
              chunks.back().first == 20 && chunks.back().second == 31,
          "a short final tail must move the preceding quiet search earlier");
  const auto no_search =
      omni_common::BoundedEnergyCutChunks(samples, 30, 2, 2, 10);
  Require(no_search.front().second == 21 &&
              no_search.back().second - no_search.back().first == 10,
          "a single-window search must still reserve the minimum tail");
}

void TestInvalidCounts() {
  const std::vector<float> samples(10, 0.5f);
  for (const auto &[max_samples, search_samples, window_samples] :
       {std::tuple<size_t, size_t, size_t>{0, 0, 0},
        {5, 0, 1},
        {5, 2, 0},
        {5, 2, 3},
        {5, 6, 1}}) {
    bool rejected = false;
    try {
      omni_common::BoundedEnergyCutChunks(samples, max_samples, search_samples,
                                          window_samples, 0);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "invalid chunk counts must fail before planning");
  }
  for (const auto &[max_samples, min_tail_samples] :
       {std::pair<size_t, size_t>{0, 1}, {1, 1}, {5, 3}, {30, 16}}) {
    bool rejected = false;
    try {
      omni_common::BoundedEnergyCutChunks(samples, max_samples, 1, 1,
                                          min_tail_samples);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "minimum tails greater than half the cap must fail");
  }
  for (const auto &[start_sample, end_sample, window_samples] :
       {std::tuple<size_t, size_t, size_t>{5, 4, 1},
        {0, 11, 1},
        {0, 10, 0},
        {0, 1, 2},
        {5, 5, 1}}) {
    bool rejected = false;
    try {
      omni_common::QuietestAudioPosition(samples, start_sample, end_sample,
                                         window_samples);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "invalid energy windows must fail before reading audio");
  }
}

void TestComputeLogMelCpuParity() {
  std::vector<float> samples(40000);
  for (size_t i = 0; i < samples.size(); ++i) {
    const float t = static_cast<float>(i) / 16000.0f;
    samples[i] = 0.45f * std::sin(2.0f * 3.14159265f * 440.0f * t) +
                 0.25f * std::cos(2.0f * 3.14159265f * 1320.0f * t) +
                 0.10f * std::sin(2.0f * 3.14159265f * 3100.0f * t);
  }
  for (const omni_common::FinalStftFrame mode :
       {omni_common::FinalStftFrame::kDropped,
        omni_common::FinalStftFrame::kKept}) {
    const mlx::core::array ref =
        mlx::core::contiguous(omni_common::LogMel(samples, mode));
    mlx::core::eval(ref);
    const omni_common::LogMelBuffer cpu =
        omni_common::ComputeLogMelCpu(samples.data(), samples.size(), mode);
    Require(ref.shape(0) == omni_common::kMelBinCount, "unexpected mel bins");
    Require(ref.shape(1) == cpu.frame_count, "CPU LogMel frame count mismatch");
    const float *ref_ptr = ref.data<float>();
    float max_diff = 0.0f;
    for (size_t i = 0; i < cpu.data.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(ref_ptr[i] - cpu.data[i]));
    }
    Require(max_diff < 2e-4f,
            "CPU LogMel max_diff too large: " + std::to_string(max_diff));
  }
}

void TestTrimLongSilencePauses() {
  constexpr size_t sample_rate = 16000;
  // Short clip (< 1 s), pure silence, and flat constant-energy noise must
  // return std::nullopt without copying or trimming.
  Require(!omni_common::TrimLongSilencePauses(std::vector<float>(8000, 0.1f))
               .has_value(),
          "clips shorter than 1 s must not be trimmed");
  Require(!omni_common::TrimLongSilencePauses(
               std::vector<float>(4 * sample_rate, 0.0f))
               .has_value(),
          "pure silence must not be trimmed");
  Require(!omni_common::TrimLongSilencePauses(
               std::vector<float>(4 * sample_rate, 0.05f))
               .has_value(),
          "flat constant-amplitude audio (low SNR) must not be trimmed");

  // Two speech segments separated by a 2 s dead pause, with 1 s leading and
  // trailing silence: dead pauses must compress while preserving active speech.
  std::vector<float> two_segment(6 * sample_rate, 0.0f);
  for (size_t i = 0; i < sample_rate; ++i) {
    const float phase = 2.0f * 3.14159265f * 440.0f * static_cast<float>(i) /
                        static_cast<float>(sample_rate);
    const float sample = 0.20f * std::sin(phase);
    two_segment[sample_rate + i] = sample;
    two_segment[4 * sample_rate + i] = sample;
  }
  const std::optional<std::vector<float>> trimmed =
      omni_common::TrimLongSilencePauses(two_segment);
  Require(trimmed.has_value(),
          "long dead pauses between speech segments must be trimmed");
  // Expected kept length: 2 s speech + collars + retained edges/pause (~3.38
  // s), well below the 6 s input and well above the 2 s raw speech.
  Require(trimmed->size() < 4 * sample_rate &&
              trimmed->size() > 5 * sample_rate / 2,
          "trimmed length out of expected bounds: " +
              std::to_string(trimmed->size()));
  float trimmed_energy = 0.0f;
  float original_energy = 0.0f;
  for (const float value : *trimmed) {
    trimmed_energy += value * value;
  }
  for (const float value : two_segment) {
    original_energy += value * value;
  }
  Require(std::fabs(trimmed_energy - original_energy) < 1e-3f * original_energy,
          "pause trimming must preserve active speech energy");

  // Quiet speaker regression guard: a clip with p90 ~= 0.02 and a quiet word
  // at RMS ~= 0.003 followed by a >2.5 s dead pause must keep the quiet word
  // intact (a fixed 0.008 threshold would drop it) while trimming the pause.
  std::vector<float> quiet_speaker(8 * sample_rate, 0.0f);
  for (size_t i = 0; i < sample_rate; ++i) {
    const float phase = 2.0f * 3.14159265f * 300.0f * static_cast<float>(i) /
                        static_cast<float>(sample_rate);
    quiet_speaker[sample_rate + i] = 0.028f * std::sin(phase);
    quiet_speaker[6 * sample_rate + i] = 0.028f * std::sin(phase);
  }
  // Place a quiet 0.5 s word (RMS ~= 0.003) starting 0.4 s after segment 1,
  // outside the trailing hangover collar so only the speech-relative threshold
  // keeps it.
  const size_t quiet_word_start = 2 * sample_rate + 4 * sample_rate / 10;
  const size_t quiet_word_length = sample_rate / 2;
  float quiet_word_energy = 0.0f;
  for (size_t i = 0; i < quiet_word_length; ++i) {
    const float phase = 2.0f * 3.14159265f * 600.0f * static_cast<float>(i) /
                        static_cast<float>(sample_rate);
    const float sample = 0.0042f * std::sin(phase);
    quiet_speaker[quiet_word_start + i] = sample;
    quiet_word_energy += sample * sample;
  }
  const std::optional<std::vector<float>> quiet_trimmed =
      omni_common::TrimLongSilencePauses(quiet_speaker);
  Require(quiet_trimmed.has_value(),
          "quiet-speaker dead pauses must still be trimmed");
  Require(quiet_trimmed->size() < 6 * sample_rate,
          "quiet-speaker trimming must shorten long dead pauses");
  float quiet_original_energy = 0.0f;
  float quiet_trimmed_energy = 0.0f;
  for (const float value : quiet_speaker) {
    quiet_original_energy += value * value;
  }
  for (const float value : *quiet_trimmed) {
    quiet_trimmed_energy += value * value;
  }
  Require(std::fabs(quiet_trimmed_energy - quiet_original_energy) <
              0.1f * quiet_word_energy,
          "speech-relative VAD must not drop quiet speech words");
}

} // namespace

int main() {
  try {
    TestQuietestWindow();
    TestCoverage();
    TestBackwardQuietCut();
    TestQuietCutAfterLoudAudio();
    TestFlatAudio();
    TestMinimumTail();
    TestInvalidCounts();
    TestComputeLogMelCpuParity();
    TestTrimLongSilencePauses();
    std::cout << "audio chunk tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
