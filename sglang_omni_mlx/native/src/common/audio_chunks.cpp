// SPDX-License-Identifier: Apache-2.0
#include "common/audio_chunks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace omni_common {

size_t QuietestAudioPosition(const std::vector<float> &samples,
                             size_t start_sample, size_t end_sample,
                             size_t window_samples) {
  if (start_sample > end_sample || end_sample > samples.size() ||
      window_samples == 0 || window_samples > end_sample - start_sample) {
    throw std::invalid_argument("the energy window must fit the audio range");
  } else {
  }
  const size_t window_count = end_sample - start_sample - window_samples + 1;
  // Note (XXXXRT666): a float32 rolling sum drifts by more than the gap
  // between quiet windows; float squares are exact in double.
  double window_sum = 0.0;
  for (size_t i = 0; i < window_samples; ++i) {
    const double sample = samples[start_sample + i];
    window_sum += sample * sample;
  }
  double minimum_sum = window_sum;
  size_t minimum_index = 0;
  for (size_t i = 1; i < window_count; ++i) {
    const double leaving = samples[start_sample + i - 1];
    const double entering = samples[start_sample + i + window_samples - 1];
    window_sum += entering * entering - leaving * leaving;
    if (window_sum < minimum_sum) {
      minimum_sum = window_sum;
      minimum_index = i;
    } else {
    }
  }
  return start_sample + minimum_index + window_samples / 2;
}

std::vector<std::pair<size_t, size_t>>
BoundedEnergyCutChunks(const std::vector<float> &samples,
                       size_t max_chunk_samples, size_t search_samples,
                       size_t window_samples, size_t min_tail_samples) {
  if (window_samples == 0 || window_samples > search_samples ||
      search_samples > max_chunk_samples ||
      min_tail_samples > max_chunk_samples / 2) {
    throw std::invalid_argument(
        "chunk counts must satisfy 0 < window <= search <= maximum and "
        "minimum tail <= maximum / 2");
  } else {
  }
  std::vector<std::pair<size_t, size_t>> chunks;
  for (size_t start_sample = 0; start_sample < samples.size();) {
    const size_t end_sample =
        start_sample +
        std::min(max_chunk_samples, samples.size() - start_sample);
    if (end_sample == samples.size()) {
      chunks.emplace_back(start_sample, end_sample);
      break;
    } else {
    }
    const size_t search_end_sample =
        std::min(end_sample, samples.size() - min_tail_samples);
    const size_t search_start_sample =
        search_end_sample -
        std::min(search_samples, search_end_sample - start_sample);
    const size_t cut_sample =
        search_end_sample - search_start_sample > window_samples
            ? std::max(start_sample + 1,
                       QuietestAudioPosition(samples, search_start_sample,
                                             search_end_sample, window_samples))
            : search_end_sample;
    chunks.emplace_back(start_sample, cut_sample);
    start_sample = cut_sample;
  }
  return chunks;
}

std::optional<std::vector<float>>
TrimLongSilencePauses(const std::vector<float> &samples) {
  constexpr size_t kFrameSamples = 320; // 20 ms at 16 kHz
  constexpr size_t kMinClipFrames = 50; // 1.0 s
  constexpr float kMinSpeechP90 = 0.010f;
  constexpr float kMinSnrRatio = 3.0f;
  constexpr float kAbsFloor = 0.0020f;
  constexpr float kRelSpeech = 0.040f;
  constexpr float kMaxThreshold = 0.0045f;
  constexpr float kNoiseMultiplier = 2.5f;
  constexpr int kLeadingCollarFrames = 11;  // 220 ms before onset
  constexpr int kTrailingCollarFrames = 12; // 240 ms after offset
  // Gap thresholds apply to dead silence remaining *outside* the collars, so
  // compressing gaps > 4 frames (80 ms) trims pauses > 540 ms down to 500 ms.
  constexpr int kMinPauseFrames = 4;       // > 540 ms total pause
  constexpr int kKeepPauseFrames = 2;      // 500 ms kept in middle
  constexpr int kKeepEdgeFrames = 2;       // 260/280 ms kept at start/end
  constexpr size_t kCrossfadeSamples = 80; // 5 ms linear crossfade

  const size_t frame_count = samples.size() / kFrameSamples;
  if (frame_count < kMinClipFrames) {
    return std::nullopt;
  } else {
  }

  std::vector<float> rms(frame_count);
  for (size_t f = 0; f < frame_count; ++f) {
    const float *ptr = samples.data() + f * kFrameSamples;
    double sum_sq = 0.0;
    for (size_t i = 0; i < kFrameSamples; ++i) {
      const double v = ptr[i];
      sum_sq += v * v;
    }
    rms[f] = static_cast<float>(
        std::sqrt(sum_sq / static_cast<double>(kFrameSamples)));
  }

  std::vector<float> sorted_rms = rms;
  std::sort(sorted_rms.begin(), sorted_rms.end());
  const float p10 = sorted_rms[static_cast<size_t>(frame_count * 0.10)];
  const float p90 = sorted_rms[static_cast<size_t>(frame_count * 0.90)];
  if (p90 < kMinSpeechP90 || p90 < p10 * kMinSnrRatio) {
    return std::nullopt;
  } else {
  }

  const float noise_bound = std::max(kAbsFloor, p10 * kNoiseMultiplier);
  const float threshold =
      std::min(kMaxThreshold, std::min(p90 * kRelSpeech, noise_bound));

  std::vector<uint8_t> active(frame_count, 0);
  size_t raw_active = 0;
  for (size_t f = 0; f < frame_count; ++f) {
    if (rms[f] >= threshold) {
      active[f] = 1;
      ++raw_active;
    } else {
    }
  }
  if (raw_active < frame_count / 10) {
    return std::nullopt;
  } else {
  }

  const int n_frames = static_cast<int>(frame_count);
  std::vector<uint8_t> keep(frame_count, 0);
  for (int f = 0; f < n_frames; ++f) {
    if (active[static_cast<size_t>(f)] != 0) {
      const int lo = std::max(0, f - kLeadingCollarFrames);
      const int hi = std::min(n_frames - 1, f + kTrailingCollarFrames);
      for (int k = lo; k <= hi; ++k) {
        keep[static_cast<size_t>(k)] = 1;
      }
    } else {
    }
  }

  std::vector<std::pair<int, int>> ranges;
  int f = 0;
  while (f < n_frames) {
    if (keep[static_cast<size_t>(f)] != 0) {
      const int start = f;
      while (f < n_frames && keep[static_cast<size_t>(f)] != 0) {
        ++f;
      }
      ranges.emplace_back(start, f);
    } else {
      const int start = f;
      while (f < n_frames && keep[static_cast<size_t>(f)] == 0) {
        ++f;
      }
      const int len = f - start;
      if (start == 0) {
        if (len > kKeepEdgeFrames) {
          ranges.emplace_back(f - kKeepEdgeFrames, f);
        } else {
          ranges.emplace_back(start, f);
        }
      } else if (f == n_frames) {
        if (len > kKeepEdgeFrames) {
          ranges.emplace_back(start, start + kKeepEdgeFrames);
        } else {
          ranges.emplace_back(start, f);
        }
      } else if (len > kMinPauseFrames) {
        const int half = kKeepPauseFrames / 2;
        if (half > 0) {
          ranges.emplace_back(start, start + half);
          ranges.emplace_back(f - (kKeepPauseFrames - half), f);
        } else {
        }
      } else {
        ranges.emplace_back(start, f);
      }
    }
  }

  std::vector<std::pair<int, int>> merged;
  for (const auto &range : ranges) {
    if (!merged.empty() && merged.back().second == range.first) {
      merged.back().second = range.second;
    } else {
      merged.push_back(range);
    }
  }
  int kept_frames = 0;
  for (const auto &range : merged) {
    kept_frames += range.second - range.first;
  }
  const int saved_frames = n_frames - kept_frames;
  if (saved_frames < std::max(25, n_frames / 20)) {
    return std::nullopt;
  } else {
  }

  std::vector<float> out;
  out.reserve(static_cast<size_t>(kept_frames) * kFrameSamples + kFrameSamples);
  for (size_t i = 0; i < merged.size(); ++i) {
    const size_t start_sample =
        static_cast<size_t>(merged[i].first) * kFrameSamples;
    const size_t end_sample =
        (merged[i].second == n_frames)
            ? samples.size()
            : static_cast<size_t>(merged[i].second) * kFrameSamples;
    if (i > 0 && out.size() >= kCrossfadeSamples &&
        (end_sample - start_sample) >= kCrossfadeSamples) {
      const size_t base = out.size() - kCrossfadeSamples;
      for (size_t k = 0; k < kCrossfadeSamples; ++k) {
        const float alpha =
            static_cast<float>(k) / static_cast<float>(kCrossfadeSamples);
        out[base + k] =
            out[base + k] * (1.0f - alpha) + samples[start_sample + k] * alpha;
      }
      out.insert(out.end(), samples.begin() + start_sample + kCrossfadeSamples,
                 samples.begin() + end_sample);
    } else {
      out.insert(out.end(), samples.begin() + start_sample,
                 samples.begin() + end_sample);
    }
  }
  return out;
}

} // namespace omni_common
