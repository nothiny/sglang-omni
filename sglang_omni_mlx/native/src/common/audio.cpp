// SPDX-License-Identifier: Apache-2.0
#include "common/audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace omni_common {

namespace mx = mlx::core;

namespace {

constexpr float kPcm16FullScale = 32768.0f;
// The CUDA server's encode_pcm scales by 32767, not 32768.
constexpr float kPcm16OutputScale = 32767.0f;
constexpr uint16_t kWavFormatPcm = 1;
constexpr uint16_t kWavFormatFloat = 3;

uint32_t ReadU32(std::string_view bytes, size_t offset) {
  uint32_t value = 0;
  std::memcpy(&value, bytes.data() + offset, sizeof(value));
  return value;
}

uint16_t ReadU16(std::string_view bytes, size_t offset) {
  uint16_t value = 0;
  std::memcpy(&value, bytes.data() + offset, sizeof(value));
  return value;
}

float HertzToMel(float frequency_hz, float linear_step_hz, float min_log_hz,
                 float min_log_mel, float log_step) {
  if (frequency_hz < min_log_hz) {
    return frequency_hz / linear_step_hz;
  } else {
    return min_log_mel + std::log(frequency_hz / min_log_hz) / log_step;
  }
}

float MelToHertz(float mel, float linear_step_hz, float min_log_hz,
                 float min_log_mel, float log_step) {
  if (mel < min_log_mel) {
    return linear_step_hz * mel;
  } else {
    return min_log_hz * std::exp(log_step * (mel - min_log_mel));
  }
}

std::vector<float> BuildMelFilterBank(int mel_bin_count, int fft_size) {
  const int frequency_bin_count = fft_size / 2 + 1;
  const float linear_step_hz = 200.0f / 3.0f;
  const float min_log_hz = 1000.0f;
  const float min_log_mel = min_log_hz / linear_step_hz;
  const float log_step = std::log(6.4f) / 27.0f;

  std::vector<float> bin_frequencies_hz(frequency_bin_count);
  for (int i = 0; i < frequency_bin_count; ++i) {
    bin_frequencies_hz[i] = static_cast<float>(i) *
                            static_cast<float>(kSampleRate) /
                            static_cast<float>(fft_size);
  }
  const float mel_max =
      HertzToMel(static_cast<float>(kSampleRate) / 2.0f, linear_step_hz,
                 min_log_hz, min_log_mel, log_step);
  std::vector<float> edges_hz(mel_bin_count + 2);
  for (int i = 0; i < mel_bin_count + 2; ++i) {
    edges_hz[i] = MelToHertz(static_cast<float>(i) * mel_max /
                                 static_cast<float>(mel_bin_count + 1),
                             linear_step_hz, min_log_hz, min_log_mel, log_step);
  }
  std::vector<float> filters(
      static_cast<size_t>(frequency_bin_count) * mel_bin_count, 0.0f);
  for (int mel_bin = 0; mel_bin < mel_bin_count; ++mel_bin) {
    const float low = edges_hz[mel_bin];
    const float center = edges_hz[mel_bin + 1];
    const float high = edges_hz[mel_bin + 2];
    const float normalization = 2.0f / (high - low);
    for (int frequency_bin = 0; frequency_bin < frequency_bin_count;
         ++frequency_bin) {
      const float frequency_hz = bin_frequencies_hz[frequency_bin];
      float weight = 0.0f;
      if (low <= frequency_hz && frequency_hz < center) {
        weight = (frequency_hz - low) / (center - low);
      } else if (center <= frequency_hz && frequency_hz <= high) {
        weight = (high - frequency_hz) / (high - center);
      } else {
        weight = 0.0f;
      }
      filters[static_cast<size_t>(frequency_bin) * mel_bin_count + mel_bin] =
          weight * normalization;
    }
  }
  return filters;
}

std::vector<float> BuildPeriodicHannWindow() {
  std::vector<float> window(kFftSize);
  const float denominator = static_cast<float>(kFftSize);
  // Note (Jiaxin Deng): Swift's Float.pi, one float step below (float)M_PI.
  const float pi = std::nextafter(static_cast<float>(M_PI), 0.0f);
  for (int n = 0; n < kFftSize; ++n) {
    window[n] =
        0.5f *
        (1.0f - std::cos(2.0f * pi * static_cast<float>(n) / denominator));
  }
  return window;
}

} // namespace

std::vector<float> DecodeWav(std::string_view wav_bytes, int sample_rate) {
  if (wav_bytes.size() < 12 || wav_bytes.substr(0, 4) != "RIFF" ||
      wav_bytes.substr(8, 4) != "WAVE") {
    throw std::invalid_argument("audio must be a RIFF/WAVE file");
  } else {
  }
  size_t offset = 12;
  bool have_format = false;
  uint16_t audio_format = 0;
  uint16_t channel_count = 0;
  uint32_t file_sample_rate = 0;
  uint16_t bits_per_sample = 0;
  while (offset + 8 <= wav_bytes.size()) {
    const std::string_view chunk_id = wav_bytes.substr(offset, 4);
    const uint32_t chunk_size = ReadU32(wav_bytes, offset + 4);
    const size_t body_offset = offset + 8;
    const size_t body_size =
        std::min<size_t>(chunk_size, wav_bytes.size() - body_offset);
    if (chunk_id == "fmt ") {
      if (body_size < 16) {
        throw std::invalid_argument("WAV fmt chunk is truncated");
      } else {
      }
      audio_format = ReadU16(wav_bytes, body_offset);
      channel_count = ReadU16(wav_bytes, body_offset + 2);
      file_sample_rate = ReadU32(wav_bytes, body_offset + 4);
      bits_per_sample = ReadU16(wav_bytes, body_offset + 14);
      have_format = true;
    } else if (chunk_id == "data") {
      if (!have_format || channel_count != 1 ||
          file_sample_rate != static_cast<uint32_t>(sample_rate)) {
        const std::string kilohertz =
            sample_rate % 1000 == 0
                ? std::to_string(sample_rate / 1000)
                : std::to_string(sample_rate / 1000) + "." +
                      std::to_string(sample_rate % 1000 / 100);
        throw std::invalid_argument("audio must be " + kilohertz + " kHz mono");
      } else if (audio_format == kWavFormatPcm && bits_per_sample == 16) {
        std::vector<float> samples(body_size / 2);
        for (size_t i = 0; i < samples.size(); ++i) {
          int16_t value = 0;
          std::memcpy(&value, wav_bytes.data() + body_offset + 2 * i,
                      sizeof(value));
          samples[i] = static_cast<float>(value) / kPcm16FullScale;
        }
        return samples;
      } else if (audio_format == kWavFormatFloat && bits_per_sample == 32) {
        std::vector<float> samples(body_size / 4);
        std::memcpy(samples.data(), wav_bytes.data() + body_offset,
                    samples.size() * 4);
        return samples;
      } else {
        throw std::invalid_argument("audio must be PCM16 or float32 WAV");
      }
    } else {
    }
    offset = body_offset + chunk_size + (chunk_size & 1u);
  }
  throw std::invalid_argument("WAV file has no data chunk");
}

std::string Pcm16Bytes(const std::vector<float> &samples) {
  std::string bytes;
  bytes.reserve(samples.size() * 2);
  for (const float sample : samples) {
    // Note (Minyi Tang): NaN becomes silence, since std::clamp passes it
    // through and casting NaN to an integer is undefined.
    const float bounded =
        std::isnan(sample) ? 0.0f : std::clamp(sample, -1.0f, 1.0f);
    const auto value = static_cast<int16_t>(bounded * kPcm16OutputScale);
    bytes.push_back(static_cast<char>(value & 0xff));
    bytes.push_back(static_cast<char>((value >> 8) & 0xff));
  }
  return bytes;
}

std::string WavBytes(const std::string &pcm, int sample_rate,
                     int channel_count) {
  std::string bytes;
  const auto append = [&](uint32_t value, int size) {
    for (int index = 0; index < size; ++index) {
      bytes.push_back(static_cast<char>((value >> (8 * index)) & 0xff));
    }
  };
  const auto data_size = static_cast<uint32_t>(pcm.size());
  bytes += "RIFF";
  append(36 + data_size, 4);
  bytes += "WAVEfmt ";
  append(16, 4);                              // fmt chunk size
  append(1, 2);                               // PCM
  append(channel_count, 2);                   // channels
  append(sample_rate, 4);                     // frames per second
  append(sample_rate * 2 * channel_count, 4); // bytes per second
  append(2 * channel_count, 2);               // bytes per frame
  append(16, 2);                              // bits per sample
  bytes += "data";
  append(data_size, 4);
  return bytes + pcm;
}

const std::vector<float> &MelFilterBank(int mel_bin_count, int fft_size) {
  static std::mutex mutex;
  static std::map<std::pair<int, int>, std::vector<float>> filters_by_shape;
  const std::lock_guard<std::mutex> lock(mutex);
  const std::pair<int, int> shape = {mel_bin_count, fft_size};
  auto found = filters_by_shape.find(shape);
  if (found == filters_by_shape.end()) {
    found = filters_by_shape
                .emplace(shape, BuildMelFilterBank(mel_bin_count, fft_size))
                .first;
  } else {
  }
  return found->second;
}

const std::vector<float> &PeriodicHannWindow() {
  static const std::vector<float> window = BuildPeriodicHannWindow();
  return window;
}

const mx::array &CachedHannWindowArray() {
  static const mx::array *const window =
      new mx::array(PeriodicHannWindow().data(), {kFftSize}, mx::float32);
  return *window;
}

const mx::array &CachedMelFilterBankArray() {
  static const mx::array *const filters = new mx::array(
      MelFilterBank().data(), {kFftSize / 2 + 1, kMelBinCount}, mx::float32);
  return *filters;
}

mx::array LogMel(const std::vector<float> &samples,
                 FinalStftFrame final_frame) {
  std::vector<float> padded_samples = samples;
  if (padded_samples.size() < static_cast<size_t>(kFftSize)) {
    // Note (Jiaxin Deng): reflect padding needs more than half a window, so a
    // tail this short (a realtime cut) is zero-filled to one window.
    padded_samples.resize(kFftSize, 0.0f);
  } else {
  }
  const int sample_count = static_cast<int>(padded_samples.size());
  const mx::array audio(padded_samples.data(), {sample_count}, mx::float32);
  constexpr int padding = kFftSize / 2;
  const mx::array head = mx::slice(audio, {padding}, {0}, {-1});
  const mx::array tail =
      mx::slice(audio, {sample_count - 2}, {sample_count - padding - 2}, {-1});
  const mx::array padded = mx::concatenate({head, audio, tail});
  const int frame_count = 1 + (padded.shape(0) - kFftSize) / kHopLength;
  const mx::array frames =
      mx::as_strided(padded, {frame_count, kFftSize}, {kHopLength, 1}, 0);
  const mx::array &window = CachedHannWindowArray();
  mx::array power =
      mx::square(mx::abs(mx::fft::rfft(mx::multiply(frames, window), 1)));
  if (final_frame == FinalStftFrame::kDropped) {
    power = mx::slice(power, {0, 0}, {power.shape(0) - 1, power.shape(1)});
  } else {
  }
  const mx::array &filters = CachedMelFilterBankArray();
  mx::array log_spectrum = mx::log10(
      mx::maximum(mx::matmul(power, filters), mx::array(kLogMelFloor)));
  log_spectrum =
      mx::maximum(log_spectrum, mx::subtract(mx::max(log_spectrum),
                                             mx::array(kLogMelDynamicRange)));
  return mx::transpose(
      mx::divide(mx::add(log_spectrum, mx::array(4.0f)), mx::array(4.0f)));
}

const std::vector<float> &WindowedDftBasis() {
  static const std::vector<float> basis = []() {
    constexpr int freq_bins = kFftSize / 2 + 1;
    constexpr int cols = freq_bins * 2;
    const std::vector<float> &window = PeriodicHannWindow();
    std::vector<float> table(static_cast<size_t>(kFftSize) * cols);
    const double two_pi_over_n = 2.0 * M_PI / static_cast<double>(kFftSize);
    for (int n = 0; n < kFftSize; ++n) {
      const double w = static_cast<double>(window[n]);
      float *row = table.data() + static_cast<size_t>(n) * cols;
      for (int k = 0; k < freq_bins; ++k) {
        const double angle = two_pi_over_n * static_cast<double>(k * n);
        row[2 * k] = static_cast<float>(w * std::cos(angle));
        row[2 * k + 1] = static_cast<float>(-w * std::sin(angle));
      }
    }
    return table;
  }();
  return basis;
}

LogMelBuffer ComputeLogMelCpuForBins(const float *samples, size_t sample_count,
                                     FinalStftFrame final_frame,
                                     int mel_bin_count) {
  const size_t min_count = std::max<size_t>(sample_count, kFftSize);
  constexpr size_t padding = kFftSize / 2;
  std::vector<float> padded(min_count + 2 * padding, 0.0f);
  std::memcpy(padded.data() + padding, samples, sample_count * sizeof(float));
  for (size_t i = 0; i < padding; ++i) {
    padded[i] = padded[padding + (padding - i)];
    padded[padding + min_count + i] = padded[padding + min_count - 2 - i];
  }
  const int raw_frame_count =
      1 + static_cast<int>((padded.size() - kFftSize) / kHopLength);
  const int frame_count = final_frame == FinalStftFrame::kDropped
                              ? raw_frame_count - 1
                              : raw_frame_count;
  constexpr int freq_bins = kFftSize / 2 + 1;
  constexpr int dft_cols = freq_bins * 2;
  const std::vector<float> &filters = MelFilterBank(mel_bin_count);
  std::vector<float> power(static_cast<size_t>(frame_count) * freq_bins, 0.0f);
  std::vector<float> mel_power(static_cast<size_t>(frame_count) * mel_bin_count,
                               0.0f);
#ifdef __APPLE__
  // Windowed real-to-complex length-400 STFT + mel projection via two AMX
  // cblas_sgemm calls (vDSP_DFT_zrop does not support factor-25 length 400).
  const std::vector<float> &dft_basis = WindowedDftBasis();
  std::vector<float> frames_buf(static_cast<size_t>(frame_count) * kFftSize);
  for (int t = 0; t < frame_count; ++t) {
    std::memcpy(frames_buf.data() + static_cast<size_t>(t) * kFftSize,
                padded.data() + static_cast<size_t>(t) * kHopLength,
                kFftSize * sizeof(float));
  }
  std::vector<float> spectrum(static_cast<size_t>(frame_count) * dft_cols);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, frame_count, dft_cols,
              kFftSize, 1.0f, frames_buf.data(), kFftSize, dft_basis.data(),
              dft_cols, 0.0f, spectrum.data(), dft_cols);
  for (int t = 0; t < frame_count; ++t) {
    const float *s_row = spectrum.data() + static_cast<size_t>(t) * dft_cols;
    float *p_row = power.data() + static_cast<size_t>(t) * freq_bins;
    for (int k = 0; k < freq_bins; ++k) {
      const float re = s_row[2 * k];
      const float im = s_row[2 * k + 1];
      p_row[k] = re * re + im * im;
    }
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, frame_count,
              mel_bin_count, freq_bins, 1.0f, power.data(), freq_bins,
              filters.data(), mel_bin_count, 0.0f, mel_power.data(),
              mel_bin_count);
#else
  const std::vector<float> &window = PeriodicHannWindow();
  const float two_pi_over_n =
      2.0f * static_cast<float>(M_PI) / static_cast<float>(kFftSize);
  for (int t = 0; t < frame_count; ++t) {
    const float *frame_ptr =
        padded.data() + static_cast<size_t>(t) * kHopLength;
    float *p_row = power.data() + static_cast<size_t>(t) * freq_bins;
    for (int k = 0; k < freq_bins; ++k) {
      float re = 0.0f;
      float im = 0.0f;
      for (int n = 0; n < kFftSize; ++n) {
        const float v = frame_ptr[n] * window[n];
        const float angle = two_pi_over_n * static_cast<float>(k * n);
        re += v * std::cos(angle);
        im -= v * std::sin(angle);
      }
      p_row[k] = re * re + im * im;
    }
  }
  for (int t = 0; t < frame_count; ++t) {
    const float *p_row = power.data() + static_cast<size_t>(t) * freq_bins;
    float *m_row = mel_power.data() + static_cast<size_t>(t) * mel_bin_count;
    for (int f = 0; f < freq_bins; ++f) {
      const float pv = p_row[f];
      const float *w_row =
          filters.data() + static_cast<size_t>(f) * mel_bin_count;
      for (int m = 0; m < mel_bin_count; ++m) {
        m_row[m] += pv * w_row[m];
      }
    }
  }
#endif
  float max_log = -std::numeric_limits<float>::infinity();
  for (float &v : mel_power) {
    v = std::log10(std::max(v, kLogMelFloor));
    if (v > max_log) {
      max_log = v;
    } else {
    }
  }
  const float floor_val = max_log - kLogMelDynamicRange;
  LogMelBuffer result;
  result.frame_count = frame_count;
  result.data.resize(static_cast<size_t>(mel_bin_count) * frame_count);
  for (int t = 0; t < frame_count; ++t) {
    const float *src =
        mel_power.data() + static_cast<size_t>(t) * mel_bin_count;
    for (int m = 0; m < mel_bin_count; ++m) {
      const float clamped = std::max(src[m], floor_val);
      result.data[static_cast<size_t>(m) * frame_count + t] =
          (clamped + 4.0f) * 0.25f;
    }
  }
  return result;
}

LogMelBuffer ComputeLogMelCpu(const float *samples, size_t sample_count,
                              FinalStftFrame final_frame) {
  return ComputeLogMelCpuForBins(samples, sample_count, final_frame,
                                 kMelBinCount);
}

LogMelBuffer ComputeWhisperWindowFeaturesCpu(const float *samples,
                                             int sample_count,
                                             int mel_bin_count) {
  std::vector<float> window_samples(kWhisperWindowSampleCount, 0.0f);
  const int copy_count = std::min(sample_count, kWhisperWindowSampleCount);
  if (copy_count > 0 && samples != nullptr) {
    std::copy(samples, samples + copy_count, window_samples.begin());
  } else {
  }
  return ComputeLogMelCpuForBins(window_samples.data(), window_samples.size(),
                                 FinalStftFrame::kDropped, mel_bin_count);
}

mx::array WhisperWindowFeatures(const float *samples, int sample_count,
                                int mel_bin_count) {
  // Note (Dayuxiaoshui): the reference pads before the floor, so the floor
  // covers the padded tail too.
  std::vector<float> window_samples(kWhisperWindowSampleCount, 0.0f);
  std::copy(samples,
            samples + std::min(sample_count, kWhisperWindowSampleCount),
            window_samples.begin());
  const mx::array audio(window_samples.data(), {kWhisperWindowSampleCount},
                        mx::float32);
  constexpr int padding = kFftSize / 2;
  const mx::array head = mx::slice(audio, {padding}, {0}, {-1});
  const mx::array tail =
      mx::slice(audio, {kWhisperWindowSampleCount - 2},
                {kWhisperWindowSampleCount - padding - 2}, {-1});
  const mx::array padded = mx::concatenate({head, audio, tail});
  const int frame_count = 1 + (padded.shape(0) - kFftSize) / kHopLength;
  const mx::array frames =
      mx::as_strided(padded, {frame_count, kFftSize}, {kHopLength, 1}, 0);
  // Note (Dayuxiaoshui): Swift's Float.pi is one step below (float)M_PI, and
  // the window must match Voxt's bit for bit.
  const float pi = std::nextafter(static_cast<float>(M_PI), 0.0f);
  const mx::array window = mx::multiply(
      mx::array(0.5f),
      mx::subtract(
          mx::array(1.0f),
          mx::cos(mx::divide(mx::multiply(mx::array(2.0f * pi),
                                          mx::arange(kFftSize, mx::float32)),
                             mx::array(static_cast<float>(kFftSize))))));
  mx::array power = mx::square(mx::abs(
      mx::fft::rfft(mx::multiply(frames, mx::expand_dims(window, 0)), 1)));
  power = mx::slice(power, {0, 0}, {power.shape(0) - 1, power.shape(1)});
  const mx::array filters(MelFilterBank(mel_bin_count).data(),
                          {kFftSize / 2 + 1, mel_bin_count}, mx::float32);
  mx::array log_spectrum = mx::log10(
      mx::maximum(mx::matmul(mx::transpose(filters), mx::transpose(power)),
                  mx::array(kLogMelFloor)));
  log_spectrum =
      mx::maximum(log_spectrum, mx::subtract(mx::max(log_spectrum),
                                             mx::array(kLogMelDynamicRange)));
  return mx::transpose(
      mx::divide(mx::add(log_spectrum, mx::array(4.0f)), mx::array(4.0f)));
}

bool PeakIsSilent(const float *samples, size_t sample_count,
                  float peak_threshold) {
  for (size_t i = 0; i < sample_count; ++i) {
    if (std::fabs(samples[i]) >= peak_threshold) {
      return false;
    } else {
    }
  }
  return true;
}

} // namespace omni_common
