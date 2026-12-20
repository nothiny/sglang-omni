// SPDX-License-Identifier: Apache-2.0
// Unit tests for Whisper's custom Metal kernels and pure-CPU AMX log-mel front
// end, verifying numerical parity against MLX reference ops across edge cases.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/audio.h"
#include "common/layers.h"
#include "mlx/mlx.h"
#include "whisper/whisper_kernels.h"

namespace mx = mlx::core;

namespace {

void Require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error("whisper_kernels_test failed: " + message);
  } else {
  }
}

float MaxAbsDiff(const mx::array &actual, const mx::array &expected) {
  mx::array diff = mx::max(mx::abs(mx::subtract(
      mx::astype(actual, mx::float32), mx::astype(expected, mx::float32))));
  mx::eval(diff);
  return diff.item<float>();
}

void TestCpuWhisperMelParity() {
  std::vector<float> audio(24000);
  for (size_t i = 0; i < audio.size(); ++i) {
    audio[i] = 0.25f * std::sin(2.0f * static_cast<float>(M_PI) * 440.0f *
                                static_cast<float>(i) / 16000.0f);
  }
  for (const int mel_bins : {80, 128}) {
    const omni_common::LogMelBuffer cpu =
        omni_common::ComputeWhisperWindowFeaturesCpu(
            audio.data(), static_cast<int>(audio.size()), mel_bins);
    Require(cpu.frame_count == 3000, "CPU Whisper mel frame count != 3000");
    Require(cpu.data.size() == static_cast<size_t>(mel_bins) * 3000,
            "CPU Whisper mel buffer size mismatch");
    const mx::array cpu_arr = mx::transpose(
        mx::array(cpu.data.data(), {mel_bins, 3000}, mx::float32));
    const mx::array gpu_arr = omni_common::WhisperWindowFeatures(
        audio.data(), static_cast<int>(audio.size()), mel_bins);
    const float diff = MaxAbsDiff(cpu_arr, gpu_arr);
    Require(diff < 2e-3f,
            "CPU vs MLX Whisper mel diff too large: " + std::to_string(diff));
  }
}

void TestSplitHeadsKernels() {
  constexpr int kHeads = 4;
  constexpr int kHeadDim = 64;
  constexpr int kWidth = kHeads * kHeadDim;
  for (const int batch : {1, 3}) {
    for (const int seq_len : {1, 5, 13}) {
      const mx::array qkv = mx::astype(
          mx::random::normal({batch, seq_len, 3 * kWidth}), mx::float16);
      mx::eval(qkv);
      const auto [q, k, v] = whisper::SplitQkvHeads64(qkv, kHeads);
      const auto ref_split = [&](int offset) {
        return mx::transpose(
            mx::reshape(mx::slice(qkv, {0, 0, offset},
                                  {batch, seq_len, offset + kWidth}),
                        {batch, seq_len, kHeads, kHeadDim}),
            {0, 2, 1, 3});
      };
      Require(MaxAbsDiff(q, ref_split(0)) == 0.0f, "SplitQkv64 Q mismatch");
      Require(MaxAbsDiff(k, ref_split(kWidth)) == 0.0f,
              "SplitQkv64 K mismatch");
      Require(MaxAbsDiff(v, ref_split(2 * kWidth)) == 0.0f,
              "SplitQkv64 V mismatch");

      const mx::array kv = mx::astype(
          mx::random::normal({batch, seq_len, 2 * kWidth}), mx::float16);
      mx::eval(kv);
      const auto [ck, cv] = whisper::SplitCrossKvHeads64(kv, kHeads);
      const mx::array ck_ref = mx::transpose(
          mx::reshape(mx::slice(kv, {0, 0, 0}, {batch, seq_len, kWidth}),
                      {batch, seq_len, kHeads, kHeadDim}),
          {0, 2, 1, 3});
      const mx::array cv_ref =
          mx::transpose(mx::reshape(mx::slice(kv, {0, 0, kWidth},
                                              {batch, seq_len, 2 * kWidth}),
                                    {batch, seq_len, kHeads, kHeadDim}),
                        {0, 2, 1, 3});
      Require(MaxAbsDiff(ck, ck_ref) == 0.0f, "SplitCrossKv64 K mismatch");
      Require(MaxAbsDiff(cv, cv_ref) == 0.0f, "SplitCrossKv64 V mismatch");

      const whisper::QuantizedCrossKv qkv_i8 =
          whisper::SplitCrossKvInt864(kv, kHeads);
      const mx::array deq_k = mx::multiply(
          mx::astype(qkv_i8.key_int8, mx::float32),
          mx::expand_dims(mx::astype(qkv_i8.key_scales, mx::float32), -1));
      const mx::array deq_v = mx::multiply(
          mx::astype(qkv_i8.value_int8, mx::float32),
          mx::expand_dims(mx::astype(qkv_i8.value_scales, mx::float32), -1));
      Require(MaxAbsDiff(deq_k, ck_ref) < 0.05f,
              "SplitCrossKvInt864 K dequant error");
      Require(MaxAbsDiff(deq_v, cv_ref) < 0.05f,
              "SplitCrossKvInt864 V dequant error");
    }
  }
}

void TestAttentionKernels() {
  constexpr int kHeads = 8;
  constexpr int kHeadDim = 64;
  constexpr int kWidth = kHeads * kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  for (const int batch : {1, 3}) {
    const mx::array q =
        mx::astype(mx::random::normal({batch, 1, kWidth}), mx::float16);
    const mx::array k_cache = mx::astype(
        mx::random::normal({batch, kHeads, 256, kHeadDim}), mx::float16);
    const mx::array v_cache = mx::astype(
        mx::random::normal({batch, kHeads, 256, kHeadDim}), mx::float16);
    mx::eval({q, k_cache, v_cache});
    for (const int valid_len : {1, 17, 64}) {
      const mx::array out =
          whisper::SelfSdpaM164(q, k_cache, v_cache, valid_len, scale);
      const mx::array qh = mx::transpose(
          mx::reshape(q, {batch, 1, kHeads, kHeadDim}), {0, 2, 1, 3});
      const mx::array ref = mx::reshape(
          mx::transpose(mx::fast::scaled_dot_product_attention(
                            qh,
                            mx::slice(k_cache, {0, 0, 0, 0},
                                      {batch, kHeads, valid_len, kHeadDim}),
                            mx::slice(v_cache, {0, 0, 0, 0},
                                      {batch, kHeads, valid_len, kHeadDim}),
                            scale, -1, ""),
                        {0, 2, 1, 3}),
          {batch, 1, kWidth});
      Require(MaxAbsDiff(out, ref) < 3e-3f, "SelfSdpaM164 mismatch");
    }

    const mx::array kv =
        mx::astype(mx::random::normal({batch, 128, 2 * kWidth}), mx::float16);
    mx::eval(kv);
    const auto [k_fp, v_fp] = whisper::SplitCrossKvHeads64(kv, kHeads);
    const whisper::QuantizedCrossKv kv_i8 =
        whisper::SplitCrossKvInt864(kv, kHeads);
    const mx::array out_fp16 =
        whisper::CrossSdpaM1Float1664(q, k_fp, v_fp, scale);
    const mx::array qh1 = mx::transpose(
        mx::reshape(q, {batch, 1, kHeads, kHeadDim}), {0, 2, 1, 3});
    const mx::array ref1 =
        mx::reshape(mx::transpose(mx::fast::scaled_dot_product_attention(
                                      qh1, k_fp, v_fp, scale, -1, ""),
                                  {0, 2, 1, 3}),
                    {batch, 1, kWidth});
    Require(MaxAbsDiff(out_fp16, ref1) < 3e-3f,
            "CrossSdpaM1Float1664 mismatch");

    for (const int seq_len : {1, 4, 8, 10}) {
      const mx::array qm =
          mx::astype(mx::random::normal({batch, seq_len, kWidth}), mx::float16);
      mx::eval(qm);
      const mx::array out_i8 = whisper::CrossSdpaInt864(qm, kv_i8, scale);
      const mx::array qhm = mx::transpose(
          mx::reshape(qm, {batch, seq_len, kHeads, kHeadDim}), {0, 2, 1, 3});
      const mx::array refm =
          mx::reshape(mx::transpose(mx::fast::scaled_dot_product_attention(
                                        qhm, k_fp, v_fp, scale, -1, ""),
                                    {0, 2, 1, 3}),
                      {batch, seq_len, kWidth});
      Require(MaxAbsDiff(out_i8, refm) < 0.02f, "CrossSdpaInt864 mismatch");
    }
  }
}

void TestQuantizedLinearAndLmHeadKernels() {
  constexpr int kWidth = 1280;
  constexpr int kFfn = 2560;
  constexpr int kVocab = 515; // Non-multiple of 32 to test tail handling.
  constexpr float kEps = 1e-5f;

  for (const int bits : {8, 4}) {
    const mx::array x1 =
        mx::astype(mx::random::normal({1, 1, kWidth}), mx::float16);
    const mx::array ln_w =
        mx::astype(mx::random::normal({kWidth}), mx::float16);
    const mx::array ln_b =
        mx::astype(mx::random::normal({kWidth}), mx::float16);
    const mx::array w1 = mx::astype(
        mx::multiply(mx::random::normal({kFfn, kWidth}), mx::array(0.05f)),
        mx::float16);
    const mx::array b1 =
        mx::astype(mx::multiply(mx::random::normal({kFfn}), mx::array(0.05f)),
                   mx::float16);
    const auto q1 = mx::quantize(w1, 64, bits);
    const mx::array w2 = mx::astype(
        mx::multiply(mx::random::normal({kWidth, kFfn}), mx::array(0.05f)),
        mx::float16);
    const mx::array b2 =
        mx::astype(mx::multiply(mx::random::normal({kWidth}), mx::array(0.05f)),
                   mx::float16);
    const auto q2 = mx::quantize(w2, 64, bits);
    const mx::array res1 =
        mx::astype(mx::random::normal({1, 1, kWidth}), mx::float16);
    mx::eval({x1, ln_w, ln_b, q1[0], q1[1], q1[2], b1, q2[0], q2[1], q2[2], b2,
              res1});

    const mx::array ln1 = mx::fast::layer_norm(x1, ln_w, ln_b, kEps);
    const mx::array ref_lin = mx::add(
        mx::quantized_matmul(ln1, q1[0], q1[1], q1[2], true, 64, bits), b1);
    const mx::array ref_gelu = omni_common::Gelu(ref_lin);
    const mx::array act_lin = whisper::FusedLayerNormQmv(
        x1, ln_w, ln_b, kEps, q1[0], q1[1], q1[2], b1, bits, false);
    const mx::array act_gelu = whisper::FusedLayerNormQmv(
        x1, ln_w, ln_b, kEps, q1[0], q1[1], q1[2], b1, bits, true);
    Require(MaxAbsDiff(act_lin, ref_lin) < 0.03f,
            "FusedLayerNormQmv linear mismatch");
    Require(MaxAbsDiff(act_gelu, ref_gelu) < 0.03f,
            "FusedLayerNormQmv GELU mismatch");

    const mx::array ref_res =
        mx::add(mx::add(mx::quantized_matmul(ref_gelu, q2[0], q2[1], q2[2],
                                             true, 64, bits),
                        b2),
                res1);
    const mx::array act_res = whisper::FusedQmvBiasResidual(
        ref_gelu, q2[0], q2[1], q2[2], b2, res1, bits);
    Require(MaxAbsDiff(act_res, ref_res) < 0.05f,
            "FusedQmvBiasResidual mismatch");

    for (const int seq_len : {2, 8, 10}) {
      const mx::array xm =
          mx::astype(mx::random::normal({1, seq_len, kWidth}), mx::float16);
      const mx::array resm =
          mx::astype(mx::random::normal({1, seq_len, kWidth}), mx::float16);
      mx::eval({xm, resm});
      const mx::array ref_m1 = omni_common::Gelu(mx::add(
          mx::quantized_matmul(xm, q1[0], q1[1], q1[2], true, 64, bits), b1));
      const mx::array act_m1 =
          whisper::FusedMmaLinear(xm, q1[0], q1[1], q1[2], b1, std::nullopt,
                                  bits, whisper::WhisperMmaPostOp::kGelu);
      Require(MaxAbsDiff(act_m1, ref_m1) < 0.03f, "FusedMmaLinear GELU error");
      const mx::array ref_m2 =
          mx::add(mx::add(mx::quantized_matmul(ref_m1, q2[0], q2[1], q2[2],
                                               true, 64, bits),
                          b2),
                  resm);
      const mx::array act_m2 =
          whisper::FusedMmaLinear(ref_m1, q2[0], q2[1], q2[2], b2, resm, bits,
                                  whisper::WhisperMmaPostOp::kResidual);
      Require(MaxAbsDiff(act_m2, ref_m2) < 0.05f,
              "FusedMmaLinear residual error");
    }

    // LM head + suppression mask + argmax (verifying suppression overrides
    // top).
    const mx::array wlm = mx::astype(
        mx::multiply(mx::random::normal({kVocab, kWidth}), mx::array(0.05f)),
        mx::float16);
    const auto qlm = mx::quantize(wlm, 64, bits);
    mx::eval({qlm[0], qlm[1], qlm[2]});

    const mx::array x1_2d = mx::reshape(x1, {1, kWidth});
    const mx::array raw_logits1 = mx::astype(
        mx::quantized_matmul(mx::fast::layer_norm(x1_2d, ln_w, ln_b, kEps),
                             qlm[0], qlm[1], qlm[2], true, 64, bits),
        mx::float32);
    const uint32_t unsuppressed_top =
        mx::argmax(raw_logits1, -1).item<uint32_t>();
    std::vector<float> mask_values(kVocab, 0.0f);
    mask_values[unsuppressed_top] = -1e9f;
    mask_values[kVocab - 1] = -1e9f;
    const mx::array mask(mask_values.data(), {kVocab}, mx::float32);
    const mx::array ref_tok1 = mx::argmax(mx::add(raw_logits1, mask), -1);
    const mx::array act_tok1 = whisper::FusedLmHeadMaskArgmax(
        x1_2d, ln_w, ln_b, kEps, qlm[0], qlm[1], qlm[2], mask, bits);
    mx::eval({ref_tok1, act_tok1});
    Require(act_tok1.item<uint32_t>() != unsuppressed_top,
            "suppression mask failed to block top logit");
    Require(act_tok1.item<uint32_t>() == ref_tok1.item<uint32_t>(),
            "FusedLmHeadMaskArgmax M=1 mismatch");

    const mx::array x8_2d =
        mx::astype(mx::random::normal({8, kWidth}), mx::float16);
    mx::eval(x8_2d);
    const mx::array ref_tok8 = mx::argmax(
        mx::add(mx::astype(mx::quantized_matmul(x8_2d, qlm[0], qlm[1], qlm[2],
                                                true, 64, bits),
                           mx::float32),
                mask),
        -1);
    const mx::array act_tok8 =
        whisper::FusedLmHeadMaskArgmax(x8_2d, std::nullopt, std::nullopt, kEps,
                                       qlm[0], qlm[1], qlm[2], mask, bits);
    mx::eval({ref_tok8, act_tok8});
    for (int i = 0; i < 8; ++i) {
      Require(act_tok8.data<uint32_t>()[i] == ref_tok8.data<uint32_t>()[i],
              "FusedLmHeadMaskArgmax M=8 mismatch at row " + std::to_string(i));
    }
  }
}

} // namespace

int main() {
  TestCpuWhisperMelParity();
  if (whisper::UseWhisperMetalKernels()) {
    TestSplitHeadsKernels();
    TestAttentionKernels();
    TestQuantizedLinearAndLmHeadKernels();
  } else {
  }
  std::cout << "whisper_kernels_test: ALL PASSED\n";
  return 0;
}
