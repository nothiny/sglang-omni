// SPDX-License-Identifier: Apache-2.0
#include "whisper/whisper_ane_encoder.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/audio.h"
#include "whisper/whisper_model.h"

namespace whisper {

namespace fs = std::filesystem;
namespace mx = mlx::core;

namespace {

std::atomic<bool> g_whisper_ane_encoder_enabled(false);
std::atomic<bool> g_whisper_ane_encoder_override(false);

constexpr int kMelFrameCount = 3000;
constexpr float kLayerNormEps = 1e-5f;
// Scaling centered activations by 0.25 before squaring keeps Whisper-large-v3
// channel outliers well within float16 range while keeping scaled epsilon
// representable in float16 subnormals.
constexpr float kLayerNormVarianceScale = 0.25f;
constexpr float kLayerNormScaledEps =
    kLayerNormEps * kLayerNormVarianceScale * kLayerNormVarianceScale;

class ProtobufWriter {
public:
  std::string buffer;

  void WriteVarint(uint64_t value) {
    while (value >= 0x80) {
      buffer.push_back(static_cast<char>((value & 0x7F) | 0x80));
      value >>= 7;
    }
    buffer.push_back(static_cast<char>(value));
  }

  void WriteTag(uint32_t field_number, uint32_t wire_type) {
    WriteVarint((static_cast<uint64_t>(field_number) << 3) | wire_type);
  }

  void WriteVarintField(uint32_t field_number, uint64_t value) {
    WriteTag(field_number, 0);
    WriteVarint(value);
  }

  void WriteInt64Field(uint32_t field_number, int64_t value) {
    if (value != 0) {
      WriteTag(field_number, 0);
      WriteVarint(static_cast<uint64_t>(value));
    } else {
    }
  }

  void WriteBytesField(uint32_t field_number, const std::string &bytes) {
    WriteTag(field_number, 2);
    WriteVarint(bytes.size());
    buffer.append(bytes);
  }

  void WriteMessageField(uint32_t field_number, const ProtobufWriter &message) {
    WriteTag(field_number, 2);
    WriteVarint(message.buffer.size());
    buffer.append(message.buffer);
  }

  void WriteStringMapEntry(uint32_t field_number, const std::string &entry_key,
                           const ProtobufWriter &entry_value) {
    ProtobufWriter entry;
    entry.WriteBytesField(1, entry_key);
    entry.WriteMessageField(2, entry_value);
    WriteMessageField(field_number, entry);
  }
};

enum MilDataType : int {
  kMilBool = 1,
  kMilString = 2,
  kMilFloat16 = 10,
  kMilInt8 = 21,
  kMilInt32 = 23,
};

enum ArrayFeatureDataType : int {
  kArrayFloat16 = 65552,
};

struct WeightBlobStorage {
  struct alignas(64) StorageHeader {
    uint32_t blob_count = 0;
    uint32_t format_version = 2;
    uint64_t reserved[7] = {0};
  };
  struct alignas(64) BlobMetadata {
    uint32_t sentinel = 0xDEADBEEF;
    uint32_t data_type = 1; // 1 = Float16, 4 = Int8
    uint64_t byte_size = 0;
    uint64_t data_offset = 0;
    uint64_t padding_bits = 0;
    uint64_t reserved[4] = {0};
  };
  static_assert(sizeof(StorageHeader) == 64);
  static_assert(sizeof(BlobMetadata) == 64);

  struct BlobEntry {
    uint64_t offset = 0;
    std::vector<int64_t> shape;
  };

  std::vector<uint8_t> bytes;
  uint32_t blob_count = 0;
  std::unordered_map<std::string, BlobEntry> entries;

  WeightBlobStorage() : bytes(64, 0) {}

  BlobEntry AddRaw(const std::string &key, const void *data, size_t byte_size,
                   const std::vector<int64_t> &shape, uint32_t data_type) {
    const auto found = entries.find(key);
    if (found != entries.end()) {
      return found->second;
    } else {
    }
    while ((bytes.size() % 64) != 0) {
      bytes.push_back(0);
    }
    const uint64_t metadata_offset = bytes.size();
    BlobMetadata metadata;
    metadata.data_type = data_type;
    metadata.byte_size = byte_size;
    metadata.data_offset = metadata_offset + 64;
    const auto *metadata_bytes = reinterpret_cast<const uint8_t *>(&metadata);
    bytes.insert(bytes.end(), metadata_bytes, metadata_bytes + 64);
    const auto *raw_bytes = reinterpret_cast<const uint8_t *>(data);
    bytes.insert(bytes.end(), raw_bytes, raw_bytes + byte_size);
    while ((bytes.size() % 64) != 0) {
      bytes.push_back(0);
    }
    ++blob_count;
    BlobEntry entry{metadata_offset, shape};
    entries.emplace(key, entry);
    return entry;
  }

  BlobEntry AddFloat16(const std::string &key, const mx::array &tensor) {
    const auto found = entries.find(key);
    if (found != entries.end()) {
      return found->second;
    } else {
    }
    mx::array contiguous_half = mx::contiguous(mx::astype(tensor, mx::float16));
    mx::eval(contiguous_half);
    std::vector<int64_t> shape;
    shape.reserve(contiguous_half.ndim());
    for (size_t axis = 0; axis < contiguous_half.ndim(); ++axis) {
      shape.push_back(contiguous_half.shape(axis));
    }
    return AddRaw(key, contiguous_half.data<void>(), contiguous_half.nbytes(),
                  shape, 1);
  }

  bool WriteToFile(const fs::path &path) {
    StorageHeader header;
    header.blob_count = blob_count;
    std::memcpy(bytes.data(), &header, sizeof(header));
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
      return false;
    } else {
    }
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    return stream.good();
  }
};

ProtobufWriter MakeTensorValueType(MilDataType data_type,
                                   const std::vector<int64_t> &shape) {
  ProtobufWriter tensor_type;
  tensor_type.WriteVarintField(1, static_cast<uint64_t>(data_type));
  if (!shape.empty()) {
    tensor_type.WriteInt64Field(2, static_cast<int64_t>(shape.size()));
    for (const int64_t dim_size : shape) {
      ProtobufWriter constant_dim;
      constant_dim.WriteVarintField(1, static_cast<uint64_t>(dim_size));
      ProtobufWriter dim;
      dim.WriteMessageField(1, constant_dim);
      tensor_type.WriteMessageField(3, dim);
    }
  } else {
  }
  ProtobufWriter value_type;
  value_type.WriteMessageField(1, tensor_type);
  return value_type;
}

ProtobufWriter MakeNamedValueType(const std::string &name,
                                  MilDataType data_type,
                                  const std::vector<int64_t> &shape) {
  ProtobufWriter named;
  named.WriteBytesField(1, name);
  named.WriteMessageField(2, MakeTensorValueType(data_type, shape));
  return named;
}

ProtobufWriter MakeStringValue(const std::string &text) {
  ProtobufWriter strings;
  strings.WriteBytesField(1, text);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(4, strings);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, MakeTensorValueType(kMilString, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter MakeBoolValue(bool flag) {
  ProtobufWriter packed;
  packed.WriteVarint(flag ? 1u : 0u);
  ProtobufWriter bools;
  bools.WriteBytesField(1, packed.buffer);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(3, bools);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, MakeTensorValueType(kMilBool, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter MakeInt32Value(int32_t scalar) {
  ProtobufWriter packed;
  packed.WriteVarint(static_cast<uint64_t>(static_cast<int64_t>(scalar)));
  ProtobufWriter ints;
  ints.WriteBytesField(1, packed.buffer);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(2, ints);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, MakeTensorValueType(kMilInt32, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter MakeInt32VectorValue(const std::vector<int32_t> &values) {
  ProtobufWriter packed;
  for (const int32_t element : values) {
    packed.WriteVarint(static_cast<uint64_t>(static_cast<int64_t>(element)));
  }
  ProtobufWriter ints;
  ints.WriteBytesField(1, packed.buffer);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(2, ints);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(
      2, MakeTensorValueType(kMilInt32, {static_cast<int64_t>(values.size())}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter MakeFloat16Value(float scalar) {
  const __fp16 half_scalar = static_cast<__fp16>(scalar);
  std::string raw(2, '\0');
  std::memcpy(raw.data(), &half_scalar, 2);
  ProtobufWriter bytes_value;
  bytes_value.WriteBytesField(1, raw);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(7, bytes_value);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, MakeTensorValueType(kMilFloat16, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter MakeBlobValue(MilDataType data_type,
                             const std::vector<int64_t> &shape,
                             uint64_t offset) {
  ProtobufWriter blob_file;
  blob_file.WriteBytesField(1, "@model_path/weights/weight.bin");
  blob_file.WriteVarintField(2, offset);
  ProtobufWriter value;
  value.WriteMessageField(2, MakeTensorValueType(data_type, shape));
  value.WriteMessageField(5, blob_file);
  return value;
}

ProtobufWriter MakeArgumentRef(const std::string &name) {
  ProtobufWriter binding;
  binding.WriteBytesField(1, name);
  ProtobufWriter argument;
  argument.WriteMessageField(1, binding);
  return argument;
}

ProtobufWriter MakeArgumentList(const std::vector<std::string> &names) {
  ProtobufWriter argument;
  for (const std::string &name : names) {
    ProtobufWriter binding;
    binding.WriteBytesField(1, name);
    argument.WriteMessageField(1, binding);
  }
  return argument;
}

ProtobufWriter MakeFeatureDescription(const std::string &name,
                                      const std::vector<int64_t> &shape) {
  ProtobufWriter array_type;
  for (const int64_t dim_size : shape) {
    array_type.WriteVarintField(1, static_cast<uint64_t>(dim_size));
  }
  array_type.WriteVarintField(2, kArrayFloat16);
  ProtobufWriter feature_type;
  feature_type.WriteMessageField(5, array_type);
  ProtobufWriter feature_desc;
  feature_desc.WriteBytesField(1, name);
  feature_desc.WriteMessageField(3, feature_type);
  return feature_desc;
}

class MilGraphBuilder {
public:
  explicit MilGraphBuilder(WeightBlobStorage &storage) : storage_(storage) {}

  std::vector<ProtobufWriter> operations;

  std::string BlobFloat16(const std::string &key, const mx::array &tensor) {
    const auto entry = storage_.AddFloat16(key, tensor);
    return Const("w", kMilFloat16, entry.shape,
                 MakeBlobValue(kMilFloat16, entry.shape, entry.offset));
  }

  // Per-output-channel symmetric INT8 weight compressed with CoreML8
  // constexpr_blockwise_shift_scale (W8A16 hardware path on M4 ANE).
  std::string BlobWeightInt8(const std::string &key,
                             const mx::array &weight_4d) {
    mx::array float_weight = mx::contiguous(mx::astype(weight_4d, mx::float32));
    mx::eval(float_weight);
    const int64_t out_channels = float_weight.shape(0);
    const int64_t in_channels = float_weight.shape(1);
    const float *source = float_weight.data<float>();
    std::vector<int8_t> quantized(static_cast<size_t>(out_channels) *
                                  static_cast<size_t>(in_channels));
    std::vector<__fp16> scales(static_cast<size_t>(out_channels));
    for (int64_t out_index = 0; out_index < out_channels; ++out_index) {
      const float *row = source + out_index * in_channels;
      float max_abs = 0.0f;
      for (int64_t in_index = 0; in_index < in_channels; ++in_index) {
        max_abs = std::max(max_abs, std::fabs(row[in_index]));
      }
      const __fp16 scale_half =
          static_cast<__fp16>(max_abs > 0.0f ? max_abs / 127.0f : 1.0f);
      scales[static_cast<size_t>(out_index)] = scale_half;
      const float inv_scale = 1.0f / static_cast<float>(scale_half);
      int8_t *dest = quantized.data() + out_index * in_channels;
      for (int64_t in_index = 0; in_index < in_channels; ++in_index) {
        dest[in_index] = static_cast<int8_t>(
            std::clamp<int>(std::lrint(row[in_index] * inv_scale), -127, 127));
      }
    }
    const auto data_entry =
        storage_.AddRaw(key + ".q", quantized.data(), quantized.size(),
                        {out_channels, in_channels, 1, 1}, 4);
    const auto scale_entry =
        storage_.AddRaw(key + ".s", scales.data(), scales.size() * 2,
                        {out_channels, 1, 1, 1}, 1);
    return Op("constexpr_blockwise_shift_scale", "deq",
              {{"data", Const("wq", kMilInt8, data_entry.shape,
                              MakeBlobValue(kMilInt8, data_entry.shape,
                                            data_entry.offset))},
               {"scale", Const("ws", kMilFloat16, scale_entry.shape,
                               MakeBlobValue(kMilFloat16, scale_entry.shape,
                                             scale_entry.offset))}},
              {out_channels, in_channels, 1, 1});
  }

  std::string Conv2d(const std::string &x, const std::string &weight,
                     const std::string &bias, std::vector<int32_t> strides,
                     std::vector<int32_t> pad,
                     const std::vector<int64_t> &output_shape) {
    std::vector<std::pair<std::string, std::string>> inputs = {
        {"x", x},
        {"weight", weight},
        {"strides", Int32Vec(strides)},
        {"pad_type", Str("custom")},
        {"pad", Int32Vec(pad)},
        {"dilations", Int32Vec({1, 1})},
        {"groups", Int32(1)},
    };
    if (!bias.empty()) {
      inputs.push_back({"bias", bias});
    } else {
    }
    return Op("conv", "conv", inputs, output_shape);
  }

  std::string Gelu(const std::string &x, const std::vector<int64_t> &shape) {
    return Op("gelu", "gelu", {{"x", x}, {"mode", Str("EXACT")}}, shape);
  }

  std::string Add(const std::string &lhs, const std::string &rhs,
                  const std::vector<int64_t> &shape) {
    return Op("add", "add", {{"x", lhs}, {"y", rhs}}, shape);
  }

  std::string Sub(const std::string &lhs, const std::string &rhs,
                  const std::vector<int64_t> &shape) {
    return Op("sub", "sub", {{"x", lhs}, {"y", rhs}}, shape);
  }

  std::string Mul(const std::string &lhs, const std::string &rhs,
                  const std::vector<int64_t> &shape) {
    return Op("mul", "mul", {{"x", lhs}, {"y", rhs}}, shape);
  }

  std::string ReduceMean(const std::string &x, int32_t axis,
                         const std::vector<int64_t> &output_shape) {
    return Op("reduce_mean", "mean",
              {{"x", x}, {"axes", Int32Vec({axis})}, {"keep_dims", Bool(true)}},
              output_shape);
  }

  std::string Rsqrt(const std::string &x, float epsilon,
                    const std::vector<int64_t> &shape) {
    return Op("rsqrt", "rsqrt", {{"x", x}, {"epsilon", Float16(epsilon)}},
              shape);
  }

  std::string LayerNorm4D(const std::string &x, const std::string &gamma,
                          const std::string &beta, int64_t channels,
                          int64_t frame_count) {
    const std::vector<int64_t> full_shape = {1, channels, 1, frame_count};
    const std::vector<int64_t> reduced_shape = {1, 1, 1, frame_count};
    const std::string centered =
        Sub(x, ReduceMean(x, 1, reduced_shape), full_shape);
    const std::string scaled =
        Mul(centered, Float16(kLayerNormVarianceScale), full_shape);
    const std::string variance =
        ReduceMean(Mul(scaled, scaled, full_shape), 1, reduced_shape);
    const std::string inv_std =
        Rsqrt(variance, kLayerNormScaledEps, reduced_shape);
    return Add(Mul(Mul(scaled, inv_std, full_shape), gamma, full_shape), beta,
               full_shape);
  }

  std::string Transpose(const std::string &x, std::vector<int32_t> perm,
                        const std::vector<int64_t> &output_shape) {
    return Op("transpose", "tr", {{"x", x}, {"perm", Int32Vec(perm)}},
              output_shape);
  }

  std::string Reshape(const std::string &x,
                      const std::vector<int64_t> &output_shape) {
    std::vector<int32_t> shape_i32(output_shape.begin(), output_shape.end());
    return Op("reshape", "rs", {{"x", x}, {"shape", Int32Vec(shape_i32)}},
              output_shape);
  }

  std::vector<std::string> SplitN(const std::string &x, int32_t axis,
                                  int split_count,
                                  const std::vector<int64_t> &part_shape) {
    std::vector<std::string> outputs;
    outputs.reserve(static_cast<size_t>(split_count));
    for (int index = 0; index < split_count; ++index) {
      outputs.push_back(NextName("sp"));
    }
    ProtobufWriter op;
    op.WriteBytesField(1, "split");
    op.WriteStringMapEntry(2, "x", MakeArgumentRef(x));
    op.WriteStringMapEntry(2, "num_splits",
                           MakeArgumentRef(Int32(split_count)));
    op.WriteStringMapEntry(2, "axis", MakeArgumentRef(Int32(axis)));
    for (const std::string &output_name : outputs) {
      op.WriteMessageField(
          3, MakeNamedValueType(output_name, kMilFloat16, part_shape));
    }
    op.WriteStringMapEntry(5, "name", MakeStringValue(outputs[0]));
    operations.push_back(std::move(op));
    return outputs;
  }

  std::string Concat(const std::vector<std::string> &tensors, int32_t axis,
                     const std::vector<int64_t> &output_shape) {
    const std::string output_name = NextName("cat");
    ProtobufWriter op;
    op.WriteBytesField(1, "concat");
    op.WriteStringMapEntry(2, "values", MakeArgumentList(tensors));
    op.WriteStringMapEntry(2, "axis", MakeArgumentRef(Int32(axis)));
    op.WriteStringMapEntry(2, "interleave", MakeArgumentRef(Bool(false)));
    op.WriteMessageField(
        3, MakeNamedValueType(output_name, kMilFloat16, output_shape));
    op.WriteStringMapEntry(5, "name", MakeStringValue(output_name));
    operations.push_back(std::move(op));
    return output_name;
  }

  std::string MatMul(const std::string &lhs, const std::string &rhs,
                     bool transpose_x, bool transpose_y,
                     const std::vector<int64_t> &output_shape) {
    return Op("matmul", "mm",
              {{"x", lhs},
               {"y", rhs},
               {"transpose_x", Bool(transpose_x)},
               {"transpose_y", Bool(transpose_y)}},
              output_shape);
  }

  std::string Softmax(const std::string &x, int32_t axis,
                      const std::vector<int64_t> &shape) {
    return Op("softmax", "sm", {{"x", x}, {"axis", Int32(axis)}}, shape);
  }

  std::string Float16(float scalar) {
    return Const("f16", kMilFloat16, {}, MakeFloat16Value(scalar));
  }

private:
  WeightBlobStorage &storage_;
  int next_id_ = 0;

  std::string NextName(const std::string &prefix) {
    return prefix + "_" + std::to_string(next_id_++);
  }

  std::string Const(const std::string &prefix, MilDataType data_type,
                    const std::vector<int64_t> &shape,
                    const ProtobufWriter &value) {
    const std::string name = NextName(prefix);
    ProtobufWriter op;
    op.WriteBytesField(1, "const");
    op.WriteMessageField(3, MakeNamedValueType(name, data_type, shape));
    op.WriteStringMapEntry(5, "name", MakeStringValue(name));
    op.WriteStringMapEntry(5, "val", value);
    operations.push_back(std::move(op));
    return name;
  }

  std::string Str(const std::string &text) {
    return Const("str", kMilString, {}, MakeStringValue(text));
  }

  std::string Bool(bool flag) {
    return Const("b", kMilBool, {}, MakeBoolValue(flag));
  }

  std::string Int32(int32_t scalar) {
    return Const("i", kMilInt32, {}, MakeInt32Value(scalar));
  }

  std::string Int32Vec(const std::vector<int32_t> &values) {
    return Const("iv", kMilInt32, {static_cast<int64_t>(values.size())},
                 MakeInt32VectorValue(values));
  }

  std::string Op(const std::string &op_type, const std::string &prefix,
                 const std::vector<std::pair<std::string, std::string>> &inputs,
                 const std::vector<int64_t> &output_shape) {
    const std::string name = NextName(prefix);
    ProtobufWriter op;
    op.WriteBytesField(1, op_type);
    for (const auto &[input_key, input_value] : inputs) {
      op.WriteStringMapEntry(2, input_key, MakeArgumentRef(input_value));
    }
    op.WriteMessageField(3,
                         MakeNamedValueType(name, kMilFloat16, output_shape));
    op.WriteStringMapEntry(5, "name", MakeStringValue(name));
    operations.push_back(std::move(op));
    return name;
  }
};

void HashBytes(uint64_t &hash_state, const void *data, size_t byte_size) {
  const auto *bytes = static_cast<const uint8_t *>(data);
  for (size_t index = 0; index < byte_size; ++index) {
    hash_state ^= static_cast<uint64_t>(bytes[index]);
    hash_state *= 1099511628211ULL;
  }
}

std::string ComputeModelFingerprint(const WhisperConfig &config,
                                    const omni_common::WeightMap &weights,
                                    bool use_w8_weights) {
  uint64_t hash_state = 14695981039346656037ULL;
  constexpr char kVersionTag[] = "whisper-ane-v1-perhead-axis1";
  HashBytes(hash_state, kVersionTag, sizeof(kVersionTag));
  const int config_fields[] = {
      config.mel_bin_count,     config.audio_context_length,
      config.audio_width,       config.audio_head_count,
      config.audio_layer_count, use_w8_weights ? 8 : 16};
  HashBytes(hash_state, config_fields, sizeof(config_fields));
  const std::vector<std::string> probe_tensors = {
      "encoder.conv1.weight",
      "encoder.blocks.0.attn.query.weight",
      "encoder.blocks." + std::to_string(config.audio_layer_count - 1) +
          ".mlp2.weight",
      "encoder.ln_post.weight",
  };
  for (const std::string &tensor_name : probe_tensors) {
    mx::array probe =
        mx::contiguous(mx::astype(weights.at(tensor_name), mx::float16));
    mx::eval(probe);
    const size_t sample_bytes = std::min<size_t>(probe.nbytes(), 4096);
    HashBytes(hash_state, probe.data<void>(), sample_bytes);
    const size_t total_bytes = probe.nbytes();
    HashBytes(hash_state, &total_bytes, sizeof(total_bytes));
  }
  std::ostringstream hex;
  hex << std::hex << std::setfill('0') << std::setw(16) << hash_state;
  return hex.str();
}

fs::path ResolveCacheDirectory() {
  if (const char *override_dir = std::getenv("SGLANG_OMNI_ANE_CACHE_DIR")) {
    if (override_dir[0] != '\0') {
      return fs::path(override_dir);
    } else {
    }
  } else {
  }
  std::error_code error_code;
  fs::path temp_root = fs::temp_directory_path(error_code);
  if (error_code || temp_root.empty()) {
    temp_root = "/tmp";
  } else {
  }
  return temp_root / "sglang-omni-ane-cache";
}

bool WriteCoreMlPackage(const fs::path &package_dir,
                        const WhisperConfig &config,
                        const omni_common::WeightMap &weights,
                        bool use_w8_weights) {
  std::error_code error_code;
  fs::remove_all(package_dir, error_code);
  fs::create_directories(package_dir / "Data/com.apple.CoreML/weights",
                         error_code);
  if (error_code) {
    return false;
  } else {
  }

  const int64_t mel_bins = config.mel_bin_count;
  const int64_t width = config.audio_width;
  const int64_t head_count = config.audio_head_count;
  const int64_t head_dim = width / head_count;
  const int64_t frame_count = config.audio_context_length;
  const int64_t layer_count = config.audio_layer_count;
  const int64_t ffn_width = weights.at("encoder.blocks.0.mlp1.weight").shape(0);

  WeightBlobStorage storage;
  MilGraphBuilder builder(storage);

  // MLX Conv1d weight [out, kernel, in] -> NCHW Conv2d [out, in, 1, kernel].
  const mx::array conv1_weight =
      mx::reshape(mx::transpose(weights.at("encoder.conv1.weight"), {0, 2, 1}),
                  {static_cast<int>(width), static_cast<int>(mel_bins), 1, 3});
  const mx::array conv2_weight =
      mx::reshape(mx::transpose(weights.at("encoder.conv2.weight"), {0, 2, 1}),
                  {static_cast<int>(width), static_cast<int>(width), 1, 3});
  std::string hidden = builder.Gelu(
      builder.Conv2d(
          "mel", builder.BlobFloat16("c1w", conv1_weight),
          builder.BlobFloat16("c1b", weights.at("encoder.conv1.bias")), {1, 1},
          {0, 0, 1, 1}, {1, width, 1, kMelFrameCount}),
      {1, width, 1, kMelFrameCount});
  hidden = builder.Gelu(
      builder.Conv2d(
          hidden, builder.BlobFloat16("c2w", conv2_weight),
          builder.BlobFloat16("c2b", weights.at("encoder.conv2.bias")), {1, 2},
          {0, 0, 1, 1}, {1, width, 1, frame_count}),
      {1, width, 1, frame_count});
  const mx::array pos_slice =
      mx::slice(weights.at("encoder.positional_embedding"), {0, 0},
                {static_cast<int>(frame_count), static_cast<int>(width)});
  const mx::array pos_nchw = mx::reshape(
      mx::transpose(pos_slice, {1, 0}),
      {1, static_cast<int>(width), 1, static_cast<int>(frame_count)});
  hidden = builder.Add(hidden, builder.BlobFloat16("pos", pos_nchw),
                       {1, width, 1, frame_count});

  const auto add_linear_weight = [&](const std::string &key,
                                     const mx::array &weight_4d) {
    if (use_w8_weights) {
      return builder.BlobWeightInt8(key, weight_4d);
    } else {
      return builder.BlobFloat16(key, weight_4d);
    }
  };

  // Fold 1 / sqrt(head_dim) directly into Q projection weights and bias.
  const float query_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const mx::array query_scale_arr(query_scale, mx::float32);
  const mx::array zero_key_bias =
      mx::zeros({static_cast<int>(width)}, mx::float32);

  for (int64_t layer = 0; layer < layer_count; ++layer) {
    const std::string prefix = "encoder.blocks." + std::to_string(layer);
    const std::string attn_norm = builder.LayerNorm4D(
        hidden,
        builder.BlobFloat16(prefix + ".g1",
                            mx::reshape(weights.at(prefix + ".attn_ln.weight"),
                                        {1, static_cast<int>(width), 1, 1})),
        builder.BlobFloat16(prefix + ".b1",
                            mx::reshape(weights.at(prefix + ".attn_ln.bias"),
                                        {1, static_cast<int>(width), 1, 1})),
        width, frame_count);
    const mx::array scaled_q_weight = mx::multiply(
        mx::astype(weights.at(prefix + ".attn.query.weight"), mx::float32),
        query_scale_arr);
    const mx::array scaled_q_bias = mx::multiply(
        mx::astype(weights.at(prefix + ".attn.query.bias"), mx::float32),
        query_scale_arr);
    const mx::array fused_qkv_weight = mx::reshape(
        mx::concatenate(
            {scaled_q_weight,
             mx::astype(weights.at(prefix + ".attn.key.weight"), mx::float32),
             mx::astype(weights.at(prefix + ".attn.value.weight"),
                        mx::float32)},
            0),
        {static_cast<int>(3 * width), static_cast<int>(width), 1, 1});
    const mx::array fused_qkv_bias = mx::concatenate(
        {scaled_q_bias, zero_key_bias,
         mx::astype(weights.at(prefix + ".attn.value.bias"), mx::float32)},
        0);
    const std::string qkv = builder.Conv2d(
        attn_norm, add_linear_weight(prefix + ".wqkv", fused_qkv_weight),
        builder.BlobFloat16(prefix + ".bqkv", fused_qkv_bias), {1, 1},
        {0, 0, 0, 0}, {1, 3 * width, 1, frame_count});
    const std::vector<std::string> qkv_parts =
        builder.SplitN(qkv, 1, 3, {1, width, 1, frame_count});
    const std::vector<std::string> q_heads =
        builder.SplitN(qkv_parts[0], 1, static_cast<int>(head_count),
                       {1, head_dim, 1, frame_count});
    const std::vector<std::string> k_heads =
        builder.SplitN(qkv_parts[1], 1, static_cast<int>(head_count),
                       {1, head_dim, 1, frame_count});
    const std::vector<std::string> v_heads =
        builder.SplitN(qkv_parts[2], 1, static_cast<int>(head_count),
                       {1, head_dim, 1, frame_count});

    // Per-head [1, 1500, 1, 1500] (4.5 MB) stays resident in M4 ANE SRAM and
    // places the key axis on channel axis 1 for hardware Softmax.
    std::vector<std::string> head_outputs;
    head_outputs.reserve(static_cast<size_t>(head_count));
    for (int64_t head = 0; head < head_count; ++head) {
      const std::string scores = builder.MatMul(
          builder.Reshape(k_heads[head], {1, head_dim, frame_count}),
          builder.Reshape(q_heads[head], {1, head_dim, frame_count}), true,
          false, {1, frame_count, frame_count});
      const std::string probs = builder.Reshape(
          builder.Softmax(
              builder.Reshape(scores, {1, frame_count, 1, frame_count}), 1,
              {1, frame_count, 1, frame_count}),
          {1, frame_count, frame_count});
      const std::string attended = builder.MatMul(
          builder.Reshape(v_heads[head], {1, head_dim, frame_count}), probs,
          false, false, {1, head_dim, frame_count});
      head_outputs.push_back(
          builder.Reshape(attended, {1, head_dim, 1, frame_count}));
    }
    const std::string attended_all =
        builder.Concat(head_outputs, 1, {1, width, 1, frame_count});
    const std::string attn_out = builder.Conv2d(
        attended_all,
        add_linear_weight(prefix + ".wo",
                          mx::reshape(weights.at(prefix + ".attn.out.weight"),
                                      {static_cast<int>(width),
                                       static_cast<int>(width), 1, 1})),
        builder.BlobFloat16(prefix + ".bo",
                            weights.at(prefix + ".attn.out.bias")),
        {1, 1}, {0, 0, 0, 0}, {1, width, 1, frame_count});
    const std::string post_attn =
        builder.Add(hidden, attn_out, {1, width, 1, frame_count});

    const std::string mlp_norm = builder.LayerNorm4D(
        post_attn,
        builder.BlobFloat16(prefix + ".g2",
                            mx::reshape(weights.at(prefix + ".mlp_ln.weight"),
                                        {1, static_cast<int>(width), 1, 1})),
        builder.BlobFloat16(prefix + ".b2",
                            mx::reshape(weights.at(prefix + ".mlp_ln.bias"),
                                        {1, static_cast<int>(width), 1, 1})),
        width, frame_count);
    const std::string mlp_hidden = builder.Gelu(
        builder.Conv2d(
            mlp_norm,
            add_linear_weight(prefix + ".wm1",
                              mx::reshape(weights.at(prefix + ".mlp1.weight"),
                                          {static_cast<int>(ffn_width),
                                           static_cast<int>(width), 1, 1})),
            builder.BlobFloat16(prefix + ".bm1",
                                weights.at(prefix + ".mlp1.bias")),
            {1, 1}, {0, 0, 0, 0}, {1, ffn_width, 1, frame_count}),
        {1, ffn_width, 1, frame_count});
    const std::string mlp_out = builder.Conv2d(
        mlp_hidden,
        add_linear_weight(prefix + ".wm2",
                          mx::reshape(weights.at(prefix + ".mlp2.weight"),
                                      {static_cast<int>(width),
                                       static_cast<int>(ffn_width), 1, 1})),
        builder.BlobFloat16(prefix + ".bm2", weights.at(prefix + ".mlp2.bias")),
        {1, 1}, {0, 0, 0, 0}, {1, width, 1, frame_count});
    hidden = builder.Add(post_attn, mlp_out, {1, width, 1, frame_count});
  }

  hidden = builder.LayerNorm4D(
      hidden,
      builder.BlobFloat16("ln_post.g",
                          mx::reshape(weights.at("encoder.ln_post.weight"),
                                      {1, static_cast<int>(width), 1, 1})),
      builder.BlobFloat16("ln_post.b",
                          mx::reshape(weights.at("encoder.ln_post.bias"),
                                      {1, static_cast<int>(width), 1, 1})),
      width, frame_count);
  const std::string output_name =
      builder.Transpose(builder.Reshape(hidden, {1, width, frame_count}),
                        {0, 2, 1}, {1, frame_count, width});

  if (!storage.WriteToFile(package_dir /
                           "Data/com.apple.CoreML/weights/weight.bin")) {
    return false;
  } else {
  }

  const std::string opset = use_w8_weights ? "CoreML8" : "CoreML7";
  const int specification_version = use_w8_weights ? 9 : 8;

  ProtobufWriter block;
  block.WriteBytesField(2, output_name);
  for (const ProtobufWriter &operation : builder.operations) {
    block.WriteMessageField(3, operation);
  }
  ProtobufWriter function;
  function.WriteMessageField(
      1,
      MakeNamedValueType("mel", kMilFloat16, {1, mel_bins, 1, kMelFrameCount}));
  function.WriteBytesField(2, opset);
  function.WriteStringMapEntry(3, opset, block);
  ProtobufWriter program;
  program.WriteInt64Field(1, 1);
  program.WriteStringMapEntry(2, "main", function);

  ProtobufWriter description;
  description.WriteMessageField(
      1, MakeFeatureDescription("mel", {1, mel_bins, 1, kMelFrameCount}));
  description.WriteMessageField(
      10, MakeFeatureDescription(output_name, {1, frame_count, width}));

  ProtobufWriter model;
  model.WriteInt64Field(1, specification_version);
  model.WriteMessageField(2, description);
  model.WriteMessageField(502, program);

  {
    std::ofstream model_stream(
        package_dir / "Data/com.apple.CoreML/model.mlmodel", std::ios::binary);
    model_stream.write(model.buffer.data(),
                       static_cast<std::streamsize>(model.buffer.size()));
    if (!model_stream.good()) {
      return false;
    } else {
    }
  }
  {
    std::ofstream manifest(package_dir / "Manifest.json");
    manifest
        << R"({"fileFormatVersion":"1.0.0","itemInfoEntries":{"00000000-0000-0000-0000-000000000001":{"author":"com.apple.CoreML","description":"CoreML Model Specification","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"},"00000000-0000-0000-0000-000000000002":{"author":"com.apple.CoreML","description":"CoreML Model Weights","name":"weights","path":"com.apple.CoreML/weights"}},"rootModelIdentifier":"00000000-0000-0000-0000-000000000001"})";
    if (!manifest.good()) {
      return false;
    } else {
    }
  }
  return true;
}

} // namespace

struct WhisperAneEncoder::Impl {
  MLModel *model = nil;
  NSString *output_name = nil;
  int mel_bin_count = 0;
  int audio_context_length = 0;
  int audio_width = 0;
};

WhisperAneEncoder::WhisperAneEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

WhisperAneEncoder::~WhisperAneEncoder() = default;

void SetAneAudioEncoderEnabled(bool enabled) {
  g_whisper_ane_encoder_override.store(true, std::memory_order_relaxed);
  g_whisper_ane_encoder_enabled.store(enabled, std::memory_order_relaxed);
}

bool AneAudioEncoderEnabled() {
  if (g_whisper_ane_encoder_override.load(std::memory_order_relaxed)) {
    return g_whisper_ane_encoder_enabled.load(std::memory_order_relaxed);
  } else {
  }
  const char *env_value = std::getenv("SGLANG_OMNI_ANE_AUDIO_ENCODER");
  return env_value != nullptr && env_value[0] == '1';
}

std::unique_ptr<WhisperAneEncoder>
WhisperAneEncoder::Create(const WhisperConfig &config,
                          const omni_common::WeightMap &weights) {
  if (config.mel_bin_count <= 0 || config.audio_context_length != 1500 ||
      config.audio_width < 64 || config.audio_head_count <= 0 ||
      config.audio_layer_count <= 0 ||
      (config.audio_width % config.audio_head_count) != 0) {
    return nullptr;
  } else if (weights.count("encoder.conv1.weight") == 0 ||
             weights.count("encoder.ln_post.weight") == 0 ||
             weights.count("encoder.blocks.0.attn.query.weight") == 0 ||
             weights.count("encoder.blocks.0.mlp1.weight") == 0 ||
             weights.at("encoder.conv1.weight").dtype() != mx::float16) {
    return nullptr;
  } else {
  }

  @autoreleasepool {
    bool use_w8_weights = false;
    if (omni_common::LoadTimeQuantization()) {
      if (@available(macOS 15.0, *)) {
        use_w8_weights = true;
      } else {
      }
    } else {
    }

    const std::string fingerprint =
        ComputeModelFingerprint(config, weights, use_w8_weights);
    const fs::path cache_dir = ResolveCacheDirectory();
    std::error_code error_code;
    fs::create_directories(cache_dir, error_code);
    if (error_code) {
      return nullptr;
    } else {
    }
    const fs::path compiled_path =
        cache_dir / ("whisper_encoder_" + fingerprint + ".mlmodelc");

    if (!fs::exists(compiled_path)) {
      const fs::path temp_package =
          cache_dir / ("tmp_whisper_" + fingerprint + ".mlpackage");
      if (!WriteCoreMlPackage(temp_package, config, weights, use_w8_weights)) {
        fs::remove_all(temp_package, error_code);
        return nullptr;
      } else {
      }
      NSURL *package_url = [NSURL
          fileURLWithPath:[NSString stringWithUTF8String:temp_package.c_str()]];
      NSError *compile_error = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      NSURL *compiled_temp_url = [MLModel compileModelAtURL:package_url
                                                      error:&compile_error];
#pragma clang diagnostic pop
      fs::remove_all(temp_package, error_code);
      if (!compiled_temp_url || compile_error != nil) {
        std::cerr << "Whisper ANE encoder compile failed, falling back to GPU: "
                  << (compile_error != nil
                          ? compile_error.localizedDescription.UTF8String
                          : "unknown error")
                  << "\n";
        return nullptr;
      } else {
      }
      const fs::path compiled_temp_path(compiled_temp_url.path.UTF8String);
      fs::rename(compiled_temp_path, compiled_path, error_code);
      if (error_code) {
        fs::remove_all(compiled_temp_path, error_code);
        if (!fs::exists(compiled_path)) {
          return nullptr;
        } else {
        }
      } else {
      }
    } else {
    }

    NSURL *compiled_url = [NSURL
        fileURLWithPath:[NSString stringWithUTF8String:compiled_path.c_str()]];
    MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *load_error = nil;
    MLModel *loaded_model = [MLModel modelWithContentsOfURL:compiled_url
                                              configuration:configuration
                                                      error:&load_error];
    if (!loaded_model || load_error != nil) {
      std::cerr << "Whisper ANE encoder load failed, falling back to GPU: "
                << (load_error != nil
                        ? load_error.localizedDescription.UTF8String
                        : "unknown error")
                << "\n";
      return nullptr;
    } else {
    }
    auto impl = std::make_unique<Impl>();
    impl->model = loaded_model;
    impl->output_name = loaded_model.modelDescription.outputDescriptionsByName
                            .allKeys.firstObject;
    impl->mel_bin_count = config.mel_bin_count;
    impl->audio_context_length = config.audio_context_length;
    impl->audio_width = config.audio_width;
    return std::unique_ptr<WhisperAneEncoder>(
        new WhisperAneEncoder(std::move(impl)));
  }
}

std::optional<WhisperAneEncodedBuffer> WhisperAneEncoder::EncodeWindowBuffer(
    std::span<const float> window_samples) const {
  if (!impl_ || impl_->model == nil) {
    return std::nullopt;
  } else {
  }
  const omni_common::LogMelBuffer mel =
      omni_common::ComputeWhisperWindowFeaturesCpu(
          window_samples.data(), static_cast<int>(window_samples.size()),
          impl_->mel_bin_count);
  if (mel.frame_count != kMelFrameCount) {
    return std::nullopt;
  } else {
  }
  @autoreleasepool {
    NSError *error = nil;
    MLMultiArray *mel_input = [[MLMultiArray alloc]
        initWithShape:@[ @1, @(impl_->mel_bin_count), @1, @(kMelFrameCount) ]
             dataType:MLMultiArrayDataTypeFloat16
                error:&error];
    if (!mel_input || error != nil) {
      return std::nullopt;
    } else {
    }
    auto *dest = reinterpret_cast<__fp16 *>(mel_input.dataPointer);
    const size_t element_count =
        static_cast<size_t>(impl_->mel_bin_count) * kMelFrameCount;
    for (size_t index = 0; index < element_count; ++index) {
      dest[index] = static_cast<__fp16>(mel.data[index]);
    }
    MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"mel" : mel_input}
                     error:&error];
    if (!provider || error != nil) {
      return std::nullopt;
    } else {
    }
    id<MLFeatureProvider> prediction =
        [impl_->model predictionFromFeatures:provider error:&error];
    if (!prediction || error != nil) {
      return std::nullopt;
    } else {
    }
    MLMultiArray *output_array =
        [prediction featureValueForName:impl_->output_name].multiArrayValue;
    if (!output_array) {
      return std::nullopt;
    } else {
    }
    WhisperAneEncodedBuffer result;
    result.frame_count = impl_->audio_context_length;
    result.audio_width = impl_->audio_width;
    const size_t out_elements =
        static_cast<size_t>(result.frame_count) * result.audio_width;
    result.float16_data.resize(out_elements);
    const auto *source =
        reinterpret_cast<const uint16_t *>(output_array.dataPointer);
    const int frame_stride = output_array.strides[1].intValue;
    if (frame_stride == result.audio_width) {
      std::memcpy(result.float16_data.data(), source,
                  out_elements * sizeof(uint16_t));
    } else {
      for (int frame = 0; frame < result.frame_count; ++frame) {
        std::memcpy(result.float16_data.data() +
                        static_cast<size_t>(frame) * result.audio_width,
                    source + static_cast<size_t>(frame) * frame_stride,
                    static_cast<size_t>(result.audio_width) * sizeof(uint16_t));
      }
    }
    return result;
  }
}

std::optional<mx::array>
WhisperAneEncoder::EncodeWindow(std::span<const float> window_samples) const {
  const std::optional<WhisperAneEncodedBuffer> encoded =
      EncodeWindowBuffer(window_samples);
  if (!encoded.has_value()) {
    return std::nullopt;
  } else {
    return mx::array(
        reinterpret_cast<const mx::float16_t *>(encoded->float16_data.data()),
        {1, encoded->frame_count, encoded->audio_width}, mx::float16);
  }
}

} // namespace whisper
