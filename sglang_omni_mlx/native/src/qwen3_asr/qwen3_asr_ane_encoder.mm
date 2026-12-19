// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_ane_encoder.h"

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

#include "qwen3_asr/qwen3_asr_model.h"

namespace qwen3_asr {

namespace fs = std::filesystem;
namespace mx = mlx::core;

namespace {

std::atomic<bool> g_ane_audio_encoder_enabled(false);

constexpr int kRequiredMelBins = 128;
constexpr int kRequiredWindowHalfFrames = 50;
constexpr int kRequiredWindowInferFrames = 800;
constexpr int kChunksPerWindow = 8;
constexpr int kTokensPerChunk = 13;
constexpr int kTokensPerWindow = kChunksPerWindow * kTokensPerChunk;
constexpr float kMaskedAttentionBias = -10000.0f;
constexpr float kLayerNormEps = 1e-5f;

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
    uint32_t data_type = 1; // MILBlob Float16
    uint64_t byte_size = 0;
    uint64_t data_offset = 0;
    uint64_t padding_bits = 0;
    uint64_t reserved[4] = {0};
  };
  static_assert(sizeof(StorageHeader) == 64);
  static_assert(sizeof(BlobMetadata) == 64);

  struct BlobEntry {
    uint64_t metadata_offset = 0;
    std::vector<int64_t> shape;
  };

  std::vector<uint8_t> bytes;
  uint32_t blob_count = 0;
  std::unordered_map<std::string, BlobEntry> entries_by_key;

  WeightBlobStorage() : bytes(64, 0) {}

  BlobEntry AddOrReuseFloat16(const std::string &weight_key,
                              const mx::array &tensor_input) {
    const auto found = entries_by_key.find(weight_key);
    if (found != entries_by_key.end()) {
      return found->second;
    } else {
    }
    mx::array tensor = mx::contiguous(mx::astype(tensor_input, mx::float16));
    mx::eval(tensor);
    std::vector<int64_t> shape;
    shape.reserve(tensor.ndim());
    for (size_t axis = 0; axis < tensor.ndim(); ++axis) {
      shape.push_back(tensor.shape(static_cast<int>(axis)));
    }
    while ((bytes.size() % 64) != 0) {
      bytes.push_back(0);
    }
    const uint64_t metadata_offset = bytes.size();
    BlobMetadata metadata;
    metadata.byte_size = tensor.nbytes();
    metadata.data_offset = metadata_offset + 64;
    const auto *meta_bytes = reinterpret_cast<const uint8_t *>(&metadata);
    bytes.insert(bytes.end(), meta_bytes, meta_bytes + 64);
    const auto *data_bytes =
        reinterpret_cast<const uint8_t *>(tensor.data<void>());
    bytes.insert(bytes.end(), data_bytes, data_bytes + tensor.nbytes());
    while ((bytes.size() % 64) != 0) {
      bytes.push_back(0);
    }
    ++blob_count;
    BlobEntry entry{metadata_offset, std::move(shape)};
    entries_by_key.emplace(weight_key, entry);
    return entry;
  }

  bool WriteFile(const fs::path &weight_path) {
    StorageHeader header;
    header.blob_count = blob_count;
    header.format_version = 2;
    std::memcpy(bytes.data(), &header, sizeof(header));
    std::ofstream stream(weight_path, std::ios::binary);
    if (!stream) {
      return false;
    } else {
    }
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    return stream.good();
  }
};

ProtobufWriter BuildTensorValueType(MilDataType data_type,
                                    const std::vector<int64_t> &shape) {
  ProtobufWriter tensor_type;
  tensor_type.WriteVarintField(1, static_cast<uint64_t>(data_type));
  if (!shape.empty()) {
    tensor_type.WriteInt64Field(2, static_cast<int64_t>(shape.size()));
    for (int64_t dimension_size : shape) {
      ProtobufWriter constant_dim;
      constant_dim.WriteVarintField(1, static_cast<uint64_t>(dimension_size));
      ProtobufWriter dimension;
      dimension.WriteMessageField(1, constant_dim);
      tensor_type.WriteMessageField(3, dimension);
    }
  } else {
  }
  ProtobufWriter value_type;
  value_type.WriteMessageField(1, tensor_type);
  return value_type;
}

ProtobufWriter BuildNamedValueType(const std::string &variable_name,
                                   MilDataType data_type,
                                   const std::vector<int64_t> &shape) {
  ProtobufWriter named_value;
  named_value.WriteBytesField(1, variable_name);
  named_value.WriteMessageField(2, BuildTensorValueType(data_type, shape));
  return named_value;
}

ProtobufWriter BuildScalarStringValue(const std::string &text) {
  ProtobufWriter strings;
  strings.WriteBytesField(1, text);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(4, strings);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, BuildTensorValueType(kMilString, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter BuildScalarBoolValue(bool flag) {
  ProtobufWriter packed;
  packed.WriteVarint(flag ? 1 : 0);
  ProtobufWriter bools;
  bools.WriteBytesField(1, packed.buffer);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(3, bools);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, BuildTensorValueType(kMilBool, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter BuildScalarInt32Value(int32_t scalar) {
  ProtobufWriter packed;
  packed.WriteVarint(static_cast<uint64_t>(static_cast<int64_t>(scalar)));
  ProtobufWriter ints;
  ints.WriteBytesField(1, packed.buffer);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(2, ints);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, BuildTensorValueType(kMilInt32, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter BuildInt32VectorValue(const std::vector<int32_t> &elements) {
  ProtobufWriter packed;
  for (int32_t element : elements) {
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
      2,
      BuildTensorValueType(kMilInt32, {static_cast<int64_t>(elements.size())}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter BuildScalarFloat16Value(float scalar) {
  const __fp16 half_value = static_cast<__fp16>(scalar);
  std::string raw_bytes(2, '\0');
  std::memcpy(raw_bytes.data(), &half_value, sizeof(half_value));
  ProtobufWriter repeated_bytes;
  repeated_bytes.WriteBytesField(1, raw_bytes);
  ProtobufWriter tensor_value;
  tensor_value.WriteMessageField(7, repeated_bytes);
  ProtobufWriter immediate;
  immediate.WriteMessageField(1, tensor_value);
  ProtobufWriter value;
  value.WriteMessageField(2, BuildTensorValueType(kMilFloat16, {}));
  value.WriteMessageField(3, immediate);
  return value;
}

ProtobufWriter BuildBlobFileFloat16Value(const std::vector<int64_t> &shape,
                                         uint64_t metadata_offset) {
  ProtobufWriter blob_file;
  blob_file.WriteBytesField(1, "@model_path/weights/weight.bin");
  blob_file.WriteVarintField(2, metadata_offset);
  ProtobufWriter value;
  value.WriteMessageField(2, BuildTensorValueType(kMilFloat16, shape));
  value.WriteMessageField(5, blob_file);
  return value;
}

ProtobufWriter BuildArgumentReference(const std::string &variable_name) {
  ProtobufWriter binding;
  binding.WriteBytesField(1, variable_name);
  ProtobufWriter argument;
  argument.WriteMessageField(1, binding);
  return argument;
}

ProtobufWriter BuildFeatureDescription(const std::string &feature_name,
                                       const std::vector<int64_t> &shape) {
  ProtobufWriter array_type;
  for (int64_t dimension_size : shape) {
    array_type.WriteVarintField(1, static_cast<uint64_t>(dimension_size));
  }
  array_type.WriteVarintField(2, static_cast<uint64_t>(kArrayFloat16));
  ProtobufWriter feature_type;
  feature_type.WriteMessageField(5, array_type);
  ProtobufWriter feature_desc;
  feature_desc.WriteBytesField(1, feature_name);
  feature_desc.WriteMessageField(3, feature_type);
  return feature_desc;
}

class MilBlockBuilder {
public:
  explicit MilBlockBuilder(WeightBlobStorage &storage) : storage_(storage) {}

  std::vector<ProtobufWriter> operations;

  std::string ConstFloat16Blob(const std::string &weight_key,
                               const mx::array &tensor) {
    const WeightBlobStorage::BlobEntry entry =
        storage_.AddOrReuseFloat16(weight_key, tensor);
    return EmitConst(
        "weight", kMilFloat16, entry.shape,
        BuildBlobFileFloat16Value(entry.shape, entry.metadata_offset));
  }

  std::string Conv2dStride2(const std::string &input_name,
                            const std::string &weight_name,
                            const std::string &bias_name,
                            const std::vector<int64_t> &output_shape) {
    return EmitOp("conv", "conv2d",
                  {{"x", input_name},
                   {"weight", weight_name},
                   {"bias", bias_name},
                   {"strides", ConstInt32Vector({2, 2})},
                   {"pad_type", ConstString("custom")},
                   {"pad", ConstInt32Vector({1, 1, 1, 1})},
                   {"dilations", ConstInt32Vector({1, 1})},
                   {"groups", ConstInt32(1)}},
                  output_shape);
  }

  std::string GeluExact(const std::string &input_name,
                        const std::vector<int64_t> &shape) {
    return EmitOp("gelu", "gelu",
                  {{"x", input_name}, {"mode", ConstString("EXACT")}}, shape);
  }

  std::string Transpose(const std::string &input_name,
                        const std::vector<int32_t> &permutation,
                        const std::vector<int64_t> &output_shape) {
    return EmitOp("transpose", "transpose",
                  {{"x", input_name}, {"perm", ConstInt32Vector(permutation)}},
                  output_shape);
  }

  std::string Reshape(const std::string &input_name,
                      const std::vector<int64_t> &output_shape) {
    std::vector<int32_t> target_shape;
    target_shape.reserve(output_shape.size());
    for (int64_t dim : output_shape) {
      target_shape.push_back(static_cast<int32_t>(dim));
    }
    return EmitOp(
        "reshape", "reshape",
        {{"x", input_name}, {"shape", ConstInt32Vector(target_shape)}},
        output_shape);
  }

  std::string Linear(const std::string &input_name,
                     const std::string &weight_name,
                     const std::string &bias_name,
                     const std::vector<int64_t> &output_shape) {
    std::vector<std::pair<std::string, std::string>> inputs = {
        {"x", input_name}, {"weight", weight_name}};
    if (!bias_name.empty()) {
      inputs.emplace_back("bias", bias_name);
    } else {
    }
    return EmitOp("linear", "linear", inputs, output_shape);
  }

  std::string Add(const std::string &left_name, const std::string &right_name,
                  const std::vector<int64_t> &shape) {
    return EmitOp("add", "add", {{"x", left_name}, {"y", right_name}}, shape);
  }

  std::string Multiply(const std::string &left_name,
                       const std::string &right_name,
                       const std::vector<int64_t> &shape) {
    return EmitOp("mul", "mul", {{"x", left_name}, {"y", right_name}}, shape);
  }

  std::string LayerNormLastAxis(const std::string &input_name,
                                const std::string &gamma_name,
                                const std::string &beta_name,
                                const std::vector<int64_t> &shape) {
    return EmitOp("layer_norm", "layer_norm",
                  {{"x", input_name},
                   {"axes", ConstInt32Vector({-1})},
                   {"gamma", gamma_name},
                   {"beta", beta_name},
                   {"epsilon", ConstFloat16Scalar(kLayerNormEps)}},
                  shape);
  }

  std::string MatMul(const std::string &left_name,
                     const std::string &right_name, bool transpose_left,
                     bool transpose_right,
                     const std::vector<int64_t> &output_shape) {
    return EmitOp("matmul", "matmul",
                  {{"x", left_name},
                   {"y", right_name},
                   {"transpose_x", ConstBool(transpose_left)},
                   {"transpose_y", ConstBool(transpose_right)}},
                  output_shape);
  }

  std::string SoftmaxLastAxis(const std::string &input_name,
                              const std::vector<int64_t> &shape) {
    return EmitOp("softmax", "softmax",
                  {{"x", input_name}, {"axis", ConstInt32(-1)}}, shape);
  }

  std::vector<std::string> SplitThree(const std::string &input_name,
                                      int32_t axis,
                                      const std::vector<int64_t> &part_shape) {
    std::vector<std::string> output_names = {
        NextName("split_q"), NextName("split_k"), NextName("split_v")};
    ProtobufWriter operation;
    operation.WriteBytesField(1, "split");
    operation.WriteStringMapEntry(2, "x", BuildArgumentReference(input_name));
    operation.WriteStringMapEntry(2, "num_splits",
                                  BuildArgumentReference(ConstInt32(3)));
    operation.WriteStringMapEntry(2, "axis",
                                  BuildArgumentReference(ConstInt32(axis)));
    for (const std::string &output_name : output_names) {
      operation.WriteMessageField(
          3, BuildNamedValueType(output_name, kMilFloat16, part_shape));
    }
    operation.WriteStringMapEntry(5, "name",
                                  BuildScalarStringValue(output_names[0]));
    operations.push_back(std::move(operation));
    return output_names;
  }

  std::string ConstFloat16Scalar(float scalar) {
    return EmitConst("scalar_f16", kMilFloat16, {},
                     BuildScalarFloat16Value(scalar));
  }

private:
  WeightBlobStorage &storage_;
  int next_identifier_ = 0;

  std::string NextName(const std::string &prefix) {
    return prefix + "_" + std::to_string(next_identifier_++);
  }

  std::string EmitConst(const std::string &prefix, MilDataType data_type,
                        const std::vector<int64_t> &shape,
                        const ProtobufWriter &constant_value) {
    const std::string output_name = NextName(prefix);
    ProtobufWriter operation;
    operation.WriteBytesField(1, "const");
    operation.WriteMessageField(
        3, BuildNamedValueType(output_name, data_type, shape));
    operation.WriteStringMapEntry(5, "name",
                                  BuildScalarStringValue(output_name));
    operation.WriteStringMapEntry(5, "val", constant_value);
    operations.push_back(std::move(operation));
    return output_name;
  }

  std::string ConstString(const std::string &text) {
    return EmitConst("scalar_str", kMilString, {},
                     BuildScalarStringValue(text));
  }

  std::string ConstBool(bool flag) {
    return EmitConst("scalar_bool", kMilBool, {}, BuildScalarBoolValue(flag));
  }

  std::string ConstInt32(int32_t scalar) {
    return EmitConst("scalar_i32", kMilInt32, {},
                     BuildScalarInt32Value(scalar));
  }

  std::string ConstInt32Vector(const std::vector<int32_t> &elements) {
    return EmitConst("vec_i32", kMilInt32,
                     {static_cast<int64_t>(elements.size())},
                     BuildInt32VectorValue(elements));
  }

  std::string
  EmitOp(const std::string &operation_type, const std::string &prefix,
         const std::vector<std::pair<std::string, std::string>> &inputs,
         const std::vector<int64_t> &output_shape) {
    const std::string output_name = NextName(prefix);
    ProtobufWriter operation;
    operation.WriteBytesField(1, operation_type);
    for (const auto &[param_name, var_name] : inputs) {
      operation.WriteStringMapEntry(2, param_name,
                                    BuildArgumentReference(var_name));
    }
    operation.WriteMessageField(
        3, BuildNamedValueType(output_name, kMilFloat16, output_shape));
    operation.WriteStringMapEntry(5, "name",
                                  BuildScalarStringValue(output_name));
    operations.push_back(std::move(operation));
    return output_name;
  }
};

struct BuiltFunction {
  std::string function_name;
  int window_batch_size = 1;
  std::string output_name;
  std::vector<int64_t> output_shape;
  ProtobufWriter function_proto;
};

BuiltFunction
BuildAudioWindowFunction(const std::string &function_name,
                         const std::string &opset_name, int window_batch_size,
                         const AudioEncoderConfig &audio_config,
                         const omni_common::Checkpoint &checkpoint,
                         const mx::array &sinusoidal_positions, int output_dim,
                         WeightBlobStorage &storage) {
  const int chunk_batch = window_batch_size * kChunksPerWindow;
  const int model_dim = audio_config.d_model;
  const int head_count = audio_config.encoder_attention_heads;
  const int head_dim = model_dim / head_count;
  const int conv_channels =
      checkpoint.Weight("audio_tower.conv2d3.weight").shape(0);
  const int conv_flat_dim =
      checkpoint.Weight("audio_tower.conv_out.weight").shape(1);
  const int ffn_dim =
      checkpoint.Weight("audio_tower.layers.0.fc1.weight").shape(0);

  MilBlockBuilder builder(storage);
  std::string hidden_states = builder.Conv2dStride2(
      "mel_chunks",
      builder.ConstFloat16Blob(
          "conv2d1.weight",
          mx::transpose(checkpoint.Weight("audio_tower.conv2d1.weight"),
                        {0, 3, 1, 2})),
      builder.ConstFloat16Blob("conv2d1.bias",
                               checkpoint.Weight("audio_tower.conv2d1.bias")),
      {chunk_batch, conv_channels, 64, 50});
  hidden_states =
      builder.GeluExact(hidden_states, {chunk_batch, conv_channels, 64, 50});

  hidden_states = builder.Conv2dStride2(
      hidden_states,
      builder.ConstFloat16Blob(
          "conv2d2.weight",
          mx::transpose(checkpoint.Weight("audio_tower.conv2d2.weight"),
                        {0, 3, 1, 2})),
      builder.ConstFloat16Blob("conv2d2.bias",
                               checkpoint.Weight("audio_tower.conv2d2.bias")),
      {chunk_batch, conv_channels, 32, 25});
  hidden_states =
      builder.GeluExact(hidden_states, {chunk_batch, conv_channels, 32, 25});

  hidden_states = builder.Conv2dStride2(
      hidden_states,
      builder.ConstFloat16Blob(
          "conv2d3.weight",
          mx::transpose(checkpoint.Weight("audio_tower.conv2d3.weight"),
                        {0, 3, 1, 2})),
      builder.ConstFloat16Blob("conv2d3.bias",
                               checkpoint.Weight("audio_tower.conv2d3.bias")),
      {chunk_batch, conv_channels, 16, kTokensPerChunk});
  hidden_states = builder.GeluExact(
      hidden_states, {chunk_batch, conv_channels, 16, kTokensPerChunk});

  hidden_states =
      builder.Transpose(hidden_states, {0, 3, 1, 2},
                        {chunk_batch, kTokensPerChunk, conv_channels, 16});
  hidden_states = builder.Reshape(
      hidden_states, {window_batch_size, kTokensPerWindow, conv_flat_dim});
  hidden_states = builder.Linear(
      hidden_states,
      builder.ConstFloat16Blob(
          "conv_out.weight", checkpoint.Weight("audio_tower.conv_out.weight")),
      "", {window_batch_size, kTokensPerWindow, model_dim});

  const mx::array single_chunk_pos = mx::slice(sinusoidal_positions, {0, 0, 0},
                                               {1, kTokensPerChunk, model_dim});
  std::vector<mx::array> repeated_pos(kChunksPerWindow, single_chunk_pos);
  const mx::array window_pos = mx::concatenate(repeated_pos, 1);
  hidden_states = builder.Add(hidden_states,
                              builder.ConstFloat16Blob("pos_emb", window_pos),
                              {window_batch_size, kTokensPerWindow, model_dim});

  const std::string attention_scale = builder.ConstFloat16Scalar(
      1.0f / std::sqrt(static_cast<float>(head_dim)));

  for (int layer_index = 0; layer_index < audio_config.encoder_layers;
       ++layer_index) {
    const std::string prefix =
        "audio_tower.layers." + std::to_string(layer_index);
    const std::string normed = builder.LayerNormLastAxis(
        hidden_states,
        builder.ConstFloat16Blob(
            prefix + ".ln1.w",
            checkpoint.Weight(prefix + ".self_attn_layer_norm.weight")),
        builder.ConstFloat16Blob(
            prefix + ".ln1.b",
            checkpoint.Weight(prefix + ".self_attn_layer_norm.bias")),
        {window_batch_size, kTokensPerWindow, model_dim});

    const mx::array qkv_weight = mx::concatenate(
        {checkpoint.Weight(prefix + ".self_attn.q_proj.weight"),
         checkpoint.Weight(prefix + ".self_attn.k_proj.weight"),
         checkpoint.Weight(prefix + ".self_attn.v_proj.weight")},
        0);
    const mx::array qkv_bias =
        mx::concatenate({checkpoint.Weight(prefix + ".self_attn.q_proj.bias"),
                         checkpoint.Weight(prefix + ".self_attn.k_proj.bias"),
                         checkpoint.Weight(prefix + ".self_attn.v_proj.bias")},
                        0);
    const std::string qkv = builder.Linear(
        normed, builder.ConstFloat16Blob(prefix + ".qkv.w", qkv_weight),
        builder.ConstFloat16Blob(prefix + ".qkv.b", qkv_bias),
        {window_batch_size, kTokensPerWindow, 3 * model_dim});
    const std::vector<std::string> qkv_parts = builder.SplitThree(
        qkv, -1, {window_batch_size, kTokensPerWindow, model_dim});

    const std::string query = builder.Transpose(
        builder.Reshape(qkv_parts[0], {window_batch_size, kTokensPerWindow,
                                       head_count, head_dim}),
        {0, 2, 1, 3},
        {window_batch_size, head_count, kTokensPerWindow, head_dim});
    const std::string key = builder.Transpose(
        builder.Reshape(qkv_parts[1], {window_batch_size, kTokensPerWindow,
                                       head_count, head_dim}),
        {0, 2, 1, 3},
        {window_batch_size, head_count, kTokensPerWindow, head_dim});
    const std::string value = builder.Transpose(
        builder.Reshape(qkv_parts[2], {window_batch_size, kTokensPerWindow,
                                       head_count, head_dim}),
        {0, 2, 1, 3},
        {window_batch_size, head_count, kTokensPerWindow, head_dim});

    // Note: explicit matmul + softmax keeps FP16 parity on masked tail windows
    // higher than CoreML's fused SDPA op on ANE.
    std::string scores = builder.MatMul(
        query, key, false, true,
        {window_batch_size, head_count, kTokensPerWindow, kTokensPerWindow});
    scores = builder.Multiply(
        scores, attention_scale,
        {window_batch_size, head_count, kTokensPerWindow, kTokensPerWindow});
    scores = builder.Add(
        scores, "attn_mask",
        {window_batch_size, head_count, kTokensPerWindow, kTokensPerWindow});
    const std::string probabilities =
        builder.SoftmaxLastAxis(scores, {window_batch_size, head_count,
                                         kTokensPerWindow, kTokensPerWindow});
    std::string attended = builder.MatMul(
        probabilities, value, false, false,
        {window_batch_size, head_count, kTokensPerWindow, head_dim});
    attended =
        builder.Reshape(builder.Transpose(attended, {0, 2, 1, 3},
                                          {window_batch_size, kTokensPerWindow,
                                           head_count, head_dim}),
                        {window_batch_size, kTokensPerWindow, model_dim});
    attended = builder.Linear(
        attended,
        builder.ConstFloat16Blob(
            prefix + ".out.w",
            checkpoint.Weight(prefix + ".self_attn.out_proj.weight")),
        builder.ConstFloat16Blob(
            prefix + ".out.b",
            checkpoint.Weight(prefix + ".self_attn.out_proj.bias")),
        {window_batch_size, kTokensPerWindow, model_dim});
    const std::string after_attention =
        builder.Add(hidden_states, attended,
                    {window_batch_size, kTokensPerWindow, model_dim});

    const std::string mlp_input = builder.LayerNormLastAxis(
        after_attention,
        builder.ConstFloat16Blob(
            prefix + ".ln2.w",
            checkpoint.Weight(prefix + ".final_layer_norm.weight")),
        builder.ConstFloat16Blob(
            prefix + ".ln2.b",
            checkpoint.Weight(prefix + ".final_layer_norm.bias")),
        {window_batch_size, kTokensPerWindow, model_dim});
    const std::string fc1_out = builder.GeluExact(
        builder.Linear(
            mlp_input,
            builder.ConstFloat16Blob(prefix + ".fc1.w",
                                     checkpoint.Weight(prefix + ".fc1.weight")),
            builder.ConstFloat16Blob(prefix + ".fc1.b",
                                     checkpoint.Weight(prefix + ".fc1.bias")),
            {window_batch_size, kTokensPerWindow, ffn_dim}),
        {window_batch_size, kTokensPerWindow, ffn_dim});
    const std::string fc2_out = builder.Linear(
        fc1_out,
        builder.ConstFloat16Blob(prefix + ".fc2.w",
                                 checkpoint.Weight(prefix + ".fc2.weight")),
        builder.ConstFloat16Blob(prefix + ".fc2.b",
                                 checkpoint.Weight(prefix + ".fc2.bias")),
        {window_batch_size, kTokensPerWindow, model_dim});
    hidden_states =
        builder.Add(after_attention, fc2_out,
                    {window_batch_size, kTokensPerWindow, model_dim});
  }

  hidden_states = builder.LayerNormLastAxis(
      hidden_states,
      builder.ConstFloat16Blob("ln_post.w",
                               checkpoint.Weight("audio_tower.ln_post.weight")),
      builder.ConstFloat16Blob("ln_post.b",
                               checkpoint.Weight("audio_tower.ln_post.bias")),
      {window_batch_size, kTokensPerWindow, model_dim});
  hidden_states = builder.GeluExact(
      builder.Linear(
          hidden_states,
          builder.ConstFloat16Blob(
              "proj1.w", checkpoint.Weight("audio_tower.proj1.weight")),
          builder.ConstFloat16Blob("proj1.b",
                                   checkpoint.Weight("audio_tower.proj1.bias")),
          {window_batch_size, kTokensPerWindow, model_dim}),
      {window_batch_size, kTokensPerWindow, model_dim});
  const std::string output_name = builder.Linear(
      hidden_states,
      builder.ConstFloat16Blob("proj2.w",
                               checkpoint.Weight("audio_tower.proj2.weight")),
      builder.ConstFloat16Blob("proj2.b",
                               checkpoint.Weight("audio_tower.proj2.bias")),
      {window_batch_size, kTokensPerWindow, output_dim});

  ProtobufWriter block;
  block.WriteBytesField(2, output_name);
  for (const ProtobufWriter &operation : builder.operations) {
    block.WriteMessageField(3, operation);
  }

  ProtobufWriter function;
  function.WriteMessageField(
      1, BuildNamedValueType(
             "mel_chunks", kMilFloat16,
             {chunk_batch, 1, kRequiredMelBins, kChunkFrameCount}));
  function.WriteMessageField(
      1, BuildNamedValueType(
             "attn_mask", kMilFloat16,
             {window_batch_size, 1, kTokensPerWindow, kTokensPerWindow}));
  function.WriteBytesField(2, opset_name);
  function.WriteStringMapEntry(3, opset_name, block);

  return BuiltFunction{function_name,
                       window_batch_size,
                       output_name,
                       {window_batch_size, kTokensPerWindow, output_dim},
                       std::move(function)};
}

bool WriteCoreMlPackage(const fs::path &package_path, int specification_version,
                        const std::vector<BuiltFunction> &functions,
                        WeightBlobStorage &storage) {
  std::error_code error_code;
  fs::remove_all(package_path, error_code);
  const fs::path coreml_dir = package_path / "Data" / "com.apple.CoreML";
  const fs::path weights_dir = coreml_dir / "weights";
  fs::create_directories(weights_dir, error_code);
  if (error_code) {
    return false;
  } else {
  }
  if (!storage.WriteFile(weights_dir / "weight.bin")) {
    return false;
  } else {
  }

  ProtobufWriter program;
  program.WriteInt64Field(1, 1);
  for (const BuiltFunction &built : functions) {
    program.WriteStringMapEntry(2, built.function_name, built.function_proto);
  }

  ProtobufWriter description;
  if (functions.size() == 1) {
    const BuiltFunction &single = functions[0];
    description.WriteMessageField(
        1, BuildFeatureDescription("mel_chunks",
                                   {single.window_batch_size * kChunksPerWindow,
                                    1, kRequiredMelBins, kChunkFrameCount}));
    description.WriteMessageField(
        1, BuildFeatureDescription("attn_mask",
                                   {single.window_batch_size, 1,
                                    kTokensPerWindow, kTokensPerWindow}));
    description.WriteMessageField(
        10, BuildFeatureDescription(single.output_name, single.output_shape));
  } else {
    for (const BuiltFunction &built : functions) {
      ProtobufWriter function_desc;
      function_desc.WriteBytesField(1, built.function_name);
      function_desc.WriteMessageField(
          2, BuildFeatureDescription(
                 "mel_chunks", {built.window_batch_size * kChunksPerWindow, 1,
                                kRequiredMelBins, kChunkFrameCount}));
      function_desc.WriteMessageField(
          2, BuildFeatureDescription("attn_mask",
                                     {built.window_batch_size, 1,
                                      kTokensPerWindow, kTokensPerWindow}));
      function_desc.WriteMessageField(
          3, BuildFeatureDescription(built.output_name, built.output_shape));
      description.WriteMessageField(20, function_desc);
    }
    description.WriteBytesField(21, functions[0].function_name);
  }

  ProtobufWriter model;
  model.WriteInt64Field(1, specification_version);
  model.WriteMessageField(2, description);
  model.WriteMessageField(502, program);

  {
    std::ofstream model_stream(coreml_dir / "model.mlmodel", std::ios::binary);
    if (!model_stream) {
      return false;
    } else {
    }
    model_stream.write(model.buffer.data(),
                       static_cast<std::streamsize>(model.buffer.size()));
    if (!model_stream.good()) {
      return false;
    } else {
    }
  }

  const char *manifest_json = R"({
  "fileFormatVersion": "1.0.0",
  "itemInfoEntries": {
    "00000000-0000-0000-0000-000000000001": {
      "author": "com.apple.CoreML",
      "description": "CoreML Model Specification",
      "name": "model.mlmodel",
      "path": "com.apple.CoreML/model.mlmodel"
    },
    "00000000-0000-0000-0000-000000000002": {
      "author": "com.apple.CoreML",
      "description": "CoreML Model Weights",
      "name": "weights",
      "path": "com.apple.CoreML/weights"
    }
  },
  "rootModelIdentifier": "00000000-0000-0000-0000-000000000001"
}
)";
  std::ofstream manifest_stream(package_path / "Manifest.json");
  if (!manifest_stream) {
    return false;
  } else {
  }
  manifest_stream << manifest_json;
  return manifest_stream.good();
}

void HashBytes(uint64_t &hash_state, const void *data, size_t byte_count) {
  const auto *cursor = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < byte_count; ++i) {
    hash_state ^= static_cast<uint64_t>(cursor[i]);
    hash_state *= 1099511628211ULL;
  }
}

std::string ComputeModelFingerprint(const AudioEncoderConfig &audio_config,
                                    const omni_common::Checkpoint &checkpoint,
                                    bool multi_function) {
  uint64_t hash_state = 14695981039346656037ULL;
  const std::string tag =
      multi_function ? "qwen3_asr_ane_v1_mf" : "qwen3_asr_ane_v1_sf";
  HashBytes(hash_state, tag.data(), tag.size());
  HashBytes(hash_state, &audio_config, sizeof(audio_config));

  const std::vector<std::string> probe_tensors = {
      "audio_tower.conv2d1.weight",
      "audio_tower.conv_out.weight",
      "audio_tower.layers.0.fc1.weight",
      "audio_tower.layers." + std::to_string(audio_config.encoder_layers - 1) +
          ".fc2.weight",
      "audio_tower.proj2.weight",
  };
  for (const std::string &tensor_name : probe_tensors) {
    mx::array probe =
        mx::contiguous(mx::astype(checkpoint.Weight(tensor_name), mx::float16));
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

int CreditedChunkTokens(int chunk_frames, AudioLayout layout) {
  if (layout == AudioLayout::kReference) {
    return ConvOutputFrames(chunk_frames);
  } else {
    return SwiftTokenCount(chunk_frames);
  }
}

} // namespace

struct AneAudioEncoder::Impl {
  MLModel *single_window_model = nil;
  NSString *single_output_name = nil;
  MLModel *double_window_model = nil;
  NSString *double_output_name = nil;
  int output_dim = 0;
};

AneAudioEncoder::AneAudioEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

AneAudioEncoder::~AneAudioEncoder() = default;

void SetAneAudioEncoderEnabled(bool enabled) {
  g_ane_audio_encoder_enabled.store(enabled, std::memory_order_relaxed);
}

bool AneAudioEncoderEnabled() {
  if (g_ane_audio_encoder_enabled.load(std::memory_order_relaxed)) {
    return true;
  } else {
  }
  const char *env_value = std::getenv("SGLANG_OMNI_ANE_AUDIO_ENCODER");
  return env_value != nullptr && env_value[0] == '1';
}

std::unique_ptr<AneAudioEncoder>
AneAudioEncoder::Create(const AudioEncoderConfig &audio_config,
                        const omni_common::Checkpoint &checkpoint,
                        const mx::array &sinusoidal_positions) {
  if (audio_config.num_mel_bins != kRequiredMelBins ||
      audio_config.n_window != kRequiredWindowHalfFrames ||
      audio_config.n_window_infer != kRequiredWindowInferFrames ||
      audio_config.encoder_layers <= 0 || audio_config.d_model <= 0 ||
      audio_config.encoder_attention_heads <= 0 ||
      (audio_config.d_model % audio_config.encoder_attention_heads) != 0) {
    return nullptr;
  } else if (!checkpoint.Has("audio_tower.conv2d1.weight") ||
             !checkpoint.Has("audio_tower.proj2.weight") ||
             checkpoint.Has("audio_tower.conv_out.scales") ||
             checkpoint.Has("audio_tower.proj2.scales")) {
    return nullptr;
  } else {
  }

  @autoreleasepool {
    bool use_multi_function = false;
    if (@available(macOS 15.0, *)) {
      use_multi_function = true;
    } else {
    }

    const int output_dim =
        checkpoint.Weight("audio_tower.proj2.weight").shape(0);
    const std::string fingerprint =
        ComputeModelFingerprint(audio_config, checkpoint, use_multi_function);
    const fs::path cache_dir = ResolveCacheDirectory();
    std::error_code error_code;
    fs::create_directories(cache_dir, error_code);
    if (error_code) {
      return nullptr;
    } else {
    }
    const fs::path compiled_path =
        cache_dir / ("qwen3_asr_audio_" + fingerprint + ".mlmodelc");

    if (!fs::exists(compiled_path)) {
      const fs::path temp_package =
          cache_dir / ("tmp_" + fingerprint + ".mlpackage");
      WeightBlobStorage storage;
      std::vector<BuiltFunction> functions;
      int specification_version = 8;
      if (use_multi_function) {
        specification_version = 9;
        functions.push_back(BuildAudioWindowFunction(
            "win1", "CoreML8", 1, audio_config, checkpoint,
            sinusoidal_positions, output_dim, storage));
        functions.push_back(BuildAudioWindowFunction(
            "win2", "CoreML8", 2, audio_config, checkpoint,
            sinusoidal_positions, output_dim, storage));
      } else {
        functions.push_back(BuildAudioWindowFunction(
            "main", "CoreML7", 1, audio_config, checkpoint,
            sinusoidal_positions, output_dim, storage));
      }

      if (!WriteCoreMlPackage(temp_package, specification_version, functions,
                              storage)) {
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
        std::cerr << "ANE audio encoder compile failed, falling back to GPU: "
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
        // Another process may have populated the cache concurrently.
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
    auto impl = std::make_unique<Impl>();
    impl->output_dim = output_dim;

    NSError *load_error = nil;
    MLModelConfiguration *single_config = [[MLModelConfiguration alloc] init];
    single_config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (use_multi_function) {
      if (@available(macOS 15.0, *)) {
        single_config.functionName = @"win1";
      } else {
      }
    } else {
    }
    impl->single_window_model = [MLModel modelWithContentsOfURL:compiled_url
                                                  configuration:single_config
                                                          error:&load_error];
    if (!impl->single_window_model || load_error != nil) {
      std::cerr << "ANE audio encoder load failed, falling back to GPU: "
                << (load_error != nil
                        ? load_error.localizedDescription.UTF8String
                        : "unknown error")
                << "\n";
      return nullptr;
    } else {
    }
    impl->single_output_name =
        impl->single_window_model.modelDescription.outputDescriptionsByName
            .allKeys.firstObject;

    if (use_multi_function) {
      if (@available(macOS 15.0, *)) {
        MLModelConfiguration *double_config =
            [[MLModelConfiguration alloc] init];
        double_config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        double_config.functionName = @"win2";
        NSError *double_error = nil;
        impl->double_window_model =
            [MLModel modelWithContentsOfURL:compiled_url
                              configuration:double_config
                                      error:&double_error];
        if (impl->double_window_model != nil && double_error == nil) {
          impl->double_output_name =
              impl->double_window_model.modelDescription
                  .outputDescriptionsByName.allKeys.firstObject;
        } else {
          impl->double_window_model = nil;
        }
      } else {
      }
    } else {
    }

    return std::unique_ptr<AneAudioEncoder>(
        new AneAudioEncoder(std::move(impl)));
  }
}

std::optional<AneEncodedBuffer>
AneAudioEncoder::EncodeInternal(const uint16_t *mel_f16, const float *mel_f32,
                                int frame_count, int frame_stride,
                                int start_frame_offset, AudioLayout layout,
                                bool has_earlier_chunks) const {
  if (!impl_ || impl_->single_window_model == nil || frame_count <= 0) {
    return std::nullopt;
  } else if (frame_count < kChunkFrameCount && !has_earlier_chunks) {
    // Sub-second single-chunk clips pad only to frame_count on GPU rather than
    // 100 frames; keep the GPU path so conv right-edge padding stays exact.
    return std::nullopt;
  } else {
  }

  @autoreleasepool {
    const int chunk_count =
        (frame_count + kChunkFrameCount - 1) / kChunkFrameCount;
    const int window_count =
        (chunk_count + kChunksPerWindow - 1) / kChunksPerWindow;

    std::vector<int> chunk_lengths(chunk_count);
    std::vector<int> chunk_credited_tokens(chunk_count);
    int total_tokens = 0;
    for (int chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
      const int start_frame = chunk_index * kChunkFrameCount;
      const int chunk_frames =
          std::min(kChunkFrameCount, frame_count - start_frame);
      chunk_lengths[chunk_index] = chunk_frames;
      const int credited =
          std::min(CreditedChunkTokens(chunk_frames, layout), kTokensPerChunk);
      chunk_credited_tokens[chunk_index] = credited;
      total_tokens += credited;
    }

    const auto pack_window_group =
        [&](int first_window, int group_windows,
            std::vector<int> &valid_tokens_per_window,
            NSError **error) -> id<MLFeatureProvider> {
      const int group_chunks = group_windows * kChunksPerWindow;
      MLMultiArray *mel_input =
          [[MLMultiArray alloc] initWithShape:@[
            @(group_chunks), @1, @(kRequiredMelBins), @(kChunkFrameCount)
          ]
                                     dataType:MLMultiArrayDataTypeFloat16
                                        error:error];
      MLMultiArray *mask_input =
          [[MLMultiArray alloc] initWithShape:@[
            @(group_windows), @1, @(kTokensPerWindow), @(kTokensPerWindow)
          ]
                                     dataType:MLMultiArrayDataTypeFloat16
                                        error:error];
      if (!mel_input || !mask_input) {
        return nil;
      } else {
      }

      auto *mel_dst = reinterpret_cast<uint16_t *>(mel_input.dataPointer);
      std::memset(mel_dst, 0,
                  static_cast<size_t>(group_chunks) * kRequiredMelBins *
                      kChunkFrameCount * sizeof(uint16_t));
      auto *mask_dst = reinterpret_cast<__fp16 *>(mask_input.dataPointer);
      const __fp16 zero_bias = static_cast<__fp16>(0.0f);
      const __fp16 masked_bias = static_cast<__fp16>(kMaskedAttentionBias);

      valid_tokens_per_window.resize(group_windows);
      for (int local_window = 0; local_window < group_windows; ++local_window) {
        const int window_index = first_window + local_window;
        int valid_tokens = 0;
        for (int local_chunk = 0; local_chunk < kChunksPerWindow;
             ++local_chunk) {
          const int chunk_index = window_index * kChunksPerWindow + local_chunk;
          if (chunk_index >= chunk_count) {
            break;
          } else {
          }
          const int start_frame =
              start_frame_offset + chunk_index * kChunkFrameCount;
          const int copy_frames = chunk_lengths[chunk_index];
          const int dst_chunk = local_window * kChunksPerWindow + local_chunk;
          for (int mel_bin = 0; mel_bin < kRequiredMelBins; ++mel_bin) {
            uint16_t *dst_row =
                mel_dst +
                (dst_chunk * kRequiredMelBins + mel_bin) * kChunkFrameCount;
            if (mel_f16 != nullptr) {
              std::memcpy(dst_row,
                          mel_f16 + mel_bin * frame_stride + start_frame,
                          static_cast<size_t>(copy_frames) * sizeof(uint16_t));
            } else {
              const float *src_row =
                  mel_f32 + mel_bin * frame_stride + start_frame;
              auto *dst_half = reinterpret_cast<__fp16 *>(dst_row);
              for (int frame_idx = 0; frame_idx < copy_frames; ++frame_idx) {
                dst_half[frame_idx] = static_cast<__fp16>(src_row[frame_idx]);
              }
            }
          }
          valid_tokens += chunk_credited_tokens[chunk_index];
        }
        valid_tokens_per_window[local_window] = valid_tokens;

        __fp16 *window_mask = mask_dst + static_cast<size_t>(local_window) *
                                             kTokensPerWindow *
                                             kTokensPerWindow;
        if (valid_tokens == kTokensPerWindow) {
          std::memset(window_mask, 0,
                      static_cast<size_t>(kTokensPerWindow) * kTokensPerWindow *
                          sizeof(__fp16));
        } else {
          for (int row = 0; row < kTokensPerWindow; ++row) {
            __fp16 *mask_row = window_mask + row * kTokensPerWindow;
            for (int col = 0; col < kTokensPerWindow; ++col) {
              mask_row[col] = (col < valid_tokens) ? zero_bias : masked_bias;
            }
          }
        }
      }

      return [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"mel_chunks" : mel_input,
        @"attn_mask" : mask_input,
      }
                                                               error:error];
    };

    const int output_dim = impl_->output_dim;
    AneEncodedBuffer result;
    result.token_count = total_tokens;
    result.output_dim = output_dim;
    result.float16_data.resize(static_cast<size_t>(total_tokens) * output_dim);
    int output_row_cursor = 0;
    const auto copy_window_outputs = [&](MLMultiArray *output_array,
                                         const std::vector<int> &valid_tokens) {
      const auto *src =
          reinterpret_cast<const uint16_t *>(output_array.dataPointer);
      const int window_stride = output_array.strides[0].intValue;
      const int token_stride = output_array.strides[1].intValue;
      for (size_t local_window = 0; local_window < valid_tokens.size();
           ++local_window) {
        const int keep_rows = valid_tokens[local_window];
        const uint16_t *window_src = src + local_window * window_stride;
        if (token_stride == output_dim) {
          std::memcpy(result.float16_data.data() +
                          static_cast<size_t>(output_row_cursor) * output_dim,
                      window_src,
                      static_cast<size_t>(keep_rows) * output_dim *
                          sizeof(uint16_t));
        } else {
          for (int row = 0; row < keep_rows; ++row) {
            std::memcpy(result.float16_data.data() +
                            static_cast<size_t>(output_row_cursor + row) *
                                output_dim,
                        window_src + row * token_stride,
                        static_cast<size_t>(output_dim) * sizeof(uint16_t));
          }
        }
        output_row_cursor += keep_rows;
      }
    };

    NSError *error = nil;
    int window_cursor = 0;
    if (impl_->double_window_model != nil && window_count >= 2) {
      const int pair_count = window_count / 2;
      NSMutableArray<id<MLFeatureProvider>> *pair_inputs = [NSMutableArray
          arrayWithCapacity:static_cast<NSUInteger>(pair_count)];
      std::vector<std::vector<int>> pair_valid_tokens(pair_count);
      for (int pair_index = 0; pair_index < pair_count; ++pair_index) {
        id<MLFeatureProvider> provider = pack_window_group(
            window_cursor, 2, pair_valid_tokens[pair_index], &error);
        if (!provider || error != nil) {
          return std::nullopt;
        } else {
        }
        [pair_inputs addObject:provider];
        window_cursor += 2;
      }
      if (pair_count == 1) {
        id<MLFeatureProvider> output =
            [impl_->double_window_model predictionFromFeatures:pair_inputs[0]
                                                         error:&error];
        if (!output || error != nil) {
          return std::nullopt;
        } else {
        }
        MLMultiArray *output_array =
            [output featureValueForName:impl_->double_output_name]
                .multiArrayValue;
        copy_window_outputs(output_array, pair_valid_tokens[0]);
      } else {
        MLArrayBatchProvider *batch_provider = [[MLArrayBatchProvider alloc]
            initWithFeatureProviderArray:pair_inputs];
        id<MLBatchProvider> batch_output =
            [impl_->double_window_model predictionsFromBatch:batch_provider
                                                       error:&error];
        if (!batch_output || error != nil) {
          return std::nullopt;
        } else {
        }
        for (int pair_index = 0; pair_index < pair_count; ++pair_index) {
          MLMultiArray *output_array =
              [[batch_output featuresAtIndex:pair_index]
                  featureValueForName:impl_->double_output_name]
                  .multiArrayValue;
          copy_window_outputs(output_array, pair_valid_tokens[pair_index]);
        }
      }
    } else {
    }

    if (window_cursor < window_count) {
      const int remaining = window_count - window_cursor;
      NSMutableArray<id<MLFeatureProvider>> *single_inputs =
          [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(remaining)];
      std::vector<std::vector<int>> single_valid_tokens(remaining);
      for (int i = 0; i < remaining; ++i) {
        id<MLFeatureProvider> provider = pack_window_group(
            window_cursor + i, 1, single_valid_tokens[i], &error);
        if (!provider || error != nil) {
          return std::nullopt;
        } else {
        }
        [single_inputs addObject:provider];
      }
      if (remaining == 1) {
        id<MLFeatureProvider> output =
            [impl_->single_window_model predictionFromFeatures:single_inputs[0]
                                                         error:&error];
        if (!output || error != nil) {
          return std::nullopt;
        } else {
        }
        MLMultiArray *output_array =
            [output featureValueForName:impl_->single_output_name]
                .multiArrayValue;
        copy_window_outputs(output_array, single_valid_tokens[0]);
      } else {
        MLArrayBatchProvider *batch_provider = [[MLArrayBatchProvider alloc]
            initWithFeatureProviderArray:single_inputs];
        id<MLBatchProvider> batch_output =
            [impl_->single_window_model predictionsFromBatch:batch_provider
                                                       error:&error];
        if (!batch_output || error != nil) {
          return std::nullopt;
        } else {
        }
        for (int i = 0; i < remaining; ++i) {
          MLMultiArray *output_array =
              [[batch_output featuresAtIndex:i]
                  featureValueForName:impl_->single_output_name]
                  .multiArrayValue;
          copy_window_outputs(output_array, single_valid_tokens[i]);
        }
      }
    } else {
    }

    return result;
  }
}

std::optional<AneEncodedBuffer> AneAudioEncoder::EncodeFloat32Buffer(
    const float *mel_data, int mel_bins, int frame_count, int frame_stride,
    int start_frame, AudioLayout layout, bool has_earlier_chunks) const {
  if (mel_data == nullptr || mel_bins != kRequiredMelBins || frame_count <= 0 ||
      start_frame < 0 || start_frame + frame_count > frame_stride) {
    return std::nullopt;
  } else {
    return EncodeInternal(nullptr, mel_data, frame_count, frame_stride,
                          start_frame, layout, has_earlier_chunks);
  }
}

std::optional<mx::array>
AneAudioEncoder::Encode(const mx::array &mel, AudioLayout layout,
                        bool has_earlier_chunks) const {
  if (!impl_ || impl_->single_window_model == nil || mel.ndim() != 2 ||
      mel.shape(0) != kRequiredMelBins) {
    return std::nullopt;
  } else {
  }
  const int frame_count = mel.shape(1);
  if (frame_count <= 0 ||
      (frame_count < kChunkFrameCount && !has_earlier_chunks)) {
    return std::nullopt;
  } else {
  }
  mx::array half_mel = mx::contiguous(mx::astype(mel, mx::float16));
  mx::eval(half_mel);
  const auto *mel_ptr =
      reinterpret_cast<const uint16_t *>(half_mel.data<void>());
  const std::optional<AneEncodedBuffer> encoded =
      EncodeInternal(mel_ptr, nullptr, frame_count, frame_count, 0, layout,
                     has_earlier_chunks);
  if (!encoded.has_value()) {
    return std::nullopt;
  } else {
    return mx::array(
        reinterpret_cast<const mx::float16_t *>(encoded->float16_data.data()),
        {encoded->token_count, encoded->output_dim}, mx::float16);
  }
}

} // namespace qwen3_asr
