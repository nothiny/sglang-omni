// SPDX-License-Identifier: Apache-2.0
#include "common/kv_cache.h"

#include <cassert>

namespace omni_common {

namespace mx = mlx::core;

namespace {

const mx::fast::CustomKernelFunction &KvCacheInitKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "omni_kv_cache_init", {"k_in", "v_in", "cap_in"}, {"k_buf", "v_buf"},
      R"(
        uint idx = thread_position_in_grid.x;
        uint d = uint(k_in_shape[3]);
        uint l = uint(k_in_shape[2]);
        uint cap = uint(cap_in[0]);
        uint col = idx % d;
        uint rem = idx / d;
        uint token = rem % l;
        uint bh = rem / l;
        uint out_idx = (bh * cap + token) * d + col;
        k_buf[out_idx] = k_in[idx];
        v_buf[out_idx] = v_in[idx];
      )");
  return kernel;
}

} // namespace

std::vector<mx::array> KVCache::Arrays() const {
  if (keys_.has_value()) {
    return {*keys_, *values_};
  } else {
    return {};
  }
}

std::pair<mx::array, mx::array>
KVCache::UpdateAndFetch(const mx::array &keys, const mx::array &values) {
  const int new_token_count = keys.shape(2);
  const auto positions = [](const mx::array &heads, int token_count) {
    return mx::Shape{heads.shape(0), heads.shape(1), token_count,
                     heads.shape(3)};
  };
  if (!keys_.has_value()) {
    const int grown_token_count = (new_token_count + kKvCacheStepTokens - 1) /
                                  kKvCacheStepTokens * kKvCacheStepTokens;
    if (mx::default_device().type == mx::Device::DeviceType::gpu &&
        keys.dtype() == values.dtype() && keys.shape() == values.shape()) {
      const mx::Shape capacity_shape = positions(keys, grown_token_count);
      const int total_elements = static_cast<int>(keys.size());
      const int32_t cap_value = grown_token_count;
      const mx::array cap_array(&cap_value, {1}, mx::int32);
      const std::vector<mx::array> initialized = KvCacheInitKernel()(
          {keys, values, cap_array}, {capacity_shape, capacity_shape},
          {keys.dtype(), values.dtype()}, {total_elements, 1, 1}, {256, 1, 1},
          {}, std::nullopt, false, {});
      keys_ = initialized[0];
      values_ = initialized[1];
      offset_ = new_token_count;
      return {mx::slice(*keys_, {0, 0, 0, 0}, positions(*keys_, offset_)),
              mx::slice(*values_, {0, 0, 0, 0}, positions(*values_, offset_))};
    } else {
      keys_ = mx::zeros(positions(keys, grown_token_count), keys.dtype());
      values_ = mx::zeros(positions(values, grown_token_count), values.dtype());
    }
  } else if (offset_ + new_token_count > keys_->shape(2)) {
    const int grown_token_count = (new_token_count + kKvCacheStepTokens - 1) /
                                  kKvCacheStepTokens * kKvCacheStepTokens;
    const mx::array extra_keys =
        mx::zeros(positions(keys, grown_token_count), keys.dtype());
    const mx::array extra_values =
        mx::zeros(positions(values, grown_token_count), values.dtype());
    keys_ = mx::concatenate(
        {mx::slice(*keys_, {0, 0, 0, 0}, positions(*keys_, offset_)),
         extra_keys},
        2);
    values_ = mx::concatenate(
        {mx::slice(*values_, {0, 0, 0, 0}, positions(*values_, offset_)),
         extra_values},
        2);
  } else {
  }
  const mx::Shape start = {0, 0, offset_, 0};
  keys_ = mx::slice_update(*keys_, keys, start,
                           positions(keys, offset_ + new_token_count));
  values_ = mx::slice_update(*values_, values, start,
                             positions(values, offset_ + new_token_count));
  offset_ += new_token_count;
  return {mx::slice(*keys_, {0, 0, 0, 0}, positions(*keys_, offset_)),
          mx::slice(*values_, {0, 0, 0, 0}, positions(*values_, offset_))};
}

void KVCache::KeepRows(const mx::array &rows) {
  if (keys_.has_value()) {
    keys_ = mx::take(*keys_, rows, 0);
    values_ = mx::take(*values_, rows, 0);
  } else {
  }
}

void KVCache::Trim(int token_count) {
  assert(token_count <= offset_);
  offset_ -= token_count;
}

std::pair<mx::array, mx::array> KVCache::Filled() const {
  const mx::Shape stop = {keys_->shape(0), keys_->shape(1), offset_,
                          keys_->shape(3)};
  return {mx::slice(*keys_, {0, 0, 0, 0}, stop),
          mx::slice(*values_, {0, 0, 0, 0}, stop)};
}

} // namespace omni_common
