/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Licensed under the BSD-style license in the root LICENSE file.
 */
#pragma once

// Diagnostic build only. No device pointers escape; snapshots own host bytes.
// Call only between executor operations on the same engine thread.
#ifdef ET_CUDA_RESUME_OBSERVATION
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace executorch::backends::cuda {
class CudaKVCache;
struct ObservedKVLayer {
  int window, storage, heads, head_dim;
  int64_t held_rows, copied_rows;
  size_t row_bytes;
  // Physical-order complete ring, or flat [0, position). Packed rows include
  // their scales, as defined by KVStorageTraits and the native row width.
  std::vector<uint8_t> key, value;
};
struct ObservedKV {
  int owner, column, columns, max_owners, position, written, capacity,
      max_write;
  bool invalid, poisoned;
  int64_t inflight_width;
  std::vector<std::pair<int32_t, int>> mappings;
  std::vector<int32_t> pending_owners, step_owners;
  std::vector<ObservedKVLayer> layers;
};
std::optional<ObservedKV> observe_sequence(CudaKVCache& cache, int32_t owner);
namespace batching {
struct RawTargetStep;
struct RawTargetOutput;
// The callback must copy borrowed output before returning. It must never
// execute a model method or write to any input/output/cache device storage.
using TargetObserver = void (*)(
    const RawTargetStep&,
    const RawTargetOutput&,
    const char* method,
    int width);
extern thread_local TargetObserver resume_target_observer;
} // namespace batching
} // namespace executorch::backends::cuda
#endif
