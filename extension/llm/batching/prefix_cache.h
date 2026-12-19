/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include <executorch/extension/llm/batching/checkpoint_index.h>
#include <executorch/extension/llm/batching/prefix_cache_retention.h>
#include <executorch/extension/llm/batching/runner.h>

namespace executorch {
namespace extension {
namespace llm {
namespace batching {

struct ET_EXPERIMENTAL PrefixMatch {
  Session session;
  std::size_t matched_tokens;
  std::uint64_t cache_entry_id = 0;
  // Protect the source until adoption finishes. The returned Session itself
  // is independent and remains valid after this lease or the cache is gone.
  std::shared_ptr<const int> lease;
};

struct ET_EXPERIMENTAL PrefixCheckpoint {
  Position position;
  CheckpointMetadata metadata = {};
};

// Absolute periodic capture boundaries; retention is configured independently.
inline std::vector<Position> periodic_prefill_breakpoints(
    Position start,
    Position end,
    Position interval,
    bool include_end = false) {
  std::vector<Position> positions;
  if (start < 0 || end <= start || interval <= 0) {
    return positions;
  }
  for (std::int64_t next =
           (static_cast<std::int64_t>(start) / interval + 1) * interval;
       next <= end;
       next += interval) {
    positions.push_back(static_cast<Position>(next));
  }
  if (include_end && (positions.empty() || positions.back() != end)) {
    positions.push_back(end);
  }
  return positions;
}

// Caller-owned snapshots for one Runner and immutable model configuration.
// Serialize calls; lookup/collect may block and cannot run in Runner callbacks.
// Reuse may change numerical results as prefill shapes change.
class ET_EXPERIMENTAL PrefixCache {
 public:
  using EntryView = PrefixCacheEntryView;
  using Entries = PrefixCacheEntries;
  using RetentionPolicy = PrefixCacheRetentionPolicy;
  enum class MatchDecision { Use, Skip, Stop };
  struct FindResult {
    std::optional<PrefixMatch> match;
    bool stopped = false;
  };

  // Best-effort capture; callbacks retain state independently of this handle.
  class PromptCapture {
   public:
    PromptCapture() = default;
    PromptCapture(PromptCapture&&) noexcept = default;
    PromptCapture& operator=(PromptCapture&&) noexcept = default;
    PromptCapture(const PromptCapture&) = delete;
    PromptCapture& operator=(const PromptCapture&) = delete;

    // Wrap once per generation; queue a clone before the first output.
    // on_ready runs at most once, from the first update at which collect()
    // would not block: once that clone has settled, or immediately if none was
    // queued. If generation ends first, collect after it ends. on_ready must
    // not block or throw. User callback exceptions fail generation. An inactive
    // capture returns on_update unchanged.
    GenerationCallback wrap(
        GenerationCallback on_update = {},
        std::function<void()> on_ready = {},
        std::function<bool()> may_capture = {}) {
      if (!state_) {
        return on_update;
      }
      return [state = state_,
              on_update = std::move(on_update),
              on_ready = std::move(on_ready),
              may_capture =
                  std::move(may_capture)](const GenerationUpdate& update) {
        if (!state->attempted && !update.tokens.empty()) {
          state->attempted = true;
#if ET_HAS_EXCEPTIONS
          try {
#endif
            if (!may_capture || may_capture()) {
              state->snapshot = state->request_clone(
                  static_cast<Position>(state->tokens.size()));
            }
#if ET_HAS_EXCEPTIONS
          } catch (...) {
            // Optional capture failure leaves generation usable.
          }
#endif
        }
        // After notification the collector owns the future.
        if (on_ready && state->attempted && !state->notified &&
            (!state->snapshot.valid() ||
             state->snapshot.wait_for(std::chrono::seconds(0)) ==
                 std::future_status::ready)) {
          state->notified = true;
          on_ready();
        }
        if (on_update) {
          on_update(update);
        }
      };
    }

    // Queue without waiting; may run in a Runner callback. Serialize with
    // collect(); at most one clone may be pending. Reusable after collect.
    bool capture_at(Position position, CheckpointMetadata metadata = {}) {
      return state_ && queue_capture(*state_, position, std::move(metadata));
    }

    // Metadata points must increase. After successful try_acquire, on_capture
    // reports whether the caller should collect (true) or release admission
    // (false). All callbacks must be nonblocking.
    std::function<void(Position)> observer(
        std::function<bool()> try_acquire,
        std::function<void(bool queued)> on_capture,
        std::vector<PrefixCheckpoint> checkpoints = {}) {
      if (!state_) {
        return {};
      }
      return [state = state_,
              try_acquire = std::move(try_acquire),
              on_capture = std::move(on_capture),
              checkpoints = std::move(checkpoints)](Position position) {
        if (!try_acquire()) {
          return;
        }
        bool queued = false;
#if ET_HAS_EXCEPTIONS
        try {
#endif
          const auto point = std::lower_bound(
              checkpoints.begin(),
              checkpoints.end(),
              position,
              [](const auto& checkpoint, Position value) {
                return checkpoint.position < value;
              });
          queued = queue_capture(
              *state,
              position,
              point != checkpoints.end() && point->position == position
                  ? point->metadata
                  : CheckpointMetadata{});
#if ET_HAS_EXCEPTIONS
        } catch (...) {
          // Optional capture failure leaves the generation usable.
        }
#endif
        on_capture(queued);
      };
    }

    // May block; serialize with capture_at. With wrap, collect on another
    // thread after on_ready, or wait for generation to finish.
    // The PrefixCache must outlive collection.
    bool collect(const std::function<bool()>& may_publish = {}) {
      auto state = state_;
      if (!state || !state->snapshot.valid()) {
        return false;
      }
#if ET_HAS_EXCEPTIONS
      try {
#endif
        auto metadata = std::move(state->metadata);
        auto snapshot = state->snapshot.get();
        if (!snapshot || (may_publish && !may_publish()) ||
            state->generation != cache_->generation_) {
          return false;
        }
        PrefixIdentity prefix;
        prefix.namespace_id = state->tokens.namespace_id;
        auto remaining = state->captured_tokens;
        for (auto span : state->tokens.spans) {
          if (!remaining) {
            break;
          }
          std::visit(
              [&](auto& s) {
                s.size = std::min(s.size, remaining);
                remaining -= s.size;
              },
              span);
          prefix.spans.push_back(std::move(span));
        }
        return cache_->insert_identity(
            prefix, std::move(*snapshot), std::move(metadata));
#if ET_HAS_EXCEPTIONS
      } catch (const std::bad_alloc&) {
        return false;
      }
#endif
    }

   private:
    friend class PrefixCache;
    struct State {
      std::function<std::future<std::optional<Session>>(Position)>
          request_clone;
      PrefixIdentity tokens;
      std::future<std::optional<Session>> snapshot;
      std::size_t captured_tokens = 0;
      bool attempted = false;
      CheckpointMetadata metadata;
      bool notified = false;
      std::uint64_t generation = 0;
    };

    static bool queue_capture(
        State& state,
        Position position,
        CheckpointMetadata metadata) {
      if (state.snapshot.valid() || position <= 0 ||
          static_cast<std::size_t>(position) > state.tokens.size()) {
        return false;
      }
      state.captured_tokens = static_cast<std::size_t>(position);
      state.snapshot = state.request_clone(position);
      state.metadata = std::move(metadata);
      return true;
    }

    PrefixCache* cache_ = nullptr;
    std::shared_ptr<State> state_;
  };

  explicit PrefixCache(
      std::size_t max_entries,
      RetentionPolicy retention_policy = {},
      std::size_t max_bytes = 0)
      : max_entries_(max_entries),
        max_bytes_(max_bytes),
        retention_policy_(
            retention_policy ? std::move(retention_policy)
                             : RetentionPolicy{lru_prefix_cache_retention}) {}

  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;
  PrefixCache(PrefixCache&&) = delete;
  PrefixCache& operator=(PrefixCache&&) = delete;

  // Supply the complete prompt. Keep the source owned until generation ends.
  // Invalid or disabled capture still forwards the wrapped callback.
  PromptCapture capture_prompt(
      const Session& source,
      const std::vector<Token>& tokens,
      CheckpointMetadata metadata = {}) {
    return capture_identity(source, copy_tokens(tokens), std::move(metadata));
  }

  PromptCapture capture_identity(
      const Session& source,
      const PrefixIdentity& tokens,
      CheckpointMetadata metadata = {}) {
    PromptCapture capture;
    if (max_entries_ == 0 || !tokens.size() || !source.valid() ||
        tokens.size() >
            static_cast<std::size_t>(std::numeric_limits<Position>::max())) {
      return capture;
    }
#if ET_HAS_EXCEPTIONS
    try {
#endif
      capture.state_ =
          std::make_shared<PromptCapture::State>(PromptCapture::State{
              source.make_clone_request(),
              tokens,
              {},
              tokens.size(),
              false,
              std::move(metadata)});
      capture.state_->generation = generation_;
      capture.cache_ = this;
#if ET_HAS_EXCEPTIONS
    } catch (const std::bad_alloc&) {
    }
#endif
    return capture;
  }

  // Takes an idle clone at exactly tokens.size(); refusal releases it.
  // Duplicate keys refresh recency, keeping the existing payload and metadata.
  bool insert(
      const std::vector<Token>& tokens,
      Session snapshot,
      CheckpointMetadata metadata = {}) {
    return insert_identity(
        copy_tokens(tokens), std::move(snapshot), std::move(metadata));
  }

  bool insert_identity(
      const PrefixIdentity& tokens,
      Session snapshot,
      CheckpointMetadata metadata = {}) {
    if (max_entries_ == 0 || !tokens.size() || !snapshot.valid() ||
        tokens.size() >
            static_cast<std::size_t>(std::numeric_limits<Position>::max()) ||
        snapshot.position() != static_cast<Position>(tokens.size())) {
      return false;
    }
#if ET_HAS_EXCEPTIONS
    try {
#endif
      // Charge full-capacity private KV, hidden buffers and retained token
      // backing. Unknown backend charges cannot enter a finite byte budget.
      const auto device = snapshot.checkpoint_bytes();
      if (max_bytes_ && !device) {
        return false;
      }
      std::size_t bytes = device.value_or(0);
      for (const auto& span : tokens.spans) {
        if (const auto* text = std::get_if<TokenSpan>(&span)) {
          const auto n = text->tokens->capacity();
          if (n > (std::numeric_limits<std::size_t>::max() - bytes) /
                  sizeof(Token)) {
            return false;
          }
          bytes += n * sizeof(Token);
        }
      }
      if ((max_bytes_ && bytes > max_bytes_) ||
          next_entry_id_ == std::numeric_limits<std::uint64_t>::max()) {
        return false;
      }
      // Keep a duplicate payload and its provenance together. Never attach
      // new metadata to another producer's numerical checkpoint.
      if (touch_identity(tokens)) {
        return true;
      }
      std::vector<std::list<Entry>::iterator> victims;
      auto remaining = bytes_;
      while (entries_.size() - victims.size() >= max_entries_ ||
             (max_bytes_ && remaining > max_bytes_ - bytes)) {
        Entries eligible;
        std::vector<std::list<Entry>::iterator> positions;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
          if (it->lease.use_count() == 1 &&
              std::find(victims.begin(), victims.end(), it) == victims.end()) {
            eligible.push_back(EntryView{it->tokens, it->metadata});
            positions.push_back(it);
          }
        }
        const auto index =
            retention_policy_(EntryView{tokens, metadata}, eligible);
        if (!index || *index >= positions.size()) {
          return false;
        }
        victims.push_back(positions[*index]);
        remaining -= positions[*index]->bytes;
      }
      if (bytes > std::numeric_limits<std::size_t>::max() - remaining) {
        return false;
      }
      // Rebuild the small owner index before publishing or evicting anything.
      // No live ownership or index state changes on allocation failure.
      CheckpointIndex index;
      index.insert(tokens, next_entry_id_);
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (std::find(victims.begin(), victims.end(), it) == victims.end()) {
          index.insert(it->tokens, it->id);
        }
      }
      entries_.push_front(Entry{
          tokens,
          std::move(snapshot),
          std::move(metadata),
          next_entry_id_,
          bytes,
          std::make_shared<const int>(0)});
      index_ = std::move(index);
      bytes_ = remaining + bytes;
      ++next_entry_id_;
      for (auto victim : victims) {
        entries_.erase(victim);
      }
      return true;
#if ET_HAS_EXCEPTIONS
    } catch (...) {
      // Optional cache publication, including policy/allocation failure.
      return false;
    }
#endif
  }

  // Clone the longest reusable prefix, breaking ties by recency. Leave the
  // final token for a forward. The returned session survives cache eviction.
  std::optional<PrefixMatch> lookup(const std::vector<Token>& request) {
    return lookup_identity(copy_tokens(request));
  }

  // Refresh recency as inserting this exact identity again would, without a
  // clone.
  bool touch_identity(const PrefixIdentity& tokens) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->tokens.size() == tokens.size() &&
          common_prefix(it->tokens, tokens) == tokens.size()) {
        entries_.splice(entries_.begin(), entries_, it);
        return true;
      }
    }
    return false;
  }

  std::optional<PrefixMatch> lookup_identity(const PrefixIdentity& request) {
    auto result = find_identity(request);
    if (result.match) {
      touch(*result.match);
    }
    return std::move(result.match);
  }

  // Select candidates before cloning, without refreshing recency. Call
  // touch() after adopting the match. The selector must not mutate this cache.
  // Matched lengths are capped at request.size() - 1 and must lie in
  // (longer_than, at_most]: the lower bound is exclusive, the upper inclusive.
  // Candidates arrive in descending length order, with repeated lengths
  // allowed. Use attempts a clone and continues if refused; Skip tries the next
  // candidate without cloning. Stop returns stopped=true, distinct from an
  // exhausted search. Allocation failure
  // ends the search as a miss; other exceptions propagate.
  FindResult find_identity(
      const PrefixIdentity& request,
      std::size_t longer_than = 0,
      std::size_t at_most = std::numeric_limits<std::size_t>::max(),
      const std::function<MatchDecision(std::size_t)>& select = {}) {
    if (request.size() < 2 || entries_.empty()) {
      return {};
    }
#if ET_HAS_EXCEPTIONS
    try {
#endif
      struct Candidate {
        std::list<Entry>::iterator entry;
        std::size_t matched;
        std::size_t rank;
      };
      std::vector<Candidate> candidates;
      candidates.reserve(entries_.size());
      const auto matches = index_.find(request);
      std::size_t rank = 0;
      for (auto it = entries_.begin(); it != entries_.end(); ++it, ++rank) {
        const auto indexed = std::find_if(
            matches.begin(), matches.end(), [&](const auto& match) {
              return match.id == it->id;
            });
        if (indexed == matches.end()) {
          continue;
        }
        const auto matched = std::min(indexed->tokens, request.size() - 1);
        if (matched > longer_than && matched <= at_most) {
          candidates.push_back(Candidate{it, matched, rank});
        }
      }
      std::sort(
          candidates.begin(),
          candidates.end(),
          [](const auto& a, const auto& b) {
            return a.matched != b.matched ? a.matched > b.matched
                                          : a.rank < b.rank;
          });
      for (const auto& candidate : candidates) {
        if (select) {
          const auto decision = select(candidate.matched);
          if (decision == MatchDecision::Stop) {
            return {std::nullopt, true};
          }
          if (decision == MatchDecision::Skip) {
            continue;
          }
        }
        auto session =
            candidate.entry->snapshot
                .clone_async(static_cast<Position>(candidate.matched))
                .get();
        if (!session) {
          continue;
        }
        return {PrefixMatch{
            std::move(*session),
            candidate.matched,
            candidate.entry->id,
            candidate.entry->lease}};
      }
#if ET_HAS_EXCEPTIONS
    } catch (const std::bad_alloc&) {
      return {};
    }
#endif
    return {};
  }

  // Refresh only a match from this cache; eviction invalidates its entry ID.
  void touch(const PrefixMatch& match) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->id == match.cache_entry_id) {
        entries_.splice(entries_.begin(), entries_, it);
        return;
      }
    }
  }

  // Session destruction queues closes. Runner::shutdown() is the completion
  // boundary; a subsequent open/clone is ordered after these closes.
  void clear() {
    ++generation_; // reject late captures from the prior cache epoch
    index_ = CheckpointIndex{};
    entries_.clear();
    bytes_ = 0;
  }

  std::size_t bytes() const {
    return bytes_;
  }

  std::size_t size() const {
    return entries_.size();
  }

 private:
  PrefixIdentity copy_tokens(const std::vector<Token>& tokens) const {
    if (!max_entries_ || tokens.empty()) {
      return {};
    }
#if ET_HAS_EXCEPTIONS
    try {
#endif
      return token_identity(std::make_shared<const std::vector<Token>>(tokens));
#if ET_HAS_EXCEPTIONS
    } catch (const std::bad_alloc&) {
      return {};
    }
#endif
  }

  struct Entry {
    PrefixIdentity tokens;
    Session snapshot;
    CheckpointMetadata metadata;
    std::uint64_t id;
    std::size_t bytes;
    std::shared_ptr<const int> lease;
  };

  const std::size_t max_entries_;
  const std::size_t max_bytes_;
  std::size_t bytes_ = 0;
  std::uint64_t generation_ = 1;
  CheckpointIndex index_;
  RetentionPolicy retention_policy_;
  std::list<Entry> entries_; // most recently used first
  std::uint64_t next_entry_id_ = 1;
};

} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch
