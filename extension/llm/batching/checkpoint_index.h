/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <executorch/extension/llm/batching/types.h>

namespace executorch::extension::llm::batching {

// Compressed radix index of immutable checkpoint identities. A split is only
// an index boundary, never a new execution checkpoint. The caller must ask the
// owning executor whether a returned partial match is actually restorable.
// Original implementation; no SGLang source or tests are incorporated.
class CheckpointIndex {
 public:
  struct Match {
    std::uint64_t id;
    std::size_t tokens;
  };

  void insert(const PrefixIdentity& key, std::uint64_t id) {
    if (key.size()) {
      insert_at(roots_, key, key.size(), id, 0);
    }
  }

  std::vector<Match> find(const PrefixIdentity& key) const {
    std::vector<Match> matches;
    find_at(roots_, key, 0, matches);
    return matches;
  }

 private:
  struct Node {
    PrefixIdentity key; // backing shared; edge is [parent.depth, depth)
    std::size_t depth;
    std::uint64_t id; // zero denotes a split without a checkpoint
    std::vector<std::unique_ptr<Node>> children;
  };
  using Children = std::vector<std::unique_ptr<Node>>;

  static void insert_at(
      Children& children,
      const PrefixIdentity& key,
      std::size_t depth,
      std::uint64_t id,
      std::size_t parent) {
    for (auto& child : children) {
      const auto shared =
          std::min({common_prefix(child->key, key), child->depth, depth});
      if (shared <= parent) {
        continue;
      }
      if (shared < child->depth) {
        // Allocate the whole split before transferring ownership. Exceptions
        // leave this tree unchanged; callers also build publication trees off
        // to the side so failure never detaches a live checkpoint.
        auto split = std::make_unique<Node>(Node{key, shared, 0, {}});
        split->children.reserve(2);
        if (shared == depth) {
          split->id = id;
        } else {
          split->children.push_back(
              std::make_unique<Node>(Node{key, depth, id, {}}));
        }
        split->children.push_back(std::move(child));
        child = std::move(split);
      } else if (depth == child->depth) {
        child->id = id;
      } else {
        insert_at(child->children, key, depth, id, child->depth);
      }
      return;
    }
    children.push_back(std::make_unique<Node>(Node{key, depth, id, {}}));
  }

  static void
  collect(const Node& node, std::size_t matched, std::vector<Match>& out) {
    if (node.id) {
      out.push_back({node.id, matched});
    }
    for (const auto& child : node.children) {
      collect(*child, matched, out);
    }
  }

  static void find_at(
      const Children& children,
      const PrefixIdentity& key,
      std::size_t parent,
      std::vector<Match>& out) {
    for (const auto& child : children) {
      const auto shared =
          std::min(common_prefix(child->key, key), child->depth);
      if (shared <= parent) {
        if (parent) {
          collect(*child, parent, out);
        }
        continue;
      }
      if (shared < child->depth || shared == key.size()) {
        collect(*child, shared, out);
      } else {
        if (child->id) {
          out.push_back({child->id, shared});
        }
        find_at(child->children, key, child->depth, out);
      }
    }
  }
  Children roots_;
};

} // namespace executorch::extension::llm::batching
