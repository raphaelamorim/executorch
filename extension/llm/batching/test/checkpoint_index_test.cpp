/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/extension/llm/batching/checkpoint_index.h>
#include <gtest/gtest.h>
#include <map>
#include <random>

using namespace executorch::extension::llm::batching;

namespace {
PrefixIdentity key(std::vector<Token> tokens, std::uint64_t ns = 0) {
  auto result = token_identity(
      std::make_shared<const std::vector<Token>>(std::move(tokens)));
  result.namespace_id = ns;
  return result;
}
std::map<std::uint64_t, std::size_t> matches(
    const CheckpointIndex& index,
    const PrefixIdentity& query) {
  std::map<std::uint64_t, std::size_t> result;
  for (const auto& match : index.find(query)) {
    EXPECT_TRUE(result.emplace(match.id, match.tokens).second);
  }
  return result;
}
} // namespace

TEST(CheckpointIndex, SplitsAreNotCheckpointsAndKeepAncestorAlternatives) {
  CheckpointIndex index;
  index.insert(key({1, 2, 3, 4}), 1);
  index.insert(key({1, 2, 7}), 2);
  EXPECT_EQ(
      matches(index, key({1, 2, 9})),
      (std::map<std::uint64_t, std::size_t>{{1, 2}, {2, 2}}));
  index.insert(key({1, 2}), 3);
  index.insert(key({1, 2, 3, 4, 5}), 4);
  EXPECT_EQ(
      matches(index, key({1, 2, 3, 4, 8})),
      (std::map<std::uint64_t, std::size_t>{{1, 4}, {2, 2}, {3, 2}, {4, 4}}));
  EXPECT_TRUE(matches(index, key({9})).empty());
  EXPECT_TRUE(matches(index, key({1, 2, 3}, 42)).empty());
  index.insert(key({1, 2, 3}, 42), 5);
  EXPECT_EQ(
      matches(index, key({1, 2, 3}, 42)),
      (std::map<std::uint64_t, std::size_t>{{5, 3}}));
}

TEST(CheckpointIndex, SeededBranchedHistoriesMatchIndependentLinearOracle) {
  std::mt19937 random(17);
  CheckpointIndex index;
  std::map<std::vector<Token>, std::uint64_t> ids;
  for (std::uint64_t id = 1; id <= 300; ++id) {
    std::vector<Token> tokens;
    const auto length = 1 + random() % 25;
    for (std::size_t i = 0; i < length; ++i) {
      tokens.push_back(random() % 4);
    }
    ids[tokens] = id;
    index.insert(key(tokens), id);
    for (int query_id = 0; query_id < 3; ++query_id) {
      std::vector<Token> query;
      const auto n = 1 + random() % 30;
      for (std::size_t i = 0; i < n; ++i) {
        query.push_back(random() % 4);
      }
      std::map<std::uint64_t, std::size_t> expected;
      for (const auto& [stored, stored_id] : ids) {
        std::size_t prefix = 0;
        while (prefix < stored.size() && prefix < query.size() &&
               stored[prefix] == query[prefix]) {
          ++prefix;
        }
        if (prefix)
          expected[stored_id] = prefix;
      }
      EXPECT_EQ(matches(index, key(query)), expected);
    }
  }
}
