/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Licensed under the BSD-style license in the root LICENSE file.
 */
// Standalone full-model diagnostic. Never link into a serving/performance
// build.
#include <cuda_runtime.h>
#include <executorch/backends/cuda/runtime/resume_observation.h>
#include <executorch/examples/models/muse-glimmer/runtime/cuda_dflash_executor.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/prefix_cache.h>
#include <executorch/runtime/platform/runtime.h>
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace llm = executorch::extension::llm;
namespace b = llm::batching;
namespace cu = executorch::backends::cuda;
namespace cb = cu::batching;
namespace rt = executorch::runtime;
using DFlash = llm::MuseGlimmerCudaDFlashExecutor;
using Tokens = std::vector<b::Token>;
using Json = nlohmann::json;
namespace fs = std::filesystem;
static fs::path output;
static std::string phase;
static int logit_number = 0;

static void record(Json event) {
  std::ofstream file(output / "events.jsonl", std::ios::app);
  file << event.dump() << '\n';
  if (!file)
    throw std::runtime_error("cannot write event");
}
static void require(bool ok, const std::string& name) {
  record({{"check", name}, {"status", ok ? "pass" : "fail"}, {"phase", phase}});
  if (!ok)
    throw std::runtime_error(name);
}
static void binary(const std::string& name, const void* data, size_t size) {
  std::ofstream file(output / name, std::ios::binary);
  if (size)
    file.write(static_cast<const char*>(data), size);
  if (!file)
    throw std::runtime_error("cannot write " + name);
}
static void copy_host(void* to, const void* from, size_t bytes) {
  if (!bytes)
    return;
  auto stream = executorch::extension::cuda::getCallerStream().value_or(
      cudaStreamPerThread);
  if (cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream) !=
          cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    throw std::runtime_error("diagnostic copy failed");
}
struct State {
  Json meta;
  cu::ObservedKV target, draft;
  std::vector<uint8_t> hidden;
};
namespace executorch::extension::llm {
// Uses the existing test-peer friendship; no production executor layout change.
struct CudaDFlashTestPeer {
  static State snapshot(DFlash& executor, b::SessionId sid) {
    // Executor CallOrder records its stream event on return. Fence the current
    // stream before reading its independently owned hidden rows.
    const auto& s = executor.sessions_.at(sid);
    State out;
    auto* kv =
        dynamic_cast<cu::CudaKVCache*>(&executor.target_->cache_control());
    if (!kv)
      throw std::runtime_error("target is not a CUDA KV cache");
    auto target = cu::observe_sequence(*kv, s.target_id);
    auto draft = cu::observe_sequence(*executor.draft_kv_, s.draft_id);
    if (!target || !draft)
      throw std::runtime_error("sequence observation unavailable");
    out.target = std::move(*target);
    out.draft = std::move(*draft);
    out.hidden.resize(s.hidden.rows() * s.hidden.row_bytes());
    copy_host(out.hidden.data(), s.hidden.data(), out.hidden.size());
    out.meta = {{"session", sid}, {"frontier", s.frontier},
      {"target_id", s.target_id}, {"draft_id", s.draft_id},
      {"hidden_rows", s.hidden.rows()}, {"hidden_row_bytes", s.hidden.row_bytes()},
      {"hidden_capacity", s.hidden.capacity()},
      {"hidden_address", reinterpret_cast<uintptr_t>(s.hidden.data())},
      {"poisoned", s.poisoned}, {"pending", s.pending ? Json(*s.pending) : Json()},
      {"sampling", s.sampling ? Json{{"temperature", s.sampling->temperature},
        {"top_p", s.sampling->top_p}, {"top_k", s.sampling->top_k}} : Json()},
      {"seed", s.seed ? Json(*s.seed) : Json()},
      {"block", executor.block_}, {"proposals", executor.proposals_},
      {"max_sessions", executor.max_sessions_}, {"max_context", executor.max_context_}};
    return out;
  }
};
} // namespace executorch::extension::llm
using Peer = llm::CudaDFlashTestPeer;

static Json save_kv(const cu::ObservedKV& kv, const std::string& name) {
  Json meta = {
      {"owner", kv.owner},
      {"column", kv.column},
      {"columns", kv.columns},
      {"max_owners", kv.max_owners},
      {"position", kv.position},
      {"written", kv.written},
      {"capacity", kv.capacity},
      {"max_write", kv.max_write},
      {"invalid", kv.invalid},
      {"poisoned", kv.poisoned},
      {"inflight_width", kv.inflight_width},
      {"mappings", kv.mappings},
      {"pending_owners", kv.pending_owners},
      {"step_owners", kv.step_owners},
      {"layers", Json::array()}};
  for (size_t i = 0; i < kv.layers.size(); ++i) {
    const auto& l = kv.layers[i];
    std::string prefix = name + ".layer" + std::to_string(i);
    binary(prefix + ".k.bin", l.key.data(), l.key.size());
    binary(prefix + ".v.bin", l.value.data(), l.value.size());
    meta["layers"].push_back(
        {{"window", l.window},
         {"storage", l.storage},
         {"heads", l.heads},
         {"head_dim", l.head_dim},
         {"held_rows", l.held_rows},
         {"copied_rows", l.copied_rows},
         {"row_bytes", l.row_bytes},
         {"valid_logical_begin",
          l.window ? std::max(0, kv.position - l.window + 1) : 0},
         {"valid_logical_end", kv.position},
         {"logical_cursor", kv.position},
         {"physical_cursor",
          l.window
              ? kv.position % std::min(kv.capacity, l.window + kv.max_write - 1)
              : kv.position},
         {"key_file", prefix + ".k.bin"},
         {"value_file", prefix + ".v.bin"}});
  }
  return meta;
}
static State
snapshot(DFlash& executor, b::SessionId sid, const std::string& name) {
  State s = Peer::snapshot(executor, sid);
  s.meta["target"] = save_kv(s.target, name + ".target");
  s.meta["draft"] = save_kv(s.draft, name + ".draft");
  binary(name + ".hidden.bin", s.hidden.data(), s.hidden.size());
  std::ofstream(output / (name + ".json")) << s.meta.dump(2) << '\n';
  require(
      s.target.position == s.meta["frontier"] && s.draft.position >= 0 &&
          s.draft.position <= s.target.position &&
          s.meta["hidden_rows"] == s.target.position - s.draft.position &&
          !s.meta["poisoned"].get<bool>(),
      name + ": frontier and hidden backlog");
  return s;
}
static void compare_kv(
    const cu::ObservedKV& source,
    const cu::ObservedKV& branch,
    const std::string& name,
    bool independent,
    bool full_ring = false) {
  require(
      !source.invalid && !branch.invalid && !source.poisoned &&
          !branch.poisoned,
      name + ": valid owners");
  require(
      !independent ||
          (source.owner != branch.owner && source.column != branch.column),
      name + ": independent live owner mappings");
  require(
      branch.position <= source.position && branch.written == source.written &&
          branch.layers.size() == source.layers.size(),
      name + ": retained planner state");
  for (size_t i = 0; i < branch.layers.size(); ++i) {
    const auto& a = source.layers[i];
    const auto& z = branch.layers[i];
    require(
        a.window == z.window && a.storage == z.storage &&
            a.row_bytes == z.row_bytes,
        name + ": geometry " + std::to_string(i));
    bool equal = true;
    if (!z.window || full_ring) {
      equal = a.key.size() >= z.key.size() &&
          a.value.size() >= z.value.size() &&
          std::equal(z.key.begin(), z.key.end(), a.key.begin()) &&
          std::equal(z.value.begin(), z.value.end(), a.value.begin());
    } else {
      // Pool resizing preserves live history, not unwritten allocation tails.
      // A subsequent step reads [position-window+1, position), then its writes.
      // Compare those exact physical bytes; retain the complete raw snapshots.
      const int begin = std::max(0, branch.position - z.window + 1);
      const int ring =
          std::min(branch.capacity, z.window + branch.max_write - 1);
      for (int logical = begin; equal && logical < branch.position; ++logical) {
        const size_t offset = (logical % ring) * z.row_bytes;
        equal = offset + z.row_bytes <= a.key.size() &&
            offset + z.row_bytes <= z.key.size() &&
            std::equal(
                    z.key.begin() + offset,
                    z.key.begin() + offset + z.row_bytes,
                    a.key.begin() + offset) &&
            std::equal(
                    z.value.begin() + offset,
                    z.value.begin() + offset + z.row_bytes,
                    a.value.begin() + offset);
      }
    }
    require(
        equal,
        name + ": exact retained KV and packed scales " + std::to_string(i));
  }
}
static void compare_clone(
    const State& source,
    const State& branch,
    int boundary,
    const std::string& name) {
  require(
      branch.target.position == boundary &&
          branch.draft.position == std::min(source.draft.position, boundary),
      name + ": rewind positions");
  compare_kv(source.target, branch.target, name + " target", true, true);
  compare_kv(source.draft, branch.draft, name + " draft", true, true);
  require(
      source.hidden.size() >= branch.hidden.size() &&
          std::equal(
              branch.hidden.begin(),
              branch.hidden.end(),
              source.hidden.begin()),
      name + ": exact hidden prefix");
  require(
      branch.hidden.empty() ||
          source.meta["hidden_address"] != branch.meta["hidden_address"],
      name + ": independent hidden allocation");
  require(
      branch.meta["pending"].is_null() && branch.meta["sampling"].is_null() &&
          branch.meta["seed"].is_null(),
      name + ": fresh request feedback and sampling");
}
static void observe_logits(
    const cb::RawTargetStep& step,
    const cb::RawTargetOutput& raw,
    const char* method,
    int width) {
  const size_t rows = raw.selected_indices.size();
  if (!rows)
    return;
  if (raw.logits.scalar_type() != executorch::aten::ScalarType::Float)
    throw std::runtime_error("expected real target FP32 logits");
  const int vocab = raw.logits.size(raw.logits.dim() - 1);
  std::vector<float> values(rows * vocab);
  copy_host(
      values.data(),
      raw.logits.const_data_ptr(),
      values.size() * sizeof(float));
  const std::string file =
      phase + ".logits" + std::to_string(logit_number++) + ".f32";
  binary(file, values.data(), values.size() * sizeof(float));
  Json event = {
      {"phase", phase},
      {"event", "target_logits"},
      {"file", file},
      {"method", method},
      {"width", width},
      {"offset", raw.offset},
      {"length", raw.length},
      {"rows", rows},
      {"vocab", vocab},
      {"selected", raw.selected_indices},
      {"input_positions", step.positions},
      {"input_tokens", step.tokens},
      {"owners", step.seq_ids},
      {"row_summary", Json::array()}};
  for (size_t r = 0; r < rows; ++r) {
    const float* row = values.data() + r * vocab;
    std::vector<int> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(
        ids.begin(), ids.begin() + 5, ids.end(), [&](int a, int z) {
          return row[a] > row[z] || (row[a] == row[z] && a < z);
        });
    Json top = Json::array();
    for (int k = 0; k < 5; ++k)
      top.push_back({ids[k], row[ids[k]]});
    Json ranks;
    for (int id : {43, 26})
      ranks[std::to_string(id)] = {
          {"value", row[id]},
          {"strict_rank",
           1 +
               std::count_if(
                   row, row + vocab, [&](float v) { return v > row[id]; })},
          {"winner_margin", row[ids[0]] - row[id]}};
    const auto selected = step.logit_indices[raw.selected_indices[r]];
    event["row_summary"].push_back(
        {{"position", step.positions[selected]},
         {"top5", top},
         {"top2_margin", row[ids[0]] - row[ids[1]]},
         {"historical_alternatives", ranks}});
  }
  record(event);
}
static Tokens execute(
    DFlash& executor,
    b::SessionId sid,
    int pos,
    Tokens tokens,
    bool predict) {
  b::BatchOutput out;
  auto payload = std::make_shared<const Tokens>(std::move(tokens));
  require(
      executor.execute(
          {{{sid, predict, 0, payload->size(), payload, pos}}}, out),
      phase + ": execute");
  Tokens result;
  if (predict) {
    require(
        out.outputs.size() == 1 && out.outputs[0].has_value(),
        phase + ": output");
    result = out.outputs[0]->tokens;
  }
  record(
      {{"event", "generated_ids"},
       {"phase", phase},
       {"position", pos},
       {"tokens", result}});
  return result;
}
static b::SessionId clone(DFlash& executor, b::SessionId sid, int boundary) {
  auto result = executor.clone(sid, boundary);
  require(result.has_value(), "native clone at " + std::to_string(boundary));
  return *result;
}

// Route the real Runner/PrefixCache through the production executor, observing
// only on its owning thread. No alternate model or sampler implementation.
class ObservedExecutor final : public b::Executor {
 public:
  explicit ObservedExecutor(DFlash& executor, bool observe_eviction = false)
      : executor_(executor), observe_eviction_(observe_eviction) {}
  size_t preferred_batch_tokens() const override {
    return executor_.preferred_batch_tokens();
  }
  bool initialize() override {
    cb::resume_target_observer = observe_logits;
    return executor_.initialize();
  }
  b::IdleMaintenanceResult on_idle() override {
    return executor_.on_idle();
  }
  std::optional<b::SessionId> open_session() override {
    return executor_.open_session();
  }
  void close_session(b::SessionId sid) override {
    if (observe_eviction_ && first_checkpoint_ == sid && adopted_) {
      auto before = snapshot(executor_, *adopted_, "eviction-active-before");
      executor_.close_session(sid);
      auto after = snapshot(executor_, *adopted_, "eviction-active-after");
      compare_kv(
          before.target,
          after.target,
          "evicted source target survival",
          false,
          true);
      compare_kv(
          before.draft,
          after.draft,
          "evicted source draft survival",
          false,
          true);
      require(before.hidden == after.hidden, "evicted source hidden survival");
      // Payload filenames and the cache-wide owner inventory are observation
      // metadata, not this session's state. KV bytes were checked above.
      auto before_state = before.meta;
      auto after_state = after.meta;
      before_state.erase("target");
      before_state.erase("draft");
      after_state.erase("target");
      after_state.erase("draft");
      require(
          before_state == after_state,
          "evicted source executor state survival");
      for (const auto& pair :
           {std::pair{&before.target, &after.target},
            std::pair{&before.draft, &after.draft}}) {
        require(
            pair.first->mappings.size() == pair.second->mappings.size() + 1 &&
                std::includes(
                    pair.first->mappings.begin(),
                    pair.first->mappings.end(),
                    pair.second->mappings.begin(),
                    pair.second->mappings.end()),
            "retirement removes exactly one owner without remapping survivors");
      }
      ++eviction_checks_;
      first_checkpoint_.reset();
    } else {
      executor_.close_session(sid);
    }
  }
  size_t eviction_checks() const {
    return eviction_checks_;
  }
  std::optional<size_t> checkpoint_bytes(b::SessionId sid) const override {
    return executor_.checkpoint_bytes(sid);
  }
  void set_sampling(
      b::SessionId sid,
      const b::SamplingParams& params,
      std::optional<uint64_t> seed) override {
    executor_.set_sampling(sid, params, seed);
  }
  bool accepts(const b::PreparedInput& input) const override {
    return executor_.accepts(input);
  }
  std::optional<b::SessionId> clone(b::SessionId sid, b::Position upto)
      override {
    const auto clone_index = clones_++;
    const std::string name = "runner-clone-" + std::to_string(clone_index);
    auto before = snapshot(executor_, sid, name + "-source-before");
    if (observe_eviction_ && clone_index == 0) {
      require(
          before.meta["max_sessions"] == 4 && before.target.max_owners >= 4 &&
              before.draft.max_owners >= 4,
          "capacity2 target and draft owner admission");
    }
    auto result = executor_.clone(sid, upto);
    record(
        {{"event", "runner_clone"},
         {"source", sid},
         {"upto", upto},
         {"created", result ? Json(*result) : Json()},
         {"phase", phase}});
    if (result) {
      if (observe_eviction_ && clone_index == 0)
        first_checkpoint_ = *result;
      if (observe_eviction_ && clone_index == 2)
        adopted_ = *result;
      auto after = snapshot(executor_, sid, name + "-source-after");
      auto branch = snapshot(executor_, *result, name + "-branch");
      if (observe_eviction_ && clone_index == 3) {
        require(
            branch.target.mappings.size() == 4 &&
                branch.draft.mappings.size() == 4,
            "capacity2 four independent target and draft owners resident");
      }
      compare_clone(after, branch, upto, name);
      compare_kv(before.target, after.target, name + " source target", false);
      compare_kv(before.draft, after.draft, name + " source draft", false);
      require(
          before.hidden == after.hidden, name + ": source hidden preserved");
    }
    return result;
  }
  bool execute(const b::BatchInput& batch, b::BatchOutput& out) override {
    const bool ok = executor_.execute(batch, out);
    Json event = {
        {"event", "runner_execute"},
        {"phase", phase},
        {"ok", ok},
        {"inputs", Json::array()},
        {"outputs", Json::array()}};
    for (const auto& input : batch.inputs)
      event["inputs"].push_back(
          {{"sid", input.sid},
           {"start", input.position + input.offset},
           {"size", input.size},
           {"produce_output", input.produce_output}});
    for (const auto& item : out.outputs)
      if (item)
        event["outputs"].push_back(
            {{"sid", item->sid}, {"tokens", item->tokens}});
    record(event);
    if (ok) {
      for (const auto& input : batch.inputs) {
        if (input.position + input.offset == 276) {
          snapshot(executor_, input.sid, phase + "-after-suffix");
        }
      }
    }
    return ok;
  }

 private:
  DFlash& executor_;
  size_t clones_ = 0;
  bool observe_eviction_ = false;
  std::optional<b::SessionId> first_checkpoint_, adopted_;
  size_t eviction_checks_ = 0;
};

static void runner_checks(
    DFlash& executor,
    const Tokens& prompt,
    tokenizers::HFTokenizer& tokenizer,
    const Json& input) {
  ObservedExecutor observed(executor);
  const size_t width = executor.preferred_batch_tokens();
  b::Runner runner(
      observed,
      b::DecodeFirstScheduler::create(
          std::max<size_t>(width, 2), 1, std::max<size_t>(width, 2) - 1));
  b::PrefixCache cache(1, {}, 17179869184ULL);
  auto open = [&]() {
    auto session = runner.open_session_async().get();
    require(session.has_value(), "Runner real owner admission");
    return std::move(*session);
  };
  b::GenConfig config;
  config.max_new_tokens = 256;
  config.seed = 7;
  config.sampling = {0, 1, 0};
  config.stop_tokens = {200001};
  for (const auto& stop : input["request"]["stop"]) {
    auto ids = tokenizer.encode(stop.get<std::string>(), 0, 0);
    require(
        ids.ok() && ids->size() == 1,
        "original stop is a single special token");
    config.stop_tokens.push_back(ids->front());
  }
  auto generate = [&](b::Session& session,
                      const Tokens& delta,
                      b::GenConfig cfg,
                      b::PrefixCache::PromptCapture* capture = nullptr) {
    Tokens tokens;
    auto callback = [&](const b::GenerationUpdate& update) {
      tokens.insert(tokens.end(), update.tokens.begin(), update.tokens.end());
      record(
          {{"event", "runner_delivered_ids"},
           {"phase", phase},
           {"tokens", update.tokens},
           {"finish",
            update.finish_reason ? Json(static_cast<int>(*update.finish_reason))
                                 : Json()},
           {"error", update.error_message}});
    };
    b::GenerationCallback wrapped = callback;
    if (capture)
      wrapped = capture->wrap(callback);
    auto handle = session.generate_async(delta, cfg, std::move(wrapped));
    handle.wait();
    require(
        handle.finish_reason() != b::FinishReason::Failed,
        phase + ": Runner generation succeeded");
    Json summary = {
        {"phase", phase},
        {"tokens", tokens},
        {"count_including_stop", tokens.size()},
        {"finish", static_cast<int>(*handle.finish_reason())},
        {"committed_position", session.position()},
        {"max_new_tokens", cfg.max_new_tokens},
        {"seed", *cfg.seed},
        {"temperature", cfg.sampling.temperature}};
    if (!tokens.empty() &&
        std::find(
            cfg.stop_tokens.begin(), cfg.stop_tokens.end(), tokens.back()) !=
            cfg.stop_tokens.end()) {
      summary["matched_stop_id"] = tokens.back();
      tokens.pop_back();
    }
    summary["ids_excluding_terminal_stop"] = tokens;
    summary["count_excluding_terminal_stop"] = tokens.size();
    std::ofstream(output / (phase + "-generation.json"))
        << summary.dump(2) << '\n';
    return tokens;
  };
  phase = "runner-cold";
  auto cold = open();
  auto capture = cache.capture_prompt(cold, prompt);
  auto cold_ids = generate(cold, prompt, config, &capture);
  require(capture.collect(), "real prompt277 checkpoint published");
  require(
      cache.size() == 1 && cache.bytes() > 0 && cache.bytes() <= 17179869184ULL,
      "real one-entry positive byte budget");
  cold = {};
  phase = "runner-hot";
  auto match = cache.lookup(prompt);
  require(match && match->matched_tokens == 276, "real exact-hit restore276");
  auto hot_ids = generate(
      match->session, Tokens(prompt.begin() + 276, prompt.end()), config);
  record(
      {{"event", "cold_hot_observation"},
       {"cold", cold_ids},
       {"hot", hot_ids},
       {"equal", cold_ids == hot_ids},
       {"classification", "descriptive; no full-model floating tolerance"}});
  match.reset();

  // Explicit diagnostic fixed-token replay: the historical common 33 IDs are
  // inputs, never replacement samples or changes to the serving/AA protocol.
  Tokens history = input["history"].get<Tokens>();
  require(history.size() == 33, "historical common prefix length33");
  Tokens extended = prompt;
  extended.insert(extended.end(), history.begin(), history.end());
  auto one = config;
  one.max_new_tokens = 1;
  phase = "fixed-history-cold310";
  auto reference = open();
  generate(reference, extended, one);
  reference = {};
  phase = "fixed-history-replay34";
  auto fixed = cache.lookup(prompt);
  require(
      fixed && fixed->matched_tokens == 276,
      "fixed replay uses valid restore276");
  Tokens suffix{prompt.back()};
  suffix.insert(suffix.end(), history.begin(), history.end());
  generate(fixed->session, suffix, one);
  record(
      {{"event", "fixed_history_contract"},
       {"logical_history", extended},
       {"comparison_position", 309},
       {"next_generated_index", 33},
       {"tolerance_applied", nullptr}});

  phase = "namespace";
  auto identity = b::token_identity(std::make_shared<const Tokens>(prompt));
  identity.namespace_id = 7;
  auto namespaced = cache.capture_identity(fixed->session, identity);
  require(namespaced.capture_at(277), "namespace capture queued");
  require(
      !namespaced.collect(), "live source lease prevents one-entry eviction");
  fixed->lease.reset();
  auto unpinned = cache.capture_identity(fixed->session, identity);
  require(unpinned.capture_at(277), "unpinned namespace capture queued");
  require(
      unpinned.collect(),
      "namespace checkpoint published after adoption lease release");
  fixed.reset();
  require(!cache.lookup(prompt), "different trusted namespace cannot reuse");
  auto same = cache.lookup_identity(identity);
  require(
      same && same->matched_tokens == 276, "same trusted namespace reuses276");
  auto four = config;
  four.max_new_tokens = 4;
  generate(same->session, {prompt.back()}, four);
  same.reset();

  phase = "publication-recovery";
  auto publisher = open();
  generate(publisher, prompt, one);
  identity.namespace_id = 9;
  auto refused = cache.capture_identity(publisher, identity);
  require(refused.capture_at(277), "late publication capture admitted");
  require(
      !refused.collect([] { return false; }),
      "late publication veto discards native checkpoint");
  auto retry = cache.capture_identity(publisher, identity);
  require(
      retry.capture_at(277) && retry.collect(),
      "publication recovery succeeds");
  publisher = {};

  phase = "cancellation";
  auto cancelled = cache.lookup_identity(identity);
  require(cancelled.has_value(), "cancellation branch adopted");
  auto cancelled_capture = cache.capture_identity(cancelled->session, identity);
  std::promise<void> first;
  auto first_ready = first.get_future();
  std::atomic<bool> signalled{false};
  auto callback =
      cancelled_capture.wrap([&](const b::GenerationUpdate& update) {
        record(
            {{"event", "cancellation_delivered"},
             {"tokens", update.tokens},
             {"finish",
              update.finish_reason
                  ? Json(static_cast<int>(*update.finish_reason))
                  : Json()}});
        if (!signalled.exchange(true))
          first.set_value();
      });
  auto handle = cancelled->session.generate_async(
      Tokens{prompt.back()}, config, std::move(callback));
  first_ready.wait();
  handle.cancel();
  handle.wait();
  require(
      handle.finish_reason() == b::FinishReason::Cancelled,
      "real generation cancels after first delivery");
  require(
      !cancelled_capture.collect([] { return false; }),
      "cancelled producer cannot publish late capture");
  cancelled.reset();
  phase = "useful-after-cancel";
  auto recovered = cache.lookup_identity(identity);
  require(
      recovered && recovered->matched_tokens == 276,
      "checkpoint survives producer cancellation");
  generate(recovered->session, {prompt.back()}, four);
  recovered.reset();
  runner.shutdown();
  record(
      {{"event", "runner_checks_complete"},
       {"cache_entries", 1},
       {"max_bytes", 17179869184ULL},
       {"multiple_retained_eviction", "untested in one-entry recipe"}});
}

// Separately bound capacity-two variant: four resident owners in each native
// cache, one active generation. It never changes the primary one-entry recipe.
static void capacity_two_checks(DFlash& executor, const Tokens& prompt) {
  phase = "capacity2-publish";
  ObservedExecutor observed(executor, true);
  const size_t width = std::max<size_t>(executor.preferred_batch_tokens(), 2);
  b::Runner runner(
      observed, b::DecodeFirstScheduler::create(width, 1, width - 1));
  b::PrefixCache cache(2, {}, 17179869184ULL);
  b::GenConfig config;
  config.max_new_tokens = 1;
  config.seed = 7;
  auto identity = b::token_identity(std::make_shared<const Tokens>(prompt));
  for (uint64_t ns : {17, 18}) {
    identity.namespace_id = ns;
    auto producer = runner.open_session_async().get();
    require(producer.has_value(), "capacity2 producer admitted");
    auto capture = cache.capture_identity(*producer, identity);
    auto handle = producer->generate_async(prompt, config, capture.wrap());
    handle.wait();
    require(
        handle.finish_reason() == b::FinishReason::NewTokenLimit,
        "capacity2 producer completes");
    require(capture.collect(), "capacity2 independent checkpoint published");
  }
  require(
      cache.size() == 2 && cache.bytes() > 0 && cache.bytes() <= 17179869184ULL,
      "two retained checkpoints within positive16GiB");
  identity.namespace_id = 17;
  auto adopted = cache.lookup_identity(identity);
  require(
      adopted && adopted->matched_tokens == 276,
      "capacity2 active branch adopted");
  adopted->lease.reset();
  identity.namespace_id = 18;
  require(
      cache.touch_identity(identity),
      "second entry newer than eviction source");
  Tokens extended = prompt;
  extended.push_back(prompt.back());
  auto query = b::token_identity(std::make_shared<const Tokens>(extended));
  query.namespace_id = 18;
  auto replacement = cache.lookup_identity(query);
  require(
      replacement && replacement->matched_tokens == 277,
      "fourth owner admitted at checkpoint277");
  phase = "capacity2-retire";
  identity.namespace_id = 19;
  require(
      cache.insert_identity(identity, std::move(replacement->session)),
      "third checkpoint evicts unleased oldest source");
  replacement.reset();
  identity.namespace_id = 17;
  require(!cache.lookup_identity(identity), "retired source no longer indexed");
  require(cache.size() == 2, "two retained entries remain after retirement");
  config.max_new_tokens = 4;
  Tokens delivered;
  auto handle = adopted->session.generate_async(
      Tokens{prompt.back()}, config, [&](const b::GenerationUpdate& update) {
        delivered.insert(
            delivered.end(), update.tokens.begin(), update.tokens.end());
      });
  handle.wait();
  require(
      handle.finish_reason() == b::FinishReason::NewTokenLimit &&
          delivered.size() == 4,
      "adopted active branch executes after checkpoint-source eviction");
  record({{"event", "eviction_survivor_ids"}, {"tokens", delivered}});
  adopted.reset();
  runner.shutdown();
  require(
      observed.eviction_checks() == 1,
      "source retirement observed exactly once");
  record(
      {{"event", "capacity2_complete"},
       {"status", "pass"},
       {"primary_recipe", false},
       {"entries", 2},
       {"max_sessions", 4},
       {"concurrency", 1},
       {"max_bytes", 17179869184ULL}});
}

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: fixture EXPORT TOKENIZER INPUT_JSON OUTPUT\n";
    return 2;
  }
  output = argv[4];
  fs::create_directories(output);
  try {
    Json input;
    std::ifstream(argv[3]) >> input;
    require(
        !std::getenv("ET_MUSE_DFLASH_NEAR_TIE_GAP"), "no near-tie override");
    rt::runtime_init();
    tokenizers::HFTokenizer tokenizer;
    require(
        tokenizer.load(argv[2]) == tokenizers::Error::Ok,
        "load pinned tokenizer");
    auto encoded = tokenizer.encode(input["prompt"].get<std::string>(), 0, 0);
    require(encoded.ok(), "encode historical prompt");
    Tokens prompt(encoded->begin(), encoded->end());
    if (prompt.empty() || prompt.front() != 200000)
      prompt.insert(prompt.begin(), 200000);
    require(prompt.size() == 277, "original prompt is 277 tokens");
    std::ofstream(output / "prompt-ids.json") << Json(prompt).dump() << '\n';
    llm::MuseGlimmerBackendConfig cfg;
    cfg.backend = "cuda";
    cfg.model_path = std::string(argv[1]) + "/model.pte";
    cfg.data_path = std::string(argv[1]) + "/aoti_cuda_blob.ptd";
    cfg.pos_embed_path = std::string(argv[1]) + "/pos_embed.bin";
    cfg.max_sessions = input.value("capacity_two_variant", false) ? 4 : 3;
    cfg.max_session_tokens = 65536;
    cfg.use_dflash = true;
    cfg.dflash_n_draft = 15;
    auto backend = DFlash::create(cfg);
    require(backend.ok(), "production NVFP4 DFlash2 factory");
    auto& executor = dynamic_cast<DFlash&>(*backend->executor);
    require(executor.initialize(), "compiled full-model executor initialize");
    cb::resume_target_observer = observe_logits;
    if (input.value("capacity_two_variant", false)) {
      capacity_two_checks(executor, prompt);
      return 0;
    }
    auto opened = executor.open_session();
    require(opened.has_value(), "source admitted");
    const auto source = *opened;
    phase = "prefill277";
    execute(executor, source, 0, prompt, false);
    const auto before = snapshot(executor, source, "source277");
    require(
        before.meta["block"] == 16 && before.meta["proposals"] == 15 &&
            before.meta["max_context"] == 65536,
        "pinned executor limits");
    auto captured = clone(executor, source, 277);
    auto after = snapshot(executor, source, "source277-after-capture");
    const auto capture = snapshot(executor, captured, "capture277");
    compare_clone(after, capture, 277, "capture277");
    compare_kv(before.target, after.target, "source target unchanged", false);
    compare_kv(before.draft, after.draft, "source draft unchanged", false);
    require(before.hidden == after.hidden, "source hidden unchanged");
    auto charge = executor.checkpoint_bytes(captured);
    require(
        charge && *charge > 0 && *charge <= 17179869184ULL,
        "positive 16GiB checkpoint payload admission");
    record(
        {{"event", "checkpoint_payload_bytes"},
         {"bytes", *charge},
         {"budget", 17179869184ULL},
         {"entries", 1}});
    executor.close_session(source);
    auto a = clone(executor, captured, 276);
    auto source_a = snapshot(executor, captured, "capture277-after-clone-a");
    auto sa = snapshot(executor, a, "restore276-a");
    compare_clone(source_a, sa, 276, "restore276-a");
    auto z = clone(executor, captured, 276);
    auto source_b = snapshot(executor, captured, "capture277-after-clone-b");
    auto sz = snapshot(executor, z, "restore276-b");
    compare_clone(source_b, sz, 276, "restore276-b");
    auto before_retirement =
        snapshot(executor, a, "active-before-source-retirement");
    compare_kv(
        sa.target,
        before_retirement.target,
        "pool resize target history",
        false);
    compare_kv(
        sa.draft, before_retirement.draft, "pool resize draft history", false);
    executor.close_session(captured);
    auto retired = snapshot(executor, a, "active-after-source-retirement");
    compare_kv(
        before_retirement.target,
        retired.target,
        "retirement target survival",
        false,
        true);
    compare_kv(
        before_retirement.draft,
        retired.draft,
        "retirement draft survival",
        false,
        true);
    require(sa.hidden == retired.hidden, "retirement hidden survival");
    executor.set_sampling(a, {}, 7);
    executor.set_sampling(z, {}, 7);
    phase = "samepath-a-0";
    auto ta = execute(executor, a, 276, {prompt.back()}, true);
    phase = "samepath-b-0";
    auto tz = execute(executor, z, 276, {prompt.back()}, true);
    require(ta == tz, "same-path generated IDs at first suffix");
    Tokens all_a = ta, all_z = tz;
    for (int cycle = 1; all_a.size() < 34 && cycle <= 34; ++cycle) {
      auto state_a = Peer::snapshot(executor, a);
      auto state_z = Peer::snapshot(executor, z);
      require(
          state_a.target.position == state_z.target.position,
          "same-path continuation boundary");
      phase = "samepath-a-" + std::to_string(cycle);
      ta = execute(executor, a, state_a.target.position, {ta.back()}, true);
      phase = "samepath-b-" + std::to_string(cycle);
      tz = execute(executor, z, state_z.target.position, {tz.back()}, true);
      all_a.insert(all_a.end(), ta.begin(), ta.end());
      all_z.insert(all_z.end(), tz.begin(), tz.end());
      require(
          ta == tz, "same-path generated IDs cycle " + std::to_string(cycle));
    }
    std::ofstream(output / "same-path-generated.json")
        << Json{{"a", all_a}, {"b", all_z}}.dump(2) << '\n';
    phase = "pending-reset";
    auto producer = snapshot(executor, a, "pending-producer");
    require(
        !producer.meta["pending"].is_null(),
        "producer sampled feedback exists");
    executor.close_session(z);
    auto fresh = clone(executor, a, producer.target.position);
    auto fresh_state = snapshot(executor, fresh, "fresh-clone");
    compare_clone(
        producer, fresh_state, producer.target.position, "pending reset clone");
    executor.set_sampling(fresh, {}, 99);
    auto stats = executor.stats();
    execute(
        executor,
        fresh,
        producer.target.position,
        {producer.meta["pending"].get<b::Token>()},
        true);
    require(
        executor.stats().pending_decode_batches == stats.pending_decode_batches,
        "coincident suffix does not inherit pending-decode path");
    snapshot(executor, fresh, "fresh-request-after-suffix");
    executor.close_session(fresh);
    executor.close_session(a);
    cb::resume_target_observer = nullptr;
    runner_checks(executor, prompt, tokenizer, input);
    record(
        {{"event", "fixture_complete"},
         {"status", "pass"},
         {"performance_claim", false},
         {"untested",
          {"multiple retained branch eviction",
           "cold versus replay arithmetic tolerance"}}});
    return 0;
  } catch (const std::exception& error) {
    record(
        {{"event", "fixture_failure"},
         {"error", error.what()},
         {"phase", phase}});
    std::cerr << error.what() << '\n';
    return 1;
  }
}
