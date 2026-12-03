// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "wire.h"
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace vllm::peer_l1 {
// Stateless hasher; safe on any thread without locking.
struct KeyHash {
  size_t operator()(const Key& key) const { return key[0]; }
};
inline uint64_t mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
// Stateless hasher for replica keys; safe on any thread without locking.
struct ShortHash {
  size_t operator()(uint64_t key) const { return mix(key); }
};

template <class K, class V, class H>
// No internal locking; callers hold the owner mutex or replica shard lock.
class FlatMap {
  using Slot = std::optional<std::pair<K, V>>;
  std::vector<Slot> slots_;
  size_t size_ = 0;
  size_t rebuilds_ = 0;

  static size_t capacity(size_t live_keys) {
    size_t result = 16;
    while (live_keys > result / 2) {
      if (result > std::numeric_limits<size_t>::max() / 2)
        throw std::length_error("Peer L1 directory capacity overflow");
      result *= 2;
    }
    return result;
  }
  size_t home(const K& key) const {
    return mix(H{}(key)) & (slots_.size() - 1);
  }
  size_t position(const K& key) const {
    auto mask = slots_.size() - 1;
    auto pos = home(key);
    while (slots_[pos] && slots_[pos]->first != key) pos = (pos + 1) & mask;
    return pos;
  }
  void grow() {
    std::vector<Slot> old(capacity(size_ + 1));
    slots_.swap(old);
    for (auto& slot : old)
      if (slot) slots_[position(slot->first)] = std::move(slot);
    ++rebuilds_;
  }

 public:
  explicit FlatMap(size_t live_keys = 0) : slots_(capacity(live_keys)) {}
  size_t rebuilds() const { return rebuilds_; }
  V* find(const K& key) {
    auto& slot = slots_[position(key)];
    return slot ? &slot->second : nullptr;
  }
  bool insert(const K& key, V value) {
    auto pos = position(key);
    if (slots_[pos]) return false;
    if (size_ == slots_.size() / 2) {
      grow();
      pos = position(key);
    }
    slots_[pos].emplace(key, std::move(value));
    ++size_;
    return true;
  }
  bool erase(const K& key) {
    auto hole = position(key);
    if (!slots_[hole]) return false;
    auto mask = slots_.size() - 1;
    for (auto next = (hole + 1) & mask; slots_[next];
         next = (next + 1) & mask) {
      auto start = home(slots_[next]->first);
      // Move only entries that would have probed across the hole.
      if (((hole - start) & mask) < ((next - start) & mask)) {
        slots_[hole] = std::move(slots_[next]);
        hole = next;
      }
    }
    slots_[hole].reset();
    --size_;
    return true;
  }
  template <class F>
  void each(F fn) const {
    for (const auto& slot : slots_)
      if (slot) fn(slot->first, slot->second);
  }
  void clear() { *this = FlatMap{}; }
};

// Scheduler and RPC threads access row state under Owner::mutex_.
struct Row {
  uint64_t pins = 0;
  bool absorbed = false, withheld = false, window = false, dirty = false;
  bool budgeted = false, budget_pending = false, served = false;
  std::vector<Key> aliases;
};
}  // namespace vllm::peer_l1
