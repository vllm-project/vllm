// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "wire.h"
#include "socket.h"
#include <memory>
#include <thread>
#include <vector>

namespace vllm::peer_l1 {
class CleanupQueue;
// Allocated by a caller, published once by a GPU callback/caller, then owned by
// the native sender. No caller may access a node after enqueue transfers it.
struct Cleanup {
  CleanupQueue* queue;
  std::string endpoint;
  Request request;
  Cleanup* next = nullptr;
  Cleanup* batch_next = nullptr;
  Clock::time_point retry{};
  int delay_ms = 1;
  Clock::time_point expires = kNoDeadline;
};

// Native sender owns retries/deletion; concurrent callbacks publish
// preallocated nodes through the lock-free head_. Join only after callbacks can
// no longer run.
class CleanupQueue {
  static constexpr int kMaxBackoffMs = 1000;

 public:
  explicit CleanupQueue(int timeout_ms);
  ~CleanupQueue();
  void enqueue(Cleanup* node) noexcept;
  uint64_t drain();
  uint64_t pending() const { return pending_.load(); }
  void check_error() const { error_.check(); }

 private:
  int drain_timeout() const;
  void run() noexcept;
  ThreadError error_;
  std::vector<std::unique_ptr<Cleanup>> pending_nodes_;
  int timeout_ms_, wake_;
  std::atomic<bool> stop_{false};
  std::atomic<Clock::time_point> drain_deadline_{kNoDeadline};
  std::atomic<Cleanup*> head_{nullptr};
  std::atomic<uint64_t> pending_{0};
  std::thread thread_;
};
static_assert(std::atomic<Cleanup*>::is_always_lock_free);
// CUDA/HIP host callback. Nodes are allocated before the callback runs.
void enqueue_cleanup_batch(void* context) noexcept;
}  // namespace vllm::peer_l1
