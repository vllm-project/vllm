// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "rpc.h"
#include <sys/eventfd.h>
#include "wire.h"
#include "socket.h"
#include <memory>
#include <thread>
#include <vector>

namespace vllm::peer_l1 {
class CleanupQueue;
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

// GPU callbacks push preallocated nodes onto head_. Stop callbacks before
// joining the sender, which owns nodes once it takes them off the stack.
class CleanupQueue {
  static constexpr int kMaxBackoffMs = 1000;

 public:
  explicit CleanupQueue(int timeout_ms)
      : timeout_ms_(timeout_ms), wake_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
    if (wake_ < 0)
      throw std::runtime_error(
          "Peer L1 cleanup queue could not create its eventfd.");
    try {
      thread_ = std::thread([this] { run(); });
    } catch (...) {
      close(wake_);
      throw;
    }
  }
  ~CleanupQueue() {
    stop_.store(true);
    signal_eventfd(wake_);
    if (thread_.joinable()) thread_.join();
    close(wake_);
    pending_nodes_.clear();
    auto* node = head_.exchange(nullptr);
    while (node) {
      auto* next = node->next;
      delete node;
      node = next;
    }
  }
  void enqueue(Cleanup* node) noexcept {
    pending_.fetch_add(1);
    auto* head = head_.load(std::memory_order_relaxed);
    do {
      node->next = head;
    } while (!head_.compare_exchange_weak(head, node, std::memory_order_release,
                                          std::memory_order_relaxed));
    signal_eventfd(wake_);
  }
  uint64_t drain() {
    // Allow two maximum-backoff intervals plus an RPC to finish.
    drain_deadline_.store(
        Clock::now() +
        std::chrono::milliseconds(2 * kMaxBackoffMs + int64_t{timeout_ms_}));
    signal_eventfd(wake_);
    if (thread_.joinable()) thread_.join();
    check_error();
    return pending();
  }
  uint64_t pending() const { return pending_.load(); }
  void check_error() const { error_.check(); }

 private:
  int drain_timeout() const {
    auto deadline = drain_deadline_.load();
    if (deadline == kNoDeadline) return kWaitIndefinitely;
    return std::clamp<int64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline -
                                                              Clock::now())
            .count(),
        0, std::numeric_limits<int>::max());
  }
  void run() noexcept {
    try {
      while (!stop_.load()) {
        int time_left = drain_timeout();
        if (time_left == 0 || (time_left > 0 && !pending())) return;
        auto* node = head_.exchange(nullptr, std::memory_order_acquire);
        while (node) {
          auto* next = node->next;
          try {
            pending_nodes_.emplace_back(node);
          } catch (...) {
            while (node) {
              auto* rest = node->next;
              enqueue(node);
              pending_.fetch_sub(1);
              node = rest;
            }
            throw;
          }
          node = next;
        }
        for (size_t i = 0; i < pending_nodes_.size(); ++i) {
          auto* first = pending_nodes_[i].get();
          if (first && first->expires != kNoDeadline &&
              Clock::now() >= first->expires) {
            pending_nodes_[i].reset();
            pending_.fetch_sub(1);
            continue;
          }
          if (!first || Clock::now() < first->retry) continue;
          std::vector<size_t> positions;
          std::vector<WireRecord> requests;
          for (size_t j = i; j < pending_nodes_.size() &&
                             positions.size() < kMaxCleanupRecords;
               ++j) {
            auto* item = pending_nodes_[j].get();
            if (item && item->endpoint == first->endpoint &&
                item->request.epoch == first->request.epoch &&
                Clock::now() >= item->retry) {
              positions.push_back(j);
              requests.push_back({item->request.reader, item->request.sequence,
                                  item->request.op == Operation::Release
                                      ? kCleanupConsumed
                                      : 0,
                                  0});
            }
          }
          Request request = first->request;
          request.op = Operation::Cleanups;
          request.n = requests.size();
          bool owner_absent = false;
          time_left = drain_timeout();
          if (stop_.load() || time_left == 0) return;
          auto result = rpc(
              first->endpoint.c_str(), request, requests.data(), nullptr,
              time_left < 0 ? timeout_ms_ : std::min(time_left, timeout_ms_),
              &owner_absent);
          for (auto position : positions) {
            auto* item = pending_nodes_[position].get();
            // A refused Unix connection during drain means the owner is gone.
            // A TCP connection failure can be temporary.
            if (result == 0 || result == kRpcEpochChanged ||
                (owner_absent && drain_timeout() >= 0)) {
              pending_nodes_[position].reset();
              pending_.fetch_sub(1);
            } else {
              item->retry =
                  Clock::now() + std::chrono::milliseconds(item->delay_ms);
              item->delay_ms = std::min(kMaxBackoffMs, item->delay_ms * 2);
            }
          }
        }
        pending_nodes_.erase(
            std::remove(pending_nodes_.begin(), pending_nodes_.end(), nullptr),
            pending_nodes_.end());
        int timeout = drain_timeout();
        if (timeout == 0 || (timeout > 0 && !pending())) return;
        for (const auto& item : pending_nodes_) {
          auto left = std::max<int64_t>(
              0, std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::min(item->retry, item->expires) - Clock::now())
                     .count());
          timeout = timeout < 0 ? left : std::min<int64_t>(timeout, left);
        }
        pollfd descriptor{wake_, POLLIN, 0};
        if (poll(&descriptor, 1, timeout) > 0) {
          uint64_t count;
          while (read(wake_, &count, sizeof(count)) < 0 && errno == EINTR) {
          }
        }
      }
    } catch (...) {
      error_.capture();
    }
  }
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
inline void enqueue_cleanup_batch(void* context) noexcept {
  auto* item = static_cast<Cleanup*>(context);
  while (item) {
    auto* next = item->batch_next;
    item->queue->enqueue(item);
    item = next;
  }
}
}  // namespace vllm::peer_l1
