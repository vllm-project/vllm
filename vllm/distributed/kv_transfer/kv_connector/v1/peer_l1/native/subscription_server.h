// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "owner.h"
#include "socket.h"
#include <thread>

namespace vllm::peer_l1 {
class SubscriptionServer {
  Owner& owner_;
  int fd_;
  std::atomic<bool> stop_{false};
  ThreadError error_;
  std::thread thread_;
  static constexpr int kSubscriptionPollMs = 2;
  // Only the subscription thread updates client progress. It copies owner data
  // under the owner mutex before writing to the socket.
  using Payload = std::shared_ptr<const std::vector<Event>>;
  using EventChunks = std::vector<std::shared_ptr<const Owner::EventChunk>>;
  struct Snapshot {
    uint64_t sequence = 0;
    Payload payload;
  };
  struct SnapshotScan {
    uint64_t start;
    std::optional<uint64_t> last;
    std::vector<Event> snapshot_entries;
  };
  struct Subscriber {
    Request request{};
    Frame frame{};
    Payload payload;
    size_t received = 0, sent = 0;
    bool initialized = false, has_base = false, sending = false;
    uint64_t sequence = 0, capacity = 0;
    uint64_t generation = std::numeric_limits<uint64_t>::max();
    Clock::time_point progress = Clock::now();
  };
  bool retains_locked(uint64_t base) const;
  EventChunks chunks_after_locked(uint64_t sequence) const;
  static const Event& event_at(const EventChunks& chunks, uint64_t after,
                               uint64_t sequence);
  Snapshot exact_snapshot_locked();
  void scan_snapshot(Snapshot& snapshot, std::optional<SnapshotScan>& scan,
                     unsigned& retries);
  bool prepare(Subscriber& client, Snapshot& snapshot, bool& needs_snapshot);
  bool send_frame(int fd, Subscriber& client);
  void run() noexcept;

 public:
  SubscriptionServer(Owner& owner, const std::string& endpoint)
      : owner_(owner), fd_(make_listener(address(endpoint.c_str()))) {}
  ~SubscriptionServer() { close(fd_); }
  void start() {
    thread_ = std::thread([this] { run(); });
  }
  void stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
  }
  void check_error() const { error_.check(); }
};
}  // namespace vllm::peer_l1
