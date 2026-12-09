// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "directory.h"
#include "socket.h"
#include <memory>
#include <shared_mutex>
#include <thread>

namespace vllm::peer_l1 {
// A native subscription thread writes hints; scheduler queries take shared
// locks. Always acquire snapshot_mutex_ before shard mutexes; metadata is
// atomic.
class Replica {
  // Hint maps require this shard lock beneath the replica snapshot lock.
  struct Shard {
    std::shared_mutex mutex;
    FlatMap<uint64_t, uint64_t, ShortHash> bitmap;
    FlatMap<uint64_t, std::vector<size_t>, ShortHash> table;
  };
  // Socket and frame progress belong exclusively to the subscription thread.
  struct Peer {
    std::string endpoint;
    uint64_t epoch, peer_key_limit, sequence = 0;
    int fd = -1;
    Request request{};
    Frame frame{};
    size_t sent = 0, header = 0, body = 0;
    bool has_snapshot = false;
    size_t entries = 0;
    std::vector<Event> events;
    Clock::time_point retry{}, progress = Clock::now();
  };
  static constexpr size_t kShards = 64;
  static constexpr size_t kMaxBitmapPeers = 64;
  std::array<Shard, kShards> shards_;
  std::shared_mutex snapshot_mutex_;
  std::vector<Peer> peers_;
  struct PeerStatus {
    std::atomic<uint64_t> generation{0}, pin_window{0}, capacity{0};
    std::atomic<bool> ready{false};
  };
  std::unique_ptr<PeerStatus[]> status_;
  ThreadError error_;
  std::atomic<bool> stop_{false};
  std::thread thread_;

  // Larger groups store peer indices because they do not fit in a bitmask.
  bool use_bitmap() const { return peers_.size() <= kMaxBitmapPeers; }
  inline uint64_t ready_bitmap() const;
  inline bool set(uint64_t peer_key_prefix, size_t peer, bool present);
  void clear(size_t peer);
  bool apply(Peer& peer, size_t id);
  void disconnect(Peer& peer);
  bool receive(Peer& peer, size_t id);
  void run() noexcept;

 public:
  void check_error() const { error_.check(); }
  Replica(const char* const* endpoints, const uint64_t* epochs,
          const uint64_t* peer_key_limits, size_t n,
          const Credential* credential);
  ~Replica();
  uint64_t generation(size_t peer) const;
  uint64_t pin_window(size_t peer) const;
  void first_misses(const uint64_t* peer_key_prefixes, const int64_t* starts,
                    size_t n, uint64_t alive, int64_t* out);
  void query(const uint64_t* peer_key_prefixes, size_t n, uint8_t* out);
  bool try_query_any(const uint64_t* peer_key_prefixes, size_t n, uint8_t* out);
  uint64_t capacity(size_t peer) const;
};
}  // namespace vllm::peer_l1
