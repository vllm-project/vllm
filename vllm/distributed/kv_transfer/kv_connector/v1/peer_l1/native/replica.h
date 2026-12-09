// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "owner.h"
#include <shared_mutex>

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
    uint64_t epoch, key_cap, sequence = 0;
    int fd = -1;
    Request request{};
    Frame frame{};
    size_t sent = 0, header = 0, body = 0;
    bool has_snapshot = false;
    size_t entries = 0;
    std::vector<Event> events;
    Clock::time_point retry{}, progress = Clock::now();
  };
  std::array<Shard, 64> shards_;
  std::shared_mutex snapshot_mutex_;
  std::vector<Peer> peers_;
  std::unique_ptr<std::atomic<uint64_t>[]> generations_;
  std::unique_ptr<std::atomic<uint64_t>[]> windows_;
  std::unique_ptr<std::atomic<uint64_t>[]> capacities_;
  std::unique_ptr<std::atomic<bool>[]> ready_;
  ThreadError error_;
  std::atomic<bool> stop_{false};
  std::thread thread_;

  bool set(uint64_t key, size_t peer, bool present) {
    auto& shard = shards_[mix(key) % shards_.size()];
    std::unique_lock<std::shared_mutex> lock(shard.mutex);
    if (peers_.size() <= 64) {
      auto* owners = shard.bitmap.find(key);
      uint64_t bit = uint64_t{1} << peer;
      if ((owners && (*owners & bit)) == present) return false;
      if (present) {
        if (owners)
          *owners |= bit;
        else
          shard.bitmap.insert(key, bit);
      } else {
        *owners &= ~bit;
        if (!*owners) shard.bitmap.erase(key);
      }
      return true;
    }
    auto* owners = shard.table.find(key);
    if (!owners) {
      if (present) shard.table.insert(key, {peer});
      return present;
    }
    auto found = std::find(owners->begin(), owners->end(), peer);
    if ((found != owners->end()) == present) return false;
    if (present) {
      owners->push_back(peer);
    } else {
      owners->erase(found);
      if (owners->empty()) shard.table.erase(key);
    }
    return true;
  }
  void clear(size_t peer) {
    for (auto& shard : shards_) {
      std::unique_lock<std::shared_mutex> lock(shard.mutex);
      std::vector<uint64_t> empty;
      if (peers_.size() <= 64) {
        shard.bitmap.each([&](uint64_t key, auto&) {
          auto* owners = shard.bitmap.find(key);
          *owners &= ~(uint64_t{1} << peer);
          if (!*owners) empty.push_back(key);
        });
        for (auto key : empty) shard.bitmap.erase(key);
        continue;
      }
      shard.table.each([&](uint64_t key, const auto&) {
        auto& owners = *shard.table.find(key);
        owners.erase(std::remove(owners.begin(), owners.end(), peer),
                     owners.end());
        if (owners.empty()) empty.push_back(key);
      });
      for (auto key : empty) shard.table.erase(key);
    }
  }
  bool apply(Peer& peer, size_t id) {
    auto& frame = peer.frame;
    if (frame.epoch != peer.epoch) {
      std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
      ready_[id].store(false, std::memory_order_release);
      peer.has_snapshot = false;
      peer.sequence = 0;
      if (peer.entries) clear(id);
      peer.entries = 0;
      generations_[id].store(0, std::memory_order_release);
      windows_[id].store(0, std::memory_order_release);
      capacities_[id].store(0, std::memory_order_release);
      return false;
    }
    if (!frame.snapshot && (!peer.has_snapshot || frame.seq < peer.sequence ||
                            frame.seq - peer.sequence != peer.events.size()))
      return false;
    uint64_t seq = peer.sequence;
    for (const auto& event : peer.events) {
      if (frame.snapshot ? event.seq != frame.seq || event.present != 1
                         : event.seq != ++seq || event.present > 1)
        return false;
    }
    // Initial insertion only locks shards. Queries mask this peer until its
    // first frame is complete; replacing a published base needs exclusion.
    std::unique_lock<std::shared_mutex> replace(snapshot_mutex_,
                                                std::defer_lock);
    std::shared_lock<std::shared_mutex> update(snapshot_mutex_,
                                               std::defer_lock);
    if (frame.snapshot && (peer.has_snapshot || peer.entries)) {
      replace.lock();
      ready_[id].store(false, std::memory_order_release);
      peer.has_snapshot = false;
      if (peer.entries) clear(id);
      peer.entries = 0;
    } else {
      update.lock();
    }
    for (const auto& event : peer.events) {
      if (set(event.key, id, event.present)) {
        if (event.present)
          ++peer.entries;
        else
          --peer.entries;
      }
    }
    peer.sequence = frame.seq;
    peer.has_snapshot = true;
    capacities_[id].store(frame.capacity, std::memory_order_release);
    windows_[id].store(frame.window, std::memory_order_release);
    generations_[id].store(frame.generation, std::memory_order_release);
    ready_[id].store(true, std::memory_order_release);
    return true;
  }
  void disconnect(Peer& peer) {
    if (peer.fd >= 0) close(peer.fd);
    peer.fd = -1;
    peer.retry = Clock::now() + std::chrono::milliseconds(50);
    peer.sent = peer.header = peer.body = 0;
    peer.request.reader = peer.has_snapshot;
    peer.request.seq = peer.has_snapshot ? peer.sequence : 0;
    peer.events.clear();
  }
  bool receive(Peer& peer, size_t id) {
    size_t budget = 256 * 1024;
    while (budget) {
      void* target;
      size_t remaining;
      if (peer.header < sizeof(Frame)) {
        target = reinterpret_cast<char*>(&peer.frame) + peer.header;
        remaining = sizeof(Frame) - peer.header;
      } else {
        target = reinterpret_cast<char*>(peer.events.data()) + peer.body;
        remaining = peer.events.size() * sizeof(Event) - peer.body;
      }
      if (remaining) {
        auto n =
            recv(peer.fd, target, std::min(remaining, budget), MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) return true;
        if (n <= 0) return false;
        budget -= n;
        peer.progress = Clock::now();
        if (peer.header < sizeof(Frame)) {
          peer.header += n;
          if (peer.header == sizeof(Frame)) {
            if (peer.frame.magic != Frame{}.magic) return false;
            if (peer.frame.epoch != peer.epoch) return apply(peer, id);
            if (peer.frame.snapshot > 1 ||
                peer.frame.n >
                    (peer.frame.snapshot ? peer.key_cap : kMaxDeltaEvents))
              return false;
            peer.events.resize(peer.frame.n);
          }
        } else
          peer.body += n;
      }
      if (peer.header == sizeof(Frame) &&
          peer.body == peer.events.size() * sizeof(Event)) {
        if (!apply(peer, id)) return false;
        peer.header = peer.body = 0;
        peer.events.clear();
      }
    }
    return true;
  }
  void run() noexcept {
    try {
      while (!stop_.load()) {
        std::vector<pollfd> ready;
        for (auto& peer : peers_) {
          if (peer.fd < 0 && Clock::now() >= peer.retry) {
            try {
              auto addr = address(peer.endpoint.c_str());
              peer.fd = socket(addr.storage.ss_family,
                               SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
              if (peer.fd < 0 || (connect(peer.fd, addr.data(), addr.length) &&
                                  errno != EINPROGRESS))
                disconnect(peer);
              peer.progress = Clock::now();
            } catch (...) {
              disconnect(peer);
            }
          }
          ready.push_back({peer.fd,
                           static_cast<short>(
                               peer.sent < sizeof(Request) ? POLLOUT : POLLIN),
                           0});
        }
        poll(ready.data(), ready.size(), 10);
        for (size_t i = 0; i < peers_.size(); ++i) {
          auto& peer = peers_[i];
          if (peer.fd < 0) continue;
          bool keep = !(ready[i].revents & (POLLERR | POLLHUP | POLLNVAL));
          try {
            if (keep && ready[i].revents & POLLOUT) {
              auto n = send(
                  peer.fd, reinterpret_cast<char*>(&peer.request) + peer.sent,
                  sizeof(Request) - peer.sent, MSG_NOSIGNAL | MSG_DONTWAIT);
              if (n > 0) {
                peer.sent += n;
                peer.progress = Clock::now();
              } else if (n == 0 || (errno != EINTR && errno != EAGAIN))
                keep = false;
            }
            if (keep && ready[i].revents & POLLIN) keep = receive(peer, i);
            if ((peer.sent < sizeof(Request) || peer.header || peer.body) &&
                Clock::now() - peer.progress > kSubscriptionStall)
              keep = false;
          } catch (...) {
            keep = false;
          }
          if (!keep) disconnect(peer);
        }
      }
    } catch (...) {
      error_.capture();
    }
  }

 public:
  void check_error() const { error_.check(); }
  Replica(const char* const* endpoints, const uint64_t* epochs,
          const uint64_t* key_caps, size_t n, const Key* credential)
      : generations_(new std::atomic<uint64_t>[n] {}),
        windows_(new std::atomic<uint64_t>[n] {}),
        capacities_(new std::atomic<uint64_t>[n] {}),
        ready_(new std::atomic<bool>[n] {}) {
    for (size_t i = 0; i < n; ++i) {
      Peer peer;
      peer.endpoint = subscription_endpoint(endpoints[i]);
      peer.epoch = epochs[i];
      peer.key_cap = key_caps[i];
      peer.request.op = Operation::Subscribe;
      if (credential) peer.request.credential = *credential;
      peer.request.epoch = epochs[i];
      peer.request.reader = peer.request.seq = peer.request.n = 0;
      peers_.push_back(std::move(peer));
    }
    thread_ = std::thread([this] { run(); });
  }
  ~Replica() {
    stop_.store(true);
    thread_.join();
    for (auto& peer : peers_)
      if (peer.fd >= 0) close(peer.fd);
  }
  uint64_t generation(size_t peer) const {
    if (peer >= peers_.size()) throw std::out_of_range("peer L1 replica peer");
    return generations_[peer].load(std::memory_order_acquire);
  }
  uint64_t window(size_t peer) const {
    if (peer >= peers_.size()) throw std::out_of_range("peer L1 replica peer");
    return windows_[peer].load(std::memory_order_acquire);
  }
  uint64_t ready_bitmap() const {
    uint64_t ready = 0;
    for (size_t peer = 0; peer < peers_.size(); ++peer)
      if (ready_[peer].load(std::memory_order_acquire))
        ready |= uint64_t{1} << peer;
    return ready;
  }
  void first_misses(const uint64_t* keys, const int64_t* starts, size_t n,
                    uint64_t alive, int64_t* out) {
    if (peers_.size() > 64)
      throw std::logic_error("Peer L1 first misses require a bitmap replica");
    if (peers_.size() < 64) alive &= (uint64_t{1} << peers_.size()) - 1;
    std::shared_lock<std::shared_mutex> snapshot(snapshot_mutex_);
    auto ready = ready_bitmap();
    for (size_t i = 0; i < n && alive; ++i) {
      auto& shard = shards_[mix(keys[i]) % shards_.size()];
      std::shared_lock<std::shared_mutex> lock(shard.mutex);
      auto* owners = shard.bitmap.find(keys[i]);
      auto next = owners ? alive & *owners & ready : 0;
      for (auto missed = alive ^ next; missed; missed &= missed - 1)
        out[__builtin_ctzll(missed)] = starts[i];
      alive = next;
    }
  }
  void query(const uint64_t* keys, size_t n, uint8_t* out) {
    std::shared_lock<std::shared_mutex> snapshot(snapshot_mutex_);
    std::fill(out, out + n * peers_.size(), 0);
    auto ready = peers_.size() <= 64 ? ready_bitmap() : 0;
    for (size_t i = 0; i < n; ++i) {
      auto& shard = shards_[mix(keys[i]) % shards_.size()];
      std::shared_lock<std::shared_mutex> lock(shard.mutex);
      if (peers_.size() <= 64) {
        auto* owners = shard.bitmap.find(keys[i]);
        uint64_t bits = owners ? *owners & ready : 0;
        while (bits) {
          auto peer = __builtin_ctzll(bits);
          out[i * peers_.size() + peer] = 1;
          bits &= bits - 1;
        }
        continue;
      }
      auto* owners = shard.table.find(keys[i]);
      if (owners)
        for (auto peer : *owners)
          if (ready_[peer].load(std::memory_order_acquire))
            out[i * peers_.size() + peer] = 1;
    }
  }
  bool try_query_any(const uint64_t* keys, size_t n, uint8_t* out) {
    std::shared_lock<std::shared_mutex> snapshot(snapshot_mutex_,
                                                 std::try_to_lock);
    if (!snapshot.owns_lock()) return false;
    for (size_t peer = 0; peer < peers_.size(); ++peer)
      if (!ready_[peer].load(std::memory_order_acquire)) return false;
    std::fill(out, out + n, 0);
    for (size_t i = 0; i < n; ++i) {
      auto& shard = shards_[mix(keys[i]) % shards_.size()];
      std::shared_lock<std::shared_mutex> lock(shard.mutex, std::try_to_lock);
      if (!lock.owns_lock()) return false;
      if (peers_.size() <= 64) {
        auto* owners = shard.bitmap.find(keys[i]);
        out[i] = owners && *owners;
      } else {
        auto* owners = shard.table.find(keys[i]);
        out[i] = owners && !owners->empty();
      }
    }
    return true;
  }
  uint64_t capacity(size_t peer) const {
    if (peer >= peers_.size()) throw std::out_of_range("peer index");
    return capacities_[peer].load(std::memory_order_acquire);
  }
};
}  // namespace vllm::peer_l1
