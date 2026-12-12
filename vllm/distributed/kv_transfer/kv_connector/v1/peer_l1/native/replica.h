// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "directory.h"
#include "subscription.h"
#include <memory>
#include <mutex>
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
  struct Peer : Cursor {
    size_t entries = 0;
    bool invalidated = false;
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
  std::atomic<uint64_t> feed_frames_{0};
  std::atomic<bool> invalidations_{false};
  ThreadError error_;
  std::atomic<bool> stop_{false};
  std::thread thread_;

  // Larger groups store peer indices because they do not fit in a bitmask.
  bool use_bitmap() const { return peers_.size() <= kMaxBitmapPeers; }
  uint64_t ready_bitmap() const {
    uint64_t ready = 0;
    for (size_t peer = 0; peer < peers_.size(); ++peer)
      if (status_[peer].ready.load(std::memory_order_acquire))
        ready |= uint64_t{1} << peer;
    return ready;
  }
  bool set(uint64_t peer_key_prefix, size_t peer, bool present) {
    auto& shard = shards_[mix(peer_key_prefix) % shards_.size()];
    std::unique_lock<std::shared_mutex> lock(shard.mutex);
    if (use_bitmap()) {
      auto* owners = shard.bitmap.find(peer_key_prefix);
      uint64_t bit = uint64_t{1} << peer;
      if ((owners && (*owners & bit)) == present) return false;
      if (present) {
        if (owners)
          *owners |= bit;
        else
          shard.bitmap.insert(peer_key_prefix, bit);
      } else {
        *owners &= ~bit;
        if (!*owners) shard.bitmap.erase(peer_key_prefix);
      }
      return true;
    }
    auto* owners = shard.table.find(peer_key_prefix);
    if (!owners) {
      if (present) shard.table.insert(peer_key_prefix, {peer});
      return present;
    }
    auto found = std::find(owners->begin(), owners->end(), peer);
    if ((found != owners->end()) == present) return false;
    if (present) {
      owners->push_back(peer);
    } else {
      owners->erase(found);
      if (owners->empty()) shard.table.erase(peer_key_prefix);
    }
    return true;
  }
  void clear(size_t peer) {
    for (auto& shard : shards_) {
      std::unique_lock<std::shared_mutex> lock(shard.mutex);
      std::vector<uint64_t> empty;
      if (use_bitmap()) {
        shard.bitmap.each([&](uint64_t peer_key_prefix, auto&) {
          auto* owners = shard.bitmap.find(peer_key_prefix);
          *owners &= ~(uint64_t{1} << peer);
          if (!*owners) empty.push_back(peer_key_prefix);
        });
        for (auto peer_key_prefix : empty) shard.bitmap.erase(peer_key_prefix);
        continue;
      }
      shard.table.each([&](uint64_t peer_key_prefix, const auto&) {
        auto& owners = *shard.table.find(peer_key_prefix);
        owners.erase(std::remove(owners.begin(), owners.end(), peer),
                     owners.end());
        if (owners.empty()) empty.push_back(peer_key_prefix);
      });
      for (auto peer_key_prefix : empty) shard.table.erase(peer_key_prefix);
    }
  }
  void invalidate(size_t id) {
    peers_[id].sequence.reset();
    status_[id].ready.store(false, std::memory_order_release);
    status_[id].generation.store(0, std::memory_order_release);
    status_[id].pin_window.store(0, std::memory_order_release);
    status_[id].capacity.store(0, std::memory_order_release);
  }
  bool apply(size_t id, const Frame& frame, const std::vector<Event>& events) {
    auto& peer = peers_[id];
    // Initial insertion only locks shards. Queries mask this peer until its
    // first frame is complete; replacing a published base needs exclusion.
    std::unique_lock<std::shared_mutex> replace(snapshot_mutex_,
                                                std::defer_lock);
    std::shared_lock<std::shared_mutex> update(snapshot_mutex_,
                                               std::defer_lock);
    if (frame.snapshot && (peer.sequence || peer.entries)) {
      replace.lock();
      peer.sequence.reset();
      status_[id].ready.store(false, std::memory_order_release);
      if (peer.entries) clear(id);
      peer.entries = 0;
    } else {
      update.lock();
    }
    for (const auto& event : events) {
      if (set(event.peer_key_prefix, id, event.present)) {
        if (event.present)
          ++peer.entries;
        else
          --peer.entries;
      }
    }
    status_[id].capacity.store(frame.capacity, std::memory_order_release);
    status_[id].pin_window.store(frame.pin_window, std::memory_order_release);
    status_[id].generation.store(frame.generation, std::memory_order_release);
    status_[id].ready.store(true, std::memory_order_release);
    return true;
  }
  void direct(std::vector<OwnerSubscription>& owners) {
    while (!stop_.load()) {
      std::vector<pollfd> ready;
      for (auto& owner : owners) ready.push_back(owner.socket.descriptor());
      poll(ready.data(), ready.size(), kPollIntervalMs);
      for (size_t i = 0; i < peers_.size(); ++i)
        owners[i].service(
            ready[i].revents, peers_[i], true,
            [&](const Frame& frame, const auto& events) {
              return apply(i, frame, events);
            },
            [&] {
              std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
              invalidate(i);
              if (peers_[i].entries) clear(i);
              peers_[i].entries = 0;
            });
    }
  }
  void mask_feed_peer(size_t peer) {
    if (status_[peer].ready.load(std::memory_order_relaxed)) {
      peers_[peer].invalidated = true;
      invalidations_.store(true, std::memory_order_release);
    }
    invalidate(peer);
  }
  void feed(Subscription& socket, std::vector<Cursor>& slots,
            const std::vector<int64_t>& mapping) {
    Envelope envelope{};
    size_t header = 0;
    FrameDecoder decoder;
    while (!stop_.load()) {
      auto ready = socket.descriptor();
      poll(&ready, 1, kPollIntervalMs);
      bool keep = socket.service(
          ready.revents,
          [&](int fd, size_t& budget, bool& partial) {
            while (budget) {
              if (!transfer_part(fd, &envelope, sizeof(envelope), header,
                                 budget, recv_some))
                return false;
              partial = header != 0;
              if (header < sizeof(envelope)) break;
              if (envelope.magic != Envelope{}.magic ||
                  envelope.session != socket.request.epoch)
                return false;
              if (envelope.kind == FeedRecord::Heartbeat) {
                header = 0;
                partial = false;
                continue;
              }
              auto id = envelope.slot;
              if (id >= slots.size()) return false;
              auto peer = mapping[id];
              if (envelope.kind == FeedRecord::Invalidate) {
                std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
                slots[id].sequence.reset();
                if (peer >= 0) mask_feed_peer(peer);
              } else if (envelope.kind == FeedRecord::Frame) {
                auto result = decoder.read(fd, budget, slots[id]);
                if (result == FrameResult::Partial) break;
                if (result != FrameResult::Complete) return false;
                slots[id].sequence = decoder.frame.sequence;
                if (peer >= 0) {
                  apply(peer, decoder.frame, decoder.events);
                  peers_[peer].sequence = decoder.frame.sequence;
                  feed_frames_.fetch_add(1, std::memory_order_relaxed);
                }
              } else {
                return false;
              }
              header = 0;
              partial = false;
            }
            return true;
          },
          true);
      if (!keep) {
        std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
        for (auto& slot : slots) slot.sequence.reset();
        for (size_t i = 0; i < peers_.size(); ++i) mask_feed_peer(i);
        header = decoder.header = decoder.body = 0;
        socket.disconnect();
      }
    }
  }
  template <class Run>
  void start(Run run) {
    thread_ = std::thread([this, run = std::move(run)]() mutable {
      try {
        run();
      } catch (...) {
        error_.capture();
      }
    });
  }

  explicit Replica(size_t n)
      : peers_(n), status_(std::make_unique<PeerStatus[]>(n)) {}

 public:
  void check_error() const { error_.check(); }
  Replica(const char* const* endpoints, const uint64_t* epochs,
          const uint64_t* peer_key_limits, size_t n,
          const Credential* credential)
      : Replica(n) {
    std::vector<OwnerSubscription> owners(n);
    for (size_t i = 0; i < n; ++i) {
      peers_[i].epoch = epochs[i];
      peers_[i].limit = peer_key_limits[i];
      owners[i].socket.configure(subscription_endpoint(endpoints[i]), epochs[i],
                                 credential);
    }
    start([this, owners = std::move(owners)]() mutable { direct(owners); });
  }
  Replica(const char* endpoint, uint64_t session, const uint64_t* epochs,
          const uint64_t* limits, size_t n, const Credential* credential,
          const int64_t* mapping, size_t peer_count)
      : Replica(peer_count) {
    std::vector<Cursor> slots(n);
    for (size_t i = 0; i < n; ++i) {
      if (mapping[i] < -1 ||
          (mapping[i] >= 0 && size_t(mapping[i]) >= peer_count))
        throw std::invalid_argument("Invalid Peer L1 feed slot mapping.");
      slots[i] = {epochs[i], limits[i], std::nullopt};
    }
    start([this, endpoint = std::string(endpoint), session, auth = *credential,
           slots = std::move(slots),
           mapping = std::vector<int64_t>(mapping, mapping + n)]() mutable {
      Subscription socket;
      socket.configure(endpoint, session, &auth);
      feed(socket, slots, mapping);
    });
  }
  ~Replica() {
    stop_.store(true);
    thread_.join();
  }
  uint64_t take_feed_frames() {
    return feed_frames_.exchange(0, std::memory_order_relaxed);
  }
  size_t take_invalidations(int64_t* out) {
    if (!invalidations_.load(std::memory_order_acquire)) return 0;
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    size_t n = 0;
    for (size_t i = 0; i < peers_.size(); ++i) {
      if (peers_[i].invalidated) out[n++] = i;
      peers_[i].invalidated = false;
    }
    invalidations_.store(false, std::memory_order_relaxed);
    return n;
  }
  uint64_t generation(size_t peer) const {
    if (peer >= peers_.size())
      throw std::out_of_range("Peer L1 replica peer index is out of range.");
    return status_[peer].generation.load(std::memory_order_acquire);
  }
  uint64_t pin_window(size_t peer) const {
    if (peer >= peers_.size())
      throw std::out_of_range("Peer L1 replica peer index is out of range.");
    return status_[peer].pin_window.load(std::memory_order_acquire);
  }
  void first_misses(const uint64_t* peer_key_prefixes, const int64_t* starts,
                    size_t n, uint64_t alive, int64_t* out) {
    if (!use_bitmap())
      throw std::logic_error(
          "Peer L1 first-miss queries require a bitmap replica.");
    if (peers_.size() < kMaxBitmapPeers)
      alive &= (uint64_t{1} << peers_.size()) - 1;
    std::shared_lock<std::shared_mutex> snapshot(snapshot_mutex_);
    auto ready = ready_bitmap();
    for (size_t i = 0; i < n && alive; ++i) {
      auto& shard = shards_[mix(peer_key_prefixes[i]) % shards_.size()];
      std::shared_lock<std::shared_mutex> lock(shard.mutex);
      auto* owners = shard.bitmap.find(peer_key_prefixes[i]);
      auto next = owners ? alive & *owners & ready : 0;
      for (auto missed = alive ^ next; missed; missed &= missed - 1)
        out[__builtin_ctzll(missed)] = starts[i];
      alive = next;
    }
  }
  void query(const uint64_t* peer_key_prefixes, size_t n, uint8_t* out) {
    std::shared_lock<std::shared_mutex> snapshot(snapshot_mutex_);
    std::fill(out, out + n * peers_.size(), 0);
    auto ready = use_bitmap() ? ready_bitmap() : 0;
    for (size_t i = 0; i < n; ++i) {
      auto& shard = shards_[mix(peer_key_prefixes[i]) % shards_.size()];
      std::shared_lock<std::shared_mutex> lock(shard.mutex);
      if (use_bitmap()) {
        auto* owners = shard.bitmap.find(peer_key_prefixes[i]);
        uint64_t bits = owners ? *owners & ready : 0;
        while (bits) {
          auto peer = __builtin_ctzll(bits);
          out[i * peers_.size() + peer] = 1;
          bits &= bits - 1;
        }
        continue;
      }
      auto* owners = shard.table.find(peer_key_prefixes[i]);
      if (owners)
        for (auto peer : *owners)
          if (status_[peer].ready.load(std::memory_order_acquire))
            out[i * peers_.size() + peer] = 1;
    }
  }
  bool try_query_any(const uint64_t* peer_key_prefixes, size_t n,
                     uint8_t* out) {
    std::shared_lock<std::shared_mutex> snapshot(snapshot_mutex_,
                                                 std::try_to_lock);
    if (!snapshot.owns_lock()) return false;
    for (size_t peer = 0; peer < peers_.size(); ++peer)
      if (!status_[peer].ready.load(std::memory_order_acquire)) return false;
    std::fill(out, out + n, 0);
    for (size_t i = 0; i < n; ++i) {
      auto& shard = shards_[mix(peer_key_prefixes[i]) % shards_.size()];
      std::shared_lock<std::shared_mutex> lock(shard.mutex, std::try_to_lock);
      if (!lock.owns_lock()) return false;
      if (use_bitmap()) {
        auto* owners = shard.bitmap.find(peer_key_prefixes[i]);
        out[i] = owners && *owners;
      } else {
        auto* owners = shard.table.find(peer_key_prefixes[i]);
        out[i] = owners && !owners->empty();
      }
    }
    return true;
  }
  uint64_t capacity(size_t peer) const {
    if (peer >= peers_.size())
      throw std::out_of_range("Peer L1 replica peer index is out of range.");
    return status_[peer].capacity.load(std::memory_order_acquire);
  }
};
}  // namespace vllm::peer_l1
