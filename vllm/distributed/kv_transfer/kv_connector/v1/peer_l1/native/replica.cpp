// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "replica.h"
#include <mutex>

namespace vllm::peer_l1 {
bool Replica::set(uint64_t peer_key_prefix, size_t peer, bool present) {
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

void Replica::clear(size_t peer) {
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

bool Replica::apply(Peer& peer, size_t id) {
  auto& frame = peer.frame;
  if (frame.epoch != peer.epoch) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    status_[id].ready.store(false, std::memory_order_release);
    peer.has_snapshot = false;
    peer.sequence = 0;
    if (peer.entries) clear(id);
    peer.entries = 0;
    status_[id].generation.store(0, std::memory_order_release);
    status_[id].pin_window.store(0, std::memory_order_release);
    status_[id].capacity.store(0, std::memory_order_release);
    return false;
  }
  if (!frame.snapshot &&
      (!peer.has_snapshot || frame.sequence < peer.sequence ||
       frame.sequence - peer.sequence != peer.events.size()))
    return false;
  uint64_t sequence = peer.sequence;
  for (const auto& event : peer.events) {
    if (frame.snapshot ? event.sequence != frame.sequence || event.present != 1
                       : event.sequence != ++sequence || event.present > 1)
      return false;
  }
  // Initial insertion only locks shards. Queries mask this peer until its
  // first frame is complete; replacing a published base needs exclusion.
  std::unique_lock<std::shared_mutex> replace(snapshot_mutex_, std::defer_lock);
  std::shared_lock<std::shared_mutex> update(snapshot_mutex_, std::defer_lock);
  if (frame.snapshot && (peer.has_snapshot || peer.entries)) {
    replace.lock();
    status_[id].ready.store(false, std::memory_order_release);
    peer.has_snapshot = false;
    if (peer.entries) clear(id);
    peer.entries = 0;
  } else {
    update.lock();
  }
  for (const auto& event : peer.events) {
    if (set(event.peer_key_prefix, id, event.present)) {
      if (event.present)
        ++peer.entries;
      else
        --peer.entries;
    }
  }
  peer.sequence = frame.sequence;
  peer.has_snapshot = true;
  status_[id].capacity.store(frame.capacity, std::memory_order_release);
  status_[id].pin_window.store(frame.pin_window, std::memory_order_release);
  status_[id].generation.store(frame.generation, std::memory_order_release);
  status_[id].ready.store(true, std::memory_order_release);
  return true;
}

void Replica::disconnect(Peer& peer) {
  if (peer.fd >= 0) close(peer.fd);
  peer.fd = -1;
  peer.retry = Clock::now() + std::chrono::milliseconds(50);
  peer.sent = peer.header = peer.body = 0;
  peer.request.reader = peer.has_snapshot;
  peer.request.sequence = peer.has_snapshot ? peer.sequence : 0;
  peer.events.clear();
}

bool Replica::receive(Peer& peer, size_t id) {
  size_t budget = kIoBudgetBytes;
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
      auto n = recv_some(peer.fd, target, std::min(remaining, budget));
      if (n == 0) return true;
      if (n < 0) return false;
      budget -= n;
      peer.progress = Clock::now();
      if (peer.header < sizeof(Frame)) {
        peer.header += n;
        if (peer.header == sizeof(Frame)) {
          if (peer.frame.magic != Frame{}.magic) return false;
          if (peer.frame.epoch != peer.epoch) return apply(peer, id);
          if (peer.frame.snapshot > 1 ||
              peer.frame.n >
                  (peer.frame.snapshot ? peer.peer_key_limit : kMaxDeltaEvents))
            return false;
          peer.events.resize(peer.frame.n);
        }
      } else {
        peer.body += n;
      }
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

void Replica::run() noexcept {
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
        ready.push_back(
            {peer.fd,
             static_cast<short>(peer.sent < sizeof(Request) ? POLLOUT : POLLIN),
             0});
      }
      poll(ready.data(), ready.size(), kPollIntervalMs);
      for (size_t i = 0; i < peers_.size(); ++i) {
        auto& peer = peers_[i];
        if (peer.fd < 0) continue;
        bool keep = !(ready[i].revents & (POLLERR | POLLHUP | POLLNVAL));
        try {
          if (keep && ready[i].revents & POLLOUT) {
            auto n = send_some(
                peer.fd, reinterpret_cast<char*>(&peer.request) + peer.sent,
                sizeof(Request) - peer.sent);
            if (n > 0) {
              peer.sent += n;
              peer.progress = Clock::now();
            } else if (n < 0) {
              keep = false;
            }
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

Replica::Replica(const char* const* endpoints, const uint64_t* epochs,
                 const uint64_t* peer_key_limits, size_t n,
                 const Credential* credential)
    : status_(std::make_unique<PeerStatus[]>(n)) {
  for (size_t i = 0; i < n; ++i) {
    Peer peer;
    peer.endpoint = subscription_endpoint(endpoints[i]);
    peer.epoch = epochs[i];
    peer.peer_key_limit = peer_key_limits[i];
    peer.request.op = Operation::Subscribe;
    if (credential) peer.request.credential = *credential;
    peer.request.epoch = epochs[i];
    peer.request.reader = peer.request.sequence = peer.request.n = 0;
    peers_.push_back(std::move(peer));
  }
  thread_ = std::thread([this] { run(); });
}

Replica::~Replica() {
  stop_.store(true);
  thread_.join();
  for (auto& peer : peers_)
    if (peer.fd >= 0) close(peer.fd);
}

uint64_t Replica::generation(size_t peer) const {
  if (peer >= peers_.size())
    throw std::out_of_range("Peer L1 replica peer index is out of range.");
  return status_[peer].generation.load(std::memory_order_acquire);
}

uint64_t Replica::pin_window(size_t peer) const {
  if (peer >= peers_.size())
    throw std::out_of_range("Peer L1 replica peer index is out of range.");
  return status_[peer].pin_window.load(std::memory_order_acquire);
}

uint64_t Replica::ready_bitmap() const {
  uint64_t ready = 0;
  for (size_t peer = 0; peer < peers_.size(); ++peer)
    if (status_[peer].ready.load(std::memory_order_acquire))
      ready |= uint64_t{1} << peer;
  return ready;
}

void Replica::first_misses(const uint64_t* peer_key_prefixes,
                           const int64_t* starts, size_t n, uint64_t alive,
                           int64_t* out) {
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

void Replica::query(const uint64_t* peer_key_prefixes, size_t n, uint8_t* out) {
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

bool Replica::try_query_any(const uint64_t* peer_key_prefixes, size_t n,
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

uint64_t Replica::capacity(size_t peer) const {
  if (peer >= peers_.size())
    throw std::out_of_range("Peer L1 replica peer index is out of range.");
  return status_[peer].capacity.load(std::memory_order_acquire);
}
}  // namespace vllm::peer_l1
