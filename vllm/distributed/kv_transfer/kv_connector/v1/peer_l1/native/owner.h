// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "directory.h"
#include "rpc_server.h"
#include "socket.h"
#include <sys/eventfd.h>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>

namespace vllm::peer_l1 {
// A grant authorizes a reader to copy blocks. A pin prevents source block
// reuse, and a lease limits the lifetime of a grant. Absorb reconciles pins
// with the pool. A withheld block stays out of the free queue while pinned.
// The reserve leaves room for new pins. Quarantine holds destination blocks
// on the reader until a failed read has drained.

// Counters come first: absorb clears every entry before owner_reserve.
#define PEER_L1_OWNER_STATS(X)                                                \
  X(owner_immediate_reject_pin_window, "counter", "owner_rejections",         \
    "pin_window", "immediate")                                                \
  X(owner_immediate_reject_pin_cap, "counter", "owner_rejections", "pin_cap", \
    "immediate")                                                              \
  X(owner_deferred_reject_frozen, "counter", "owner_rejections", "frozen",    \
    "deferred")                                                               \
  X(owner_deferred_reject_lease_expiry, "counter", "owner_rejections",        \
    "lease_expiry", "deferred")                                               \
  X(owner_deferred_reject_missing_peer_key, "counter", "owner_rejections",    \
    "missing_peer_key", "deferred")                                           \
  X(owner_deferred_reject_pin_cap, "counter", "owner_rejections", "pin_cap",  \
    "deferred")                                                               \
  X(owner_deferred_reject_budget, "counter", "owner_rejections", "budget",    \
    "deferred")                                                               \
  X(owner_immediate_reject_protected_cap, "counter", "owner_rejections",      \
    "protected_cap", "immediate")                                             \
  X(owner_immediate_reject_gate, "counter", "owner_rejections", "gate",       \
    "immediate")                                                              \
  X(owner_deferred_reject_gate, "counter", "owner_rejections", "gate",        \
    "deferred")                                                               \
  X(owner_reserve, "internal", "", "", "")                                    \
  X(owner_subscriptions, "internal", "", "", "")                              \
  X(owner_snapshot_scans, "internal", "", "", "")                             \
  X(owner_snapshot_builds, "internal", "", "", "")                            \
  X(owner_effective_pin_window, "internal", "", "", "")                       \
  X(owner_protected_blocks, "gauge", "owner_protected_blocks", "", "")        \
  X(owner_protected_high_water, "gauge", "owner_protected_high_water", "", "")
enum OwnerStat {
#define PEER_L1_STAT_ENUM(name, kind, family, reason, stage) name,
  PEER_L1_OWNER_STATS(PEER_L1_STAT_ENUM)
#undef PEER_L1_STAT_ENUM
      OwnerStatCount
};
inline constexpr const char* owner_stat_schema =
#define PEER_L1_STAT_SCHEMA(name, kind, family, reason, stage) \
  #name ":" kind ":" family ":" reason ":" stage "\n"
    PEER_L1_OWNER_STATS(PEER_L1_STAT_SCHEMA);
#undef PEER_L1_STAT_SCHEMA
#undef PEER_L1_OWNER_STATS

// The scheduler owns the block pool. RPC and subscription threads share the
// directory under mutex_ and perform socket I/O after releasing it.
class Owner {
  // Tests may supply a clock for lease expiry. Production uses steady_clock.
  int64_t (*clock_ns_)() = nullptr;
  Clock::time_point lease_now() const {
    return clock_ns_ ? Clock::time_point(std::chrono::nanoseconds(clock_ns_()))
                     : Clock::now();
  }
  using GrantId = std::pair<uint64_t, uint64_t>;
  struct Grant {
    std::vector<int64_t> block_ids;
    std::vector<int64_t> unique_block_ids;
    Clock::time_point created;
    bool leased = false;
    std::vector<PeerKey> pending_peer_keys;
    uint64_t queued_at = 0;
    bool deferred_leased = false;
  };
  struct BlockState {
    uint64_t pins = 0;
    bool absorbed = false;
    bool withheld = false;
    bool in_pin_window = false;
    bool dirty = false;
    bool is_protected = false;
    bool release_pending = false;
    bool served = false;
    std::vector<PeerKey> peer_keys;
  };
  // Changes to directory, grant, admission and publication state require
  // mutex_.
  std::mutex mutex_;
  std::vector<BlockState> blocks_;
  FlatMap<PeerKey, int64_t, PeerKeyHash> directory_;
  std::map<GrantId, Grant> grants_;
  // Reject replayed acquires after their grants have finished.
  std::map<uint64_t, uint64_t> completed_;
  std::set<std::pair<Clock::time_point, GrantId>> expirations_;
  std::vector<int64_t> dirty_;
  std::vector<int64_t> pin_window_block_ids_;
  std::map<uint64_t, size_t> peer_key_prefix_counts_;
  static constexpr size_t kEventChunkSize = 64;
  using EventChunk = std::array<Event, kEventChunkSize>;
  std::deque<std::shared_ptr<EventChunk>> events_;
  uint64_t first_chunk_ = 0;
  uint64_t epoch_;
  uint64_t pin_cap_;
  uint64_t max_pin_window_;
  uint64_t pin_window_;
  uint64_t num_newly_pinned_blocks_ = 0;
  uint64_t num_withheld_blocks_ = 0;
  uint64_t protected_cap_;
  uint64_t num_protected_blocks_ = 0;
  std::vector<int64_t> pending_protection_releases_;
  bool gate_open_ = true;
  // Per-block publication flags followed by the deferred-grants-queued byte.
  uint8_t* published_;
  uint64_t event_sequence_ = 0;
  uint64_t refs_ = 0;
  int64_t generation_ = 0;
  std::array<uint64_t, OwnerStatCount> stats_{};
  uint64_t num_queued_peer_keys_ = 0;
  uint64_t deferred_serial_ = 0;
  bool frozen_ = false;
  // Lifetime of a leased grant in milliseconds.
  int lease_ms_;
  int wake_;
  size_t log_capacity_;
  std::vector<int64_t> descriptor_;
  std::vector<int64_t> members_;
  Credential credential_{};
  std::unique_ptr<RpcServer> server_;
  int subscription_fd_ = -1;
  std::atomic<bool> subscription_stop_{false};
  ThreadError subscription_error_;
  std::thread subscription_thread_;
  static constexpr int kSubscriptionPollMs = 2;
  // Only the subscription thread updates client progress. It copies owner data
  // under the owner mutex before writing to the socket.
  using Payload = std::shared_ptr<const std::vector<Event>>;
  using EventChunks = std::vector<std::shared_ptr<const EventChunk>>;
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
  bool retains_locked(uint64_t base) const {
    return base <= event_sequence_ && event_sequence_ - base <= log_capacity_;
  }
  EventChunks chunks_after_locked(uint64_t sequence) const {
    if (sequence == event_sequence_) return {};
    return {events_.begin() + (sequence / kEventChunkSize - first_chunk_),
            events_.end()};
  }
  static const Event& event_at(const EventChunks& chunks, uint64_t after,
                               uint64_t sequence) {
    return chunks[(sequence - 1) / kEventChunkSize - after / kEventChunkSize]
        ->at((sequence - 1) % kEventChunkSize);
  }
  Snapshot exact_snapshot_locked() {
    auto snapshot_entries = std::make_shared<std::vector<Event>>();
    snapshot_entries->reserve(peer_key_prefix_counts_.size());
    for (const auto& item : peer_key_prefix_counts_)
      snapshot_entries->push_back({event_sequence_, item.first, 1});
    ++stats_[owner_snapshot_builds];
    return {event_sequence_, std::move(snapshot_entries)};
  }
  void scan_snapshot(Snapshot& snapshot, std::optional<SnapshotScan>& scan,
                     unsigned& retries) {
    constexpr size_t chunk_size = 2048;
    if (scan &&
        scan->snapshot_entries.capacity() - scan->snapshot_entries.size() <
            chunk_size)
      scan->snapshot_entries.reserve(2 * scan->snapshot_entries.capacity());
    EventChunks chunks;
    uint64_t end;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (scan && !retains_locked(scan->start)) {
        scan.reset();
        if (++retries == 2) {
          snapshot = exact_snapshot_locked();
          retries = 0;
          return;
        }
      }
      if (!scan) {
        scan.emplace(SnapshotScan{event_sequence_, std::nullopt, {}});
        scan->snapshot_entries.reserve(chunk_size);
        ++stats_[owner_snapshot_scans];
      }
      auto it = scan->last ? peer_key_prefix_counts_.upper_bound(*scan->last)
                           : peer_key_prefix_counts_.begin();
      auto begin = scan->snapshot_entries.size();
      for (; it != peer_key_prefix_counts_.end() &&
             scan->snapshot_entries.size() - begin < chunk_size;
           ++it)
        scan->snapshot_entries.push_back({0, it->first, 1});
      if (it != peer_key_prefix_counts_.end()) {
        scan->last = scan->snapshot_entries.back().peer_key_prefix;
        return;
      }
      end = event_sequence_;
      chunks = chunks_after_locked(scan->start);
    }
    // Entries through end are immutable, even if their chunks rotate out.
    // Reconcile the unlocked walk with the last assignment for each changed
    // key.
    auto snapshot_entries = std::make_shared<std::vector<Event>>();
    if (chunks.empty()) {
      snapshot_entries->swap(scan->snapshot_entries);
      for (auto& entry : *snapshot_entries) entry.sequence = end;
    } else {
      std::vector<Event> changes;
      changes.reserve(end - scan->start);
      for (auto sequence = scan->start + 1; sequence <= end; ++sequence)
        changes.push_back(event_at(chunks, scan->start, sequence));
      std::sort(changes.begin(), changes.end(),
                [](const Event& a, const Event& b) {
                  return a.peer_key_prefix == b.peer_key_prefix
                             ? a.sequence > b.sequence
                             : a.peer_key_prefix < b.peer_key_prefix;
                });
      changes.erase(std::unique(changes.begin(), changes.end(),
                                [](const Event& a, const Event& b) {
                                  return a.peer_key_prefix == b.peer_key_prefix;
                                }),
                    changes.end());
      snapshot_entries->reserve(scan->snapshot_entries.size());
      auto change = changes.begin();
      for (const auto& item : scan->snapshot_entries) {
        while (change != changes.end() &&
               change->peer_key_prefix < item.peer_key_prefix) {
          if (change->present)
            snapshot_entries->push_back({end, change->peer_key_prefix, 1});
          ++change;
        }
        if (change != changes.end() &&
            change->peer_key_prefix == item.peer_key_prefix) {
          if (change->present)
            snapshot_entries->push_back({end, item.peer_key_prefix, 1});
          ++change;
        } else {
          snapshot_entries->push_back({end, item.peer_key_prefix, 1});
        }
      }
      for (; change != changes.end(); ++change)
        if (change->present)
          snapshot_entries->push_back({end, change->peer_key_prefix, 1});
    }
    snapshot_entries->shrink_to_fit();
    snapshot = {end, std::move(snapshot_entries)};
    scan.reset();
    retries = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_[owner_snapshot_builds];
  }
  bool prepare(Subscriber& client, Snapshot& snapshot, bool& needs_snapshot) {
    EventChunks chunks;
    Payload payload;
    Frame frame;
    frame.epoch = epoch_;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!client.initialized) {
        if (!credentials_match(client.request.credential, credential_))
          return false;
        client.initialized = true;
        ++stats_[owner_subscriptions];
        if (client.request.reader && client.request.epoch == epoch_ &&
            retains_locked(client.request.sequence)) {
          client.has_base = true;
          client.sequence = client.request.sequence;
        }
      }
      if (client.has_base && client.request.epoch != epoch_) return true;
      if (snapshot.payload && !retains_locked(snapshot.sequence)) snapshot = {};
      frame.sequence = event_sequence_;
      frame.snapshot = !client.has_base;
      if (client.request.epoch == epoch_) {
        if (!client.has_base) {
          if (!snapshot.payload) {
            needs_snapshot = true;
            return true;
          }
          payload = snapshot.payload;
          frame.sequence = snapshot.sequence;
        } else {
          if (!retains_locked(client.sequence)) return false;
          chunks = chunks_after_locked(client.sequence);
        }
      }
      frame.generation = generation_;
      frame.pin_window = pin_window_;
      frame.capacity =
          gate_open_ ? (has_protected_cap()
                            ? std::min(protected_cap_ - num_protected_blocks_,
                                       pin_cap_ - refs_)
                            : pin_cap_)
                     : 0;
    }
    if (!chunks.empty()) {
      auto batch = std::make_shared<std::vector<Event>>();
      batch->reserve(frame.sequence - client.sequence);
      for (auto sequence = client.sequence + 1; sequence <= frame.sequence;
           ++sequence)
        batch->push_back(event_at(chunks, client.sequence, sequence));
      payload = std::move(batch);
    }
    if (!frame.snapshot && !payload && client.generation == frame.generation &&
        client.capacity == frame.capacity)
      return true;
    frame.n = payload ? payload->size() : 0;
    client.sequence = frame.sequence;
    client.generation = frame.generation;
    client.capacity = frame.capacity;
    client.has_base = client.sending = true;
    client.frame = frame;
    client.payload = std::move(payload);
    client.sent = 0;
    client.progress = Clock::now();
    return true;
  }
  bool send_frame(int fd, Subscriber& client) {
    size_t budget = kIoBudgetBytes;
    auto total = sizeof(Frame) + client.frame.n * sizeof(Event);
    while (client.sent < total && budget) {
      bool header = client.sent < sizeof(Frame);
      auto* bytes =
          header ? reinterpret_cast<const char*>(&client.frame) + client.sent
                 : reinterpret_cast<const char*>(client.payload->data()) +
                       (client.sent - sizeof(Frame));
      auto remaining = (header ? sizeof(Frame) : total) - client.sent;
      auto n = send_some(fd, bytes, std::min(budget, remaining));
      if (n == 0) break;
      if (n < 0) return false;
      client.sent += n;
      budget -= n;
      client.progress = Clock::now();
    }
    if (client.sent == total) {
      client.sending = false;
      client.payload.reset();
    }
    return true;
  }
  void serve_subscriptions() noexcept {
    std::map<int, Subscriber> clients;
    Snapshot snapshot;
    std::optional<SnapshotScan> scan;
    unsigned retries = 0;
    try {
      while (!subscription_stop_.load()) {
        bool needs_snapshot = false;
        std::vector<pollfd> ready{{subscription_fd_, POLLIN, 0}};
        for (auto& [fd, client] : clients)
          ready.push_back(
              {fd,
               static_cast<short>(client.received < sizeof(Request)
                                      ? POLLIN
                                      : (client.sending ? POLLOUT : 0)),
               0});
        // Serve every socket between scan chunks without waiting for traffic.
        poll(ready.data(), ready.size(), scan ? 0 : kSubscriptionPollMs);
        if (ready[0].revents & POLLIN) {
          accept_batch(subscription_fd_, clients, [](int) { return true; });
        }
        for (size_t i = 1; i < ready.size(); ++i) {
          auto fd = ready[i].fd;
          auto& client = clients.at(fd);
          bool keep = !(ready[i].revents & (POLLERR | POLLHUP | POLLNVAL));
          try {
            if (keep && client.received < sizeof(Request)) {
              auto n = recv_some(
                  fd,
                  reinterpret_cast<char*>(&client.request) + client.received,
                  sizeof(Request) - client.received);
              if (n > 0) {
                client.received += n;
                client.progress = Clock::now();
              } else if (n < 0) {
                keep = false;
              }
              if (client.received == sizeof(Request))
                keep = client.request.magic == Request{}.magic &&
                       client.request.op == Operation::Subscribe &&
                       !client.request.n && client.request.reader <= 1 &&
                       (client.request.reader || !client.request.sequence);
            }
            if (keep && client.received == sizeof(Request)) {
              if (!client.sending)
                keep = prepare(client, snapshot, needs_snapshot);
              if (keep && client.sending) keep = send_frame(fd, client);
            }
            if ((client.received < sizeof(Request) || client.sending) &&
                Clock::now() - client.progress > kSubscriptionStall)
              keep = false;
          } catch (...) {
            keep = false;
          }
          if (!keep) {
            close(fd);
            clients.erase(fd);
          }
        }
        if (needs_snapshot) {
          // Return to the poll loop between chunks to serve existing
          // subscribers.
          scan_snapshot(snapshot, scan, retries);
        } else {
          scan.reset();
          retries = 0;
        }
      }
    } catch (...) {
      subscription_error_.capture();
    }
    for (auto& [fd, client] : clients) close(fd);
  }

  static constexpr uint64_t kUnlimited = std::numeric_limits<uint64_t>::max();
  static constexpr uint64_t kUnknownFreeBlocks =
      std::numeric_limits<uint64_t>::max();

  bool has_protected_cap() const { return protected_cap_ != kUnlimited; }
  bool fits_protected_cap_locked(uint64_t extra, uint64_t reserve) const {
    return !has_protected_cap() ||
           (num_protected_blocks_ <= protected_cap_ &&
            extra <= protected_cap_ - num_protected_blocks_ &&
            reserve <= protected_cap_ - num_protected_blocks_ - extra);
  }
  uint64_t desired_pin_window_locked(uint64_t num_free_blocks) const {
    // Keep the reserve at most one eighth of the remaining admissible space.
    constexpr uint64_t kReserveDivisor = 9;
    auto desired = gate_open_ ? std::min(max_pin_window_,
                                         num_free_blocks / kReserveDivisor)
                              : 0;
    if (has_protected_cap())
      desired = std::min(desired, (protected_cap_ - num_protected_blocks_) / 2);
    return desired;
  }
  void update_protection_stats_locked() {
    if (!has_protected_cap()) return;
    stats_[owner_protected_blocks] =
        num_protected_blocks_ + pin_window_ - num_withheld_blocks_;
    stats_[owner_protected_high_water] = std::max(
        stats_[owner_protected_high_water], stats_[owner_protected_blocks]);
    if (stats_[owner_protected_blocks] > protected_cap_)
      throw std::logic_error(
          "Peer L1 protected block count exceeds its capacity.");
  }
  void protect_locked(BlockState& block) {
    if (has_protected_cap() && !block.is_protected) {
      block.is_protected = true;
      ++num_protected_blocks_;
    }
  }
  void unprotect_locked(BlockState& block) {
    if (block.is_protected && !block.pins && !block.absorbed &&
        !block.withheld && !block.release_pending) {
      block.is_protected = false;
      --num_protected_blocks_;
    }
  }

  void changed_locked(int64_t block_id) {
    if (blocks_[block_id].dirty) return;
    bool was_empty = dirty_.empty();
    blocks_[block_id].dirty = true;
    dirty_.push_back(block_id);
    if (was_empty) signal_eventfd(wake_);
  }
  void event_locked(const PeerKey& peer_key, bool present) {
    auto entry = peer_key_prefix_counts_.try_emplace(peer_key[0], 0).first;
    auto& count = entry->second;
    if (present ? count++ != 0 : --count != 0) return;
    if (!present) peer_key_prefix_counts_.erase(entry);
    auto index = event_sequence_++ % kEventChunkSize;
    if (!index) events_.push_back(std::make_shared<EventChunk>());
    events_.back()->at(index) = {event_sequence_, peer_key[0], present};
    if (event_sequence_ - first_chunk_ * kEventChunkSize >
        log_capacity_ + (kEventChunkSize - 1)) {
      events_.pop_front();
      ++first_chunk_;
    }
  }
  uint8_t& deferred_pending_flag_locked() { return published_[blocks_.size()]; }
  void finish_locked(GrantId id, bool consumed = false) {
    auto saved = grants_.find(id);
    if (saved != grants_.end()) {
      auto& grant = saved->second;
      num_queued_peer_keys_ -= grant.pending_peer_keys.size();
      deferred_pending_flag_locked() = num_queued_peer_keys_ != 0;
      if (grant.leased)
        expirations_.erase(
            {grant.created + std::chrono::milliseconds(lease_ms_), id});
      for (auto block_id : grant.unique_block_ids) {
        auto& state = blocks_[block_id];
        --state.pins;
        --refs_;
        if (!state.pins && !state.absorbed)
          state.served = false;  // No pool reference to release.
        else if (consumed && !state.peer_keys.empty())
          state.served = true;
        if (!state.pins) changed_locked(block_id);
        unprotect_locked(state);
      }
      grants_.erase(saved);
    }
    completed_[id.first] = std::max(completed_[id.first], id.second);
    update_protection_stats_locked();
  }
  void expire() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto now = lease_now();
    while (!expirations_.empty() && expirations_.begin()->first <= now) {
      auto id = expirations_.begin()->second;
      finish_locked(id);
    }
  }
  std::vector<int64_t> dispatch(const Request& request,
                                const std::vector<WireRecord>& records) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (request.op == Operation::Hello)
      return descriptor_.size() <= request.n ? descriptor_
                                             : std::vector<int64_t>{};
    if (request.op == Operation::Members)
      return members_.size() <= request.n ? members_ : std::vector<int64_t>{};
    GrantId id{request.reader, request.sequence};
    if (request.op == Operation::Cleanups) {
      for (const auto& record : records)
        finish_locked({record[0], record[1]}, record[2] == kCleanupConsumed);
      return {};
    }
    if (request.op == Operation::Release || request.op == Operation::Cancel) {
      finish_locked(id);
      return {};
    }
    const auto& peer_keys = records;
    std::vector<int64_t> result;
    auto saved = grants_.find(id);
    if (saved != grants_.end())
      return saved->second.pending_peer_keys.empty()
                 ? saved->second.block_ids
                 : std::vector<int64_t>{control_reply_head(generation_),
                                        kGrantQueued};
    if (frozen_ || request.sequence <= completed_[request.reader] ||
        peer_keys.empty() || peer_keys.size() > pin_cap_)
      return {};
    if (!gate_open_) {
      ++stats_[owner_immediate_reject_gate];
      return {control_reply_head(generation_), kGrantGated};
    }
    std::set<int64_t> unique;
    for (auto& peer_key : peer_keys) {
      auto* block_id = directory_.find(peer_key);
      if (!block_id) return {};
      result.push_back(*block_id);
      unique.insert(*block_id);
    }
    size_t extra = 0;
    size_t num_additional_protected_blocks = 0;
    for (auto block_id : unique)
      extra += !blocks_[block_id].absorbed && !blocks_[block_id].in_pin_window;
    for (auto block_id : unique)
      num_additional_protected_blocks += !blocks_[block_id].is_protected;
    if ((request.op == Operation::AcquireDeferred ||
         request.op == Operation::AcquireDeferredLeased) &&
        (num_newly_pinned_blocks_ + extra > pin_window_ ||
         refs_ + unique.size() > pin_cap_ ||
         !fits_protected_cap_locked(num_additional_protected_blocks,
                                    pin_window_ - num_withheld_blocks_))) {
      if (num_queued_peer_keys_ + peer_keys.size() > pin_cap_) {
        ++stats_[owner_immediate_reject_pin_cap];
        return {control_reply_head(generation_),
                static_cast<int64_t>(pin_window_)};
      }
      Grant grant;
      grant.created = lease_now();
      grant.pending_peer_keys = peer_keys;
      grant.queued_at = ++deferred_serial_;
      grant.deferred_leased = request.op == Operation::AcquireDeferredLeased;
      grants_.emplace(id, std::move(grant));
      num_queued_peer_keys_ += peer_keys.size();
      deferred_pending_flag_locked() = 1;
      signal_eventfd(wake_);
      return {control_reply_head(generation_), kGrantQueued};
    }
    if (num_newly_pinned_blocks_ + extra > pin_window_ ||
        refs_ + unique.size() > pin_cap_) {
      ++stats_[num_newly_pinned_blocks_ + extra > pin_window_
                   ? owner_immediate_reject_pin_window
                   : owner_immediate_reject_pin_cap];
      return {control_reply_head(generation_),
              static_cast<int64_t>(pin_window_)};
    }
    if (!fits_protected_cap_locked(num_additional_protected_blocks,
                                   pin_window_ - num_withheld_blocks_)) {
      ++stats_[owner_immediate_reject_protected_cap];
      return {control_reply_head(generation_),
              static_cast<int64_t>(pin_window_)};
    }
    auto created = lease_now();
    bool leased = request.op == Operation::AcquireLeased ||
                  request.op == Operation::AcquireDeferredLeased;
    Grant grant;
    grant.block_ids = result;
    grant.unique_block_ids.assign(unique.begin(), unique.end());
    grant.created = created;
    grant.leased = leased;
    auto inserted = grants_.emplace(id, std::move(grant));
    try {
      if (leased)
        expirations_.emplace(created + std::chrono::milliseconds(lease_ms_),
                             id);
    } catch (...) {
      grants_.erase(inserted.first);
      throw;
    }
    for (auto block_id : unique) {
      auto& state = blocks_[block_id];
      protect_locked(state);
      if (!state.absorbed && !state.in_pin_window) {
        state.in_pin_window = true;
        pin_window_block_ids_.push_back(block_id);
        ++num_newly_pinned_blocks_;
      }
      ++state.pins;
      ++refs_;
      changed_locked(block_id);
    }
    update_protection_stats_locked();
    return result;
  }

  std::optional<OwnerStat> deferred_rejection_locked(
      const Grant& grant, size_t found, size_t unique, uint64_t cost,
      uint64_t free_block_budget,
      uint64_t num_additional_protected_blocks) const {
    if (frozen_) return owner_deferred_reject_frozen;
    if (!gate_open_) return owner_deferred_reject_gate;
    if (grant.deferred_leased &&
        lease_now() >= grant.created + std::chrono::milliseconds(lease_ms_))
      return owner_deferred_reject_lease_expiry;
    if (found != grant.pending_peer_keys.size())
      return owner_deferred_reject_missing_peer_key;
    if (refs_ + unique > pin_cap_) return owner_deferred_reject_pin_cap;
    if (cost > free_block_budget ||
        !fits_protected_cap_locked(num_additional_protected_blocks, 0))
      return owner_deferred_reject_budget;
    return std::nullopt;
  }
  RetireResult retire_locked(int64_t block_id, RetireMode mode) {
    auto& block = blocks_.at(block_id);
    for (const auto& peer_key : block.peer_keys) {
      directory_.erase(peer_key);
      event_locked(peer_key, false);
    }
    block.peer_keys.clear();
    block.served = false;
    published_[block_id] = 0;
    if (block.pins && mode == RetireMode::Withhold && !block.withheld) {
      block.withheld = true;
      ++num_withheld_blocks_;
      if (num_withheld_blocks_ > pin_window_)
        throw std::logic_error(
            "Peer L1 withheld block count exceeds the pin window.");
      changed_locked(block_id);
      update_protection_stats_locked();
    }
    if (block.pins && mode == RetireMode::AdoptReference && !block.absorbed) {
      // Protect an in-use block before its local reference can be freed.
      block.absorbed = true;
      return RetireResult::TakeReference;
    }
    return block.pins ? RetireResult::Pinned : RetireResult::Free;
  }

 public:
  Owner(const char* endpoint, uint64_t epoch, size_t num_blocks,
        uint64_t pin_cap, uint64_t pin_window, int lease_ms,
        size_t log_capacity, uint64_t initial_pin_window, uint8_t* published,
        const Credential* credential, int64_t (*clock_ns)() = nullptr,
        uint64_t protected_cap = kUnlimited)
      : clock_ns_(clock_ns),
        blocks_(num_blocks),
        directory_(num_blocks),
        epoch_(epoch),
        pin_cap_(pin_cap),
        max_pin_window_(pin_window),
        pin_window_(std::min(pin_window, initial_pin_window)),
        protected_cap_(protected_cap),
        published_(published),
        lease_ms_(lease_ms),
        wake_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)),
        log_capacity_(std::min(log_capacity, kMaxDeltaEvents)) {
    auto sub_endpoint = subscription_endpoint(endpoint);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (has_protected_cap())
        pin_window_ = std::min(pin_window_, protected_cap_ / 2);
      update_protection_stats_locked();
    }
    if (credential) credential_ = *credential;
    if (wake_ < 0)
      throw std::runtime_error("Peer L1 owner could not create its eventfd.");
    try {
      dirty_.reserve(num_blocks);
      pin_window_block_ids_.reserve(std::min<uint64_t>(pin_window, num_blocks));
      subscription_fd_ = make_listener(address(sub_endpoint.c_str()));
      server_ = std::make_unique<RpcServer>(
          endpoint, epoch,
          [this](const Request& request,
                 const std::vector<WireRecord>& records) {
            return dispatch(request, records);
          },
          credential_, pin_cap_, [this] { expire(); });
      subscription_thread_ = std::thread([this] { serve_subscriptions(); });
    } catch (...) {
      server_.reset();
      if (subscription_fd_ >= 0) close(subscription_fd_);
      close(wake_);
      throw;
    }
  }
  ~Owner() {
    subscription_stop_.store(true);
    if (subscription_thread_.joinable()) subscription_thread_.join();
    server_.reset();
    close(subscription_fd_);
    close(wake_);
  }
  void check_error() const {
    subscription_error_.check();
    server_->check_error();
  }
  int wake_fd() const { return wake_; }
  void gate(bool open) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (gate_open_ != open) {
      gate_open_ = open;
      ++generation_;
    }
  }
  void set_descriptors(const int64_t* descriptor, size_t descriptor_words,
                       const int64_t* members, size_t n_members) {
    std::lock_guard<std::mutex> lock(mutex_);
    descriptor_.assign(descriptor, descriptor + descriptor_words);
    members_.assign(members, members + n_members);
  }
  void publish(const PeerKey* peer_keys, const int64_t* block_ids, size_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < n; ++i) {
      auto& block = blocks_.at(block_ids[i]);
      if (block.withheld || directory_.find(peer_keys[i])) continue;
      block.peer_keys.reserve(block.peer_keys.size() + 1);
      if (directory_.insert(peer_keys[i], block_ids[i])) {
        block.peer_keys.push_back(peer_keys[i]);
        published_[block_ids[i]] = 1;
        event_locked(peer_keys[i], true);
      }
    }
  }
  RetireResult retire(int64_t block_id, RetireMode mode) {
    std::lock_guard<std::mutex> lock(mutex_);
    return retire_locked(block_id, mode);
  }
  size_t retire_popped(int64_t* block_ids, size_t n) {
    size_t withheld = 0;
    // Give grant and release RPCs a lock boundary even during large evictions.
    constexpr size_t kRetireBatch = 64;
    for (size_t start = 0; start < n; start += kRetireBatch) {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = start; i < std::min(start + kRetireBatch, n); ++i) {
        if (retire_locked(block_ids[i], RetireMode::Withhold) !=
            RetireResult::Free)
          block_ids[withheld++] = block_ids[i];
      }
    }
    return withheld;
  }

  size_t deferred_block_ids(int64_t* out, size_t capacity) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::set<int64_t> block_ids;
    for (auto& [id, grant] : grants_)
      for (auto& peer_key : grant.pending_peer_keys)
        if (auto* block_id = directory_.find(peer_key))
          block_ids.insert(*block_id);
    if (block_ids.size() + 1 > capacity)
      throw std::invalid_argument(
          "Peer L1 deferred block ID buffer is too small.");
    out[0] = deferred_serial_;
    std::copy(block_ids.begin(), block_ids.end(), out + 1);
    return block_ids.size() + 1;
  }
  // Write (action, block ID) pairs and return the number of output words.
  size_t absorb(int64_t* out, size_t capacity, uint64_t* stats,
                uint64_t num_free_blocks, const int64_t* in_use,
                size_t n_in_use, uint64_t deferred_snapshot) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (capacity < blocks_.size() * 2)
      throw std::invalid_argument("Peer L1 absorb output buffer is too small.");
    // The scheduler supplies refcounts without intervening allocation. Queue
    // arrivals after that snapshot wait for the next absorb.
    std::set<int64_t> live(in_use, in_use + n_in_use);
    uint64_t fast_touches = 0;
    for (auto id : dirty_)
      fast_touches +=
          blocks_[id].pins && !blocks_[id].absorbed && !blocks_[id].withheld;
    auto headroom =
        num_free_blocks > fast_touches ? num_free_blocks - fast_touches : 0;
    uint64_t free_block_budget =
        num_free_blocks == kUnknownFreeBlocks ? 0 : headroom / 2;
    // Discard the old pin window before granting queued reads, while
    // retaining reserve for withheld blocks until their pool actions are
    // applied.
    if (has_protected_cap()) pin_window_ = num_withheld_blocks_;
    for (auto it = grants_.begin();
         num_queued_peer_keys_ && it != grants_.end();) {
      auto current = it++;
      auto& [id, grant] = *current;
      if (grant.pending_peer_keys.empty() ||
          grant.queued_at > deferred_snapshot)
        continue;
      std::vector<int64_t> result;
      std::set<int64_t> unique;
      for (auto& peer_key : grant.pending_peer_keys) {
        auto* block_id = directory_.find(peer_key);
        if (!block_id) break;
        result.push_back(*block_id);
        unique.insert(*block_id);
      }
      uint64_t cost = 0;
      uint64_t num_additional_protected_blocks = 0;
      for (auto block_id : unique)
        cost += !blocks_[block_id].absorbed && !blocks_[block_id].pins &&
                !live.count(block_id);
      for (auto block_id : unique)
        num_additional_protected_blocks += !blocks_[block_id].is_protected;
      auto rejected = deferred_rejection_locked(
          grant, result.size(), unique.size(), cost, free_block_budget,
          num_additional_protected_blocks);
      if (rejected) {
        ++stats_[*rejected];
        finish_locked(id);
        continue;
      }
      if (grant.deferred_leased)
        expirations_.emplace(
            grant.created + std::chrono::milliseconds(lease_ms_), id);
      num_queued_peer_keys_ -= grant.pending_peer_keys.size();
      std::vector<PeerKey>().swap(grant.pending_peer_keys);
      grant.leased = grant.deferred_leased;
      grant.block_ids = std::move(result);
      grant.unique_block_ids.assign(unique.begin(), unique.end());
      free_block_budget -= cost;
      for (auto block_id : unique) {
        protect_locked(blocks_[block_id]);
        ++blocks_[block_id].pins;
        ++refs_;
        changed_locked(block_id);
      }
    }
    deferred_pending_flag_locked() = num_queued_peer_keys_ != 0;
    size_t n = 0;
    uint64_t touches = 0;
    for (auto id : dirty_) {
      auto& block = blocks_[id];
      block.dirty = false;
      AbsorbAction action = AbsorbAction::None;
      if (block.withheld) {
        if (!block.pins) {
          block.withheld = false;
          action = AbsorbAction::ReturnWithheld;
        }
      } else if (block.pins && !block.absorbed) {
        block.absorbed = true;
        ++touches;
        action = AbsorbAction::Touch;
      } else if (!block.pins && block.absorbed) {
        block.absorbed = false;
        action = block.served ? AbsorbAction::FreeServed : AbsorbAction::Free;
        block.served = false;
      }
      if (action != AbsorbAction::None) {
        if (has_protected_cap() && action != AbsorbAction::Touch &&
            !block.release_pending) {
          block.release_pending = true;
          pending_protection_releases_.push_back(id);
        }
        out[n++] = static_cast<int64_t>(action);
        out[n++] = id;
      }
    }
    dirty_.clear();
    for (auto id : pin_window_block_ids_) blocks_[id].in_pin_window = false;
    pin_window_block_ids_.clear();
    num_newly_pinned_blocks_ = num_withheld_blocks_ = 0;
    // A touch removes at most one free block; releases only add free blocks.
    if (num_free_blocks != kUnknownFreeBlocks) {
      auto headroom = num_free_blocks > touches ? num_free_blocks - touches : 0;
      pin_window_ = desired_pin_window_locked(headroom);
    } else if (has_protected_cap()) {
      pin_window_ = 0;
    }
    stats_[owner_reserve] = pin_window_;
    stats_[owner_effective_pin_window] = pin_window_;
    update_protection_stats_locked();
    std::copy(stats_.begin(), stats_.end(), stats);
    std::fill(stats_.begin(), stats_.begin() + owner_reserve, 0);
    ++generation_;
    return n;
  }
  uint64_t reserve() {
    std::lock_guard<std::mutex> lock(mutex_);
    return pin_window_ - num_withheld_blocks_;
  }
  uint64_t trim_reserve(uint64_t max_reserve) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto reserve = pin_window_ - num_withheld_blocks_;
    if (max_reserve < reserve &&
        num_withheld_blocks_ + max_reserve >= num_newly_pinned_blocks_) {
      pin_window_ = num_withheld_blocks_ + max_reserve;
      ++generation_;
      update_protection_stats_locked();
    }
    return pin_window_ - num_withheld_blocks_;
  }
  void complete_absorb(uint64_t num_free_blocks, uint64_t* stats) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto id : pending_protection_releases_) {
      blocks_[id].release_pending = false;
      unprotect_locked(blocks_[id]);
    }
    pending_protection_releases_.clear();
    auto desired = desired_pin_window_locked(num_free_blocks);
    if (desired > pin_window_) {
      pin_window_ = desired;
      ++generation_;
    }
    stats[owner_reserve] = pin_window_ - num_withheld_blocks_;
    stats[owner_effective_pin_window] = pin_window_;
    update_protection_stats_locked();
    stats[owner_protected_blocks] = stats_[owner_protected_blocks];
    stats[owner_protected_high_water] = stats_[owner_protected_high_water];
  }
  bool pending() {
    std::lock_guard<std::mutex> lock(mutex_);
    return !dirty_.empty() || num_queued_peer_keys_;
  }
  uint64_t refs() {
    std::lock_guard<std::mutex> lock(mutex_);
    return refs_;
  }
  bool freeze() {
    std::lock_guard<std::mutex> lock(mutex_);
    frozen_ = true;
    return !refs_ && !num_queued_peer_keys_ && dirty_.empty() &&
           pending_protection_releases_.empty() &&
           std::none_of(
               blocks_.begin(), blocks_.end(),
               [](const BlockState& r) { return r.withheld || r.absorbed; });
  }
  void thaw(bool clear) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (clear) {
      for (auto& block : blocks_) {
        for (auto& peer_key : block.peer_keys) event_locked(peer_key, false);
        block.peer_keys.clear();
      }
      directory_.clear();
      std::fill(published_, published_ + blocks_.size(), 0);
    }
    frozen_ = false;
  }
};
}  // namespace vllm::peer_l1
