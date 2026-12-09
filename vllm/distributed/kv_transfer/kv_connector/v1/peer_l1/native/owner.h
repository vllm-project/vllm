// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "directory.h"
#include "socket.h"
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>

namespace vllm::peer_l1 {
class RpcServer;
class SubscriptionServer;

// Counters come first: absorb clears every entry before owner_reserve.
#define PEER_L1_OWNER_STATS(X)                                                \
  X(owner_busy_window, "counter", "owner_rejections", "window", "immediate")  \
  X(owner_busy_cap, "counter", "owner_rejections", "cap", "immediate")        \
  X(owner_deferred_reject_frozen, "counter", "owner_rejections", "frozen",    \
    "deferred")                                                               \
  X(owner_deferred_reject_lease_expiry, "counter", "owner_rejections",        \
    "lease_expiry", "deferred")                                               \
  X(owner_deferred_reject_missing_key, "counter", "owner_rejections",         \
    "missing_key", "deferred")                                                \
  X(owner_deferred_reject_cap, "counter", "owner_rejections", "cap",          \
    "deferred")                                                               \
  X(owner_deferred_reject_budget, "counter", "owner_rejections", "budget",    \
    "deferred")                                                               \
  X(owner_busy_protected_cap, "counter", "owner_rejections", "protected_cap", \
    "immediate")                                                              \
  X(owner_busy_gate, "counter", "owner_rejections", "gate", "immediate")      \
  X(owner_deferred_reject_gate, "counter", "owner_rejections", "gate",        \
    "deferred")                                                               \
  X(owner_reserve, "internal", "", "", "")                                    \
  X(owner_subscriptions, "internal", "", "", "")                              \
  X(owner_snapshot_scans, "internal", "", "", "")                             \
  X(owner_snapshot_builds, "internal", "", "", "")                            \
  X(owner_effective_window, "internal", "", "", "")                           \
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
  friend class SubscriptionServer;
  // Tests may supply a clock for lease expiry. Production uses steady_clock.
  int64_t (*clock_ns_)() = nullptr;
  Clock::time_point lease_now() const {
    return clock_ns_ ? Clock::time_point(std::chrono::nanoseconds(clock_ns_()))
                     : Clock::now();
  }
  using Identity = std::pair<uint64_t, uint64_t>;
  // RPC and scheduler threads access grants only while holding mutex_.
  struct Grant {
    std::vector<int64_t> rows;
    std::vector<int64_t> unique_rows;
    Clock::time_point created;
    bool leased = false;
    std::vector<Key> pending_keys;
    uint64_t queued_at = 0;
    bool deferred_leased = false;
  };
  struct Row {
    uint64_t pins = 0;            // Outstanding grants that hold this block.
    bool absorbed = false;        // The pool holds a reference for the pins.
    bool withheld = false;        // Popped from the free queue while pinned.
    bool window = false;          // Counted as a new pin since the last absorb.
    bool dirty = false;           // Queued for the next absorb.
    bool budgeted = false;        // Charged against the protected block limit.
    bool budget_pending = false;  // Waiting for the pool to apply a release.
    bool served = false;  // A reader consumed this block while it was cached.
    std::vector<Key> aliases;  // Directory entries that resolve to this block.
  };
  std::mutex mutex_;  // Serializes RPC, subscription and scheduler access to
                      // owner state.
  std::vector<Row> rows_;  // Pin and publication state indexed by block ID.
  FlatMap<Key, int64_t, KeyHash>
      directory_;  // Maps published keys to local block IDs.
  std::map<Identity, Grant>
      grants_;  // Outstanding grants indexed by reader and sequence.
  std::map<uint64_t, uint64_t>
      completed_;  // Last finished sequence for each reader.
  std::set<std::pair<Clock::time_point, Identity>>
      expirations_;  // Leased grants ordered by expiry.
  std::vector<int64_t>
      dirty_;  // Blocks whose pool references need reconciliation.
  std::vector<int64_t>
      window_rows_;  // Blocks counted towards this admission interval.
  std::map<uint64_t, size_t>
      short_keys_;  // Number of published keys with each 64-bit prefix.
  static constexpr size_t kEventChunkSize = 64;
  using EventChunk = std::array<Event, kEventChunkSize>;
  std::deque<std::shared_ptr<EventChunk>>
      events_;                // Placement changes retained for subscribers.
  uint64_t first_chunk_ = 0;  // Absolute index of the oldest event chunk.
  uint64_t epoch_;            // Identifies this owner incarnation.
  uint64_t cap_;              // Maximum outstanding pin references.
  uint64_t window_max_;       // Configured maximum pin window.
  uint64_t window_;           // Effective pin window for this interval.
  uint64_t new_pins_ =
      0;  // Previously unabsorbed blocks newly pinned this interval.
  uint64_t withheld_ =
      0;  // Free blocks held back from allocation this interval.
  uint64_t protected_cap_;    // Maximum blocks charged for lending and reserve.
  uint64_t budget_rows_ = 0;  // Distinct blocks charged for lending.
  std::vector<int64_t> budget_releases_;  // Charges to release after the pool
                                          // applies absorb actions.
  bool gate_open_ = true;                 // Whether new grants may be admitted.
  // Per-row publication flags followed by the deferred-grants-queued byte.
  uint8_t* published_;
  uint64_t sequence_ = 0;   // Last placement event sent to the log.
  uint64_t refs_ = 0;       // Total outstanding pin references.
  int64_t generation_ = 0;  // Admission revision advertised to readers.
  std::array<uint64_t, OwnerStatCount>
      stats_{};               // Counters and gauges returned to the scheduler.
  uint64_t queued_keys_ = 0;  // Total keys waiting in deferred requests.
  uint64_t deferred_serial_ = 0;  // Last assigned deferred request number.
  bool frozen_ = false;           // Stops new grants during a cache reset.
  int lease_ms_;                  // Lifetime of a leased grant in milliseconds.
  int wake_;                      // Signals pending work to the scheduler.
  size_t log_capacity_;           // Maximum retained event history.
  std::vector<int64_t>
      description_;  // Serialized memory descriptor returned by Hello.
  std::vector<int64_t>
      members_;       // Serialized instance membership returned by Members.
  Key credential_{};  // Authenticates control and subscription requests.
  std::unique_ptr<RpcServer> server_;  // Serves grant and cleanup RPCs.
  std::unique_ptr<SubscriptionServer>
      subscriptions_;  // Streams placement and admission updates.
  static constexpr uint64_t kUnlimited = std::numeric_limits<uint64_t>::max();
  static constexpr uint64_t kUnknownFreeBlocks =
      std::numeric_limits<uint64_t>::max();

  bool budget_enabled() const { return protected_cap_ != kUnlimited; }
  inline bool budget_fits_locked(uint64_t extra, uint64_t reserve) const;
  inline uint64_t desired_window_locked(uint64_t free_blocks) const;
  inline void budget_stats_locked();
  inline void protect_locked(Row& row);
  inline void unprotect_locked(Row& row);

  inline void changed_locked(int64_t row);
  inline void event_locked(const Key& key, bool present);
  uint8_t& deferred_pending_flag_locked() { return published_[rows_.size()]; }
  inline void finish_locked(Identity id, bool consumed = false);
  void expire();
  std::vector<int64_t> dispatch(const Request& request,
                                const std::vector<Key>& keys);

  std::optional<OwnerStat> deferred_rejection_locked(
      const Grant& grant, size_t found, size_t unique, uint64_t cost,
      uint64_t free_budget, uint64_t extra_budget) const;
  inline RetireResult retire_locked(int64_t row_id, RetireMode mode);

 public:
  Owner(const char* endpoint, uint64_t epoch, size_t rows, uint64_t cap,
        uint64_t window, int lease_ms, size_t log_capacity,
        uint64_t initial_window, uint8_t* published, const Key* credential,
        int64_t (*clock_ns)() = nullptr, uint64_t protected_cap = kUnlimited);
  ~Owner();
  void check_error() const;
  int wake_fd() const { return wake_; }
  void gate(bool open);
  void describe(const int64_t* hello, size_t n_hello, const int64_t* members,
                size_t n_members);
  void publish(const Key* keys, const int64_t* rows, size_t n);
  RetireResult retire(int64_t row_id, RetireMode mode);
  size_t retire_popped(int64_t* rows, size_t n);

  size_t deferred_rows(int64_t* out, size_t capacity);
  size_t absorb(int64_t* out, size_t capacity, uint64_t* stats,
                uint64_t free_blocks, const int64_t* in_use, size_t n_in_use,
                uint64_t deferred_snapshot);
  uint64_t reserve();
  uint64_t trim_reserve(uint64_t max_reserve);
  void complete_absorb(uint64_t free_blocks, uint64_t* stats);
  bool pending();
  uint64_t refs();
  bool freeze();
  void thaw(bool clear);
};
}  // namespace vllm::peer_l1
