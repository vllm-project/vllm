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
// A grant authorizes a reader to copy blocks. A pin prevents source block
// reuse, and a lease limits the lifetime of a grant. Absorb reconciles pins
// with the pool. A withheld block stays out of the free queue while pinned.
// The reserve leaves room for new pins. Quarantine holds destination blocks
// on the reader until a failed read has drained.
class RpcServer;
class SubscriptionServer;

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
  friend class SubscriptionServer;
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
    uint64_t pins = 0;             // Outstanding grants that hold this block.
    bool absorbed = false;         // The pool holds a reference for the pins.
    bool withheld = false;         // Popped from the free queue while pinned.
    bool in_pin_window = false;    // Newly pinned since the last absorb.
    bool dirty = false;            // Queued for the next absorb.
    bool is_protected = false;     // Charged against the protected block limit.
    bool release_pending = false;  // Waiting for the pool to apply a release.
    bool served = false;  // A reader consumed this block while it was cached.
    // Directory entries that resolve to this block.
    std::vector<PeerKey> peer_keys;
  };
  // Changes to directory, grant, admission and publication state require
  // mutex_.
  std::mutex mutex_;
  // Pin and publication state indexed by block ID.
  std::vector<BlockState> blocks_;
  // Maps published peer keys to local block IDs.
  FlatMap<PeerKey, int64_t, PeerKeyHash> directory_;
  // Outstanding grants indexed by reader and sequence.
  std::map<GrantId, Grant> grants_;
  // Last finished sequence for each reader.
  std::map<uint64_t, uint64_t> completed_;

  // Leased grants ordered by expiry.
  std::set<std::pair<Clock::time_point, GrantId>> expirations_;

  // Blocks whose pool references need reconciliation.
  std::vector<int64_t> dirty_;
  // Blocks counted towards this admission interval.
  std::vector<int64_t> pin_window_block_ids_;

  // Number of published peer keys with each 64-bit prefix.
  std::map<uint64_t, size_t> peer_key_prefix_counts_;
  static constexpr size_t kEventChunkSize = 64;
  using EventChunk = std::array<Event, kEventChunkSize>;
  // Placement changes retained for subscribers.
  std::deque<std::shared_ptr<EventChunk>> events_;
  // Absolute index of the oldest event chunk.
  uint64_t first_chunk_ = 0;

  // Identifies this owner incarnation.
  uint64_t epoch_;
  // Maximum outstanding pin references.
  uint64_t pin_cap_;
  // Configured maximum pin window.
  uint64_t max_pin_window_;
  // Maximum new block pins before the next absorb.
  uint64_t pin_window_;
  // Previously unabsorbed blocks first pinned since the last absorb.
  uint64_t num_newly_pinned_blocks_ = 0;
  // Free blocks withheld since the last absorb.
  uint64_t num_withheld_blocks_ = 0;
  // Maximum blocks charged for lending and reserve.
  uint64_t protected_cap_;
  // Distinct blocks charged for lending.
  uint64_t num_protected_blocks_ = 0;
  // Charges to release after the pool applies absorb actions.
  std::vector<int64_t> pending_protection_releases_;
  // Whether new grants may be admitted.
  bool gate_open_ = true;
  // Per-block publication flags followed by the deferred-grants-queued byte.
  uint8_t* published_;
  // Last placement event sent to the log.
  uint64_t event_sequence_ = 0;
  // Total outstanding pin references.
  uint64_t refs_ = 0;
  // Admission revision advertised to readers.
  int64_t generation_ = 0;
  // Counters and gauges returned to the scheduler.
  std::array<uint64_t, OwnerStatCount> stats_{};
  // Total peer keys waiting in deferred requests.
  uint64_t num_queued_peer_keys_ = 0;
  // Last assigned deferred request number.
  uint64_t deferred_serial_ = 0;
  // Stops new grants during a cache reset.
  bool frozen_ = false;

  // Lifetime of a leased grant in milliseconds.
  int lease_ms_;
  // Signals pending work to the scheduler.
  int wake_;
  // Maximum retained event history.
  size_t log_capacity_;

  // Serialized memory descriptor returned by Hello.
  std::vector<int64_t> descriptor_;
  // Serialized instance membership returned by Members.
  std::vector<int64_t> members_;
  // Authenticates control and subscription requests.
  Credential credential_{};

  // Serves grant and cleanup RPCs.
  std::unique_ptr<RpcServer> server_;
  // Streams placement and admission updates.
  std::unique_ptr<SubscriptionServer> subscriptions_;
  static constexpr uint64_t kUnlimited = std::numeric_limits<uint64_t>::max();
  static constexpr uint64_t kUnknownFreeBlocks =
      std::numeric_limits<uint64_t>::max();

  bool has_protected_cap() const { return protected_cap_ != kUnlimited; }
  inline bool fits_protected_cap_locked(uint64_t extra, uint64_t reserve) const;
  inline uint64_t desired_pin_window_locked(uint64_t num_free_blocks) const;
  inline void update_protection_stats_locked();
  inline void protect_locked(BlockState& block);
  inline void unprotect_locked(BlockState& block);

  inline void changed_locked(int64_t block_id);
  inline void event_locked(const PeerKey& peer_key, bool present);
  uint8_t& deferred_pending_flag_locked() { return published_[blocks_.size()]; }
  inline void finish_locked(GrantId id, bool consumed = false);
  void expire();
  std::vector<int64_t> dispatch(const Request& request,
                                const std::vector<WireRecord>& records);

  std::optional<OwnerStat> deferred_rejection_locked(
      const Grant& grant, size_t found, size_t unique, uint64_t cost,
      uint64_t free_block_budget,
      uint64_t num_additional_protected_blocks) const;
  inline RetireResult retire_locked(int64_t block_id, RetireMode mode);

 public:
  Owner(const char* endpoint, uint64_t epoch, size_t num_blocks,
        uint64_t pin_cap, uint64_t pin_window, int lease_ms,
        size_t log_capacity, uint64_t initial_pin_window, uint8_t* published,
        const Credential* credential, int64_t (*clock_ns)() = nullptr,
        uint64_t protected_cap = kUnlimited);
  ~Owner();
  void check_error() const;
  int wake_fd() const { return wake_; }
  void gate(bool open);
  void set_descriptors(const int64_t* descriptor, size_t descriptor_words,
                       const int64_t* members, size_t n_members);
  void publish(const PeerKey* peer_keys, const int64_t* block_ids, size_t n);
  RetireResult retire(int64_t block_id, RetireMode mode);
  size_t retire_popped(int64_t* block_ids, size_t n);

  size_t deferred_block_ids(int64_t* out, size_t capacity);
  // Write (action, block ID) pairs and return the number of output words.
  size_t absorb(int64_t* out, size_t capacity, uint64_t* stats,
                uint64_t num_free_blocks, const int64_t* in_use,
                size_t n_in_use, uint64_t deferred_snapshot);
  uint64_t reserve();
  uint64_t trim_reserve(uint64_t max_reserve);
  void complete_absorb(uint64_t num_free_blocks, uint64_t* stats);
  bool pending();
  uint64_t refs();
  bool freeze();
  void thaw(bool clear);
};
}  // namespace vllm::peer_l1
