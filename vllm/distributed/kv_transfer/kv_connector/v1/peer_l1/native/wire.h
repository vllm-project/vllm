// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include <cstddef>
#include <cstdint>
#include <array>
#include <chrono>
#include <atomic>
#include <exception>

namespace vllm::peer_l1 {
using Key = std::array<uint64_t, 4>;
// One background thread captures once on exit; other threads check after the
// release/acquire flag publishes the exception. No exception pointer is raced.
class ThreadError {
  std::exception_ptr error_;
  std::atomic<bool> failed_{false};

 public:
  void capture() noexcept {
    error_ = std::current_exception();
    failed_.store(true, std::memory_order_release);
  }
  void check() const {
    if (failed_.load(std::memory_order_acquire)) std::rethrow_exception(error_);
  }
};
inline constexpr uint64_t kMaxAcquireKeys = 65536;  // Keys per acquire request.
inline constexpr uint64_t kMaxCleanupKeys = 64;  // Records per cleanup request.
inline constexpr uint64_t kMaxDescriptionWords =
    65536;  // Words per descriptor reply.
// Subscribers that fall behind the event log need a full snapshot.
inline constexpr uint64_t kMaxDeltaEvents = uint64_t{1} << 20;
// A subscription stream with unsent or partly received data is dropped after
// this long without progress. Both ends serve many streams on one thread, and
// building a large snapshot for one subscriber delays the others; a short limit
// turns that delay into reconnects that each need another snapshot.
inline constexpr auto kSubscriptionStall = std::chrono::seconds(5);
enum class Operation : uint64_t {
  Release = 3,           // Finish a grant.
  Cancel = 4,            // Cancel an unsubmitted grant.
  Cleanups = 6,          // Finish a batch of (reader, seq, consumed) records.
  AcquireExact = 7,      // Pin all keys or return no rows.
  Hello = 8,             // Read this owner's memory description.
  AcquireLeased = 9,     // Pin with a time-limited lease.
  Subscribe = 10,        // Stream placement changes.
  AcquireDeferred = 11,  // Allow the owner to queue an acquire.
  AcquireDeferredLeased = 12,  // Queue a time-limited acquire.
  Members = 13,                // Read the instance membership.
};

enum class RetireMode : int {
  AliasesOnly = 0,
  Withhold = 1,
  AdoptReference = 2
};
enum class RetireResult : int { Free = 0, Pinned = 1, TakeReference = 2 };
enum class AbsorbAction : int64_t {
  None = 0,
  Touch = 1,
  Free = 2,
  ReturnWithheld = 3,
  FreeServed = 4
};
inline constexpr int64_t kRpcFailed = -1;
inline constexpr int64_t kRpcEpochChanged = -2;
inline constexpr uint64_t kCleanupConsumed = 1;
// A control reply has a generation word followed by a detail or a busy pin
// window.
inline constexpr size_t kControlReplyWords = 2;
inline constexpr int64_t kControlReplyBase = -3;
inline constexpr int64_t kGrantQueued = -1;
inline constexpr int64_t kGrantGated = -2;
inline int64_t control_reply_head(int64_t generation) {
  return kControlReplyBase - generation;
}

// Host-endian wire fields. Acquires and cleanups count keys in n; Hello and
// Members supply reply capacity in words. For Subscribe, reader indicates an
// applied base at (epoch, seq). For grants, (reader, seq) identifies the grant.
struct Request {
  uint64_t magic = 0x4c314f574e455233ULL;
  Operation op;
  uint64_t epoch, reader, seq, n;
  Key credential{};
};
// Server-owned until sent, then caller-owned; n counts int64 payload words.
struct Reply {
  uint64_t epoch, n;
};

struct Event {
  uint64_t seq, key, present;
};
// Subscription-thread frame, populated from an owner-mutex snapshot.
struct Frame {
  // The magic versions this host-endian subscription ABI.
  uint64_t magic = 0x4c31535542534337ULL;
  uint64_t epoch, seq, n, snapshot, generation, window, capacity;
};

}  // namespace vllm::peer_l1
