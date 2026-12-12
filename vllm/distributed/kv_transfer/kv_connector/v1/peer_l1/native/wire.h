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
using WireRecord = std::array<uint64_t, 4>;
using PeerKey = WireRecord;
using Credential = WireRecord;

inline bool credentials_match(const Credential& a, const Credential& b) {
  // Accumulate every word even after a mismatch.
  volatile uint64_t difference = 0;
  for (size_t i = 0; i < a.size(); ++i) difference |= a[i] ^ b[i];
  return difference == 0;
}

// The release store publishes the background exception before another thread
// reads it.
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
inline constexpr uint64_t kMaxCleanupRecords =
    64;  // Records per cleanup request.
inline constexpr uint64_t kMaxDescriptorWords =
    65536;  // Words per descriptor reply.
// Subscribers that fall behind the event log need a full snapshot.
inline constexpr uint64_t kMaxDeltaEvents = uint64_t{1} << 20;
// Allow time for another subscriber to build a snapshot before dropping a
// stalled stream.
inline constexpr auto kSubscriptionStall = std::chrono::seconds(5);
enum class Operation : uint64_t {
  Release = 3,        // Finish a grant.
  Cancel = 4,         // Cancel an unsubmitted grant.
  Cleanups = 6,       // Finish a batch of (reader, sequence, consumed) records.
  AcquireExact = 7,   // Pin all requested blocks or return none.
  Hello = 8,          // Read this owner's memory descriptor.
  AcquireLeased = 9,  // Pin with a time-limited lease.
  Subscribe = 10,     // Stream placement changes.
  AcquireDeferred = 11,        // Allow the owner to queue an acquire.
  AcquireDeferredLeased = 12,  // Queue a time-limited acquire.
  Members = 13,                // Read the instance membership.
};

enum class RetireMode : int {
  UnpublishOnly = 0,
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
// A control reply starts with kControlReplyBase minus the admission generation.
// Its second word is kGrantQueued, kGrantGated, or the nonnegative pin window.
inline constexpr size_t kControlReplyWords = 2;
inline constexpr int64_t kControlReplyBase = -3;
inline constexpr int64_t kGrantQueued = -1;
inline constexpr int64_t kGrantGated = -2;
inline int64_t control_reply_head(int64_t generation) {
  return kControlReplyBase - generation;
}

// Host-endian wire fields. Acquires count peer keys and cleanups count records
// in n. Hello and Members supply reply capacity in words. For Subscribe, reader
// indicates an applied base at (epoch, sequence). For grants, (reader,
// sequence) identifies the grant.
struct Request {
  uint64_t magic = 0x4c314f574e455233ULL;
  Operation op;
  uint64_t epoch, reader, sequence, n;
  Credential credential{};
};
struct Reply {
  uint64_t epoch, n;
};

struct Event {
  uint64_t sequence, peer_key_prefix, present;
};
struct Frame {
  // The magic versions this host-endian subscription ABI.
  uint64_t magic = 0x4c31535542534337ULL;
  uint64_t epoch, sequence, n, snapshot, generation, pin_window, capacity;
};

enum class FeedRecord : uint32_t { Frame, Invalidate, Heartbeat };
struct Envelope {
  uint64_t magic = 0x4c31464545443031ULL;
  uint64_t session;
  uint32_t slot;
  FeedRecord kind;
};
static_assert(sizeof(Envelope) == 24);

}  // namespace vllm::peer_l1
