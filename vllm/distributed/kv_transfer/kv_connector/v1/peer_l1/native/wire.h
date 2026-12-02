// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "socket.h"
#include <array>
#include <chrono>
#include <atomic>
#include <exception>
#include <poll.h>
#include <unistd.h>

namespace vllm::peer_l1 {
using Clock = std::chrono::steady_clock;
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
inline constexpr uint64_t kMaxAcquireKeys = 65536;
inline constexpr uint64_t kMaxCleanupKeys = 64;
inline constexpr uint64_t kMaxDescriptionWords = 65536;
// A subscriber that falls further behind is dropped and resynchronized with a
// full snapshot. One large load
// or eviction step can emit tens of thousands of events, so keep room for
// bursts.
inline constexpr uint64_t kMaxDeltaEvents = uint64_t{1} << 20;
// A subscription stream with unsent or partly received data is dropped after
// this long without progress. Both ends serve many streams on one thread, and
// building a large snapshot for one subscriber delays the others; a short limit
// turns that delay into reconnects that each need another snapshot.
inline constexpr auto kSubscriptionStall = std::chrono::seconds(5);
enum Operation : uint64_t {
  Release = 3,
  Cancel = 4,
  Cleanups = 6,
  AcquireExact,
  Hello,
  AcquireLeased,
  Subscribe = 10,
  AcquireDeferred = 11,
  AcquireDeferredLeased,
  Members
};
// Caller/server-thread values, not shared objects. The magic versions the raw
// host-endian ABI; Key is four uint64 words (a 32-byte hash or credential).
struct Request {
  uint64_t magic = 0x4c314f574e455233ULL;
  uint64_t op, epoch, reader, seq, n;
  // Subscribe uses reader=1 for an applied base at (epoch, seq), or 0 when
  // fresh.
  Key credential{};
};
// Server-owned until sent, then caller-owned; n counts int64 payload words.
struct Reply {
  uint64_t epoch, n;
};

inline bool transfer_bytes(int fd, void* data, size_t size, bool send,
                           Clock::time_point deadline) {
  auto* p = static_cast<char*>(data);
  while (size) {
    auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - Clock::now())
                    .count();
    if (left <= 0) return false;
    pollfd descriptor{fd, static_cast<short>(send ? POLLOUT : POLLIN), 0};
    int ready = poll(&descriptor, 1, left);
    if (ready < 0 && errno == EINTR) continue;
    if (ready <= 0) return false;
    auto n = send ? ::send(fd, p, size, MSG_NOSIGNAL | MSG_DONTWAIT)
                  : recv(fd, p, size, MSG_DONTWAIT);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (n <= 0) return false;
    p += n;
    size -= n;
  }
  return true;
}

}  // namespace vllm::peer_l1
