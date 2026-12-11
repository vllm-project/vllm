// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "socket.h"
#include "wire.h"
#include <optional>
#include <vector>

namespace vllm::peer_l1 {
struct Cursor {
  uint64_t epoch, limit;
  std::optional<uint64_t> sequence;
};

enum class FrameResult { Partial, Complete, Invalid, EpochChanged };

struct FrameDecoder {
  Frame frame{};
  std::vector<Event> events;
  size_t header = 0, body = 0;

  FrameResult read(int fd, size_t& budget, const Cursor& cursor) {
    if (header < sizeof(Frame)) {
      if (!transfer_part(fd, &frame, sizeof(Frame), header, budget, recv_some))
        return FrameResult::Invalid;
      if (header < sizeof(Frame)) return FrameResult::Partial;
      if (frame.magic != Frame{}.magic) return FrameResult::Invalid;
      if (frame.epoch != cursor.epoch) return FrameResult::EpochChanged;
      if (frame.snapshot > 1 ||
          frame.n > (frame.snapshot ? cursor.limit : kMaxDeltaEvents) ||
          frame.n > events.max_size())
        return FrameResult::Invalid;
      events.resize(frame.n);
    }
    auto bytes = events.size() * sizeof(Event);
    if (!transfer_part(fd, events.data(), bytes, body, budget, recv_some))
      return FrameResult::Invalid;
    if (body < bytes) return FrameResult::Partial;
    uint64_t seq = cursor.sequence.value_or(0);
    if (!frame.snapshot && (!cursor.sequence || frame.sequence < seq ||
                            frame.sequence - seq != frame.n))
      return FrameResult::Invalid;
    for (const auto& event : events) {
      if (frame.snapshot
              ? event.sequence != frame.sequence || event.present != 1
              : event.sequence != ++seq || event.present > 1)
        return FrameResult::Invalid;
    }
    header = body = 0;
    return FrameResult::Complete;
  }
};

class Subscription {
  static constexpr auto kReconnectDelay = std::chrono::milliseconds(50);
  static constexpr auto kHeartbeatTimeout = std::chrono::seconds(2);
  std::string endpoint_;
  int fd_ = -1;
  size_t sent_ = 0;
  bool partial_ = false;
  Clock::time_point retry_{}, progress_{};

 public:
  Request request{};
  Subscription() = default;
  Subscription(const Subscription&) = delete;
  ~Subscription() {
    if (fd_ >= 0) close(fd_);
  }
  void configure(std::string endpoint, uint64_t epoch, const Credential* auth) {
    endpoint_ = std::move(endpoint);
    request.op = Operation::Subscribe;
    request.epoch = epoch;
    if (auth) request.credential = *auth;
  }
  pollfd descriptor() {
    if (fd_ < 0 && Clock::now() >= retry_) {
      try {
        auto addr = address(endpoint_.c_str());
        fd_ = socket(addr.storage.ss_family,
                     SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd_ < 0 ||
            (connect(fd_, addr.data(), addr.length) && errno != EINPROGRESS) ||
            !same_user(fd_, addr.storage.ss_family))
          disconnect();
      } catch (...) {
        disconnect();
      }
      progress_ = Clock::now();
    }
    return {fd_, static_cast<short>(sent_ < sizeof(Request) ? POLLOUT : POLLIN),
            0};
  }
  void disconnect() {
    if (fd_ >= 0) close(fd_);
    fd_ = -1;
    sent_ = 0;
    partial_ = false;
    retry_ = Clock::now() + kReconnectDelay;
  }
  template <class Receive>
  bool service(short revents, Receive receive, bool heartbeat = false) {
    if (fd_ < 0) return true;
    size_t budget = kIoBudgetBytes;
    if (revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
    if ((revents & POLLOUT) && !transfer_part(fd_, &request, sizeof(request),
                                              sent_, budget, send_some))
      return false;
    if ((revents & POLLIN) && !receive(fd_, budget, partial_)) return false;
    if (budget < kIoBudgetBytes) progress_ = Clock::now();
    if (heartbeat && Clock::now() - progress_ > kHeartbeatTimeout) return false;
    return (sent_ == sizeof(Request) && !partial_) ||
           Clock::now() - progress_ <= kSubscriptionStall;
  }
};

struct OwnerSubscription {
  Subscription socket;
  FrameDecoder decoder;

  template <class Apply, class Invalidate>
  void service(short revents, Cursor& cursor, bool resume, Apply apply,
               Invalidate invalidate) {
    bool keep = false;
    try {
      keep =
          socket.service(revents, [&](int fd, size_t& budget, bool& partial) {
            while (budget) {
              auto result = decoder.read(fd, budget, cursor);
              if (result == FrameResult::EpochChanged && resume) invalidate();
              if (result == FrameResult::Partial) {
                partial = decoder.header != 0;
                return true;
              }
              if (result != FrameResult::Complete ||
                  !apply(decoder.frame, decoder.events))
                return false;
              cursor.sequence = decoder.frame.sequence;
              partial = false;
            }
            return true;
          });
    } catch (...) {
      if (!resume) throw;
    }
    if (keep) return;
    if (!resume) invalidate();
    socket.disconnect();
    socket.request.reader = cursor.sequence.has_value();
    socket.request.sequence = cursor.sequence.value_or(0);
    decoder.header = decoder.body = 0;
  }
};
}  // namespace vllm::peer_l1
