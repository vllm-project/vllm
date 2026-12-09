// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "wire.h"
#include "socket.h"
#include <atomic>
#include <functional>
#include <map>
#include <thread>
#include <system_error>
#include <vector>

namespace vllm::peer_l1 {
// One native I/O thread owns clients_; callbacks lock the owner's shared state.
// Destruction joins that thread before freeing client buffers.
class RpcServer {
 public:
  using Handler = std::function<std::vector<int64_t>(const Request&,
                                                     const std::vector<Key>&)>;
  RpcServer(const char* endpoint, uint64_t epoch, Handler handler,
            const Key& credential, uint64_t pin_cap,
            std::function<void()> maintenance = {})
      : epoch_(epoch),
        credential_(credential),
        key_cap_(std::min(pin_cap, kMaxAcquireKeys)),
        handler_(std::move(handler)),
        maintenance_(std::move(maintenance)) {
    auto addr = address(endpoint);
    family_ = addr.storage.ss_family;
    fd_ = make_listener(addr);
    try {
      thread_ = std::thread([this] { run(); });
    } catch (...) {
      close(fd_);
      throw;
    }
  }
  ~RpcServer() {
    stop_.store(true);
    thread_.join();
    for (auto& [fd, state] : clients_) close(fd);
    close(fd_);
  }

  void check_error() const { error_.check(); }

 private:
  // Confined to the server I/O thread; no per-client mutex is needed.
  static constexpr auto kRequestTimeout = std::chrono::milliseconds(100);
  struct Client {
    Request request{};
    size_t header = 0, body = 0, sent = 0;
    std::vector<Key> keys;
    std::vector<char> response;
    Clock::time_point deadline = Clock::now() + kRequestTimeout;
  };
  bool receive(int fd, Client& c) {
    size_t budget = kIoBudgetBytes;
    if (c.deadline == kNoDeadline) c.deadline = Clock::now() + kRequestTimeout;
    if (!transfer_part(fd, &c.request, sizeof(Request), c.header, budget,
                       recv_some))
      return false;
    if (c.header < sizeof(Request)) return true;
    auto& r = c.request;
    if (r.magic != Request{}.magic || r.credential != credential_) return false;
    uint64_t limit = 0;
    switch (r.op) {
      case Operation::AcquireExact:
      case Operation::AcquireLeased:
      case Operation::AcquireDeferred:
      case Operation::AcquireDeferredLeased:
        limit = key_cap_;
        break;
      case Operation::Cleanups:
        limit = kMaxCleanupKeys;
        break;
      case Operation::Hello:
      case Operation::Members:
        limit = kMaxDescriptionWords;
        break;
      case Operation::Release:
      case Operation::Cancel:
        break;
      default:
        return false;
    }
    if (r.n > limit) return false;
    size_t body_keys =
        r.op == Operation::Hello || r.op == Operation::Members ? 0 : r.n;
    // Authenticate and bound the header before allocating a caller-sized body.
    c.keys.resize(body_keys);
    if (!transfer_part(fd, c.keys.data(), body_keys * sizeof(Key), c.body,
                       budget, recv_some))
      return false;
    if (c.body < body_keys * sizeof(Key)) return true;
    auto rows = (r.epoch == epoch_ || (r.op == Operation::Members && !r.epoch))
                    ? handler_(r, c.keys)
                    : std::vector<int64_t>{};
    Reply reply{epoch_, rows.size()};
    c.response.resize(sizeof(reply) + rows.size() * sizeof(int64_t));
    memcpy(c.response.data(), &reply, sizeof(reply));
    if (!rows.empty())
      memcpy(c.response.data() + sizeof(reply), rows.data(),
             rows.size() * sizeof(int64_t));
    return true;
  }
  bool send_reply(int fd, Client& c) {
    size_t budget = kIoBudgetBytes;
    if (!transfer_part(fd, c.response.data(), c.response.size(), c.sent, budget,
                       send_some))
      return false;
    if (c.sent == c.response.size()) {
      c.header = c.body = c.sent = 0;
      c.response.clear();
      c.deadline = kNoDeadline;
    }
    return true;
  }
  void run() noexcept {
    try {
      while (!stop_.load()) {
        if (maintenance_) maintenance_();
        std::vector<pollfd> ready{{fd_, POLLIN, 0}};
        for (auto& [fd, c] : clients_)
          ready.push_back(
              {fd, static_cast<short>(c.response.empty() ? POLLIN : POLLOUT),
               0});
        if (poll(ready.data(), ready.size(), kPollIntervalMs) < 0) continue;
        for (size_t i = 1; i < ready.size(); ++i) {
          auto event = ready[i];
          auto& c = clients_.at(event.fd);
          bool keep = Clock::now() < c.deadline &&
                      !(event.revents & (POLLERR | POLLHUP | POLLNVAL));
          try {
            if (keep && (event.revents & POLLIN)) keep = receive(event.fd, c);
            if (keep && !c.response.empty()) keep = send_reply(event.fd, c);
          } catch (...) {
            keep = false;
          }
          if (!keep) {
            close(event.fd);
            clients_.erase(event.fd);
          }
        }
        if (ready[0].revents & POLLIN)
          accept_batch(fd_, clients_,
                       [this](int fd) { return no_delay(fd, family_); });
      }
    } catch (...) {
      error_.capture();
    }
  }
  int fd_, family_;
  uint64_t epoch_;
  Key credential_;
  uint64_t key_cap_;
  Handler handler_;
  std::function<void()> maintenance_;
  ThreadError error_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::map<int, Client> clients_;
};
}  // namespace vllm::peer_l1
