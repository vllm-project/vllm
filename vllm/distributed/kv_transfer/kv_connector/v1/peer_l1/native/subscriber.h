// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "socket.h"
#include "wire.h"
#include <map>
#include <vector>

namespace vllm::peer_l1 {
struct SubscriberSocket {
  Request request{};
  size_t received = 0;
  Clock::time_point progress = Clock::now();

  bool send(int fd, const void* data, size_t bytes, size_t& offset,
            size_t& budget) {
    auto before = offset;
    bool ok = transfer_part(fd, static_cast<const char*>(data), bytes, offset,
                            budget, send_some);
    if (offset != before) progress = Clock::now();
    return ok;
  }
};

template <class Client>
struct Subscribers : std::map<int, Client> {
  ~Subscribers() {
    for (auto& [fd, client] : *this) close(fd);
  }
  void descriptors(int listener, std::vector<pollfd>& ready) {
    ready.push_back({listener, POLLIN, 0});
    for (auto& [fd, client] : *this)
      ready.push_back(
          {fd,
           static_cast<short>(client.received < sizeof(Request)
                                  ? POLLIN
                                  : (client.pending() ? POLLOUT : 0)),
           0});
  }
  template <class Service>
  void service(const std::vector<pollfd>& ready, size_t count,
               const Credential& credential, Service service_client) {
    if (ready[0].revents & POLLIN)
      accept_batch(ready[0].fd, *this, [](int) { return true; });
    for (size_t i = 1; i < count; ++i) {
      auto fd = ready[i].fd;
      auto& client = this->at(fd);
      bool keep = !(ready[i].revents & (POLLERR | POLLHUP | POLLNVAL));
      try {
        if (keep && client.received < sizeof(Request)) {
          auto& req = client.request;
          size_t budget = sizeof(req);
          keep = transfer_part(fd, &req, sizeof(req), client.received, budget,
                               recv_some);
          if (budget < sizeof(req)) client.progress = Clock::now();
          if (client.received == sizeof(req))
            keep = req.magic == Request{}.magic &&
                   req.op == Operation::Subscribe && !req.n &&
                   req.reader <= 1 && (req.reader || !req.sequence) &&
                   credentials_match(req.credential, credential);
        }
        if (keep && client.received == sizeof(Request))
          keep = service_client(fd, client);
        if ((client.received < sizeof(Request) || client.pending()) &&
            Clock::now() - client.progress > kSubscriptionStall)
          keep = false;
      } catch (...) {
        keep = false;
      }
      if (!keep) {
        close(fd);
        this->erase(fd);
      }
    }
  }
};
}  // namespace vllm::peer_l1
