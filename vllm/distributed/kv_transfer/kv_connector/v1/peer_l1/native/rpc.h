// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "wire.h"
#include "socket.h"
#include <map>
#include <memory>

namespace vllm::peer_l1 {
// Each calling thread caches its own connections and resets inherited
// descriptors after fork.
class TcpConnection {
 public:
  int fd = -1;
  pid_t process = getpid();
  ~TcpConnection() { reset(); }
  void reset() {
    if (fd >= 0) close(fd);
    fd = -1;
    process = getpid();
  }
};

inline TcpConnection& connection(const char* endpoint) {
  thread_local std::map<std::string, std::unique_ptr<TcpConnection>> cache;
  auto found = cache.find(endpoint);
  if (found == cache.end()) {
    // Bound idle descriptors when a resolver visits many replaced owners.
    if (cache.size() >= 128) cache.erase(cache.begin());
    found = cache.emplace(endpoint, std::make_unique<TcpConnection>()).first;
  }
  auto& result = *found->second;
  if (result.process != getpid()) result.reset();
  return result;
}

// Return the reply size in words or an RPC failure code. Connect, send and
// receive share a single deadline.
inline int64_t rpc(const char* endpoint, Request request,
                   const WireRecord* records, int64_t* out, int timeout_ms,
                   bool* owner_absent = nullptr) {
  SocketAddress addr;
  try {
    addr = address(endpoint);
  } catch (const std::exception&) {
    return kRpcFailed;
  }
  auto* cached =
      addr.storage.ss_family == AF_UNIX ? nullptr : &connection(endpoint);
  auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  if (cached && cached->fd >= 0) {
    // An idle request/reply socket has nothing to read.
    pollfd descriptor{cached->fd, POLLIN, 0};
    if (poll(&descriptor, 1, 0) != 0) cached->reset();
  }
  int fd = cached ? cached->fd : -1;
  bool fresh = fd < 0;
  if (fresh)
    fd = socket(addr.storage.ss_family,
                SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0) return kRpcFailed;
  int64_t result = kRpcFailed;
  bool connected = !fresh;
  if (fresh && no_delay(fd, addr.storage.ss_family)) {
    connected = connect(fd, addr.data(), addr.length) == 0;
    if (!connected) {
      if (owner_absent && addr.storage.ss_family == AF_UNIX &&
          errno == ECONNREFUSED)
        *owner_absent = true;
      connected = errno == EINPROGRESS;
    }
  }
  if (connected && !same_user(fd, addr.storage.ss_family)) {
    connected = false;
    if (owner_absent) *owner_absent = true;
  }
  if (connected) {
    Reply reply{};
    if (transfer_bytes(fd, &request, sizeof(request), true, deadline) &&
        transfer_bytes(
            fd, const_cast<WireRecord*>(records),
            (request.op == Operation::Hello || request.op == Operation::Members
                 ? 0
                 : request.n * sizeof(WireRecord)),
            true, deadline) &&
        transfer_bytes(fd, &reply, sizeof(reply), false, deadline)) {
      if (reply.epoch != request.epoch &&
          !(request.op == Operation::Members && !request.epoch))
        result = kRpcEpochChanged;
      else if (reply.n <=
                   std::max<uint64_t>(
                       request.n,
                       request.op == Operation::AcquireExact ||
                               request.op == Operation::AcquireLeased ||
                               request.op == Operation::AcquireDeferred ||
                               request.op == Operation::AcquireDeferredLeased
                           ? kControlReplyWords
                           : 0) &&
               transfer_bytes(fd, out, reply.n * sizeof(int64_t), false,
                              deadline))
        result = reply.n;
    }
  }
  if (cached) {
    cached->fd = fd;
    // A failed/partial reply cannot be reused as the next RPC's frame.
    if (result < 0) cached->reset();
  } else {
    close(fd);
  }
  return result;
}

}  // namespace vllm::peer_l1
