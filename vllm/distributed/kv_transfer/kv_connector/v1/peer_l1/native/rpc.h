// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "wire.h"
#include "socket.h"

namespace vllm::peer_l1 {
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
  int fd = socket(addr.storage.ss_family,
                  SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0) return kRpcFailed;
  auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  int64_t result = kRpcFailed;
  bool connected = connect(fd, addr.data(), addr.length) == 0;
  if (!connected) {
    if (owner_absent && errno == ECONNREFUSED) *owner_absent = true;
    connected = errno == EINPROGRESS;
  }
  if (connected && !same_user(fd)) {
    connected = false;
    if (owner_absent) *owner_absent = true;
  }
  if (connected) {
    Reply reply{};
    if (transfer_bytes(fd, &request, sizeof(request), true, deadline) &&
        transfer_bytes(fd, const_cast<WireRecord*>(records),
                       request.n * sizeof(WireRecord), true, deadline) &&
        transfer_bytes(fd, &reply, sizeof(reply), false, deadline)) {
      if (reply.epoch != request.epoch)
        result = kRpcEpochChanged;
      else if (reply.n <= std::max<uint64_t>(
                              request.n,
                              request.op == Operation::AcquireExact ||
                                      request.op == Operation::AcquireDeferred
                                  ? kControlReplyWords
                                  : 0) &&
               transfer_bytes(fd, out, reply.n * sizeof(int64_t), false,
                              deadline))
        result = reply.n;
    }
  }
  close(fd);
  return result;
}

}  // namespace vllm::peer_l1
