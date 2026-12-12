// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/un.h>

#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <system_error>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vllm::peer_l1 {
struct SocketAddress {
  sockaddr_storage storage{};
  socklen_t length;

  sockaddr* data() { return reinterpret_cast<sockaddr*>(&storage); }
};

inline SocketAddress address(const char* endpoint) {
  std::string value(endpoint);
  SocketAddress result;
  if (value.rfind("tcp://", 0) != 0) {
    if (value.rfind("unix:", 0) == 0) value.erase(0, 5);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (value.empty() || value.size() + 1 >= sizeof(addr.sun_path))
      throw std::invalid_argument(
          "Peer L1 Unix endpoint name is empty or too long.");
    memcpy(addr.sun_path + 1, value.data(), value.size());
    result.length = offsetof(sockaddr_un, sun_path) + 1 + value.size();
    memcpy(&result.storage, &addr, result.length);
    return result;
  }
  auto separator = value.rfind(':');
  if (separator == std::string::npos || separator < 6)
    throw std::invalid_argument(
        "Peer L1 TCP endpoints require an IP address and a port.");
  auto host = value.substr(6, separator - 6);
  auto port_text = value.substr(separator + 1);
  unsigned port = 0;
  auto parsed = std::from_chars(port_text.data(),
                                port_text.data() + port_text.size(), port);
  if (parsed.ec != std::errc{} ||
      parsed.ptr != port_text.data() + port_text.size() || port > 65535)
    throw std::invalid_argument(
        "Peer L1 TCP port must be an integer from 0 to 65535.");
  if (host.size() > 2 && host.front() == '[' && host.back() == ']') {
    host = host.substr(1, host.size() - 2);
    sockaddr_in6 addr{};
    addr.sin6_family = AF_INET6;
    addr.sin6_port = htons(port);
    if (inet_pton(AF_INET6, host.c_str(), &addr.sin6_addr) != 1)
      throw std::invalid_argument(
          "Peer L1 TCP endpoint has an invalid IPv6 address.");
    result.length = sizeof(addr);
    memcpy(&result.storage, &addr, sizeof(addr));
  } else {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1)
      throw std::invalid_argument(
          "Peer L1 TCP endpoints require a numeric IP address.");
    result.length = sizeof(addr);
    memcpy(&result.storage, &addr, sizeof(addr));
  }
  return result;
}

inline bool no_delay(int fd, int family) {
  int one = 1;
  return family == AF_UNIX ||
         setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0;
}

inline std::string subscription_endpoint(const std::string& endpoint) {
  if (endpoint.rfind("tcp://", 0) != 0) return endpoint + ".sub";
  auto addr = address(endpoint.c_str());
  unsigned port =
      addr.storage.ss_family == AF_INET6
          ? ntohs(reinterpret_cast<sockaddr_in6*>(&addr.storage)->sin6_port)
          : ntohs(reinterpret_cast<sockaddr_in*>(&addr.storage)->sin_port);
  if (!port || port == 65535)
    throw std::invalid_argument(
        "Peer L1 TCP control port must be between 1 and 65534.");
  return endpoint.substr(0, endpoint.rfind(':') + 1) + std::to_string(port + 1);
}

using Clock = std::chrono::steady_clock;
inline constexpr auto kNoDeadline = Clock::time_point::max();
inline constexpr int kWaitIndefinitely = -1;
inline constexpr size_t kIoBudgetBytes = 256 * 1024;
inline constexpr size_t kMaxClients = 1024;
inline constexpr size_t kAcceptBatch = 16;
inline constexpr int kListenBacklog = 128;
inline constexpr int kPollIntervalMs = 10;

inline bool same_user(int fd, int family) {
  if (family != AF_UNIX) return true;
  ucred peer{};
  socklen_t size = sizeof(peer);
  return getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) == 0 &&
         size == sizeof(peer) && peer.uid == geteuid();
}

inline int make_listener(SocketAddress addr) {
  int family = addr.storage.ss_family;
  int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0)
    throw std::system_error(errno, std::generic_category(),
                            "Peer L1 could not create the listener socket");
  int one = 1;
  if ((family != AF_UNIX &&
       setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one))) ||
      bind(fd, addr.data(), addr.length) || listen(fd, kListenBacklog)) {
    int error = errno;
    close(fd);
    throw std::system_error(error, std::generic_category(),
                            "Peer L1 could not set up the listener socket");
  }
  return fd;
}

template <class Clients, class Configure>
void accept_batch(int listener, Clients& clients, Configure configure) {
  for (size_t i = 0; i < kAcceptBatch; ++i) {
    sockaddr_storage peer{};
    socklen_t length = sizeof(peer);
    int fd = accept4(listener, reinterpret_cast<sockaddr*>(&peer), &length,
                     SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) break;
    if (!same_user(fd, peer.ss_family) || clients.size() >= kMaxClients ||
        !configure(fd)) {
      close(fd);
      continue;
    }
    try {
      clients.try_emplace(fd);
    } catch (...) {
      close(fd);
      throw;
    }
  }
}

inline void signal_eventfd(int fd) noexcept {
  uint64_t one = 1;
  while (write(fd, &one, sizeof(one)) < 0 && errno == EINTR) {
  }
}

// Return bytes transferred, zero to retry, or -1 on closure or failure.
inline ssize_t io_result(ssize_t n) {
  if (n > 0) return n;
  return n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
             ? 0
             : -1;
}
inline ssize_t recv_some(int fd, void* data, size_t size) {
  return io_result(recv(fd, data, size, MSG_DONTWAIT));
}
inline ssize_t send_some(int fd, const void* data, size_t size) {
  return io_result(send(fd, data, size, MSG_NOSIGNAL | MSG_DONTWAIT));
}

template <class Buffer, class Transfer>
bool transfer_part(int fd, Buffer* data, size_t size, size_t& offset,
                   size_t& budget, Transfer transfer) {
  using Byte = std::conditional_t<std::is_const_v<Buffer>, const char, char>;
  while (offset < size && budget) {
    auto n = transfer(fd, reinterpret_cast<Byte*>(data) + offset,
                      std::min(size - offset, budget));
    if (n == 0 && errno == EINTR) continue;
    if (n == 0) return true;
    if (n < 0) return false;
    offset += n;
    budget -= n;
  }
  return true;
}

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
    auto n = send ? send_some(fd, p, size) : recv_some(fd, p, size);
    if (n == 0) continue;
    if (n < 0) return false;
    p += n;
    size -= n;
  }
  return true;
}

}  // namespace vllm::peer_l1
