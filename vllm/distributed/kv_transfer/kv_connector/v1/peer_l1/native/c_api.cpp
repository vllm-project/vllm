// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "replica.h"
#include "relay.h"
#include "owner.h"
#include "cleanup_queue.h"
#include "rpc.h"
#include <exception>
#include <cstdio>
namespace {
thread_local char last_error[512]{};
template <class F>
int64_t checked(F&& fn) noexcept {
  try {
    return fn();
  } catch (const std::exception& e) {
    std::snprintf(last_error, sizeof(last_error), "%s", e.what());
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error),
                  "Peer L1 native code raised an unknown exception.");
  }
  return -1;
}
template <class T>
T* handle(void* pointer) {
  if (!pointer) throw std::invalid_argument("Peer L1 handle is closed.");
  auto* result = static_cast<T*>(pointer);
  result->check_error();
  return result;
}
}  // namespace
using namespace vllm::peer_l1;
extern "C" {
const char* l1_owner_error() noexcept { return last_error; }
const char* l1_owner_stat_schema() noexcept { return owner_stat_schema; }
int64_t l1_owner_start(const char* endpoint, uint64_t epoch,
                       uint64_t num_blocks, uint64_t pin_cap,
                       uint64_t pin_window, int lease_ms, uint64_t log_capacity,
                       uint64_t initial_pin_window, uint8_t* published,
                       const Credential* credential, int64_t (*clock_ns)(),
                       uint64_t protected_cap) noexcept {
  return checked([&] {
    return reinterpret_cast<int64_t>(
        new Owner(endpoint, epoch, num_blocks, pin_cap, pin_window, lease_ms,
                  log_capacity, initial_pin_window, published, credential,
                  clock_ns, protected_cap));
  });
}
int64_t l1_owner_stop(void* owner) noexcept {
  return checked([&] {
    delete static_cast<Owner*>(owner);
    return 0;
  });
}
int64_t l1_owner_gate(void* owner, int open) noexcept {
  return checked([&] {
    handle<Owner>(owner)->gate(open);
    return 0;
  });
}
int64_t l1_owner_set_descriptors(void* owner, const int64_t* descriptor,
                                 size_t descriptor_words,
                                 const int64_t* members,
                                 size_t n_members) noexcept {
  return checked([&] {
    handle<Owner>(owner)->set_descriptors(descriptor, descriptor_words, members,
                                          n_members);
    return 0;
  });
}
int64_t l1_owner_publish(void* owner, const PeerKey* peer_keys,
                         const int64_t* block_ids, size_t n) noexcept {
  return checked([&] {
    handle<Owner>(owner)->publish(peer_keys, block_ids, n);
    return 0;
  });
}
int64_t l1_owner_retire(void* owner, int64_t block_id, int mode) noexcept {
  return checked([&] {
    return static_cast<int>(
        handle<Owner>(owner)->retire(block_id, static_cast<RetireMode>(mode)));
  });
}
int64_t l1_owner_retire_popped(void* owner, int64_t* block_ids,
                               size_t n) noexcept {
  return checked(
      [&] { return handle<Owner>(owner)->retire_popped(block_ids, n); });
}
int64_t l1_owner_absorb(void* owner, int64_t* out, size_t out_capacity,
                        uint64_t* stats, uint64_t num_free_blocks,
                        const int64_t* in_use, size_t n_in_use,
                        uint64_t deferred_snapshot) noexcept {
  return checked([&] {
    return handle<Owner>(owner)->absorb(out, out_capacity, stats,
                                        num_free_blocks, in_use, n_in_use,
                                        deferred_snapshot);
  });
}
int64_t l1_owner_deferred_block_ids(void* owner, int64_t* out,
                                    size_t n) noexcept {
  return checked(
      [&] { return handle<Owner>(owner)->deferred_block_ids(out, n); });
}
int64_t l1_owner_reserve(void* owner) noexcept {
  return checked([&] { return handle<Owner>(owner)->reserve(); });
}
int64_t l1_owner_trim_reserve(void* owner, uint64_t max_reserve) noexcept {
  return checked(
      [&] { return handle<Owner>(owner)->trim_reserve(max_reserve); });
}
int64_t l1_owner_complete_absorb(void* owner, uint64_t num_free_blocks,
                                 uint64_t* stats) noexcept {
  return checked([&] {
    handle<Owner>(owner)->complete_absorb(num_free_blocks, stats);
    return 0;
  });
}
int64_t l1_owner_pending(void* owner) noexcept {
  return checked([&] { return handle<Owner>(owner)->pending(); });
}
int64_t l1_owner_refs(void* owner) noexcept {
  return checked([&] { return handle<Owner>(owner)->refs(); });
}
int64_t l1_owner_wake_fd(void* owner) noexcept {
  return checked([&] { return handle<Owner>(owner)->wake_fd(); });
}
int64_t l1_owner_freeze(void* owner) noexcept {
  return checked([&] { return handle<Owner>(owner)->freeze(); });
}
int64_t l1_owner_thaw(void* owner, int clear) noexcept {
  return checked([&] {
    handle<Owner>(owner)->thaw(clear);
    return 0;
  });
}
int64_t l1_replica_start(const char* const* endpoints, const uint64_t* epochs,
                         const uint64_t* peer_key_limits, size_t n,
                         const Credential* credential) noexcept {
  return checked([&] {
    return reinterpret_cast<int64_t>(
        new Replica(endpoints, epochs, peer_key_limits, n, credential));
  });
}
int64_t l1_feed_replica_start(const char* endpoint, uint64_t session,
                              const uint64_t* epochs, const uint64_t* limits,
                              size_t n, const Credential* credential,
                              const int64_t* mapping,
                              size_t peer_count) noexcept {
  return checked([&] {
    if (!credential)
      throw std::invalid_argument("Peer L1 feed requires a credential.");
    return reinterpret_cast<int64_t>(new Replica(
        endpoint, session, epochs, limits, n, credential, mapping, peer_count));
  });
}
int64_t l1_relay_start(const char* endpoint, const char* const* owners,
                       const uint64_t* epochs, const uint64_t* limits, size_t n,
                       const Credential* credential, size_t backlog,
                       uint64_t* session) noexcept {
  return checked([&] {
    if (!credential || !session || n > UINT32_MAX || !backlog)
      throw std::invalid_argument("Invalid Peer L1 relay configuration.");
    auto* relay =
        new Relay(endpoint, owners, epochs, limits, n, credential, backlog);
    *session = relay->session();
    return reinterpret_cast<int64_t>(relay);
  });
}
int64_t l1_relay_check(void* relay) noexcept {
  return checked([&] {
    handle<Relay>(relay);
    return 0;
  });
}
int64_t l1_relay_stop(void* relay) noexcept {
  return checked([&] {
    std::unique_ptr<Relay> service(static_cast<Relay*>(relay));
    if (service) {
      service->stop();
      service->check_error();
    }
    return 0;
  });
}
int64_t l1_replica_stop(void* replica) noexcept {
  return checked([&] {
    delete static_cast<Replica*>(replica);
    return 0;
  });
}
int64_t l1_replica_take_feed_frames(void* replica) noexcept {
  return checked([&] { return handle<Replica>(replica)->take_feed_frames(); });
}
int64_t l1_replica_take_invalidations(void* replica, int64_t* out) noexcept {
  return checked(
      [&] { return handle<Replica>(replica)->take_invalidations(out); });
}
int64_t l1_replica_generation(void* replica, size_t peer) noexcept {
  return checked([&] { return handle<Replica>(replica)->generation(peer); });
}
int64_t l1_replica_pin_window(void* replica, size_t peer) noexcept {
  return checked([&] { return handle<Replica>(replica)->pin_window(peer); });
}
int64_t l1_replica_capacity(void* replica, size_t peer) noexcept {
  return checked([&] { return handle<Replica>(replica)->capacity(peer); });
}
int64_t l1_replica_query(void* replica, const uint64_t* peer_key_prefixes,
                         size_t n, uint8_t* out) noexcept {
  return checked([&] {
    handle<Replica>(replica)->query(peer_key_prefixes, n, out);
    return 0;
  });
}
int64_t l1_replica_first_misses(void* replica,
                                const uint64_t* peer_key_prefixes,
                                const int64_t* starts, size_t n, uint64_t alive,
                                int64_t* out) noexcept {
  return checked([&] {
    handle<Replica>(replica)->first_misses(peer_key_prefixes, starts, n, alive,
                                           out);
    return 0;
  });
}
int64_t l1_replica_query_any(void* replica, const uint64_t* peer_key_prefixes,
                             size_t n, uint8_t* out) noexcept {
  return checked([&] {
    return handle<Replica>(replica)->try_query_any(peer_key_prefixes, n, out)
               ? 1
               : 0;
  });
}
int64_t l1_owner_rpc(const char* endpoint, uint64_t op, uint64_t epoch,
                     uint64_t reader, uint64_t sequence,
                     const WireRecord* records, int64_t* out, size_t n,
                     int timeout_ms, const Credential* credential) noexcept {
  return checked([&] {
    Request request;
    request.op = static_cast<Operation>(op);
    request.epoch = epoch;
    request.reader = reader;
    request.sequence = sequence;
    request.n = n;
    if (credential) request.credential = *credential;
    return rpc(endpoint, request, records, out, timeout_ms);
  });
}
int64_t l1_cleanup_start(int timeout_ms) noexcept {
  return checked(
      [&] { return reinterpret_cast<int64_t>(new CleanupQueue(timeout_ms)); });
}
int64_t l1_cleanup_drain(void* queue) noexcept {
  return checked([&] { return handle<CleanupQueue>(queue)->drain(); });
}
int64_t l1_cleanup_stop(void* queue) noexcept {
  return checked([&] {
    delete static_cast<CleanupQueue*>(queue);
    return 0;
  });
}
int64_t l1_cleanup_pending(void* queue) noexcept {
  return checked([&] { return handle<CleanupQueue>(queue)->pending(); });
}
int64_t l1_cleanup_create(void* queue, const char* endpoint, uint64_t op,
                          uint64_t epoch, uint64_t reader, uint64_t sequence,
                          uint64_t lease_ms, void* next,
                          const Credential* credential) noexcept {
  return checked([&] {
    Request request;
    request.op = static_cast<Operation>(op);
    request.epoch = epoch;
    request.reader = reader;
    request.sequence = sequence;
    request.n = 0;
    if (credential) request.credential = *credential;
    auto* item = new Cleanup{handle<CleanupQueue>(queue), endpoint, request};
    item->batch_next = static_cast<Cleanup*>(next);
    if (lease_ms)
      item->expires = Clock::now() + std::chrono::milliseconds(lease_ms);
    return reinterpret_cast<int64_t>(item);
  });
}
void l1_cleanup_enqueue(void* item) noexcept { enqueue_cleanup_batch(item); }
}
