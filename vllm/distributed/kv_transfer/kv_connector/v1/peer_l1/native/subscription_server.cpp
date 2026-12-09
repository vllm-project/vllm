// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "subscription_server.h"

namespace vllm::peer_l1 {
bool SubscriptionServer::retains_locked(uint64_t base) const {
  return base <= owner_.event_sequence_ &&
         owner_.event_sequence_ - base <= owner_.log_capacity_;
}

SubscriptionServer::EventChunks SubscriptionServer::chunks_after_locked(
    uint64_t sequence) const {
  if (sequence == owner_.event_sequence_) return {};
  return {owner_.events_.begin() +
              (sequence / Owner::kEventChunkSize - owner_.first_chunk_),
          owner_.events_.end()};
}

const Event& SubscriptionServer::event_at(const EventChunks& chunks,
                                          uint64_t after, uint64_t sequence) {
  return chunks[(sequence - 1) / Owner::kEventChunkSize -
                after / Owner::kEventChunkSize]
      ->at((sequence - 1) % Owner::kEventChunkSize);
}

SubscriptionServer::Snapshot SubscriptionServer::exact_snapshot_locked() {
  auto snapshot_entries = std::make_shared<std::vector<Event>>();
  snapshot_entries->reserve(owner_.peer_key_prefix_counts_.size());
  for (const auto& item : owner_.peer_key_prefix_counts_)
    snapshot_entries->push_back({owner_.event_sequence_, item.first, 1});
  ++owner_.stats_[owner_snapshot_builds];
  return {owner_.event_sequence_, std::move(snapshot_entries)};
}

void SubscriptionServer::scan_snapshot(Snapshot& snapshot,
                                       std::optional<SnapshotScan>& scan,
                                       unsigned& retries) {
  constexpr size_t chunk_size = 2048;
  if (scan &&
      scan->snapshot_entries.capacity() - scan->snapshot_entries.size() <
          chunk_size)
    scan->snapshot_entries.reserve(2 * scan->snapshot_entries.capacity());
  EventChunks chunks;
  uint64_t end;
  {
    std::lock_guard<std::mutex> lock(owner_.mutex_);
    if (scan && !retains_locked(scan->start)) {
      scan.reset();
      if (++retries == 2) {
        snapshot = exact_snapshot_locked();
        retries = 0;
        return;
      }
    }
    if (!scan) {
      scan.emplace(SnapshotScan{owner_.event_sequence_, std::nullopt, {}});
      scan->snapshot_entries.reserve(chunk_size);
      ++owner_.stats_[owner_snapshot_scans];
    }
    auto it = scan->last
                  ? owner_.peer_key_prefix_counts_.upper_bound(*scan->last)
                  : owner_.peer_key_prefix_counts_.begin();
    auto begin = scan->snapshot_entries.size();
    for (; it != owner_.peer_key_prefix_counts_.end() &&
           scan->snapshot_entries.size() - begin < chunk_size;
         ++it)
      scan->snapshot_entries.push_back({0, it->first, 1});
    if (it != owner_.peer_key_prefix_counts_.end()) {
      scan->last = scan->snapshot_entries.back().peer_key_prefix;
      return;
    }
    end = owner_.event_sequence_;
    chunks = chunks_after_locked(scan->start);
  }
  // Entries through end are immutable, even if their chunks rotate out.
  // Reconcile the unlocked walk with the last assignment for each changed
  // key.
  auto snapshot_entries = std::make_shared<std::vector<Event>>();
  if (chunks.empty()) {
    snapshot_entries->swap(scan->snapshot_entries);
    for (auto& entry : *snapshot_entries) entry.sequence = end;
  } else {
    std::vector<Event> changes;
    changes.reserve(end - scan->start);
    for (auto sequence = scan->start + 1; sequence <= end; ++sequence)
      changes.push_back(event_at(chunks, scan->start, sequence));
    std::sort(changes.begin(), changes.end(),
              [](const Event& a, const Event& b) {
                return a.peer_key_prefix == b.peer_key_prefix
                           ? a.sequence > b.sequence
                           : a.peer_key_prefix < b.peer_key_prefix;
              });
    changes.erase(std::unique(changes.begin(), changes.end(),
                              [](const Event& a, const Event& b) {
                                return a.peer_key_prefix == b.peer_key_prefix;
                              }),
                  changes.end());
    snapshot_entries->reserve(scan->snapshot_entries.size());
    auto change = changes.begin();
    for (const auto& item : scan->snapshot_entries) {
      while (change != changes.end() &&
             change->peer_key_prefix < item.peer_key_prefix) {
        if (change->present)
          snapshot_entries->push_back({end, change->peer_key_prefix, 1});
        ++change;
      }
      if (change != changes.end() &&
          change->peer_key_prefix == item.peer_key_prefix) {
        if (change->present)
          snapshot_entries->push_back({end, item.peer_key_prefix, 1});
        ++change;
      } else {
        snapshot_entries->push_back({end, item.peer_key_prefix, 1});
      }
    }
    for (; change != changes.end(); ++change)
      if (change->present)
        snapshot_entries->push_back({end, change->peer_key_prefix, 1});
  }
  snapshot_entries->shrink_to_fit();
  snapshot = {end, std::move(snapshot_entries)};
  scan.reset();
  retries = 0;
  std::lock_guard<std::mutex> lock(owner_.mutex_);
  ++owner_.stats_[owner_snapshot_builds];
}

bool SubscriptionServer::prepare(Subscriber& client, Snapshot& snapshot,
                                 bool& needs_snapshot) {
  EventChunks chunks;
  Payload payload;
  Frame frame;
  frame.epoch = owner_.epoch_;
  {
    std::lock_guard<std::mutex> lock(owner_.mutex_);
    if (!client.initialized) {
      if (client.request.credential != owner_.credential_) return false;
      client.initialized = true;
      ++owner_.stats_[owner_subscriptions];
      if (client.request.reader && client.request.epoch == owner_.epoch_ &&
          retains_locked(client.request.sequence)) {
        client.has_base = true;
        client.sequence = client.request.sequence;
      }
    }
    if (client.has_base && client.request.epoch != owner_.epoch_) return true;
    if (snapshot.payload && !retains_locked(snapshot.sequence)) snapshot = {};
    frame.sequence = owner_.event_sequence_;
    frame.snapshot = !client.has_base;
    if (client.request.epoch == owner_.epoch_) {
      if (!client.has_base) {
        if (!snapshot.payload) {
          needs_snapshot = true;
          return true;
        }
        payload = snapshot.payload;
        frame.sequence = snapshot.sequence;
      } else {
        if (!retains_locked(client.sequence)) return false;
        chunks = chunks_after_locked(client.sequence);
      }
    }
    frame.generation = owner_.generation_;
    frame.pin_window = owner_.pin_window_;
    frame.capacity = owner_.gate_open_
                         ? (owner_.has_protected_cap()
                                ? std::min(owner_.protected_cap_ -
                                               owner_.num_protected_blocks_,
                                           owner_.pin_cap_ - owner_.refs_)
                                : owner_.pin_cap_)
                         : 0;
  }
  if (!chunks.empty()) {
    auto batch = std::make_shared<std::vector<Event>>();
    batch->reserve(frame.sequence - client.sequence);
    for (auto sequence = client.sequence + 1; sequence <= frame.sequence;
         ++sequence)
      batch->push_back(event_at(chunks, client.sequence, sequence));
    payload = std::move(batch);
  }
  if (!frame.snapshot && !payload && client.generation == frame.generation &&
      client.capacity == frame.capacity)
    return true;
  frame.n = payload ? payload->size() : 0;
  client.sequence = frame.sequence;
  client.generation = frame.generation;
  client.capacity = frame.capacity;
  client.has_base = client.sending = true;
  client.frame = frame;
  client.payload = std::move(payload);
  client.sent = 0;
  client.progress = Clock::now();
  return true;
}

bool SubscriptionServer::send_frame(int fd, Subscriber& client) {
  size_t budget = kIoBudgetBytes;
  auto total = sizeof(Frame) + client.frame.n * sizeof(Event);
  while (client.sent < total && budget) {
    bool header = client.sent < sizeof(Frame);
    auto* bytes =
        header ? reinterpret_cast<const char*>(&client.frame) + client.sent
               : reinterpret_cast<const char*>(client.payload->data()) +
                     (client.sent - sizeof(Frame));
    auto remaining = (header ? sizeof(Frame) : total) - client.sent;
    auto n = send_some(fd, bytes, std::min(budget, remaining));
    if (n == 0) break;
    if (n < 0) return false;
    client.sent += n;
    budget -= n;
    client.progress = Clock::now();
  }
  if (client.sent == total) {
    client.sending = false;
    client.payload.reset();
  }
  return true;
}

void SubscriptionServer::run() noexcept {
  std::map<int, Subscriber> clients;
  Snapshot snapshot;
  std::optional<SnapshotScan> scan;
  unsigned retries = 0;
  try {
    while (!stop_.load()) {
      bool needs_snapshot = false;
      std::vector<pollfd> ready{{fd_, POLLIN, 0}};
      for (auto& [fd, client] : clients)
        ready.push_back(
            {fd,
             static_cast<short>(client.received < sizeof(Request)
                                    ? POLLIN
                                    : (client.sending ? POLLOUT : 0)),
             0});
      // Serve every socket between scan chunks without waiting for traffic.
      poll(ready.data(), ready.size(), scan ? 0 : kSubscriptionPollMs);
      if (ready[0].revents & POLLIN) {
        accept_batch(fd_, clients, [](int) { return true; });
      }
      for (size_t i = 1; i < ready.size(); ++i) {
        auto fd = ready[i].fd;
        auto& client = clients.at(fd);
        bool keep = !(ready[i].revents & (POLLERR | POLLHUP | POLLNVAL));
        try {
          if (keep && client.received < sizeof(Request)) {
            auto n = recv_some(
                fd, reinterpret_cast<char*>(&client.request) + client.received,
                sizeof(Request) - client.received);
            if (n > 0) {
              client.received += n;
              client.progress = Clock::now();
            } else if (n < 0) {
              keep = false;
            }
            if (client.received == sizeof(Request))
              keep = client.request.magic == Request{}.magic &&
                     client.request.op == Operation::Subscribe &&
                     !client.request.n && client.request.reader <= 1 &&
                     (client.request.reader || !client.request.sequence);
          }
          if (keep && client.received == sizeof(Request)) {
            if (!client.sending)
              keep = prepare(client, snapshot, needs_snapshot);
            if (keep && client.sending) keep = send_frame(fd, client);
          }
          if ((client.received < sizeof(Request) || client.sending) &&
              Clock::now() - client.progress > kSubscriptionStall)
            keep = false;
        } catch (...) {
          keep = false;
        }
        if (!keep) {
          close(fd);
          clients.erase(fd);
        }
      }
      if (needs_snapshot) {
        // Return to the poll loop between chunks to serve existing
        // subscribers.
        scan_snapshot(snapshot, scan, retries);
      } else {
        scan.reset();
        retries = 0;
      }
    }
  } catch (...) {
    error_.capture();
  }
  for (auto& [fd, client] : clients) close(fd);
}
}  // namespace vllm::peer_l1
