// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "owner.h"
#include "rpc_server.h"
#include "subscription_server.h"
#include <sys/eventfd.h>

namespace vllm::peer_l1 {
inline bool Owner::budget_fits_locked(uint64_t extra, uint64_t reserve) const {
  return !budget_enabled() ||
         (budget_rows_ <= protected_cap_ &&
          extra <= protected_cap_ - budget_rows_ &&
          reserve <= protected_cap_ - budget_rows_ - extra);
}

inline uint64_t Owner::desired_window_locked(uint64_t free_blocks) const {
  // Keep the reserve at most one eighth of the remaining admissible space.
  constexpr uint64_t kReserveDivisor = 9;
  auto desired =
      gate_open_ ? std::min(window_max_, free_blocks / kReserveDivisor) : 0;
  if (budget_enabled())
    desired = std::min(desired, (protected_cap_ - budget_rows_) / 2);
  return desired;
}

inline void Owner::budget_stats_locked() {
  if (!budget_enabled()) return;
  stats_[owner_protected_blocks] = budget_rows_ + window_ - withheld_;
  stats_[owner_protected_high_water] = std::max(
      stats_[owner_protected_high_water], stats_[owner_protected_blocks]);
  if (stats_[owner_protected_blocks] > protected_cap_)
    throw std::logic_error("peer L1: protected capacity overflow");
}

inline void Owner::protect_locked(Row& row) {
  if (budget_enabled() && !row.budgeted) {
    row.budgeted = true;
    ++budget_rows_;
  }
}

inline void Owner::unprotect_locked(Row& row) {
  if (row.budgeted && !row.pins && !row.absorbed && !row.withheld &&
      !row.budget_pending) {
    row.budgeted = false;
    --budget_rows_;
  }
}

inline void Owner::changed_locked(int64_t row) {
  if (rows_[row].dirty) return;
  bool was_empty = dirty_.empty();
  rows_[row].dirty = true;
  dirty_.push_back(row);
  if (was_empty) signal_eventfd(wake_);
}

inline void Owner::event_locked(const Key& key, bool present) {
  auto entry = short_keys_.try_emplace(key[0], 0).first;
  auto& count = entry->second;
  if (present ? count++ != 0 : --count != 0) return;
  if (!present) short_keys_.erase(entry);
  auto index = sequence_++ % kEventChunkSize;
  if (!index) events_.push_back(std::make_shared<EventChunk>());
  events_.back()->at(index) = {sequence_, key[0], present};
  if (sequence_ - first_chunk_ * kEventChunkSize >
      log_capacity_ + (kEventChunkSize - 1)) {
    events_.pop_front();
    ++first_chunk_;
  }
}

inline void Owner::finish_locked(Identity id, bool consumed) {
  auto saved = grants_.find(id);
  if (saved != grants_.end()) {
    auto& grant = saved->second;
    queued_keys_ -= grant.pending_keys.size();
    deferred_pending_flag_locked() = queued_keys_ != 0;
    if (grant.leased)
      expirations_.erase(
          {grant.created + std::chrono::milliseconds(lease_ms_), id});
    for (auto row : grant.unique_rows) {
      auto& state = rows_[row];
      --state.pins;
      --refs_;
      if (!state.pins && !state.absorbed)
        state.served = false;  // No pool reference to release.
      else if (consumed && !state.aliases.empty())
        state.served = true;
      if (!state.pins) changed_locked(row);
      unprotect_locked(state);
    }
    grants_.erase(saved);
  }
  completed_[id.first] = std::max(completed_[id.first], id.second);
  budget_stats_locked();
}

void Owner::expire() {
  std::lock_guard<std::mutex> lock(mutex_);
  auto now = lease_now();
  while (!expirations_.empty() && expirations_.begin()->first <= now) {
    auto id = expirations_.begin()->second;
    finish_locked(id);
  }
}

std::vector<int64_t> Owner::dispatch(const Request& request,
                                     const std::vector<Key>& keys) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (request.op == Operation::Hello)
    return description_.size() <= request.n ? description_
                                            : std::vector<int64_t>{};
  if (request.op == Operation::Members)
    return members_.size() <= request.n ? members_ : std::vector<int64_t>{};
  Identity id{request.reader, request.seq};
  if (request.op == Operation::Cleanups) {
    for (auto& key : keys)
      finish_locked({key[0], key[1]}, key[2] == kCleanupConsumed);
    return {};
  }
  if (request.op == Operation::Release || request.op == Operation::Cancel) {
    finish_locked(id);
    return {};
  }
  std::vector<int64_t> result;
  auto saved = grants_.find(id);
  if (saved != grants_.end())
    return saved->second.pending_keys.empty()
               ? saved->second.rows
               : std::vector<int64_t>{control_reply_head(generation_),
                                      kGrantQueued};
  if (frozen_ || request.seq <= completed_[request.reader] || keys.empty() ||
      keys.size() > cap_)
    return {};
  if (!gate_open_) {
    ++stats_[owner_busy_gate];
    return {control_reply_head(generation_), kGrantGated};
  }
  std::set<int64_t> unique;
  for (auto& key : keys) {
    auto* row = directory_.find(key);
    if (!row) return {};
    result.push_back(*row);
    unique.insert(*row);
  }
  size_t extra = 0;
  size_t extra_budget = 0;
  for (auto row : unique) extra += !rows_[row].absorbed && !rows_[row].window;
  for (auto row : unique) extra_budget += !rows_[row].budgeted;
  if ((request.op == Operation::AcquireDeferred ||
       request.op == Operation::AcquireDeferredLeased) &&
      (new_pins_ + extra > window_ || refs_ + unique.size() > cap_ ||
       !budget_fits_locked(extra_budget, window_ - withheld_))) {
    if (queued_keys_ + keys.size() > cap_) {
      ++stats_[owner_busy_cap];
      return {control_reply_head(generation_), static_cast<int64_t>(window_)};
    }
    Grant grant;
    grant.created = lease_now();
    grant.pending_keys = keys;
    grant.queued_at = ++deferred_serial_;
    grant.deferred_leased = request.op == Operation::AcquireDeferredLeased;
    grants_.emplace(id, std::move(grant));
    queued_keys_ += keys.size();
    deferred_pending_flag_locked() = 1;
    signal_eventfd(wake_);
    return {control_reply_head(generation_), kGrantQueued};
  }
  if (new_pins_ + extra > window_ || refs_ + unique.size() > cap_) {
    ++stats_[new_pins_ + extra > window_ ? owner_busy_window : owner_busy_cap];
    return {control_reply_head(generation_), static_cast<int64_t>(window_)};
  }
  if (!budget_fits_locked(extra_budget, window_ - withheld_)) {
    ++stats_[owner_busy_protected_cap];
    return {control_reply_head(generation_), static_cast<int64_t>(window_)};
  }
  auto created = lease_now();
  bool leased = request.op == Operation::AcquireLeased ||
                request.op == Operation::AcquireDeferredLeased;
  Grant grant;
  grant.rows = result;
  grant.unique_rows.assign(unique.begin(), unique.end());
  grant.created = created;
  grant.leased = leased;
  auto inserted = grants_.emplace(id, std::move(grant));
  try {
    if (leased)
      expirations_.emplace(created + std::chrono::milliseconds(lease_ms_), id);
  } catch (...) {
    grants_.erase(inserted.first);
    throw;
  }
  for (auto row : unique) {
    auto& state = rows_[row];
    protect_locked(state);
    if (!state.absorbed && !state.window) {
      state.window = true;
      window_rows_.push_back(row);
      ++new_pins_;
    }
    ++state.pins;
    ++refs_;
    changed_locked(row);
  }
  budget_stats_locked();
  return result;
}

std::optional<OwnerStat> Owner::deferred_rejection_locked(
    const Grant& grant, size_t found, size_t unique, uint64_t cost,
    uint64_t free_budget, uint64_t extra_budget) const {
  if (frozen_) return owner_deferred_reject_frozen;
  if (!gate_open_) return owner_deferred_reject_gate;
  if (grant.deferred_leased &&
      lease_now() >= grant.created + std::chrono::milliseconds(lease_ms_))
    return owner_deferred_reject_lease_expiry;
  if (found != grant.pending_keys.size())
    return owner_deferred_reject_missing_key;
  if (refs_ + unique > cap_) return owner_deferred_reject_cap;
  if (cost > free_budget || !budget_fits_locked(extra_budget, 0))
    return owner_deferred_reject_budget;
  return std::nullopt;
}

inline RetireResult Owner::retire_locked(int64_t row_id, RetireMode mode) {
  auto& row = rows_.at(row_id);
  for (const auto& key : row.aliases) {
    directory_.erase(key);
    event_locked(key, false);
  }
  row.aliases.clear();
  row.served = false;
  published_[row_id] = 0;
  if (row.pins && mode == RetireMode::Withhold && !row.withheld) {
    row.withheld = true;
    ++withheld_;
    if (withheld_ > window_) throw std::logic_error("peer L1: window overflow");
    changed_locked(row_id);
    budget_stats_locked();
  }
  if (row.pins && mode == RetireMode::AdoptReference && !row.absorbed) {
    // Protect an in-use row before its local reference can be freed.
    row.absorbed = true;
    return RetireResult::TakeReference;
  }
  return row.pins ? RetireResult::Pinned : RetireResult::Free;
}

Owner::Owner(const char* endpoint, uint64_t epoch, size_t rows, uint64_t cap,
             uint64_t window, int lease_ms, size_t log_capacity,
             uint64_t initial_window, uint8_t* published, const Key* credential,
             int64_t (*clock_ns)(), uint64_t protected_cap)
    : clock_ns_(clock_ns),
      rows_(rows),
      directory_(rows),
      epoch_(epoch),
      cap_(cap),
      window_max_(window),
      window_(std::min(window, initial_window)),
      protected_cap_(protected_cap),
      published_(published),
      lease_ms_(lease_ms),
      wake_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)),
      log_capacity_(std::min(log_capacity, kMaxDeltaEvents)) {
  auto sub_endpoint = subscription_endpoint(endpoint);
  if (budget_enabled()) window_ = std::min(window_, protected_cap_ / 2);
  budget_stats_locked();
  if (credential) credential_ = *credential;
  if (wake_ < 0) throw std::runtime_error("peer L1: eventfd failed");
  try {
    dirty_.reserve(rows);
    window_rows_.reserve(std::min<uint64_t>(window, rows));
    subscriptions_ = std::make_unique<SubscriptionServer>(*this, sub_endpoint);
    server_ = std::make_unique<RpcServer>(
        endpoint, epoch,
        [this](const Request& r, const std::vector<Key>& k) {
          return dispatch(r, k);
        },
        credential_, cap_, [this] { expire(); });
    subscriptions_->start();
  } catch (...) {
    server_.reset();
    subscriptions_.reset();
    close(wake_);
    throw;
  }
}

Owner::~Owner() {
  subscriptions_->stop();
  server_.reset();
  subscriptions_.reset();
  close(wake_);
}

void Owner::check_error() const {
  subscriptions_->check_error();
  server_->check_error();
}

void Owner::gate(bool open) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (gate_open_ != open) {
    gate_open_ = open;
    ++generation_;
  }
}

void Owner::describe(const int64_t* hello, size_t n_hello,
                     const int64_t* members, size_t n_members) {
  std::lock_guard<std::mutex> lock(mutex_);
  description_.assign(hello, hello + n_hello);
  members_.assign(members, members + n_members);
}

void Owner::publish(const Key* keys, const int64_t* rows, size_t n) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (size_t i = 0; i < n; ++i) {
    auto& row = rows_.at(rows[i]);
    if (row.withheld || directory_.find(keys[i])) continue;
    row.aliases.reserve(row.aliases.size() + 1);
    if (directory_.insert(keys[i], rows[i])) {
      row.aliases.push_back(keys[i]);
      published_[rows[i]] = 1;
      event_locked(keys[i], true);
    }
  }
}

RetireResult Owner::retire(int64_t row_id, RetireMode mode) {
  std::lock_guard<std::mutex> lock(mutex_);
  return retire_locked(row_id, mode);
}

size_t Owner::retire_popped(int64_t* rows, size_t n) {
  size_t withheld = 0;
  // Give grant and release RPCs a lock boundary even during large evictions.
  constexpr size_t kRetireBatch = 64;
  for (size_t start = 0; start < n; start += kRetireBatch) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = start; i < std::min(start + kRetireBatch, n); ++i) {
      if (retire_locked(rows[i], RetireMode::Withhold) != RetireResult::Free)
        rows[withheld++] = rows[i];
    }
  }
  return withheld;
}

size_t Owner::deferred_rows(int64_t* out, size_t capacity) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::set<int64_t> rows;
  for (auto& [id, grant] : grants_)
    for (auto& key : grant.pending_keys)
      if (auto* row = directory_.find(key)) rows.insert(*row);
  if (rows.size() + 1 > capacity)
    throw std::invalid_argument("peer L1: deferred output too small");
  out[0] = deferred_serial_;
  std::copy(rows.begin(), rows.end(), out + 1);
  return rows.size() + 1;
}

size_t Owner::absorb(int64_t* out, size_t capacity, uint64_t* stats,
                     uint64_t free_blocks, const int64_t* in_use,
                     size_t n_in_use, uint64_t deferred_snapshot) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (capacity < rows_.size() * 2)
    throw std::invalid_argument("peer L1: absorb output too small");
  // The scheduler supplies refcounts without intervening allocation. Queue
  // arrivals after that snapshot wait for the next absorb.
  std::set<int64_t> live(in_use, in_use + n_in_use);
  uint64_t fast_touches = 0;
  for (auto id : dirty_)
    fast_touches +=
        rows_[id].pins && !rows_[id].absorbed && !rows_[id].withheld;
  auto headroom = free_blocks > fast_touches ? free_blocks - fast_touches : 0;
  uint64_t free_budget = free_blocks == kUnknownFreeBlocks ? 0 : headroom / 2;
  // Discard the old admission window before granting queued reads, while
  // retaining reserve for withheld rows until their pool actions are applied.
  if (budget_enabled()) window_ = withheld_;
  for (auto it = grants_.begin(); queued_keys_ && it != grants_.end();) {
    auto current = it++;
    auto& [id, grant] = *current;
    if (grant.pending_keys.empty() || grant.queued_at > deferred_snapshot)
      continue;
    std::vector<int64_t> result;
    std::set<int64_t> unique;
    for (auto& key : grant.pending_keys) {
      auto* row = directory_.find(key);
      if (!row) break;
      result.push_back(*row);
      unique.insert(*row);
    }
    uint64_t cost = 0;
    uint64_t extra_budget = 0;
    for (auto row : unique)
      cost += !rows_[row].absorbed && !rows_[row].pins && !live.count(row);
    for (auto row : unique) extra_budget += !rows_[row].budgeted;
    auto rejected = deferred_rejection_locked(
        grant, result.size(), unique.size(), cost, free_budget, extra_budget);
    if (rejected) {
      ++stats_[*rejected];
      finish_locked(id);
      continue;
    }
    if (grant.deferred_leased)
      expirations_.emplace(grant.created + std::chrono::milliseconds(lease_ms_),
                           id);
    queued_keys_ -= grant.pending_keys.size();
    std::vector<Key>().swap(grant.pending_keys);
    grant.leased = grant.deferred_leased;
    grant.rows = std::move(result);
    grant.unique_rows.assign(unique.begin(), unique.end());
    free_budget -= cost;
    for (auto row : unique) {
      protect_locked(rows_[row]);
      ++rows_[row].pins;
      ++refs_;
      changed_locked(row);
    }
  }
  deferred_pending_flag_locked() = queued_keys_ != 0;
  size_t n = 0;
  uint64_t touches = 0;
  for (auto id : dirty_) {
    auto& row = rows_[id];
    row.dirty = false;
    AbsorbAction action = AbsorbAction::None;
    if (row.withheld) {
      if (!row.pins) {
        row.withheld = false;
        action = AbsorbAction::ReturnWithheld;
      }
    } else if (row.pins && !row.absorbed) {
      row.absorbed = true;
      ++touches;
      action = AbsorbAction::Touch;
    } else if (!row.pins && row.absorbed) {
      row.absorbed = false;
      action = row.served ? AbsorbAction::FreeServed : AbsorbAction::Free;
      row.served = false;
    }
    if (action != AbsorbAction::None) {
      if (budget_enabled() && action != AbsorbAction::Touch &&
          !row.budget_pending) {
        row.budget_pending = true;
        budget_releases_.push_back(id);
      }
      out[n++] = static_cast<int64_t>(action);
      out[n++] = id;
    }
  }
  dirty_.clear();
  for (auto id : window_rows_) rows_[id].window = false;
  window_rows_.clear();
  new_pins_ = withheld_ = 0;
  // A touch removes at most one free row; releases only add free rows.
  if (free_blocks != kUnknownFreeBlocks) {
    auto headroom = free_blocks > touches ? free_blocks - touches : 0;
    window_ = desired_window_locked(headroom);
  } else if (budget_enabled()) {
    window_ = 0;
  }
  stats_[owner_reserve] = window_;
  stats_[owner_effective_window] = window_;
  budget_stats_locked();
  std::copy(stats_.begin(), stats_.end(), stats);
  std::fill(stats_.begin(), stats_.begin() + owner_reserve, 0);
  ++generation_;
  return n;
}

uint64_t Owner::reserve() {
  std::lock_guard<std::mutex> lock(mutex_);
  return window_ - withheld_;
}

uint64_t Owner::trim_reserve(uint64_t max_reserve) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto reserve = window_ - withheld_;
  if (max_reserve < reserve && withheld_ + max_reserve >= new_pins_) {
    window_ = withheld_ + max_reserve;
    ++generation_;
    budget_stats_locked();
  }
  return window_ - withheld_;
}

void Owner::complete_absorb(uint64_t free_blocks, uint64_t* stats) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto id : budget_releases_) {
    rows_[id].budget_pending = false;
    unprotect_locked(rows_[id]);
  }
  budget_releases_.clear();
  auto desired = desired_window_locked(free_blocks);
  if (desired > window_) {
    window_ = desired;
    ++generation_;
  }
  stats[owner_reserve] = window_ - withheld_;
  stats[owner_effective_window] = window_;
  budget_stats_locked();
  stats[owner_protected_blocks] = stats_[owner_protected_blocks];
  stats[owner_protected_high_water] = stats_[owner_protected_high_water];
}

bool Owner::pending() {
  std::lock_guard<std::mutex> lock(mutex_);
  return !dirty_.empty() || queued_keys_;
}

uint64_t Owner::refs() {
  std::lock_guard<std::mutex> lock(mutex_);
  return refs_;
}

bool Owner::freeze() {
  std::lock_guard<std::mutex> lock(mutex_);
  frozen_ = true;
  return !refs_ && !queued_keys_ && dirty_.empty() &&
         budget_releases_.empty() &&
         std::none_of(rows_.begin(), rows_.end(),
                      [](const Row& r) { return r.withheld || r.absorbed; });
}

void Owner::thaw(bool clear) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (clear) {
    for (auto& row : rows_) {
      for (auto& key : row.aliases) event_locked(key, false);
      row.aliases.clear();
    }
    directory_.clear();
    std::fill(published_, published_ + rows_.size(), 0);
  }
  frozen_ = false;
}
}  // namespace vllm::peer_l1
