/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * EventCount: a 32-bit sequence (the futex word) plus a count of announced
 * waiters. The primitive under vLLM's queue events, generalized.
 *   waiter: key = prepare()  [waiters += 1 (SC RMW); key = seq (SC load)]
 *           re-check the predicate; cancel() if ready, else wait(key).
 *   waker:  publish; notify() [seq += 1 (SC RMW); if waiters (SC load):
 *           FUTEX_WAKE(INT_MAX)].
 * Not coalesced: one wake syscall per notify while a waiter is announced
 * (waiters only decrement once a woken thread runs). Coalescing for N
 * waiters is measure-first. The struct fields are
 * plain in the public header; they are accessed here as atomics only.
 */
#include "niql_internal.h"

_Static_assert(sizeof(niql_eventcount) == 8, "eventcount layout");

#define SEQ(ec) ((_Atomic uint32_t*)&(ec)->seq)
#define WAITERS(ec) ((_Atomic uint32_t*)&(ec)->waiters)

void niql_ec_init(niql_eventcount* ec) {
  atomic_init(SEQ(ec), 0);
  atomic_init(WAITERS(ec), 0);
}

uint32_t niql_ec_value(const niql_eventcount* ec) {
  return atomic_load(SEQ(ec));
}

uint32_t niql_ec_prepare(niql_eventcount* ec) {
  atomic_fetch_add(WAITERS(ec), 1);
  return atomic_load(SEQ(ec));
}

void niql_ec_cancel(niql_eventcount* ec) { atomic_fetch_sub(WAITERS(ec), 1); }

int32_t niql_ec_wait(niql_eventcount* ec, uint32_t key, uint64_t deadline_ns,
                     uint32_t flags) {
  int32_t r;
  if (atomic_load(SEQ(ec)) != key) {
    r = NIQL_CHANGED;
  } else if (deadline_ns != NIQL_FOREVER &&
             niql__monotonic_ns() >= deadline_ns) {
    r = -ETIMEDOUT;
  } else {
    NIQL_HOOK(NIQL_HOOK_BEFORE_PARK);
    int e = niql__futex_wait(SEQ(ec), key, deadline_ns,
                             (flags & NIQL_EC_PRIVATE) != 0);
    if (!e) {
      r = NIQL_WOKEN;
    } else if (e == EAGAIN) {
      r = NIQL_CHANGED;
    } else if (e == ETIMEDOUT) {
      r = atomic_load(SEQ(ec)) != key ? NIQL_CHANGED : -ETIMEDOUT;
    } else {
      r = -e;
    }
  }
  atomic_fetch_sub(WAITERS(ec), 1);
  return r;
}

int32_t niql_ec_notify(niql_eventcount* ec, uint32_t flags) {
  atomic_fetch_add(SEQ(ec), 1);
  if (!atomic_load(WAITERS(ec))) {
    return 0;
  }
  int e = niql__futex_wake(SEQ(ec), INT_MAX, (flags & NIQL_EC_PRIVATE) != 0);
  return e ? -e : 1;
}

/* ---- internal hooks for the wait set ---- */
NIQL_HIDDEN _Atomic uint32_t* niql__ec_word(niql_eventcount* ec) {
  return SEQ(ec);
}

NIQL_HIDDEN void niql__ec_announce(niql_eventcount* ec) {
  atomic_fetch_add(WAITERS(ec), 1);
}

NIQL_HIDDEN void niql__ec_unannounce(niql_eventcount* ec) {
  atomic_fetch_sub(WAITERS(ec), 1);
}
