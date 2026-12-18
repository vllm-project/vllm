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
 * Wake-only group with a 64-bit value: one publisher, N sleepers on a node.
 * The ring's handshake (niql_ring.c) with the value as the predicate:
 *   publisher: value (SC store) -> word += 1 (SC RMW) -> waiters (SC load)
 *              -> FUTEX_WAKE(INT_MAX) only if > 0
 *   sleeper:   value != last? return it (check first, no syscall)
 *              waiters += 1 (SC RMW) -> w = word (SC load)
 *              -> value != last or closed? waiters -= 1, return
 *              -> FUTEX_WAIT(word, w) -> waiters -= 1 -> check again
 * Either the sleeper's word load follows the publisher's bump in the single
 * total order (its re-check then sees the value), or the publisher's waiters
 * load follows the sleeper's increment (it wakes it, or the compare fails).
 * By design: an absolute deadline (FUTEX_WAIT_BITSET)
 * instead of a recomputed relative one; EINTR is returned to the caller
 * (so a Python binding can run signal handlers) instead of looped on;
 * counters live in the handle, not in the shared block.
 *
 * Block (128 bytes, layout ABI 1): header line {magic, layout_abi, nonce};
 * handshake line {word, waiters, closed, value}.
 */
#include "niql_internal.h"

#include <stddef.h>
#include <stdlib.h>

typedef struct {
  _Atomic uint32_t magic;
  uint32_t layout_abi;
  uint64_t nonce;
  char pad0[64 - 16];
  _Atomic uint32_t word;
  _Atomic uint32_t waiters;
  _Atomic uint32_t closed;
  uint32_t pad1;
  _Atomic uint64_t value;
  char pad2[NIQL_WAKEONLY_BYTES - 88];
} Block;

_Static_assert(sizeof(Block) == NIQL_WAKEONLY_BYTES, "wake-only block layout");
_Static_assert(offsetof(Block, word) == 64,
               "handshake words on their own line");
/* The shared layout, field by field (vLLM's, layout ABI 1). Two processes map
 * these bytes, so any change needs a new layout version; these lines then fail
 * first. */
_Static_assert(offsetof(Block, magic) == 0, "wake-only block layout");
_Static_assert(offsetof(Block, layout_abi) == 4, "wake-only block layout");
_Static_assert(offsetof(Block, nonce) == 8, "wake-only block layout");
_Static_assert(offsetof(Block, pad0) == 16, "wake-only block layout");
_Static_assert(offsetof(Block, waiters) == 68, "wake-only block layout");
_Static_assert(offsetof(Block, closed) == 72, "wake-only block layout");
_Static_assert(offsetof(Block, pad1) == 76, "wake-only block layout");
_Static_assert(offsetof(Block, value) == 80, "wake-only block layout");
_Static_assert(offsetof(Block, pad2) == 88, "wake-only block layout");

struct niql_wakeonly {
  Block* b;
  void* alloc;
  int private_;
  niql__acounters c;
};

int32_t niql_wakeonly_open(void* mem, size_t bytes, uint64_t nonce,
                           uint32_t flags, niql_wakeonly** out) {
  if (!out) {
    return -EINVAL;
  }
  *out = NULL;
  int private_ = (flags & NIQL_WO_PRIVATE) != 0;
  int create = (flags & NIQL_WO_CREATE) != 0;
  void* alloc = NULL;
  if (!mem) {
    if (!private_) {
      return -EINVAL;
    }
    alloc = aligned_alloc(128, NIQL_WAKEONLY_BYTES);
    if (!alloc) {
      return -ENOMEM;
    }
    mem = alloc;
    bytes = NIQL_WAKEONLY_BYTES;
    create = 1;
  }
  Block* b = mem;
  if ((uintptr_t)b % 64 || bytes < NIQL_WAKEONLY_BYTES) {
    free(alloc);
    return -EFAULT;
  }
  if (create) {
    memset((void*)b, 0, NIQL_WAKEONLY_BYTES);
    b->layout_abi = NIQL_WAKEONLY_LAYOUT_ABI;
    b->nonce = nonce;
    atomic_init(&b->word, 0);
    atomic_init(&b->waiters, 0);
    atomic_init(&b->closed, 0);
    atomic_init(&b->value, 0);
    /* Publish the header last: an attacher that sees the magic sees the rest.
     */
    atomic_store_explicit(&b->magic, NIQL_WAKEONLY_MAGIC, memory_order_release);
  }
  int32_t r = 0;
  /* seq_cst (LDAR), not acquire: no LDAPR anywhere in niql (isa_audit.sh). */
  if (atomic_load(&b->magic) != NIQL_WAKEONLY_MAGIC ||
      b->layout_abi != NIQL_WAKEONLY_LAYOUT_ABI) {
    r = -EPROTO;
  } else if (nonce && b->nonce != nonce) {
    r = -EACCES;
  } else if (!atomic_is_lock_free(&b->word) ||
             !atomic_is_lock_free(&b->value)) {
    r = -ENOTSUP;
  }
  if (r) {
    free(alloc);
    return r;
  }
  niql_wakeonly* w = calloc(1, sizeof *w);
  if (!w) {
    free(alloc);
    return -ENOMEM;
  }
  w->b = b;
  w->alloc = alloc;
  w->private_ = private_;
  *out = w;
  return 0;
}

void niql_wakeonly_free(niql_wakeonly* w) {
  if (!w) {
    return;
  }
  free(w->alloc);
  free(w);
}

static int32_t bump_and_wake(niql_wakeonly* w) {
  Block* b = w->b;
  atomic_fetch_add(&b->word, 1);
  if (atomic_load(&b->waiters) == 0) {
    NIQL_ACOUNTER_INC(&w->c, wakes_skipped);
    return 0;
  }
  NIQL_ACOUNTER_INC(&w->c, wakes);
  int e = niql__futex_wake(&b->word, INT_MAX, w->private_);
  return e ? -e : 1;
}

int32_t niql_wakeonly_publish(niql_wakeonly* w, uint64_t value) {
  if (!w || value == 0) {
    return -EINVAL;
  }
  if (atomic_load(&w->b->closed)) {
    return -EPIPE;
  }
  NIQL_ACOUNTER_INC(&w->c, notifies);
  atomic_store(&w->b->value, value);
  return bump_and_wake(w);
}

int32_t niql_wakeonly_notify(niql_wakeonly* w) {
  if (!w) {
    return -EINVAL;
  }
  if (atomic_load(&w->b->closed)) {
    return -EPIPE;
  }
  NIQL_ACOUNTER_INC(&w->c, notifies);
  if (atomic_fetch_add(&w->b->value, 1) + 1 == 0) {
    atomic_fetch_add(&w->b->value, 1);
  }
  return bump_and_wake(w);
}

int32_t niql_wakeonly_wait(niql_wakeonly* w, uint64_t last,
                           uint64_t deadline_ns, uint64_t* value) {
  if (!w || !value) {
    return -EINVAL;
  }
  Block* b = w->b;
  NIQL_ACOUNTER_INC(&w->c, waits);
  int first = 1, after_park = 0, timed_out = 0;
  for (;;) {
    uint64_t v = atomic_load(&b->value);
    if (v != last) {
      *value = v;
      if (first) {
        NIQL_ACOUNTER_INC(&w->c, fast);
      }
      if (timed_out) {
        NIQL_ACOUNTER_INC(&w->c, timeouts_with_work);
      }
      return NIQL_WOKEN;
    }
    if (atomic_load(&b->closed)) {
      return -EPIPE;
    }
    if (after_park) {
      NIQL_ACOUNTER_INC(&w->c, spurious);
    }
    first = after_park = 0;
    if (timed_out ||
        (deadline_ns != NIQL_FOREVER && niql__monotonic_ns() >= deadline_ns)) {
      NIQL_ACOUNTER_INC(&w->c, timeouts);
      return -ETIMEDOUT;
    }
    NIQL_HOOK(NIQL_HOOK_AFTER_CHECK);
    atomic_fetch_add(&b->waiters, 1);
    uint32_t word = atomic_load(&b->word);
    if (atomic_load(&b->value) != last || atomic_load(&b->closed)) {
      atomic_fetch_sub(&b->waiters, 1);
      NIQL_ACOUNTER_INC(&w->c, recheck_ready);
      continue;
    }
    NIQL_ACOUNTER_INC(&w->c, parks);
    NIQL_HOOK(NIQL_HOOK_BEFORE_PARK);
    int e = niql__futex_wait(&b->word, word, deadline_ns, w->private_);
    atomic_fetch_sub(&b->waiters, 1);
    if (!e) {
      NIQL_ACOUNTER_INC(&w->c, woken);
      after_park = 1;
    } else if (e == EAGAIN) {
      NIQL_ACOUNTER_INC(&w->c, parks_changed);
      after_park = 1;
    } else if (e == ETIMEDOUT) {
      timed_out = 1; /* the loop's final check decides */
    } else if (e == EINTR) {
      NIQL_ACOUNTER_INC(&w->c, interrupted);
      return -EINTR;
    } else {
      return -e;
    }
  }
}

uint64_t niql_wakeonly_value(const niql_wakeonly* w) {
  return atomic_load(&w->b->value);
}

uint32_t niql_wakeonly_waiters(const niql_wakeonly* w) {
  return atomic_load(&w->b->waiters);
}

int32_t niql_wakeonly_close(niql_wakeonly* w) {
  if (!w) {
    return -EINVAL;
  }
  atomic_store(&w->b->closed, 1);
  atomic_fetch_add(&w->b->word, 1);
  int e = niql__futex_wake(&w->b->word, INT_MAX, w->private_);
  return e ? -e : 0;
}

int32_t niql_wakeonly_stats(const niql_wakeonly* w, niql_stats* out) {
  if (!w || !out) {
    return -EINVAL;
  }
  niql__acounters_copy(&w->c, out);
  return 0;
}

/* ---- internal hooks for the wait set ---- */
NIQL_HIDDEN int niql__wo_ready(niql_wakeonly* w, uint64_t last) {
  return atomic_load(&w->b->value) != last || atomic_load(&w->b->closed);
}

NIQL_HIDDEN _Atomic uint32_t* niql__wo_announce(niql_wakeonly* w,
                                                uint32_t* expected,
                                                int* private_) {
  atomic_fetch_add(&w->b->waiters, 1);
  *expected = atomic_load(&w->b->word);
  *private_ = w->private_;
  return &w->b->word;
}

NIQL_HIDDEN void niql__wo_unannounce(niql_wakeonly* w) {
  atomic_fetch_sub(&w->b->waiters, 1);
}
