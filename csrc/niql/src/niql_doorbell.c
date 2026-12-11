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
 * Doorbell: one sleeper, any number of ringers. A snapshot-tagged token
 * handshake, generalized: shared or process-private block, an optional
 * eventfd mirror for fd pollers, and an owner count.
 *
 * Block, one 64-byte line (layout ABI 1):
 *   seq          the futex word; every ring advances it
 *   token        0, or (ARMED | FDARM) | the sleeper's snapshot of seq, from
 *                its arm until a ringer consumes it or the park/disarm ends
 *   closed       set once by close(); waits then return -EPIPE
 *   outstanding  work this side still owns (begin/end)
 *
 * Handshake (every access to seq, token and closed is seq_cst; on Arm
 * LDADDAL/CASAL/LDAR/STLR, never LDAPR):
 *   sleeper  seen = seq (before or after checking work); token = ARMED|seen
 *            (announce); re-check work; park: closed? -> -EPIPE; seq != seen?
 *            -> NIQL_CHANGED with no syscall; else FUTEX_WAIT(seq, seen); then
 *            token = 0.
 *   ringer   publish work; mine = ++seq (SC RMW); t = token (SC load); if t is
 *            armed with a snapshot older than mine and CAS(t -> 0) succeeds:
 *            FUTEX_WAKE(seq, 1), or one mirror write if the poller armed FDARM.
 * Dekker pair: the sleeper's SC store of the token then SC load of seq,
 * against the ringer's SC RMW of seq then SC load of the token. Either the
 * sleeper sees the increment (no sleep), or the ringer sees the token; its
 * increment follows the snapshot, so it may consume the token and its wake
 * reaches the parked sleeper (or the futex compare fails with EAGAIN). The
 * snapshot tag stops a stale ringer (increment already in the snapshot) from
 * consuming the token: the untagged variant loses a wake with two ringers
 * (models/handshake_check.py). One wake syscall per park; none when nobody
 * is parked.
 */
#include "niql_internal.h"

#include <stdlib.h>

#define ARMED (1ull << 32)
#define FDARM (1ull << 33)

typedef struct {
  _Atomic uint32_t magic;
  uint32_t layout_abi;
  _Atomic uint32_t seq;
  _Atomic uint32_t closed;
  _Atomic uint64_t token;
  _Atomic uint32_t outstanding;
  uint32_t reserved;
  uint64_t nonce;
  char pad[NIQL_DOORBELL_BYTES - 40];
} Block;

_Static_assert(sizeof(Block) == NIQL_DOORBELL_BYTES, "doorbell block layout");
/* The shared layout, field by field (vLLM's, layout ABI 1). Two processes map
 * these bytes, so any change needs a new layout version; these lines then fail
 * first. */
_Static_assert(offsetof(Block, magic) == 0, "doorbell block layout");
_Static_assert(offsetof(Block, layout_abi) == 4, "doorbell block layout");
_Static_assert(offsetof(Block, seq) == 8, "doorbell block layout");
_Static_assert(offsetof(Block, closed) == 12, "doorbell block layout");
_Static_assert(offsetof(Block, token) == 16, "doorbell block layout");
_Static_assert(offsetof(Block, outstanding) == 24, "doorbell block layout");
_Static_assert(offsetof(Block, reserved) == 28, "doorbell block layout");
_Static_assert(offsetof(Block, nonce) == 32, "doorbell block layout");
_Static_assert(offsetof(Block, pad) == 40, "doorbell block layout");

struct niql_doorbell {
  Block* b;
  void* alloc;
  int private_;
  int armed, fd_armed;
  int rfd, wfd;
  niql__acounters c;
};

static int32_t check_block(Block* b, uint64_t nonce) {
  /* seq_cst (LDAR), not acquire: no LDAPR anywhere in niql (isa_audit.sh). */
  if (atomic_load(&b->magic) != NIQL_DOORBELL_MAGIC ||
      b->layout_abi != NIQL_DOORBELL_LAYOUT_ABI) {
    return -EPROTO;
  }
  if (nonce && b->nonce != nonce) {
    return -EACCES;
  }
  if (!atomic_is_lock_free(&b->seq) || !atomic_is_lock_free(&b->token)) {
    return -ENOTSUP;
  }
  return 0;
}

int32_t niql_doorbell_open(void* mem, size_t bytes, uint64_t nonce,
                           uint32_t flags, niql_doorbell** out) {
  if (!out) {
    return -EINVAL;
  }
  *out = NULL;
  int private_ = (flags & NIQL_DB_PRIVATE) != 0;
  int create = (flags & NIQL_DB_CREATE) != 0;
  if ((flags & NIQL_DB_FD_MIRROR) && !private_) {
    return -EINVAL;
  }
  void* alloc = NULL;
  if (!mem) {
    if (!private_) {
      return -EINVAL;
    }
    /* Its own 128-B block: no other object's refcount shares the line. */
    alloc = aligned_alloc(128, 128);
    if (!alloc) {
      return -ENOMEM;
    }
    memset(alloc, 0, 128);
    mem = alloc;
    bytes = 128;
    create = 1;
  }
  Block* b = mem;
  if ((uintptr_t)b % 64 || bytes < NIQL_DOORBELL_BYTES) {
    free(alloc);
    return -EFAULT;
  }
  if (create) {
    /* Before any peer attaches: the creator exports the name afterwards. */
    memset((void*)b, 0, NIQL_DOORBELL_BYTES);
    b->layout_abi = NIQL_DOORBELL_LAYOUT_ABI;
    b->nonce = nonce;
    atomic_init(&b->seq, 0);
    atomic_init(&b->closed, 0);
    atomic_init(&b->token, 0);
    atomic_init(&b->outstanding, 0);
    atomic_store_explicit(&b->magic, NIQL_DOORBELL_MAGIC, memory_order_release);
  }
  int32_t r = check_block(b, nonce);
  if (r) {
    free(alloc);
    return r;
  }
  niql_doorbell* d = calloc(1, sizeof *d);
  if (!d) {
    free(alloc);
    return -ENOMEM;
  }
  d->b = b;
  d->alloc = alloc;
  d->private_ = private_;
  d->rfd = d->wfd = -1;
  if (flags & NIQL_DB_FD_MIRROR) {
    int e = niql__mirror_open(&d->rfd, &d->wfd);
    if (e) {
      free(alloc);
      free(d);
      return -e;
    }
  }
  *out = d;
  return 0;
}

void niql_doorbell_free(niql_doorbell* d) {
  if (!d) {
    return;
  }
  niql__mirror_close(d->rfd, d->wfd);
  free(d->alloc);
  free(d);
}

/* Shared by ring() and end(). */
static int32_t ring(niql_doorbell* d) {
  Block* b = d->b;
  NIQL_ACOUNTER_INC(&d->c, notifies);
  const uint32_t mine = atomic_fetch_add(&b->seq, 1) + 1;
  uint64_t t = atomic_load(&b->token);
  if ((t & (ARMED | FDARM)) && (int32_t)(mine - (uint32_t)t) > 0 &&
      atomic_compare_exchange_strong(&b->token, &t, 0)) {
    if (t & FDARM) {
      NIQL_ACOUNTER_INC(&d->c, fd_writes);
      int e = d->wfd >= 0 ? niql__mirror_write(d->wfd) : EBADF;
      return e ? -e : 1;
    }
    NIQL_ACOUNTER_INC(&d->c, wakes);
    int e = niql__futex_wake(&b->seq, 1, d->private_);
    return e ? -e : 1;
  }
  NIQL_ACOUNTER_INC(&d->c, wakes_skipped);
  return 0;
}

int32_t niql_doorbell_ring(niql_doorbell* d) { return d ? ring(d) : -EINVAL; }

uint32_t niql_doorbell_value(const niql_doorbell* d) {
  return atomic_load(&d->b->seq);
}

int32_t niql_doorbell_arm(niql_doorbell* d, uint32_t* seen) {
  if (!d || !seen) {
    return -EINVAL;
  }
  if (d->armed || d->fd_armed) {
    return -EBUSY;
  }
  const uint32_t s = atomic_load(&d->b->seq);
  atomic_store(&d->b->token, ARMED | s);
  d->armed = 1;
  *seen = s;
  return 0;
}

int32_t niql_doorbell_arm_at(niql_doorbell* d, uint32_t seen) {
  if (!d) {
    return -EINVAL;
  }
  if (d->armed || d->fd_armed) {
    return -EBUSY;
  }
  atomic_store(&d->b->token, ARMED | seen);
  d->armed = 1;
  return 0;
}

int32_t niql_doorbell_disarm(niql_doorbell* d) {
  if (!d || !d->armed) {
    return -EINVAL;
  }
  atomic_store(&d->b->token, 0);
  d->armed = 0;
  return 0;
}

int32_t niql_doorbell_park(niql_doorbell* d, uint32_t seen,
                           uint64_t deadline_ns) {
  if (!d || !d->armed) {
    return -EINVAL;
  }
  Block* b = d->b;
  NIQL_ACOUNTER_INC(&d->c, waits);
  int32_t r;
  if (atomic_load(&b->closed)) {
    r = -EPIPE;
  } else if (atomic_load(&b->seq) != seen) {
    NIQL_ACOUNTER_INC(&d->c,
                      recheck_ready); /* rung after the snapshot: no syscall */
    r = NIQL_CHANGED;
  } else if (deadline_ns != NIQL_FOREVER &&
             niql__monotonic_ns() >= deadline_ns) {
    NIQL_ACOUNTER_INC(&d->c, timeouts);
    r = -ETIMEDOUT;
  } else {
    NIQL_ACOUNTER_INC(&d->c, parks);
    NIQL_HOOK(NIQL_HOOK_BEFORE_PARK);
    int e = niql__futex_wait(&b->seq, seen, deadline_ns, d->private_);
    if (!e) {
      if (atomic_load(&b->closed)) {
        r = -EPIPE;
      } else {
        NIQL_ACOUNTER_INC(&d->c, woken);
        /* A wake whose decision belonged to an earlier park can land here;
         * the caller re-checks anyway. */
        if (atomic_load(&b->seq) == seen) {
          NIQL_ACOUNTER_INC(&d->c, spurious);
        }
        r = NIQL_WOKEN;
      }
    } else if (e == EAGAIN) {
      NIQL_ACOUNTER_INC(&d->c, parks_changed);
      r = NIQL_CHANGED;
    } else if (e == ETIMEDOUT) {
      /* An answer that is already there wins over the deadline. */
      if (atomic_load(&b->seq) != seen) {
        NIQL_ACOUNTER_INC(&d->c, timeouts_with_work);
        r = NIQL_CHANGED;
      } else {
        NIQL_ACOUNTER_INC(&d->c, timeouts);
        r = -ETIMEDOUT;
      }
    } else if (e == EINTR) {
      NIQL_ACOUNTER_INC(&d->c, interrupted);
      r = -EINTR;
    } else {
      r = -e;
    }
  }
  atomic_store(&b->token, 0);
  d->armed = 0;
  return r;
}

int32_t niql_doorbell_wait(niql_doorbell* d, uint32_t seen,
                           uint64_t deadline_ns) {
  int32_t r = niql_doorbell_arm_at(d, seen);
  if (r) {
    return r;
  }
  return niql_doorbell_park(d, seen, deadline_ns);
}

int32_t niql_doorbell_close(niql_doorbell* d) {
  if (!d) {
    return -EINVAL;
  }
  Block* b = d->b;
  atomic_store(&b->closed, 1);
  atomic_fetch_add(&b->seq, 1);
  int e = niql__futex_wake(&b->seq, INT_MAX, d->private_);
  if (d->wfd >= 0) {
    int e2 = niql__mirror_write(d->wfd);
    if (!e) {
      e = e2;
    }
  }
  return e ? -e : 0;
}

int32_t niql_doorbell_closed(const niql_doorbell* d) {
  return d ? (int32_t)(atomic_load(&d->b->closed) != 0) : -EINVAL;
}

int niql_doorbell_fd(const niql_doorbell* d) { return d ? d->rfd : -1; }

int32_t niql_doorbell_fd_arm(niql_doorbell* d, uint32_t seen) {
  if (!d || d->rfd < 0) {
    return -EINVAL;
  }
  if (d->armed || d->fd_armed) {
    return -EBUSY;
  }
  Block* b = d->b;
  NIQL_ACOUNTER_INC(&d->c, waits);
  atomic_store(&b->token, FDARM | seen);
  if (atomic_load(&b->seq) != seen || atomic_load(&b->closed)) {
    atomic_store(&b->token, 0);
    NIQL_ACOUNTER_INC(&d->c, recheck_ready);
    return 0;
  }
  d->fd_armed = 1;
  return 1;
}

int32_t niql_doorbell_fd_disarm(niql_doorbell* d) {
  if (!d || !d->fd_armed) {
    return -EINVAL;
  }
  atomic_store(&d->b->token, 0);
  d->fd_armed = 0;
  return 0;
}

int32_t niql_doorbell_fd_drain(niql_doorbell* d) {
  if (!d || d->rfd < 0) {
    return -EINVAL;
  }
  niql__mirror_drain(d->rfd);
  return 0;
}

int32_t niql_doorbell_begin(niql_doorbell* d) {
  if (!d) {
    return -EINVAL;
  }
  atomic_fetch_add(&d->b->outstanding, 1);
  return 0;
}

int32_t niql_doorbell_end(niql_doorbell* d) {
  if (!d) {
    return -EINVAL;
  }
  uint32_t before = atomic_fetch_sub(&d->b->outstanding, 1);
  if (before == 0) {
    atomic_fetch_add(&d->b->outstanding, 1); /* undo: end() without begin() */
    return -EINVAL;
  }
  return ring(d);
}

uint32_t niql_doorbell_outstanding(const niql_doorbell* d) {
  return atomic_load(&d->b->outstanding);
}

int32_t niql_doorbell_stats(const niql_doorbell* d, niql_stats* out) {
  if (!d || !out) {
    return -EINVAL;
  }
  niql__acounters_copy(&d->c, out);
  return 0;
}

/* ---- internal hooks for the wait set ---- */
NIQL_HIDDEN _Atomic uint32_t* niql__db_word(niql_doorbell* d, int* private_) {
  *private_ = d->private_;
  return &d->b->seq;
}

NIQL_HIDDEN int niql__db_ready(niql_doorbell* d, uint32_t seen) {
  return atomic_load(&d->b->closed) || atomic_load(&d->b->seq) != seen;
}

NIQL_HIDDEN int niql__db_announce(niql_doorbell* d, uint32_t seen) {
  return niql_doorbell_arm_at(
      d, seen); /* One body; the wait set never passes NULL */
}

NIQL_HIDDEN void niql__db_unannounce(niql_doorbell* d) {
  atomic_store(&d->b->token, 0);
  d->armed = 0;
}

NIQL_HIDDEN int niql__db_fd_announce(niql_doorbell* d, uint32_t seen) {
  return niql_doorbell_fd_arm(d, seen);
}

NIQL_HIDDEN void niql__db_fd_unannounce(niql_doorbell* d) {
  if (d->fd_armed) {
    niql_doorbell_fd_disarm(d);
  }
}

NIQL_HIDDEN int niql__db_has_fd(const niql_doorbell* d) { return d->rfd >= 0; }
