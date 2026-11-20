/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
 * One writer, N readers with per-reader acks, in shared memory (layout ABI 1).
 * Every atomic is seq_cst (the unsuffixed atomic_* calls), and the waits and
 * wakes are futex calls through niql_os.c. The C handle has one owner thread;
 * NIQL_STATS adds owner-thread counters and, on the ETIMEDOUT path only, one
 * diagnostic readiness check for timeouts_with_work.
 *
 * The read linger touches no shared word.
 */
#include "niql_internal.h"

#include <sched.h>
#include <stdlib.h>

#define MAGIC NIQL_RING_MAGIC
#define HEADER_BYTES NIQL_RING_HEADER_BYTES
#define MAX_READERS NIQL_RING_MAX_READERS

typedef struct {
    _Atomic uint32_t magic;
    uint32_t abi, readers, capacity, stride;
    _Atomic uint64_t published;
    _Atomic uint32_t data_event, reader_waiters, writer_waiting, writer_closed;
} Header;

typedef struct {
    _Atomic uint64_t consumed;
    _Atomic uint32_t event, closed;
} Reader;

_Static_assert(sizeof(Header) <= HEADER_BYTES, "header overflow");
_Static_assert(sizeof(Reader) == 16, "unexpected atomic ABI");
_Static_assert(sizeof(_Atomic uint32_t) == 4, "futex word must be 32 bits");
/* The shared layout, field by field (vLLM's, layout ABI 1: its fields end at 48). Two
 * processes map these bytes, so any change needs a new layout version; these lines then fail
 * first. */
_Static_assert(offsetof(Header, magic) == 0, "ring header layout");
_Static_assert(offsetof(Header, abi) == 4, "ring header layout");
_Static_assert(offsetof(Header, readers) == 8, "ring header layout");
_Static_assert(offsetof(Header, capacity) == 12, "ring header layout");
_Static_assert(offsetof(Header, stride) == 16, "ring header layout");
_Static_assert(offsetof(Header, published) == 24, "ring header layout");
_Static_assert(offsetof(Header, data_event) == 32, "ring header layout");
_Static_assert(offsetof(Header, reader_waiters) == 36, "ring header layout");
_Static_assert(offsetof(Header, writer_waiting) == 40, "ring header layout");
_Static_assert(offsetof(Header, writer_closed) == 44, "ring header layout");
_Static_assert(sizeof(Header) == 48, "ring header layout");
_Static_assert(HEADER_BYTES == 128, "ring header block");
_Static_assert(offsetof(Reader, consumed) == 0, "ring reader layout");
_Static_assert(offsetof(Reader, event) == 8, "ring reader layout");
_Static_assert(offsetof(Reader, closed) == 12, "ring reader layout");

struct niql_ring_ep {
    Header *h; /* NULL after niql_ring_close */
    int32_t rank;
    int acquired;
    uint64_t seq;
    niql_stats st;
    /* Reader, owner thread: this read's linger. linger_until is the current slice's end;
     * linger_left the slices left. */
    uint32_t linger_left;
    uint64_t linger_every_ns, linger_until;
    /* cancel() may run on any thread while the owner closes: users counts calls past the closing
     * check; close sets closing, then waits for users to drain. */
    _Atomic uint32_t users, closing;
};

static Reader *
reader(Header *h, unsigned i) {
    return (Reader *)((char *)h + HEADER_BYTES + i * h->stride);
}

static int
wake_word(_Atomic uint32_t *word, int count) {
    return niql__futex_wake(word, count, 0);
}

/* 0 for woken and for EAGAIN, else errno. *changed reports
 * EAGAIN for the counters only. */
static int
park(_Atomic uint32_t *word, uint32_t expected, uint64_t deadline_ns, int *changed) {
    int e = niql__futex_wait(word, expected, deadline_ns, 0);
    *changed = e == EAGAIN;
    return e == EAGAIN ? 0 : e;
}

/* Return 1 if ready, 0 if blocked, or negative errno. This is the
 * only predicate implementation; both the fast path and the registered slow
 * path use it. */
static int
readiness(niql_ring_ep *e, unsigned *lagging) {
    Header *h = e->h;
    if (e->rank < 0) {
        if (atomic_load(&h->writer_closed)) {
            return -ECANCELED;
        }
        if (e->seq == UINT64_MAX) {
            return -EOVERFLOW;
        }
        int blocked = 0;
        for (unsigned i = 0; i < h->readers; ++i) {
            Reader *r = reader(h, i);
            if (atomic_load(&r->closed)) {
                return -EPIPE;
            }
            uint64_t done = atomic_load(&r->consumed);
            if (done > e->seq) {
                return -EPROTO;
            }
            if (!blocked && e->seq - done >= h->capacity) {
                *lagging = i;
                blocked = 1;
            }
        }
        /* Inspect every peer's closure, even if an earlier peer is lagging.
         * Otherwise a dead later peer could leave the writer asleep forever. */
        return !blocked;
    }
    Reader *r = reader(h, (unsigned)e->rank);
    if (atomic_load(&r->closed)) {
        return -ECANCELED;
    }
    uint64_t published = atomic_load(&h->published);
    if (published < e->seq || published - e->seq > h->capacity) {
        return -EPROTO;
    }
    if (published != e->seq) {
        return 1; /* drain committed messages after close */
    }
    return atomic_load(&h->writer_closed) ? -EPIPE : 0;
}

static int
timed_out(niql_ring_ep *e) {
#if NIQL_STATS
    unsigned lag = 0;
    e->st.timeouts++;
    if (readiness(e, &lag) > 0) {
        e->st.timeouts_with_work++; /* diagnostic only */
    }
#else
    (void)e;
#endif
    return ETIMEDOUT;
}

/* The reader's linger slice as a park bound, when it ends before the deadline. */
static uint64_t
linger_bound(niql_ring_ep *e, uint64_t deadline_ns, int *lingered) {
    *lingered = 0;
    if (!e->linger_left || deadline_ns <= e->linger_until) {
        return deadline_ns;
    }
    *lingered = 1;
    return e->linger_until;
}

/* the linger's slices in the park bound. */
static int
await_ready(niql_ring_ep *e, uint64_t deadline_ns) {
    Header *h = e->h;
    unsigned lagging = 0;
    int woke = 0;
#if NIQL_STATS
    int first = 1;
#endif
    for (;;) {
        int ready = readiness(e, &lagging);
#if NIQL_STATS
        if (ready && first) {
            e->st.fast++;
        }
        first = 0;
#endif
        if (ready) {
            return ready > 0 ? 0 : -ready;
        }
        if (woke) {
            NIQL_COUNT(&e->st, spurious);
            woke = 0;
        }
        NIQL_HOOK(NIQL_HOOK_AFTER_CHECK);
        uint64_t now = niql__monotonic_ns();
        if (deadline_ns != NIQL_FOREVER && now >= deadline_ns) {
            return timed_out(e);
        }

        _Atomic uint32_t *waiters = e->rank < 0 ? &h->writer_waiting : &h->reader_waiters;
        _Atomic uint32_t *event = e->rank < 0 ? &reader(h, lagging)->event : &h->data_event;
        /* SC registration before final predicate check, paired with SC
         * publication before reading waiters. Neither side can miss both.
         * Snapshot the doorbell BEFORE recheck: cancellation also increments it. */
        atomic_fetch_add(waiters, 1);
        uint32_t expected = atomic_load(event);
        unsigned rechecked_lagging = lagging;
        ready = readiness(e, &rechecked_lagging);
        int error = 0, changed = 0, parked = 0, lingered = 0;
        if (!ready && (e->rank >= 0 || rechecked_lagging == lagging)) {
            uint64_t bound = linger_bound(e, deadline_ns, &lingered);
#if NIQL_STATS && NIQL_STATS_TIME
            uint64_t t0 = niql__monotonic_ns();
#endif
            NIQL_HOOK(NIQL_HOOK_BEFORE_PARK);
            error = park(event, expected, bound, &changed);
            parked = 1;
#if NIQL_STATS
            e->st.parks++;
            if (changed) {
                e->st.parks_changed++;
            } else if (!error) {
                e->st.woken++;
            }
#if NIQL_STATS_TIME
            e->st.park_ns += niql__monotonic_ns() - t0;
#endif
#endif
        }
#if NIQL_STATS
        else if (ready)
            e->st.recheck_ready++;
#endif
        atomic_fetch_sub(waiters, 1);
        if (ready) {
            return ready > 0 ? 0 : -ready;
        }
        if (error == ETIMEDOUT &&
            lingered) { /* a linger slice ended: the next one, or the deadline */
            NIQL_COUNT(&e->st, linger_slices);
            if (--e->linger_left) {
                e->linger_until = niql__monotonic_ns() + e->linger_every_ns;
            }
            continue;
        }
        if (error == ETIMEDOUT) {
            return timed_out(e);
        }
        if (error) {
#if NIQL_STATS
            if (error == EINTR) {
                e->st.interrupted++;
            }
#endif
            return error;
        }
        if (parked) {
            woke = 1;
        }
    }
}

size_t
niql_ring_control_bytes(uint32_t readers, uint32_t stride) {
    return (size_t)HEADER_BYTES + (size_t)readers * stride;
}

int32_t
niql_ring_geometry_valid(uint32_t readers,
                         uint32_t capacity,
                         uint32_t stride,
                         int32_t rank,
                         uint32_t flags) {
    int create = (flags & NIQL_RING_CREATE) != 0;
    if (flags & ~NIQL_RING_CREATE) {
        return -EINVAL; /* a flag this layout does not know */
    }
    if (!readers || readers > MAX_READERS || !capacity || capacity > INT_MAX || rank < -1 ||
        rank >= (int)readers || (stride != 16 && stride != 128) || (create && rank != -1)) {
        return -EINVAL;
    }
    return 0;
}

int32_t
niql_ring_open(void *control,
               size_t control_bytes,
               uint32_t readers,
               uint32_t capacity,
               uint32_t stride,
               int32_t rank,
               uint32_t flags,
               niql_ring_ep **out) {
    if (!out) {
        return -EINVAL;
    }
    *out = NULL;
    int32_t g = niql_ring_geometry_valid(readers, capacity, stride, rank, flags);
    if (g) {
        return g;
    }
    const uint32_t abi = NIQL_RING_LAYOUT_ABI; /* a block of another layout is refused below */
    Header *h = control;
    if (!h || (uintptr_t)h % HEADER_BYTES || control_bytes < HEADER_BYTES + readers * stride) {
        return -EFAULT;
    }
    if (flags & NIQL_RING_CREATE) {
        memset(h, 0, HEADER_BYTES + readers * stride);
        atomic_init(&h->magic, 0);
        h->abi = abi;
        h->readers = readers;
        h->capacity = capacity;
        h->stride = stride;
        atomic_init(&h->published, 0);
        atomic_init(&h->data_event, 0);
        atomic_init(&h->reader_waiters, 0);
        atomic_init(&h->writer_waiting, 0);
        atomic_init(&h->writer_closed, 0);
        for (unsigned i = 0; i < readers; ++i) {
            Reader *r = reader(h, i);
            atomic_init(&r->consumed, 0);
            atomic_init(&r->event, 0);
            atomic_init(&r->closed, 0);
        }
        atomic_store(&h->magic, MAGIC);
    }
    if (atomic_load(&h->magic) != MAGIC || h->abi != abi || h->readers != readers ||
        h->capacity != capacity || h->stride != stride) {
        return -EPROTO;
    }
    if (!atomic_is_lock_free(&h->published) || !atomic_is_lock_free(&h->data_event) ||
        !atomic_is_lock_free(&reader(h, 0)->consumed)) {
        return -ENOTSUP;
    }
    niql_ring_ep *e = calloc(1, sizeof *e);
    if (!e) {
        return -ENOMEM;
    }
    e->h = h;
    e->rank = rank;
    e->seq = rank < 0 ? atomic_load(&h->published) : atomic_load(&reader(h, rank)->consumed);
    e->st.size = (uint32_t)sizeof e->st;
    atomic_init(&e->users, 0);
    atomic_init(&e->closing, 0);
    *out = e;
    return 0;
}

void
niql_ring_free(niql_ring_ep *e) {
    free(e);
}

static int32_t
acquire(niql_ring_ep *e, uint64_t deadline_ns, uint32_t linger, uint64_t every_ns, uint64_t *slot) {
    if (!e || !slot) {
        return -EINVAL;
    }
    if (!e->h) {
        return -EBADF;
    }
    /* a reader only; at most 8 slices of 0 < every <= 1 s. */
    if (linger && (e->rank < 0 || linger > 8 || !every_ns || every_ns > 1000000000ull)) {
        return -EINVAL;
    }
    if (e->acquired) {
        return -EBUSY;
    }
    /* The linger's first slice starts with the read, as a capped wait did. */
    e->linger_left = linger;
    e->linger_every_ns = linger ? every_ns : 0;
    e->linger_until = linger ? niql__monotonic_ns() + every_ns : 0;
    NIQL_COUNT(&e->st, waits);
    int error = await_ready(e, deadline_ns);
    if (error) {
        return -error;
    }
    e->acquired = 1;
    *slot = e->seq % e->h->capacity;
    return 0;
}

int32_t
niql_ring_acquire_linger(niql_ring_ep *e,
                         uint64_t deadline_ns,
                         uint32_t linger,
                         uint64_t every_ns,
                         uint64_t *slot) {
    return acquire(e, deadline_ns, linger, every_ns, slot);
}

int32_t
niql_ring_acquire(niql_ring_ep *e, uint64_t deadline_ns, uint64_t *slot) {
    return acquire(e, deadline_ns, 0, 0, slot);
}

uint32_t
niql_ring_linger_left(const niql_ring_ep *e) {
    return e ? e->linger_left : 0;
}

int32_t
niql_ring_try_acquire(niql_ring_ep *e, uint64_t *slot) {
    if (!e || !slot) {
        return -EINVAL;
    }
    if (!e->h) {
        return -EBADF;
    }
    if (e->acquired) {
        return -EBUSY;
    }
    unsigned lagging = 0;
    int ready = readiness(e, &lagging);
    if (ready == 0) {
        return -EAGAIN;
    }
    if (ready < 0) {
        return ready;
    }
    NIQL_COUNT(&e->st, waits);
    NIQL_COUNT(&e->st, fast);
    e->acquired = 1;
    *slot = e->seq % e->h->capacity;
    return 0;
}

int32_t
niql_ring_release(niql_ring_ep *e, int commit) {
    if (!e || !e->acquired) {
        return -EINVAL;
    }
    Header *h = e->h;
    e->acquired = 0;
    int error = 0, woke = 0;
    if (e->rank < 0) {
        if (!commit) {
            return 0;
        }
        if (atomic_load(&h->writer_closed)) {
            return -ECANCELED;
        }
        atomic_store(&h->published, ++e->seq);
        atomic_fetch_add(&h->data_event, 1);
        if (atomic_load(&h->reader_waiters)) {
            woke = 1;
            error = wake_word(&h->data_event, INT_MAX);
        }
    } else {
        Reader *r = reader(h, (unsigned)e->rank);
        atomic_store(&r->consumed, ++e->seq);
        atomic_fetch_add(&r->event, 1);
        if (atomic_load(&h->writer_waiting)) {
            woke = 1;
            error = wake_word(&r->event, 1);
        }
    }
#if NIQL_STATS
    e->st.notifies++;
    if (woke) {
        e->st.wakes++;
    } else {
        e->st.wakes_skipped++;
    }
#else
    (void)woke;
#endif
    return error ? -error : 0;
}

/* The users protocol (seq_cst) : users++ then a load of closing, against close's
 * exchange of closing then a load of users. A call on another thread either sees closing and
 * backs off, or close sees it in flight and waits. Returns the block, or NULL when closing. */
static Header *
enter(niql_ring_ep *e) {
    atomic_fetch_add(&e->users, 1);
    return atomic_load(&e->closing) ? NULL : e->h;
}

static void
leave(niql_ring_ep *e) {
    atomic_fetch_sub(&e->users, 1);
}

int32_t
niql_ring_cancel(niql_ring_ep *e) { /* any thread */
    if (!e) {
        return -EINVAL;
    }
    Header *h = enter(e);
    if (!h) {
        leave(e);
        return -EBADF;
    }
    if (e->rank < 0) {
        atomic_store(&h->writer_closed, 1);
    } else {
        atomic_store(&reader(h, (unsigned)e->rank)->closed, 1);
    }
    /* Always advance doorbells, even with no registered waiter yet. */
    atomic_fetch_add(&h->data_event, 1);
    int error = wake_word(&h->data_event, INT_MAX);
    for (unsigned i = 0; i < h->readers; ++i) {
        Reader *r = reader(h, i);
        atomic_fetch_add(&r->event, 1);
        int current = wake_word(&r->event, INT_MAX);
        if (current) {
            error = current;
        }
    }
    leave(e);
    return error ? -error : 0;
}

int32_t
niql_ring_close(niql_ring_ep *e) { /* the owner */
    if (!e) {
        return -EINVAL;
    }
    if (e->acquired) {
        return -EBUSY;
    }
    if (atomic_exchange(&e->closing, 1)) {
        return 0;
    }
    while (atomic_load(&e->users)) {
        sched_yield(); /* a cancel in flight is a few syscalls long */
    }
    e->h = NULL;
    return 0;
}

int32_t
niql_ring_readable(niql_ring_ep *e) {
    if (!e || e->rank < 0) {
        return -EINVAL;
    }
    if (!e->h) {
        return -EBADF;
    }
    if (e->acquired) {
        return -EBUSY;
    }
    unsigned lagging = 0;
    return readiness(e, &lagging);
}

int32_t
niql_ring_snapshot_get(const niql_ring_ep *e, niql_ring_snapshot *out) {
    if (!e || !out) {
        return -EINVAL;
    }
    if (!e->h) {
        return -EBADF;
    }
    niql_ring_snapshot s;
    memset(&s, 0, sizeof s);
    s.size = (uint32_t)sizeof s;
    s.published = atomic_load(&e->h->published);
    s.reader_waiters = atomic_load(&e->h->reader_waiters);
    s.writer_waiting = atomic_load(&e->h->writer_waiting);
    s.writer_closed = atomic_load(&e->h->writer_closed);
    s.layout_abi = NIQL_RING_LAYOUT_ABI;
    niql__copy_out(out, &s, s.size);
    return 0;
}

int32_t
niql_ring_stats(const niql_ring_ep *e, niql_stats *out) {
    if (!e || !out) {
        return -EINVAL;
    }
    niql_stats s = e->st;
    niql__copy_out(out, &s, sizeof s);
    return 0;
}

int32_t
niql_ring_rank(const niql_ring_ep *e) {
    return e ? e->rank : -EINVAL;
}

uint32_t
niql_ring_capacity(const niql_ring_ep *e) {
    return e && e->h ? e->h->capacity : 0;
}

/* ---- internal hooks for the wait set (niql_waitset.c) ---- */
NIQL_HIDDEN int
niql__ring_ready(niql_ring_ep *e) {
    unsigned lag = 0;
    return readiness(e, &lag);
}

NIQL_HIDDEN _Atomic uint32_t *
niql__ring_reader_announce(niql_ring_ep *e, uint32_t *expected) {
    Header *h = e->h;
    atomic_fetch_add(&h->reader_waiters, 1);
    *expected = atomic_load(&h->data_event);
    return &h->data_event;
}

NIQL_HIDDEN void
niql__ring_reader_unannounce(niql_ring_ep *e) {
    atomic_fetch_sub(&e->h->reader_waiters, 1);
}

NIQL_HIDDEN int
niql__ring_is_reader(const niql_ring_ep *e) {
    return e->h && e->rank >= 0 && !e->acquired;
}
