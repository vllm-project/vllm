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
 * niql.h -- CPU-to-CPU wake-ups and queues that wait without polling.
 * C ABI, major version 2. NIQL is not published separately: engines vendor
 * pinned snapshots, and a copy's NIQL_VERSION file pins its release. A copy
 * may hold only some of the sources (a profile): a declaration whose source
 * the copy does not hold is not compiled there.
 *
 * ABI policy:
 *   - Within major version 2 this header is append-only: new functions and
 *     new constants only. Every option/result struct starts with `size` and
 *     only grows at its end; nothing is reordered or shrunk.
 *   - Every shared-memory object has its own magic and layout ABI word,
 *     bumped on any layout change, so mismatched peers refuse to attach.
 *     The ring's layout is layout ABI 1.
 *   - Handles are opaque. Status codes are int32_t: 0 or a positive outcome
 *     code on success, a negative errno on failure.
 *   - Deadlines are absolute CLOCK_MONOTONIC nanoseconds. NIQL_NO_WAIT (0)
 *     means "check once, never sleep"; NIQL_FOREVER means no deadline.
 *   - Nothing on a hot path allocates. Setup calls may allocate and syscall.
 *
 * The wait rule every construct follows:
 *   sleeper: check every source; announce (SC RMW or SC store); snapshot the
 *            futex word (SC load); re-check every source; park with the kernel
 *            comparing the word against the snapshot, so a publish that lands
 *            in between returns at once without sleeping.
 *   waker:   publish; bump the word (SC RMW); load the announcement (SC); make
 *            a wake syscall only if a sleeper is announced.
 *   Handshake words are seq_cst on both sides (on Arm: LDADDAL/CASAL/SWPAL,
 *   LDAR, STLR; never LDAPR). Acquire/release alone allows store buffering.
 *
 * Platforms: Linux x86_64 and aarch64 (futex, futex_waitv >= 5.16, eventfd).
 * A Darwin backend (os_sync_wait_on_address) exists only so the suite can run
 * on Arm Macs; it is not a supported deployment target and has no
 * futex_waitv (multi-word wait sets return -ENOSYS there).
 */
#ifndef NIQL_H_
#define NIQL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The ABI version. Within a major the header is append-only: a minor adds
 * calls, and fields at the end of size-versioned structs, and never removes;
 * removing anything takes a new major. */
#define NIQL_ABI_MAJOR 2
/* rc8.34: new values, no new calls or fields: the reason NIQL_REMOTE_R_SCAN,
 * the card reasons NIQL_REMOTE_X_SCAN (a card that could not be read; port 0
 * when its ports could not be listed) and NIQL_REMOTE_X_RESOURCES (describe's
 * card: out of memory), niql_pair_card.park_cpu_plus1's -1 (the rule found no
 * vector) and NIQL_TEAM_R_NO_CARD's lb_errno (a far card's scan that failed);
 * rc8.33: the team's zero-copy TCP frames (niql_remote_team_info's and _stats'
 * tails); rc8.32: the egress route of a socket bound to a source
 * (niql_remote_egress_route_from); rc8.30: niql_gpu's per-transfer choice
 * (niql_gpu_use, niql_gpu_plan, niql_gpu_row_stats_get); the TCP egress query's
 * output device (niql_remote_egress_route), a netdev's never rules by name
 * (niql_remote_netdev_rules) and the #21362 review's fixes; rc8.29: niql_load;
 * rc8.28: the team's TCP links; rc8.27: niql_remote_team */
#define NIQL_ABI_MINOR 9
#define NIQL_VERSION "1.0.0-rc8.34.3"

#define NIQL_NO_WAIT ((uint64_t)0)
#define NIQL_FOREVER UINT64_MAX

#if defined(__GNUC__)
  #define NIQL_API __attribute__((visibility("default")))
#else
  #define NIQL_API
#endif

/* Positive outcome codes of waits. NIQL_WOKEN: a parked waiter was woken, or
 * the source was ready. NIQL_CHANGED: the word moved from the snapshot, so no
 * sleep happened. */
#define NIQL_WOKEN 0
#define NIQL_CHANGED 1

/* ------------------------------------------------------------------ library */
NIQL_API uint32_t niql_abi_major(void);
NIQL_API uint32_t niql_abi_minor(void);
NIQL_API const char* niql_version(void);
/* CLOCK_MONOTONIC now, and now + ns saturating at NIQL_FOREVER - 1. */
NIQL_API uint64_t niql_now_ns(void);
NIQL_API uint64_t niql_deadline_in_ns(uint64_t ns);
/* For bindings without the header (ctypes): (NIQL_ABI_MAJOR << 16) | MINOR, and
 * the shared block sizes NIQL_DOORBELL_BYTES and NIQL_WAKEONLY_BYTES. */
NIQL_API uint32_t niql_abi(void);
NIQL_API size_t niql_doorbell_block_bytes(void);
NIQL_API size_t niql_wakeonly_block_bytes(void);
/* Trust check for a shared-memory segment before attaching: the
 * fd must belong to this effective user, grant nothing to group or others,
 * and hold at least min_bytes. 0, -EACCES (owner or mode), -EFAULT (size), or
 * -errno from fstat. Creating with a random name, O_CREAT|O_EXCL and mode
 * 0600, and unlinking once every peer attached, stay with the caller. */
NIQL_API int32_t niql_shm_fd_check(int fd, size_t min_bytes);

/* ----------------------------------------------------------------- logging
 * The library never prints. It reports rare events (a fallback
 * taken, a runtime library that did not load) through one process-wide hook,
 * and with no hook (the default) it says nothing. The hook runs on the thread
 * that hit the event, outside every library lock, and must not block or call
 * back into the library's waits. A message is NUL-terminated, at most 255
 * bytes, without a trailing newline. Removing the hook does not wait for a
 * call already in flight. */
typedef enum niql_log_level {
  NIQL_LOG_ERROR = 0,
  NIQL_LOG_WARN = 1,
  NIQL_LOG_INFO = 2,
  NIQL_LOG_DEBUG = 3,
} niql_log_level_t;

typedef void (*niql_log_fn_t)(niql_log_level_t level, const char* msg,
                              void* user);
/* Installs fn (NULL removes it); messages above max_level are dropped. 0, or
 * -EINVAL for a max_level outside NIQL_LOG_ERROR..NIQL_LOG_DEBUG. */
NIQL_API int32_t niql_set_log_fn(niql_log_fn_t fn, void* user,
                                 niql_log_level_t max_level);

/* ---------------------------------------------------------------- counters
 * Per handle. Owner-thread counters are plain; counters a handle may update
 * from several threads (doorbell/wake-only publishers) are relaxed atomics.
 * None lives in shared memory, so counters change neither the layout ABI nor
 * any peer's cache lines. Fields marked (T) are filled only in a build with
 * -DNIQL_STATS_TIME=1, which adds two clock reads per park.
 */
typedef struct niql_stats {
  uint32_t size; /* in: sizeof(niql_stats); out: bytes filled */
  uint32_t reserved;
  uint64_t waits; /* wait/acquire/park calls */
  uint64_t fast;  /* ready at the first check: no announce, no syscall */
  uint64_t recheck_ready; /* announced, then the re-check found work: no park */
  uint64_t parks;         /* futex wait syscalls issued */
  uint64_t parks_changed; /* ... that returned at once: the word had moved
                             (EAGAIN) */
  uint64_t woken;         /* ... that slept and were woken */
  uint64_t spurious; /* woken or EAGAIN, but the predicate still not ready */
  uint64_t timeouts; /* waits that returned -ETIMEDOUT */
  uint64_t timeouts_with_work; /* deadline hits where a final check found work
                                  (must stay 0) */
  uint64_t interrupted;        /* EINTR returns */
  uint64_t notifies;           /* publish/ring/release/notify calls */
  uint64_t wakes;              /* FUTEX_WAKE syscalls issued */
  uint64_t
      wakes_skipped; /* notifies that made no wake syscall (nobody announced) */
  uint64_t fd_writes;             /* eventfd mirror writes */
  uint64_t park_ns;               /* (T) time inside futex waits */
  uint64_t wait_hist_log2_ns[32]; /* (T) completed slow waits by log2(ns) */
  uint64_t linger_slices; /* reader: linger slices that ended with nothing
                             published */
} niql_stats;

/* Process-wide syscall counters of this library copy (relaxed atomics), for
 * the conformance suite's "zero syscalls" checks. */
typedef struct niql_syscall_counts {
  uint32_t size;
  uint32_t reserved;
  uint64_t futex_wait;  /* FUTEX_WAIT_BITSET (shared or private) */
  uint64_t futex_wake;  /* FUTEX_WAKE (shared or private) */
  uint64_t futex_waitv; /* futex_waitv */
  uint64_t fd_write;    /* eventfd/pipe mirror writes */
  uint64_t fd_read;     /* mirror drains */
  uint64_t poll;        /* poll/ppoll in fd wait sets */
  /* Park slices (Form B): */
  uint64_t timer_create; /* timerfd_create (Darwin test backend: kqueue) */
  uint64_t timer_set;    /* timerfd_settime arm/disarm calls (Darwin: kevent) */
  uint64_t timer_close;  /* timer fds closed */
} niql_syscall_counts;

NIQL_API void niql_syscall_counts_get(niql_syscall_counts* out);
NIQL_API void niql_syscall_counts_reset(void);

/* ===================================================================== ring
 * One writer, N readers (1..1024), per-reader acknowledgements: a control
 * plane in shared memory (layout ABI 1), with a read linger.
 * Payload slots live in the caller's ring; this owns publication order.
 *   writer: acquire (waits while the slowest reader is `capacity` behind)
 *           -> write slot `seq % capacity` -> release(commit) publishes it.
 *   reader: acquire (waits for the next publication) -> read the slot ->
 *           release acknowledges it.
 *   cancel: closes this participant and wakes every waiter; readers drain
 *           committed messages first, then see -EPIPE.
 * One owning thread per endpoint; niql_ring_cancel may be called from any
 * thread. A wait parks when its slot is not ready.
 */
#define NIQL_RING_MAGIC 0x41535131u /* vLLM's ring magic */
#define NIQL_RING_LAYOUT_ABI \
  1u /* the header's layout word; a block with another is -EPROTO */
#define NIQL_RING_HEADER_BYTES 128u
#define NIQL_RING_MAX_READERS 1024u
#define NIQL_RING_CREATE 0x1u /* writer only: initialize the control block */

typedef struct niql_ring_ep niql_ring_ep;

typedef struct niql_ring_snapshot {
  uint32_t size;
  uint32_t layout_abi;
  uint64_t published;
  uint32_t reader_waiters;
  uint32_t writer_waiting;
  uint32_t writer_closed;
  uint32_t reserved;
} niql_ring_snapshot;

/* Bytes the control block needs: NIQL_RING_HEADER_BYTES + readers * stride. */
NIQL_API size_t niql_ring_control_bytes(uint32_t readers, uint32_t stride);
/* 0 if the geometry and ownership are valid (what niql_ring_open checks first,
 * before it looks at the control block), else -EINVAL. */
NIQL_API int32_t niql_ring_geometry_valid(uint32_t readers, uint32_t capacity,
                                          uint32_t stride, int32_t rank,
                                          uint32_t flags);
/* control: >= niql_ring_control_bytes(), 128-byte aligned, shared by all
 * participants. rank: -1 = writer, 0..readers-1 = reader. stride: 16 or 128.
 * Errors: -EINVAL geometry/ownership; -EFAULT alignment or size; -EPROTO the
 * block holds another protocol or geometry; -ENOTSUP no lock-free atomics;
 * -ENOMEM. */
NIQL_API int32_t niql_ring_open(void* control, size_t control_bytes,
                                uint32_t readers, uint32_t capacity,
                                uint32_t stride, int32_t rank, uint32_t flags,
                                niql_ring_ep** out);
NIQL_API void niql_ring_free(
    niql_ring_ep* ep); /* handle only; no effect on peers; after niql_ring_close
                          when other threads may ring */
/* Wait until this endpoint's next slot is available, then hold it.
 * *slot = seq % capacity. Returns 0, -ETIMEDOUT, -ECANCELED (own side
 * closed), -EPIPE (peer closed; readers only after draining), -EOVERFLOW,
 * -EPROTO, -EINTR (a signal: call again with the same arguments), or -EBUSY
 * (a slot is already held). It parks at once when the slot is not ready. */
NIQL_API int32_t niql_ring_acquire(niql_ring_ep* ep, uint64_t deadline_ns,
                                   uint64_t* slot);
/* The decision fast path alone (e.g. under a GIL): 0 with the slot held,
 * -EAGAIN when not ready (no announce, no syscall), or acquire's errors. */
NIQL_API int32_t niql_ring_try_acquire(niql_ring_ep* ep, uint64_t* slot);
/* Writer: commit != 0 publishes the held slot, 0 aborts it. Reader: acks.
 * Returns 0, -EINVAL without a held slot, -ECANCELED (writer closed), or a
 * FUTEX_WAKE error. */
NIQL_API int32_t niql_ring_release(niql_ring_ep* ep, int commit);
NIQL_API int32_t niql_ring_cancel(niql_ring_ep* ep);
/* Reader without a held slot: 1 ready, 0 not yet, or the negative error an
 * acquire would return. No syscall; consumes nothing. -EINVAL for a writer,
 * -EBUSY while a slot is held. */
NIQL_API int32_t niql_ring_readable(niql_ring_ep* ep);
NIQL_API int32_t niql_ring_snapshot_get(const niql_ring_ep* ep,
                                        niql_ring_snapshot* out);
NIQL_API int32_t niql_ring_stats(const niql_ring_ep* ep, niql_stats* out);
NIQL_API int32_t niql_ring_rank(const niql_ring_ep* ep);
NIQL_API uint32_t niql_ring_capacity(const niql_ring_ep* ep);

/* The read linger touches no shared word.
 *
 * Read linger: a reader's acquire whose first `linger` parks (at most 8) are
 * each capped at every_ns (0 < every_ns <= 1 s), counted from the call; a
 * publication ends it. Then the wait goes on to the deadline as
 * niql_ring_acquire's. linger 0 is niql_ring_acquire. -EINVAL for a writer with
 * linger, or bounds outside these. */
NIQL_API int32_t niql_ring_acquire_linger(niql_ring_ep* ep,
                                          uint64_t deadline_ns, uint32_t linger,
                                          uint64_t every_ns, uint64_t* slot);
/* Reader: the linger slices the last acquire left unused (after a timeout). */
NIQL_API uint32_t niql_ring_linger_left(const niql_ring_ep* ep);
/* The owner closes its handle: waits out a cancel in flight on another thread,
 * then detaches from the block; later calls return -EBADF. -EBUSY while a slot
 * is held. Idempotent. Does not signal peers (niql_ring_cancel does). */
NIQL_API int32_t niql_ring_close(niql_ring_ep* ep);

/* ================================================================ doorbell
 * One sleeper, any number of ringers: "new work was published".
 * The sleeper's token is tagged with its snapshot, so the first ringer whose
 * increment follows the snapshot consumes it: one wake syscall per park, and
 * none while nobody is parked.
 *   sleeper: seen = value (before checking work) or arm(&seen) (after);
 *            check work; arm_at(seen) or arm(&seen); re-check; park(seen).
 *   ringer:  publish work; ring().
 * A process-private doorbell (NIQL_DB_PRIVATE) uses private futex operations;
 * a shared one lives in caller memory (>= NIQL_DOORBELL_BYTES, 64-B aligned).
 * Optional eventfd mirror (NIQL_DB_FD_MIRROR, private only): an fd poller
 * announces with fd_arm(seen) and the first later ring writes the fd once.
 * Owner count: begin()/end() track work this process still
 * owns; end() rings, so a pacing wait can skip when nothing is outstanding.
 */
#define NIQL_DOORBELL_MAGIC 0x42444351u /* "QCDB" */
#define NIQL_DOORBELL_LAYOUT_ABI 1u
#define NIQL_DOORBELL_BYTES 64u
#define NIQL_DB_CREATE 0x1u
#define NIQL_DB_PRIVATE 0x2u
#define NIQL_DB_FD_MIRROR 0x4u

typedef struct niql_doorbell niql_doorbell;

/* mem == NULL with NIQL_DB_PRIVATE: the library allocates a 128-B block.
 * nonce: stored at creation, compared at attach (0 = no check). Errors:
 * -EINVAL, -EFAULT alignment/size, -EPROTO magic/ABI, -EACCES nonce,
 * -ENOTSUP, -ENOMEM, -errno from eventfd. */
NIQL_API int32_t niql_doorbell_open(void* mem, size_t bytes, uint64_t nonce,
                                    uint32_t flags, niql_doorbell** out);
NIQL_API void niql_doorbell_free(niql_doorbell* d);
/* 1 if a wake action (syscall or fd write) was made, 0 if none, -errno. */
NIQL_API int32_t niql_doorbell_ring(niql_doorbell* d);
NIQL_API uint32_t niql_doorbell_value(const niql_doorbell* d);
/* Announce with a fresh snapshot (*seen) or with the caller's earlier one.
 * -EBUSY if this handle is already armed (one sleeper). */
NIQL_API int32_t niql_doorbell_arm(niql_doorbell* d, uint32_t* seen);
NIQL_API int32_t niql_doorbell_arm_at(niql_doorbell* d, uint32_t seen);
NIQL_API int32_t niql_doorbell_disarm(niql_doorbell* d);
/* After arm: NIQL_WOKEN, NIQL_CHANGED (no sleep), -ETIMEDOUT, -EPIPE (closed),
 * -EINTR, or -EINVAL if not armed. Always disarms. */
NIQL_API int32_t niql_doorbell_park(niql_doorbell* d, uint32_t seen,
                                    uint64_t deadline_ns);
/* arm_at(seen) + park(seen): the "value read before checking work" form. */
NIQL_API int32_t niql_doorbell_wait(niql_doorbell* d, uint32_t seen,
                                    uint64_t deadline_ns);
NIQL_API int32_t niql_doorbell_close(niql_doorbell* d);
NIQL_API int32_t niql_doorbell_closed(const niql_doorbell* d);
NIQL_API int niql_doorbell_fd(const niql_doorbell* d); /* mirror fd, or -1 */
/* 1: armed, poll the fd now; 0: the value already moved from `seen` (do not
 * poll; handle work now); -EINVAL without a mirror; -EBUSY if armed. */
NIQL_API int32_t niql_doorbell_fd_arm(niql_doorbell* d, uint32_t seen);
NIQL_API int32_t niql_doorbell_fd_disarm(niql_doorbell* d);
NIQL_API int32_t niql_doorbell_fd_drain(niql_doorbell* d);
NIQL_API int32_t niql_doorbell_begin(niql_doorbell* d); /* outstanding += 1 */
NIQL_API int32_t
niql_doorbell_end(niql_doorbell* d); /* outstanding -= 1, then ring */
NIQL_API uint32_t niql_doorbell_outstanding(const niql_doorbell* d);
NIQL_API int32_t niql_doorbell_stats(const niql_doorbell* d, niql_stats* out);

/* =============================================================== wake-only
 * One publisher, N sleepers (1..any) on a node: a group wake that carries a
 * 64-bit value. Latest-value
 * semantics, not a queue: a sleeper sees every value only if the protocol
 * above bounds the publisher to one outstanding value.
 *   publisher: publish(value != 0) or notify() (value += 1).
 *   sleeper:   wait(last, deadline, &value): returns once value != last.
 * close() wakes every sleeper with -EPIPE; later waits fail fast. Wakes are
 * gated on announced sleepers (one FUTEX_WAKE per publish while any is
 * announced); see README, "Two-level relay", for crossing nodes.
 */
#define NIQL_WAKEONLY_MAGIC 0x4f574351u /* "QCWO" */
#define NIQL_WAKEONLY_LAYOUT_ABI 1u
#define NIQL_WAKEONLY_BYTES 128u
#define NIQL_WO_CREATE 0x1u
#define NIQL_WO_PRIVATE 0x2u

typedef struct niql_wakeonly niql_wakeonly;

NIQL_API int32_t niql_wakeonly_open(void* mem, size_t bytes, uint64_t nonce,
                                    uint32_t flags, niql_wakeonly** out);
NIQL_API void niql_wakeonly_free(niql_wakeonly* w);
/* 1 if a wake syscall was made, 0 if no sleeper was announced, -EINVAL for
 * value 0, -EPIPE once closed. */
NIQL_API int32_t niql_wakeonly_publish(niql_wakeonly* w, uint64_t value);
NIQL_API int32_t niql_wakeonly_notify(niql_wakeonly* w);
/* NIQL_WOKEN with *value set, -ETIMEDOUT, -EPIPE (closed), -EINTR. */
NIQL_API int32_t niql_wakeonly_wait(niql_wakeonly* w, uint64_t last,
                                    uint64_t deadline_ns, uint64_t* value);
NIQL_API uint64_t niql_wakeonly_value(const niql_wakeonly* w);
NIQL_API uint32_t niql_wakeonly_waiters(const niql_wakeonly* w);
NIQL_API int32_t niql_wakeonly_close(niql_wakeonly* w);
NIQL_API int32_t niql_wakeonly_stats(const niql_wakeonly* w, niql_stats* out);

/* ============================================================== eventcount
 * The generic primitive under the constructs above: a 32-bit sequence (the
 * futex word) and a count of announced waiters. Embed it anywhere, shared or
 * process-private; access it only through these functions. Wakes are gated
 * on the waiter count and not coalesced (one FUTEX_WAKE per notify while a
 * waiter is announced), exactly like vLLM's queue events.
 *   waiter: key = prepare(); re-check; cancel() if ready, else wait(key).
 *   waker:  publish; notify().
 */
typedef struct niql_eventcount {
  uint32_t seq;     /* futex word */
  uint32_t waiters; /* announced waiters */
} niql_eventcount;

#define NIQL_EC_PRIVATE 0x1u

NIQL_API void niql_ec_init(niql_eventcount* ec);
NIQL_API uint32_t niql_ec_value(const niql_eventcount* ec);
NIQL_API uint32_t niql_ec_prepare(niql_eventcount* ec);
NIQL_API void niql_ec_cancel(niql_eventcount* ec);
/* Parks while seq == key; always un-announces. NIQL_WOKEN, NIQL_CHANGED,
 * -ETIMEDOUT or -EINTR. */
NIQL_API int32_t niql_ec_wait(niql_eventcount* ec, uint32_t key,
                              uint64_t deadline_ns, uint32_t flags);
/* 1 if a wake syscall was made, 0 if no waiter was announced. */
NIQL_API int32_t niql_ec_notify(niql_eventcount* ec, uint32_t flags);

/* ================================================================ wait set
 * One wait over several sources. All futex sources: one futex_waitv
 * (Linux >= 5.16; up to NIQL_WAITSET_MAX words), or a plain futex wait when
 * only one word is involved. With fd sources: one poll() over the fds plus
 * each doorbell's eventfd mirror; a ring, wake-only or eventcount source
 * cannot join an fd set (-EINVAL). If futex_waitv is unavailable (ENOSYS or
 * EPERM) a multi-word wait returns -ENOSYS after its checks, so the caller
 * can fall back; it never polls.
 * Sources are re-added per wait (clear + add is a few stores).
 */
#define NIQL_WAITSET_MAX 128u

typedef struct niql_waitset niql_waitset;

NIQL_API int32_t niql_waitset_create(uint32_t flags, niql_waitset** out);
NIQL_API void niql_waitset_free(niql_waitset* ws);
NIQL_API int32_t niql_waitset_clear(niql_waitset* ws);
NIQL_API int32_t niql_waitset_add_ring(niql_waitset* ws, niql_ring_ep* reader,
                                       uint32_t token);
NIQL_API int32_t niql_waitset_add_doorbell(niql_waitset* ws, niql_doorbell* d,
                                           uint32_t seen, uint32_t token);
NIQL_API int32_t niql_waitset_add_wakeonly(niql_waitset* ws, niql_wakeonly* w,
                                           uint64_t last, uint32_t token);
/* key: the caller's niql_ec_value() read before it checked its work. */
NIQL_API int32_t niql_waitset_add_eventcount(niql_waitset* ws,
                                             niql_eventcount* ec, uint32_t key,
                                             uint32_t ec_flags, uint32_t token);
NIQL_API int32_t niql_waitset_add_fd(niql_waitset* ws, int fd, short events,
                                     uint32_t token);
/* 0 with the ready tokens (ready includes a source in an error state such as
 * a closed peer: the caller's next call on it returns the error),
 * -ETIMEDOUT, -EINTR, -ENOSYS (see above), -EINVAL. */
NIQL_API int32_t niql_waitset_wait(niql_waitset* ws, uint64_t deadline_ns,
                                   uint32_t* ready, uint32_t cap,
                                   uint32_t* n_ready);
NIQL_API int32_t niql_waitset_stats(const niql_waitset* ws, niql_stats* out);

/* ============================================================ park slices
 * Opt-in per call site, off by default everywhere: keep the waiting
 * CPU out of the deep idle state while work is in flight. Under the menu
 * cpuidle governor, a CPU whose next timer is due sooner than the deep
 * state's target residency takes the shallow state, which keeps its caches
 * and exits quickly. The event still wakes the waiter at once, from the
 * shallow state. No polling, no root, no process-wide setting.
 * When to turn it on, and when not: README, "Park slices".
 *
 * Form A, deadline slice, for waits that take a deadline (every niql wait):
 * each park's deadline is min(caller deadline, now + slice, start +
 * slice_for); a park that reaches a slice deadline with no event re-parks,
 * until the caller's deadline or until slice_for has passed since the first
 * park; after that one plain park runs to the caller's deadline. It adds no
 * syscall: the slice is the park's own timeout. slice_ns 0 is off: every
 * deadline is the caller's, with no clock read. slice_for_ns NIQL_FOREVER
 * slices the whole wait; slice_for_ns == slice_ns gives one slice.
 *   niql_slice s = {.size = sizeof s};
 *   uint64_t until;
 *   niql_slice_begin(&s, deadline_ns, slice_ns, slice_for_ns);
 *   do rc = niql_doorbell_wait(d, seen, until = niql_slice_next(&s));
 *   while (rc == -ETIMEDOUT && niql_slice_repark(&s));
 *   if (rc == -ETIMEDOUT && until != deadline_ns)
 *       rc = niql_doorbell_wait(d, seen, NIQL_NO_WAIT);
 * (Re-arm before each park where the construct needs it, as the doorbell's
 * wait does itself.) The last line looks once more after a slice's timeout:
 * an event that came while the waiter was away past the caller's deadline is
 * readiness, not a timeout. A park to the caller's own deadline needs no
 * second look. The doorbell is the full library's: a vendored profile without
 * it slices its own wait the same way.
 */
typedef struct niql_slice {
  uint32_t size; /* in: sizeof(niql_slice) */
  uint32_t reserved;
  uint64_t
      deadline_ns;   /* the caller's deadline (absolute; NIQL_FOREVER: none) */
  uint64_t slice_ns; /* 0: off */
  uint64_t slice_for_ns; /* slicing applies this long from the first park */
  uint64_t until_ns; /* set by the first niql_slice_next: start + slice_for */
  uint64_t next_ns;  /* the deadline niql_slice_next returned last */
  uint64_t parks;    /* niql_slice_next calls (parks of this wait) */
  uint64_t reparks;  /* slice expiries that re-parked */
} niql_slice;

/* 0, or -EINVAL (NULL or size too small). */
NIQL_API int32_t niql_slice_begin(niql_slice* s, uint64_t deadline_ns,
                                  uint64_t slice_ns, uint64_t slice_for_ns);

/* One slice policy for every wait site that slices. Where the deepest idle
 * state's exit costs something and a slice can avoid it (exit >= 100 us and
 * residency R >= 8 ms), each bound is a fixed fraction of R, below R, so the
 * governor stays shallow inside a window: the read linger's cap 7R/8 and the
 * step slice R/2, with the linger's count 8. Elsewhere, or with an unknown
 * table, the fixed bounds stay: the linger's cap 35 ms and count 8, and the
 * step slice 20 ms. No bound is below 1 ms. A site slices only where it shows a
 * clear end-to-end cost; this gives the bounds. */
typedef struct niql_slice_policy {
  uint32_t size;    /* set by the caller: sizeof(niql_slice_policy) */
  uint32_t derived; /* 1: from the idle-state table, 0: the fixed bounds */
  uint32_t residency_us, exit_us; /* the inputs */
  uint32_t linger_cap_ms;
  uint32_t linger_count;
  uint32_t step_slice_ms;
  uint32_t reserved;
} niql_slice_policy;

/* 0, or -EINVAL. */
NIQL_API int32_t niql_slice_policy_from(uint32_t residency_us, uint32_t exit_us,
                                        niql_slice_policy* out);
/* The deepest idle state that every CPU in cpus (a bitmap of `words` 64-bit
 * words) has enabled: its target residency (the smallest of theirs) and exit
 * latency (the largest), from
 * /sys/devices/system/cpu/cpuN/cpuidle/stateK/{residency,latency,disable} under
 * sys_root (NULL:
 * ""; tests: a fake tree). A state is enabled when its disable reads 0, or it
 * has none; one whose disable can't be read is not counted (rc8.26.3). A CPU's
 * table ends at the first state whose directory does not exist; a state before
 * that whose residency or latency can't be read is not counted either, and the
 * states after it are still read (rc8.34.3). 0; -ENOENT when a CPU of the set
 * has no idle-state table, no state is enabled on all of them, or the set is
 * empty; -EINVAL. */
NIQL_API int32_t niql_idle_deepest(const char* sys_root, const uint64_t* cpus,
                                   uint32_t words, uint32_t* residency_us,
                                   uint32_t* exit_us);
/* The absolute deadline for the next park. */
NIQL_API uint64_t niql_slice_next(niql_slice* s);
/* After a park returned -ETIMEDOUT: 1 if it reached a slice deadline before
 * the caller's (park again), 0 if it reached the caller's deadline, or if the
 * caller's deadline has passed since (one clock read, only when sliced). */
NIQL_API int32_t niql_slice_repark(niql_slice* s);

/* Form B, timer, for blocking calls that take no deadline (a CUDA event
 * sync, a blocking receive): per-thread one-shot CLOCK_MONOTONIC timerfds,
 * armed right before the call and disarmed right after it, on every path.
 * Nobody reads them, so a timer that fires interrupts its CPU and wakes no
 * thread. The kernel starts each timer on the CPU that arms it: the waiting
 * thread's own, which is busy at that moment. A periodic timerfd re-arms only
 * when it is read (fs/timerfd.c), and nobody runs to read it, so "every
 * slice" is a train of one-shots, at most NIQL_TIMER_MAX per thread. The fds
 * are created on first use and closed when the thread exits (or by
 * niql_timer_release). They are the thread's own: a forked child starts with
 * no timers, and its arms and disarms never touch its parent's (rc8.34). The
 * child's copies of the parent's timerfds (every thread's) stay open, unused,
 * until exec closes them (TFD_CLOEXEC) or the child exits. A process that
 * cannot register that fork handler gets no timers: every arm returns -ENOMEM
 * (rc8.34.2).
 * Darwin test backend: one kqueue per thread.
 * Arm calls return the number of timers armed, -EBUSY if this thread already
 * has timers armed, -EINVAL, -E2BIG (more than NIQL_TIMER_MAX), or -errno
 * (nothing is left armed). Disarm returns how many of them had fired.
 */
#define NIQL_TIMER_MAX 8u

typedef struct niql_timer_stats {
  uint32_t size; /* in: sizeof(niql_timer_stats); out: bytes filled */
  uint32_t reserved;
  uint64_t arms;    /* arm calls that armed */
  uint64_t timers;  /* one-shot timers armed */
  uint64_t fired;   /* ... that had expired when disarmed */
  uint64_t disarms; /* disarm calls that disarmed something */
  uint64_t errors;  /* arm calls that failed */
  uint64_t fds;     /* timer fds this thread holds now */
} niql_timer_stats;

/* One timer at now + horizon_ns. */
NIQL_API int32_t niql_timer_arm(uint64_t horizon_ns);
/* Timers at now + k * slice_ns for k = 1 .. max(1, slice_for_ns / slice_ns). */
NIQL_API int32_t niql_timer_arm_every(uint64_t slice_ns, uint64_t slice_for_ns);
/* Timers at the given absolute CLOCK_MONOTONIC times (nonzero), e.g. the
 * pre-wake pair {predicted end - delta, predicted end + epsilon}. */
NIQL_API int32_t niql_timer_arm_at(const uint64_t* expiry_ns, uint32_t n);
/* Disarm this thread's timers: the number that had fired, 0 when none was
 * armed (no syscall), or -errno: a timer whose disarm failed is dropped, not
 * closed (its descriptor was no longer the timer NIQL opened: the process
 * closed it, or the number names another file, and the timer went with its
 * last descriptor); the others are disarmed. The next arm opens a new one. */
NIQL_API int32_t niql_timer_disarm(void);
/* Timers this thread has armed now. */
NIQL_API int32_t niql_timer_armed(void);
NIQL_API int32_t niql_timer_stats_get(niql_timer_stats* out);
/* Close this thread's timer fds now (disarming first); later arms reopen. */
NIQL_API int32_t niql_timer_release(void);

#ifdef __cplusplus
}
#endif
#endif /* NIQL_H_ */
