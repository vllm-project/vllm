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
 * niql internals: the OS layer (every syscall of the library goes through
 * it, so the conformance suite can count them), clocks, spin hint, stats.
 */
#ifndef NIQL_INTERNAL_H_
#define NIQL_INTERNAL_H_

#include "niql.h"

#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#if !defined(__x86_64__) && !defined(__aarch64__)
  #error Unsupported architecture: qualify native shared atomics first
#endif
#if !defined(__linux__) && !defined(__APPLE__)
  #error Unsupported OS: Linux (supported) or Darwin (test-only backend)
#endif

/* NIQL_STATS=0 builds the exact atomic and syscall sequence of the original
 * code paths with no counters; 1 (default) adds owner-thread counters and one
 * diagnostic predicate load on timeout paths. NIQL_STATS_TIME=1 adds two clock
 * reads per park for park_ns and the wait histogram. */
#ifndef NIQL_STATS
  #define NIQL_STATS 1
#endif
#ifndef NIQL_STATS_TIME
  #define NIQL_STATS_TIME 0
#endif

#define NIQL_HIDDEN __attribute__((visibility("hidden")))

#if NIQL_STATS
  #define NIQL_COUNT(st, field) ((st)->field++)
#else
  #define NIQL_COUNT(st, field) ((void)0)
#endif

/* Relaxed counters for handles used by several threads (ringers): the first 14
 * counters of niql_stats, in its order. One field list drives the struct and
 * its copy-out. */
/* clang-format off */
#define NIQL__ACOUNTER_FIELDS(X)                                                                 \
    X(waits) X(fast) X(recheck_ready) X(parks) X(parks_changed) X(woken) X(spurious) X(timeouts) \
    X(timeouts_with_work) X(interrupted) X(notifies) X(wakes) X(wakes_skipped) X(fd_writes)
/* clang-format on */

typedef struct niql__acounters {
#define NIQL__ACOUNTER(f) _Atomic uint64_t f;
  NIQL__ACOUNTER_FIELDS(NIQL__ACOUNTER)
#undef NIQL__ACOUNTER
} niql__acounters;
#if NIQL_STATS
  #define NIQL_ACOUNTER_INC(c, field) \
    atomic_fetch_add_explicit(&(c)->field, 1, memory_order_relaxed)
#else
  #define NIQL_ACOUNTER_INC(c, field) ((void)0)
#endif
NIQL_HIDDEN void niql__acounters_copy(const niql__acounters* c,
                                      niql_stats* out);
/* The copy-out of every size-prefixed result struct (niql_stats,
 * niql_syscall_counts, niql_ring_snapshot, niql_timer_stats, niql_remote_info,
 * niql_remote_stats). Each starts with uint32_t size: in, the caller's size (0:
 * the full size); out, the bytes filled, which are min(the caller's size, full)
 * bytes of src. */
NIQL_HIDDEN void niql__copy_out(void* out, const void* src, uint32_t full);

/* now + d, saturating at NIQL_FOREVER - 1 (NIQL_FOREVER means "no deadline").
 */
static inline uint64_t niql__add_sat(uint64_t now, uint64_t d) {
  return d >= NIQL_FOREVER - 1 - now ? NIQL_FOREVER - 1 : now + d;
}

/* ---- OS layer. Return 0 or a positive errno (never -1/errno globals). ---- */
/* Park on `word` while it equals `expected`, until `deadline_ns` (absolute
 * CLOCK_MONOTONIC; NIQL_FOREVER = none). 0 = woken (or a spurious return),
 * EAGAIN = the word differed, ETIMEDOUT, EINTR, or another errno. */
NIQL_HIDDEN int niql__futex_wait(_Atomic uint32_t* word, uint32_t expected,
                                 uint64_t deadline_ns, int private_);
NIQL_HIDDEN int niql__futex_wake(_Atomic uint32_t* word, int count,
                                 int private_);

typedef struct niql__waitv {
  _Atomic uint32_t* word;
  uint32_t expected;
  int private_;
} niql__waitv;

/* futex_waitv over n <= NIQL_WAITSET_MAX words: 0 woken, EAGAIN, ETIMEDOUT,
 * EINTR, ENOSYS when unavailable or disabled, or another errno. */
NIQL_HIDDEN int niql__futex_waitv(const niql__waitv* v, unsigned n,
                                  uint64_t deadline_ns);
NIQL_HIDDEN int niql__futex_waitv_disabled(void);

/* Wake-up mirror for fd pollers: an eventfd on Linux (rfd == wfd), a pipe on
 * Darwin. Non-blocking, close-on-exec. */
NIQL_HIDDEN int niql__mirror_open(int* rfd, int* wfd);
NIQL_HIDDEN int niql__mirror_write(int wfd);
NIQL_HIDDEN void niql__mirror_drain(int rfd);
NIQL_HIDDEN void niql__mirror_close(int rfd, int wfd);

/* poll() over fds until the deadline; returns the poll() result or -errno. */
struct pollfd;
NIQL_HIDDEN int niql__poll(struct pollfd* fds, unsigned n,
                           uint64_t deadline_ns);

NIQL_HIDDEN uint64_t niql__monotonic_ns(void);
/* Report through the niql_set_log_fn hook (niql_lib.c); nothing when none is
 * set. */
NIQL_HIDDEN void niql__log(niql_log_level_t level, const char* fmt, ...)
    __attribute__((format(printf, 2, 3)));

/* Per-thread one-shot timers of the park slices' Form B. Linux: one timerfd
 * per slot (CLOCK_MONOTONIC, absolute expiry), never read. Darwin (test
 * backend): one kqueue, slot = EVFILT_TIMER ident, in fd[0]. */
typedef struct niql__timers {
  int fd[NIQL_TIMER_MAX]; /* -1: not created */
} niql__timers;

NIQL_HIDDEN void niql__timers_init(niql__timers* t);
/* Arm `slot` to expire at abs_ns (nonzero). 0 or an errno. */
NIQL_HIDDEN int niql__timer_set(niql__timers* t, unsigned slot,
                                uint64_t abs_ns);
/* Disarm slots [0, n); *fired = how many had expired. 0 or the first errno
 * (every slot is disarmed regardless). */
NIQL_HIDDEN int niql__timers_clear(niql__timers* t, unsigned n,
                                   unsigned* fired);
NIQL_HIDDEN unsigned niql__timers_open(const niql__timers* t);
NIQL_HIDDEN void niql__timers_close(niql__timers* t);

/* The wait set's hooks: defined in the construct files (niql_ring.c,
 * niql_doorbell.c, niql_wakeonly.c, niql_eventcount.c) and used by
 * niql_waitset.c. Declared here, where every definition is compiled against
 * them, so a mismatch is a compile error. The library objects build with
 * -Wmissing-prototypes. */
NIQL_HIDDEN int niql__ring_ready(niql_ring_ep* e);
NIQL_HIDDEN _Atomic uint32_t* niql__ring_reader_announce(niql_ring_ep* e,
                                                         uint32_t* expected);
NIQL_HIDDEN void niql__ring_reader_unannounce(niql_ring_ep* e);
NIQL_HIDDEN int niql__ring_is_reader(const niql_ring_ep* e);
NIQL_HIDDEN _Atomic uint32_t* niql__db_word(niql_doorbell* d, int* private_);
NIQL_HIDDEN int niql__db_ready(niql_doorbell* d, uint32_t seen);
NIQL_HIDDEN int niql__db_announce(niql_doorbell* d, uint32_t seen);
NIQL_HIDDEN void niql__db_unannounce(niql_doorbell* d);
NIQL_HIDDEN int niql__db_fd_announce(niql_doorbell* d, uint32_t seen);
NIQL_HIDDEN void niql__db_fd_unannounce(niql_doorbell* d);
NIQL_HIDDEN int niql__db_has_fd(const niql_doorbell* d);
NIQL_HIDDEN int niql__wo_ready(niql_wakeonly* w, uint64_t last);
NIQL_HIDDEN _Atomic uint32_t* niql__wo_announce(niql_wakeonly* w,
                                                uint32_t* expected,
                                                int* private_);
NIQL_HIDDEN void niql__wo_unannounce(niql_wakeonly* w);
NIQL_HIDDEN _Atomic uint32_t* niql__ec_word(niql_eventcount* ec);
NIQL_HIDDEN void niql__ec_announce(niql_eventcount* ec);
NIQL_HIDDEN void niql__ec_unannounce(niql_eventcount* ec);

/* Test-only hook points (NIQL_TEST_HOOKS=1 builds only; shipped builds
 * compile them to nothing). AFTER_CHECK: the first check found nothing,
 * before announcing. BEFORE_PARK: announced and re-checked, right before the
 * futex syscall. The conformance suite publishes from a hook to place an
 * arrival exactly there. */
#define NIQL_HOOK_AFTER_CHECK 1
#define NIQL_HOOK_BEFORE_PARK 2
#ifndef NIQL_TEST_HOOKS
  #define NIQL_TEST_HOOKS 0
#endif
#if NIQL_TEST_HOOKS
NIQL_HIDDEN void niql__hook(int where);
  #define NIQL_HOOK(where) niql__hook(where)
/* The park slices' clock, replaceable by the suite for exact deadline math. */
NIQL_HIDDEN uint64_t niql__slice_clock(void);
  #define NIQL_SLICE_NOW() niql__slice_clock()
/* Test-only entry points, exported by the NIQL_TEST_HOOKS=1 library
 * (tests/c/niql_test.h). */
NIQL_API void niql_test_set_hook(void (*fn)(int where, void* arg), void* arg);
NIQL_API void niql_test_set_slice_clock(uint64_t (*fn)(void));
NIQL_API uint64_t niql_test_slice_clock_reads(void);
NIQL_API void niql_test_set_waitv_disabled(int disabled);
/* The next `times` reads of the eventfd mirror's drain fail with EINTR (Linux;
 * a no-op elsewhere). */
NIQL_API void niql_test_set_drain_eintr(int times);
NIQL_API void niql_test_set_memlock_floor_kib(uint32_t kib);
/* The TCP tier's binds (attempt 0 plain, 1 inside a VRF; a negative return
 * fails that bind) and its SO_BINDTODEVICE (the return replaces setsockopt's: 0
 * or -errno). */
NIQL_API void niql_test_set_tcp_bind(int (*fn)(int fd, int attempt, void* arg),
                                     void* arg);
NIQL_API void niql_test_set_bindtodevice(int (*fn)(int fd, const char* dev,
                                                   void* arg),
                                         void* arg);
/* 0 turns off a dialer's fallback from a failed pinned connect to the plain
 * listener. */
NIQL_API void niql_test_set_pin_fallback(int on);
/* niql_remote_measure_answer's pause before each reply, per side (tests). */
NIQL_API void niql_test_set_measure_delay(uint64_t ep_ns, uint64_t fd_ns);
/* The measured choice's rule on two medians (tests). */
NIQL_API int niql_test_measure_choose(uint64_t ep_ns, uint64_t fd_ns, int* why);
/* The CPU that park_pin's on-the-IRQ-CPU check reads; -1: the real one (tests,
 * Linux). */
NIQL_API void niql_test_set_cpu(int cpu);
/* The RDMA resource table as the storage rule reads it, as text (tests, gates).
 */
NIQL_API int niql_test_rdma_res(const char* root, char* buf, size_t cap);
#else
  #define NIQL_HOOK(where) ((void)0)
  #define NIQL_SLICE_NOW() niql__monotonic_ns()
#endif

#if NIQL_STATS && NIQL_STATS_TIME
NIQL_HIDDEN void niql__record_wait(niql_stats* st, uint64_t ns);
#endif

#endif /* NIQL_INTERNAL_H_ */
