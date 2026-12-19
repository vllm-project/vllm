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
/* rc8.34.3 (CodeRabbit on #21362): Darwin has no ENOTUNIQ, the card's-address
 * answer for several netdevs holding addresses (rc8.28); the test-only backend
 * gives it a value outside Darwin's own errnos (ELAST is far below 256), so it
 * never names another error. */
#if defined(__APPLE__) && !defined(ENOTUNIQ)
  #define ENOTUNIQ 256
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
/* The allocations a test can fail (niql_test_set_alloc_fail): 1, or 0 for the
 * one it picked. */
NIQL_HIDDEN int niql__test_alloc_ok(void);
  #define niql__calloc(n, size) (niql__test_alloc_ok() ? calloc(n, size) : NULL)
  #define niql__malloc(size) (niql__test_alloc_ok() ? malloc(size) : NULL)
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
/* rc8.26.3: this thread's next `times` polls with a finite deadline wait it
 * out, then fail with EINTR (Linux; a no-op elsewhere). */
NIQL_API void niql_test_set_poll_eintr(int times);
NIQL_API void niql_test_set_memlock_floor_kib(uint32_t kib);
/* rc8.27: the team's T, socket_ring_from and covered size for teams planned
 * from now on (0: the measured default), so the suite's messages fit the fake
 * provider's 64 KiB sends. */
NIQL_API void niql_test_team_defaults(uint64_t threshold,
                                      uint64_t socket_ring_from,
                                      uint64_t max_covered);
/* rc8.27: nonzero makes the team's segment allocation fail with this errno (a
 * full /dev/shm). */
NIQL_API void niql_test_team_fallocate_errno(int err);
/* rc8.27: T's probe calls fn on the writer for each measured message (arm 0 the
 * team, 1 the stock path; round from 0), which may replace its latency and CPU;
 * NULL: none. */
typedef void (*niql_test_team_probe_fn)(void* arg, uint64_t bytes, int arm,
                                        uint32_t round, uint64_t* lat_ns,
                                        uint64_t* cpu_ns);
NIQL_API void niql_test_team_probe_sample(niql_test_team_probe_fn fn,
                                          void* arg);
/* rc8.27: member's team-side call in T's probe at that step fails with err (the
 * writer's publish; a reader's step after its acquire and release); err 0:
 * none. */
NIQL_API void niql_test_team_probe_fault(uint32_t member, uint64_t step,
                                         int32_t err);
/* rc8.28: the team's TCP links set both buffers of each socket to bytes (0: the
 * kernel's autotuning), so a test's messages overrun them. */
NIQL_API void niql_test_team_tcp_bufs(int bytes);
/* rc8.28: a TCP team's floor under T (0: the measured default, 128 KiB). */
NIQL_API void niql_test_team_tcp_from(uint64_t bytes);
/* rc8.33: a TCP team's zero-copy floor for the next teams (0: its measured 1
 * MiB) (tests). */
NIQL_API void niql_test_team_tcp_zc_from(uint64_t bytes);
/* rc8.28: the next data frame of a team's TCP link says len in its head (and
 * sends at most that much of its message): past a slot, a broken stream; under
 * the message, a short one. Once; 0: none. */
NIQL_API void niql_test_team_tcp_head_len(uint32_t len);
/* rc8.28: in a publish, after link `after` took the message, link `link` dies
 * (TCP; -1: none). */
NIQL_API void niql_test_team_kill_link_after(int32_t after, int32_t link);
/* rc8.28: each new TCP hub's link queues count from seq0 (0: zero), so frames
 * cross 2^32. */
NIQL_API void niql_test_team_tcp_seq0(uint64_t seq0);
/* rc8.28: a remote reader's next `times` frame sends (credits, HELLO answers)
 * fail with -EPIPE. */
NIQL_API void niql_test_team_tcp_frame_fail(int times);
/* rc8.28: a TCP link's end, once acked, reads as still on its way in the
 * close's linger (on 1; loopback acks it inside shutdown), so a test holds each
 * healthy link's end past the second. */
NIQL_API void niql_test_team_tcp_fin_held(int on);
/* rc8.33, zero-copy: mode 1 keeps a link's zero-copy on when its completions
 * come back copied, 2 refuses SO_ZEROCOPY (0: as the kernel says); the next n
 * zero-copy sends fail with ENOBUFS; while held, the progress thread reads no
 * completions (tests, Linux). */
NIQL_API void niql_test_team_tcp_zc(int mode);
NIQL_API void niql_test_team_tcp_zc_enobufs(int n);
NIQL_API void niql_test_team_tcp_zc_hold(int on);
/* rc8.33 (review, tests, Linux): the gate's next wait sleeps ms, then its
 * deadline has passed; zc_done on a stand-in link (sent calls ids from start;
 * ranges lo[i]..hi[i] back in order; next[i] its zc_next after each, *held the
 * ranges held after the last). */
NIQL_API void niql_test_team_tcp_zc_gate_late(int ms);
/* rc8.34 (tests, Linux): the next zero-copy frame's bytes are counted ms after
 * the frame itself (rc8.34's re-review, entry 86). */
NIQL_API void niql_test_team_tcp_zc_count_late(int ms);
NIQL_API void niql_test_team_tcp_zc_ranges(uint32_t start, uint32_t calls,
                                           const uint32_t* lo,
                                           const uint32_t* hi, unsigned n,
                                           uint32_t* next, uint32_t* held);
/* rc8.28: until until_ns (0: none), a TCP accept (the remote tier's, and a team
 * link reader's) takes a new connection on every call, a stream that never
 * drains: after its first real_first accepts from the listener's queue, each a
 * socket with no peer (a team reader's, from its listener's own address). */
NIQL_API void niql_test_tcp_accept_stream(uint64_t until_ns,
                                          uint32_t real_first);
struct niql_remote_team;
/* rc8.28: a remote reader's TCP listener during setup (network order), for a
 * test's stray connections: 0, or -ENOENT (none). */
NIQL_API int niql_test_team_tcp_listener(const struct niql_remote_team* t,
                                         uint32_t* ip, uint16_t* port);
/* rc8.28: a TCP writer's progress thread's id (for sched_getscheduler and
 * sched_getaffinity), or -ENOENT. */
NIQL_API int niql_test_team_tcp_thread(const struct niql_remote_team* t);
/* rc8.33 (review): a TCP writer's link's head ring (its own mapping), or NULL.
 */
NIQL_API const void* niql_test_team_tcp_zc_ring(
    const struct niql_remote_team* t, uint32_t link);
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
/* rc8.34: the timing side's frames of kind (MQ_START 1, MQ_PROBE 2, MQ_VERDICT
 * 4; 0 none) at step (any when < 0) find no room for ns after their first try
 * (UINT64_MAX: never) (tests). rc8.34's re-review (entry 49): their leg is not
 * polled meanwhile, for any hold; before, only for one that never ended. */
NIQL_API void niql_test_set_measure_hold(int kind, int step, uint64_t ns);
/* The measured choice's rule on two medians (tests). */
NIQL_API int niql_test_measure_choose(uint64_t ep_ns, uint64_t fd_ns, int* why);
/* Darwin's poll() round in milliseconds, 0 or less: INT_MAX (tests; a no-op on
 * Linux). */
NIQL_API void niql_test_set_poll_cap_ms(int ms);
/* The CPU that park_pin's on-the-IRQ-CPU check reads; -1: the real one (tests,
 * Linux). */
NIQL_API void niql_test_set_cpu(int cpu);
/* This thread's nth allocation through niql__calloc or niql__malloc fails
 * (counting from 1); 0 fails none. */
NIQL_API void niql_test_set_alloc_fail(int nth);
/* The RDMA resource table as the storage rule reads it, as text (tests, gates).
 */
NIQL_API int niql_test_rdma_res(const char* root, char* buf, size_t cap);
/* The storage rule's list append (det_add), for its bounds (tests, Linux). */
NIQL_API void niql_test_det_add(char* buf, size_t cap, const char* what);
/* niql_remote_egress_tcp's rtnetlink exchange: fn answers each request in the
 * kernel's place (the reply's length, or -errno), NULL the kernel; attrs: -1
 * the kernel's own support for the TCP route attributes, 0 a kernel without it,
 * 1 one with it (tests, Linux). The route queries only (RTM_GETROUTE): rc8.34's
 * re-review (entry 50) gave the link queries their own. */
NIQL_API void niql_test_set_rtnl(int (*fn)(const void* req, size_t len,
                                           void* reply, size_t cap, void* arg),
                                 void* arg, int attrs);
/* rc8.34's re-review (entry 50): the link queries' rtnetlink exchange
 * (RTM_GETLINK, a netdev's kind: the TCP bind's VRF lookup and the topology's
 * VRF evidence): fn answers each request in the kernel's place (the reply's
 * length, or -errno), NULL the kernel (tests, Linux). */
NIQL_API void niql_test_set_rtnl_link(int (*fn)(const void* req, size_t len,
                                                void* reply, size_t cap,
                                                void* arg),
                                      void* arg);
/* rc8.32 (#21362 O4): the first listing this thread opens whose path contains
 * path_has fails, after `after` entries that do not begin with '.', with errno
 * err; after -1: its open fails instead (once; NULL, after < -1 or err <= 0:
 * none) (tests, Linux). */
NIQL_API void niql_test_set_readdir_fail(const char* path_has, int after,
                                         int err);
/* rc8.34's re-review (entries 84 and 91): the first file read this thread opens
 * (the host signals' and sysfs readers) whose path contains path_has fails at
 * its open with errno err (once; NULL or err <= 0: none) (tests, Linux). */
NIQL_API void niql_test_set_read_fail(const char* path_has, int err);
/* rc8.34's re-review (entry 98): as niql_test_set_read_fail, for the next n
 * such reads (-1: every one, until disarmed; 0 disarms) (tests, Linux). */
NIQL_API void niql_test_set_read_fail_n(const char* path_has, int err, int n);
/* rc8.34's re-review (entry 98): the opens of the next n listings whose path
 * contains path_has fail with errno err (-1: every one, until disarmed; 0
 * disarms) (tests, Linux). */
NIQL_API void niql_test_set_readdir_fail_n(const char* path_has, int err,
                                           int n);
/* rc8.34's re-review (entries 99, 103 and 104): the next n realpath or readlink
 * calls (a PCI path, a netdev's master link) whose path contains path_has fail
 * with errno err (-1: every one, until disarmed; 0 disarms) (tests, Linux). */
NIQL_API void niql_test_set_link_fail(const char* path_has, int err, int n);
/* rc8.34: the host's address lookups (getifaddrs: the TCP bind's holders, and
 * the IPv4 addresses the topology and ip2nets read) fail with errno err on this
 * thread, until called with 0 (tests, Linux). */
NIQL_API void niql_test_set_addr_lookup_fail(int err);
/* rc8.32: the PCI listing's first capacity in the topology's GPU scan (0: its
 * own, 1024), so a test's few functions make the listing grow (tests, Linux).
 */
NIQL_API void niql_test_set_gpu_list_start(size_t n);
#else
  #define NIQL_HOOK(where) ((void)0)
  #define niql__calloc(n, size) calloc(n, size)
  #define niql__malloc(size) malloc(size)
  #define NIQL_SLICE_NOW() niql__monotonic_ns()
#endif

#if NIQL_STATS && NIQL_STATS_TIME
NIQL_HIDDEN void niql__record_wait(niql_stats* st, uint64_t ns);
#endif

#endif /* NIQL_INTERNAL_H_ */
