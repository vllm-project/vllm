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
 * niql OS layer. Linux: futex(2) FUTEX_WAIT_BITSET/FUTEX_WAKE through
 * syscall(SYS_futex, ...), futex_waitv(2), eventfd(2), ppoll(2). Darwin
 * (test-only): os_sync_wait_on_address.
 */
#define _GNU_SOURCE
#include "niql_internal.h"

#include <poll.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
  #include <fcntl.h>
  #include <linux/futex.h>
  #include <sys/eventfd.h>
  #include <sys/syscall.h>
  #include <sys/timerfd.h>
  /* futex_waitv (Linux >= 5.16). Older headers lack these; the ABI is fixed. */
  #ifndef SYS_futex_waitv
    #define SYS_futex_waitv 449
  #endif
  #ifndef FUTEX2_SIZE_U32
    #define FUTEX2_SIZE_U32 0x02
  #endif
  #ifndef FUTEX2_PRIVATE
    #define FUTEX2_PRIVATE FUTEX_PRIVATE_FLAG
  #endif
typedef struct {
  uint64_t val, uaddr;
  uint32_t flags, reserved;
} niql__kwaitv; /* struct futex_waitv */

_Static_assert(sizeof(niql__kwaitv) == 24, "futex_waitv ABI");
#elif defined(__APPLE__)
  #include <fcntl.h>
  #include <limits.h>
  #include <sys/event.h>
  #include <os/clock.h>
  #include <os/os_sync_wait_on_address.h>
#endif

_Static_assert(sizeof(_Atomic uint32_t) == 4, "futex word must be 32 bits");

/* The counters of niql_syscall_counts, in its order. One field list drives the
 * counters, their copy-out and their reset. */
/* clang-format off */
#define SYS_FIELDS(X)                                                                         \
    X(futex_wait) X(futex_wake) X(futex_waitv) X(fd_write) X(fd_read) X(poll) X(timer_create) \
    X(timer_set) X(timer_close)
/* clang-format on */

static struct {
#define SYS_FIELD(f) _Atomic uint64_t f;
  SYS_FIELDS(SYS_FIELD)
#undef SYS_FIELD
} g_sys;

#define SYS_COUNT(f) \
  atomic_fetch_add_explicit(&g_sys.f, 1, memory_order_relaxed)

void niql_syscall_counts_get(niql_syscall_counts* out) {
  if (!out) {
    return;
  }
  niql_syscall_counts c = {.size = (uint32_t)sizeof c};
#define SYS_LOAD(f) c.f = atomic_load_explicit(&g_sys.f, memory_order_relaxed);
  SYS_FIELDS(SYS_LOAD)
#undef SYS_LOAD
  niql__copy_out(out, &c, c.size);
}

void niql_syscall_counts_reset(void) {
#define SYS_RESET(f) atomic_store_explicit(&g_sys.f, 0, memory_order_relaxed);
  SYS_FIELDS(SYS_RESET)
#undef SYS_RESET
}

void niql__timers_init(niql__timers* t) {
  for (unsigned i = 0; i < NIQL_TIMER_MAX; ++i) {
    t->fd[i] = -1;
  }
}

unsigned niql__timers_open(const niql__timers* t) {
  unsigned n = 0;
  for (unsigned i = 0; i < NIQL_TIMER_MAX; ++i) {
    n += t->fd[i] >= 0;
  }
  return n;
}

void niql__timers_close(niql__timers* t) {
  for (unsigned i = 0; i < NIQL_TIMER_MAX; ++i) {
    if (t->fd[i] >= 0) {
      SYS_COUNT(timer_close);
      close(t->fd[i]);
      t->fd[i] = -1;
    }
  }
}

uint64_t niql__monotonic_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

__attribute__((unused)) static void to_timespec(uint64_t ns,
                                                struct timespec* ts) {
  ts->tv_sec = (time_t)(ns / 1000000000ull);
  ts->tv_nsec = (long)(ns % 1000000000ull);
}

#if defined(__linux__)

int niql__futex_wait(_Atomic uint32_t* word, uint32_t expected,
                     uint64_t deadline_ns, int private_) {
  struct timespec ts, *bound = NULL;
  if (deadline_ns != NIQL_FOREVER) {
    to_timespec(deadline_ns, &ts);
    bound = &ts;
  }
  SYS_COUNT(futex_wait);
  /* Same call as vLLM's park(): FUTEX_WAIT_BITSET with an absolute
   * CLOCK_MONOTONIC deadline and MATCH_ANY. */
  if (syscall(SYS_futex, word,
              FUTEX_WAIT_BITSET | (private_ ? FUTEX_PRIVATE_FLAG : 0), expected,
              bound, NULL, FUTEX_BITSET_MATCH_ANY) == 0) {
    return 0;
  }
  return errno;
}

int niql__futex_wake(_Atomic uint32_t* word, int count, int private_) {
  SYS_COUNT(futex_wake);
  return syscall(SYS_futex, word,
                 FUTEX_WAKE | (private_ ? FUTEX_PRIVATE_FLAG : 0), count, NULL,
                 NULL, 0) < 0
             ? errno
             : 0;
}

/* 0 not known yet, 1 available, 2 unavailable: the kernel refused it (ENOSYS or
 * EPERM), or a test said so (niql_test_set_waitv_disabled). */
static _Atomic int g_waitv_state;

int niql__futex_waitv_disabled(void) {
  return atomic_load_explicit(&g_waitv_state, memory_order_relaxed) == 2;
}

int niql__futex_waitv(const niql__waitv* v, unsigned n, uint64_t deadline_ns) {
  if (n == 0 || n > NIQL_WAITSET_MAX) {
    return EINVAL;
  }
  if (niql__futex_waitv_disabled()) {
    return ENOSYS;
  }
  niql__kwaitv k[NIQL_WAITSET_MAX];
  memset(k, 0, sizeof(niql__kwaitv) * n);
  for (unsigned i = 0; i < n; ++i) {
    k[i].val = v[i].expected;
    k[i].uaddr = (uint64_t)(uintptr_t)v[i].word;
    k[i].flags = FUTEX2_SIZE_U32 | (v[i].private_ ? FUTEX2_PRIVATE : 0);
  }
  struct timespec ts, *bound = NULL;
  if (deadline_ns != NIQL_FOREVER) {
    to_timespec(deadline_ns, &ts);
    bound = &ts;
  }
  SYS_COUNT(futex_waitv);
  long r = syscall(SYS_futex_waitv, k, n, 0, bound, CLOCK_MONOTONIC);
  if (r >= 0) {
    return 0; /* index of a woken word; the caller re-checks all */
  }
  int e = errno;
  if (e == ENOSYS || e == EPERM) {
    if (atomic_exchange_explicit(&g_waitv_state, 2, memory_order_relaxed) !=
        2) {
      niql__log(NIQL_LOG_INFO,
                "futex_waitv unavailable (%s); multi-word waits fall back",
                e == ENOSYS ? "ENOSYS" : "EPERM");
    }
    return ENOSYS;
  }
  return e;
}

int niql__mirror_open(int* rfd, int* wfd) {
  int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (fd < 0) {
    return errno;
  }
  *rfd = *wfd = fd;
  return 0;
}

int niql__mirror_write(int wfd) {
  const uint64_t one = 1;
  SYS_COUNT(fd_write);
  if (write(wfd, &one, sizeof one) == (ssize_t)sizeof one) {
    return 0;
  }
  return errno == EAGAIN ? 0 : errno; /* counter saturated: already readable */
}

  #if NIQL_TEST_HOOKS
/* The suite's EINTR for the drain's read: the next `times` reads fail with it.
 */
static _Thread_local int g_drain_eintr;

NIQL_API void niql_test_set_drain_eintr(int times) { g_drain_eintr = times; }

/* rc8.26.3: a signal that lands as a wait's deadline passes: this thread's next
 * `times` polls with a finite deadline wait it out, then fail with EINTR. */
static _Thread_local int g_poll_eintr;

NIQL_API void niql_test_set_poll_eintr(int times) { g_poll_eintr = times; }

static ssize_t mirror_read(int fd, uint64_t* v) {
  if (g_drain_eintr > 0) {
    g_drain_eintr--;
    errno = EINTR;
    return -1;
  }
  return read(fd, v, sizeof *v);
}
  #else
static ssize_t mirror_read(int fd, uint64_t* v) {
  return read(fd, v, sizeof *v);
}
  #endif

/* One read. An eventfd in counter mode hands over its whole count and is then
 * empty, so a second read only returned EAGAIN. A write after the read leaves
 * the fd readable again, and every caller re-checks its sequence after a drain.
 */
void niql__mirror_drain(int rfd) {
  uint64_t v;
  SYS_COUNT(fd_read);
  while (mirror_read(rfd, &v) < 0 && errno == EINTR) {
  }
}

int niql__poll(struct pollfd* fds, unsigned n, uint64_t deadline_ns) {
  struct timespec ts, *bound = NULL;
  #if NIQL_TEST_HOOKS
  if (g_poll_eintr > 0 && deadline_ns != NIQL_FOREVER) {
    g_poll_eintr--;
    for (uint64_t now; (now = niql__monotonic_ns()) < deadline_ns;) {
      to_timespec(deadline_ns - now, &ts);
      nanosleep(&ts, NULL);
    }
    return -EINTR;
  }
  #endif
  if (deadline_ns != NIQL_FOREVER) {
    uint64_t now = niql__monotonic_ns();
    to_timespec(deadline_ns > now ? deadline_ns - now : 0, &ts);
    bound = &ts;
  }
  SYS_COUNT(poll);
  int r = ppoll(fds, n, bound, NULL);
  return r < 0 ? -errno : r;
}

/* hrtimer_start puts a timerfd's timer on the calling CPU's timer base (the
 * caller is running, so the nohz target is itself). Never read: a periodic
 * timerfd would re-arm only on read, so each slot is a one-shot. */
int niql__timer_set(niql__timers* t, unsigned slot, uint64_t abs_ns) {
  if (slot >= NIQL_TIMER_MAX || !abs_ns) {
    return EINVAL;
  }
  if (t->fd[slot] < 0) {
    SYS_COUNT(timer_create);
    int fd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC | TFD_NONBLOCK);
    if (fd < 0) {
      return errno;
    }
    t->fd[slot] = fd;
  }
  struct itimerspec v;
  memset(&v, 0, sizeof v);
  to_timespec(abs_ns, &v.it_value);
  SYS_COUNT(timer_set);
  if (timerfd_settime(t->fd[slot], TFD_TIMER_ABSTIME, &v, NULL)) {
    const int e = errno;
    /* rc8.31 (#21362 2): EBADF or EINVAL, the number is no longer the timerfd
     * NIQL opened (the process closed it, or it names another file): drop it,
     * never close it, so the next arm opens a new one. */
    if (e == EBADF || e == EINVAL) {
      t->fd[slot] = -1;
    }
    return e;
  }
  return 0;
}

int niql__timers_clear(niql__timers* t, unsigned n, unsigned* fired) {
  int err = 0;
  *fired = 0;
  for (unsigned i = 0; i < n && i < NIQL_TIMER_MAX; ++i) {
    if (t->fd[i] < 0) {
      continue;
    }
    struct itimerspec zero, old;
    memset(&zero, 0, sizeof zero);
    SYS_COUNT(timer_set);
    if (timerfd_settime(t->fd[i], 0, &zero, &old)) {
      if (!err) {
        err = errno;
      }
      /* rc8.31 (#21362 2): a zeroed settime on NIQL's own timerfd cannot fail,
       * so the number is no longer that timer (closed, or another file's now),
       * whose timer went with its last descriptor: drop it, never close it. */
      t->fd[i] = -1;
      continue;
    }
    /* A one-shot's remaining time is 0 once it has expired. */
    if (!old.it_value.tv_sec && !old.it_value.tv_nsec) {
      ++*fired;
    }
  }
  return err;
}

#elif defined(__APPLE__)

int niql__futex_wait(_Atomic uint32_t* word, uint32_t expected,
                     uint64_t deadline_ns, int private_) {
  /* The kernel cannot report "value differed" separately; check first. */
  if (atomic_load(word) != expected) {
    return EAGAIN;
  }
  os_sync_wait_on_address_flags_t f =
      private_ ? OS_SYNC_WAIT_ON_ADDRESS_NONE : OS_SYNC_WAIT_ON_ADDRESS_SHARED;
  int r;
  SYS_COUNT(futex_wait);
  if (deadline_ns == NIQL_FOREVER) {
    r = os_sync_wait_on_address((void*)word, expected, 4, f);
  } else {
    uint64_t now = niql__monotonic_ns();
    if (now >= deadline_ns) {
      return ETIMEDOUT;
    }
    r = os_sync_wait_on_address_with_timeout((void*)word, expected, 4, f,
                                             OS_CLOCK_MACH_ABSOLUTE_TIME,
                                             deadline_ns - now);
  }
  if (r >= 0) {
    return 0;
  }
  int e = errno;
  if (e == ENOMEM || e == EFAULT) {
    return 0; /* documented transient early return */
  }
  return e;
}

int niql__futex_wake(_Atomic uint32_t* word, int count, int private_) {
  os_sync_wake_by_address_flags_t f =
      private_ ? OS_SYNC_WAKE_BY_ADDRESS_NONE : OS_SYNC_WAKE_BY_ADDRESS_SHARED;
  SYS_COUNT(futex_wake);
  int r = count == 1 ? os_sync_wake_by_address_any((void*)word, 4, f)
                     : os_sync_wake_by_address_all((void*)word, 4, f);
  if (r == 0) {
    return 0;
  }
  return errno == ENOENT ? 0 : errno; /* ENOENT: nobody was waiting */
}

int niql__futex_waitv_disabled(void) { return 1; }

int niql__futex_waitv(const niql__waitv* v, unsigned n, uint64_t deadline_ns) {
  (void)v;
  (void)n;
  (void)deadline_ns;
  return ENOSYS;
}

int niql__mirror_open(int* rfd, int* wfd) {
  int p[2];
  if (pipe(p) < 0) {
    return errno;
  }
  for (int i = 0; i < 2; ++i) {
    fcntl(p[i], F_SETFL, fcntl(p[i], F_GETFL) | O_NONBLOCK);
    fcntl(p[i], F_SETFD, FD_CLOEXEC);
  }
  *rfd = p[0];
  *wfd = p[1];
  return 0;
}

int niql__mirror_write(int wfd) {
  const char one = 1;
  SYS_COUNT(fd_write);
  if (write(wfd, &one, 1) == 1) {
    return 0;
  }
  return errno == EAGAIN ? 0 : errno;
}

void niql__mirror_drain(int rfd) {
  char buf[64];
  SYS_COUNT(fd_read);
  while (read(rfd, buf, sizeof buf) > 0) {
  }
}

  #if NIQL_TEST_HOOKS
static int g_poll_cap_ms = INT_MAX; /* niql_test_set_poll_cap_ms */
    #define POLL_CAP_MS g_poll_cap_ms
  #else
    #define POLL_CAP_MS INT_MAX
  #endif

/* poll() takes an int of milliseconds: a deadline further away than INT_MAX ms
 * (about 24.8 days) is waited in rounds of at most that, until the deadline, so
 * a long finite wait never wraps to an infinite one. */
int niql__poll(struct pollfd* fds, unsigned n, uint64_t deadline_ns) {
  for (;;) {
    int ms = -1;
    if (deadline_ns != NIQL_FOREVER) {
      uint64_t now = niql__monotonic_ns();
      uint64_t left = deadline_ns > now ? deadline_ns - now : 0;
      uint64_t left_ms = (left + 999999ull) / 1000000ull;
      ms = left_ms > (uint64_t)POLL_CAP_MS ? POLL_CAP_MS : (int)left_ms;
    }
    SYS_COUNT(poll);
    int r = poll(fds, (nfds_t)n, ms);
    if (r < 0) {
      return -errno;
    }
    if (r > 0 || ms < POLL_CAP_MS) {
      return r; /* an event, or this round ended at the deadline */
    }
  }
}

/* Test backend only: one kqueue per thread in fd[0], one-shot EVFILT_TIMER
 * events with a relative expiry. It exercises the arm/disarm bookkeeping;
 * the cpuidle effect exists only on Linux. */
int niql__timer_set(niql__timers* t, unsigned slot, uint64_t abs_ns) {
  if (slot >= NIQL_TIMER_MAX || !abs_ns) {
    return EINVAL;
  }
  if (t->fd[0] < 0) {
    SYS_COUNT(timer_create);
    int kq = kqueue();
    if (kq < 0) {
      return errno;
    }
    fcntl(kq, F_SETFD, FD_CLOEXEC);
    t->fd[0] = kq;
  }
  uint64_t now = niql__monotonic_ns();
  struct kevent ev;
  EV_SET(&ev, slot, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_NSECONDS,
         (intptr_t)(abs_ns > now ? abs_ns - now : 0), NULL);
  SYS_COUNT(timer_set);
  return kevent(t->fd[0], &ev, 1, NULL, 0, NULL) < 0 ? errno : 0;
}

int niql__timers_clear(niql__timers* t, unsigned n, unsigned* fired) {
  *fired = 0;
  if (t->fd[0] < 0 || !n) {
    return 0;
  }
  /* Collect the expired ones (a one-shot that fired stays queued until read).
   */
  struct kevent out[NIQL_TIMER_MAX];
  struct timespec zero = {0, 0};
  int expired[NIQL_TIMER_MAX] = {0};
  SYS_COUNT(timer_set);
  int k = kevent(t->fd[0], NULL, 0, out, (int)NIQL_TIMER_MAX, &zero);
  for (int i = 0; i < k; ++i) {
    if (out[i].filter == EVFILT_TIMER && out[i].ident < n &&
        !expired[out[i].ident]) {
      expired[out[i].ident] = 1;
      ++*fired;
    }
  }
  int err = 0;
  for (unsigned i = 0; i < n && i < NIQL_TIMER_MAX; ++i) {
    if (expired[i]) {
      continue;
    }
    struct kevent ev;
    EV_SET(&ev, i, EVFILT_TIMER, EV_DELETE, 0, 0, NULL);
    SYS_COUNT(timer_set);
    if (kevent(t->fd[0], &ev, 1, NULL, 0, NULL) < 0 && errno != ENOENT &&
        !err) {
      err = errno;
    }
  }
  return err;
}

#endif

#if NIQL_TEST_HOOKS
/* Test-only API (niql_test.h); absent from shipped builds. */
static _Thread_local void (*g_hook)(int, void*);
static _Thread_local void* g_hook_arg;

NIQL_API void niql_test_set_hook(void (*fn)(int where, void* arg), void* arg) {
  g_hook = fn;
  g_hook_arg = arg;
}

void niql__hook(int where) {
  if (g_hook) {
    g_hook(where, g_hook_arg);
  }
}

static _Thread_local uint64_t (*g_slice_clock)(void);
static _Thread_local uint64_t g_slice_clock_reads;

NIQL_API void niql_test_set_slice_clock(uint64_t (*fn)(void)) {
  g_slice_clock = fn;
  g_slice_clock_reads = 0;
}

NIQL_API uint64_t niql_test_slice_clock_reads(void) {
  return g_slice_clock_reads;
}

uint64_t niql__slice_clock(void) {
  g_slice_clock_reads++;
  return g_slice_clock ? g_slice_clock() : niql__monotonic_ns();
}

static _Thread_local int
    g_alloc_fail; /* the marked allocations left until the failing one */

NIQL_API void niql_test_set_alloc_fail(int nth) {
  g_alloc_fail = nth > 0 ? nth : 0;
}

int niql__test_alloc_ok(void) {
  return !(g_alloc_fail > 0 && --g_alloc_fail == 0);
}
  #if defined(__linux__)
NIQL_API void niql_test_set_waitv_disabled(int disabled) {
  atomic_store_explicit(&g_waitv_state, disabled ? 2 : 1, memory_order_relaxed);
}

NIQL_API void niql_test_set_poll_cap_ms(int ms) {
  (void)ms; /* ppoll takes a timespec: nothing to cap */
}
  #else
NIQL_API void niql_test_set_waitv_disabled(int disabled) { (void)disabled; }

NIQL_API void niql_test_set_poll_cap_ms(int ms) {
  g_poll_cap_ms = ms > 0 ? ms : INT_MAX;
}

/* The pipe backend's drain keeps its loop: it has no EINTR hook. */
NIQL_API void niql_test_set_drain_eintr(int times) { (void)times; }

NIQL_API void niql_test_set_poll_eintr(int times) { (void)times; }
  #endif
#endif

void niql__mirror_close(int rfd, int wfd) {
  if (rfd >= 0) {
    close(rfd);
  }
  if (wfd >= 0 && wfd != rfd) {
    close(wfd);
  }
}
