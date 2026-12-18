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
 * One wait over several sources (readable or doorbell, generalized).
 * Futex sources: check all; announce on all (ring reader:
 * reader_waiters += 1 and snapshot data_event; doorbell: token = ARMED|seen;
 * wake-only: waiters += 1 and snapshot word; eventcount: waiters += 1, key);
 * re-check all; one futex_waitv on every word (a plain futex wait for one
 * word), so a publish on any source between the re-check and the park makes
 * the kernel compare fail; un-announce all; report what is ready.
 * Fd sources: one poll() over the fds and each doorbell's eventfd mirror,
 * with the doorbells fd-armed first (check, announce, re-check, poll).
 * Without futex_waitv a multi-word wait returns -ENOSYS after its checks.
 */
#define _GNU_SOURCE
#include "niql_internal.h"

#include <poll.h>
#include <stdlib.h>

enum { K_RING = 1, K_DB, K_WO, K_EC, K_FD };

typedef struct {
  int kind;
  uint32_t token;

  union {
    niql_ring_ep* ring;

    struct {
      niql_doorbell* d;
      uint32_t seen;
    } db;

    struct {
      niql_wakeonly* w;
      uint64_t last;
    } wo;

    struct {
      niql_eventcount* ec;
      uint32_t key;
      int private_;
    } ec;

    struct {
      int fd;
      short events;
      short revents;
    } fd;
  } u;
} Src;

struct niql_waitset {
  Src s[NIQL_WAITSET_MAX];
  uint32_t n, n_fd, n_futex_only, n_db_nofd;
  niql_stats st;
};

int32_t niql_waitset_create(uint32_t flags, niql_waitset** out) {
  (void)flags;
  if (!out) {
    return -EINVAL;
  }
  niql_waitset* ws = calloc(1, sizeof *ws);
  if (!ws) {
    return -ENOMEM;
  }
  ws->st.size = (uint32_t)sizeof ws->st;
  *out = ws;
  return 0;
}

void niql_waitset_free(niql_waitset* ws) { free(ws); }

int32_t niql_waitset_clear(niql_waitset* ws) {
  if (!ws) {
    return -EINVAL;
  }
  ws->n = ws->n_fd = ws->n_futex_only = ws->n_db_nofd = 0;
  return 0;
}

static Src* slot(niql_waitset* ws) {
  return ws && ws->n < NIQL_WAITSET_MAX ? &ws->s[ws->n] : NULL;
}

int32_t niql_waitset_add_ring(niql_waitset* ws, niql_ring_ep* reader,
                              uint32_t token) {
  Src* s = slot(ws);
  if (!s || !reader || !niql__ring_is_reader(reader) || ws->n_fd) {
    return -EINVAL;
  }
  s->kind = K_RING;
  s->token = token;
  s->u.ring = reader;
  ws->n++;
  ws->n_futex_only++;
  return 0;
}

int32_t niql_waitset_add_doorbell(niql_waitset* ws, niql_doorbell* d,
                                  uint32_t seen, uint32_t token) {
  Src* s = slot(ws);
  if (!s || !d) {
    return -EINVAL;
  }
  if (ws->n_fd && !niql__db_has_fd(d)) {
    return -EINVAL;
  }
  s->kind = K_DB;
  s->token = token;
  s->u.db.d = d;
  s->u.db.seen = seen;
  ws->n++;
  if (!niql__db_has_fd(d)) {
    ws->n_db_nofd++;
  }
  return 0;
}

int32_t niql_waitset_add_wakeonly(niql_waitset* ws, niql_wakeonly* w,
                                  uint64_t last, uint32_t token) {
  Src* s = slot(ws);
  if (!s || !w || ws->n_fd) {
    return -EINVAL;
  }
  s->kind = K_WO;
  s->token = token;
  s->u.wo.w = w;
  s->u.wo.last = last;
  ws->n++;
  ws->n_futex_only++;
  return 0;
}

int32_t niql_waitset_add_eventcount(niql_waitset* ws, niql_eventcount* ec,
                                    uint32_t key, uint32_t ec_flags,
                                    uint32_t token) {
  Src* s = slot(ws);
  if (!s || !ec || ws->n_fd) {
    return -EINVAL;
  }
  s->kind = K_EC;
  s->token = token;
  s->u.ec.ec = ec;
  s->u.ec.key = key;
  s->u.ec.private_ = (ec_flags & NIQL_EC_PRIVATE) != 0;
  ws->n++;
  ws->n_futex_only++;
  return 0;
}

int32_t niql_waitset_add_fd(niql_waitset* ws, int fd, short events,
                            uint32_t token) {
  Src* s = slot(ws);
  if (!s || fd < 0 || ws->n_futex_only || ws->n_db_nofd) {
    return -EINVAL;
  }
  s->kind = K_FD;
  s->token = token;
  s->u.fd.fd = fd;
  s->u.fd.events = events;
  s->u.fd.revents = 0;
  ws->n++;
  ws->n_fd++;
  return 0;
}

static int src_ready(Src* s) {
  switch (s->kind) {
    case K_RING:
      return niql__ring_ready(s->u.ring) !=
             0; /* ready, or an error to report */
    case K_DB:
      return niql__db_ready(s->u.db.d, s->u.db.seen);
    case K_WO:
      return niql__wo_ready(s->u.wo.w, s->u.wo.last);
    case K_EC:
      return atomic_load(niql__ec_word(s->u.ec.ec)) != s->u.ec.key;
    case K_FD:
      return (s->u.fd.revents &
              (s->u.fd.events | POLLERR | POLLHUP | POLLNVAL)) != 0;
  }
  return 0;
}

static uint32_t collect(niql_waitset* ws, uint32_t* ready, uint32_t cap) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < ws->n; ++i) {
    if (src_ready(&ws->s[i])) {
      if (n < cap) {
        ready[n] = ws->s[i].token;
      }
      n++;
    }
  }
  return n;
}

static void unannounce(niql_waitset* ws, uint32_t upto) {
  for (uint32_t i = 0; i < upto; ++i) {
    Src* s = &ws->s[i];
    switch (s->kind) {
      case K_RING:
        niql__ring_reader_unannounce(s->u.ring);
        break;
      case K_DB:
        niql__db_unannounce(s->u.db.d);
        break;
      case K_WO:
        niql__wo_unannounce(s->u.wo.w);
        break;
      case K_EC:
        niql__ec_unannounce(s->u.ec.ec);
        break;
    }
  }
}

static int32_t fd_wait(niql_waitset* ws, uint64_t deadline_ns, uint32_t* ready,
                       uint32_t cap, uint32_t* n_ready) {
  struct pollfd p[NIQL_WAITSET_MAX];
  int first = 1;
  for (;;) {
    for (uint32_t i = 0; i < ws->n; ++i) {
      if (ws->s[i].kind == K_FD) {
        ws->s[i].u.fd.revents = 0;
      }
    }
    uint32_t n = collect(ws, ready, cap); /* doorbells: no syscall */
    if (n) {
      if (first) {
        NIQL_COUNT(&ws->st, fast);
      }
      *n_ready = n < cap ? n : cap;
      return 0;
    }
    first = 0;
    /* Announce on every doorbell's mirror; one that already moved is ready. */
    uint32_t np = 0, armed_upto = 0;
    int moved = 0;
    for (uint32_t i = 0; i < ws->n; ++i) {
      Src* s = &ws->s[i];
      if (s->kind == K_DB) {
        int a = niql__db_fd_announce(s->u.db.d, s->u.db.seen);
        if (a < 0) {
          /* Undo only the announces that succeeded, as the futex branch
           * does. This one failed (-EBUSY: another arm holds the doorbell), and
           * that arm stays. */
          for (uint32_t j = 0; j < i; ++j) {
            if (ws->s[j].kind == K_DB) {
              niql__db_fd_unannounce(ws->s[j].u.db.d);
            }
          }
          return a;
        }
        armed_upto = i + 1;
        if (a == 0) {
          moved = 1;
          break;
        }
        p[np].fd = niql_doorbell_fd(s->u.db.d);
        p[np].events = POLLIN;
        p[np].revents = 0;
        np++;
      } else {
        p[np].fd = s->u.fd.fd;
        p[np].events = s->u.fd.events;
        p[np].revents = 0;
        np++;
      }
    }
    int r = 0;
    if (!moved) {
      NIQL_COUNT(&ws->st, parks);
      r = niql__poll(p, np, deadline_ns);
    } else {
      NIQL_COUNT(&ws->st, recheck_ready);
    }
    /* Un-announce; copy fd results back; drain mirrors that fired. */
    uint32_t k = 0;
    for (uint32_t i = 0; i < ws->n && (moved ? i < armed_upto : 1); ++i) {
      Src* s = &ws->s[i];
      if (s->kind == K_DB) {
        niql__db_fd_unannounce(s->u.db.d);
        if (!moved && (p[k].revents & POLLIN)) {
          niql_doorbell_fd_drain(s->u.db.d);
        }
        k++;
      } else {
        if (!moved) {
          s->u.fd.revents = p[k].revents;
        }
        k++;
      }
    }
    n = collect(ws, ready, cap);
    if (n) {
      *n_ready = n < cap ? n : cap;
      return 0;
    }
    if (r == 0 && !moved) {
      NIQL_COUNT(&ws->st, timeouts);
      return -ETIMEDOUT;
    }
    if (r < 0) {
      if (r == -EINTR) {
        NIQL_COUNT(&ws->st, interrupted);
      }
      return r;
    }
    NIQL_COUNT(&ws->st, spurious); /* a stale mirror write; poll again */
  }
}

int32_t niql_waitset_wait(niql_waitset* ws, uint64_t deadline_ns,
                          uint32_t* ready, uint32_t cap, uint32_t* n_ready) {
  if (!ws || !n_ready || (cap && !ready) || ws->n == 0) {
    return -EINVAL;
  }
  *n_ready = 0;
  NIQL_COUNT(&ws->st, waits);
  if (ws->n_fd) {
    return fd_wait(ws, deadline_ns, ready, cap, n_ready);
  }
  int first = 1, after_park = 0, timed_out = 0;
  niql__waitv v[NIQL_WAITSET_MAX];
  for (;;) {
    uint32_t n = collect(ws, ready, cap);
    if (n) {
      if (first) {
        NIQL_COUNT(&ws->st, fast);
      }
      if (timed_out) {
        NIQL_COUNT(&ws->st, timeouts_with_work);
      }
      *n_ready = n < cap ? n : cap;
      return 0;
    }
    if (after_park) {
      NIQL_COUNT(&ws->st, spurious);
    }
    first = after_park = 0;
    if (timed_out ||
        (deadline_ns != NIQL_FOREVER && niql__monotonic_ns() >= deadline_ns)) {
      NIQL_COUNT(&ws->st, timeouts);
      return -ETIMEDOUT;
    }
    NIQL_HOOK(NIQL_HOOK_AFTER_CHECK);
    /* Announce on every source and snapshot its word. */
    uint32_t nw = 0;
    for (uint32_t i = 0; i < ws->n; ++i) {
      Src* s = &ws->s[i];
      switch (s->kind) {
        case K_RING:
          v[nw].word = niql__ring_reader_announce(s->u.ring, &v[nw].expected);
          v[nw].private_ = 0;
          break;
        case K_DB: {
          int a = niql__db_announce(s->u.db.d, s->u.db.seen);
          if (a) {
            unannounce(ws, i);
            return a;
          }
          v[nw].word = niql__db_word(s->u.db.d, &v[nw].private_);
          v[nw].expected = s->u.db.seen;
          break;
        }
        case K_WO:
          v[nw].word =
              niql__wo_announce(s->u.wo.w, &v[nw].expected, &v[nw].private_);
          break;
        case K_EC:
          niql__ec_announce(s->u.ec.ec);
          v[nw].word = niql__ec_word(s->u.ec.ec);
          v[nw].expected = s->u.ec.key;
          v[nw].private_ = s->u.ec.private_;
          break;
      }
      nw++;
    }
    /* Re-check every source after announcing. */
    n = collect(ws, ready, cap);
    int e = 0;
    if (!n) {
      NIQL_HOOK(NIQL_HOOK_BEFORE_PARK);
      e = nw == 1 ? niql__futex_wait(v[0].word, v[0].expected, deadline_ns,
                                     v[0].private_)
                  : niql__futex_waitv(v, nw, deadline_ns);
      if (e != ENOSYS) {
        NIQL_COUNT(&ws->st, parks);
      }
    } else {
      NIQL_COUNT(&ws->st, recheck_ready);
    }
    unannounce(ws, ws->n);
    if (n) {
      continue; /* the loop top reports it */
    }
    switch (e) {
      case 0:
        NIQL_COUNT(&ws->st, woken);
        after_park = 1;
        break;
      case EAGAIN:
        NIQL_COUNT(&ws->st, parks_changed);
        after_park = 1;
        break;
      case ETIMEDOUT:
        timed_out = 1;
        break;
      case EINTR:
        NIQL_COUNT(&ws->st, interrupted);
        return -EINTR;
      default:
        return -e; /* ENOSYS: the caller falls back; others: errors */
    }
  }
}

int32_t niql_waitset_stats(const niql_waitset* ws, niql_stats* out) {
  if (!ws || !out) {
    return -EINVAL;
  }
  niql__copy_out(out, &ws->st, sizeof ws->st);
  return 0;
}
