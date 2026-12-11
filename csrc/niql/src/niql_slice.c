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
 * Park slices: keep a waiting CPU out of deep idle while work is
 * in flight. Opt-in per call site; nothing here runs unless a site asks.
 *
 * Why it works (Linux cpuidle, menu governor): before a CPU enters idle,
 * menu_select returns the shallowest state when the CPU's next timer is due
 * sooner than the next state's target residency (the platform's value is in
 * /sys/devices/system/cpu/cpuN/cpuidle/stateM/residency). So a CPU with a
 * timer due within that residency takes the shallow state (fast exit, caches
 * kept) instead of the deep one (slow exit, power gated), whatever its idle
 * history predicts. ACPI defines a state's minimum residency as the time
 * after which it saves energy over any shallower state, so a stay in the deep
 * state shorter than its residency saves none: a timer within the residency
 * costs no power for waits that end within it. Waits that last longer go deep
 * once the slicing stops (slice_for), which is where the deep state pays.
 *
 * Form A (niql_slice_*): the timer is the park's own futex timeout, an hrtimer
 * on the waiting CPU. No syscall is added; the off path reads no clock.
 * Form B (niql_timer_*): per-thread one-shot timerfds around a call that takes
 * no deadline, armed on the calling CPU and never read.
 */
#include "niql_internal.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

/* ------------------------------------------------------------ the slice policy
 */
int32_t niql_slice_policy_from(uint32_t residency_us, uint32_t exit_us,
                               niql_slice_policy* out) {
  if (!out || out->size < sizeof *out) {
    return -EINVAL;
  }
  memset(out, 0, sizeof *out);
  out->size = sizeof *out;
  out->residency_us = residency_us;
  out->exit_us = exit_us;
  out->linger_count = 8;
  if (exit_us >= 100 && residency_us >= 8000) {
    uint32_t r_ms = residency_us / 1000;
    out->derived = 1;
    out->linger_cap_ms = r_ms * 7 / 8;
    out->step_slice_ms = r_ms / 2;
  } else {
    out->linger_cap_ms = 35;
    out->step_slice_ms = 20;
  }
  if (out->linger_cap_ms < 1) {
    out->linger_cap_ms = 1;
  }
  if (out->step_slice_ms < 1) {
    out->step_slice_ms = 1;
  }
  return 0;
}

/* One sysfs integer under root, or -1. */
static long idle_value(const char* root, int cpu, int state, const char* name) {
  char path[512], buf[64];
  if (snprintf(path, sizeof path,
               "%s/sys/devices/system/cpu/cpu%d/cpuidle/state%d/%s", root, cpu,
               state, name) >= (int)sizeof path) {
    return -1;
  }
  FILE* f = fopen(path, "r");
  if (!f) {
    return -1;
  }
  char* got = fgets(buf, sizeof buf, f);
  fclose(f);
  if (!got) {
    return -1;
  }
  char* end;
  long v = strtol(buf, &end, 10);
  return end == buf || v < 0 ? -1 : v;
}

int32_t niql_idle_deepest(const char* sys_root, const uint64_t* cpus,
                          uint32_t words, uint32_t* residency_us,
                          uint32_t* exit_us) {
  if (!cpus || !words || words > 1024 || !residency_us || !exit_us) {
    return -EINVAL;
  }
  const char* root = sys_root ? sys_root : "";
  uint32_t r_min = UINT32_MAX, x_max = 0;
  int any = 0;
  for (uint32_t w = 0; w < words; ++w) {
    for (int bit = 0; bit < 64; ++bit) {
      if (!((cpus[w] >> bit) & 1u)) {
        continue;
      }
      int cpu = (int)(w * 64u + (uint32_t)bit);
      long r = -1, x = -1;
      for (int k = 0; k < 16; ++k) {
        long rk = idle_value(root, cpu, k, "residency");
        long xk = idle_value(root, cpu, k, "latency");
        if (rk < 0 || xk < 0) {
          break;
        }
        if (idle_value(root, cpu, k, "disable") > 0) {
          continue; /* a disabled state is never entered */
        }
        r = rk;
        x = xk;
      }
      if (r < 0) {
        return -ENOENT;
      }
      any = 1;
      r_min = (uint32_t)r < r_min ? (uint32_t)r : r_min;
      x_max = (uint32_t)x > x_max ? (uint32_t)x : x_max;
    }
  }
  if (!any) {
    return -ENOENT;
  }
  *residency_us = r_min;
  *exit_us = x_max;
  return 0;
}

/* ------------------------------------------------------------------ Form A */
int32_t niql_slice_begin(niql_slice* s, uint64_t deadline_ns, uint64_t slice_ns,
                         uint64_t slice_for_ns) {
  if (!s || s->size < sizeof *s) {
    return -EINVAL;
  }
  s->deadline_ns = deadline_ns;
  s->slice_ns = slice_ns;
  s->slice_for_ns = slice_for_ns;
  s->until_ns = 0;
  s->next_ns = deadline_ns;
  s->parks = 0;
  s->reparks = 0;
  return 0;
}

uint64_t niql_slice_next(niql_slice* s) {
  s->parks++;
  if (!s->slice_ns) {
    return s->next_ns = s->deadline_ns; /* off: no clock read */
  }
  const uint64_t now = NIQL_SLICE_NOW();
  if (!s->until_ns) {
    s->until_ns = s->slice_for_ns == NIQL_FOREVER
                      ? NIQL_FOREVER
                      : niql__add_sat(now, s->slice_for_ns);
  }
  uint64_t d = s->deadline_ns;
  if (now < s->until_ns) {
    uint64_t e = niql__add_sat(now, s->slice_ns);
    if (e > s->until_ns) {
      e = s->until_ns; /* no slice deadline past the cap */
    }
    if (e < d) {
      d = e;
    }
  }
  return s->next_ns = d;
}

int32_t niql_slice_repark(niql_slice* s) {
  if (s->next_ns >= s->deadline_ns) {
    return 0; /* the caller's own deadline */
  }
  s->reparks++;
  return 1;
}

/* ------------------------------------------------------------------ Form B */
typedef struct tstate {
  niql__timers t;
  unsigned armed; /* slots [0, armed) are armed now */
  niql_timer_stats st;
} tstate;

static pthread_key_t g_key;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static int g_key_ok;
static _Thread_local tstate* t_state;

/* Thread exit: the destructor closes this thread's fds. */
static void tstate_free(void* p) {
  tstate* t = p;
  if (!t) {
    return;
  }
  niql__timers_close(&t->t);
  free(t);
}

static void key_init(void) {
  g_key_ok = pthread_key_create(&g_key, tstate_free) == 0;
}

static tstate* state(void) {
  if (t_state) {
    return t_state;
  }
  pthread_once(&g_once, key_init);
  if (!g_key_ok) {
    return NULL;
  }
  tstate* t = calloc(1, sizeof *t);
  if (!t) {
    return NULL;
  }
  niql__timers_init(&t->t);
  t->st.size = (uint32_t)sizeof t->st;
  if (pthread_setspecific(g_key, t)) {
    free(t);
    return NULL;
  }
  return t_state = t;
}

static int32_t arm_abs(const uint64_t* exp, uint32_t n) {
  if (!exp || !n) {
    return -EINVAL;
  }
  if (n > NIQL_TIMER_MAX) {
    return -E2BIG;
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (!exp[i]) {
      return -EINVAL;
    }
  }
  tstate* t = state();
  if (!t) {
    return -ENOMEM;
  }
  if (t->armed) {
    return -EBUSY;
  }
  for (uint32_t i = 0; i < n; ++i) {
    int e = niql__timer_set(&t->t, i, exp[i]);
    if (e) {
      unsigned fired;
      niql__timers_clear(&t->t, i, &fired); /* leave nothing armed */
      t->st.errors++;
      return -e;
    }
  }
  t->armed = n;
  t->st.arms++;
  t->st.timers += n;
  return (int32_t)n;
}

int32_t niql_timer_arm(uint64_t horizon_ns) {
  const uint64_t e = niql__add_sat(niql__monotonic_ns(), horizon_ns);
  return arm_abs(&e, 1);
}

int32_t niql_timer_arm_every(uint64_t slice_ns, uint64_t slice_for_ns) {
  if (!slice_ns) {
    return -EINVAL;
  }
  uint64_t k = slice_for_ns / slice_ns;
  if (k == 0) {
    k = 1;
  }
  if (k > NIQL_TIMER_MAX) {
    return -E2BIG;
  }
  uint64_t exp[NIQL_TIMER_MAX];
  const uint64_t now = niql__monotonic_ns();
  for (uint64_t i = 0; i < k; ++i) {
    exp[i] = niql__add_sat(now, (i + 1) * slice_ns);
  }
  return arm_abs(exp, (uint32_t)k);
}

int32_t niql_timer_arm_at(const uint64_t* expiry_ns, uint32_t n) {
  return arm_abs(expiry_ns, n);
}

int32_t niql_timer_disarm(void) {
  tstate* t = t_state;
  if (!t || !t->armed) {
    return 0; /* nothing armed: no syscall */
  }
  unsigned fired = 0;
  int e = niql__timers_clear(&t->t, t->armed, &fired);
  t->armed = 0;
  t->st.disarms++;
  t->st.fired += fired;
  return e ? -e : (int32_t)fired;
}

int32_t niql_timer_armed(void) { return t_state ? (int32_t)t_state->armed : 0; }

int32_t niql_timer_stats_get(niql_timer_stats* out) {
  if (!out) {
    return -EINVAL;
  }
  niql_timer_stats s;
  memset(&s, 0, sizeof s);
  if (t_state) {
    s = t_state->st;
    s.fds = niql__timers_open(&t_state->t);
  }
  s.size = (uint32_t)sizeof s;
  niql__copy_out(out, &s, s.size);
  return 0;
}

int32_t niql_timer_release(void) {
  tstate* t = t_state;
  if (!t) {
    return 0;
  }
  int32_t r = niql_timer_disarm();
  niql__timers_close(&t->t);
  return r < 0 ? r : 0;
}
