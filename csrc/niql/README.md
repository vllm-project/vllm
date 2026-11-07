# NIQL: CPU wake-ups and queues that wait without polling

NIQL is a small C11 library for threads and processes that wait on each other. A waiting thread sleeps in the
kernel until there is work. A thread that publishes work makes a wake syscall only when someone is asleep.
This copy is the node tier under the C ABI (`include/niql.h`): the ring, the doorbell, the wake-only group, the
event count, the wait set and the park slices.
`VERSION` holds the library version; `NIQL_VERSION` names the snapshot a copy came from and the sha256 of every file
in it.

## Vendoring

This directory is NIQL's `node-wait` profile. NIQL is not published separately: engines vendor pinned, immutable
snapshots of it, whole or as a profile (a subset). `NIQL_VERSION` pins this copy's release: the tag, the version and
ABI, the snapshot's sha256s, and the sha256 of every file here, so a check against it finds a changed, missing or
extra file. NIQL's vendoring tool runs that check; an engine's own hooks may skip this directory. Do not edit these
files: changes go into NIQL and arrive with a new tag.
An engine may vendor the C files reformatted to its own clang-format style:
`NIQL_VERSION` then names the formatter and keeps each such file's snapshot sha256.

This copy holds these files:

- `VERSION`, `README.md` and `NIQL_VERSION` (written when the copy is made)
- `include/`: `niql.h`
- `src/`: `niql_internal.h`, `niql_lib.c`, `niql_os.c`, `niql_ring.c`, `niql_doorbell.c`, `niql_waitset.c`, `niql_eventcount.c`, `niql_wakeonly.c`, `niql_slice.c`

Only these sources are compiled. `include/niql.h` declares the whole C library, so a declaration whose source is not
listed here is not compiled in this copy.

## The wait rule

Every construct follows one rule:

| Side | Steps |
| --- | --- |
| Sleeper | check every source; announce (seq_cst RMW or store); snapshot the futex word (seq_cst load); re-check every source; park with the kernel comparing the word, so work that lands in between returns at once |
| Waker | publish; bump the word (seq_cst RMW); load the announcement (seq_cst); make a wake syscall only if a sleeper is announced |

Handshake words are seq_cst on both sides. On Arm that means `LDAR`/`STLR`/`LDADDAL`/`CASAL`, never `LDAPR`.

| Construct | API | Shape | Wakes |
| --- | --- | --- | --- |
| Ring with acks | `niql_ring_*` | 1 writer, 1–1024 readers, per-reader acks, in shared memory | one `FUTEX_WAKE` per publish while a reader is announced |
| Doorbell | `niql_doorbell_*` | 1 sleeper, any number of ringers; shared or process-private; optional eventfd mirror; owner count | one wake per park, none while nobody is parked |
| Wake-only group | `niql_wakeonly_*` | 1 publisher, N sleepers on a node; carries a 64-bit value | one `FUTEX_WAKE(all)` per publish while any sleeper is announced |
| EventCount | `niql_ec_*` | an embeddable 8-byte primitive | one wake per notify while a waiter is announced |
| Wait set | `niql_waitset_*` | up to 128 sources: ring readers, doorbells, wake-only groups and eventcounts (one `futex_waitv`), or file descriptors and doorbell mirrors (one `poll`) | each source's own rule |

## Building

An engine links these sources into its own native module. Without make, they compile with:

```bash
cc -O2 -std=c11 -fPIC -fvisibility=hidden -pthread -I include -c src/*.c
```

- `-DNIQL_STATS=0` drops the per-handle counters.
- Every exported function takes integers and pointers only, so ctypes can call it.
  `niql_abi()`, `niql_doorbell_block_bytes()` and `niql_wakeonly_block_bytes()` stand in for the header's constants.
- Linux is the target. A Darwin backend exists for tests only.
  It has no `futex_waitv`, so a wait set over several futex words returns `-ENOSYS` there.

## ABI

- Major version 2. `niql_abi()` returns `(major << 16) | minor`. Within a major the header is
  append-only. Every option and result struct starts with `size` and only grows at its end. An option struct shorter
  than its type is `-EINVAL`. A result struct's `size` says how much room the caller has: the getters (`*_info_get`,
  `*_stats_get`, `niql_remote_domain_info`, `niql_timer_stats_get`) fill up to it and set it to the bytes filled;
  the calls that describe or decide need the whole struct (`niql_endpoint_describe`, `niql_pair_select`,
  `niql_slice_policy_from`, `niql_remote_egress_route`, `niql_remote_egress_route_from`; `niql_remote_topology` and
  `niql_remote_path_check` exactly
  their size), else `-EINVAL`. Each call's header comment says which.
- Every shared-memory object has a magic and a layout ABI word, bumped on any layout change, so mismatched peers
  refuse to attach. The ring's layout is layout ABI 1: a block with another layout word is `-EPROTO`, and a flag
  other than `NIQL_RING_CREATE` is `-EINVAL`.
- Results are `int32_t` unless the header says `int64_t`. A wait returns `NIQL_WOKEN` (0) or `NIQL_CHANGED` (1);
  other calls return 0 or the count their header names (a timer arm: the timers armed; a batch: the sends that
  failed). A negative errno is a failure.
- Deadlines are absolute `CLOCK_MONOTONIC` nanoseconds. `NIQL_NO_WAIT` checks once and never sleeps; `NIQL_FOREVER`
  has no deadline.
- Nothing on a hot path allocates. Setup calls may allocate and make syscalls.
- The library never prints. `niql_set_log_fn(fn, user, max_level)` installs a hook for its reports.
  It reports the `futex_waitv` fallback once.
- `niql_shm_fd_check(fd, min_bytes)` checks a segment before attaching: owned by this user, no group or other access,
  large enough. Creating the segment (a random name, `O_CREAT|O_EXCL`, mode 0600) and unlinking it once every peer
  has attached stay with the caller.

## Park slices

Opt-in per call site and off by default. They keep a waiting CPU out of deep idle while work is in flight (a step, a
transfer, a notice already rung), so the wake-up does not pay a deep state's exit latency.

Under the `menu` cpuidle governor, a CPU whose next timer is due sooner than the deep state's target residency takes
a shallow state. The platform's residencies are in `/sys/devices/system/cpu/cpuN/cpuidle/stateM/residency`. ACPI
defines a state's minimum residency as the time after which it saves energy over any shallower state, so a deep stay
shorter than that saves none. A timer within the residency therefore costs no power for waits that end within it.
The event still wakes the waiter at once, and the waiting thread does not poll.

| Form | For | How |
| --- | --- | --- |
| A, deadline slice | waits that take a deadline: every NIQL wait, Python waits with a timeout | Each park's deadline is min(caller's deadline, now + slice, start + slice_for). A slice that expires with no event parks again; after slice_for, one plain park runs to the caller's deadline. No syscall is added. |
| B, timer | blocking calls without a deadline, such as a CUDA event synchronize or a blocking receive | Per-thread one-shot `CLOCK_MONOTONIC` timerfds, armed right before the call and disarmed right after it on every path. A timer that fires interrupts the CPU and wakes no thread. At most `NIQL_TIMER_MAX` (8) per thread. |

- C: `niql_slice_begin`, `niql_slice_next`, `niql_slice_repark` (Form A; the loop is in `include/niql.h`);
  `niql_timer_arm`, `niql_timer_arm_every`, `niql_timer_arm_at`, `niql_timer_disarm`, `niql_timer_armed`,
  `niql_timer_stats_get`, `niql_timer_release` (Form B).
- Switches: one per site, `<ENGINE>_<SITE>_WAIT_SLICE_MS`, an integer from 0 to 1000 read once at start-up; 0 is off,
  and anything else is an error. Each engine documents its sites and defaults.
- The off path is unchanged: no extra clock read, timer or syscall.

Bounds: `niql_slice_policy_from(residency_us, exit_us, &policy)` gives one policy for every slicing site, after
`niql_slice_policy policy = {.size = sizeof policy};` (a smaller size is -EINVAL). Where the deepest idle state's exit
costs something and a slice can avoid it (exit at least 100 us, residency R at least 8 ms), the bounds are fractions
of R: a read linger's cap 7R/8 and a step slice R/2. Elsewhere, or with no idle-state table, the fixed bounds stay
(35 and 20 ms; 8 linger slices); no bound is below 1 ms.
`niql_idle_deepest` reads the deepest state that a set of CPUs shares.

The ring has one slicing trigger of its own: a read linger (`niql_ring_acquire_linger`) caps a reader's
first parks at a slice each, a bounded park near an expected wake, never a poll, which ends at the next publication.

A site fits when the wait is on a latency path with work in flight, usually ends within the deep state's residency,
and has no near deadline. Signs on the waiting thread's CPU: the deep state's `above` counter climbs, and wake-to-run
takes much longer than the shallow state's exit latency. It does not fit idle waits between requests (the deep state
is right there), waits that usually outlast the residency (slicing through them is polling), or very short waits that
rarely reach the deep state.

## Known limits

- Ring wakes are not coalesced: a burst of publishes while a reader is announced makes up to one `FUTEX_WAKE` each.
  The doorbell coalesces (one wake per park).
- A reader killed while parked leaves its announcement behind, so every later publish makes a wake syscall. This
  costs syscalls, not correctness.
- A ring that lands between arm and park costs the ringer one `FUTEX_WAKE` to a sleeper not yet in the kernel.
- Park slices were checked against the `menu` governor's source; other governors are unverified. The timer covers
  the waiting thread's CPU only. The no-extra-power argument rests on the firmware's minimum residency being the true
  break-even.
