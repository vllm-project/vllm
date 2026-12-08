# NIQL: CPU wake-ups and queues that wait without polling

NIQL is a small C11 library for threads and processes that wait on each other. A waiting thread sleeps in the
kernel until there is work. A thread that publishes work makes a wake syscall only when someone is asleep.
This copy is the node tier's ring alone, under the C ABI (`include/niql.h`).
`VERSION` holds the library version; `NIQL_VERSION` names the snapshot a copy came from and the sha256 of every file
in it.

## Vendoring

This directory is NIQL's `node` profile. NIQL is not published separately: engines vendor pinned, immutable
snapshots of it, whole or as a profile (a subset). `NIQL_VERSION` pins this copy's release: the tag, the version and
ABI, the snapshot's sha256s, and the sha256 of every file here, so the checksum gate fails on a changed, missing or
extra file. Do not edit these files: changes go into NIQL and arrive with a new tag.
An engine may vendor the C files reformatted to its own clang-format style:
`NIQL_VERSION` then names the formatter and keeps each such file's snapshot sha256.

This copy holds these files:

- `VERSION`, `README.md` and `NIQL_VERSION` (written when the copy is made)
- `include/`: `niql.h`
- `src/`: `niql_internal.h`, `niql_lib.c`, `niql_os.c`, `niql_ring.c`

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

## Building

An engine links these sources into its own native module. Without make, they compile with:

```bash
cc -O2 -std=c11 -fPIC -fvisibility=hidden -pthread -I include -c src/*.c
```

- `-DNIQL_STATS=0` drops the per-handle counters.
- Every exported function takes integers and pointers only, so ctypes can call it.
  `niql_abi()` stands in for the header's ABI constants.
- Linux is the target. A Darwin backend exists for tests only.

## ABI

- Major version 2. `niql_abi()` returns `(major << 16) | minor`. Within a major the header is
  append-only. Every option and result struct starts with `size` and only grows at its end; an input shorter than
  its struct is `-EINVAL`.
- Every shared-memory object has a magic and a layout ABI word, bumped on any layout change, so mismatched peers
  refuse to attach. The ring's layout is layout ABI 1: a block with another layout word is `-EPROTO`, and a flag
  other than `NIQL_RING_CREATE` is `-EINVAL`.
- Status codes are `int32_t`: `NIQL_WOKEN` (0) or `NIQL_CHANGED` (1) on success, a negative errno on failure.
- Deadlines are absolute `CLOCK_MONOTONIC` nanoseconds. `NIQL_NO_WAIT` checks once and never sleeps; `NIQL_FOREVER`
  has no deadline.
- Nothing on a hot path allocates. Setup calls may allocate and make syscalls.
- The library never prints. `niql_set_log_fn(fn, user, max_level)` installs a hook for its reports.
- `niql_shm_fd_check(fd, min_bytes)` checks a segment before attaching: owned by this user, no group or other access,
  large enough. Creating the segment (a random name, `O_CREAT|O_EXCL`, mode 0600) and unlinking it once every peer
  has attached stay with the caller.

## Known limits

- Ring wakes are not coalesced: a burst of publishes while a reader is announced makes up to one `FUTEX_WAKE` each.
- A reader killed while parked leaves its announcement behind, so every later publish makes a wake syscall. This
  costs syscalls, not correctness.
