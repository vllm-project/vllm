# Futex waits in the shared-memory MessageQueue

The local shared-memory `MessageQueue` carries the multiprocessing executor's
calls to its workers and their replies, and some process-group broadcasts. On the
stock backend, a waiting local reader, or a writer waiting for ring space, spins
and polls. With the futex backend it sleeps in the kernel until the other side
publishes or frees a slot, so a long wait costs no CPU time. The payload ring,
serialization, the tensor arena, overflow and the remote ZMQ transport are
unchanged.

## Selecting the backend

`VLLM_SHM_WAIT_BACKEND` selects the backend of each new writer's queue:

| Value | Backend |
| --- | --- |
| `auto` (default) | futex on 64-bit Linux x86_64/aarch64 CPython with the GIL enabled and the `vllm._shm_wait` extension installed; stock otherwise, and with an extension built for an older vLLM (without the doorbell) |
| `stock` | the spinning and polling wait; needs no native extension |
| `futex` | futex, or an error where it is unsupported or the extension is missing or older |

vLLM logs `Using futex MessageQueue wait backend.` when it selects futex, and the
reason when `auto` falls back to stock. A broken installation (an import error
inside the extension, an ABI or loader failure) is reported, not hidden by the
fallback. Set the variable before the engine starts: a queue keeps its writer's
backend, and its local readers follow the writer's handle whatever their own
environment says. Remote-only queues keep using ZMQ and never load the extension.
`VLLM_USE_SPINLOOP_EXT` applies to the stock backend only; vLLM warns once when it
is set with futex selected.

A single-GPU engine on the `uni` executor has no such queue. To exercise it, use
`--distributed-executor-backend mp`, and compare against `stock` with the same
executor, model, requests and hardware.

## Building the extension

A regular source build includes `vllm._shm_wait` on Linux x86_64 and aarch64. To
add it to an existing editable installation, follow the
[incremental compilation workflow](../contributing/incremental_build.md):

```sh
cmake --preset release
cmake --build --preset release --target _shm_wait
cmake --install cmake-build-release --component _shm_wait
```

The extension uses Python's stable API from 3.11 and requires the GIL. It binds
NIQL's ring, vendored in `csrc/niql` (see `csrc/niql/NIQL_VERSION`).

## Behavior

- The writer publishes only after a successful write; an aborted write publishes
  nothing. A reader releases its slot even if its consumer raises.
- A waiter registers, checks once more, then parks, so a publication or a
  cancellation cannot be missed.
- Deadlines are monotonic. A timeout <= 0 is one look, as on the stock backend,
  and an infinite timeout has no deadline. The long-wait message repeats every
  `VLLM_RINGBUFFER_WARNING_INTERVAL` seconds; on the futex backend a value <= 0
  turns it off.
- `shutdown()` wakes the local waiters and tells the peers. After a reader's
  `shutdown()`, the writer's next wait raises `BrokenPipeError`. After the
  writer's, a reader takes what was already published; then `readable()` returns
  true and the next dequeue raises `BrokenPipeError`. The stock backend does not
  see a peer's shutdown. The multiprocessing executor reports either one as an
  RPC failure: `worker queue closed`.
- A peer that exits without `shutdown()` is not detected: a futex wait is not a
  liveness check. The executor's worker monitor is.
- Idle dequeues park. The engine core's wait for a step's output while it
  handles new inputs, `spin_until_readable()`, parks on the queue and its input
  doorbell together (below); without the doorbell or `futex_waitv`, it yields in
  a loop while it watches both the queue and the caller's pending work.
- Only the creator of a shared-memory block registers it with the resource
  tracker and unlinks it; attaching processes do not.
- Each local reader's control record takes 128 bytes, so no two readers share a
  cache line. All local participants must run the same vLLM version.
- `Endpoint.stats()` and `Endpoint.snapshot()` are diagnostics for tests.

## Waiting for output or input together

While a step runs, the engine core waits for the step's output and also handles
new inputs (`MessageQueue.spin_until_readable()`). Its input queue rings a
process-local doorbell (`vllm._shm_wait.Doorbell`) after every put. The engine
thread reads the doorbell, checks its inputs, then parks in one `futex_waitv`
call on the queue's publication word and the doorbell together
(`Endpoint.wait_readable()`), instead of yielding in a loop. A remote reader
polls its socket and the doorbell's eventfd together instead of waking every
millisecond. While an overflow payload announced on the ring is still owed on the
local socket, the wait polls that socket instead, as the stock wait does. Without
`futex_waitv` (Linux before 5.16, or a filter that rejects it), or with `stock`, the
previous yielding loop is used.

A park whose deadline is far off lets the cpuidle governor put the waiting CPU
into a deep idle state. Where that state's target residency is long, a step of
a few to tens of milliseconds leaves it early, and its exit latency plus the
slower work after the wake delay the step's output, the first token most of
all. So while a step runs, each park ends after at most the slice policy's step
slice (below) and the engine parks again. The CPU's next
timer is then at most one slice away; when the slice is shorter than the deep
state's target residency, that keeps the governor on a shallow state, and the
output or an input still wakes the park at once. Only a step longer than the
slice wakes the thread, once per slice; the idle wait between requests is not
affected. `VLLM_ENGINE_STEP_WAIT_SLICE` is `auto` (the default) or `off`, one
park per wait. When the engine core reads step outputs from another node (its
output rank is remote), the wait is a poll on the socket and the doorbell's
eventfd, once per wait: slices have not been measured there. The slice is
`vllm.utils.wait_slice`'s; "Which other waits to slice" below says which other
waits can benefit and how to tell.

The doorbell follows the queue's rules: a waiter announces itself, rechecks,
then sleeps only if the kernel confirms nothing changed; a ring makes a wake
syscall only when the owner is parked, and one per park however many threads
ring. Other idle threads use the same doorbell (`shm_doorbell.py`):
`VLLM_WAKEUP_EVENTS=auto` (the default) lets the KV-events publisher sleep until
an event or a replay request arrives, and lets an engine core whose pending
requests only wait for grammar compilation or streaming input sleep until one
is posted to its input queue. `VLLM_WAKEUP_EVENTS=off` restores their timed
polling.

Two changes to the engine core's busy loop run with either wait backend,
`stock` included: after a step that ran no model, an input already queued or
deferred is handled at once instead of after the 1 ms sleep, and a
data-parallel rank counts a waiting request in its idle vote, so its wave keeps
running.

## Keeping step-queue workers ready for the next step

Between steps, a step queue's workers park with no deadline, so their CPUs can
reach a deep idle state, and the step's publication then pays that state's exit
on the way to the first token. The read linger keeps a KV-producing instance's workers
on a shallow idle state instead: a bounded park. The reader parks in short
slices, each a futex wait with its own timer, so the idle governor predicts a
short idle, and the publication still wakes it at once. Nothing spins or polls.

The workers of a KV-producing instance (`kv_role` `kv_producer` or `kv_both`: the
prefill side of a disaggregated deployment, and also a decode instance configured
as `kv_both`) cap the first 8 parks of each step read at the linger slice, then
park as before.
`VLLM_SHM_READ_LINGER` is `auto` (the default: 8 linger slices) or `off`.
`kv_consumer` instances, instances without KV transfer and other queues never
linger.

**One slice policy** (`vllm.utils.wait_slice.default_slice_bounds`) gives the
step slice and the linger slice. It is NIQL's, from the vendored
`csrc/niql` through `vllm._shm_wait`, so every engine that uses NIQL slices
alike. It reads, once per process, the deepest idle state enabled on every CPU
the process may run on (`/sys/devices/system/cpu/cpuN/cpuidle/stateM/residency`
and `latency`, in microseconds, and `disable`; a state whose `disable` cannot be
read is not enabled, and one whose `residency` or `latency` cannot be read is
skipped): that state's smallest target residency R and largest exit
latency over those CPUs, since a waiter can land on any of them. Where that
exit is costly (at least 100 us) and the state needs a long idle to pay off (R
of at least 8 ms), each slice is a fraction of R, below R, so the governor stays
shallow inside it: the step slice R/2 and the linger slice 7R/8, in whole
milliseconds and never under 1 ms; the linger slice is at most 1 s, the most
`Endpoint.acquire()` takes. Elsewhere (a short deepest state, no state enabled
on every CPU, or no `vllm._shm_wait`) the slices are the constants 20 and
35 ms. The process logs
its slices once at startup.

The linger bounds the park inside `Endpoint.acquire()`, so its cost is bounded:
a KV-producing instance's worker makes at most 8 short waits per idle step.

### Which other waits to slice

A wait is worth a site switch (`VLLM_<SITE>_WAIT_SLICE`, see
`vllm.utils.wait_slice`) when:

- it is on a latency path while work is in flight;
- it usually lasts from about a millisecond up to the deep state's target
  residency;
- its own deadline is far or absent, and the wake is not a timer;
- the deepest idle state's `above` count climbs on that CPU
  (`/sys/devices/system/cpu/cpu*/cpuidle/state*/above`);
- wake-to-run takes an order of magnitude longer than from a shallow state;
- the cost shows at low load and fades at higher load.

Not a fit: idle waits between requests (the deep state is right there), waits
usually longer than the deep state's target residency, and sub-millisecond
waits. Judge a site by performance per watt (for example, socket energy per
output token) together with its TTFT and ITL percentiles.

Each endpoint and doorbell counts its waits (`stats()`): fast-path returns,
parks, wakes, skipped wakes, spurious wakes and timeouts. A deadline that
expires with work already present is counted separately; it should stay zero.
Readers also count the linger slices that ended with nothing published.

## Tests

```sh
.venv/bin/python -m pytest tests/distributed/test_futex_control.py
.venv/bin/python -m pytest tests/distributed/test_shm_doorbell.py
.venv/bin/python -m pytest tests/distributed/test_shm_broadcast.py
```
