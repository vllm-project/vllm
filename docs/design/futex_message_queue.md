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
| `auto` (default) | futex on 64-bit Linux x86_64/aarch64 CPython with the GIL enabled and the `vllm._shm_wait` extension installed; stock otherwise |
| `stock` | the spinning and polling wait; needs no native extension |
| `futex` | futex, or an error where it is unsupported or the extension is missing |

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
- The executor's active-output wait, `spin_until_readable()`, still yields in a
  loop while it watches both the queue and the caller's pending work. Idle
  dequeues park.
- Only the creator of a shared-memory block registers it with the resource
  tracker and unlinks it; attaching processes do not.
- Each local reader's control record takes 128 bytes, so no two readers share a
  cache line. All local participants must run the same vLLM version.
- `Endpoint.stats()` and `Endpoint.snapshot()` are diagnostics for tests.

## Tests

```sh
.venv/bin/python -m pytest tests/distributed/test_futex_control.py
.venv/bin/python -m pytest tests/distributed/test_shm_broadcast.py
```
