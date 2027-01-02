# Live Update for Python workers (experimental)

Use `--live-update-root` to try reviewed Python or Triton worker changes on a
running generation server. The server exposes `GET` and `PUT /v1/admin/engine`
only when this option is set. A restart always loads the original code.

!!! warning
    Treat the ability to stage artifacts and authorize updates as permission to
    execute code on every worker. Use a dedicated private Unix socket. Keep the
    socket, the key and the artifact directory inaccessible to inference clients.
    Never forward the admin endpoint through a public proxy. A digest identifies
    the bytes to run. It does not establish that the code is safe.

## Start a private server

Use a single Python frontend and one engine core in eager mode. Tensor parallelism
is supported. Pipeline, context and data parallelism, KV transfer, CUDA graphs,
torch.compile, gRPC, server dev mode and other worker extensions are incompatible.

```bash
umask 077
export RUN_DIR=$(mktemp -d)
python -c 'import secrets; print(secrets.token_hex(32))' > "$RUN_DIR/admin.key"
vllm serve Qwen/Qwen3-0.6B --enforce-eager \
    --uds "$RUN_DIR/engine.sock" --live-update-root "$RUN_DIR" &
```

Wait for the server to start. Both inference and administration use this socket.
The directory and regular files must be owner-only. Use a random admin key of
at least 32 printable, non-space ASCII characters. If you configure an API key,
send its usual bearer header as well. The two keys must differ.

## Plan, apply and restore

Make a copy of the installed GPU sampler module named `reviewed_sampler.py` in
your working directory. Edit only the body of `Sampler.apply_sampling_params`.
For example, add `logits = logits.contiguous()` as the first statement for a
behavior-preserving exercise. Leave the installed module untouched. Review
the whole file before staging it. Use the same vLLM installation as the server.

```python
import hashlib
import os
from pathlib import Path
from uuid import uuid4

import httpx
import vllm

root = Path(os.environ["RUN_DIR"])
module = Path(vllm.__file__).parent / "v1/worker/gpu/sample/sampler.py"
candidate = Path("reviewed_sampler.py").read_bytes()
digest = hashlib.sha256(candidate).hexdigest()
artifact = root / f"{digest}.py"
with artifact.open("xb") as f:
    f.write(candidate)
artifact.chmod(0o600)

code = [{
    "kind": "python",
    "target": "vllm.v1.worker.gpu.sample.sampler:Sampler.apply_sampling_params",
    "base_hash": hashlib.sha256(module.read_bytes()).hexdigest(),
    "artifact_sha256": digest,
}]
endpoint = "/v1/admin/engine"
with httpx.Client(
    transport=httpx.HTTPTransport(uds=str(root / "engine.sock")),
    base_url="http://localhost",
    headers={"X-vLLM-Admin-Key": (root / "admin.key").read_text().strip()},
    timeout=200,
) as client:
    state = client.get(endpoint).raise_for_status().json()

    def update(revision, desired, dry_run=True):
        response = client.put(endpoint, json={
            "expected_instance_id": state["instance_id"],
            "expected_revision": revision,
            "operation_id": uuid4().hex,
            "spec": {"code": desired},
            "dry_run": dry_run,
            "max_level": "L0",
            "verify": {"prompt_token_ids": [1, 2, 3]},
        })
        result = response.raise_for_status().json()
        print(result)
        return result

    update(state["revision"], code)
    applied = update(state["revision"], code, dry_run=False)
    if applied["outcome"] == "applied":
        update(applied["revision"], [], dry_run=False)
```

The default dry run checks the edit and the loaded version on each rank.
It leaves admission open. The request body is limited to 4 KiB. Artifacts are
full UTF-8 modules up to 256 KiB, selected by SHA-256. The endpoint accepts
neither source text nor arbitrary file paths. L0 supports an existing
undecorated synchronous function or method under `vllm.v1.worker`. Restore the
current change before applying another.

## Update a function and its callers together

The default `mode` is `"body"`. It permits one function body change and keeps
its signature fixed. For a structural update, set `"mode": "structural"` on
each Python entry in `spec.code`. Each entry supplies one complete module
and names an existing function or method that the candidate changes. The
planner discovers the other edits in that module.

For example, add `*, scale: float = 1.0` after the last positional parameter
of `Sampler.apply_sampling_params`, call a new helper from its body and pass
`scale=1.0` from `Sampler.sample`. Stage the edited file as above and set
`code[0]["mode"] = "structural"` before the first PUT. Inspect the dry run's
`modules` list. It reports both methods in `changed` and the helper in `added`.
To update a caller in another worker module, stage that file separately and
append its entry to the same list. Submit all entries in one PUT.

- A change set can include up to four distinct modules, with up to 32 changed
  or added bindings per module. Each artifact keeps its own SHA-256. For
  multiple modules, the transaction hashes cover the concatenated hex digests
  in request order. GET returns the active entries in that order.
- Existing functions keep their identity, including through bound methods and
  imported aliases. You can change defaults and annotations and add optional
  parameters. Keep existing parameter names, positions and calling conventions.
  New required parameters, changed closures and decorated targets are rejected.
- You can add synchronous functions, methods and plain helper classes. Use
  literal or named defaults. New module-level imports must use one absolute
  import per statement and resolve to already-loaded modules and attributes
  on every worker. Additions cannot shadow existing bindings. Do not remove
  definitions or change existing class headers or fields.
- The dry run does not execute candidate declarations. After the baseline
  probe, workers stage the declarations, then publish the edits together.
  Every edited existing function must run in both probes on every rank.
  Choose a prompt that exercises the full call chain. Check additional
  helper paths separately. A signature check cannot prove caller semantics.

The whole set shares one revision. PUT with `spec.code=[]` restores the
previous function bodies, defaults, annotations and docstrings, and removes
the new bindings. Keep helper objects local to the request. Restoring a
binding cannot revoke a reference saved elsewhere.

## Update a Triton kernel or an inlined helper (L1)

Use one existing top-level `@triton.jit` definition under `vllm.v1.worker`.
Change only its body. Keep its signature, defaults and decorators, including
any `@triton.autotune` or `@triton.heuristics` wrappers. The worker needs a
native Triton JIT with inspectable source and device caches.

For example, copy `v1/worker/gpu/sample/gumbel.py` from the installed package
to `reviewed_gumbel.py`. In `gumbel_noised_argmax`, insert
`logits = tl.where(mask, logits, float("-inf"))` immediately before the
final `return tl.max(...)`. Adapt the client above as follows.

1. Set `module` to the installed `gumbel.py` and read `candidate` from
   `reviewed_gumbel.py`. Stage the file and compute both hashes as above.
2. Set `kind` to `"triton"` and `target` to
   `"vllm.v1.worker.gpu.sample.gumbel:gumbel_noised_argmax"`.
3. Set `"max_level": "L1"` on **every** PUT, including the dry run and the
   empty `code` list for restore. The default limit is L0.

Check the dry run's `affected` list for the helper, `gumbel_block_argmax`
and `_gumbel_sample_kernel`. Ranks must agree on the loaded callers.
The worker invalidates the in-memory JIT and autotuning caches of the target
and its transitive callers. It precompiles the specializations exercised by
the baseline before running the candidate probe. Check `probes.before` and
`probes.after` for the kernel names and compiled hashes launched on each
rank. An inlined helper is verified through its calling kernel. A failed
compile or probe triggers rollback and a fresh probe of the previous code.
Restore reinstates the original cached binaries. Triton manages its own
content-addressed disk cache.

Use this with trusted code only. A probe cannot cover untested shapes or
recover from a GPU fault. External compiled handles, captured graphs and
callers hidden in application-owned caches are outside the transaction.

## Interpret the result

On apply, new requests wait while existing requests finish, including streams.
The engine clears caches on pause. Each rank prepares the change and must run
the target during a greedy baseline probe before any rank commits. The candidate
must run on all ranks and match the baseline's first token. For an intentional
change, set `verify.expected_token_id` to the new token ID. Choose a probe of
1 to 32 prompt tokens that exercises the target.

Check `outcome` even on HTTP 200. Only `applied` and `restored` advance the
revision. A failed prepare or missed baseline returns `rejected`. A failed
commit or candidate check returns `rolled_back` once the previous binding and
its probe have been verified. Restoration uses the original probe. A single
token is a smoke check. Validate your workload separately.

After a disconnect, read `GET /v1/admin/engine` for `busy`, `admission_closed`,
`in_flight`, the active `spec`, `revision` and `last_result`. A stale revision,
a concurrent writer or a drain exceeding 60 seconds returns HTTP 409. A worker
crash, a transaction exceeding 120 seconds or an unverifiable rollback can
require a restart. If `restart_required` is true, inference stays closed.
Restoring a function cannot undo external side effects of the candidate.
