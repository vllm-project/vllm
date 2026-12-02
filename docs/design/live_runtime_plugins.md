# Live Runtime Plugin Seams

Live runtime plugin seams let out-of-tree `vllm.general_plugins` packages bind worker RPCs without passing `--worker-extension-cls` or patching vLLM internals.

!!! warning "Security"
    Live runtime seams are **disabled by default** (`VLLM_ENABLE_LIVE_RUNTIME=0`). See [Security](../usage/security.md#1-minimize-exposed-endpoints) before enabling them, and use `VLLM_PLUGINS` to allowlist only trusted plugins.

## Enabling live runtime seams

Set `VLLM_ENABLE_LIVE_RUNTIME=1` alongside `VLLM_PLUGINS` before starting the engine or server:

```bash
VLLM_ENABLE_LIVE_RUNTIME=1 VLLM_PLUGINS=my_live_plugin vllm serve my-model
```

`VLLM_ENABLE_LIVE_RUNTIME` defaults to `False` and is separate from `VLLM_SERVER_DEV_MODE`:

- `VLLM_SERVER_DEV_MODE=1` registers HTTP admin endpoints (`/collective_rpc`, `/sleep`, `/reset_prefix_cache`) on the API server.
- `VLLM_ENABLE_LIVE_RUNTIME=1` binds in-process worker RPC handlers registered in `vllm.plugins.live_runtime`.

## Writing a `vllm.general_plugins` plugin

Register worker RPCs in `vllm.plugins.live_runtime` inside a re-entrant `vllm.general_plugins` entry point (either directly or with the `@register_worker_rpc("name")` decorator). For custom weight transports, register an engine with `WeightTransferEngineFactory.register_engine` and pair it with worker RPCs registered via `register_worker_rpc`.

```python
# my_live_plugin/__init__.py
from typing import Any

from vllm.plugins.live_runtime import register_worker_rpc


def register() -> None:
    @register_worker_rpc("live_ping")
    def _worker_ping(worker: Any, tag: str) -> dict[str, Any]:
        return {"rank": worker.rank, "tag": tag}
```

```toml
# pyproject.toml
[project.entry-points."vllm.general_plugins"]
my_live_plugin = "my_live_plugin:register"
```

Registered worker RPCs bind onto `WorkerWrapperBase.worker` during `init_worker()` when `VLLM_ENABLE_LIVE_RUNTIME=1` and raise `ValueError` on invalid/dunder names or attribute collisions with `WorkerWrapperBase` or the worker class.

## Built-in live-reload worker plugin

When `VLLM_ENABLE_LIVE_RUNTIME=1` is set, `vllm.plugins.builtin_live_reload` registers three default worker RPCs (without overriding any RPC name already registered by an external `vllm.general_plugins` package):

- `hot_reload_forward(path=..., sha256=...)`: Reads the candidate file once and verifies its SHA-256 (zero TOCTOU), loads `make_forward(orig_forward)` into a uniquely named isolated module, checks `ProcessStateGuard`, `parameter_layout(model)` (`data_ptr`, `shape`, `stride`, `dtype`, `device`), and worker idleness, swaps `worker.get_model().forward`, clears MM/encoder caches, and releases/recaptures full CUDA graphs (including workspace unlock) when active. Coordinates all distributed ranks with `_all_ranks_agree`, fails closed when `torch.compile` / Dynamo or piecewise CUDA graphs are enabled, and rolls back automatically on error.
- `restore_forward()`: Restores the boot `model.forward`, removes the isolated module from `sys.modules`, releases/recaptures full CUDA graphs if active, verifies boot process state across all ranks, and marks the slot broken if restore fails.
- `reset_runtime_state(seed=None, empty_cache=True)`: Clears worker MM/encoder caches, optionally empties accelerator cache, and deterministically reseeds worker RNGs.

Client-side helpers in `vllm.plugins.builtin_live_reload` verify `reset_prefix_cache()` succeeded (refusing if requests/KV blocks are active), flush MM caches if supported, compute the SHA-256 digest when omitted, and invoke `engine.collective_rpc(...)` directly — with separate sync (`*_on_engine` for `LLM`/`LLMEngine`) and async (`*_on_async_engine` for `AsyncLLM`) variants:

```python
from vllm.plugins.builtin_live_reload import (
    hot_reload_forward_on_async_engine,
    hot_reload_forward_on_engine,
    reset_runtime_state_on_engine,
    restore_forward_on_engine,
)

# Sync (LLM / LLMEngine)
hot_reload_forward_on_engine(engine, "/path/to/candidate_forward.py")
reset_runtime_state_on_engine(engine, seed=123)
restore_forward_on_engine(engine)

# Async (AsyncLLM)
await hot_reload_forward_on_async_engine(async_llm, "/path/to/candidate_forward.py")
```

## Concrete Use Cases

### 1. Fast `forward()` kernel iteration on a warm server

Keep model weights and KV cache allocated while iterating on a candidate `forward()` patch (with automatic rollback and deterministic reseeding):

```python
from vllm import LLM, SamplingParams
from vllm.plugins.builtin_live_reload import (
    hot_reload_forward_on_engine,
    reset_runtime_state_on_engine,
    restore_forward_on_engine,
)

# Launch with: VLLM_ENABLE_LIVE_RUNTIME=1 python bench.py
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=False, compilation_config={"mode": 0})
hot_reload_forward_on_engine(llm, "candidate_forward.py")
reset_runtime_state_on_engine(llm, seed=42)
out = llm.generate(["Hello"], SamplingParams(temperature=0.0, max_tokens=32))
restore_forward_on_engine(llm)
```

### 2. Selective CUDA graph bucket recapture & `keep_graph=True` retention

Drop and recapture a single `FULL` decode bucket without clearing unrelated captured buckets:

```python
from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper

wrapper = CUDAGraphWrapper(
    runnable=fn,
    vllm_config=vllm_config,
    runtime_mode=CUDAGraphMode.FULL,
    cudagraph_options=CUDAGraphOptions(keep_graph=True),
)
# Inspect or selectively drop one captured descriptor without clearing others:
descs = wrapper.captured_descriptors()
wrapper.reset_graph(descs[0])
```

### 3. Composable out-of-tree plugin registration without `--worker-extension-cls`

Register distinct worker RPCs from multiple `vllm.general_plugins` packages with automatic collision checking:

```python
from vllm.plugins.live_runtime import register_worker_rpc


def register() -> None:
    @register_worker_rpc("my_custom_probe")
    def _probe(worker, tag: str) -> dict[str, object]:
        return {"rank": worker.rank, "tag": tag}
```
