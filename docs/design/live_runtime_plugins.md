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
