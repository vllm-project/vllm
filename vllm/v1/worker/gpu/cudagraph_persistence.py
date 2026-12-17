# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graph persistence (`--cuda-graph-persistence {save,load}`).

SAVE captures the CUDA graphs as usual and archives them; LOAD restores them
from the archive instead of capturing. vLLM calls the process's backend at
fixed points of the engine start and passes values only (config, model,
descriptor, pool, bytes), never a runner. Every method has a no-op default,
and without the flag every process uses the inactive backend.

The backend is Foundry (`pip install foundry-core`), reached through its
versioned API, `foundry.integration.vllm.api`. When Foundry is missing or too
old, or refuses a configuration (`Unsupported`: unsupported engine features, a
mismatched or unfinished archive, a process started without its driver hook),
vLLM logs why and starts natively. Refusals happen before anything is set up,
and every rank decides from the same inputs, so the ranks fall back together.
"""

import importlib
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig

logger = init_logger(__name__)

FOUNDRY_API = "foundry.integration.vllm.api"
# Foundry API versions this adapter calls: same major, at least this minor.
FOUNDRY_API_VERSION = (1, 3)
# Breakable (PIECEWISE) graphs need this minor; older ones capture them natively.
FOUNDRY_BREAKABLE_API_VERSION = (1, 4)
INSTALL_HINT = (
    "--cuda-graph-persistence needs Foundry: pip install 'foundry-core>=0.2' "
    "(https://github.com/foundry-org/foundry)"
)


class CudaGraphPersistenceBackend:
    """The interface a persistence backend implements: it saves (SAVE) or
    restores (LOAD) the CUDA graphs of one engine process. Every method has a
    no-op default, under which vLLM captures natively."""

    def activate(self, vllm_config: "VllmConfig") -> None:
        """Once per process, before any other call. May raise the backend's
        `Unsupported` (vLLM then starts natively)."""

    def configure_subprocess(self) -> AbstractContextManager[None]:
        """Around the start of an engine-core or worker process: the
        environment the child must start with."""
        return nullcontext()

    def before_distributed_init(self, vllm_config: "VllmConfig") -> None:
        """Worker, before NCCL init and the first allocation."""

    def after_distributed_init(self, vllm_config: "VllmConfig") -> None:
        """Worker, after distributed init."""

    def before_weight_load(self) -> None:
        """Right before the model loader allocates the weights."""

    def after_weight_load(self, model: "torch.nn.Module") -> None:
        """Right after the weight load."""

    def record_kv_budget(self, measured: int) -> int:
        """End of the KV cache sizing, on every rank, before the KV cache is
        allocated: returns the budget to use (SAVE records `measured`, LOAD
        returns SAVE's)."""
        return measured

    def capture_scope(self, kind: str) -> AbstractContextManager[None]:
        """Around the capture of one graph set (`"decoder"`)."""
        return nullcontext()

    def capture_one(
        self, desc: Any, forward: Callable[[], Any], pool: Any
    ) -> tuple[Any, Any] | None:
        """In place of `torch.cuda.graph` for one FULL graph, inside the
        capture pool. `forward()` runs the model and returns its output
        buffers. Returns `(graph, outputs)` (`graph` has `replay()`), or None
        to capture natively."""
        return None

    def capture_one_breakable(
        self,
        key: Any,
        capture_fn: Callable[..., tuple[Any, Any]],
        *,
        pool: Any,
        model: Any,
        input_addresses: list[int],
    ) -> tuple[Any, Any] | None:
        """In place of the capture of one breakable (PIECEWISE) graph entry,
        keyed by its `BatchDescriptor`. `capture_fn(graph_factory=...,
        eager_collectives=...)` runs vLLM's capture with the given segment
        graph class and returns `(capture, output)`; a backend may also return
        a restored `BreakableCUDAGraphCapture` without calling it. Returns
        `(capture, output)`, or None to capture natively."""
        return None


class _Inactive(CudaGraphPersistenceBackend):
    pass


class FoundryBackend(CudaGraphPersistenceBackend):
    """Forwards to `foundry.integration.vllm.api`. A refusal (`Unsupported`)
    makes Foundry and this backend inactive: vLLM starts natively."""

    def __init__(self, api: Any, vllm_config: "VllmConfig"):
        self._api = api
        self._vllm_config = vllm_config
        self.active = True
        # Foundry activated in this process: its distributed-init agreement
        # must run on this rank even after a refusal of this rank's own.
        self._joined = False
        version = tuple(getattr(api, "INTEGRATION_API_VERSION", (0, 0)))
        self._breakable = version >= FOUNDRY_BREAKABLE_API_VERSION

    def _refused(self, e: Any) -> None:
        self._api.deactivate(step=e.step, reason=e.reason, quiet=e.quiet)
        self.active = False

    def activate(self, vllm_config: "VllmConfig") -> None:
        cc = vllm_config.compilation_config
        try:
            self.active = self._api.activate(
                mode=cc.cuda_graph_persistence,
                config_path=cc.cuda_graph_persistence_config,
            )
        except self._api.Unsupported as e:
            self._refused(e)
        self._joined = self.active

    def configure_subprocess(self) -> AbstractContextManager[None]:
        return self._api.configure_subprocess() if self.active else nullcontext()

    def before_distributed_init(self, vllm_config: "VllmConfig") -> None:
        if self.active:
            try:
                self._api.before_distributed_init(vllm_config)
            except self._api.Unsupported as e:
                self._refused(e)

    def after_distributed_init(self, vllm_config: "VllmConfig") -> None:
        # Every rank joins, also one that refused in before_distributed_init:
        # the ranks agree there and fall back together.
        if self._joined:
            self._api.after_distributed_init()
            self.active = self.active and bool(self._api.is_active())

    def before_weight_load(self) -> None:
        if self.active:
            self._api.before_load_model()

    def after_weight_load(self, model: "torch.nn.Module") -> None:
        if self.active:
            self._api.after_load_model(model)

    def record_kv_budget(self, measured: int) -> int:
        if not self.active:
            return measured
        return self._api.record_kv_budget(measured)

    @contextmanager
    def capture_scope(self, kind: str):
        if not self.active:
            yield
            return
        import torch

        with self._api.capture_scope(
            kind,
            vllm_config=self._vllm_config,
            device=torch.device("cuda", torch.accelerator.current_device_index()),
        ):
            yield
        self._api.log_init_summary()

    def capture_one(
        self, desc: Any, forward: Callable[[], Any], pool: Any
    ) -> tuple[Any, Any] | None:
        if not self.active:
            return None
        return self._api.capture_one(desc, forward, pool=pool)

    def capture_one_breakable(
        self,
        key: Any,
        capture_fn: Callable[..., tuple[Any, Any]],
        *,
        pool: Any,
        model: Any,
        input_addresses: list[int],
    ) -> tuple[Any, Any] | None:
        if not (self.active and self._breakable):
            return None
        return self._api.capture_one_breakable(
            key, capture_fn, pool=pool, model=model, input_addresses=input_addresses
        )


_backend: CudaGraphPersistenceBackend = _Inactive()
# (mode, config path) the backend was set up for.
_backend_key: tuple[str | None, str | None] = (None, None)


def get_cuda_graph_persistence() -> CudaGraphPersistenceBackend:
    """This process's backend (inactive unless the flag set one up)."""
    return _backend


def init_cuda_graph_persistence(
    vllm_config: "VllmConfig",
) -> CudaGraphPersistenceBackend:
    """Set up this process's backend from `--cuda-graph-persistence` (again
    only if the flag changed). Imports Foundry only when the flag is set."""
    global _backend, _backend_key
    cc = vllm_config.compilation_config
    key = (cc.cuda_graph_persistence, cc.cuda_graph_persistence_config)
    if key == _backend_key:
        return _backend
    _backend, _backend_key = _Inactive(), key
    if key[0] is None:
        return _backend
    try:
        api = importlib.import_module(FOUNDRY_API)
    except ImportError as e:
        logger.warning("%s (%s); capturing CUDA graphs natively.", INSTALL_HINT, e)
        return _backend
    version = tuple(getattr(api, "INTEGRATION_API_VERSION", (0, 0)))
    if version[0] != FOUNDRY_API_VERSION[0] or version < FOUNDRY_API_VERSION:
        logger.warning(
            "Foundry integration API %s is incompatible with this vLLM "
            "(needs %d.x, >= %d.%d); capturing CUDA graphs natively. %s",
            ".".join(map(str, version)),
            FOUNDRY_API_VERSION[0],
            *FOUNDRY_API_VERSION,
            INSTALL_HINT,
        )
        return _backend
    backend = FoundryBackend(api, vllm_config)
    backend.activate(vllm_config)
    if backend.active:
        _backend = backend
        logger.info("CUDA graph persistence: %s through Foundry.", key[0])
    return _backend
