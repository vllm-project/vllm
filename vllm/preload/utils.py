# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers shared by the weight cache daemon, the IPC loader and the engine.

These live outside `protocol` so callers that only need to know whether a
draft is cached, or how a daemon group is named, do not have to import the
wire format.
"""

import gc
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakKeyDictionary

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.config import SpeculativeConfig, VllmConfig, replace, set_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsEagleBase
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.preload.daemon import WeightCacheDaemon
    from vllm.preload.ipc_backends.base import StorageRecord, TensorKind
    from vllm.preload.protocol import WeightCacheKey
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


@dataclass(slots=True)
class ExternalWeightCharges:
    """Track a worker's external weight charges and those freed by disk fallback."""

    fallback_bytes: int = field(default=0, init=False)
    _charges: dict[str, int] = field(default_factory=dict, init=False)

    @property
    def current_bytes(self) -> int:
        """External bytes held right now: charges minus fallback removals."""
        return sum(self._charges.values())

    @contextmanager
    def track(self) -> Generator[None, None, None]:
        token = _active_external_weight_charges.set(self)
        try:
            yield
        finally:
            _active_external_weight_charges.reset(token)


_active_external_weight_charges: ContextVar[ExternalWeightCharges | None] = ContextVar(
    "active_external_weight_charges", default=None
)


def record_external_weight_charge(socket_path: str, memory_bytes: int) -> None:
    if accounting := _active_external_weight_charges.get():
        accounting._charges[socket_path] = memory_bytes


def record_external_weight_fallback(socket_path: str) -> None:
    if accounting := _active_external_weight_charges.get():
        accounting.fallback_bytes += accounting._charges.pop(socket_path, 0)


DaemonRole = Literal["target", "draft"]
"""Which daemon group serves a model: the target or the speculative draft."""


# Python-side flags that weight loading sets on EAGLE-style drafts; the engine
# never runs load_weights for cached models, so the daemon ships them.
EXPORTED_MODEL_ATTRS = tuple(SupportsEagleBase.__annotations__)


def export_model_attrs(model: Any) -> dict[str, bool]:
    return {
        name: bool(getattr(model, name))
        for name in EXPORTED_MODEL_ATTRS
        if hasattr(model, name)
    }


def is_draft_model_cacheable(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether the daemon serves the speculative draft as a separate role:
    EAGLE-style drafts only. Other drafts keep loading from disk in the engine."""
    return (
        speculative_config is not None
        and speculative_config.draft_model_config is not None
        and isinstance(speculative_config.speculator_config, EagleSpeculatorConfig)
    )


def format_daemon_role(is_draft: bool) -> DaemonRole:
    """Name of a daemon group: the target model or the draft."""
    return "draft" if is_draft else "target"


def format_socket_role_suffix(is_draft: bool) -> str:
    """Socket-name suffix keeping the draft group distinct from the target."""
    return "_draft" if is_draft else ""


def get_engine_dp_placement(vllm_config: VllmConfig, dp_rank: int) -> tuple[int, int]:
    """`(dp_size, dp_rank)` as the engine fingerprints this DP rank.

    The engine runs the DP ranks of a non-MoE target as independent DP=1
    replicas, so their workers all report `(1, 0)`.
    """
    if vllm_config.model_config.is_moe:
        return vllm_config.parallel_config.data_parallel_size, dp_rank
    return 1, 0


def build_weight_cache_key(
    vllm_config: VllmConfig,
    model_config: "ModelConfig",
    *,
    is_draft: bool = False,
) -> "WeightCacheKey":
    """Fingerprint this rank's shard exactly as `WeightCacheDaemon` does.

    Shared with the daemon so the peer loader requests the shard its own
    daemon fingerprinted: TP/PP ranks come from the rank the daemon (or
    engine worker) stamped on `parallel_config.rank`, and the DP placement
    follows the engine's per-worker view. Draft models always use a single
    pipeline stage.
    """
    from vllm.preload.protocol import WeightCacheKey

    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    rank = parallel_config.rank
    dp_size, dp_rank = get_engine_dp_placement(
        vllm_config, parallel_config.data_parallel_rank
    )
    engram_config = vllm_config.engram_config
    return WeightCacheKey.from_model_config(
        model_config,
        cache_config=vllm_config.cache_config,
        tp_size=tp_size,
        tp_rank=rank % tp_size,
        pp_size=1 if is_draft else parallel_config.pipeline_parallel_size,
        pp_rank=0 if is_draft else rank // tp_size,
        dp_size=dp_size,
        dp_rank=dp_rank,
        is_draft=is_draft,
        enable_expert_parallel=parallel_config.enable_expert_parallel,
        expert_placement_strategy=parallel_config.expert_placement_strategy,
        kernel_config=vllm_config.kernel_config,
        engram_cpu_offload=bool(engram_config and engram_config.cpu_offload),
        engram_dp_shared_memory=bool(engram_config and engram_config.dp_shared_memory),
        engram_embedding_across_dp=bool(
            engram_config and engram_config.embedding_across_dp
        ),
        indexer_kv_dtype=vllm_config.attention_config.indexer_kv_dtype,
    )


def build_warmup_runner(
    vllm_config: VllmConfig,
    local_rank: int,
    *,
    is_draft: bool,
    model_config: "ModelConfig",
) -> "GPUModelRunner":
    """Create a model runner for the daemon's warmup dummy runs."""
    if is_draft:
        vllm_config = replace(
            vllm_config, model_config=model_config, speculative_config=None
        )
    device = torch.device(current_platform.device_type, local_rank)
    with set_current_vllm_config(vllm_config):
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        return GPUModelRunner(vllm_config, device)


@contextmanager
def warmup_runner(
    daemon: "WeightCacheDaemon",
) -> Generator["GPUModelRunner", None, None]:
    """A model runner over the daemon's weights for warmup dummy runs."""
    vllm_config = daemon.vllm_config
    try:
        current_platform.update_block_size_for_backend(vllm_config)
        runner = build_warmup_runner(
            vllm_config,
            daemon.device_index,
            is_draft=daemon.is_draft,
            model_config=daemon.model_config,
        )
        assert daemon.model is not None, "warmup ran before load_model"
        runner.load_model(model=daemon.model)
        yield runner
    finally:
        # Free the runner and activations; the daemon's weights are untouched.
        gc.collect()
        torch.accelerator.empty_cache()


def collect_tensors(
    model: torch.nn.Module,
) -> tuple[dict[str, torch.Tensor], dict[str, "TensorKind"], dict[str, str]]:
    """Collect a model's materialized tensors, preserving tied-parameter aliases.

    `named_parameters`/`named_buffers` are iterated with
    `remove_duplicate=False` so tied weights (e.g. `lm_head.weight` sharing
    storage with `embed_tokens.weight`) are not silently dropped. Each unique
    tensor is kept once; every additional name that refers to the same tensor
    object is recorded in the returned alias map so the client can
    re-establish the shared identity instead of allocating uninitialized
    memory for it. Tensors on `meta` are skipped.

    Returns:
        A `(tensors, kinds, aliases)` triple: `tensors` maps a canonical
        name to its tensor, `kinds` maps it to `"param"`,
        `"deferrable_param"`, or `"buffer"`, and `aliases` maps each
        duplicate name to its canonical name.

    """
    tensors: dict[str, torch.Tensor] = {}
    kinds: dict[str, TensorKind] = {}
    aliases: dict[str, str] = {}
    canonical_by_id: dict[int, str] = {}

    def _add(name: str, tensor: torch.Tensor, kind: "TensorKind") -> None:
        if tensor.device.type == "meta":
            return
        canonical = canonical_by_id.get(id(tensor))
        if canonical is not None:
            aliases[name] = canonical
            return
        canonical_by_id[id(tensor)] = name
        tensors[name] = tensor
        kinds[name] = kind

    deferrable = _deferrable_params(model)
    for name, param in model.named_parameters(remove_duplicate=False):
        _add(name, param, "deferrable_param" if id(param) in deferrable else "param")
    # named_buffers includes non-persistent buffers (e.g. rotary embedding
    # caches) that state_dict would miss.
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if name in tensors or name in aliases:
            continue
        _add(name, buffer, "buffer")
    return tensors, kinds, aliases


_StorageKey = tuple[torch.device, int]

# Pure allocating ops that read only tensor metadata, not storage bytes
# (explicit `.default` overloads so mutating `.out` variants are still tracked).
_METADATA_OPS = frozenset(
    {
        torch.ops.aten.empty_like.default,
        torch.ops.aten.zeros_like.default,
        torch.ops.aten.ones_like.default,
        torch.ops.aten.full_like.default,
        torch.ops.aten.new_empty.default,
        torch.ops.aten.new_empty_strided.default,
        torch.ops.aten.new_zeros.default,
        torch.ops.aten.new_ones.default,
        torch.ops.aten.new_full.default,
    }
)

_track_post_load_reads: ContextVar[bool] = ContextVar(
    "track_post_load_reads", default=False
)
_POST_LOAD_ACCESSED_PARAMS: WeakKeyDictionary[torch.nn.Module, set[int]] = (
    WeakKeyDictionary()
)


def _storage_key(tensor: torch.Tensor) -> _StorageKey | None:
    if tensor.is_meta:
        return None
    try:
        ptr = tensor.untyped_storage().data_ptr()
    except (NotImplementedError, RuntimeError):
        return None
    return None if ptr == 0 else (tensor.device, ptr)


class _StorageAccessMode(TorchDispatchMode):
    """Invoke `on_access` when a non-view, non-metadata op touches a watched storage."""

    def __init__(
        self,
        watched: set[_StorageKey],
        on_access: Callable[[_StorageKey, Any], None],
    ) -> None:
        super().__init__()
        self._watched = watched
        self._on_access = on_access

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            self._watched
            and not getattr(func, "is_view", False)
            and func not in _METADATA_OPS
        ):
            for leaf in pytree.arg_tree_leaves(*args, **kwargs):
                if isinstance(leaf, torch.Tensor):
                    key = _storage_key(leaf)
                    if key is not None and key in self._watched:
                        self._on_access(key, func)
                        if not self._watched:
                            break
        return func(*args, **kwargs)


@contextmanager
def track_post_load_param_access() -> Generator[None, None, None]:
    """Enable post-load parameter access tracking for model-share exporters."""
    token = _track_post_load_reads.set(True)
    try:
        yield
    finally:
        _track_post_load_reads.reset(token)


@contextmanager
def record_post_load_param_access(
    model: torch.nn.Module,
) -> Generator[None, None, None]:
    """Record parameters read, written, or replaced during `finalize_model_weights`."""
    _POST_LOAD_ACCESSED_PARAMS.pop(model, None)
    if not _track_post_load_reads.get():
        yield
        return

    initial_slots: dict[tuple[int, str], _StorageKey | None] = {}
    watched: set[_StorageKey] = set()
    for module in model.modules():
        mod_id = id(module)
        for name, param in module._parameters.items():
            if param is None:
                continue
            key = _storage_key(param)
            initial_slots[(mod_id, name)] = key
            if key is not None:
                watched.add(key)

    accessed_storages: set[_StorageKey] = set()

    def _mark(key: _StorageKey, _packet: Any) -> None:
        accessed_storages.add(key)
        watched.discard(key)

    with _StorageAccessMode(watched, _mark):
        yield

    accessed_param_ids: set[int] = set()
    for module in model.modules():
        mod_id = id(module)
        for name, param in module._parameters.items():
            if param is None:
                continue
            slot = (mod_id, name)
            cur_key = _storage_key(param)
            if slot not in initial_slots:
                accessed_param_ids.add(id(param))
            else:
                init_key = initial_slots[slot]
                if init_key != cur_key or (
                    init_key is not None and init_key in accessed_storages
                ):
                    accessed_param_ids.add(id(param))
    _POST_LOAD_ACCESSED_PARAMS[model] = accessed_param_ids


def deferred_storage_keys(
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
    async_indices: Iterable[int],
) -> set[_StorageKey]:
    """Storage keys of tensors backed by asynchronously filled storages."""
    async_set = set(async_indices)
    keys: set[_StorageKey] = set()
    for name, tensor in tensors.items():
        if manifest["tensors"][name]["storage"] in async_set:
            key = _storage_key(tensor)
            if key is not None:
                keys.add(key)
    return keys


@contextmanager
def guard_deferred_weight_access(
    deferred_storages: Iterable[_StorageKey],
    drain: Callable[[], None],
) -> Generator[None, None, None]:
    """Drain an in-flight async copy if a post-load op touches a deferred storage."""
    watched = set(deferred_storages)
    if not watched:
        yield
        return

    def _on_access(_key: _StorageKey, packet: Any) -> None:
        logger.warning(
            "Post-load hook accessed a deferred weight via %s; draining "
            "async model load synchronously.",
            packet,
        )
        watched.clear()
        drain()

    with _StorageAccessMode(watched, _on_access):
        yield


def _deferrable_params(model: torch.nn.Module) -> set[int]:
    """Object ids of parameters safe to fill asynchronously after model init."""
    from vllm.model_executor.layers.attention import is_deferred_attention_layer
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    eligible: set[int] = set()
    excluded: set[int] = set()
    accessed = _POST_LOAD_ACCESSED_PARAMS.get(model)
    if accessed is not None:
        excluded.update(accessed)
    for module in model.modules():
        if is_deferred_attention_layer(module) or (
            accessed is None
            and not isinstance(module, QuantizeMethodBase)
            and callable(getattr(module, "process_weights_after_loading", None))
        ):
            excluded.update(id(param) for param in module.parameters())
        if isinstance(getattr(module, "quant_method", None), QuantizeMethodBase):
            eligible.update(
                id(param)
                for param in module.parameters(recurse=False)
                if getattr(param, "dummy_weight_value", None) is None
            )
    return eligible - excluded


def exported_weight_bytes(storages: Iterable["StorageRecord"] | None) -> int:
    """Allocation bytes of unique non-CPU storages mapped from cached state.

    This is the memory the engine would otherwise allocate for the weights
    itself. `memory_allocated()` also counts daemon-only state the engine
    never maps (communication buffers, warmup workspaces, tensors outside
    parameters/buffers that the engine rebuilds itself), so reporting it
    would shrink the engine's KV cache below that of a disk load.
    """
    if storages is None:
        return 0
    allocations = {
        (record.storage.device, record.storage.data_ptr()): record.storage
        for record in storages
        if record.storage.device.type != "cpu"
    }
    return sum(storage.nbytes() for storage in allocations.values())
