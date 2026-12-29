# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tempfile
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch
from transformers import PreTrainedConfig

from vllm import SamplingParams
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed import parallel_state
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    LookupResult,
    StoreLoadBackend,
    StoreLoadJob,
    SupportsStorePlanner,
)
from vllm.distributed.kv_transfer.kv_connector.store.loads import StoreLoadPlanner
from vllm.distributed.kv_transfer.kv_connector.utils import (
    ForwardAnchoredSends,
    contiguous_byte_ranges,
    pair_shards,
    serialize_layer_meta_tensors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (  # noqa
    ExampleConnector,
)
from vllm.model_executor.layers.mamba import mamba_utils
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.linear.base import LinearAttention
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheMemory,
    KVCacheSpec,
    KVCacheStage,
    KVCacheViews,
    MambaSpec,
    ManagerConfig,
    MultiComponentSpec,
    group_kernel_blocks,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.utils import allocate_kv_cache

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.kv_store import (
        MooncakeKVStore,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _RemoteStage,
    )
    from vllm.forward_context import ForwardContext

EOS_TOKEN_ID = 50256


def create_mock_connector() -> Mock:
    connector = Mock()
    connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    connector.get_loaded_kv_cache_group_ids_for_prefix.side_effect = (
        lambda request, end_token: connector.get_loaded_kv_cache_group_ids(request)
    )
    connector.get_external_cache_hit_sources.side_effect = lambda request, num_tokens: (
        {CacheHitSource.EXTERNAL_UNSPECIFIED: num_tokens} if num_tokens else {}
    )
    return connector


def maybe_update_block_size(block_size: int) -> int:
    return 64 if current_platform.is_xpu() else block_size


def assert_scheduler_empty(scheduler: Scheduler):
    """Confirm the scheduler is "empty" - i.e. no leaks."""
    # Scheduler Metadata.
    assert len(scheduler.requests) == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.kv_holding_waiting) == 0
    assert len(scheduler.async_kv_waiting) == 0
    assert not scheduler.deferred_waiting
    assert len(scheduler.running) == 0
    assert len(scheduler.finished_req_ids) == 0
    assert len(scheduler.finished_recving_kv_req_ids) == 0
    assert len(scheduler._inflight_prefills) == 0
    assert not scheduler._parked_reservations
    assert not scheduler._kv_fetch_stages
    assert not any(scheduler._kv_fetch_counts.values())
    assert not scheduler._aborted_kv_loads

    # EncoderCacheManager.
    assert len(scheduler.encoder_cache_manager.freed) == 0
    assert len(scheduler.encoder_cache_manager.cached) == 0

    assert_kv_cache_empty(scheduler.kv_cache_manager)


def occupy_free_blocks(manager: KVCacheManager, count: int | None = None) -> list[int]:
    """Simulate memory pressure by pinning free blocks in eviction order."""
    if count is None:
        count = manager.get_num_free_blocks()
    ids = [block.block_id for block in manager.iter_free_block_hashes(count)]
    assert len(ids) == count
    manager.touch_block_ids(ids)
    manager.evict_blocks(set(ids))
    return ids


def assert_kv_cache_empty(manager: KVCacheManager) -> None:
    """All usable blocks must be free and unpinned after teardown."""
    assert manager.get_num_free_blocks() == manager.kv_cache_config.num_blocks - 1
    for bid in range(manager.kv_cache_config.num_blocks):
        assert manager.get_block_ref_count(bid) == 0


def allocate_kv_caches(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
    device: str | None = None,
) -> tuple[KVCacheConfig, KVCacheViews]:
    """Place `kv_cache_groups` as the engine core does and allocate them as a
    worker does, with the resolved layout of `vllm_config`."""
    kv_cache_config = get_kv_cache_config_from_groups(
        vllm_config, kv_cache_groups, num_blocks
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device(device or current_platform.device_type),
        vllm_config.cache_config.get_resolved_kv_cache_layout(),
    )
    return kv_cache_config, kv_caches


def kv_cache_views(
    kv_cache_config: KVCacheConfig,
    caches: dict[str, torch.Tensor],
    kernel_block_sizes: tuple[int, ...] | None = None,
) -> KVCacheViews:
    """Wrap per-layer views the way `allocate_kv_cache` does.

    For connectors that read only the views: the memory description is empty,
    and an unset kernel block size means the group is not split.
    """
    sizes = kernel_block_sizes or tuple(
        group.block_size for group in kv_cache_config.kv_cache_groups
    )
    return KVCacheViews(caches, KVCacheMemory((), (), (), {}), tuple(sizes))


def create_vllm_config(
    model: str = "facebook/opt-125m",
    revision: str | None = None,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 64,
    block_size: int = 16,
    max_model_len: int = 10000,
    enable_chunked_prefill: bool = True,
    enable_permute_local_kv: bool = False,
    kv_connector_extra_config: dict[str, Any] | None = None,
    dtype: str = "float16",
    cache_dtype: str = "auto",
    hf_overrides: dict[str, Any] | None = None,
    attention_backend: str | None = None,
    kv_load_failure_policy: Literal["recompute", "fail"] = "fail",
    kv_connector: str = "NixlConnector",
    kv_connector_module_path: str | None = None,
    kv_role: str = "kv_consumer",
    disable_hybrid_kv_cache_manager: bool | None = None,
    num_speculative_tokens: int | None = None,
) -> VllmConfig:
    """Initialize VllmConfig For Testing."""
    model_config = ModelConfig(
        model=model,
        revision=revision,
        dtype=dtype,
        seed=42,
        hf_overrides=hf_overrides or {},
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=enable_chunked_prefill,
        is_encoder_decoder=model_config.is_encoder_decoder,
        disable_hybrid_kv_cache_manager=disable_hybrid_kv_cache_manager,
    )
    # Cache config, optionally force APC
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype=cache_dtype,
        enable_prefix_caching=True,
    )
    # Connectors are constructed after layout resolution; mirror that here.
    cache_config.kv_cache_layout = "LBNHC"
    kv_transfer_config = KVTransferConfig(
        kv_connector=kv_connector,
        kv_connector_module_path=kv_connector_module_path,
        kv_role=kv_role,
        enable_permute_local_kv=enable_permute_local_kv,
        kv_connector_extra_config=kv_connector_extra_config or {},
        kv_load_failure_policy=kv_load_failure_policy,
    )
    attention_config = AttentionConfig(backend=attention_backend)
    speculative_config = (
        SpeculativeConfig(model="ngram", num_speculative_tokens=num_speculative_tokens)
        if num_speculative_tokens is not None
        else None
    )
    return VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=kv_transfer_config,
        device_config=DeviceConfig("cpu"),
        attention_config=attention_config,
        speculative_config=speculative_config,
    )


def set_mtp_config(config: VllmConfig, num_lookahead: int = 1) -> None:
    """Configure test MTP without loading a separate draft model."""
    assert config.model_config is not None
    config.model_config.hf_config.n_predict = num_lookahead
    spec = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=num_lookahead,
    )
    spec.method = "mtp"
    spec.draft_model_config = config.model_config
    config.speculative_config = spec
    config.num_hash_lookahead_tokens = config._resolve_num_hash_lookahead_tokens()


def make_kv_cache_group(
    layer_names: list[str],
    layer: KVCacheSpec | KVCacheLayerConfig,
    manager_cls: type[SingleTypeKVCacheManager] | None = None,
    manager_config: ManagerConfig | None = None,
    **kwargs,
) -> KVCacheGroup:
    """Group of layers sharing one spec (or layer config). Defaults to full
    attention, or Mamba for a `MambaSpec`."""
    if isinstance(layer, KVCacheLayerConfig):
        assert manager_cls is None and manager_config is None
        return KVCacheGroup.from_layers(dict.fromkeys(layer_names, layer), **kwargs)
    if manager_cls is None:
        manager_cls = (
            MambaManager if isinstance(layer, MambaSpec) else FullAttentionManager
        )
    if manager_config is None:
        manager_config = manager_cls.config()
    cfg = KVCacheLayerConfig(manager_config, layer)
    return KVCacheGroup.from_layers({name: cfg for name in layer_names}, **kwargs)


def make_kv_cache_group_from_specs(
    specs: dict[str, KVCacheSpec],
    manager_cls: type[SingleTypeKVCacheManager] | None = None,
    manager_config: ManagerConfig | None = None,
    **kwargs,
) -> KVCacheGroup:
    first = next(iter(specs.values()))
    if manager_cls is None:
        manager_cls = (
            MambaManager if isinstance(first, MambaSpec) else FullAttentionManager
        )
    if manager_config is None:
        manager_config = manager_cls.config()
    layers = {
        name: KVCacheLayerConfig(manager_config, spec) for name, spec in specs.items()
    }
    return KVCacheGroup.from_layers(layers, **kwargs)


def KVCacheGroupSpec(layer_names, spec, **kwargs):
    """Compat for pre-#61452 tests."""
    if isinstance(spec, dict):
        return make_kv_cache_group_from_specs(spec, **kwargs)
    return make_kv_cache_group(list(layer_names), spec, **kwargs)


def as_single_stage(kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    """`kv_cache_config` as the only pipeline stage of its model, unless it has
    stages. A block takes the bytes its device tensors place per block, or
    its groups' pages when it places none."""
    if kv_cache_config.pipeline_stages:
        return kv_cache_config
    groups = kv_cache_config.kv_cache_groups
    tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    kv_cache_config.global_kv_cache_groups = tuple(groups)
    kv_cache_config.pipeline_stages = (
        KVCacheStage(
            bytes_per_block=tensors[0].size // kv_cache_config.num_blocks
            if tensors and kv_cache_config.num_blocks
            else sum(group.page_size_bytes for group in groups),
            layers=frozenset(name for g in groups for name in g.layer_names),
        ),
    )
    return kv_cache_config


def as_pipeline_stage(
    kv_cache_config: KVCacheConfig,
    global_groups: Sequence[KVCacheGroup],
    stage_layers: Sequence[Collection[str]],
) -> KVCacheConfig:
    """`kv_cache_config`, the config of a pipeline stage's workers, as a stage
    of the model whose groups are `global_groups` and whose stages hold
    `stage_layers`. A block takes the bytes of its groups' pages."""
    kv_cache_config.global_kv_cache_groups = tuple(global_groups)
    kv_cache_config.pipeline_stages = tuple(
        KVCacheStage(
            bytes_per_block=sum(
                group.page_size_bytes for group in kv_cache_config.stage_groups(layers)
            ),
            layers=frozenset(layers),
        )
        for layers in stage_layers
    )
    return kv_cache_config


def make_stage_configs(config: KVCacheConfig) -> list[KVCacheConfig]:
    """Project a tensor-free scheduler fixture onto each pipeline stage."""
    return [
        replace(config, kv_cache_groups=config.stage_groups(stage.layers))
        for stage in config.pipeline_stages
    ]


def create_scheduler(
    vllm_config: VllmConfig,
    num_blocks: int = 10000,
    kv_cache_config: KVCacheConfig | None = None,
    hash_block_size: int | None = None,
    scheduler_block_size: int | None = None,
) -> Scheduler | AsyncScheduler:
    """Initialize Scheduler For Testing.

    `scheduler_block_size` defaults to `cache_config.block_size`; pass the LCM
    of the group block sizes when they differ, as the engine does.
    """
    block_size = vllm_config.cache_config.block_size
    if kv_cache_config is None:
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,  # A large number of blocks to hold all requests
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
    vllm_config.cache_config.num_gpu_blocks = num_blocks

    scheduler_cls = (
        AsyncScheduler if vllm_config.scheduler_config.async_scheduling else Scheduler
    )
    return scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=as_single_stage(kv_cache_config),
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=scheduler_block_size or block_size,
        hash_block_size=hash_block_size,
    )


_request_count = count(1)
_none_hash_initialized = False


def create_request(
    request_id: int | None = None,
    num_tokens: int = 10,
    common_prefix_len=0,
    max_tokens: int = 16,
    do_remote_decode: bool = False,
    do_remote_prefill: bool = False,
    num_remote_blocks: int = 3,
    block_size: int = 16,
    hash_fn: Callable = sha256,
) -> Request:
    """Make dummy request for testing."""
    assert num_tokens >= common_prefix_len >= 0

    if request_id is None:
        request_id = next(_request_count)

    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(hash_fn)
        _none_hash_initialized = True

    kv_transfer_params: dict[str, Any] | None = None

    if do_remote_decode:
        assert not do_remote_prefill
        kv_transfer_params = dict(do_remote_prefill=False, do_remote_decode=True)
    elif do_remote_prefill:
        kv_transfer_params = dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_engine_id="my-engine-id",
            remote_request_id=f"prefill-{request_id}",
            remote_block_ids=list(range(num_remote_blocks)),
            remote_host="my-host",
            remote_port=1234,
            tp_size=1,
        )

    max_tokens = 1 if do_remote_decode else max_tokens
    sampling_params = SamplingParams(max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)

    common_prefix = [1] * common_prefix_len if common_prefix_len > 0 else []
    suffix = [i * request_id for i in range(num_tokens - common_prefix_len)]
    prompt_token_ids = common_prefix + suffix

    req = Request(
        request_id=f"id-{request_id}",
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, hash_fn),
    )
    req.kv_transfer_params = kv_transfer_params
    return req


def create_model_runner_output(
    reqs: list[Request],
    finished_sending: set[str] | None = None,
    finished_recving: set[str] | None = None,
    invalid_block_ids: set[int] | None = None,
    use_eos: bool = False,
    token_id: int = 0,
    kv_connector_worker_meta: KVConnectorWorkerMetadata | None = None,
    failed_recving: set[str] | None = None,
    failed_sync_recving: set[str] | None = None,
) -> ModelRunnerOutput:
    """Make dummy model runner output for testing."""
    # Make request data.
    req_ids = [req.request_id for req in reqs]

    # Make sampled tokens.
    sampled_token = EOS_TOKEN_ID if use_eos else token_id
    sampled_token_ids = [[sampled_token] for _ in req_ids]

    kv_connector_output = (
        None
        if (
            finished_sending is None
            and finished_recving is None
            and invalid_block_ids is None
            and kv_connector_worker_meta is None
            and failed_recving is None
            and failed_sync_recving is None
        )
        else KVConnectorOutput(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            invalid_block_ids=invalid_block_ids or set(),
            kv_connector_worker_meta=kv_connector_worker_meta,
            failed_recving=failed_recving or set(),
            failed_sync_recving=failed_sync_recving or set(),
        )
    )

    # Make output data structure.
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        kv_connector_output=kv_connector_output,
    )


class RegistersKVCacheTestConnector(ExampleConnector):
    """External connector that registers the device KV cache for RDMA."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        return KVCacheAccess.REGISTERS


class ExportsKVCacheTestConnector(ExampleConnector):
    """External connector that exports the device KV cache to another process."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        return KVCacheAccess.EXPORTS_FD


@dataclass
class DeferredReadMetadata(KVConnectorMetadata):
    snapshot_blocks: list[int]
    reads_to_finish: list[int]
    checks_page_zeroing: bool


class DeferredReadConnector(KVConnectorBase_V1, SupportsHMA):
    """Test storage that reads released KV only when its blocks are reused."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        assert kv_cache_config.needs_kv_cache_zeroing
        self.group_id, group = next(
            (i, group)
            for i, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.manager_cls is FullAttentionManager
        )
        self.layer_name = group.layer_names[0]
        self.result_path = Path(
            self._kv_transfer_config.kv_connector_extra_config["result_path"]
        )
        self.snapshots: dict[int, torch.Tensor] = {}
        self.pending_reads: set[int] = set()

    def register_kv_caches(self, kv_caches):
        self.cache = group_kernel_blocks(
            kv_caches[self.layer_name], self._kv_cache_config.num_blocks
        )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def request_finished_all_groups(self, request, block_ids):
        self.pending_reads.update(block_ids[self.group_id])
        return False, None

    def build_connector_meta(self, scheduler_output):
        new_requests = scheduler_output.scheduled_new_reqs
        # Any cache group can be the next owner of a released physical block.
        reused = self.pending_reads.intersection(
            block_id
            for request in new_requests
            for group_blocks in request.block_ids
            for block_id in group_blocks
        )
        self.pending_reads.difference_update(reused)
        return DeferredReadMetadata(
            snapshot_blocks=[
                block_id
                for request in new_requests
                for block_id in request.block_ids[self.group_id]
            ],
            reads_to_finish=sorted(reused),
            checks_page_zeroing=not reused.isdisjoint(
                scheduler_output.new_block_ids_to_zero or ()
            ),
        )

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, DeferredReadMetadata)
        with gpu_sync_allowed():
            for block_id in metadata.snapshot_blocks:
                # The reference is an oracle, not the deferred read's source.
                self.snapshots[block_id] = (
                    self.cache[block_id].contiguous().view(torch.uint8).cpu().clone()
                )

    def handle_preemptions(self, kv_connector_metadata):
        assert isinstance(kv_connector_metadata, DeferredReadMetadata)
        with gpu_sync_allowed():
            for block_id in kv_connector_metadata.reads_to_finish:
                expected = self.snapshots.pop(block_id)
                actual = self.cache[block_id].contiguous().view(torch.uint8).cpu()
                assert expected.any(), "the reference must contain computed KV"
                assert torch.equal(actual, expected), "pending KV read corrupted"
        if kv_connector_metadata.checks_page_zeroing:
            self.result_path.touch()


class TestExampleConnector(ExampleConnector):
    __test__ = False

    def __init__(
        self,
        config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        assert config.kv_transfer_config is not None
        self.name = config.kv_transfer_config.kv_connector_extra_config["name"]
        self._connector = ExampleConnector(config, role, kv_cache_config)
        self.call_record: dict[str, int] = defaultdict(int)
        # Use a unique temp file per connector
        self._event_file = (
            tempfile.gettempdir()
            + f"/connector_{self.name}-{self.role.name}_events.log"
        )
        # Start with an empty file
        with open(self._event_file, "w") as _:
            pass

    def __getattribute__(self, name):
        if name in (
            "_connector",
            "call_record",
            "name",
            "_event_file",
            "__class__",
            "__dict__",
            "__getattribute__",
            "__init__",
        ):  # avoid recursion
            return object.__getattribute__(self, name)
        if not hasattr(self._connector, name):
            return object.__getattribute__(self, name)
        attr = getattr(self._connector, name)

        # Intercept calls to the connector interface and write an event
        # for each one to a file, which can be read back in the main test proc.
        if callable(attr):

            def wrapper(*args, **kwargs):
                self.call_record[name] += 1

                # Include args that we're interested in
                to_log = [name]
                for arg in args:
                    if isinstance(arg, int):
                        to_log.append(str(arg))
                    elif isinstance(arg, KVCacheBlocks):
                        to_log.append(
                            f"num_blocks={[len(b) for b in arg.get_block_ids()]}"
                        )

                # Log the event as a line to the file
                try:
                    with open(self._event_file, "a") as f:
                        f.write(" ".join(to_log) + "\n")
                except Exception as e:
                    print(f"[ERROR] Could not log event {name} for {self.name}: {e}")
                return attr(*args, **kwargs)

            return wrapper
        return attr


@dataclass(frozen=True)
class MockKVConfig:
    matched_tokens: int = 0
    is_async: bool = False
    num_defers_before_matching: int = 0
    supports_divergent_local_hybrid_hits: bool = False


class MockKVConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Scheduler tests check metadata.requests
        self.requests: list = []


class MockKVConnector(KVConnectorBase_V1):
    """Mock KV connector for scheduler tests, supporting both sync and async mode."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        extra_config = self._kv_transfer_config.kv_connector_extra_config
        self.config = MockKVConfig(
            matched_tokens=extra_config["matched_tokens"],
            is_async=extra_config["is_async"],
            num_defers_before_matching=extra_config.get(
                "num_defers_before_matching", 0
            ),
            supports_divergent_local_hybrid_hits=extra_config.get(
                "supports_divergent_local_hybrid_hits", False
            ),
        )
        self._defers_left: defaultdict[str, int] = defaultdict(
            lambda: self.config.num_defers_before_matching
        )

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return self.config.supports_divergent_local_hybrid_hits

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self._defers_left[request.request_id] > 0:
            self._defers_left[request.request_id] -= 1
            return (None, False)
        return (self.config.matched_tokens, self.config.is_async)

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        pass

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        metadata = MockKVConnectorMetadata()
        for req in scheduler_output.scheduled_new_reqs:
            metadata.requests.append({"req_id": req.req_id})
        return metadata

    def start_load_kv(
        self, forward_context: "ForwardContext", **kwargs: object
    ) -> None:
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


KVConnectorFactory.register_connector(
    "TestExampleConnector", __name__, TestExampleConnector.__name__
)

KVConnectorFactory.register_connector(
    "MockKVConnector", __name__, MockKVConnector.__name__
)


class MockStoreKVConnector(MockKVConnector, SupportsStorePlanner):
    """A MockKVConnector with a KV store side."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._store = HeldKeysStore()

    @property
    def store_load_backend(self) -> "HeldKeysStore":
        return self._store


KVConnectorFactory.register_connector(
    "MockStoreKVConnector", __name__, MockStoreKVConnector.__name__
)


class HeldKeysStore(StoreLoadBackend):
    """A KV store holding the keys of `held`, as (KV cache group id, end)."""

    def __init__(self, held: Iterable[tuple[int, int]] = ()):
        self.held = set(held)
        self.pending = False
        # Whether a prefetch starts a lookup.
        self.prefetches = False
        # Per successive reservation: the keys it finds evicted, or None while
        # it is still securing them.
        self.evictions: list[set[tuple[int, int]] | None] = []
        # The keys of the last lookup, as (group id, start, end).
        self.asked: list[tuple[int, int, int]] = []
        self._loads: list[StoreLoadJob] = []

    def prefetch(self, request_id, keys):
        if self.prefetches:
            keys()
        return self.prefetches

    def lookup(self, request_id, keys):
        self.asked = [(key.group_id, key.start, key.end) for key in keys]
        if self.pending:
            return None
        return [
            LookupResult.HIT
            if (key.group_id, key.end) in self.held
            else LookupResult.MISS
            for key in keys
        ]

    def prepare_load(self, request_id, keys):
        evicted = self.evictions.pop(0) if self.evictions else set()
        if evicted is None:
            return None
        self.held -= evicted
        return [(key.group_id, key.end) not in evicted for key in keys]

    def load(self, job):
        self._loads.append(job)

    def take_loads(self) -> list[StoreLoadJob]:
        loads, self._loads = self._loads, []
        return loads


def make_store_load_planner(
    store: StoreLoadBackend,
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig | None = None,
) -> StoreLoadPlanner:
    """A load planner over `store`."""
    if vllm_config is None:
        vllm_config = create_vllm_config(
            kv_connector="MooncakeStoreConnector", kv_role="kv_both"
        )
    return StoreLoadPlanner(store, kv_cache_config, vllm_config)


def plan_store_load(
    store: "HeldKeysStore | MooncakeKVStore",
    request: Request,
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig | None = None,
) -> tuple[int, StoreLoadJob | None]:
    """The hit core plans for `request` over `store` and the job it hands the
    store, with every group's blocks numbered from 1."""
    planner = make_store_load_planner(store, kv_cache_config, vllm_config)
    hit, _ = planner.get_num_new_matched_tokens(request, 0)
    assert hit is not None
    if not hit:
        return 0, None
    assert planner.update_state_after_alloc(
        request,
        KVCacheBlocks(
            tuple(
                [
                    KVCacheBlock(block_id)
                    for block_id in range(1, cdiv(hit, group.block_size) + 1)
                ]
                for group in kv_cache_config.kv_cache_groups
            )
        ),
        hit,
    )
    (job,) = store.take_loads()
    return hit, job


def make_kv_cache_config(
    block_size: int,
    swa_enabled: bool = False,
    mamba_enabled: bool = False,
    sw_size: int = 128,
    num_blocks: int = 100,
    enable_prefix_caching: bool = False,
) -> KVCacheConfig:
    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0", "layer2"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=4,
                head_size=16,
                dtype=torch.float16,
            ),
        )
    ]
    if swa_enabled:
        kv_cache_groups.append(
            make_kv_cache_group(
                ["layer1", "layer3"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=sw_size),
            )
        )
    if mamba_enabled:
        kv_cache_groups.append(
            make_kv_cache_group(
                ["mamba0", "mamba1"],
                MambaSpec(
                    block_size=block_size,
                    shapes=((16,), (16,)),
                    dtypes=(torch.float16,),
                ),
                MambaManager,
                MambaManager.config(enable_prefix_caching=enable_prefix_caching),
            )
        )
    return as_single_stage(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
        )
    )


def make_nixl_scheduler(
    has_mamba: bool = False,
    is_hma_required: bool = False,
    bounded_replay: bool = False,
    heartbeat: bool = False,
    kv_lease_duration: int = 30,
):
    """Create a NixlConnectorScheduler via __new__ (skipping __init__).

    Only sets the flags needed by the tests.  When *heartbeat=True* the
    scheduler-side heartbeat bookkeeping fields are also initialised.
    """
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.scheduler import (
        NixlConnectorScheduler,
    )

    sched = object.__new__(NixlConnectorScheduler)
    sched._has_mamba = has_mamba
    sched._bounded_replay = bounded_replay
    sched._mamba_checkpoint_backoff = False
    sched._kv_cache_manager = SimpleNamespace(
        get_state_checkpoint_tokens=lambda num_tokens: 0
    )
    sched._is_hma_required = is_hma_required
    sched.kv_cache_config = make_kv_cache_config(
        block_size=16,
        mamba_enabled=has_mamba,
    )
    sched.kv_cache_config.hash_block_size = 16
    sched.vllm_config = SimpleNamespace(
        num_prefill_lookahead_tokens=0,
        num_reprefillable_tokens=0,
        num_hash_lookahead_tokens=0,
        cache_config=CacheConfig(block_size=16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        kv_transfer_config=None,
    )

    if heartbeat:
        sched._heartbeat_by_engine = {}
        sched._heartbeat_req_engine = {}
        sched._last_heartbeat_time = 0.0
        sched._new_heartbeat_reqs = set()
        sched._kv_lease_duration = kv_lease_duration
        sched._heartbeat_interval = kv_lease_duration // 6
        # Fields touched by build_connector_meta / request_finished:
        sched._reqs_need_recv = {}
        sched._reqs_need_send = {}
        sched._reqs_in_batch = set()
        sched._reqs_not_processed = set()
        sched._reqs_need_save = {}
        sched.use_host_buffer = False
        sched.engine_id = "test-engine"
        sched.transfer_tp_size = 1
        sched.side_channel_host = "localhost"
        sched.side_channel_port = 5555
        sched.blocks_per_sw = []
        sched.is_bidirectional_kv_xfer_enabled = False
    return sched


def make_nixl_push_scheduler(
    *,
    decoder_kv_blocks_ttl: float = 30.0,
    push_registration_timeout: float | None = None,
    is_bidirectional_kv_xfer_enabled: bool = False,
    has_mamba: bool = False,
):
    """Create a NixlPushConnectorScheduler via __new__ (skipping __init__).

    The push scheduler can't reuse `make_nixl_scheduler` because it
    is a different class (`NixlPushConnectorScheduler` vs
    `NixlConnectorScheduler`) and carries push-specific state. Only the
    fields touched by the unit tests are populated.
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
        NixlPushConnectorScheduler,
    )

    sched = object.__new__(NixlPushConnectorScheduler)

    # Base scheduler fields (shared with pull / heartbeat path).
    sched._reqs_need_recv = {}
    sched._reqs_need_send = {}
    sched._reqs_in_batch = set()
    sched._reqs_not_processed = set()
    sched._reqs_need_save = {}
    sched._kv_lease_duration = 30
    sched.decoder_kv_blocks_ttl = decoder_kv_blocks_ttl
    sched.use_host_buffer = False
    sched.engine_id = "decode-engine"
    sched.transfer_tp_size = 1
    sched.side_channel_host = "127.0.0.1"
    sched.side_channel_port = 5600
    sched.is_bidirectional_kv_xfer_enabled = is_bidirectional_kv_xfer_enabled
    sched._has_mamba = has_mamba
    sched._bounded_replay = False
    sched._mamba_checkpoint_backoff = False
    sched._kv_cache_manager = SimpleNamespace(
        get_state_checkpoint_tokens=lambda num_tokens: 0
    )
    sched.kv_cache_config = make_kv_cache_config(
        block_size=16,
        mamba_enabled=has_mamba,
    )
    sched.kv_cache_config.hash_block_size = 16
    sched.far = ForwardAnchoredSends(sched.kv_cache_config, enabled=False)

    # vllm_config is consulted for parallel_config.tensor_parallel_size, and by
    # `_prefill_backoff` on both the P and D prefill paths.
    vllm_config = MagicMock()
    vllm_config.parallel_config.tensor_parallel_size = 1
    vllm_config.parallel_config.decode_context_parallel_size = 1
    vllm_config.parallel_config.max_dcp_size = 1
    vllm_config.cache_config = CacheConfig(block_size=16)
    vllm_config.num_prefill_lookahead_tokens = 0
    vllm_config.num_reprefillable_tokens = 0
    vllm_config.num_hash_lookahead_tokens = 0
    sched.vllm_config = vllm_config

    # Push-specific state.
    sched._push_pending_registrations = {}
    sched._push_registration_deadlines = {}
    sched._finished_request_blocks = {}
    sched._newly_finished_push_blocks = {}
    sched._push_registration_timeout = (
        push_registration_timeout
        if push_registration_timeout is not None
        else decoder_kv_blocks_ttl
    )

    # Heartbeat fields touched by base request_finished /
    # update_connector_output.
    sched._heartbeat_by_engine = {}
    sched._heartbeat_req_engine = {}
    sched._last_heartbeat_time = 0.0
    sched._new_heartbeat_reqs = set()
    sched.blocks_per_sw = []

    return sched


def make_nixl_pcp_producer(
    connector_cls: type[KVConnectorBase_V1],
    pcp_rank: int,
    pcp_size: int = 2,
    dcp_size: int = 1,
) -> Any:
    """Build a worker-role NIXL connector for one PCP rank of a kv_producer.

    The caller patches `base_worker.NixlWrapper`.
    """
    from unittest.mock import patch

    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

    block_size = maybe_update_block_size(16)
    vllm_config = create_vllm_config(kv_role="kv_producer", block_size=block_size)
    vllm_config.parallel_config.prefill_context_parallel_size = pcp_size
    vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    base_worker = "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker"
    with (
        patch(
            f"{base_worker}.get_current_attn_backends",
            return_value=[FlashAttentionBackend],
        ),
        patch(f"{base_worker}.get_pcp_group") as mock_get_pcp_group,
    ):
        mock_get_pcp_group.return_value.rank_in_group = pcp_rank
        return connector_cls(
            vllm_config,
            KVConnectorRole.WORKER,
            make_kv_cache_config(block_size=block_size),
        )


def make_moriio_writer(fake_worker: Any) -> Any:
    """Build a MoRIIOWriter with internals stubbed for unit tests.

    Bypasses `__init__` and wires only the write/finalize state the tests
    touch, including the deferred-task fields used by the routing suite.
    """
    import threading
    from queue import Queue

    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
        MoRIIOWriter,
    )

    writer = MoRIIOWriter.__new__(MoRIIOWriter)
    writer._worker_ref = lambda: fake_worker
    writer._write_task_q = Queue()
    writer._write_state_lock = threading.Lock()
    writer._scheduled_writes = defaultdict(int)
    writer._scheduled_layers = defaultdict(set)
    writer._sealed_writes = {}
    writer._unconnected = set()
    writer._transfer_states = {}
    writer._deferred_tasks = []
    writer._defer_timeout = 60.0
    # Tests execute write tasks directly, without starting a background thread.
    writer._write_worker_started = True
    return writer


def expand_strided_descs(strided_descs: np.ndarray) -> np.ndarray:
    """Expand Nx5 (addr, len, dev, stride, count) rows to one row per block.

    Mirrors how NIXL indexes a strided descriptor list, so desc ids computed
    by the connector can be resolved to (addr, len, dev) byte ranges.
    """
    strided_descs = np.asarray(strided_descs, dtype=np.uint64).reshape(-1, 5)
    counts = strided_descs[:, 4].astype(np.intp)
    starts = np.cumsum(strided_descs[:, 4]) - strided_descs[:, 4]
    out = np.repeat(strided_descs[:, :3], counts, axis=0)
    offsets = np.arange(len(out), dtype=np.uint64) - np.repeat(starts, counts)
    out[:, 0] += offsets * np.repeat(strided_descs[:, 3], counts)
    return out


def pair_remotes(pairs: Sequence[tuple[int, int, int]]) -> list[int]:
    """The remote region of each `(remote, local, group)` pair."""
    return [remote for remote, _, _ in pairs]


def pair_locals(pairs: Sequence[tuple[int, int, int]]) -> list[int]:
    """The local region of each `(remote, local, group)` pair."""
    return [local for _, local, _ in pairs]


def pair_groups(pairs: Sequence[tuple[int, int, int]]) -> list[int]:
    """The cache group of each `(remote, local, group)` pair."""
    return [group for _, _, group in pairs]


def region_pairs_by_index(
    num_regions: int, groups: Sequence[int] | None = None
) -> list[tuple[int, int, int]]:
    """NIXL region pairs `(remote, local, group)` where peer region `i` pairs
    with local region `i`."""
    groups = list(groups) if groups is not None else [0] * num_regions
    return [(i, i, groups[i]) for i in range(num_regions)]


def remote_stage(worker: Any, engine_id: str, pp_rank: int = 0) -> "_RemoteStage":
    """The stage of a remote engine in `worker`, added empty if missing, for
    fixtures to fill in what a handshake would."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _RemoteStage,
    )

    if not isinstance(getattr(worker, "_remote_stages", None), dict):
        worker._remote_stages = {}
    return worker._remote_stages.setdefault(engine_id, {}).setdefault(
        pp_rank,
        _RemoteStage(
            pp_rank=pp_rank,
            pairs=[],
            layers=[],
            region_num_blocks=[],
        ),
    )


def transfer_kv(
    src_spec: AttentionSpec,
    src_caches: list[tuple[torch.Tensor, torch.Tensor]],
    src_tp: int,
    dst_spec: AttentionSpec,
    dst_cache: tuple[torch.Tensor, torch.Tensor],
    dst_tp: int,
    dst_rank: int,
) -> None:
    """Pull one destination rank's KV from the source ranks, as a connector
    would, through (raw bytes, logical [B, H, N, C] view) cache pairs.

    Asserts both sides agree on the sources and every destination byte is
    written exactly once."""
    dst_raw, dst_view = dst_cache
    written = 0
    dst_views = dst_spec.slice_for_tp_transfer(dst_view)
    for src_rank, (src_raw, src_view) in enumerate(src_caches):
        src_views = src_spec.slice_for_tp_transfer(src_view)
        ranges = contiguous_byte_ranges(
            pair_shards(
                dst_views, dst_tp, dst_rank, src_views, src_tp, receiving=True
            ).get(src_rank, [])
        )
        sent = contiguous_byte_ranges(
            pair_shards(
                src_views, src_tp, src_rank, dst_views, dst_tp, receiving=False
            ).get(dst_rank, [])
        )
        assert sorted(ranges) == sorted((dst, src, size) for src, dst, size in sent)
        for dst_off, src_off, size in ranges:
            dst_raw[dst_off : dst_off + size] = src_raw[src_off : src_off + size]
            written += size
    assert written == dst_raw.numel()


def rank_kv_heads(tp_rank: int, tp_size: int, total_num_kv_heads: int) -> range:
    """KV heads vLLM places on a TP rank; ranks beyond the head count replicate."""
    if tp_size <= total_num_kv_heads:
        per_rank = total_num_kv_heads // tp_size
        return range(tp_rank * per_rank, (tp_rank + 1) * per_rank)
    head = tp_rank * total_num_kv_heads // tp_size
    return range(head, head + 1)


def _mamba_layer_spec(layer_cls: Any):
    def build(*, conv_dim: int = 0, **kwargs) -> MambaSpec:
        spec, layout = MambaSpec(**kwargs), "SD" if conv_dim else "DS"
        layer = MagicMock(spec=layer_cls, model_n_groups=1)
        with (
            patch.object(MambaBase, "get_kv_cache_spec", return_value=spec),
            patch.object(mamba_utils, "get_conv_state_layout", return_value=layout),
        ):
            return layer_cls.get_kv_cache_spec(layer, None)

    return build


# What a Mamba2 or GDN layer's `get_kv_cache_spec` makes of a
# `MambaSpec(**kwargs)` page, with the conv state's `dim` at `conv_dim`: 0 for
# (dim, state_len), 1 for (state_len, dim).
mamba2_spec = _mamba_layer_spec(MambaMixer2)
gdn_spec = _mamba_layer_spec(GatedDeltaNetAttention)


# Small Mamba layers by name: their conv state's `(global channels, replicated
# across TP)` parts and their temporal state's global shape, sharded by heads.
MAMBA_LAYERS: dict[str, tuple[list[tuple[int, bool]], tuple[int, ...] | None]] = {
    "mamba2-1-group": ([(8, False), (4, True), (4, True)], (4, 2, 4)),
    "mamba2-4-groups": ([(8, False), (16, False), (16, False)], (4, 2, 4)),
    "linear-attention": ([], (4, 2, 2)),
    "short-conv": ([(8, False)], None),
}
_MAMBA_CONV_STATES = 3


def mamba_layer_spec(name: str, tp_size: int, conv_layout: str) -> MambaSpec:
    """The spec that the real layer of `MAMBA_LAYERS[name]` declares for its
    state on a rank of `tp_size`."""
    vllm_config = create_vllm_config()
    cache_config = vllm_config.cache_config
    cache_config.mamba_block_size = cache_config.block_size
    cache_config.mamba_ssm_cache_dtype = "float32"
    prefix = "model.layers.0.mixer"
    configs = {
        "model_config": vllm_config.model_config,
        "cache_config": cache_config,
        "prefix": prefix,
    }
    tp_group = MagicMock(world_size=tp_size, rank_in_group=0)
    with (
        set_current_vllm_config(vllm_config),
        patch.object(parallel_state, "_TP", tp_group),
        patch.object(mamba_utils, "get_conv_state_layout", return_value=conv_layout),
    ):
        layer: MambaBase
        if name == "linear-attention":
            hf_config = PreTrainedConfig(
                hidden_size=8, num_attention_heads=4, num_hidden_layers=1
            )
            layer = LinearAttention(hf_config, vllm_config, prefix)
        elif name == "short-conv":
            hf_config = PreTrainedConfig(
                conv_L_cache=_MAMBA_CONV_STATES + 1, conv_bias=False
            )
            layer = ShortConv(hf_config, dim=8, layer_idx=0, **configs)
        else:
            layer = MambaMixer2(
                hidden_size=8,
                ssm_state_size=4,
                conv_kernel_size=_MAMBA_CONV_STATES + 1,
                intermediate_size=8,
                use_conv_bias=True,
                use_bias=False,
                n_groups=int(name.split("-")[1]),
                num_heads=4,
                head_dim=2,
                **configs,
            )
        return layer.get_kv_cache_spec(vllm_config)


def mamba_rank_pages(
    name: str,
    tp_size: int,
    tp_rank: int,
    num_blocks: int,
    conv_layout: str = "DS",
    seed: int = 0,
) -> tuple[MambaSpec, torch.Tensor]:
    """A rank's spec of the `MAMBA_LAYERS[name]` layer, and its
    `[num_blocks, page]` bytes of the random global state `seed` gives."""
    spec = mamba_layer_spec(name, tp_size, conv_layout)
    generator = torch.Generator().manual_seed(seed)

    def shard(shape: tuple[int, ...], replicated: bool = False) -> torch.Tensor:
        state = torch.randint(
            0, 256, (num_blocks, *shape), dtype=torch.uint8, generator=generator
        )
        return state if replicated else state.chunk(tp_size, dim=1)[tp_rank]

    conv_parts, temporal_shape = MAMBA_LAYERS[name]
    states = []
    if conv_parts:
        content = (_MAMBA_CONV_STATES, spec.dtypes[0].itemsize)
        conv = torch.cat([shard((dim, *content), rep) for dim, rep in conv_parts], 1)
        states.append(conv if conv_layout == "DS" else conv.transpose(1, 2))
    if temporal_shape is not None:
        states.append(shard((*temporal_shape, spec.dtypes[-1].itemsize)))
    return spec, torch.cat([state.flatten(1) for state in states], dim=1)


def remote_layer_spec(
    spec: KVCacheSpec,
    tp_size: int,
    remote_tp_size: int,
    remote_num_kv_heads: int | None = None,
) -> KVCacheSpec:
    """`spec` of a rank at `tp_size`, as a rank at `remote_tp_size` of the
    same model holds it, with `remote_num_kv_heads` KV heads if given."""
    if isinstance(spec, AttentionSpec):
        heads = remote_num_kv_heads or spec.num_kv_heads
        slots = spec.num_head_slots and spec.num_head_slots * heads // spec.num_kv_heads
        return replace(spec, num_kv_heads=heads, num_head_slots=slots)
    if isinstance(spec, mamba_utils.ConvComponentSpec):
        parts = ((name, size * tp_size // remote_tp_size) for name, size in spec.parts)
        return replace(spec, parts=tuple(parts))
    if isinstance(spec, MultiComponentSpec) and spec.component_specs:
        components = tuple(
            (name, remote_layer_spec(component, tp_size, remote_tp_size))
            for name, component in spec.component_specs
        )
        return replace(spec, component_specs=components, page_size_padded=None)
    if isinstance(spec, ComponentSpec):
        return replace(spec, num_heads=spec.num_heads * tp_size // remote_tp_size)
    return spec


def fake_remote_layer_meta_tensors(worker, meta, regions, remote_tp_size: int) -> None:
    """Give `meta` the views a remote would advertise, where it has none:
    those of the same model at `remote_tp_size` in blocks of the remote's
    size, with `worker._fake_remote_kv_heads` KV heads if set. A worker that
    registered no caches gets its own views too."""
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _is_ssm_spec,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout

    tp_size = worker.transfer_tp_size
    layout = KVCacheLayout[meta.kv_cache_layout].layer_view_order
    # Remote blocks per block of ours.
    ratio = 1
    if isinstance(worker.transfer_topo, TransferTopology):
        ratio = worker.transfer_topo.block_size_ratio(meta.block_size)
    heads = getattr(worker, "_fake_remote_kv_heads", {}).get(meta.engine_id, {})
    for local, group in regions:
        name = worker.region_members[local][0]
        own_spec = worker._layer_specs[name]
        block_len = worker.block_len_per_layer[local]
        if name not in worker._layer_views:
            own = KVCacheLayout[worker.kv_cache_layout].layer_view_order
            block = worker._transfer_block(own_spec, group, block_len, own)
            worker._layer_views[name] = (own_spec.slice_for_tp_transfer(block), True)
        spec = remote_layer_spec(own_spec, tp_size, remote_tp_size, heads.get(name))
        if not _is_ssm_spec(worker._group_spec_types[group]):
            spec = replace(spec, block_size=spec.block_size // ratio)
            block_len //= ratio
        block = worker._transfer_block(spec, group, block_len, layout)
        meta.layer_meta_tensors.setdefault(
            name, serialize_layer_meta_tensors(spec.slice_for_tp_transfer(block))
        )
