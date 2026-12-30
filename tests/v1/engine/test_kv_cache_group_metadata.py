# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.utils import make_kv_cache_config, set_mtp_config
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVEventsConfig,
    KVTransferConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.prefix_lm_scheduler import PrefixLMScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.engine import PrefixHashConfig
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.kv_cache_layout import get_kv_cache_layout
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.worker_base import WorkerBase

pytestmark = pytest.mark.cpu_test

BASE_BLOCK_SIZE = 1536
DCP_WORLD_SIZE = 8


@pytest.mark.parametrize("interleave,expected", [(None, 16), (8, 8)])
def test_global_layout_finalizes_worker_interleave_before_profiling(
    interleave, expected
):
    """Workers with different local blocks must use the global interleave."""
    config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
            cp_kv_cache_interleave_size=interleave or 1,
            _allow_auto_resolve_cp_interleave_size=interleave is None,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        ),
    )
    config.model_config = SimpleNamespace(supports_kv_cache_grouping=False)
    config.cache_config.kv_cache_layout = "BLHNC"
    workers = []
    specs = []
    for i, block_size in enumerate((16, 64)):
        worker = object.__new__(WorkerBase)
        worker.vllm_config = deepcopy(config)
        worker.vllm_config.cache_config.kv_cache_layout = None
        workers.append(worker)
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        specs.append({f"layer{i}": FullAttentionManager.layer_config(spec)})
    parallel_configs = [config.parallel_config] + [
        worker.vllm_config.parallel_config for worker in workers
    ]

    class ProfilingStarted(Exception):
        pass

    class LocalExecutor:
        set_kv_cache_layout = Executor.set_kv_cache_layout

        def get_kv_cache_layer_configs(self):
            return specs

        def get_supported_kv_cache_layouts(self):
            return [["BLHNC"] for _ in workers]

        def collective_rpc(self, method, args):
            for worker in workers:
                getattr(worker, method)(*args)

        def determine_available_memory(self):
            assert all(
                parallel.cp_kv_cache_interleave_size == expected
                for parallel in parallel_configs
            )
            assert all(
                worker.vllm_config.cache_config.kv_cache_layout == "BLHNC"
                for worker in workers
            )
            raise ProfilingStarted

    engine = object.__new__(EngineCore)
    engine.model_executor = LocalExecutor()
    with pytest.raises(ProfilingStarted):
        engine._initialize_kv_caches(config)


def _make_engine_core_with_dcp_manager() -> tuple[EngineCore, KVCacheManager]:
    mla_spec = MLAAttentionSpec(
        block_size=BASE_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=BASE_BLOCK_SIZE,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["mla"], mla_spec),
            new_kv_cache_group(
                ["mamba"], mamba_spec, MambaManager.config(enable_prefix_caching=True)
            ),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=BASE_BLOCK_SIZE * DCP_WORLD_SIZE * 2,
        scheduler_block_size=BASE_BLOCK_SIZE * DCP_WORLD_SIZE,
        hash_block_size=BASE_BLOCK_SIZE,
        dcp_world_size=DCP_WORLD_SIZE,
    )
    scheduler = SimpleNamespace(kv_cache_config=config, kv_cache_manager=manager)
    engine_core = object.__new__(EngineCore)
    engine_core.scheduler = scheduler
    return engine_core, manager


def test_kv_cache_group_metadata_uses_effective_dcp_block_sizes() -> None:
    engine_core, manager = _make_engine_core_with_dcp_manager()

    metadata = engine_core.get_kv_cache_group_metadata()

    # DCP scales attention blocks but does not scale replicated Mamba state.
    assert [item["block_size"] for item in metadata] == [12288, 1536]
    assert [item["kind"] for item in metadata] == ["mla_attention", "mamba"]

    managers = manager.coordinator.single_type_managers
    assert [item["block_size"] for item in metadata] == [
        manager.block_size for manager in managers
    ]


@pytest.mark.parametrize(
    "mode,lookahead,scheduled",
    [
        ("full", 0, 0),
        ("no_events", 0, 3),
        ("custom", 0, 0),
        ("window", 0, 0),
        ("draft", 0, 0),
        ("ngram", 0, 3),
        ("mtp", 3, 3),
        ("skip", 1, 0),
        ("skip_ngram", 0, 0),
    ],
)
def test_kv_cache_layout(mode, lookahead, scheduled, monkeypatch, request):
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")
    skip = mode.startswith("skip")
    window = mode in ("window", "draft")
    transfer = None
    if skip:
        transfer = KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"mamba_checkpoint_backoff": True},
        )
    config = create_test_vllm_config(
        kv_transfer_config=transfer,
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
        kv_events_config=(
            None
            if mode == "no_events"
            else KVEventsConfig(enable_kv_cache_events=True, publisher="null")
        ),
    )
    if mode.endswith("ngram") or mode == "no_events":
        config.speculative_config = SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=3,
            prefill_skip_draft_verification=skip,
        )
    elif mode in ("mtp", "skip"):
        set_mtp_config(config, num_lookahead=lookahead)
        if skip:
            assert config.speculative_config is not None
            config.speculative_config.num_speculative_tokens = 3
            config.speculative_config.prefill_skip_draft_verification = True

    kv = make_kv_cache_config(
        16,
        swa_enabled=window,
        sw_size=32,
        mamba_enabled=mode == "skip",
        enable_prefix_caching=True,
    )
    if mode == "draft":
        kv.kv_cache_groups[1].manager_config = DFlashSlidingWindowManager.config(
            sliding_window=32
        )
    kv.hash_block_size = 16
    config.cache_config.num_gpu_blocks = kv.num_blocks
    cls = PrefixLMScheduler if mode == "custom" else Scheduler
    scheduler = cls(config, kv, StructuredOutputManager(config), block_size=16)
    request.addfinalizer(scheduler.shutdown)

    prefix = PrefixHashConfig("sha256", 16, bytes(32), lookahead)
    layout = get_kv_cache_layout(scheduler, prefix)
    assert layout is not None
    assert layout["hash_block_size"] == 16
    assert layout["hash_lookahead_tokens"] == lookahead
    assert layout["scheduled_spec_tokens"] == scheduled
    if window:
        assert layout["windows"] == [None, (31, mode == "draft")]
    else:
        assert layout["windows"] == [None] * len(kv.kv_cache_groups)
    if skip:
        assert layout["event_metadata"]["prefill_backoff"] == {
            "min_tokens": lookahead,
            "checkpoint_alignment_tokens": 16 if lookahead else None,
        }
    elif mode in ("custom", "no_events"):
        assert layout["event_metadata"] is None
    else:
        assert layout["event_metadata"] == {}

    without_events = dict(layout, event_metadata=None)
    assert get_kv_cache_layout(scheduler, None) == without_events
    mismatch = replace(prefix, num_lookahead_tokens=7)
    assert get_kv_cache_layout(scheduler, mismatch) == without_events
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
    assert get_kv_cache_layout(scheduler, prefix) == without_events
