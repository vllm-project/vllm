# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

import prometheus_client
import pytest
import torch

from tests.conftest import VllmRunner, narrow_dummy_fp8_init
from tests.utils import create_new_process_for_each_test
from vllm.config import AttentionConfig, HiSparseConfig, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

MODEL = "deepseek-ai/DeepSeek-V3.2"

HF_OVERRIDES = {
    "num_hidden_layers": 8,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "index_topk": 128,
}


def _shrink_config(config):
    overrides = HF_OVERRIDES.copy()
    if any("MTP" in architecture for architecture in config.architectures):
        overrides.pop("num_hidden_layers")
    config.update(overrides)
    return config


def _num_hisparse_transfers(runner: VllmRunner) -> int:
    client = runner.llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    scheduler = client.engine_core.scheduler
    assert isinstance(scheduler, Scheduler)
    coordinator = get_hisparse_coordinator(scheduler.kv_cache_manager)
    return coordinator.next_transfer_id


def _offload_load_bytes() -> float:
    return sum(
        sample.value
        for metric in prometheus_client.REGISTRY.collect()
        if metric.name == "vllm:kv_offload_load_bytes"
        for sample in metric.samples
        if sample.name == "vllm:kv_offload_load_bytes_total"
    )


@pytest.fixture(autouse=True)
def _use_aiter_on_rocm(monkeypatch: pytest.MonkeyPatch):
    # Without AITER the ROCm DSv3.2 indexer falls back to PyTorch paged MQA
    # logits, which cannot be captured in a FULL CUDA graph.
    if current_platform.is_rocm():
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")


def _skip_without_sparse_mla() -> None:
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            pytest.skip("HiSparse on ROCm requires gfx950")
    else:
        capability = current_platform.get_device_capability()
        if capability is None or capability.major < 9:
            pytest.skip("Sparse MLA requires Hopper or newer")


def _get_hisparse_worker(runner: VllmRunner) -> HiSparseConnectorWorker:
    client = runner.llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    engine_core = client.engine_core
    model_runner = engine_core.model_executor.driver_worker.worker.model_runner
    connector = model_runner.kv_connector.kv_connector
    if isinstance(connector, MultiConnector):
        connector = next(
            child
            for child in connector.sub_connectors
            if isinstance(child, HiSparseConnector)
        )
    assert isinstance(connector, HiSparseConnector)
    assert connector.connector_worker is not None
    return connector.connector_worker


@pytest.mark.skipif(
    current_platform.get_hisparse_backend_cls() is None,
    reason="HiSparse is not supported on this platform",
)
@pytest.mark.parametrize(
    "with_offloading,attention_backend",
    [
        pytest.param(False, None, id="standalone"),
        pytest.param(True, None, id="offload"),
        # Offloading does not touch the attention kernels: FA4 runs standalone.
        pytest.param(False, "FLASH_ATTN_MLA_SPARSE_FA4", id="standalone-fa4"),
    ],
)
@create_new_process_for_each_test()
def test_hisparse_write_back_and_prefix_restore(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner: type[VllmRunner],
    with_offloading: bool,
    attention_backend: str | None,
):
    """Written-back prefixes restore and FULL-graph decode writes reach host KV.

    A regression omitted attention metadata before FULL graph replay, so decode
    completed normally while its newly written KV rows were never copied to host.
    MTP layers write after the target forward; their rows used to be mirrored
    before the drafter wrote them, so the drafter later read stale host rows.
    """
    _skip_without_sparse_mla()
    if attention_backend and not current_platform.is_device_capability_family(100):
        pytest.skip("FA4 sparse MLA requires SM 10.x")

    narrow_dummy_fp8_init(monkeypatch)
    monkeypatch.setenv("VLLM_DEEP_GEMM_WARMUP", "skip")

    target = [1000 + i % 64 for i in range(257)]
    pressure = [
        [2000 + request_idx * 128 + i % 64 for i in range(257)]
        for request_idx in range(4)
    ]
    hisparse_connector = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 1},
    }
    kv_transfer_config = KVTransferConfig(**hisparse_connector)
    if with_offloading:
        kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    hisparse_connector,
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30},
                    },
                ]
            },
        )

    with vllm_runner(
        MODEL,
        load_format="dummy",
        hf_overrides=_shrink_config,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(
                device_buffer_size=512,
            )
        ),
        kv_transfer_config=kv_transfer_config,
        attention_backend=attention_backend,
        block_size=64,
        max_model_len=320,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        num_gpu_blocks_override=128,
        disable_log_stats=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 4],
        },
    ) as runner:
        worker = _get_hisparse_worker(runner)
        engine_core = runner.llm.llm_engine.engine_core.engine_core
        assert engine_core.vllm_config.num_hash_lookahead_tokens > 0
        model_runner = engine_core.model_executor.driver_worker.worker.model_runner
        full_graph_calls = 0
        full_replay_pending = False
        original_run_fullgraph = model_runner.cudagraph_manager.run_fullgraph

        def record_fullgraph(batch_desc):
            nonlocal full_graph_calls, full_replay_pending
            full_graph_calls += 1
            full_replay_pending = True
            return original_run_fullgraph(batch_desc)

        monkeypatch.setattr(
            model_runner.cudagraph_manager, "run_fullgraph", record_fullgraph
        )

        # The MTP layer writes its rows after the target forward, so it is
        # mirrored at the start of the next step instead of in finish_forward.
        draft_layers = set(worker._draft_layers)
        assert draft_layers
        original_finish_forward = worker.finish_forward
        original_finish_previous_step = worker._finish_previous_step
        verified_rows = {"target": 0, "draft": 0}
        copied_nonzero_kv = False
        draft_check_pending = False

        def check_host_rows(layer_indices: set[int], kind: str) -> None:
            nonlocal copied_nonzero_kv
            # Synchronize only the test's inspection, not the worker itself.
            with gpu_sync_allowed():
                torch.accelerator.synchronize()
            assert worker._row_mirrors
            for layer_index in layer_indices:
                cache = worker.cache_handles[layer_index]
                device_group_index = cache.runtime.device_group_index
                for mirror in worker._row_mirrors:
                    source_row = mirror.source_starts[device_group_index]
                    destination_row = mirror.destination_start
                    num_rows = mirror.num_rows
                    source_block, source_offset = divmod(
                        source_row, worker.kernel_block_size
                    )
                    with gpu_sync_allowed():
                        gpu_rows = worker.device_caches[layer_index][
                            source_block, source_offset : source_offset + num_rows
                        ].cpu()
                    host_rows = worker.host_caches[layer_index][
                        destination_row : destination_row + num_rows
                    ]
                    assert torch.equal(host_rows, gpu_rows)
                    copied_nonzero_kv |= bool(torch.count_nonzero(gpu_rows).item())
                    verified_rows[kind] += num_rows

        def finish_forward():
            nonlocal full_replay_pending, draft_check_pending
            try:
                original_finish_forward()
                if not full_replay_pending:
                    return
                target_layers = set(range(len(worker.cache_handles))) - draft_layers
                check_host_rows(target_layers, "target")
                draft_check_pending = True
            finally:
                full_replay_pending = False

        def finish_previous_step():
            nonlocal draft_check_pending
            original_finish_previous_step()
            if draft_check_pending:
                draft_check_pending = False
                check_host_rows(draft_layers, "draft")

        monkeypatch.setattr(worker, "finish_forward", finish_forward)
        monkeypatch.setattr(worker, "_finish_previous_step", finish_previous_step)

        expected = runner.generate_greedy([target], max_tokens=8)

        assert full_graph_calls > 0
        assert verified_rows["target"] > 0
        assert verified_rows["draft"] > 0
        assert copied_nonzero_kv

        runner.generate_greedy(pressure, max_tokens=8)

        assert _num_hisparse_transfers(runner) > 0
        load_bytes = _offload_load_bytes()
        actual = runner.generate_greedy([target], max_tokens=8)
        runner.generate_greedy([[42]], max_tokens=1)

        assert actual == expected
        if with_offloading:
            assert _offload_load_bytes() > load_bytes


@pytest.mark.skipif(
    current_platform.get_hisparse_backend_cls() is None,
    reason="HiSparse is not supported on this platform",
)
@create_new_process_for_each_test()
def test_hisparse_extensible_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner: type[VllmRunner],
):
    """An extensible KV cache serves HiSparse like a fixed one of its size.

    Warmup must commit the hot blocks the FlashInfer decode autotune reads (a
    top-k of 2048 reaches past the blocks backed at allocation) and keep the
    hot group within its fixed-size block-table rows. The host pool stays in
    host memory, and the caches passed to connectors match the fixed path's.
    """
    _skip_without_sparse_mla()
    narrow_dummy_fp8_init(monkeypatch)
    monkeypatch.setenv("VLLM_DEEP_GEMM_WARMUP", "skip")

    def shrink_config(config):
        config = _shrink_config(config)
        config.update({"index_topk": 2048})
        return config

    def run(**kwargs) -> tuple[int, dict, list]:
        with vllm_runner(
            MODEL,
            load_format="dummy",
            hf_overrides=shrink_config,
            attention_config=AttentionConfig(
                hisparse_config=HiSparseConfig(device_buffer_size=2048)
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"host_pool_gib": 1},
            ),
            block_size=64,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            max_num_seqs=4,
            # Leaves room for the second engine while the first one's memory
            # is still being released.
            gpu_memory_utilization=0.4,
            compilation_config={
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": [1, 4],
            },
            **kwargs,
        ) as runner:
            worker = _get_hisparse_worker(runner)
            assert worker.host_caches
            assert not any(cache.is_cuda for cache in worker.host_caches)
            engine_core = runner.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            caches = {
                name: (
                    cache.dtype,
                    cache.device.type,
                    tuple(cache.shape),
                    cache.untyped_storage().nbytes(),
                )
                for name, cache in model_runner.kv_caches_by_layer.items()
            }
            outputs = [
                runner.generate_greedy([prompt], max_tokens=16)[0] for prompt in prompts
            ]
            return model_runner.kv_cache_config.num_blocks, caches, outputs

    prompts = [[1000 + i % 64 for i in range(2500)], [7, 8, 9]]
    num_blocks, extensible_caches, extensible = run(enable_extensible_kv_cache=True)
    _, fixed_caches, fixed = run(
        enable_extensible_kv_cache=False, num_gpu_blocks_override=num_blocks
    )

    assert extensible_caches == fixed_caches
    assert extensible == fixed


@pytest.mark.skipif(
    current_platform.get_hisparse_backend_cls() is None,
    reason="HiSparse is not supported on this platform",
)
@create_new_process_for_each_test()
def test_hisparse_host_exhaustion_defers_requests(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner: type[VllmRunner],
):
    """A full host pool defers requests instead of leaving pages GPU-only."""
    _skip_without_sparse_mla()
    narrow_dummy_fp8_init(monkeypatch)
    monkeypatch.setenv("VLLM_DEEP_GEMM_WARMUP", "skip")
    prompts = [
        [1000 + request_idx * 64 + i % 64 for i in range(257)]
        for request_idx in range(3)
    ]
    with vllm_runner(
        MODEL,
        load_format="dummy",
        hf_overrides=_shrink_config,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(device_buffer_size=512)
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 1},
        ),
        block_size=64,
        max_model_len=320,
        max_num_batched_tokens=512,
        max_num_seqs=3,
        num_gpu_blocks_override=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        enforce_eager=True,
    ) as runner:
        expected = [runner.generate_greedy([p], max_tokens=16)[0] for p in prompts]
        engine = runner.llm.llm_engine.engine_core.engine_core
        coordinator = get_hisparse_coordinator(engine.scheduler.kv_cache_manager)
        host = coordinator.host_manager
        assert host is not None
        # Leave room for one full request plus part of another.
        spare_blocks = 8
        num_pressure = host.block_pool.get_num_free_blocks() - spare_blocks
        host.allocate_new_blocks(
            "host-pressure",
            num_pressure * host.block_size,
            num_pressure * host.block_size,
        )
        original_plan = coordinator.plan_write_backs
        original_count = host.get_num_blocks_to_allocate
        checked_steps = 0
        refusals = 0

        def plan(request_id, num_computed_tokens):
            nonlocal checked_steps
            assert not any(b.is_null for b in host.req_to_blocks[request_id])
            checked_steps += 1
            original_plan(request_id, num_computed_tokens)

        def count(*args, **kwargs):
            nonlocal refusals
            required = original_count(*args, **kwargs)
            refusals += int(required > 0)
            return required

        monkeypatch.setattr(coordinator, "plan_write_backs", plan)
        monkeypatch.setattr(host, "get_num_blocks_to_allocate", count)
        actual = runner.generate_greedy(prompts, max_tokens=16)

        assert checked_steps > 0
        assert refusals > 0
        assert actual == expected


@pytest.mark.skipif(
    current_platform.get_hisparse_backend_cls() is None,
    reason="HiSparse is not supported on this platform",
)
@create_new_process_for_each_test()
def test_hisparse_terminal_prefix_reuse(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner: type[VllmRunner],
):
    """Finished requests publish mirrored host KV after a late acknowledgement."""
    _skip_without_sparse_mla()
    narrow_dummy_fp8_init(monkeypatch)
    monkeypatch.setenv("VLLM_DEEP_GEMM_WARMUP", "skip")
    target = [1000 + i % 64 for i in range(257)]
    sampling = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    with vllm_runner(
        MODEL,
        load_format="dummy",
        hf_overrides=_shrink_config,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(
                device_buffer_size=512, eager_host_mirror=True
            )
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 0.01},
        ),
        block_size=64,
        max_model_len=320,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        num_gpu_blocks_override=128,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=True,
    ) as runner:
        engine = runner.llm.llm_engine.engine_core.engine_core
        coordinator = get_hisparse_coordinator(engine.scheduler.kv_cache_manager)
        worker = _get_hisparse_worker(runner)
        original_updates = worker.take_transfer_updates
        original_free = coordinator.free
        held_completions: list[int] = []
        update_calls = 0
        terminal_pages_in_transfer = 0

        def take_updates():
            nonlocal update_calls
            with gpu_sync_allowed():
                torch.accelerator.synchronize()
            enqueued, completed = original_updates()
            held_completions.extend(completed)
            update_calls += 1
            if update_calls <= 2:
                return enqueued, []
            completed = held_completions.copy()
            held_completions.clear()
            return enqueued, completed

        def free(request_id):
            nonlocal terminal_pages_in_transfer
            state = coordinator.request_states.get(request_id)
            if state is not None:
                terminal_pages_in_transfer += len(state.in_flight_transfers)
            original_free(request_id)

        def drain_pending_work():
            deadline = time.monotonic() + 10
            while coordinator.has_pending_work():
                assert time.monotonic() < deadline, "HiSparse transfers did not drain"
                runner.llm.llm_engine.step()

        monkeypatch.setattr(worker, "take_transfer_updates", take_updates)
        monkeypatch.setattr(coordinator, "free", free)
        [first] = runner.llm.generate(
            [{"prompt_token_ids": target}], sampling, use_tqdm=False
        )
        assert terminal_pages_in_transfer == 4
        assert first.num_cached_tokens == 0
        assert coordinator.has_pending_work()
        drain_pending_work()
        assert not coordinator.has_pending_work()
        assert not held_completions
        assert update_calls > 2

        [repeated] = runner.llm.generate(
            [{"prompt_token_ids": target}], sampling, use_tqdm=False
        )
        assert repeated.num_cached_tokens == 256
        assert repeated.outputs[0].token_ids == first.outputs[0].token_ids
        drain_pending_work()
        assert not coordinator.has_pending_work()


@pytest.mark.skipif(
    current_platform.get_hisparse_backend_cls() is None,
    reason="HiSparse is not supported on this platform",
)
@create_new_process_for_each_test()
def test_hisparse_state_row_handover_clears_hot_tags(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner: type[VllmRunner],
):
    """A state row that a new request takes over keeps no hot tags.

    The tags in `device_global_indices` say which host row sits in which hot
    slot. They are indexed by the persistent state row, while the slot's memory
    is reached through the hot block table of the request row. A finished
    request's state row goes back to the free list and a new request takes it,
    with its own hot blocks, so a tag left behind names the previous owner's
    bytes. The residency pass treats such a tag as a hit whenever the new owner
    asks for the host row it names, which is why the requests here share one
    long prefix: it makes them ask for the same host rows.

    The step-level invalidation cannot see this case. It drops tags whose host
    row is no longer valid, and here the host row is still valid; it is the slot
    that moved.
    """
    _skip_without_sparse_mla()
    narrow_dummy_fp8_init(monkeypatch)
    monkeypatch.setenv("VLLM_DEEP_GEMM_WARMUP", "skip")

    shared_prefix = [1000 + i % 64 for i in range(224)]
    waves = [
        [shared_prefix + [4000 + wave * 8 + idx] * 33 for idx in range(2)]
        for wave in range(3)
    ]
    pressure = [[2000 + idx * 128 + i % 64 for i in range(257)] for idx in range(2)]

    with vllm_runner(
        MODEL,
        load_format="dummy",
        hf_overrides=_shrink_config,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(device_buffer_size=512)
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 1},
        ),
        block_size=64,
        max_model_len=320,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        num_gpu_blocks_override=128,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        # Graph capture resets every hot tag, which would hide the handover.
        enforce_eager=True,
    ) as runner:
        worker = _get_hisparse_worker(runner)
        owners: dict[int, str] = {}
        handovers = 0
        exposed = 0
        original_start_step = worker.start_step

        def live_tags(rows: list[int]) -> int:
            """How many of these state rows still hold a tag, on any leader."""
            count = 0
            for runtime in worker.leader_runtimes:
                tags = runtime.index_group.device_global_indices
                index = torch.tensor(rows, dtype=torch.long, device=tags.device)
                with gpu_sync_allowed():
                    held = (tags.index_select(0, index) >= 0).any(dim=1)
                    count += int(held.sum().item())
            return count

        def start_step(metadata, request_state_indices, request_ids=None, **kwargs):
            nonlocal handovers, exposed
            reused: list[int] = []
            if request_ids is not None and request_state_indices is not None:
                with gpu_sync_allowed():
                    rows = request_state_indices.tolist()
                for request_id, state_row in zip(request_ids, rows):
                    row = int(state_row)
                    if row < 0:
                        continue
                    previous = owners.get(row)
                    if previous is not None and previous != request_id:
                        reused.append(row)
                    owners[row] = request_id
            before = live_tags(reused) if reused else 0
            original_start_step(metadata, request_state_indices, request_ids, **kwargs)
            if reused:
                handovers += len(reused)
                exposed += before
                assert live_tags(reused) == 0, (
                    "a state row that changed hands kept the previous owner's hot tags"
                )

        monkeypatch.setattr(worker, "start_step", start_step)

        for wave in waves:
            runner.generate_greedy(wave, max_tokens=8)
            runner.generate_greedy(pressure, max_tokens=8)

        assert handovers > 0, "no state row changed hands"
        assert exposed > 0, (
            "no handover found a live tag: the workload never reached the "
            "condition this test is about"
        )
