# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import ctypes
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from unittest.mock import AsyncMock, MagicMock, patch

import msgspec
import pytest
import torch
import zmq.asyncio
from huggingface_hub.utils import httpx

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    KVConnectorRole,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheViews,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .test_mooncake_connector import (
    _allocate_kv_caches,
    _BootstrapClientStub,
    _live_peer_monitor,
    _make_test_kv_cache_config,
    _make_worker_vllm_config,
    _remote_prefill_request,
    patch_worker_dependencies,
)
from .utils import create_model_runner_output, create_request, create_scheduler

pytestmark = pytest.mark.cpu_test


@contextlib.contextmanager
def _layerwise_copy_worker(
    *,
    extra=None,
    names=("model.layers.0.self_attn",),
    register=True,
    kv_role="kv_producer",
    writes=None,
    spec=None,
    manager_config=None,
    array_api=False,
    before_copy=None,
    block_outer=False,
):
    config = _make_worker_vllm_config(
        kv_role, {"transfer_mode": "layerwise", **(extra or {})}
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    if block_outer:
        config.cache_config.kv_cache_layout = "BLHNC"
    spec = spec or AttentionSpec(
        block_size=config.cache_config.block_size // 2
        if block_outer
        else config.cache_config.block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    cache, kv_caches = _allocate_kv_caches(
        [make_kv_cache_group(list(names), spec, manager_config=manager_config)],
        64,
        KVCacheLayout[config.cache_config.kv_cache_layout],
    )

    def write(_session, sources, destinations, lengths):
        if before_copy is not None:
            before_copy(sources)
        if writes is not None:
            writes.append(tuple(map(int, lengths)))
        for src, dst, length in zip(sources, destinations, lengths):
            ctypes.memmove(int(dst), int(src), int(length))
        return 0

    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector.httpx, "AsyncClient", _BootstrapClientStub),
        patch.object(torch.accelerator, "current_stream", return_value=None),
        patch.object(torch, "Event", return_value=MagicMock()),
        (
            patch.object(
                mooncake_connector._load_transfer_engine(),
                "batch_transfer_sync_write_arrays",
                side_effect=write,
                create=True,
            )
            if array_api
            else contextlib.nullcontext()
        ),
    ):
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, cache
        ).connector_worker
        assert worker is not None
        try:
            if register:
                worker.register_kv_caches(kv_caches)
            assert isinstance(
                worker.transfer_backend, mooncake_connector.TransferEngineBackend
            )
            with patch.object(
                worker.transfer_backend.engine, "batch_transfer_sync_write", write
            ):
                yield worker
        finally:
            worker.shutdown()


def _allocate_like(worker) -> KVCacheViews:
    """KV caches placed as `worker`'s are, in an allocation of their own."""
    config = worker.kv_cache_config
    _, kv_caches = _allocate_kv_caches(
        list(config.kv_cache_groups),
        config.num_blocks,
        KVCacheLayout[worker.cache_config.kv_cache_layout],
    )
    return kv_caches


def _copy_destination_metadata(worker, destinations, requests):
    pulls = {
        req_id: PullReqMeta(
            d_req_id=req_id,
            transfer_id=req_id,
            local_block_ids=[list(blocks)],
            num_external_tokens=len(blocks) * worker.logical_block_size,
            remote_engine_id=worker.engine_id,
            remote_bootstrap_addr="http://bootstrap:8998",
        )
        for req_id, blocks in requests.items()
    }
    metadata = worker._build_pull_metadata(pulls, include_layout=True)
    return msgspec.structs.replace(
        metadata,
        remote_engine_id="decode-engine",
        regions=[
            msgspec.structs.replace(region, base_addr=tensor.data_ptr())
            for region, tensor in zip(metadata.regions, destinations, strict=True)
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("num_peers", [1, 2])
async def test_layerwise_missing_layers_only_fail_the_affected_request(num_peers):
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")
    with _layerwise_copy_worker(names=names, kv_role="kv_consumer") as worker:
        pulls = {
            req_id: PullReqMeta(
                d_req_id=req_id,
                transfer_id=req_id,
                local_block_ids=[[block]],
                num_external_tokens=worker.logical_block_size,
                remote_engine_id="prefill-engine",
                remote_bootstrap_addr="http://bootstrap:8998",
                pull_tasks_count=num_peers,
            )
            for req_id, block in (("missing", 3), ("healthy", 4), ("pending", 5))
        }
        if num_peers == 2:
            worker.process_pulling_result(
                MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH,
                    ok_reqs=list(pulls),
                    covered_layers=[names[0]],
                ),
                pulls.copy(),
            )
            assert all(not pull.failed for pull in pulls.values())
            assert not worker.finished_recving_reqs

        responses = [
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.CONTINUE,
                ok_reqs=["missing"],
                covered_layers=[names[0]],
            ),
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.CONTINUE,
                ok_reqs=["healthy"],
                covered_layers=list(names),
            ),
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=["pending"],
                covered_layers=list(names),
            ),
        ]
        assert isinstance(mooncake_connector.make_zmq_socket, MagicMock)
        sock = mooncake_connector.make_zmq_socket.return_value.__enter__.return_value
        sock.recv.side_effect = [worker._encoder.encode(reply) for reply in responses]
        await worker.receive_kv_from_single_worker("tcp://producer:1234", pulls)

        assert pulls["missing"].failed
        assert not pulls["healthy"].failed
        assert not pulls["pending"].failed
        assert all(pull.pull_tasks_count == 0 for pull in pulls.values())
        assert worker.finished_recving_reqs == set(pulls)
        assert worker.get_block_ids_with_load_errors() == {3}


def _layerwise_ack_frames(
    worker, req_ids: list[str], covered_layers: list[str]
) -> list[bytes]:
    return [
        worker._encoder.encode(
            MooncakeXferResponse(
                status=(
                    MooncakeXferResponseStatus.CONTINUE
                    if idx + 1 < len(req_ids)
                    else MooncakeXferResponseStatus.FINISH
                ),
                ok_reqs=[req_id],
                covered_layers=covered_layers,
            )
        )
        for idx, req_id in enumerate(req_ids)
    ]


def _drive_layerwise_pull(
    worker,
    metadata: MooncakeConnectorMetadata,
    *,
    req_order: list[str],
    peer_layers: list[list[str]],
) -> None:
    engine_id = next(iter(metadata.reqs_to_recv))
    peer_replies = {
        f"tcp://producer-{pp_rank}:1234": _layerwise_ack_frames(
            worker, req_order, layers
        )
        for pp_rank, layers in enumerate(peer_layers)
    }
    bootstrap_workers = {
        "0": {
            "engine_id": engine_id,
            "worker_addr": {
                "0": {str(pp_rank): addr for pp_rank, addr in enumerate(peer_replies)}
            },
        }
    }
    remaining = len(peer_replies)
    lock = Lock()
    done = Event()

    def open_socket(_ctx, addr, *_args, **_kwargs):
        sock = AsyncMock()
        sock.setsockopt = MagicMock()
        sock.get_monitor_socket = MagicMock(return_value=_live_peer_monitor())
        sock.disable_monitor = MagicMock()
        sock.recv.side_effect = list(peer_replies[addr])

        @contextlib.contextmanager
        def managed():
            try:
                yield sock
            finally:
                nonlocal remaining
                with lock:
                    remaining -= 1
                    if remaining == 0:
                        done.set()

        return managed()

    async def drain_receiver_tasks():
        pending = [
            task
            for task in asyncio.all_tasks(worker.receiver_loop)
            if task is not asyncio.current_task()
        ]
        if pending:
            await asyncio.gather(*pending)

    with (
        patch.object(
            mooncake_connector.httpx,
            "AsyncClient",
            lambda **kwargs: _BootstrapClientStub(bootstrap_workers),
        ),
        patch.object(
            mooncake_connector,
            "make_zmq_socket",
            side_effect=open_socket,
        ),
    ):
        worker.start_load_kv(metadata)
        assert done.wait(timeout=5.0)
        asyncio.run_coroutine_threadsafe(
            drain_receiver_tasks(), worker.receiver_loop
        ).result(timeout=5.0)


@pytest.mark.parametrize("num_peers", [1, 2])
@pytest.mark.parametrize("release_blocks", [[], [[]]], ids=["empty", "empty_group"])
def test_layerwise_release_only_pull_does_not_fail_batch(num_peers, release_blocks):
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")
    with _layerwise_copy_worker(names=names, kv_role="kv_consumer") as worker:
        pulls = {
            "release": PullReqMeta(
                d_req_id="release",
                transfer_id="release",
                local_block_ids=list(release_blocks),
                num_external_tokens=0,
                remote_engine_id="prefill-engine",
                remote_bootstrap_addr="http://bootstrap:8998",
            ),
            "healthy": PullReqMeta(
                d_req_id="healthy",
                transfer_id="healthy",
                local_block_ids=[[4]],
                num_external_tokens=worker.logical_block_size,
                remote_engine_id="prefill-engine",
                remote_bootstrap_addr="http://bootstrap:8998",
            ),
        }
        metadata = MooncakeConnectorMetadata()
        metadata.reqs_to_recv["prefill-engine"] = pulls
        peer_layers = [list(names)] if num_peers == 1 else [[names[0]], [names[1]]]

        _drive_layerwise_pull(
            worker,
            metadata,
            req_order=["release", "healthy"],
            peer_layers=peer_layers,
        )

        results = worker.get_transfer_results()
        assert results.finished_recving == {"healthy"}
        assert results.failed_recving == set()
        assert worker.get_block_ids_with_load_errors() == set()
        assert worker.get_kv_connector_stats() is None
        assert not pulls["release"].failed
        assert not pulls["healthy"].failed


@pytest.mark.parametrize("trigger", ["local_prefix_hit", "aborted_before_schedule"])
def test_layerwise_scheduler_release_only_pull_roundtrip(trigger):
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")
    with _layerwise_copy_worker(names=names, kv_role="kv_consumer") as consumer:
        config = consumer.vllm_config
        config.scheduler_config.async_scheduling = False
        config.cache_config.enable_prefix_caching = trigger == "local_prefix_hit"
        scheduler = create_scheduler(
            config, num_blocks=64, kv_cache_config=consumer.kv_cache_config
        )
        size = consumer.logical_block_size

        if trigger == "local_prefix_hit":
            warm = create_request(
                request_id="warm",
                num_tokens=2 * size,
                common_prefix_len=2 * size,
                max_tokens=1,
                block_size=size,
            )
            scheduler.add_request(warm)
            warm_step = scheduler.schedule()
            scheduler.update_from_output(warm_step, create_model_runner_output([warm]))

            release_req = create_request(
                request_id="release",
                num_tokens=size + 1,
                common_prefix_len=size + 1,
                max_tokens=1,
                block_size=size,
                do_remote_prefill=True,
            )
            assert release_req.kv_transfer_params is not None
            release_req.kv_transfer_params.update(
                {
                    "transfer_id": "xfer-release",
                    "remote_bootstrap_addr": "http://prefill:8998",
                    "remote_num_tokens": size,
                }
            )
            scheduler.add_request(release_req)
        else:
            release_req = _remote_prefill_request(1, size)
            scheduler.add_request(release_req)
            scheduler.finish_requests(
                release_req.request_id, RequestStatus.FINISHED_ABORTED
            )

        normal_req = _remote_prefill_request(2, size)
        scheduler.add_request(normal_req)
        scheduled = scheduler.schedule()
        metadata = scheduled.kv_connector_metadata
        assert isinstance(metadata, MooncakeConnectorMetadata)
        pulls = metadata.reqs_to_recv["my-engine-id"]
        assert set(pulls) == {release_req.request_id, normal_req.request_id}
        assert pulls[release_req.request_id].local_block_ids == []
        assert any(pulls[normal_req.request_id].local_block_ids)

        _drive_layerwise_pull(
            consumer,
            metadata,
            req_order=[release_req.request_id, normal_req.request_id],
            peer_layers=[list(names)],
        )

        results = consumer.get_transfer_results()
        assert results.finished_recving == {normal_req.request_id}
        assert results.failed_recving == set()
        assert consumer.get_block_ids_with_load_errors() == set()
        assert consumer.get_kv_connector_stats() is None
        assert not pulls[release_req.request_id].failed
        assert not pulls[normal_req.request_id].failed


@pytest.mark.asyncio
async def test_layerwise_tp_slice_preserves_page_stride():
    """Adjacent blocks each need the second half of the producer's KV heads."""
    name = "model.layers.0.self_attn"

    def spec(heads):
        return AttentionSpec(
            block_size=16, num_kv_heads=heads, head_size=8, dtype=torch.float16
        )

    with _layerwise_copy_worker(kv_role="kv_consumer", spec=spec(2)) as decoder:
        target = decoder.device_kv_caches[name]
        target.zero_()
        remote = msgspec.structs.replace(
            _copy_destination_metadata(decoder, [target], {"a": (5, 6)}),
            remote_tp_size=2,
            remote_tp_rank=1,
        )
    with _layerwise_copy_worker(spec=spec(4)) as producer:
        source = producer.device_kv_caches[name]
        for block in (1, 2):
            for head in range(4):
                source[block, head].fill_(10 * block + head)
        await producer.send_kv_to_decode(b"decode", AsyncMock(), remote)
        producer.process_decode_ready_requests()
        task = mooncake_connector.SendTask(
            "a",
            producer.requests_to_send["a"].destinations[remote.worker_key],
            name,
            mooncake_connector._BlockSlice((1, 2), (5, 6), 32),
        )
        producer._send_batch("decode:9000", (task,), torch.Event())
        assert torch.equal(target[5:7], source[1:3, 2:])


@pytest.mark.asyncio
@pytest.mark.parametrize("source_blocks", [(1, 2), (2, 1), (1, 3)])
@pytest.mark.parametrize(
    "block_outer", [False, True], ids=["layer-outer", "block-outer"]
)
async def test_layerwise_batch_copies_each_request_and_layer(
    source_blocks, block_outer
):
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")
    with _layerwise_copy_worker(names=names, block_outer=block_outer) as worker:
        sources = [worker.device_kv_caches[name] for name in names]
        # Placed as the sources are: a block-outer row holds every layer.
        destinations = list(_allocate_like(worker).values())
        for layer, source in enumerate(sources):
            for block in range(1, 5):
                source[block].fill_(10 * layer + block)
        remote = _copy_destination_metadata(
            worker, destinations, {"a": (5, 6), "b": (7, 8)}
        )
        await worker.send_kv_to_decode(b"decode", AsyncMock(), remote)
        worker.process_decode_ready_requests()
        tasks = tuple(
            mooncake_connector.SendTask(
                req_id,
                worker.requests_to_send[req_id].destinations[remote.worker_key],
                name,
                mooncake_connector._BlockSlice(
                    blocks, remote_blocks, 2 * worker.logical_block_size
                ),
            )
            for req_id, blocks, remote_blocks in (
                ("a", source_blocks, (5, 6)),
                ("b", (3, 4), (7, 8)),
            )
            for name in names
        )
        result = worker._send_batch("decode:9000", tasks, torch.Event())
        assert len(result.progress) == len(tasks)
        for source, destination in zip(sources, destinations):
            assert torch.equal(destination[5:7], source[list(source_blocks)])
            assert torch.equal(destination[7:9], source[3:5])
            assert not torch.any(destination[:5])
            assert not torch.any(destination[9:])


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [1, 2, 4, 8])
@pytest.mark.parametrize("array_api", [False, True], ids=["lists", "arrays"])
async def test_layerwise_interval_batches_layers_and_flushes_each_chunk(
    interval, array_api
):
    """Batch real copies across layers/requests, including a partial final batch."""
    names = tuple(f"model.layers.{i}.self_attn" for i in range(5))
    writes: list[tuple[int, ...]] = []
    with _layerwise_copy_worker(
        names=names,
        extra={"layerwise_transfer_interval": interval},
        writes=writes,
        array_api=array_api,
    ) as worker:
        sources = [worker.device_kv_caches[name] for name in names]
        destinations = [torch.zeros_like(source) for source in sources]
        remote = _copy_destination_metadata(
            worker, destinations, {"a": (5, 6), "b": (7, 8)}
        )
        await worker.send_kv_to_decode(b"decode", AsyncMock(), remote)
        size = worker.logical_block_size
        for chunk in (1, 2):
            writes.clear()
            metadata = MooncakeConnectorMetadata()
            metadata.requests = tuple(
                mooncake_connector.PushReqMeta(
                    req, req, (blocks,), chunk * size, 2 * size
                )
                for req, blocks in (("a", (1, 2)), ("b", (3, 4)))
            )
            worker.start_load_kv(metadata)
            for i, (name, source) in enumerate(zip(names, sources)):
                source[chunk].fill_(10 + i)
                source[chunk + 2].fill_(20 + i)
                worker.save_kv_layer(name)
                # A repeated hook must not count as another layer.
                if i == 0:
                    worker.save_kv_layer(name)
                worker._finish_pending_send(wait=True)
                assert len(writes) == (i + 1) // interval
                copied = ((i + 1) // interval) * interval
                for j, destination in enumerate(destinations):
                    expected = 10 + j if j < copied else 0
                    assert torch.all(destination[chunk + 4] == expected)
            worker.wait_for_save()
            worker._process_pending_transfers(wait=True)
            assert len(writes) == (len(names) + interval - 1) // interval
            for source, destination in zip(sources, destinations):
                assert torch.equal(destination[5 : 5 + chunk], source[1 : 1 + chunk])
                assert torch.equal(destination[7 : 7 + chunk], source[3 : 3 + chunk])
            assert sum(map(sum, writes)) == 2 * len(names) * sources[0][0].nbytes


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("interval", [None, 0, -1, True, 1.5, "4"])
def test_layerwise_rejects_invalid_transfer_interval(interval, role):
    config = _make_worker_vllm_config(
        role,
        {"transfer_mode": "layerwise", "layerwise_transfer_interval": interval},
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    with pytest.raises(ValueError, match="layerwise_transfer_interval"):
        MooncakeConnector(
            config, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix_delta", [-1, 0, 1])
@pytest.mark.parametrize("ready_before_start", [False, True])
@pytest.mark.parametrize("delayed_send", [False, True])
@pytest.mark.parametrize("windowed", [False, True])
async def test_layerwise_prefix_copy_waits_for_complete_blocks_and_destination(
    prefix_delta, ready_before_start, delayed_send, windowed
):
    manager_config = (
        SlidingWindowManager.config(sliding_window=17) if windowed else None
    )
    with _layerwise_copy_worker(manager_config=manager_config) as worker:
        name = worker.registered_regions[0].layer_name
        source = worker.device_kv_caches[name]
        destination = torch.zeros_like(source)
        source[1].fill_(7)
        remote = _copy_destination_metadata(worker, [destination], {"a": (3, 4)})
        socket = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
        if ready_before_start:
            await worker.send_kv_to_decode(b"decode", socket, remote)
        block_size = worker.logical_block_size
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta(
                "a",
                "a",
                ((1, 2),),
                2 * block_size,
                2 * block_size,
                num_computed_tokens=block_size + prefix_delta,
            ),
        )
        worker.start_load_kv(metadata)
        if not ready_before_start:
            assert not torch.any(destination)
            await worker.send_kv_to_decode(b"decode", socket, remote)
            worker._process_pending_transfers()
        worker._finish_pending_send(wait=True)
        expected_prefix = 7 if prefix_delta >= 0 and not windowed else 0
        assert torch.all(destination[3] == expected_prefix)
        assert not torch.any(destination[4])
        socket.send_multipart.assert_not_awaited()
        source[2].fill_(11)
        # An active prefill has no separate D-ready WRITE deadline.
        delay = mooncake_connector.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 61
        with patch.object(
            mooncake_connector.time,
            "monotonic",
            return_value=time.monotonic() + (delay if delayed_send else 0),
        ):
            worker.save_kv_layer(name)
            worker.wait_for_save()
            worker._process_pending_transfers(wait=True)
        assert torch.equal(destination[3:5], source[1:3])


@pytest.mark.asyncio
@pytest.mark.parametrize("p_scratch", [None, 0, 3], ids=["ring", "0-3", "3-3"])
async def test_layerwise_state_copy_waits_for_final_kv_and_excludes_scratch(p_scratch):
    if p_scratch is None:
        spec = None
        producer = consumer = CircularBufferManager.config()
    else:
        spec = MambaSpec(block_size=16, shapes=((8,),), dtypes=(torch.float16,))
        producer = MambaManager.config(num_speculative_blocks=p_scratch)
        consumer = MambaManager.config(num_speculative_blocks=3)
    source_blocks = (1, 2, 3, 4) if p_scratch else (1,)
    with (
        _layerwise_copy_worker(spec=spec, manager_config=producer) as worker,
        _layerwise_copy_worker(
            kv_role="kv_consumer", spec=spec, manager_config=consumer
        ) as decoder,
    ):
        size = worker.logical_block_size
        config = decoder.vllm_config
        config.cache_config.enable_prefix_caching = False
        cache = decoder.kv_cache_config
        scheduler = create_scheduler(config, cache.num_blocks, cache)
        request = _remote_prefill_request(1, size)
        scheduler.add_request(request)
        recv = scheduler.schedule().kv_connector_metadata
        assert isinstance(recv, MooncakeConnectorMetadata)
        (pulls,) = recv.reqs_to_recv.values()
        pull = pulls[request.request_id]
        blocks = scheduler.kv_cache_manager.get_blocks(request.request_id)
        state, *scratch = blocks.get_unhashed_block_ids_all_groups()[0]
        assert len(scratch) == (0 if p_scratch is None else 3)

        name = worker.registered_regions[0].layer_name
        source = worker.device_kv_caches[name]
        source[1].fill_(7)
        source[2:5].fill_(99)
        destination = decoder.device_kv_caches[name]
        destination.zero_()
        remote = decoder._build_pull_metadata(pulls, include_layout=True)
        socket = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
        await worker.send_kv_to_decode(b"decode", socket, remote)
        assert pull.local_block_ids == [[state]]
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta(
                "a",
                pull.transfer_id,
                (source_blocks,),
                pull.num_external_tokens,
                pull.num_external_tokens,
                num_computed_tokens=size,
            ),
        )
        worker.start_load_kv(metadata)
        worker._finish_pending_send(wait=True)
        assert not torch.any(destination)
        source[1].fill_(11)
        worker.save_kv_layer(name)
        worker.wait_for_save()
        worker._process_pending_transfers(wait=True)
        assert torch.equal(destination[state], source[1])
        assert not torch.any(destination[scratch])


@pytest.mark.parametrize(
    "shape,dtype", [((2, 4), torch.float16), ((8,), torch.bfloat16)]
)
def test_layerwise_rejects_different_mamba_states_of_equal_size(shape, dtype):
    local = MambaSpec(block_size=16, shapes=((8,),), dtypes=(torch.float16,))
    remote = MambaSpec(block_size=16, shapes=(shape,), dtypes=(dtype,))
    with (
        _layerwise_copy_worker(spec=local) as producer,
        _layerwise_copy_worker(kv_role="kv_consumer", spec=remote) as consumer,
    ):
        metadata = consumer._build_pull_metadata({}, include_layout=True)
        with pytest.raises(ValueError, match="Incompatible cache semantics"):
            producer._prepare_layerwise_regions(metadata)


@pytest.mark.asyncio
async def test_layerwise_reuses_slices_across_hooks_and_refreshes_next_forward():
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")
    with _layerwise_copy_worker(names=names) as worker:
        sources = [worker.device_kv_caches[name] for name in names]
        destinations = [torch.zeros_like(source) for source in sources]
        for source in sources:
            source[1].fill_(7)
            source[2].fill_(9)
            source[5].fill_(11)
        remote = _copy_destination_metadata(worker, destinations, {"a": (3, 4)})
        await worker.send_kv_to_decode(b"decode", AsyncMock(), remote)
        size = worker.logical_block_size
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta("a", "a", ((1, 2),), size, 2 * size),
        )
        worker.start_load_kv(metadata)
        worker.save_kv_layer(names[0])
        worker._finish_pending_send(wait=True)
        (first_slice,) = (
            value for value in worker.cached_block_slices.values() if value is not None
        )
        worker.save_kv_layer(names[1])
        worker._finish_pending_send(wait=True)
        (reused_slice,) = (
            value for value in worker.cached_block_slices.values() if value is not None
        )
        assert reused_slice is first_slice
        worker.wait_for_save()
        assert not worker.cached_block_slices
        worker._process_pending_transfers(wait=True)
        for destination in destinations:
            assert torch.all(destination[3] == 7)
            assert not torch.any(destination[4])

        # The next chunk uses a replacement block and must not reuse old IDs.
        metadata.requests = (
            mooncake_connector.PushReqMeta("a", "a", ((1, 5),), 2 * size, 2 * size),
        )
        worker.start_load_kv(metadata)
        for name in names:
            worker.save_kv_layer(name)
        worker.wait_for_save()
        assert not worker.cached_block_slices
        worker._process_pending_transfers(wait=True)
        for destination in destinations:
            assert torch.all(destination[3] == 7)
            assert torch.all(destination[4] == 11)


@pytest.mark.asyncio
async def test_layerwise_ready_at_bootstrap_publication_copies_registered_cache():
    with _layerwise_copy_worker(register=False) as worker:
        kv_caches = _allocate_like(worker)
        ((name, source),) = kv_caches.items()
        source.fill_(7)
        destination = torch.zeros_like(source)
        replies: queue.Queue[tuple[bytes, bytes]] = queue.Queue()
        socket = AsyncMock(send_multipart=AsyncMock(side_effect=replies.put))

        async def publish(url, json):
            remote = _copy_destination_metadata(worker, [destination], {"a": (3,)})
            await worker.send_kv_to_decode(b"decode", socket, remote)
            return httpx.Response(200, request=httpx.Request("POST", url))

        with patch.object(_BootstrapClientStub, "post", side_effect=publish):
            worker.register_kv_caches(kv_caches)
        count = worker.logical_block_size
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta("a", "a", ((1,),), count, count),
        )
        metadata.reqs_to_send["a"] = ("a", [[1]])
        worker.start_load_kv(metadata)
        worker.save_kv_layer(name)
        worker.wait_for_save()
        worker._process_pending_transfers(wait=True)
        assert worker.get_finished()[0] == {"a"}
        response = msgspec.msgpack.decode(
            replies.get(timeout=5)[1], type=MooncakeXferResponse
        )
        assert response.ok_reqs == ["a"]
        assert response.covered_layers == [name]
        assert torch.equal(destination[3], source[1])


@pytest.mark.parametrize("cancel", [False, True])
def test_layerwise_early_completion_releases_blocks_before_worker_retirement(cancel):
    """Early rank reports permit N+4 reuse without double-freeing cancellations."""
    config = _make_worker_vllm_config("kv_producer", {"transfer_mode": "layerwise"})
    config.parallel_config = ParallelConfig(tensor_parallel_size=2)
    config.scheduler_config.async_scheduling = True
    config.cache_config.enable_prefix_caching = False
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    scheduler = create_scheduler(config, num_blocks=2)
    aggregator = KVOutputAggregator(config.parallel_config.world_size)
    size = config.cache_config.block_size
    request = create_request(num_tokens=size, max_tokens=1, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = request.request_id
    scheduler.add_request(request)
    first = scheduler.schedule()  # N+1: final chunk.
    original_blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    waiting = create_request(num_tokens=size, max_tokens=1)
    scheduler.add_request(waiting)
    second = scheduler.schedule()  # N+2 precedes consumption of N+1.
    assert waiting.request_id not in second.num_scheduled_tokens
    if cancel:
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(
        first,
        aggregator.aggregate(
            [
                create_model_runner_output(
                    [request], finished_sending={request.request_id}
                ),
                create_model_runner_output([request]),
            ]
        ),
    )
    assert request.request_id in scheduler.requests  # One rank is insufficient.
    third = scheduler.schedule()  # N+3 carries the normal retirement metadata.
    assert isinstance(third.kv_connector_metadata, MooncakeConnectorMetadata)
    if cancel:
        assert third.kv_connector_metadata.aborted_reqs == {
            request.request_id: request.request_id
        }
    else:
        assert request.request_id in third.kv_connector_metadata.reqs_to_send
    assert waiting.request_id not in third.num_scheduled_tokens
    # The existing executor aggregator joins reports arriving in different steps.
    scheduler.update_from_output(
        second,
        aggregator.aggregate(
            [
                create_model_runner_output([]),
                create_model_runner_output([], finished_sending={request.request_id}),
            ]
        ),
    )
    assert request.request_id not in scheduler.requests
    fourth = scheduler.schedule()
    assert waiting.request_id in fourth.num_scheduled_tokens
    assert (
        scheduler.kv_cache_manager.get_block_ids(waiting.request_id) == original_blocks
    )
    scheduler.update_from_output(
        third,
        create_model_runner_output(
            [waiting] if waiting.request_id in third.num_scheduled_tokens else [],
            finished_sending={request.request_id},
        ),
    )  # Late retirement must not free the same request a second time.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warm_prefix", "write_status"), [(False, 0), (True, 0), (False, -1)]
)
@pytest.mark.parametrize("interval", [1, 4])
async def test_layerwise_finished_prefill_drains_late_ready(
    warm_prefix, write_status, interval
):
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")
    with _layerwise_copy_worker(
        names=names, extra={"layerwise_transfer_interval": interval}
    ) as worker:
        config = worker.vllm_config
        config.scheduler_config.async_scheduling = False
        scheduler = create_scheduler(
            config, num_blocks=64, kv_cache_config=worker.kv_cache_config
        )
        size = worker.logical_block_size
        if warm_prefix:
            warm = create_request(
                num_tokens=2 * size,
                common_prefix_len=2 * size,
                max_tokens=1,
                block_size=size,
            )
            scheduler.add_request(warm)
            scheduled = scheduler.schedule()
            scheduler.update_from_output(scheduled, create_model_runner_output([warm]))
        request = create_request(
            num_tokens=2 * size,
            common_prefix_len=2 * size,
            max_tokens=1,
            block_size=size,
            do_remote_decode=True,
        )
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["transfer_id"] = request.request_id
        scheduler.add_request(request)
        scheduled = scheduler.schedule()
        metadata = scheduled.kv_connector_metadata
        assert isinstance(metadata, MooncakeConnectorMetadata)
        (snapshot,) = metadata.requests
        assert snapshot.num_computed_tokens == (size if warm_prefix else 0)
        blocks = list(snapshot.block_ids[0])
        sources = [worker.device_kv_caches[name] for name in names]
        destinations = [torch.zeros_like(source) for source in sources]
        for layer, source in enumerate(sources):
            source[blocks] = layer + 7
        worker.start_load_kv(metadata)
        for name in names:
            worker.save_kv_layer(name)
        worker.wait_for_save()
        worker._process_pending_transfers(wait=True)
        scheduler.update_from_output(scheduled, create_model_runner_output([request]))
        assert scheduler.has_requests()
        empty = scheduler.schedule()
        assert empty.total_num_scheduled_tokens == 0
        worker.start_load_kv(empty.kv_connector_metadata)
        assert worker.get_finished()[0] is None
        scheduler.update_from_output(empty, create_model_runner_output([]))
        assert scheduler.has_requests()

        replies: queue.Queue[tuple[bytes, bytes]] = queue.Queue()
        socket = AsyncMock(send_multipart=AsyncMock(side_effect=replies.put))
        remote = _copy_destination_metadata(
            worker, destinations, {request.request_id: (3, 4)}
        )
        await worker.send_kv_to_decode(b"decode", socket, remote)
        empty = scheduler.schedule()
        assert empty.total_num_scheduled_tokens == 0
        with (
            (
                patch.object(
                    worker.transfer_backend.engine,
                    "batch_transfer_sync_write",
                    return_value=write_status,
                )
                if write_status
                else contextlib.nullcontext()
            ),
            (
                pytest.raises(RuntimeError, match="DMA drain is unconfirmed")
                if write_status
                else contextlib.nullcontext()
            ),
        ):
            worker.start_load_kv(empty.kv_connector_metadata)
            worker._process_pending_transfers(wait=True)
        if write_status:
            assert replies.empty()
            assert request.request_id in worker.requests_to_send
            assert scheduler.has_requests()
            assert all(not torch.any(dest) for dest in destinations)
            return
        finished, _ = worker.get_finished()
        assert finished == {request.request_id}
        response = msgspec.msgpack.decode(
            replies.get(timeout=5)[1], type=MooncakeXferResponse
        )
        assert response.status == MooncakeXferResponseStatus.FINISH
        assert response.ok_reqs == [request.request_id]
        assert response.covered_layers == list(names)
        for source, destination in zip(sources, destinations):
            assert torch.equal(destination[3:5], source[blocks])
        scheduler.update_from_output(
            empty, create_model_runner_output([], finished_sending=finished)
        )
        assert not scheduler.has_requests()


@pytest.mark.parametrize(
    ("role", "graph", "error"),
    [
        ("kv_both", CUDAGraphMode.NONE, "fixed kv_role"),
        ("kv_producer", CUDAGraphMode.FULL, "cannot use FULL"),
    ],
)
def test_layerwise_rejects_unsupported_execution_mode(role, graph, error):
    config = _make_worker_vllm_config(role, {"transfer_mode": "layerwise"})
    config.compilation_config.cudagraph_mode = graph
    with pytest.raises(ValueError, match=error):
        MooncakeConnector(
            config, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,needs_draft,error",
    [(0, False, "same transfer_mode"), (1, True, "same drafter")],
)
async def test_layerwise_rejects_incompatible_handshake_before_copy(
    version, needs_draft, error
):
    with _layerwise_copy_worker() as worker:
        source = next(iter(worker.device_kv_caches.values()))
        destination = torch.zeros_like(source)
        remote = _copy_destination_metadata(worker, [destination], {"a": (3,)})
        remote = msgspec.structs.replace(
            remote, protocol_version=version, requires_draft_context_kv=needs_draft
        )
        with pytest.raises(ValueError, match=error):
            await worker.send_kv_to_decode(b"decode", AsyncMock(), remote)
        assert not torch.any(destination)


@pytest.mark.asyncio
@pytest.mark.parametrize("complete_before_seal", [False, True])
async def test_layerwise_ack_without_another_model_thread_poll(complete_before_seal):
    entered, release, acknowledged = Event(), Event(), Event()
    responses = []

    def before_copy(sources):
        entered.set()
        assert release.wait(10)

    async def receive_ack(parts):
        responses.append(msgspec.msgpack.decode(parts[1], type=MooncakeXferResponse))
        acknowledged.set()

    with _layerwise_copy_worker(before_copy=before_copy) as worker:
        name = worker.registered_regions[0].layer_name
        source = worker.device_kv_caches[name]
        source[1].fill_(11)
        destination = torch.zeros_like(source)
        remote = _copy_destination_metadata(worker, [destination], {"a": (3,)})
        sock = AsyncMock()
        sock.send_multipart.side_effect = receive_ack
        await worker.send_kv_to_decode(b"decode", sock, remote)
        size = worker.logical_block_size
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta("a", "a", ((1,),), size, size),
        )
        worker.start_load_kv(metadata)
        try:
            worker.save_kv_layer(name)
            assert entered.wait(10)
            if complete_before_seal:
                release.set()
                for _, future in worker._pending_sends:
                    future.result(timeout=10)
                assert not acknowledged.is_set()
            worker.wait_for_save()
            if not complete_before_seal:
                assert not acknowledged.is_set()
                release.set()
            # No get_finished(), next step, or subsequent layer hook.
            assert acknowledged.wait(10)
            assert len(responses) == 1
            assert responses[0].ok_reqs == ["a"]
            assert responses[0].err_reqs is None
            assert torch.all(destination[3] == 11)
        finally:
            release.set()


@pytest.mark.asyncio
async def test_async_layerwise_completes_unrelated_request_without_duplicate_sends():
    entered, release = Event(), Event()
    blocked_sources: list[int] = []
    names = ("model.layers.0.self_attn", "model.layers.1.self_attn")

    def before_copy(sources):
        if int(sources[0]) == blocked_address:
            blocked_sources.append(int(sources[0]))
            entered.set()
            assert release.wait(10), "test did not release the transport"

    with _layerwise_copy_worker(
        names=names,
        before_copy=before_copy,
    ) as worker:
        sources = [worker.device_kv_caches[name] for name in names]
        blocked_address = sources[0][1].data_ptr()
        destinations = [torch.zeros_like(source) for source in sources]
        for source in sources:
            source[1].fill_(11)
            source[2].fill_(22)
        remote = _copy_destination_metadata(
            worker, destinations, {"a": (3,), "b": (4,)}
        )
        await worker.send_kv_to_decode(b"decode", AsyncMock(), remote)
        size = worker.logical_block_size
        try:
            for req_id, block in (("a", 1), ("b", 2)):
                metadata = MooncakeConnectorMetadata()
                metadata.requests = (
                    mooncake_connector.PushReqMeta(
                        req_id, req_id, ((block,),), size, size
                    ),
                )
                worker.start_load_kv(metadata)
                worker.save_kv_layer(names[0])
                if req_id == "a":
                    assert entered.wait(10)
                    # Repeating a hook must not enqueue the same source range.
                    worker.save_kv_layer(names[0])
                worker.save_kv_layer(names[1])
                worker.wait_for_save()
            # Await only b's actual transport results, leaving a blocked.
            for tasks, future in tuple(worker._pending_sends):
                if any(task.transfer_id == "b" for task in tasks):
                    future.result(timeout=10)
            assert worker.get_finished()[0] == {"b"}
            assert worker.get_finished()[0] is None
            metadata = MooncakeConnectorMetadata()
            metadata.reqs_to_send = {"a": ("a", [[1]]), "b": ("b", [[2]])}
            metadata.finished_req_ids = {"a", "b"}
            worker.start_load_kv(metadata)
            assert worker.get_finished()[0] is None
            assert "b" not in worker.requests_to_send
            assert "a" in worker.requests_to_send
            assert blocked_sources == [blocked_address]
            assert not torch.any(destinations[0][3])
            for destination in destinations:
                assert torch.all(destination[4] == 22)
        finally:
            release.set()
        worker._process_pending_transfers(wait=True)
        assert worker.get_finished()[0] == {"a"}
        for destination in destinations:
            assert torch.all(destination[3] == 11)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_notice", ["reqs_not_processed", "finished_req_ids"])
async def test_async_layerwise_cancellation_drains_recurrent_send_before_reuse(
    cancel_notice,
):
    entered, release, fence_entered, overwritten = Event(), Event(), Event(), Event()

    def before_copy(sources):
        entered.set()
        assert release.wait(10), "test did not release the transport"

    spec = MambaSpec(block_size=16, shapes=((8,),), dtypes=(torch.float16,))
    with _layerwise_copy_worker(
        spec=spec,
        manager_config=MambaManager.config(),
        before_copy=before_copy,
    ) as worker:
        name = worker.registered_regions[0].layer_name
        source = worker.device_kv_caches[name]
        source[1].fill_(11)
        destination = torch.zeros_like(source)
        remote = _copy_destination_metadata(worker, [destination], {"a": (3,)})
        replies: queue.Queue[tuple[bytes, bytes]] = queue.Queue()
        socket = AsyncMock(send_multipart=AsyncMock(side_effect=replies.put))
        await worker.send_kv_to_decode(b"decode", socket, remote)
        size = worker.logical_block_size
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta("a", "a", ((1,),), size, 2 * size),
        )
        worker.start_load_kv(metadata)
        worker.save_kv_layer(name)
        worker.wait_for_save()
        assert not worker._pending_sends  # No intermediate Mamba state transfer.
        metadata = MooncakeConnectorMetadata()
        metadata.requests = (
            mooncake_connector.PushReqMeta(
                "a", "a", ((1,),), 2 * size, 2 * size, num_computed_tokens=size
            ),
        )
        worker.start_load_kv(metadata)
        worker.save_kv_layer(name)
        worker.wait_for_save()
        next_step = MooncakeConnectorMetadata()
        getattr(next_step, cancel_notice).add("a")
        next_step.aborted_reqs = {"a": "a"}

        def overwrite():
            fence_entered.set()
            worker.start_load_kv(next_step)
            source[1].fill_(99)
            overwritten.set()

        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                assert entered.wait(10)
                future = executor.submit(overwrite)
                assert fence_entered.wait(10)
                assert not overwritten.wait(0.1)
                assert replies.empty()
            finally:
                release.set()
            future.result(timeout=10)
        assert torch.all(destination[3] == 11)
        assert torch.all(source[1] == 99)
        response = msgspec.msgpack.decode(
            replies.get(timeout=5)[1], type=MooncakeXferResponse
        )
        assert response.err_reqs == ["a"]
        assert response.ok_reqs is None
        assert "a" not in worker.requests_to_send
        assert worker.get_finished()[0] == {"a"}
        assert worker.get_finished()[0] is None


def test_layerwise_rejects_preemption_before_dispatch():
    config = _make_worker_vllm_config("kv_producer", {"transfer_mode": "layerwise"})
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.scheduler_config.async_scheduling = False
    scheduler = create_scheduler(config)
    request = create_request(num_tokens=32, max_tokens=1, do_remote_decode=True)
    scheduler.add_request(request)
    scheduler.schedule()
    scheduler.reset_prefix_cache(reset_running_requests=True)
    with pytest.raises(RuntimeError, match="preemption recovery"):
        scheduler.schedule()


@pytest.mark.parametrize("phase", ["absent", "prefill_only", "ready_only", "completed"])
@pytest.mark.asyncio
async def test_layerwise_cancel_without_pending_send_releases_once(phase):
    with _layerwise_copy_worker() as worker:
        name = worker.registered_regions[0].layer_name
        source = worker.device_kv_caches[name]
        source[1].fill_(11)
        destination = torch.zeros_like(source)
        remote = _copy_destination_metadata(worker, [destination], {"a": (3,)})
        replies: queue.Queue[tuple[bytes, bytes]] = queue.Queue()
        socket = AsyncMock(send_multipart=AsyncMock(side_effect=replies.put))
        if phase in ("ready_only", "completed"):
            await worker.send_kv_to_decode(b"decode", socket, remote)
        if phase in ("prefill_only", "completed"):
            size = worker.logical_block_size
            metadata = MooncakeConnectorMetadata()
            metadata.requests = (
                mooncake_connector.PushReqMeta("a", "a", ((1,),), size, size),
            )
            worker.start_load_kv(metadata)
            worker.save_kv_layer(name)
            worker.wait_for_save()
        if phase == "completed":
            worker._process_pending_transfers(wait=True)
            assert worker.get_finished()[0] == {"a"}
            response = msgspec.msgpack.decode(
                replies.get(timeout=5)[1], type=MooncakeXferResponse
            )
            assert response.ok_reqs == ["a"]
        aborted = MooncakeConnectorMetadata()
        aborted.aborted_reqs = {"a": "a"}
        worker.start_load_kv(aborted)
        assert worker.get_finished()[0] == (None if phase == "completed" else {"a"})
        assert worker.get_finished()[0] is None
        if phase != "completed":
            # A D-ready arriving after cancellation must not revive the transfer.
            if phase in ("absent", "prefill_only"):
                await worker.send_kv_to_decode(b"decode", socket, remote)
                worker.start_load_kv(MooncakeConnectorMetadata())
            response = msgspec.msgpack.decode(
                replies.get(timeout=5)[1], type=MooncakeXferResponse
            )
            assert response.err_reqs == ["a"]
            assert not torch.any(destination)
            assert worker.get_finished()[0] is None


@pytest.mark.parametrize(
    ("num_ranks", "early_ranks"),
    [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (4, 1), (4, 3), (4, 4)],
)
def test_layerwise_cancel_joins_early_and_late_rank_completions(num_ranks, early_ranks):
    """Retain until every rank finishes, without requiring a duplicate report."""
    config = _make_worker_vllm_config("kv_producer", {"transfer_mode": "layerwise"})
    config.parallel_config = ParallelConfig(tensor_parallel_size=num_ranks)
    config.scheduler_config.async_scheduling = True
    config.cache_config.enable_prefix_caching = False
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    scheduler = create_scheduler(config, num_blocks=2)
    size = config.cache_config.block_size
    request = create_request(num_tokens=size, max_tokens=1, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = request.request_id
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    original_blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    aggregator = KVOutputAggregator(num_ranks)
    completed = aggregator.aggregate(
        [
            create_model_runner_output(
                [],
                finished_sending={request.request_id} if rank < early_ranks else None,
            )
            for rank in range(num_ranks)
        ]
    )
    assert completed is not None and completed.kv_connector_output is not None
    assert scheduler.connector is not None
    scheduler.connector.update_connector_output(completed.kv_connector_output)
    assert not completed.kv_connector_output.finished_sending
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    if early_ranks == num_ranks:
        assert request.request_id not in scheduler.requests
    else:
        assert request.request_id in scheduler.requests
        assert scheduler.kv_cache_manager.get_block_ids(request.request_id) == (
            original_blocks
        )
    # A single-process no-forward result omits an empty connector output.
    empty = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
    assert empty.kv_connector_output is None
    scheduler.update_from_output(scheduled, empty)
    aborted_step = scheduler.schedule()
    assert aborted_step.total_num_scheduled_tokens == 0
    if early_ranks < num_ranks:
        assert request.request_id in scheduler.requests
        completed = aggregator.aggregate(
            [
                create_model_runner_output(
                    [],
                    finished_sending={request.request_id}
                    if rank >= early_ranks
                    else None,
                )
                for rank in range(num_ranks)
            ]
        )
        assert completed is not None
        scheduler.update_from_output(aborted_step, completed)
    else:
        scheduler.update_from_output(aborted_step, empty)
    assert request.request_id not in scheduler.requests
    waiting = create_request(num_tokens=size, max_tokens=1)
    scheduler.add_request(waiting)
    next_step = scheduler.schedule()
    assert waiting.request_id in next_step.num_scheduled_tokens
    assert (
        scheduler.kv_cache_manager.get_block_ids(waiting.request_id) == original_blocks
    )


@pytest.mark.parametrize("mode", ["request", "layerwise"])
@pytest.mark.parametrize("complete_before_abort", [False, True])
def test_decode_abort_retains_blocks_until_all_ranks_finish(
    mode, complete_before_abort
):
    config = _make_worker_vllm_config("kv_consumer", {"transfer_mode": mode})
    config.parallel_config = ParallelConfig(tensor_parallel_size=2)
    config.scheduler_config.async_scheduling = False
    config.cache_config.enable_prefix_caching = False
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    scheduler = create_scheduler(config)
    request = _remote_prefill_request(100, config.cache_config.block_size)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    original_blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    aggregator = KVOutputAggregator(2)

    def report(rank):
        output = aggregator.aggregate(
            [
                create_model_runner_output(
                    [], finished_recving={request.request_id} if i == rank else None
                )
                for i in range(2)
            ]
        )
        assert output is not None
        step = scheduled if rank == 0 else scheduler.schedule()
        scheduler.update_from_output(step, output)

    report(0)
    if complete_before_abort:
        report(1)
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    if not complete_before_abort:
        assert request.request_id in scheduler._aborted_kv_loads
        assert scheduler.kv_cache_manager.get_block_ids(request.request_id) == (
            original_blocks
        )
        report(1)
    assert request.request_id not in scheduler.requests
    assert request.request_id not in scheduler._aborted_kv_loads


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_layerwise_rejects_hisparse(role):
    config = _make_worker_vllm_config(role, {"transfer_mode": "layerwise"})
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    cache = _make_test_kv_cache_config()
    cache.hisparse_host_num_blocks = 64
    with pytest.raises(ValueError, match="HiSparse"):
        MooncakeConnector(config, KVConnectorRole.SCHEDULER, cache)


def test_layerwise_validates_kernel_split_on_remapped_remote_group():
    """Layerwise checks splits using each layer's original remote group index."""
    name = "model.layers.0.self_attn"
    with _layerwise_copy_worker(names=(name,)) as worker:
        destination = torch.zeros_like(worker.device_kv_caches[name])
        remote = _copy_destination_metadata(worker, [destination], {"a": (1,)})
        # Peer places the layer in group 1 while local places it in group 0.
        remapped_ok = msgspec.structs.replace(
            remote,
            regions=[msgspec.structs.replace(remote.regions[0], group_index=1)],
            physical_blocks_per_group=[2, 1],
        )
        layers = worker._prepare_layerwise_regions(remapped_ok)
        assert layers[name].remote_group == 1

        remapped_mismatch = msgspec.structs.replace(
            remapped_ok, physical_blocks_per_group=[1, 2]
        )
        with pytest.raises(ValueError, match="kernel block splits"):
            worker._prepare_layerwise_regions(remapped_mismatch)
