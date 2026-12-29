# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import msgspec
import msgspec.msgpack
import prometheus_client
import pytest
import torch
import zmq
from tqdm import tqdm
from transformers import Qwen3MoeConfig

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVEventsConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_events import BlockStored, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.metrics.reader import Counter, Gauge

# The offloaded block size must stay a whole number of GPU blocks.
CPU_BLOCK_SIZES: int
if current_platform.is_xpu():
    CPU_BLOCK_SIZES = 64
elif current_platform.is_rocm():
    # ROCM_AITER_UNIFIED_ATTN prefers 64-token GPU blocks, so 192 covers both that
    # and the 16-token default.
    CPU_BLOCK_SIZES = 192
else:
    # A multiple of the 64-token default (and of any smaller backend-preferred
    # size such as 16 or 32).
    CPU_BLOCK_SIZES = 192

_ATTN_BACKENDS: list[str] = []
if current_platform.is_cuda():
    _ATTN_BACKENDS = ["FLASH_ATTN", "FLASHINFER", "TRITON_ATTN"]
elif current_platform.is_rocm():
    from vllm._aiter_ops import is_aiter_found_and_supported

    _ATTN_BACKENDS = ["TRITON_ATTN"]
    if is_aiter_found_and_supported():
        _ATTN_BACKENDS.append("ROCM_AITER_UNIFIED_ATTN")
elif current_platform.is_xpu():
    _ATTN_BACKENDS = ["FLASH_ATTN", "TRITON_ATTN"]

# (model, attn_backend | None, block_size | None, uses_hma)
#
# - Llama: tested with each attention backend and a custom block_size.
# - Gemma-3: HMA (sliding window + full attention), default backend.
# - Mamba2-130m: HMA (attention-free, acts like sliding_window=1),
#   default backend.  Prefix caching must be force-enabled.
# - Falcon-H1-0.5B-Instruct: HMA (parallel SSM/attention in every layer).
#   After page-size unification the mamba and attention groups have
#   different block sizes.
MODEL_PARAMS: list[tuple[str, str | None, int | None, bool]] = [
    ("meta-llama/Llama-3.2-1B-Instruct", backend, CPU_BLOCK_SIZES, False)
    for backend in _ATTN_BACKENDS
]
if current_platform.is_cuda_alike():
    MODEL_PARAMS += [
        ("google/gemma-3-1b-it", None, CPU_BLOCK_SIZES, True),
        ("vllm/mamba2-130m-hf", None, CPU_BLOCK_SIZES, True),
        # Falcon-H1: parallel hybrid (every layer has both attention and SSM).
        # The mamba and attention groups end up with different GPU block sizes
        # after page-size unification, so we leave cpu_block_size=None
        # (blocks_per_chunk stays 1).
        ("tiiuae/Falcon-H1-0.5B-Instruct", None, None, True),
    ]

# Maximum time (seconds) to wait for the async CPU offload transfer
# to complete before giving up.
_RESET_CACHE_TIMEOUT = 30 if current_platform.is_rocm() else 10

# ZMQ poll timeout (ms) for the first event.
_FIRST_EVENT_POLL_MS = 10_000 if current_platform.is_rocm() else 1000

# Hard ceiling (seconds) on how long get_new_cpu_stored_events may loop,
# to prevent hangs if non-CPU events keep arriving indefinitely.
_EVENT_DRAIN_TIMEOUT = 60


def _assert_gdn_native_state(actual, shards, tp, rank):
    """Compare native channels/heads, independently of canonical copy offsets."""
    assert 0 <= rank < tp
    assert shards and all(set(shard) == set(actual) for shard in shards)
    checked_bytes = 0
    for name, value in actual.items():
        parts = [shard[name] for shard in shards]
        assert all(part.dtype == value.dtype for part in parts), name
        full = torch.cat(parts, dim=0)
        assert full.shape[0] % tp == 0, name
        expected = full.chunk(tp, dim=0)[rank]
        assert value.shape == expected.shape, name
        left = value.contiguous().view(torch.uint8)
        right = expected.contiguous().view(torch.uint8)
        assert torch.equal(left, right), name
        checked_bytes += left.numel()
    return checked_bytes


class _GDNStateOracle:
    """Test-only native pre-store snapshots and post-completion byte checks."""

    vllm_config: VllmConfig

    def gdn_oracle_records(self):
        return self._gdn_records

    def init_worker_extension(self):
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention.attention import Attention
        from vllm.model_executor.layers.mamba.abstract import MambaBase
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        directory = Path(os.environ["VLLM_TEST_GDN_ORACLE_DIR"])
        source_tp = int(os.environ["VLLM_TEST_GDN_SOURCE_TP"])
        tp = self.vllm_config.parallel_config.tensor_parallel_size
        rank = self.vllm_config.parallel_config.rank
        self._gdn_records: list[dict] = []
        modules = {}

        def snapshot(worker, group, block):
            if not modules:
                assert worker.spec.config.recurrent_schema.format == "gdn-ds-v1"
                assert worker.spec.blocks_per_chunk == 1
                for cls in (MambaBase, Attention):
                    modules.update(get_layers_from_vllm_config(self.vllm_config, cls))
            values = {}
            for name in worker.kv_cache_config.kv_cache_groups[group].layer_names:
                layer = modules[name]
                if isinstance(layer, MambaBase):
                    conv, temporal = layer.kv_cache
                    q, v = layer.key_dim // tp, layer.value_dim // tp
                    assert conv.shape[1:] == (2 * q + v, 3)
                    assert temporal.shape[1:] == (
                        layer.num_v_heads // tp,
                        layer.head_v_dim,
                        layer.head_k_dim,
                    )
                    pieces = dict(zip(("Q", "K", "V"), conv[block].split((q, q, v))))
                    pieces["S"] = temporal[block]
                else:
                    cache = layer.kv_cache
                    assert cache.ndim == 4 and cache.shape[2] == 1024
                    key, value = cache[block].chunk(2, dim=-1)
                    pieces = {"AK": key, "AV": value}
                # Only diagnostic host reads are exempt, never production calls.
                with gpu_sync_allowed():
                    values.update(
                        {
                            f"{name}::{k}": v.detach().cpu().contiguous()
                            for k, v in pieces.items()
                        }
                    )
            return values

        def entries(gpu, cpu):
            assert sum(gpu.group_sizes) == len(gpu.block_ids) == len(cpu.block_ids)
            offset = 0
            for group, count in enumerate(gpu.group_sizes):
                for i in range(count):
                    yield (
                        group,
                        int(gpu.block_indices[group]) + i,
                        int(gpu.block_ids[offset + i]),
                        int(cpu.block_ids[offset + i]),
                    )
                offset += count

        # Observe the connector jobs before their native block IDs are
        # resolved to device pointers. Each process runs exactly one engine.
        original_store = OffloadingConnectorWorker.prepare_store_kv

        def store(worker, metadata):
            for job_id, job in metadata.store_jobs.items():
                for group, logical, block, slot in entries(job.src_spec, job.dst_spec):
                    filename = f"g{group}-b{logical}-j{job_id}-r{rank}.pt"
                    torch.save(snapshot(worker, group, block), directory / filename)
                    self._gdn_records.append(
                        dict(
                            rank=rank,
                            group=group,
                            logical=logical,
                            slot=slot,
                            file=filename,
                        )
                    )
            return original_store(worker, metadata)

        if not source_tp:
            OffloadingConnectorWorker.prepare_store_kv = store
            return

        provider = json.loads((directory / "provider.json").read_text())
        pending = {}
        original_start = OffloadingConnectorWorker.start_kv_transfers
        original_finish = OffloadingConnectorWorker.build_connector_worker_meta

        def start(worker, metadata):
            pending.update(metadata.load_jobs)
            return original_start(worker, metadata)

        def finish(worker):
            completed = original_finish(worker)
            if completed is None:
                return None
            assert not completed.failed_jobs
            for job_id in completed.completed_jobs:
                job = pending.pop(job_id, None)
                if job is None:
                    continue
                for group, logical, block, slot in entries(job.dst_spec, job.src_spec):
                    key = (directory / f"load-slot{slot}.key").read_text()
                    reference = provider[key]
                    assert (reference["group"], reference["logical"]) == (
                        group,
                        logical,
                    )
                    assert len(reference["files"]) == source_tp
                    shards = [
                        torch.load(directory / f, weights_only=True)
                        for f in reference["files"]
                    ]
                    actual = snapshot(worker, group, block)
                    size = _assert_gdn_native_state(actual, shards, tp, rank)
                    self._gdn_records.append(
                        dict(
                            key=key,
                            group=group,
                            bytes=size,
                            components=sorted(
                                {name.rsplit("::", 1)[1] for name in actual}
                            ),
                        )
                    )
            return completed

        OffloadingConnectorWorker.start_kv_transfers = start
        OffloadingConnectorWorker.build_connector_worker_meta = finish


@pytest.mark.cpu_test
@pytest.mark.parametrize("source_tp,target_tp", [(1, 2), (2, 1), (2, 4), (4, 2)])
@pytest.mark.parametrize("conv_dtype", [torch.bfloat16, torch.float16])
def test_gdn_canonical_fs_cross_tp_oracle(source_tp, target_tp, conv_dtype):
    """Distinct native markers catch matching-but-wrong canonical permutations."""
    full = {}
    for i, (name, shape) in enumerate(
        [
            ("Q", (8, 3)),
            ("K", (8, 3)),
            ("V", (16, 3)),
            ("S", (8, 4, 2)),
            ("AK", (4, 11, 6)),
            ("AV", (4, 11, 6)),
        ]
    ):
        dtype = torch.float32 if name == "S" else conv_dtype
        full[name] = (
            torch.arange(torch.tensor(shape).prod()).reshape(shape) % 29 + 32 * i
        ).to(dtype)
    shards = [
        {k: v.chunk(source_tp)[r] for k, v in full.items()} for r in range(source_tp)
    ]
    for rank in range(target_tp):
        actual = {k: v.chunk(target_tp)[rank].clone() for k, v in full.items()}
        expected_bytes = sum(v.numel() * v.element_size() for v in actual.values())
        assert (
            _assert_gdn_native_state(actual, shards, target_tp, rank) == expected_bytes
        )
        for mutation in (
            dict(actual, Q=actual["K"], K=actual["Q"]),
            dict(actual, S=actual["S"].roll(1, 0)),
            dict(actual, AK=actual["AV"], AV=actual["AK"]),
        ):
            with pytest.raises(AssertionError):
                _assert_gdn_native_state(mutation, shards, target_tp, rank)
    if source_tp > 1:
        packed = torch.cat([torch.cat([s[k] for k in ("Q", "K", "V")]) for s in shards])
        wrong = dict(full, **dict(zip(("Q", "K", "V"), packed.split((8, 8, 16)))))
        with pytest.raises(AssertionError):
            _assert_gdn_native_state(wrong, shards, 1, 0)


def _gdn_fs_model_case(tmp_path, tp, source_tp):
    """Run in a fresh process so no producer GPU/primary cache can survive."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.kv_offload.base import get_offload_group_idx
    from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
    from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker

    directory = Path(tmp_path)
    os.environ["VLLM_TEST_GDN_ORACLE_DIR"] = tmp_path
    os.environ["VLLM_TEST_GDN_SOURCE_TP"] = str(source_tp)
    model = os.environ.get("VLLM_TEST_GDN_MODEL", "Qwen/Qwen3.5-0.8B")
    revision = (
        "2fc06364715b967f1860aea9cf38778875588b17"
        if model == "Qwen/Qwen3.5-0.8B"
        else None
    )
    llm = LLM(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        distributed_executor_backend="mp",
        worker_extension_cls=(
            "tests.v1.kv_connector.unit.test_offloading_connector._GDNStateOracle"
        ),
        max_model_len=4096,
        max_num_seqs=1,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.25,
        block_size=1024,
        prefix_match_unit=16,
        enable_prefix_caching=True,
        mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        attention_config={"backend": "FLASH_ATTN"},
        gdn_prefill_backend="triton",
        enable_flashinfer_autotune=False,
        async_scheduling=False,
        enforce_eager=True,
        disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "TieringOffloadingSpec",
                "canonical_layout": True,
                "cpu_bytes_to_use": 1 << 30,
                "blocks_per_chunk": 1,
                "secondary_tiers": [
                    {
                        "type": "fs",
                        "root_dir": str(directory / "shared"),
                        "n_read_threads": 2,
                        "n_write_threads": 2,
                    }
                ],
            },
        ),
    )
    patches = pytest.MonkeyPatch()
    try:
        engine = llm.llm_engine
        client = engine.engine_core
        assert isinstance(client, InprocClient)
        core = client.engine_core
        connector = core.scheduler.get_kv_connector()
        assert isinstance(connector, OffloadingConnector)
        manager = connector.scheduler.manager
        assert isinstance(manager, TieringOffloadingManager)
        (tier,) = manager.secondary_tiers
        assert isinstance(tier, FileSystemTierManager)
        fs_records = []
        original_finish = TieringMetricsTracker.on_job_finished

        # The manager pairs each FS result with its job here, before a
        # promoted slot becomes readable by the worker.
        def finish(tracker, metadata, result):
            job = metadata.transfer_job
            assert result.success and job.is_promotion == bool(source_tp)
            assert result.transfer_bytes == tier.block_size_bytes * len(job.keys)
            for key, slot in zip(job.keys, job.chunk_ids, strict=True):
                group = get_offload_group_idx(key)
                fs_records.append(dict(key=key.hex(), slot=int(slot), group=group))
                if job.is_promotion:
                    (directory / f"load-slot{slot}.key").write_text(key.hex())
            original_finish(tracker, metadata, result)

        patches.setattr(TieringMetricsTracker, "on_job_finished", finish)
        result = llm.generate(
            [TokensPrompt(prompt_token_ids=[785 + i % 97 for i in range(2049)])],
            SamplingParams(
                temperature=0,
                max_tokens=64,
                ignore_eos=True,
                extra_args={
                    "kv_transfer_params": {"max_offload_tokens": 0}
                    if source_tp
                    else {"max_load_tokens": 0}
                },
            ),
            use_tqdm=False,
        )[0]

        def drained():
            if not core.scheduler.has_requests() and not core.batch_queue:
                return True
            engine.step()
            return False

        _poll_until(drained, 30, "GDN filesystem transfers")
        with manager.lock:
            assert not manager.has_pending_work()
        oracle = llm.collective_rpc("gdn_oracle_records")
        if not source_tp:
            provider = {}
            for event in fs_records:
                records = [
                    [
                        r
                        for r in per_rank
                        if (r["slot"], r["group"]) == (event["slot"], event["group"])
                    ]
                    for per_rank in oracle
                ]
                assert all(len(r) == 1 for r in records)
                assert [r[0]["rank"] for r in records] == list(range(tp))
                assert len({r[0]["logical"] for r in records}) == 1
                provider[event["key"]] = dict(
                    group=event["group"],
                    logical=records[0][0]["logical"],
                    files=[r[0]["file"] for r in records],
                )
            (directory / "provider.json").write_text(json.dumps(provider))
        engine.do_log_stats()

        def counter(name):
            return sum(
                metric.value
                for metric in llm.get_metrics()
                if isinstance(metric, Counter)
                and metric.name.removesuffix("_total") == name
            )

        (directory / f"tp{tp}.json").write_text(
            json.dumps(
                {
                    "num_tokens": len(result.outputs[0].token_ids),
                    "cached_tokens": result.num_cached_tokens,
                    "external_hits": counter("vllm:external_prefix_cache_hits"),
                    "fs_read_bytes": counter("vllm:kv_offload_tiering_read_bytes"),
                    "row_size": tier.block_size_bytes,
                    "identity": tier.file_mapper.get_run_config(),
                    "oracle": oracle,
                    "fs_records": fs_records,
                }
            )
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
        patches.undo()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize("producer_tp,consumer_tp", [(1, 2), (2, 1)])
def test_gdn_canonical_fs_cross_tp(tmp_path, producer_tp, consumer_tp):
    if torch.accelerator.device_count() < 2:
        pytest.skip("requires two GPUs")
    environment = dict(
        os.environ,
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_SSM_CONV_STATE_LAYOUT="DS",
        VLLM_KV_CACHE_LAYOUT="LBNHC",
        PYTHONHASHSEED="0",
    )

    def run(tp, source_tp=0):
        command = (
            "import sys; "
            "from tests.v1.kv_connector.unit.test_offloading_connector "
            "import _gdn_fs_model_case; "
            "_gdn_fs_model_case(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))"
        )
        subprocess.run(
            [sys.executable, "-c", command, str(tmp_path), str(tp), str(source_tp)],
            env=environment,
            check=True,
            timeout=300,
        )
        return json.loads((tmp_path / f"tp{tp}.json").read_text())

    producer = run(producer_tp)
    consumer = run(consumer_tp, producer_tp)
    assert producer["cached_tokens"] == producer["external_hits"] == 0
    assert consumer["cached_tokens"] == consumer["external_hits"] == 2048
    assert consumer["fs_read_bytes"] >= consumer["row_size"] * 5
    assert consumer["identity"] == producer["identity"]
    assert consumer["identity"]["recurrent_schema"]["format"] == "gdn-ds-v1"
    assert len(consumer["oracle"]) == consumer_tp
    loaded_keys = {event["key"] for event in consumer["fs_records"]}
    assert len(loaded_keys) == len(consumer["fs_records"]) == 5
    assert {event["group"] for event in consumer["fs_records"]} == {0, 1, 2, 3}
    for records in consumer["oracle"]:
        assert {r["key"] for r in records} == loaded_keys
        assert sum(r["bytes"] for r in records) > 0
        assert {c for r in records for c in r["components"]} == {
            "Q",
            "K",
            "V",
            "S",
            "AK",
            "AV",
        }
    # Cross-TP arithmetic can change tokens even after a byte-exact restore.
    assert producer["num_tokens"] == consumer["num_tokens"] == 64


class MockSubscriber:
    """Helper class to receive and verify published events."""

    def __init__(
        self,
        endpoint: str,
        topic: str,
    ):
        self.ctx = zmq.Context.instance()
        self.topic_bytes = topic.encode("utf-8")

        # Set up subscriber socket
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, self.topic_bytes)
        self.sub.connect(endpoint)

        self.decoder = msgspec.msgpack.Decoder(type=KVEventBatch)

    def get_new_cpu_stored_events(self) -> list[BlockStored]:
        cpu_stored_events: list[BlockStored] = []

        poller = zmq.Poller()
        poller.register(self.sub, zmq.POLLIN)

        poll_ms = _FIRST_EVENT_POLL_MS
        deadline = time.monotonic() + _EVENT_DRAIN_TIMEOUT
        while time.monotonic() < deadline:
            events = dict(poller.poll(poll_ms))

            if events.get(self.sub) != zmq.POLLIN:
                return cpu_stored_events

            topic_bytes, _, payload = self.sub.recv_multipart()

            assert topic_bytes == self.topic_bytes

            event_batch = self.decoder.decode(payload)
            assert isinstance(event_batch, KVEventBatch)
            for event in event_batch.events:
                if isinstance(event, BlockStored) and event.medium == "CPU":
                    cpu_stored_events.append(event)
                    poll_ms = 100

        return cpu_stored_events

    def close(self):
        """Clean up resources."""
        self.sub.close()


def _wait_for_prefix_cache_reset(llm: LLM, reset_connector: bool = False) -> None:
    """Wait for async offload transfers to finish so prefix cache can reset.

    The GPU-to-CPU offload runs on a CUDA stream asynchronously. While blocks
    are still held by the offload worker, `reset_prefix_cache` returns
    `False`. Between retries we send a dummy single-token prefill to force
    the engine to step, which polls the worker for completed transfers and
    frees GPU blocks.
    """
    _dummy_params = SamplingParams(max_tokens=1)
    deadline = time.monotonic() + _RESET_CACHE_TIMEOUT
    while not llm.reset_prefix_cache(reset_connector=reset_connector):
        if time.monotonic() > deadline:
            raise TimeoutError(
                "reset_prefix_cache did not succeed within "
                f"{_RESET_CACHE_TIMEOUT}s - async offload may be stuck"
            )
        # Force an engine step so the scheduler polls get_finished()
        # and releases GPU blocks held by in-flight async stores.
        llm.generate(
            [TokensPrompt(prompt_token_ids=[0])],
            _dummy_params,
            use_tqdm=False,
        )


def _latency_test(llm: LLM, subscriber: MockSubscriber | None):
    # TODO: Reintroduce latency test on ROCm once MRV2 supports cross
    # layer KV Cache. See https://github.com/vllm-project/vllm/pull/45947
    if current_platform.is_rocm():
        return
    sampling_params = SamplingParams(max_tokens=1, temperature=0)

    num_times_cpu_better_than_cold = 0
    num_tests = 10
    total_cold_time = 0.0
    total_gpu_hit_time = 0.0
    total_cpu_hit_time = 0.0
    vllm_config = llm.llm_engine.vllm_config
    max_model_len = vllm_config.model_config.max_model_len
    assert vllm_config.kv_transfer_config is not None
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    cpu_block_size = extra_config.get(
        "block_size",
        vllm_config.cache_config.block_size * extra_config.get("blocks_per_chunk", 1),
    )
    # Leave only the final token to recompute so partial-tail prefill cannot
    # dominate the cache-hit timings.
    prefix_len = min(10000, max_model_len - 2)
    prefix_len -= prefix_len % cpu_block_size
    assert prefix_len > 0
    prompt_token_ids = [0] * (prefix_len + 1)
    for i in tqdm(range(num_tests), desc="Running tests"):
        prompt_token_ids[0] = i
        prompts = [TokensPrompt(prompt_token_ids=prompt_token_ids)]

        # run generation - this should trigger saving KV cache
        start_time = time.perf_counter()
        [cold] = llm.generate(prompts, sampling_params, use_tqdm=False)
        cold_time = time.perf_counter() - start_time
        total_cold_time += cold_time
        assert cold.num_cached_tokens == 0

        # run generation again - should hit the GPU prefix cache
        start_time = time.perf_counter()
        [gpu_hit] = llm.generate(prompts, sampling_params, use_tqdm=False)
        gpu_hit_time = time.perf_counter() - start_time
        total_gpu_hit_time += gpu_hit_time
        assert gpu_hit.num_cached_tokens == prefix_len

        # Wait for the async CPU offload to finish, then reset prefix cache
        # so the next generate() must reload from CPU rather than GPU.
        _wait_for_prefix_cache_reset(llm)

        # Verify CPU stored events arrived (offload is done before we
        # attempt to load from CPU).
        if subscriber is not None:
            assert subscriber.get_new_cpu_stored_events(), (
                f"No CPU stored events received on iteration {i}; "
                "async offload may not have completed in time"
            )

        # run generation again - this should trigger loading from CPU
        start_time = time.perf_counter()
        [cpu_hit] = llm.generate(prompts, sampling_params, use_tqdm=False)
        cpu_hit_time = time.perf_counter() - start_time
        total_cpu_hit_time += cpu_hit_time
        assert cpu_hit.num_cached_tokens == prefix_len

        if cpu_hit_time < cold_time:
            num_times_cpu_better_than_cold += 1

    print(f"Reusable prefix length: {prefix_len}")
    print("Average times:")
    print(f"    Cold: {total_cold_time * 1000 / num_tests:.2f}ms")
    print(f"    GPU hit: {total_gpu_hit_time * 1000 / num_tests:.2f}ms")
    print(f"    CPU hit: {total_cpu_hit_time * 1000 / num_tests:.2f}ms")

    assert num_times_cpu_better_than_cold >= 0.8 * num_tests


def _accuracy_test(llm: LLM, subscriber: MockSubscriber | None):
    sampling_params = SamplingParams(max_tokens=1)
    assert llm.llm_engine.vllm_config.kv_transfer_config is not None
    extra_config = (
        llm.llm_engine.vllm_config.kv_transfer_config.kv_connector_extra_config
    )
    cpu_block_size = extra_config.get("block_size")
    if cpu_block_size is None:
        # No custom offloaded block_size: offloaded blocks match GPU blocks.
        # Use the hash block_size (cache_config.block_size) for alignment.
        cpu_block_size = llm.llm_engine.vllm_config.cache_config.block_size

    if subscriber is not None:
        subscriber.get_new_cpu_stored_events()

    # Align the reusable prefix; the final token must be recomputed for logits.
    tokenizer = llm.get_tokenizer()
    prompt_token_ids = tokenizer.encode("Let's count to 10. One, two, three, four,")
    reusable_prefix = prompt_token_ids[:-1]
    final_token = prompt_token_ids[-1:]

    [padding_token_id] = tokenizer.encode(".", add_special_tokens=False)
    padding = [padding_token_id] * (-len(reusable_prefix) % cpu_block_size)
    insert_at = int(reusable_prefix[0] == tokenizer.bos_token_id)
    reusable_prefix[insert_at:insert_at] = padding
    assert len(reusable_prefix) % cpu_block_size == 0

    prompt = TokensPrompt(
        prompt_token_ids=reusable_prefix + final_token,
    )

    # Seed the CPU cache with the prompt.
    llm.generate(prompt, sampling_params, use_tqdm=False)

    if subscriber is not None:
        assert subscriber.get_new_cpu_stored_events()

    test_count = 20
    results = llm.generate([prompt] * test_count, sampling_params, use_tqdm=False)
    success_count = sum(1 for r in results if r.outputs[0].text == " five")
    assert success_count >= 0.5 * test_count


@pytest.mark.parametrize("model, attn_backend, cpu_block_size, uses_hma", MODEL_PARAMS)
def test_cpu_offloading(
    model: str,
    attn_backend: str | None,
    cpu_block_size: int | None,
    uses_hma: bool,
    reserve_ports,
) -> None:
    """Tests OffloadingConnector with CPUOffloadingSpec."""
    # configure OffloadingConnector (spec_name=CPUOffloadingSpec by default)
    extra_config: dict = {"cpu_bytes_to_use": 500 << 20}
    if cpu_block_size is not None:
        extra_config["block_size"] = cpu_block_size
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )

    subscriber: MockSubscriber | None = None
    (port,) = reserve_ports(1)

    events_endpoint = f"tcp://*:{port}"
    kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=events_endpoint,
        topic="test",
    )

    # Attention-free / hybrid models disable prefix caching by default
    # (ModelConfig.is_prefix_caching_supported returns False).  Without it,
    # mamba_block_size falls back to max_model_len, making GPU blocks too
    # large for any reasonable offloaded block_size.  Force-enable it.
    force_prefix_caching = uses_hma

    llm = LLM(
        model=model,
        max_model_len=4096,
        gpu_memory_utilization=0.5,
        kv_events_config=kv_events_config,
        kv_transfer_config=kv_transfer_config,
        **({"attention_config": {"backend": attn_backend}} if attn_backend else {}),
        # Keep HMA explicitly enabled for HMA model coverage.
        **({"disable_hybrid_kv_cache_manager": False} if uses_hma else {}),
        **({"enable_prefix_caching": True} if force_prefix_caching else {}),
        # ROCm: batch size 1 to reduce variability
        **({"max_num_seqs": 1} if current_platform.is_rocm() else {}),
    )

    events_endpoint = events_endpoint.replace("*", "127.0.0.1")
    subscriber = MockSubscriber(events_endpoint, topic=kv_events_config.topic)

    try:
        _latency_test(llm, subscriber)
        _accuracy_test(llm, subscriber)
    finally:
        if subscriber is not None:
            subscriber.close()
        del llm


def _sliding_window_partial_chunk_test(
    llm: LLM, hit_blocks: int, shared_blocks: int
) -> None:
    vllm_config = llm.llm_engine.vllm_config
    assert vllm_config.kv_transfer_config is not None
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra_config["store_threshold"] == 2
    block_size = vllm_config.cache_config.block_size
    model_config = vllm_config.model_config
    assert model_config.get_sliding_window() is not None
    vocab_size = model_config.get_vocab_size()

    def token_ids(n: int, seed: int) -> list[int]:
        return [10 + (seed + 37 * i) % (vocab_size - 10) for i in range(n)]

    prompt_a = token_ids(hit_blocks * block_size + 4, seed=0)
    prompt_b = prompt_a + [prompt_a[0]]
    prompt_c = prompt_a[: shared_blocks * block_size]
    if shared_blocks < hit_blocks:
        prompt_c += token_ids(40, seed=1)
    one_token = SamplingParams(max_tokens=1)
    greedy = SamplingParams(max_tokens=8, temperature=0.0, logprobs=5)

    llm.generate(TokensPrompt(prompt_token_ids=prompt_a), one_token, use_tqdm=False)
    [out_b] = llm.generate(
        TokensPrompt(prompt_token_ids=prompt_b), one_token, use_tqdm=False
    )
    assert out_b.num_cached_tokens == hit_blocks * block_size
    _wait_for_prefix_cache_reset(llm)
    [out_c] = llm.generate(
        TokensPrompt(prompt_token_ids=prompt_c), greedy, use_tqdm=False
    )
    assert out_c.num_cached_tokens == 0

    _wait_for_prefix_cache_reset(llm, reset_connector=True)
    [cold_c] = llm.generate(
        TokensPrompt(prompt_token_ids=prompt_c), greedy, use_tqdm=False
    )

    assert out_c.outputs[0].token_ids == cold_c.outputs[0].token_ids
    logprobs = out_c.outputs[0].logprobs
    cold_logprobs = cold_c.outputs[0].logprobs
    assert logprobs is not None and cold_logprobs is not None
    assert logprobs[0].keys() == cold_logprobs[0].keys()
    for token_id, cold in cold_logprobs[0].items():
        assert logprobs[0][token_id].logprob == pytest.approx(cold.logprob, abs=1e-2)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("model", "window", "blocks_per_chunk", "hit_blocks", "shared_blocks"),
    [
        # B's 15-block hit leaves blocks 0-6 null. C needs blocks 0-7.
        ("google/gemma-3-1b-it", None, 8, 15, 8),
        # B's 9-block hit leaves block 0 null. C needs blocks 0-5.
        ("Qwen/Qwen3-0.6B", 512, 3, 9, 6),
        # B's 6-block hit leaves blocks 0-3 null. Recomputing C's last
        # token at position 383 needs the last token of block 3.
        ("Qwen/Qwen3-0.6B", 129, 3, 6, 6),
    ],
)
def test_cpu_offloading_sliding_window_partial_chunk(
    model: str,
    window: int | None,
    blocks_per_chunk: int,
    hit_blocks: int,
    shared_blocks: int,
) -> None:
    """Tests offloaded chunks that span null sliding-window blocks."""
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 500 << 20,
            "blocks_per_chunk": blocks_per_chunk,
            "store_threshold": 2,
        },
    )
    llm = LLM(
        model=model,
        hf_overrides={"sliding_window": window, "layer_types": None} if window else {},
        block_size=64,
        max_model_len=2048,
        gpu_memory_utilization=0.5,
        kv_transfer_config=kv_transfer_config,
        disable_hybrid_kv_cache_manager=False,
        enable_prefix_caching=True,
    )
    try:
        _sliding_window_partial_chunk_test(llm, hit_blocks, shared_blocks)
    finally:
        del llm


def _offload_bytes(llm: LLM, name: str) -> int:
    return sum(
        metric.value
        for metric in llm.get_metrics()
        if isinstance(metric, Counter) and metric.name == name
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("prompt_start", [0, 1024])
def test_cpu_offloading_restores_original_routing_records(
    prompt_start, tmp_path, monkeypatch
):
    """A prefix evicted from the GPU is restored from the CPU tier, with its
    original routed experts when the request returns them (start 0)."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    config = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=4096,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    config.architectures = ["Qwen3MoeForCausalLM"]
    config.save_pretrained(tmp_path)
    llm = LLM(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=1408,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        enforce_eager=True,
        gpu_memory_utilization=0.1,
        num_gpu_blocks_override=96,
        block_size=16,
        disable_log_stats=False,
        async_scheduling=True,
        moe_backend="triton",
        attention_config={"backend": "TRITON_ATTN"},
        seed=0,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 128 << 20},
        ),
    )
    try:
        params = SamplingParams(
            temperature=0, max_tokens=8, ignore_eos=True, detokenize=False
        )
        prompt = TokensPrompt(prompt_token_ids=[16 + i % 32 for i in range(1025)])
        original = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        assert original.routed_experts is not None
        assert original.routed_experts.shape == (1032, 2, 2)
        # Four unrelated prefixes exceed the 96 GPU blocks but fit in the CPU tier.
        pressure = [
            TokensPrompt(prompt_token_ids=[48 + j * 32 + i % 32 for i in range(1025)])
            for j in range(4)
        ]
        llm.generate(pressure, params, use_tqdm=False)

        loaded = _offload_bytes(llm, "vllm:kv_offload_load_bytes")
        params = SamplingParams(
            temperature=0,
            max_tokens=8,
            ignore_eos=True,
            detokenize=False,
            routed_experts_prompt_start=prompt_start,
        )
        restored = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        assert _offload_bytes(llm, "vllm:kv_offload_load_bytes") > loaded
        assert restored.routed_experts is not None
        assert (
            restored.routed_experts[: 1024 - prompt_start].tobytes()
            == original.routed_experts[prompt_start:1024].tobytes()
        )
    finally:
        llm.llm_engine.engine_core.shutdown()


class _OlderMetricSpec(CPUOffloadingSpec):
    """Simulate a manager that reports a newer metric than its spec declares."""

    @classmethod
    def build_metric_definitions(cls, extra_config):
        definitions = super().build_metric_definitions(extra_config)
        del definitions[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC]
        return definitions


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
def test_cpu_offloading_metrics(caplog_vllm) -> None:
    """Verify that offloading Prometheus metrics (new flat and deprecated
    labeled) are emitted after stores and loads."""
    extra_config: dict = {
        "spec_module_path": __name__,
        "spec_name": _OlderMetricSpec.__name__,
        "cpu_bytes_to_use": 500 << 20,
        "block_size": CPU_BLOCK_SIZES,
    }
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )

    llm = LLM(
        model="meta-llama/Llama-3.2-1B-Instruct",
        max_model_len=4096,
        gpu_memory_utilization=0.5,
        kv_transfer_config=kv_transfer_config,
        disable_log_stats=False,
    )

    try:
        prompt_token_ids = list(range(500))

        # First generate: cold run, triggers a store to CPU.
        # Use max_tokens>1 so the request is still producing output
        # tokens when the async store completes and stats get drained.
        # (The LLMEngine only records stats on steps with request outputs.)
        llm.generate(
            [TokensPrompt(prompt_token_ids=prompt_token_ids)],
            SamplingParams(max_tokens=10),
            use_tqdm=False,
        )

        # Wait for the async offload to finish, then reset GPU prefix cache
        # so the next generate must load from CPU.
        _wait_for_prefix_cache_reset(llm)

        # Second generate: triggers a load from CPU.
        # Send a short filler alongside the load prompt so there's always
        # a request producing output tokens when the load stats get drained
        # (the LLMEngine only records stats on steps with request outputs).
        filler = TokensPrompt(prompt_token_ids=[0])
        llm.generate(
            [filler, TokensPrompt(prompt_token_ids=prompt_token_ids)],
            SamplingParams(max_tokens=50),
            use_tqdm=False,
        )

        # Metric helpers.
        registry = prometheus_client.REGISTRY

        def _get_counter_value(
            name: str, labels: dict[str, str] | None = None
        ) -> float:
            total = 0.0
            for metric in registry.collect():
                if metric.name == name:
                    for sample in metric.samples:
                        if sample.name != name + "_total":
                            continue
                        if labels and not all(
                            sample.labels.get(k) == v for k, v in labels.items()
                        ):
                            continue
                        total += sample.value
            return total

        def _get_histogram_count(
            name: str, labels: dict[str, str] | None = None
        ) -> float:
            total = 0.0
            for metric in registry.collect():
                if metric.name == name:
                    for sample in metric.samples:
                        if sample.name != name + "_count":
                            continue
                        if labels and not all(
                            sample.labels.get(k) == v for k, v in labels.items()
                        ):
                            continue
                        total += sample.value
            return total

        assert CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC in caplog_vllm.text

        # New flat counter metrics
        store_bytes = _get_counter_value("vllm:kv_offload_store_bytes")
        assert store_bytes > 0, f"Expected store_bytes > 0, got {store_bytes}"
        load_bytes = _get_counter_value("vllm:kv_offload_load_bytes")
        assert load_bytes > 0, f"Expected load_bytes > 0, got {load_bytes}"
        store_time = _get_counter_value("vllm:kv_offload_store_time")
        assert store_time > 0, f"Expected store_time > 0, got {store_time}"
        load_time = _get_counter_value("vllm:kv_offload_load_time")
        assert load_time > 0, f"Expected load_time > 0, got {load_time}"

        # New flat histogram metrics
        store_size_count = _get_histogram_count("vllm:kv_offload_store_size")
        assert store_size_count > 0, (
            f"Expected store_size histogram observations > 0, got {store_size_count}"
        )
        load_size_count = _get_histogram_count("vllm:kv_offload_load_size")
        assert load_size_count > 0, (
            f"Expected load_size histogram observations > 0, got {load_size_count}"
        )

        # Deprecated labeled metrics — verify per transfer_type label.
        load_label = {"transfer_type": "CPU_to_GPU"}
        store_label = {"transfer_type": "GPU_to_CPU"}

        dep_load_bytes = _get_counter_value("vllm:kv_offload_total_bytes", load_label)
        assert dep_load_bytes > 0, (
            f"Expected deprecated load bytes > 0, got {dep_load_bytes}"
        )
        dep_store_bytes = _get_counter_value("vllm:kv_offload_total_bytes", store_label)
        assert dep_store_bytes > 0, (
            f"Expected deprecated store bytes > 0, got {dep_store_bytes}"
        )
        dep_load_time = _get_counter_value("vllm:kv_offload_total_time", load_label)
        assert dep_load_time > 0, (
            f"Expected deprecated load time > 0, got {dep_load_time}"
        )
        dep_store_time = _get_counter_value("vllm:kv_offload_total_time", store_label)
        assert dep_store_time > 0, (
            f"Expected deprecated store time > 0, got {dep_store_time}"
        )
        dep_load_size = _get_histogram_count("vllm:kv_offload_size", load_label)
        assert dep_load_size > 0, (
            f"Expected deprecated load size observations > 0, got {dep_load_size}"
        )
        dep_store_size = _get_histogram_count("vllm:kv_offload_size", store_label)
        assert dep_store_size > 0, (
            f"Expected deprecated store size observations > 0, got {dep_store_size}"
        )

        # Flat and deprecated metrics must be consistent (dual-write).
        assert store_bytes == dep_store_bytes
        assert load_bytes == dep_load_bytes
        assert store_time == dep_store_time
        assert load_time == dep_load_time
        assert store_size_count == dep_store_size
        assert load_size_count == dep_load_size
    finally:
        del llm


def test_cpu_offloading_rejects_unknown_extra_config(monkeypatch, vllm_runner) -> None:
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with (
        pytest.raises(ValueError, match="CPUOffloadingSpec: unknown_option"),
        vllm_runner(
            "facebook/opt-125m",
            max_model_len=128,
            gpu_memory_utilization=0.2,
            enforce_eager=True,
            enable_prefix_caching=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": 16 << 20,
                    "unknown_option": True,
                },
            ),
        ),
    ):
        pass


def test_fs_offloading_rejects_canonical_layout(
    monkeypatch, vllm_runner, tmp_path
) -> None:
    """Direct storage writes each rank's local pages into files shared by all
    ranks under canonical_layout, so the engine must refuse it at startup."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with (
        pytest.raises(ValueError, match="canonical_layout.*FSOffloadingSpec"),
        vllm_runner(
            "facebook/opt-125m",
            max_model_len=128,
            gpu_memory_utilization=0.2,
            enforce_eager=True,
            enable_prefix_caching=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "spec_name": "FSOffloadingSpec",
                    "root_dir": str(tmp_path),
                    "canonical_layout": True,
                },
            ),
        ),
    ):
        pass


@pytest.mark.parametrize("multiprocessing", [True, False])
def test_sleep_keeps_offloaded_blocks_unless_reset(
    monkeypatch: pytest.MonkeyPatch, multiprocessing: bool
) -> None:
    """A sleep that keeps the connector's cache serves the prompt from CPU
    after the wake-up; a sleep that resets it does not."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", str(int(multiprocessing)))
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 256 << 20,
            "block_size": CPU_BLOCK_SIZES,
        },
    )
    # A prefix of whole offloaded blocks, plus the token to recompute.
    prefix = [100 + i for i in range(4 * CPU_BLOCK_SIZES)]
    prompt = TokensPrompt(prompt_token_ids=prefix + [7])
    sampling_params = SamplingParams(temperature=0, max_tokens=1)

    # Synchronous scheduling leaves the last step's stores unsubmitted when
    # generate() returns, so the sleep must finish them itself.
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=2048,
        gpu_memory_utilization=0.2,
        enable_sleep_mode=True,
        async_scheduling=False,
        kv_transfer_config=kv_transfer_config,
    )
    try:
        expected = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
        for reset_connector, num_cached in ((False, len(prefix)), (True, 0)):
            llm.sleep(level=1, reset_connector=reset_connector)
            llm.wake_up()
            output = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
            assert output.num_cached_tokens == num_cached
            assert output.outputs[0].token_ids == expected.outputs[0].token_ids
    finally:
        del llm


def test_tiering_offloading(reserve_ports) -> None:
    """Tests OffloadingConnector with TieringOffloadingSpec."""
    extra_config: dict = {
        "cpu_bytes_to_use": 500 << 20,
        "block_size": CPU_BLOCK_SIZES,
        "spec_name": "TieringOffloadingSpec",
        "secondary_tiers": [{"type": "example"}],
    }
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )

    (port,) = reserve_ports(1)
    events_endpoint = f"tcp://*:{port}"
    kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=events_endpoint,
        topic="test",
    )

    llm = LLM(
        model="meta-llama/Llama-3.2-1B-Instruct",
        max_model_len=4096,
        gpu_memory_utilization=0.5,
        kv_events_config=kv_events_config,
        kv_transfer_config=kv_transfer_config,
    )
    subscriber = MockSubscriber(
        events_endpoint.replace("*", "127.0.0.1"),
        topic=kv_events_config.topic,
    )
    try:
        _latency_test(llm, subscriber)
        _accuracy_test(llm, subscriber)
    finally:
        subscriber.close()
        del llm


def test_fs_tiering_offloading(tmp_path, reserve_ports) -> None:
    """Tests OffloadingConnector with TieringOffloadingSpec
    + fs secondary tier."""
    extra_config: dict = {
        "cpu_bytes_to_use": 1 << 30,
        "block_size": CPU_BLOCK_SIZES,
        "spec_name": "TieringOffloadingSpec",
        "secondary_tiers": [{"type": "fs", "root_dir": str(tmp_path)}],
    }
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )

    (port,) = reserve_ports(1)
    events_endpoint = f"tcp://*:{port}"
    kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=events_endpoint,
        topic="test",
    )

    llm = LLM(
        model="meta-llama/Llama-3.2-1B-Instruct",
        max_model_len=4096,
        gpu_memory_utilization=0.5,
        kv_events_config=kv_events_config,
        kv_transfer_config=kv_transfer_config,
    )
    subscriber = MockSubscriber(
        events_endpoint.replace("*", "127.0.0.1"),
        topic=kv_events_config.topic,
    )
    try:
        _latency_test(llm, subscriber)
        _accuracy_test(llm, subscriber)
    finally:
        subscriber.close()
        del llm


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="HMA mamba-align CPU offload test requires CUDA or ROCm",
)
@pytest.mark.parametrize(
    "model,block_size,tp_size",
    [
        # ("Qwen/Qwen3.6-35B-A3B", 1056, 2),
        # The chunk size must be a multiple of the GPU block size, which
        # defaults to 64 tokens.
        ("vllm/mamba2-1.3b-hf", 64, 1),
    ],
)
def test_mamba_cpu_offload_boundary(model: str, block_size: int, tp_size: int):
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 4 << 30,
            "block_size": block_size,
        },
    )
    llm = LLM(
        model=model,
        max_model_len=block_size * 10,
        max_num_seqs=8,
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tp_size,
        kv_transfer_config=kv_transfer_config,
        language_model_only=True,
        enable_prefix_caching=True,
        # Use lossless state storage so this exact-equality regression isolates
        # offload boundary selection from low-precision Mamba checkpointing.
        mamba_cache_dtype="float32",
        mamba_ssm_cache_dtype="float32",
        disable_hybrid_kv_cache_manager=False,
    )

    _PROMPT_SIZE: int = block_size * 2
    # Cold prefill and offload-resume are not bit-exact (the chunked scan over
    # the whole prompt vs selective_state_update for the recomputed token), so
    # exact-text equality only holds while the rounding difference never flips a
    # greedy argmax. Use a long, highly predictable prompt: it needs no "...."
    # padding and keeps top-1 ahead of top-2 by >2.8 logprobs at every step.
    _PROMPT_TEXT = (
        "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat. "
        "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat. "
    )

    # build prompt ids to match prompt_size
    tokenizer = llm.get_tokenizer()
    raw_ids: list[int] = tokenizer.encode(_PROMPT_TEXT)
    while len(raw_ids) < _PROMPT_SIZE:
        raw_ids = tokenizer.encode("....") + raw_ids
    initial_ids: list[int] = raw_ids[:_PROMPT_SIZE]

    sampling_params = SamplingParams(max_tokens=128, temperature=0, ignore_eos=True)

    failures: list[str] = []

    def _get_output_str(outputs):
        return outputs[0].outputs[0].text

    def _verify(llm, prompt, label: str):
        cold_outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
        _wait_for_prefix_cache_reset(llm)
        cpu_outputs = llm.generate([prompt], sampling_params, use_tqdm=False)

        cold_text = _get_output_str(cold_outputs)
        cpu_text = _get_output_str(cpu_outputs)
        print(f"{label} : cold outputs\n{cold_text}")
        print(f"{label} : cpu outputs\n{cpu_text}")

        if cold_text != cpu_text:
            failures.append(
                f"{label}: mismatch\n  cold: {cold_text!r}\n  cpu:  {cpu_text!r}"
            )

    try:
        # A cached Mamba entry is a point state. CPU cache stores are triggered
        # at offload block boundaries. When the prompt is exactly at a boundary,
        # CPU offload must not load that boundary's cached state because it already
        # includes the last token that must be recomputed.
        # This is fine for other attention types as we have all the necessary
        # token KV values in the hit blocks.
        prompt = TokensPrompt(prompt_token_ids=initial_ids)
        _verify(llm, prompt, "block-boundary-prompt")

        # Test for prompt token ids at non-block boundaries.
        # Reuse is okay for this case.
        prompt = TokensPrompt(prompt_token_ids=[0] + initial_ids)
        _verify(llm, prompt, "block-mid-prompt")

        assert not failures, "\n\n".join(failures)

    finally:
        del llm


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Qwen GDN CPU offload test requires CUDA or ROCm",
)
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_gdn_cpu_offload_decode_checkpoint(vllm_runner, monkeypatch, async_scheduling):
    """A finished decode checkpoint resumes identically from CPU and GPU."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 64 << 20,
            "offload_prompt_only": False,
        },
    )
    with vllm_runner(
        "vllm-project/Qwen3.5-0.8B-text-only",
        max_model_len=2048,
        max_num_batched_tokens=1024,
        kv_cache_memory_bytes=512 << 20,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=0,
        enable_chunked_prefill=True,
        async_scheduling=async_scheduling,
        enforce_eager=True,
        disable_log_stats=False,
        enable_flashinfer_autotune=False,
        gdn_prefill_backend="triton",
        kv_transfer_config=transfer,
    ) as runner:
        llm = runner.llm
        engine = llm.llm_engine
        engine_core = engine.engine_core.engine_core
        block = engine.vllm_config.cache_config.mamba_block_size
        assert block is not None
        tokenizer = llm.get_tokenizer()
        text = (
            "Write a list of numbers, one per line, starting at 1. "
            "Continue until instructed to stop.\n"
        )
        prompt_ids = tokenizer.encode(text * (block // 10 + 1))[: block + 4]
        suffix = tokenizer.encode("\nContinue the sequence.\n")

        def generate(ids, max_tokens):
            [output] = llm.generate(
                [TokensPrompt(prompt_token_ids=ids)],
                SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=True),
                use_tqdm=False,
            )
            return output

        def drain_stores():
            deadline = time.monotonic() + _RESET_CACHE_TIMEOUT
            while engine_core.scheduler.has_requests() or engine_core.batch_queue:
                assert time.monotonic() < deadline, "CPU offload did not drain"
                engine.step()

        def counter(name):
            return sum(
                metric.value
                for metric in llm.get_metrics()
                if isinstance(metric, Counter)
                and metric.name.removesuffix("_total") == name
            )

        before_store = counter("vllm:kv_offload_store_bytes")
        producer = generate(prompt_ids, block + 8)
        drain_stores()
        store_bytes = counter("vllm:kv_offload_store_bytes") - before_store
        assert llm.reset_prefix_cache(reset_connector=False)
        followup = [*prompt_ids, *producer.outputs[0].token_ids, *suffix]
        before_hits = counter("vllm:external_prefix_cache_hits")
        cpu = generate(followup, 8)
        external = counter("vllm:external_prefix_cache_hits") - before_hits
        print(
            f"block={block} external={external} store_bytes={store_bytes} "
            f"tokens={cpu.outputs[0].token_ids} text={cpu.outputs[0].text!r}"
        )
        assert cpu.num_cached_tokens == external == 2 * block

        drain_stores()
        assert llm.reset_prefix_cache(reset_connector=True)
        repeat_producer = generate(prompt_ids, block + 8)
        assert repeat_producer.outputs[0].token_ids == producer.outputs[0].token_ids
        drain_stores()
        before_hits = counter("vllm:external_prefix_cache_hits")
        gpu = generate(followup, 8)
        assert gpu.num_cached_tokens == 2 * block
        assert counter("vllm:external_prefix_cache_hits") == before_hits
        assert cpu.outputs[0].token_ids == gpu.outputs[0].token_ids


def _poll_until(condition, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out after {timeout_s} s waiting for {what}")
        time.sleep(0.05)


def _num_fs_tier_files(root_dir) -> int:
    """Chunks the fs tier has finished writing."""
    return sum(1 for _ in root_dir.rglob("*.bin"))


def test_tiering_cache_reset_resumes_promotions_on_idle_engine(
    tmp_path, monkeypatch
) -> None:
    """A cache reset that flushes in-flight stores holds promotions until the
    workers report those stores. The engine must keep stepping to collect the
    reports even with no request left, or secondary-tier hits stay misses."""
    # The engine core and its worker run in this process, so the test can
    # withhold the worker's reports and step the engine itself.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    reports_open = threading.Event()
    reports_open.set()
    build_worker_meta = OffloadingConnectorWorker.build_connector_worker_meta

    def gated_worker_meta(self):
        # Withheld reports accumulate until the gate opens.
        return build_worker_meta(self) if reports_open.is_set() else None

    monkeypatch.setattr(
        OffloadingConnectorWorker, "build_connector_worker_meta", gated_worker_meta
    )
    held = threading.Event()
    released = threading.Event()
    reset_cache = TieringOffloadingManager.reset_cache
    on_reset_flushed = TieringOffloadingManager.on_reset_flushed

    def record_reset(self) -> None:
        reset_cache(self)
        held.set()

    def record_flushed(self) -> None:
        released.set()
        on_reset_flushed(self)

    monkeypatch.setattr(TieringOffloadingManager, "reset_cache", record_reset)
    monkeypatch.setattr(TieringOffloadingManager, "on_reset_flushed", record_flushed)

    fs_root = tmp_path / "fs_tier"
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 256 << 20,
            "block_size": CPU_BLOCK_SIZES,
            "spec_name": "TieringOffloadingSpec",
            "secondary_tiers": [{"type": "fs", "root_dir": str(fs_root)}],
        },
    )
    sampling_params = SamplingParams(max_tokens=1)
    # A prefix of whole offloaded blocks, plus the token to recompute.
    num_prefix_chunks = 4
    prefix = [100 + i for i in range(num_prefix_chunks * CPU_BLOCK_SIZES)]
    prompt = TokensPrompt(prompt_token_ids=prefix + [7])

    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=2048,
        gpu_memory_utilization=0.2,
        # One step must schedule, run and collect its worker reports.
        async_scheduling=False,
        kv_transfer_config=kv_transfer_config,
    )
    engine = llm.llm_engine

    def step_until(condition, what: str) -> None:
        def stepped() -> bool:
            engine.step()
            return condition()

        _poll_until(stepped, timeout_s=60, what=what)

    try:
        llm.generate(prompt, sampling_params, use_tqdm=False)
        step_until(
            lambda: _num_fs_tier_files(fs_root) >= num_prefix_chunks,
            "the prompt to reach the fs tier",
        )

        # The workers keep the filler's stores unreported, so the reset
        # flushes them in flight.
        reports_open.clear()
        filler = [5000 + i for i in range(num_prefix_chunks * CPU_BLOCK_SIZES)]
        llm.generate(TokensPrompt(prompt_token_ids=filler + [7]), sampling_params)
        # Steps that issue the finished filler's stores.
        for _ in range(3):
            engine.step()
        assert not held.is_set()
        llm.reset_prefix_cache(reset_connector=True)
        assert held.is_set() and not released.is_set()

        # No request is left, yet the engine must step until the workers'
        # reports arrive.
        reports_open.set()
        step_until(released.is_set, "promotions to resume")
        output = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
        # The reset emptied the GPU and CPU tiers: the prefix is promoted
        # from the fs tier.
        assert output.num_cached_tokens == len(prefix)
    finally:
        del llm


def test_p2p_cache_reset_with_absent_decoder(monkeypatch):
    """A real prefill engine can reset while its decoder never fetches KV."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.2,
        attention_config={"backend": "TRITON_ATTN"},
        block_size=16,
        enforce_eager=True,
        async_scheduling=False,
        disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 8 << 20,
                "block_size": 16,
                "spec_name": "TieringOffloadingSpec",
                "secondary_tiers": [{"type": "p2p", "host": "127.0.0.1", "port": 0}],
            },
        ),
    )
    prompt = TokensPrompt(prompt_token_ids=list(range(100, 165)))
    params = SamplingParams(
        temperature=0,
        max_tokens=1,
        extra_args={
            "kv_transfer_params": {"remote_decoder": {"kv_request_id": "absent"}}
        },
    )

    def has_parked_cascade():
        llm.llm_engine.step()
        return any(
            isinstance(m, Gauge)
            and m.name == "vllm:kv_offload_tiering_active_cascade_jobs"
            and m.value > 0
            for m in llm.get_metrics()
        )

    try:
        before = llm.generate(prompt, params, use_tqdm=False)[0]
        _poll_until(has_parked_cascade, timeout_s=10, what="a parked P2P store")
        _wait_for_prefix_cache_reset(llm, reset_connector=True)
        after = llm.generate(
            prompt, SamplingParams(temperature=0, max_tokens=1), use_tqdm=False
        )[0]
        assert after.num_cached_tokens == 0
        assert after.outputs[0].token_ids == before.outputs[0].token_ids
    finally:
        llm.llm_engine.engine_core.shutdown()
