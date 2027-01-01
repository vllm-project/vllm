# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time

import msgspec
import msgspec.msgpack
import prometheus_client
import pytest
import torch
import zmq
from tqdm import tqdm
from transformers import AutoModelForCausalLM, FalconH1Config, Qwen3MoeConfig

from tests.utils import multi_gpu_test
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVEventsConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_events import BlockStored, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics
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

    def replay_stored_events(self, endpoint: str) -> list[BlockStored]:
        stored: list[BlockStored] = []
        with self.ctx.socket(zmq.DEALER) as replay:
            replay.setsockopt(zmq.LINGER, 0)
            replay.connect(endpoint)
            replay.send_multipart([b"", (0).to_bytes(8, "big")])
            while True:
                assert replay.poll(10_000), "Timed out waiting for event replay"
                _, topic, sequence, payload = replay.recv_multipart()
                if sequence == b"\xff" * 8:
                    return stored
                assert topic == self.topic_bytes
                stored.extend(
                    event
                    for event in self.decoder.decode(payload).events
                    if isinstance(event, BlockStored)
                )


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


def test_swa_decode_window_offloaded_at_finish(vllm_runner):
    """The next turn can load a boundary reached during decode from CPU."""
    with vllm_runner(
        "vllm/tiny-random-Gemma2ForCausalLM",
        hf_overrides={"sliding_window": 32},
        max_model_len=128,
        block_size=16,
        enforce_eager=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=0,
        disable_hybrid_kv_cache_manager=False,
        kv_cache_memory_bytes=64 << 20,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 64 << 20,
                "offload_prompt_only": False,
            },
        ),
    ) as runner:
        llm = runner.get_llm()
        prompt = list(range(100, 110))
        [first] = llm.generate(
            TokensPrompt(prompt_token_ids=prompt),
            SamplingParams(temperature=0, max_tokens=40, ignore_eos=True),
            use_tqdm=False,
        )
        _wait_for_prefix_cache_reset(llm)
        continuation = prompt + list(first.outputs[0].token_ids) + [123]
        [second] = llm.generate(
            TokensPrompt(prompt_token_ids=continuation),
            SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )
        # 49 computed tokens, three full blocks. No local prefix survived.
        assert second.num_cached_tokens == 48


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


@pytest.fixture
def offload_event_replay(monkeypatch, reserve_ports):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    port, replay_port = reserve_ports(2)
    config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=f"tcp://*:{port}",
        replay_endpoint=f"tcp://*:{replay_port}",
        topic="salted-offload",
    )
    subscriber = MockSubscriber(f"tcp://127.0.0.1:{port}", topic=config.topic)

    def replay() -> list[BlockStored]:
        return subscriber.replay_stored_events(f"tcp://127.0.0.1:{replay_port}")

    try:
        yield config, replay
    finally:
        subscriber.close()


def test_self_describing_offload_events_preserve_cache_salt(offload_event_replay):
    """Real inference publishes each salted CPU root in its GPU namespace."""
    kv_events_config, replay = offload_event_replay
    llm = None
    try:
        llm = LLM(
            model="facebook/opt-125m",
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            block_size=16,
            gpu_memory_utilization=0.2,
            kv_cache_memory_bytes=8 << 20,
            attention_config={"backend": "TRITON_ATTN"},
            enforce_eager=True,
            enable_prefix_caching=True,
            kv_events_config=kv_events_config,
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": 16 << 20,
                    "blocks_per_chunk": 2,
                    "self_describing_kv_events": True,
                },
            ),
        )
        for salt in ("session-a", "session-b"):
            llm.generate(
                TokensPrompt(prompt_token_ids=list(range(100, 165)), cache_salt=salt),
                SamplingParams(temperature=0, min_tokens=4, max_tokens=4),
                use_tqdm=False,
            )
            _wait_for_prefix_cache_reset(llm)
        stored = []
        roots = []

        def capture_roots():
            nonlocal stored, roots
            stored = replay()
            roots = [
                event
                for event in stored
                if event.medium == "CPU"
                and event.parent_block_hash is None
                and event.block_size > 0
            ]
            return len(roots) >= 2

        _poll_until(capture_roots, timeout_s=10, what="both CPU root stores")
        assert len({event.block_hashes[0] for event in roots}) == 2
        gpu_extra_keys: dict[bytes | int, tuple[object, ...] | None] = {}
        for event in stored:
            if event.medium == "GPU":
                assert event.extra_keys is not None
                gpu_extra_keys.update(
                    zip(event.block_hashes, event.extra_keys, strict=True)
                )
        root_extra_keys: set[tuple[object, ...] | None] = set()
        for event in roots:
            assert event.extra_keys is not None
            assert event.extra_keys == [gpu_extra_keys[h] for h in event.block_hashes]
            root_extra_keys.add(event.extra_keys[0])
        assert root_extra_keys == {
            ("session-a",),
            ("session-b",),
        }
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_windowed_offload_events_drop_trimmed_cache_salt(offload_event_replay):
    """A windowed CPU store must not move block zero's salt onto block two."""
    kv_events_config, replay = offload_event_replay
    # Gemma's 512-token window retains the last two blocks of a four-block
    # chunk. Defer the store until the second request hits the GPU prefix.
    block_size = 256
    chunk_size = 4 * block_size
    llm = LLM(
        model="google/gemma-3-1b-it",
        max_model_len=2048,
        max_num_seqs=1,
        block_size=block_size,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
        disable_hybrid_kv_cache_manager=False,
        enable_prefix_caching=True,
        kv_events_config=kv_events_config,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 500 << 20,
                "blocks_per_chunk": 4,
                "store_threshold": 2,
                "self_describing_kv_events": True,
            },
        ),
    )
    try:
        params = SamplingParams(max_tokens=1, temperature=0)
        tokens = list(range(100, 100 + chunk_size + 4))
        salts = ("session-a", "session-b")
        for salt in salts:
            for ids, expected_hit in ((tokens, 0), (tokens + [tokens[0]], chunk_size)):
                [output] = llm.generate(
                    TokensPrompt(prompt_token_ids=ids, cache_salt=salt),
                    params,
                    use_tqdm=False,
                )
                assert output.num_cached_tokens == expected_hit
            _wait_for_prefix_cache_reset(llm)

        # Advance the scheduler to publish the last asynchronous stores.
        llm.generate(TokensPrompt(prompt_token_ids=[0]), params, use_tqdm=False)
        # Groups share the chunk's final hash even when the window drops
        # leading blocks. Match stores without assuming a group count or order.
        gpu: dict[tuple[int | None, bytes | int], BlockStored] = {}
        cpu: dict[tuple[int | None, bytes | int], BlockStored] = {}

        def captured():
            for event in replay():
                if not event.block_hashes:
                    continue
                key = (event.group_idx, event.block_hashes[-1])
                if event.medium == "GPU":
                    gpu[key] = event
                elif event.medium == "CPU":
                    cpu[key] = event
            return len({h for _, h in gpu}) == len(salts) and gpu.keys() == cpu.keys()

        _poll_until(captured, timeout_s=10, what="salted CPU and GPU stores")
        roots = {
            h: e
            for (_, h), e in gpu.items()
            if e.kv_cache_spec_kind == "full_attention"
        }
        assert len(roots) == len(salts)
        root_salts: set[tuple[object, ...] | None] = set()
        windowed: set[bytes | int] = set()
        for (group, last_hash), event in gpu.items():
            stored = cpu[group, last_hash]
            assert stored.block_hashes == event.block_hashes
            assert stored.extra_keys == event.extra_keys
            assert stored.kv_cache_spec_kind == event.kv_cache_spec_kind
            if event.kv_cache_spec_kind == "full_attention":
                assert len(event.block_hashes) == 4
                assert event.extra_keys is not None
                root_salts.add(event.extra_keys[0])
                assert event.extra_keys[1:] == [None, None, None]
            else:
                assert event.kv_cache_spec_kind == "sliding_window"
                hashes = roots[last_hash].block_hashes
                assert stored.block_hashes == hashes[2:]
                assert stored.parent_block_hash == hashes[1]
                assert stored.extra_keys == [None, None]
                windowed.add(last_hash)
        assert root_salts == {(salt,) for salt in salts}
        assert windowed == roots.keys()
    finally:
        llm.llm_engine.engine_core.shutdown()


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


@pytest.mark.parametrize(
    "option,value", [("canonical_layout", True), ("sync_load_budget_bytes", 1 << 30)]
)
def test_fs_offloading_rejects_unsupported_options(
    monkeypatch, vllm_runner, tmp_path, option, value
) -> None:
    """Direct storage writes each rank's local pages into files shared by all
    ranks under canonical_layout, and a failed read in a same-step load stops
    the engine, so the engine must refuse both at startup."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with (
        pytest.raises(ValueError, match=f"{option}.*FSOffloadingSpec"),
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
                    option: value,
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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_fs_tier_reloads_lhbnc_after_restart(vllm_runner, monkeypatch, tmp_path):
    """A fresh engine must restore every head of each LHBNC block from disk."""
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LHBNC")
    block_size = 16
    blocks_per_chunk = 4
    num_chunks = 4
    prefix = list(range(block_size * blocks_per_chunk * num_chunks))
    prompt = TokensPrompt(prompt_token_ids=prefix + [7])
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

    def runner():
        return vllm_runner(
            "facebook/opt-125m",
            attention_backend="TRITON_ATTN",
            enable_extensible_kv_cache=False,
            block_size=block_size,
            gpu_memory_utilization=0.2,
            enforce_eager=True,
            disable_log_stats=False,
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "spec_name": "TieringOffloadingSpec",
                    "cpu_bytes_to_use": 64 << 20,
                    "blocks_per_chunk": blocks_per_chunk,
                    "secondary_tiers": [{"type": "fs", "root_dir": str(tmp_path)}],
                },
            ),
        )

    with runner() as writer:
        writer.llm.generate(prompt, params, use_tqdm=False)
        # Compare two hits so both engines recompute just the last prompt token.
        [gpu] = writer.llm.generate(prompt, params, use_tqdm=False)
        assert gpu.num_cached_tokens == len(prefix)
        _poll_until(
            lambda: _num_fs_tier_files(tmp_path) == num_chunks,
            timeout_s=60,
            what="the prompt to reach the fs tier",
        )

    with runner() as reader:
        [restored] = reader.llm.generate(prompt, params, use_tqdm=False)
        assert restored.num_cached_tokens == len(prefix)
        # OPT's rows have no padding. All bytes read from disk must reach the GPU.
        read_bytes = _offload_bytes(reader.llm, TieringOffloadingMetrics.READ_BYTES)
        assert read_bytes > 0
        assert _offload_bytes(reader.llm, "vllm:kv_offload_load_bytes") == read_bytes
        assert restored.outputs[0].token_ids == gpu.outputs[0].token_ids


class _MambaStateInspector:
    """Worker extension to poison and read live Mamba2 conv and SSM states."""

    vllm_config: VllmConfig

    def poison_mamba_cache(self) -> None:
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.mamba.abstract import MambaBase

        for layer in get_layers_from_vllm_config(self.vllm_config, MambaBase).values():
            for state in layer.kv_cache:
                state[1:].view(torch.uint8).fill_(0x5A)
        torch.accelerator.synchronize()

    def read_mamba_states(
        self, blocks_by_hash: dict[bytes, int]
    ) -> dict[bytes, dict[str, tuple[bytes, bytes, bytes, bytes]]]:
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.mamba.abstract import MambaBase

        hf = self.vllm_config.model_config.hf_text_config
        tp = self.vllm_config.parallel_config.tensor_parallel_size
        x_dim = hf.mamba_d_ssm // tp
        state_dim = hf.mamba_d_state
        layers = sorted(
            get_layers_from_vllm_config(self.vllm_config, MambaBase).items()
        )
        torch.accelerator.synchronize()
        out: dict[bytes, dict[str, tuple[bytes, bytes, bytes, bytes]]] = {}
        for block_hash, block_id in blocks_by_hash.items():
            per_layer: dict[str, tuple[bytes, bytes, bytes, bytes]] = {}
            for name, layer in layers:
                conv = layer.kv_cache[0][block_id]
                ssm = layer.kv_cache[1][block_id]
                x, b, c = conv.split((x_dim, state_dim, state_dim), dim=0)
                per_layer[name] = tuple(  # type: ignore[assignment]
                    t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    for t in (x, b, c, ssm)
                )
            out[block_hash] = per_layer
        return out


def _assemble_canonical_mamba(
    per_rank: list[dict[bytes, dict[str, tuple[bytes, bytes, bytes, bytes]]]],
) -> dict[bytes, dict[str, tuple[bytes, bytes, bytes, bytes]]]:
    rank0 = per_rank[0]
    assembled: dict[bytes, dict[str, tuple[bytes, bytes, bytes, bytes]]] = {}
    for block_hash, layers in rank0.items():
        per_layer: dict[str, tuple[bytes, bytes, bytes, bytes]] = {}
        for name, (_, b0, c0, _) in layers.items():
            for rank_states in per_rank[1:]:
                _, br, cr, _ = rank_states[block_hash][name]
                assert br == b0 and cr == c0
            per_layer[name] = (
                b"".join(r[block_hash][name][0] for r in per_rank),
                b0,
                c0,
                b"".join(r[block_hash][name][3] for r in per_rank),
            )
        assembled[block_hash] = per_layer
    return assembled


def _cached_mamba_blocks(llm: LLM) -> dict[bytes, int]:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core_client import InprocClient

    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    scheduler = client.engine_core.scheduler
    assert isinstance(scheduler, Scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    return {
        get_block_hash(block.block_hash): block.block_id
        for block in pool.blocks
        if block.block_hash is not None and get_group_id(block.block_hash) == 1
    }


def _write_tiny_falcon_h1(model_dir) -> None:
    torch.manual_seed(0)
    cfg = FalconH1Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mamba_d_ssm=256,
        mamba_n_heads=4,
        mamba_d_head=64,
        mamba_n_groups=1,
        mamba_d_state=64,
        mamba_d_conv=4,
        mamba_chunk_size=64,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
    )
    AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).save_pretrained(
        model_dir
    )


@multi_gpu_test(num_gpus=2)
def test_mamba2_canonical_fs_cross_tp(tmp_path, monkeypatch, request):
    """TP1 and TP2 share sharded and replicated Mamba2 states bidirectionally."""
    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    get_conv_state_layout.cache_clear()
    request.addfinalizer(
        lambda: (monkeypatch.undo(), get_conv_state_layout.cache_clear())
    )
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBNHC")
    model_dir = tmp_path / "model"
    fs_dir = tmp_path / "fs"
    _write_tiny_falcon_h1(model_dir)

    block_size = 256
    prefix_a = [16 + (i * 7) % 100 for i in range(2 * block_size)]
    prefix_b = [128 + (i * 11) % 100 for i in range(2 * block_size)]
    sampling = SamplingParams(temperature=0, max_tokens=1)

    def make_llm(tp: int, access_mode: str) -> LLM:
        return LLM(
            model=str(model_dir),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=tp,
            distributed_executor_backend="mp",
            enforce_eager=True,
            async_scheduling=False,
            enable_prefix_caching=True,
            max_model_len=3 * block_size,
            max_num_batched_tokens=block_size,
            max_num_seqs=1,
            block_size=block_size,
            num_gpu_blocks_override=12,
            disable_log_stats=False,
            gpu_memory_utilization=0.1,
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="float32",
            attention_config={"backend": "TRITON_ATTN"},
            worker_extension_cls=f"{__name__}._MambaStateInspector",
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "spec_name": "TieringOffloadingSpec",
                    "canonical_layout": True,
                    "cpu_bytes_to_use": 8 << 20,
                    "access_mode": access_mode,
                    "secondary_tiers": [
                        {
                            "type": "fs",
                            "root_dir": str(fs_dir),
                            "n_read_threads": 2,
                            "n_write_threads": 2,
                        }
                    ],
                },
            ),
        )

    def read_states(llm: LLM, tp: int, blocks: dict[bytes, int]):
        assert len(blocks) == 1
        per_rank = llm.collective_rpc("read_mamba_states", args=(blocks,))
        assert len(per_rank) == tp
        return _assemble_canonical_mamba(per_rank)

    def verify_hit(
        llm: LLM, tp: int, prefix: list[int], expected_states, expected_tokens
    ) -> dict[bytes, int]:
        llm.llm_engine.do_log_stats()
        before_read = _offload_bytes(llm, TieringOffloadingMetrics.READ_BYTES)
        llm.collective_rpc("poison_mamba_cache")
        res = llm.generate(
            [TokensPrompt(prompt_token_ids=prefix + [7])],
            sampling,
            use_tqdm=False,
        )[0]
        assert res.num_cached_tokens == len(prefix)
        llm.llm_engine.do_log_stats()
        assert _offload_bytes(llm, TieringOffloadingMetrics.READ_BYTES) > before_read
        blocks = _cached_mamba_blocks(llm)
        assert read_states(llm, tp, blocks) == expected_states
        assert list(res.outputs[0].token_ids) == expected_tokens
        return blocks

    # 1. TP=1 writes prefix_a (2 attention blocks + 1 Mamba boundary block = 3 files).
    llm = make_llm(1, "write")
    try:
        res_a1 = llm.generate(
            [TokensPrompt(prompt_token_ids=prefix_a + [7])],
            sampling,
            use_tqdm=False,
        )[0]
        assert res_a1.num_cached_tokens == 0
        blocks_a = _cached_mamba_blocks(llm)
        states_a = read_states(llm, 1, blocks_a)
        tokens_a = list(res_a1.outputs[0].token_ids)
        assert any(
            all(any(part) for part in parts)
            for layers in states_a.values()
            for parts in layers.values()
        )
        _poll_until(
            lambda engine=llm.llm_engine: (
                (engine.step() or True) and _num_fs_tier_files(fs_dir) >= 3
            ),
            timeout_s=30,
            what="TP1 attention and Mamba2 file stores",
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    # 2. Single TP=2 engine loads prefix_a (TP1 -> TP2), then writes prefix_b.
    llm = make_llm(2, "readwrite")
    try:
        blocks_a2 = verify_hit(llm, 2, prefix_a, states_a, tokens_a)
        res_b2 = llm.generate(
            [TokensPrompt(prompt_token_ids=prefix_b + [7])],
            sampling,
            use_tqdm=False,
        )[0]
        assert res_b2.num_cached_tokens == 0
        blocks_b2 = {
            h: bid for h, bid in _cached_mamba_blocks(llm).items() if h not in blocks_a2
        }
        states_b = read_states(llm, 2, blocks_b2)
        tokens_b = list(res_b2.outputs[0].token_ids)
        assert states_b != states_a
        _poll_until(
            lambda engine=llm.llm_engine: (
                (engine.step() or True) and _num_fs_tier_files(fs_dir) >= 6
            ),
            timeout_s=30,
            what="TP2 attention and Mamba2 file stores",
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    # 3. Fresh TP=1 consumer loads prefix_b (TP2 -> TP1).
    llm = make_llm(1, "read")
    try:
        verify_hit(llm, 1, prefix_b, states_b, tokens_b)
    finally:
        llm.llm_engine.engine_core.shutdown()


def test_tiering_cache_reset_resumes_promotions_on_idle_engine(
    tmp_path, monkeypatch
) -> None:
    """A cache reset that flushes in-flight stores holds their primary slots
    until workers report those stores. The engine must keep stepping to collect
    the reports even with no request left so those slots return to the pool."""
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

    def record_reset(self, flushed_keys=(), *, reset_id: int = 0) -> None:
        reset_cache(self, flushed_keys, reset_id=reset_id)
        held.set()

    def record_flushed(self, fatal_keys=(), *, reset_id: int = 0) -> None:
        released.set()
        on_reset_flushed(self, fatal_keys, reset_id=reset_id)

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


def test_p2p_cache_reset_with_absent_decoder(monkeypatch, reserve_ports):
    """A real prefill engine can reset while its decoder never fetches KV."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    (port,) = reserve_ports(1)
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
                "secondary_tiers": [{"type": "p2p", "host": "127.0.0.1", "port": port}],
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
