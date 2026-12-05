# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end CUDA coverage for NaN fault tolerance.

The suite uses Qwen3-0.6B and needs only one CUDA GPU. It bounds the KV cache
to 32 blocks, so it is suitable for an H200 (and substantially smaller GPUs).

Run all scenarios from the repository root:

    CUDA_VISIBLE_DEVICES=0 \
      .venv/bin/python -m pytest -sv \
      tests/v1/e2e/general/test_nan_fault_tolerance.py

Run only the production-like async CUDA-graph scenarios:

    CUDA_VISIBLE_DEVICES=0 \
      .venv/bin/python -m pytest -sv \
      tests/v1/e2e/general/test_nan_fault_tolerance.py \
      -k "cudagraph and async"
"""

import pytest
import torch

from tests.conftest import VllmRunner
from tests.models.utils import check_logprobs_close
from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.inputs import TokensPrompt
from vllm.outputs import RequestOutput
from vllm.platforms import current_platform
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.metrics.reader import Counter

MODEL = "Qwen/Qwen3-0.6B"
FORCED_TOKEN_ID = 42
MAX_TOKENS = 8


def _corrupted_requests(runner: VllmRunner) -> int:
    return sum(
        metric.value
        for metric in runner.llm.get_metrics()
        if isinstance(metric, Counter) and metric.name == "vllm:corrupted_requests"
    )


def _model_runner(runner: VllmRunner):
    client = runner.llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    return client.engine_core.model_executor.driver_worker.worker.model_runner


def _assert_fault_tolerance_config(runner: VllmRunner) -> None:
    config = runner.llm.llm_engine.vllm_config
    assert config.parallel_config.fault_tolerance_config.enable_nan_fault_tolerance
    assert config.observability_config.enable_detect_nans_in_logits
    assert _model_runner(runner).kv_cache_config.needs_kv_cache_zeroing


def _record_full_cudagraph_replays(
    runner: VllmRunner, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
    model_runner = _model_runner(runner)
    manager = model_runner.cudagraph_manager
    assert manager is not None
    assert model_runner.decode_query_len in manager.captured_token_counts()

    calls = [0]
    original = manager.run_fullgraph

    def record_replay(batch_desc):
        calls[0] += 1
        return original(batch_desc)

    monkeypatch.setattr(manager, "run_fullgraph", record_replay)
    return calls


def _inject_one_nan(
    runner: VllmRunner,
    monkeypatch: pytest.MonkeyPatch,
    *,
    require_speculative_rows: bool,
) -> list[bool]:
    """Inject into raw target logits, after graph replay and before sampling."""
    model = _model_runner(runner).model
    original = model.compute_logits
    injected = [False]

    def compute_logits(hidden_states: torch.Tensor) -> torch.Tensor:
        logits = original(hidden_states)
        is_speculative_step = logits.shape[0] > 1
        if not injected[0] and (not require_speculative_rows or is_speculative_step):
            # Use the final row so speculative aggregation must associate a
            # non-leading target-logit row with the correct request.
            logits[-1, 0] = float("nan")
            injected[0] = True
        return logits

    monkeypatch.setattr(model, "compute_logits", compute_logits)
    return injected


def _run_abort_cache_recovery(
    runner: VllmRunner,
    *,
    expect_partial_output: bool,
    speculative: bool = False,
) -> None:
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        allowed_token_ids=[FORCED_TOKEN_ID],
    )
    # Keep enough prompt blocks for a cache hit after speculative verification.
    block_size = runner.llm.llm_engine.vllm_config.cache_config.block_size
    prompt = TokensPrompt(
        prompt_token_ids=[FORCED_TOKEN_ID]
        * max(256, (2 if speculative else 1) * block_size + 16)
    )

    corrupted_before = _corrupted_requests(runner)

    corrupted = runner.llm.generate(prompt, sampling_params)[0]
    assert corrupted.finished
    assert corrupted.outputs[0].finish_reason == "error"
    assert len(corrupted.outputs[0].token_ids) < MAX_TOKENS
    if expect_partial_output:
        assert corrupted.outputs[0].token_ids
        assert set(corrupted.outputs[0].token_ids) == {FORCED_TOKEN_ID}
    else:
        assert not corrupted.outputs[0].token_ids

    assert _corrupted_requests(runner) == corrupted_before + 1

    # A first-chunk failure leaves no prefix; a later failure retains the
    # previously validated prompt blocks.
    recovered = runner.llm.generate(prompt, sampling_params)[0]
    assert recovered.outputs[0].finish_reason == "length"
    assert list(recovered.outputs[0].token_ids) == [FORCED_TOKEN_ID] * MAX_TOKENS
    if expect_partial_output:
        assert recovered.num_cached_tokens is not None
        assert recovered.num_cached_tokens > 0
    else:
        assert recovered.num_cached_tokens == 0

    # A subsequent request must reuse the now-validated prefix.
    cached = runner.llm.generate(prompt, sampling_params)[0]
    assert cached.outputs[0].finish_reason == "length"
    assert list(cached.outputs[0].token_ids) == [FORCED_TOKEN_ID] * MAX_TOKENS
    assert cached.num_cached_tokens is not None
    assert cached.num_cached_tokens > 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires NVIDIA CUDA")
@single_gpu_only
def test_async_prefill_isolates_nan_in_shared_prefix_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A concurrent reader reuses the clean block and recomputes the poisoned one."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_RAISE_ON_LOGIT_NANS", "0")
    block_size = 16
    prefix = list(range(100, 100 + 2 * block_size))
    peer_prompt = TokensPrompt(prompt_token_ids=prefix + [200, 201, 202])
    sampling = SamplingParams(
        temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=3
    )

    with VllmRunner(
        MODEL,
        dtype="bfloat16",
        block_size=block_size,
        max_num_batched_tokens=24,
        max_model_len=64,
        max_num_seqs=2,
        num_gpu_blocks_override=32,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_nan_fault_tolerance=True,
        async_scheduling=True,
        enforce_eager=True,
        distributed_executor_backend="uni",
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm
        engine = llm.llm_engine
        assert isinstance(engine.engine_core, InprocClient)
        scheduler = engine.engine_core.engine_core.scheduler
        assert isinstance(scheduler, AsyncScheduler)
        worker = _model_runner(runner)
        corrupted_before = _corrupted_requests(runner)
        (writer_id,) = llm.enqueue(
            TokensPrompt(prompt_token_ids=prefix),
            SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )
        assert engine.step() == []
        writer = scheduler.requests[writer_id]
        assert writer.num_computed_tokens == 24
        (blocks,) = scheduler.kv_cache_manager.get_block_ids(writer_id)
        # Token 16 has real KV in the half-filled second block. The next
        # prefill reads it while completing that block.
        with torch.inference_mode(), torch.cuda.stream(worker.main_stream):
            worker.kv_caches[0][blocks[1], 0, 0, -1] = float("nan")

        assert engine.step() == []
        assert writer.num_computed_tokens == len(prefix)
        assert writer.num_in_flight_tokens == 8
        (peer_id,) = llm.enqueue(peer_prompt, sampling, use_tqdm=False)
        (failed,) = engine.step()
        assert scheduler.requests[peer_id].num_in_flight_tokens > 0
        assert isinstance(failed, RequestOutput)
        assert failed.outputs[0].finish_reason == "error"
        assert not failed.outputs[0].token_ids
        assert _corrupted_requests(runner) == corrupted_before + 1

        (peer,) = llm.wait_for_completion(output_type=RequestOutput, use_tqdm=False)
        assert peer.num_cached_tokens == block_size
        assert peer.outputs[0].finish_reason == "length"

        assert llm.reset_prefix_cache()
        (clean,) = llm.generate(peer_prompt, sampling, use_tqdm=False)
        assert clean.num_cached_tokens == 0
        assert clean.outputs[0].finish_reason == "length"
        check_logprobs_close(
            outputs_0_lst=runner._final_steps_generate_w_logprobs([clean]),
            outputs_1_lst=runner._final_steps_generate_w_logprobs([peer]),
            name_0="cold reference",
            name_1="concurrent reader",
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize(
    ("async_scheduling", "cudagraph_mode", "lazy_offload"),
    [
        (False, CUDAGraphMode.NONE, None),
        (True, CUDAGraphMode.NONE, None),
        (False, CUDAGraphMode.FULL_AND_PIECEWISE, None),
        (True, CUDAGraphMode.FULL_AND_PIECEWISE, None),
        (True, CUDAGraphMode.FULL_AND_PIECEWISE, False),
        (True, CUDAGraphMode.FULL_AND_PIECEWISE, True),
    ],
    ids=[
        "eager-sync",
        "eager-async",
        "cudagraph-sync",
        "cudagraph-async",
        "cudagraph-async-cpu-eager",
        "cudagraph-async-cpu-lazy",
    ],
)
@single_gpu_only
def test_nan_abort_cache_recovery(
    monkeypatch: pytest.MonkeyPatch,
    async_scheduling: bool,
    cudagraph_mode: CUDAGraphMode,
    lazy_offload: bool | None,
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_RAISE_ON_LOGIT_NANS", "0")

    with VllmRunner(
        MODEL,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        num_gpu_blocks_override=32,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_nan_fault_tolerance=True,
        # The injected NaN must be detected before this column is masked.
        masked_token_ids=[0],
        async_scheduling=async_scheduling,
        kv_transfer_config=(
            KVTransferConfig(
                kv_connector="SimpleCPUOffloadConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": 1 << 30,
                    "lazy_offload": lazy_offload,
                },
            )
            if lazy_offload is not None
            else None
        ),
        distributed_executor_backend="uni",
        disable_log_stats=False,
        enforce_eager=cudagraph_mode == CUDAGraphMode.NONE,
        compilation_config={
            "cudagraph_mode": cudagraph_mode,
            "cudagraph_capture_sizes": [1, 4],
        },
    ) as runner:
        _assert_fault_tolerance_config(runner)
        injected = _inject_one_nan(runner, monkeypatch, require_speculative_rows=False)
        replay_calls = (
            _record_full_cudagraph_replays(runner, monkeypatch)
            if cudagraph_mode != CUDAGraphMode.NONE
            else None
        )
        _run_abort_cache_recovery(runner, expect_partial_output=False)
        assert injected[0]
        if replay_calls is not None:
            assert replay_calls[0] > 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires NVIDIA CUDA")
@single_gpu_only
def test_async_cudagraph_ngram_nan_abort_cache_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise per-request NaN aggregation across speculative logit rows."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_RAISE_ON_LOGIT_NANS", "0")

    with VllmRunner(
        MODEL,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        num_gpu_blocks_override=32,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_nan_fault_tolerance=True,
        # The injected NaN must be detected before this column is masked.
        masked_token_ids=[0],
        async_scheduling=True,
        distributed_executor_backend="uni",
        disable_log_stats=False,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 3,
        },
        compilation_config={
            "cudagraph_mode": CUDAGraphMode.FULL_AND_PIECEWISE,
            "cudagraph_capture_sizes": [1, 4],
        },
    ) as runner:
        _assert_fault_tolerance_config(runner)
        injected = _inject_one_nan(runner, monkeypatch, require_speculative_rows=True)
        replay_calls = _record_full_cudagraph_replays(runner, monkeypatch)
        _run_abort_cache_recovery(runner, expect_partial_output=True, speculative=True)
        assert injected[0]
        assert replay_calls[0] > 0
