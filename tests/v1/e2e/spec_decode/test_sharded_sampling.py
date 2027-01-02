# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-sharded sampling must be a drop-in for replicated sampling under
speculative decoding.

The non-spec arm of this claim lives in tests/v1/e2e/general/
test_sharded_sampling.py. Spec decode is the harder case: draft tokens give
each request a different number of logits rows, so the shard plan's
per-request arithmetic and the rejection sampler are both exercised.
"""

import pytest
import torch

from tests.utils import wait_for_memory_to_settle
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from .utils import (
    _skip_if_insufficient_gpus_for_tp,
    assert_spec_decode_metrics,
    get_test_prompts,
    greedy_sampling,
)

# Even with in-process scheduling, near-tie tokens still flip on up to 3 of 20
# prompts in CI, greedy and seeded. A sharding bug diverges wholesale instead.
MAX_DIVERGENT_PROMPTS = 3


def _is_sharded_sampling_active(worker) -> bool:
    return worker.model_runner.batch_sharder is not None


def test_mtp_sharded_sampling_equivalence(monkeypatch: pytest.MonkeyPatch):
    """Batch-sharded sampling must match replicated sampling under MTP spec
    decoding, up to measured near-tie noise."""
    tp_size = 2
    _skip_if_insufficient_gpus_for_tp(tp_size)
    model_name = "Qwen/Qwen3.5-0.8B-Base"
    test_prompts = get_test_prompts(mm_enabled=False, num_prompts=20)

    with monkeypatch.context() as m:
        # Required for the collective_rpc mode check below.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        # Queue every request before the first step, so both boots schedule
        # the same batches -- see tests/v1/e2e/general/test_sharded_sampling.py.
        m.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # The warm-up boot below works only through the on-disk autotune cache.
        m.setenv("TRITON_CACHE_AUTOTUNING", "1")

        def run(disable_sharding: bool):
            llm = LLM(
                model=model_name,
                tensor_parallel_size=tp_size,
                enable_batch_sharded_sampling=not disable_sharding,
                speculative_config={
                    "method": "mtp",
                    "num_speculative_tokens": 1,
                    "max_model_len": 2048,
                },
                max_model_len=2048,
                limit_mm_per_prompt={"image": 0, "video": 0},
                # More requests than ranks, so round-robin slot ownership
                # splits the batch across both ranks.
                max_num_seqs=len(test_prompts),
                # Timing-based kernel selection is the dominant source of
                # cross-boot numeric noise; disable for a tight comparison.
                enable_flashinfer_autotune=False,
            )
            try:
                # Guard against a vacuous comparison: verify every worker is
                # in the intended sampling mode.
                modes = llm.llm_engine.collective_rpc(_is_sharded_sampling_active)
                assert all(mode == (not disable_sharding) for mode in modes)
                greedy = llm.chat(test_prompts, greedy_sampling())
                seeded = llm.chat(
                    test_prompts,
                    SamplingParams(temperature=1.0, seed=33, max_tokens=10),
                )
                return greedy, seeded
            finally:
                del llm
                torch.accelerator.empty_cache()
                cleanup_dist_env_and_memory()
                wait_for_memory_to_settle()

        # On a cold cache each TP rank autotunes the GDN Triton kernels on its
        # own and may pick a config that sums in a different order; later boots
        # all load one cached config. Warm the cache so the compared boots match.
        run(disable_sharding=True)

        ref_greedy, ref_seeded = run(disable_sharding=True)
        shard_greedy, shard_seeded = run(disable_sharding=False)

        # A sharding bug shows up as wholesale divergence, not isolated flips.
        for name, ref_outputs, shard_outputs in (
            ("greedy", ref_greedy, shard_greedy),
            ("seeded", ref_seeded, shard_seeded),
        ):
            divergent = []
            for i, (ref, out) in enumerate(zip(ref_outputs, shard_outputs)):
                if list(ref.outputs[0].token_ids) != list(out.outputs[0].token_ids):
                    divergent.append(i)
                    print(
                        f"{name} prompt {i} diverged:\n"
                        f"  replicated: {ref.outputs[0].text!r}\n"
                        f"  sharded:    {out.outputs[0].text!r}"
                    )
            assert len(divergent) <= MAX_DIVERGENT_PROMPTS, (
                f"{name}: {len(divergent)}/{len(ref_outputs)} prompts diverged "
                f"at {divergent}, beyond near-tie noise"
            )


def _dspark_sharding_state(worker) -> tuple[bool, bool]:
    speculator = worker.model_runner.speculator
    draft_logits = speculator.draft_logits
    sharded = draft_logits is not None and draft_logits.row_mapping is not None
    return sharded, speculator._sharded_sequential_comm is not None


def test_dspark_sharded_sampling_equivalence(monkeypatch: pytest.MonkeyPatch):
    """Batch-sharded sampling, including the sharded draft logits cache and
    the batch-sharded DSpark sequential sampling loop, must match replicated
    sampling up to near-tie noise."""
    tp_size = 2
    _skip_if_insufficient_gpus_for_tp(tp_size)
    test_prompts = get_test_prompts(mm_enabled=False, num_prompts=32)

    with monkeypatch.context() as m:
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        m.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        m.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")

        def run(disable_sharding: bool):
            llm = LLM(
                model="Qwen/Qwen3-4B-FP8",
                tensor_parallel_size=tp_size,
                enable_batch_sharded_sampling=not disable_sharding,
                speculative_config={
                    "method": "dspark",
                    "model": "deepseek-ai/dspark_qwen3_4b_block7",
                    "num_speculative_tokens": 7,
                    "draft_sample_method": "probabilistic",
                },
                max_model_len=2048,
                max_num_seqs=len(test_prompts),
                enable_flashinfer_autotune=False,
                # Under torch.compile, Inductor benchmarks reduction block sizes
                # per boot, so the two boots could otherwise sum in different orders.
                compilation_config={"inductor_compile_config": {"deterministic": True}},
            )
            try:
                states = llm.llm_engine.collective_rpc(_dspark_sharding_state)
                for state in states:
                    # (draft logits cache sharded, sequential loop sharded)
                    assert state == (not disable_sharding, not disable_sharding)
                greedy = llm.chat(test_prompts, greedy_sampling())
                seeded = llm.chat(
                    test_prompts,
                    SamplingParams(temperature=1.0, seed=33, max_tokens=32),
                )
                return greedy, seeded
            finally:
                llm.llm_engine.engine_core.shutdown()
                del llm
                torch.accelerator.empty_cache()
                cleanup_dist_env_and_memory()
                wait_for_memory_to_settle()

        ref_greedy, ref_seeded = run(disable_sharding=True)
        shard_greedy, shard_seeded = run(disable_sharding=False)

        for name, ref_outputs, shard_outputs in (
            ("greedy", ref_greedy, shard_greedy),
            ("seeded", ref_seeded, shard_seeded),
        ):
            divergent = [
                i
                for i, (ref, out) in enumerate(zip(ref_outputs, shard_outputs))
                if list(ref.outputs[0].token_ids) != list(out.outputs[0].token_ids)
            ]
            assert len(divergent) <= MAX_DIVERGENT_PROMPTS, (
                f"{name}: {len(divergent)}/{len(ref_outputs)} prompts diverged "
                f"at {divergent}, beyond near-tie noise"
            )


def test_dspark_draft_tensor_parallel_size_one(vllm_runner):
    """A draft TP size of 1 must start next to a TP 2 target: values derived from
    the target TP size do not apply to the draft."""
    tp_size = 2
    _skip_if_insufficient_gpus_for_tp(tp_size)
    with vllm_runner(
        "Qwen/Qwen3-4B-FP8",
        tensor_parallel_size=tp_size,
        speculative_config={
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "draft_tensor_parallel_size": 1,
        },
        max_model_len=2048,
        enforce_eager=True,
        disable_log_stats=False,
    ) as runner:
        runner.llm.chat(
            get_test_prompts(mm_enabled=False, num_prompts=20), greedy_sampling()
        )
        metrics = runner.llm.get_metrics()
    # Observed acceptance length over three runs: 2.49-2.52.
    assert_spec_decode_metrics(
        metrics,
        expected_acceptance_rate=None,
        expected_acceptance_len=2.0,
        context="DSpark draft TP 1 under target TP 2",
    )
