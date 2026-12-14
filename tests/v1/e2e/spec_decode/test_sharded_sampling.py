# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-sharded sampling and vocab-sharded verification must be drop-ins for
replicated sampling under speculative decoding.

The non-spec arm of this claim lives in tests/v1/e2e/general/
test_sharded_sampling.py. Spec decode is the harder case: draft tokens give
each request a different number of logits rows, so the shard plan's
per-request arithmetic and the rejection sampler are both exercised.
"""

import pytest
import torch

from tests.models.utils import check_logprobs_close
from tests.utils import wait_for_memory_to_settle
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from .utils import _skip_if_insufficient_gpus_for_tp, get_test_prompts, greedy_sampling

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


def _is_vocab_sharded_verification_active(worker) -> bool:
    return worker.model_runner.vocab_sharded_verifier is not None


def _record_vocab_sharded_compiles(worker) -> None:
    """Record compiles of the vocab-sharded verification kernels from now on."""
    from triton import knobs

    from vllm.v1.worker.gpu.spec_decode import vocab_sharded_verify

    previous = knobs.runtime.jit_post_compile_hook
    worker.vocab_sharded_compiles = compiles = []

    def hook(**kwargs):
        fn = kwargs["fn"]  # triton.runtime.jit.JitFunctionInfo
        if fn.module == vocab_sharded_verify.__name__:
            compiles.append(fn.name)
        return previous(**kwargs) if previous is not None else None

    knobs.runtime.jit_post_compile_hook = hook


def _spy_on_vocab_sharded_verifier(worker) -> None:
    """Count the steps the verifier took and the steps it left to the gathered
    path, to show that the test exercises both."""
    from vllm.v1.worker.gpu.spec_decode.vocab_sharded_verify import (
        VocabShardedVerifier,
    )

    original = VocabShardedVerifier.__call__
    worker.verifier_steps = steps = {"taken": 0, "skipped": 0}

    def spy(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        steps["taken" if output is not None else "skipped"] += 1
        return output

    VocabShardedVerifier.__call__ = spy  # type: ignore[method-assign]


def _take_verifier_steps(worker) -> dict[str, int]:
    steps = dict(worker.verifier_steps)
    worker.verifier_steps.update(taken=0, skipped=0)
    return steps


def _vocab_sharded_late_compiles(worker) -> list[str]:
    return worker.vocab_sharded_compiles


@pytest.mark.parametrize("draft_sample_method", ["greedy", "probabilistic"])
def test_vocab_sharded_verification_equivalence(
    monkeypatch: pytest.MonkeyPatch, draft_sample_method: str
):
    """Vocab-sharded verification must match gathered verification for greedy
    and top-k requests (also with top-p and min_p, min_tokens, and a thinking
    budget) up to near-tie noise, and requests it does not cover (repetition
    penalty, logit bias, logprobs) must keep their gathered-path outputs, also
    when they share steps with covered requests."""
    from transformers import AutoTokenizer

    tp_size = 2
    _skip_if_insufficient_gpus_for_tp(tp_size)
    model_name = "Qwen/Qwen3-0.6B"
    test_prompts = get_test_prompts(mm_enabled=False, num_prompts=20)
    top_k = SamplingParams(temperature=1.0, top_k=20, seed=33, max_tokens=32)
    penalty = SamplingParams(
        temperature=1.0, top_k=20, repetition_penalty=1.3, seed=33, max_tokens=32
    )
    # Frequent tokens as stop tokens: min_tokens masks them for the first
    # min_tokens tokens only, and they then end most requests.
    min_tokens = 8
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    stop = tokenizer.encode(", the.", add_special_tokens=False)
    thinking_budget = 4
    # A frequent token, masked in every request (the verifier masks its own
    # columns of it before the thinking budget forces </think>).
    masked = tokenizer.encode(" and", add_special_tokens=False)
    sampling = {
        "greedy": greedy_sampling(),
        "top_k": top_k,
        "top_p_min_p": SamplingParams(
            temperature=1.0, top_k=20, top_p=0.8, min_p=0.05, seed=33, max_tokens=32
        ),
        "min_tokens": SamplingParams(
            temperature=1.0,
            top_k=20,
            min_tokens=min_tokens,
            stop_token_ids=stop,
            seed=33,
            max_tokens=32,
        ),
        "thinking_budget": SamplingParams(
            temperature=1.0,
            top_k=20,
            thinking_token_budget=thinking_budget,
            seed=33,
            max_tokens=32,
        ),
        "penalty": penalty,
        "logit_bias": SamplingParams(
            temperature=1.0,
            top_k=20,
            logit_bias={token: 4.0 for token in stop},
            seed=33,
            max_tokens=32,
        ),
        # Covered and uncovered requests in the same steps.
        "mixed": [penalty if i % 2 else top_k for i in range(len(test_prompts))],
        "logprobs": SamplingParams(temperature=0, logprobs=5, max_tokens=16),
    }

    with monkeypatch.context() as m:
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        m.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

        verifier_steps: dict[str, dict[str, int]] = {}

        def run(enabled: bool):
            llm = LLM(
                model=model_name,
                tensor_parallel_size=tp_size,
                speculative_config={
                    "method": "draft_model",
                    "model": model_name,
                    "num_speculative_tokens": 3,
                    "draft_sample_method": draft_sample_method,
                    "vocab_sharded_verification": enabled,
                },
                max_model_len=2048,
                max_num_seqs=len(test_prompts),
                reasoning_parser="qwen3",
                masked_token_ids=masked,
                enable_flashinfer_autotune=False,
            )
            try:
                modes = llm.llm_engine.collective_rpc(
                    _is_vocab_sharded_verification_active
                )
                assert all(mode == enabled for mode in modes)
                llm.llm_engine.collective_rpc(_record_vocab_sharded_compiles)
                if enabled:
                    llm.llm_engine.collective_rpc(_spy_on_vocab_sharded_verifier)
                outputs = {}
                for name, params in sampling.items():
                    outputs[name] = llm.chat(test_prompts, params)
                    if enabled:
                        (steps, *_) = llm.llm_engine.collective_rpc(
                            _take_verifier_steps
                        )
                        verifier_steps[name] = steps
                # The verifier warms up its kernels at startup, so serving
                # does not compile them.
                late = llm.llm_engine.collective_rpc(_vocab_sharded_late_compiles)
                assert late == [[]] * len(late), late
                return outputs
            finally:
                del llm
                torch.accelerator.empty_cache()
                cleanup_dist_env_and_memory()
                wait_for_memory_to_settle()

        ref = run(enabled=False)
        out = run(enabled=True)

    # The stop tokens are masked below min_tokens and end requests after it.
    lengths = [len(r.outputs[0].token_ids) for r in ref["min_tokens"]]
    assert min(lengths) >= min_tokens and min(lengths) < 32, lengths
    for name in out:
        for o in out[name]:
            assert not set(masked) & set(o.outputs[0].token_ids), (name, o.outputs[0])
    # The budget ends every request's reasoning: <think>, the budget, </think>.
    end = tokenizer.convert_tokens_to_ids("</think>")
    for r in ref["thinking_budget"]:
        assert end in r.outputs[0].token_ids[: thinking_budget + 2], r.outputs[0].text
    for name in (
        "greedy",
        "top_k",
        "top_p_min_p",
        "min_tokens",
        "thinking_budget",
        "penalty",
        "logit_bias",
        "mixed",
    ):
        divergent = [
            i
            for i, (r, o) in enumerate(zip(ref[name], out[name]))
            if list(r.outputs[0].token_ids) != list(o.outputs[0].token_ids)
        ]
        assert len(divergent) <= MAX_DIVERGENT_PROMPTS, (
            f"{name}: {len(divergent)}/{len(ref[name])} prompts diverged "
            f"at {divergent}, beyond near-tie noise"
        )
    check_logprobs_close(
        outputs_0_lst=[
            (r.outputs[0].token_ids, r.outputs[0].text, r.outputs[0].logprobs)
            for r in ref["logprobs"]
        ],
        outputs_1_lst=[
            (o.outputs[0].token_ids, o.outputs[0].text, o.outputs[0].logprobs)
            for o in out["logprobs"]
        ],
        name_0="gathered",
        name_1="vocab_sharded",
    )
    # The comparison is not vacuous: covered batches ran on the verifier, and
    # batches with an uncovered request fell back to the gathered path.
    for name in ("greedy", "top_k", "top_p_min_p", "min_tokens", "thinking_budget"):
        assert verifier_steps[name]["taken"] > 0, (name, verifier_steps)
    for name in ("penalty", "logit_bias", "mixed", "logprobs"):
        assert verifier_steps[name]["skipped"] > 0, (name, verifier_steps)
