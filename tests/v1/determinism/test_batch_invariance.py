# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import random

import pytest
import torch
from transformers import AutoTokenizer
from utils import (
    BACKENDS,
    TEST_MODEL,
    _extract_step_logprobs,
    _prompt_with_tokens,
    _random_prompt,
    skip_if_not_cuda_alike,
    skip_unsupported,
)

import vllm.envs as envs
from vllm import LLM, SamplingParams
from vllm.config import ModelConfig, VllmConfig
from vllm.inputs import TokensPrompt
from vllm.model_executor.determinism import batch_invariant as bi
from vllm.model_executor.determinism.batch_invariant import (
    enable_batch_invariant_mode,
    softmax_batch_invariant,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.platforms import current_platform
from vllm.transformers_utils.config import get_config
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_sampling
from vllm.v1.worker.gpu.sample.logprob import (
    compute_token_logprobs,
    compute_topk_scores,
    register_flashinfer_sampling_warmups,
)


@skip_unsupported
@pytest.mark.flaky(reruns=3)
@pytest.mark.timeout(1000)
@pytest.mark.parametrize(
    "backend",
    BACKENDS,
)
@pytest.mark.parametrize("rms_norm_impl", ["default", "vllm_c"])
def test_v1_generation_is_deterministic_across_batch_sizes_with_needle(
    backend,
    rms_norm_impl,
):
    """Ensures that the same request (the 'needle' prompt) yields identical output
    whether run alone (bs=1) or mixed into a larger batch (e.g., bs=64),
    using the high-level v1 LLM() API only (no manual batching).

    Strategy:
    - Create a single LLM engine configured for the larger batch limit (N).
    - Compute a baseline output for the needle prompt when it is run alone.
    - For many trials, generate a mixed batch (size N) where the needle appears
      at a random position among random filler prompts using the same engine.
    - Track how many trials match vs mismatch, and report totals at the end.
      The test fails if any mismatches occur, but we still dump pass/fail
      counts.

    Notes:
    - Use seeded stochastic sampling with a fixed seed to test determinism.
    - Outputs are intentionally longer and sampled at higher temperature/top_p
      to produce a more random-sounding phrase, yet remain deterministic by
      seed.
    - Keep max_tokens and max_model_len bounded for speed and memory use.

    """
    seed = int(os.getenv("VLLM_TEST_SEED", "12345"))
    random.seed(seed)

    attention_config = {"backend": backend}
    # Force the C++ RMSNorm implementation so we actually exercise the
    # num_tokens-dependent block-size branches.
    kernel_config = None
    if rms_norm_impl == "vllm_c":
        kernel_config = {
            "ir_op_priority": {
                "rms_norm": ["vllm_c"],
                "fused_add_rms_norm": ["vllm_c"],
            }
        }
    # Allow overrides from environment (useful for CI tuning)
    # "facebook/opt-125m" is too small, doesn't reliably test determinism
    model = TEST_MODEL
    num_trials = int(os.getenv("VLLM_NEEDLE_TRIALS", "5"))
    max_batch_size = int(os.getenv("VLLM_NEEDLE_BATCH_SIZE", "128"))
    min_random_prompt = int(os.getenv("VLLM_MIN_PROMPT", "1024"))
    max_random_prompt = int(os.getenv("VLLM_MAX_PROMPT", "2048"))
    assert max_batch_size >= 2, "Batch size should be >= 2 to mix needle."

    # Keep GPU memory usage low to avoid startup allocation failures.
    gpu_mem_util = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.5"))
    max_model_len = int(os.getenv("VLLM_MAX_MODEL_LEN", "5120"))

    # Sampling parameters: longer outputs with a more random-sounding
    # continuation,but still deterministic due to fixed seed.
    temperature = float(os.getenv("VLLM_NEEDLE_TEMPERATURE", "0.0"))
    top_p = float(os.getenv("VLLM_NEEDLE_TOP_P", "0.95"))
    max_tokens = int(os.getenv("VLLM_NEEDLE_MAX_TOKENS", "128"))

    sampling = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=20240919,
    )

    needle_prompt = "There once was a "

    llm = None
    try:
        llm = LLM_with_max_seqs(
            model=model,
            max_num_seqs=max_batch_size,
            gpu_memory_utilization=gpu_mem_util,
            max_model_len=max_model_len,
            attention_config=attention_config,
            kernel_config=kernel_config,
        )

        # Baseline generation for the needle prompt alone.
        baseline_out = llm.generate([needle_prompt], sampling)
        assert len(baseline_out) == 1
        assert len(baseline_out[0].outputs) >= 1
        baseline_text = baseline_out[0].outputs[0].text

        mismatches = 0

        for _ in range(num_trials):
            # Create a batch of size `max_batch_size` and insert the needle at
            # a random index
            prompts: list[str] = []
            batch_size = random.randint(max_batch_size // 2, max_batch_size)
            needle_pos = random.randint(0, batch_size - 1)
            for i in range(batch_size):
                if i == needle_pos:
                    prompts.append(needle_prompt)
                else:
                    prompts.append(_random_prompt(min_random_prompt, max_random_prompt))

            # Generate with the same engine but in a larger batch.
            outputs = llm.generate(prompts, sampling)
            # Find the needle output by position
            needle_output = outputs[needle_pos]
            assert needle_output.prompt == needle_prompt
            assert len(needle_output.outputs) >= 1
            text = needle_output.outputs[0].text

            if text != baseline_text:
                print(f"{text}\n\n== Not the same as ==\n\n{baseline_text}\n\n")
                mismatches += 1

        passes = num_trials - mismatches
        # Dump how many passed vs failed
        print(
            f"[determinism] total={num_trials}, passed={passes}, "
            f"failed={mismatches}, max_batch_size={max_batch_size}"
        )

        if mismatches > 0:
            pytest.fail(
                f"Nondeterministic outputs detected: {mismatches} failed out "
                f"of {num_trials} trials (max_batch_size={max_batch_size})."
            )

    finally:
        # Ensure engines are shutdown to free GPU/VRAM across test sessions
        if llm is not None:
            with contextlib.suppress(Exception):
                llm.llm_engine.engine_core.shutdown()


@skip_unsupported
@pytest.mark.parametrize(
    "backend",
    BACKENDS,
)
@pytest.mark.parametrize(
    "block_m,block_n",
    [(16, 16), (8, 16)],
)
def test_logprobs_bitwise_batch_invariance_bs1_vs_bsN(
    backend,
    block_m,
    block_n,
):
    seed = int(os.getenv("VLLM_TEST_SEED", "12345"))
    random.seed(seed)
    tp_size = int(os.getenv("VLLM_TEST_TP_SIZE", "1"))

    llm = LLM(
        model=TEST_MODEL,
        tensor_parallel_size=tp_size,
        disable_custom_all_reduce=os.getenv("VLLM_TEST_DISABLE_CUSTOM_AR") == "1",
        max_num_seqs=128,
        max_model_len=8192,
        dtype="auto",  # not everything is supported
        attention_config={
            "backend": backend,
            "flex_attn_block_m": block_m,
            "flex_attn_block_n": block_n,
        },
    )

    prompts = [_prompt_with_tokens(random.randint(1920, 2048)) for _ in range(32)]

    # Chunked prefill is covered by
    # test_logprobs_bitwise_batch_invariance_ragged_chunked_prefill below.

    sp = SamplingParams(
        temperature=0.6,
        top_p=1.0,
        max_tokens=16,
        seed=1234,
        logprobs=5,
    )

    # BS=1: run prompts individually and collect logprobs per step.
    print("\n" + "=" * 80)
    print("STARTING BS=1 RUNS (each prompt individually)")
    print("=" * 80 + "\n")

    bs1_logprobs_per_prompt = []
    bs1_tokens_per_prompt = []
    for idx, p in enumerate(prompts):
        print(f"\n[BS=1] Running prompt {idx}/{len(prompts)} - Preview: {p[:80]}...")
        outs = llm.generate([p], sp, use_tqdm=False)
        assert len(outs) == 1
        step_logprobs, token_ids = _extract_step_logprobs(outs[0])
        if step_logprobs is None:
            pytest.skip(
                "Logits are not available on RequestOutput; "
                "enable logprobs return to run this test."
            )
        bs1_logprobs_per_prompt.append(step_logprobs)
        bs1_tokens_per_prompt.append(token_ids)
        print(f"[BS=1] Prompt {idx} generated tokens: {token_ids}")

    # BS=N: run prompts in a batch and collect logprobs per step for each
    # prompt.
    print("\n" + "=" * 80)
    print(f"STARTING BS={len(prompts)} RUN (all prompts batched)")
    print("=" * 80 + "\n")

    outs_batched = llm.generate(prompts, sp, use_tqdm=False)
    assert len(outs_batched) == len(prompts)
    bsN_logprobs_per_prompt = []
    bsN_tokens_per_prompt = []

    print(f"\n[BS={len(prompts)}] Processing batched outputs...")
    for idx, o in enumerate(outs_batched):
        tokens = o.outputs[0].token_ids if o.outputs else "N/A"
        print(f"[BS={len(prompts)}] Prompt {idx} generated tokens: {tokens}")
        step_logprobs, token_ids = _extract_step_logprobs(o)
        if step_logprobs is None:
            pytest.skip(
                "Logits are not available on RequestOutput; "
                "enable logprobs return to run this test."
            )
        bsN_logprobs_per_prompt.append(step_logprobs)
        bsN_tokens_per_prompt.append(token_ids)

    # Compare step-by-step logprobs for each prompt between BS=1 and BS=N runs.
    failed_prompts = []
    for i, (logprobs_bs1, logprobs_bsN, tokens_bs1, tokens_bsN) in enumerate(
        zip(
            bs1_logprobs_per_prompt,
            bsN_logprobs_per_prompt,
            bs1_tokens_per_prompt,
            bsN_tokens_per_prompt,
        )
    ):
        if len(logprobs_bs1) != len(logprobs_bsN):
            reason = (
                f"Different number of steps: {len(logprobs_bs1)} (BS=1) "
                f"vs {len(logprobs_bsN)} (BS=N)"
            )
            failed_prompts.append(
                {
                    "prompt_idx": i,
                    "step": "all",
                    "reason": reason,
                    "prompt_preview": prompts[i][:100],
                    "bs1_tokens": tokens_bs1,
                    "bsN_tokens": tokens_bsN,
                }
            )
            continue

        # Check if tokens match first
        if tokens_bs1 != tokens_bsN:
            failed_prompts.append(
                {
                    "prompt_idx": i,
                    "step": "sampling",
                    "reason": "Different tokens sampled",
                    "prompt_preview": prompts[i][:100],
                    "bs1_tokens": tokens_bs1,
                    "bsN_tokens": tokens_bsN,
                    "bs1_all_logprobs": [
                        logprobs_bs1[s].tolist() for s in range(len(logprobs_bs1))
                    ],
                    "bsN_all_logprobs": [
                        logprobs_bsN[s].tolist() for s in range(len(logprobs_bsN))
                    ],
                }
            )
            continue

        for t, (a, b) in enumerate(zip(logprobs_bs1, logprobs_bsN)):
            if a.shape != b.shape:
                failed_prompts.append(
                    {
                        "prompt_idx": i,
                        "step": t,
                        "reason": f"Shape mismatch: {a.shape} vs {b.shape}",
                        "prompt_preview": prompts[i][:100],
                        "bs1_tokens": tokens_bs1,
                        "bsN_tokens": tokens_bsN,
                    }
                )
                break

            if not torch.equal(a, b):
                max_diff = torch.abs(a - b).max().item()
                # Print which token failed
                print(f"\n[DIVERGENCE] Prompt {i}, Token {t}: max_diff={max_diff:.6e}")
                bs1_tok = tokens_bs1[t] if t < len(tokens_bs1) else "N/A"
                bsN_tok = tokens_bsN[t] if t < len(tokens_bsN) else "N/A"
                print(f"  Token IDs: bs1={bs1_tok}, bsN={bsN_tok}")
                print(f"  BS=1 logprob: {a.tolist()}")
                print(f"  BS=N logprob: {b.tolist()}")
                failed_prompts.append(
                    {
                        "prompt_idx": i,
                        "step": t,
                        "reason": f"Bitwise mismatch (max_diff={max_diff:.6e})",
                        "prompt_preview": prompts[i][:100],
                        "bs1_tokens": tokens_bs1,
                        "bsN_tokens": tokens_bsN,
                        "bs1_all_logprobs": [
                            logprobs_bs1[s].tolist() for s in range(len(logprobs_bs1))
                        ],
                        "bsN_all_logprobs": [
                            logprobs_bsN[s].tolist() for s in range(len(logprobs_bsN))
                        ],
                    }
                )
                break

    # Print summary of all failures
    if failed_prompts:
        print(f"\n{'=' * 80}")
        fail_msg = (
            f"BATCH INVARIANCE FAILURES: {len(failed_prompts)}/"
            f"{len(prompts)} prompts failed"
        )
        print(fail_msg)
        print(f"{'=' * 80}")
        for fail in failed_prompts:
            print(f"\nPrompt {fail['prompt_idx']} (step {fail['step']}):")
            print(f"  Reason: {fail['reason']}")
            print(f"  Preview: {fail['prompt_preview']}...")

            # Always show the tokens
            if "bs1_tokens" in fail:
                print(f"  BS=1 tokens: {fail['bs1_tokens']}")
            if "bsN_tokens" in fail:
                print(f"  BS=N tokens: {fail['bsN_tokens']}")

            if "bs1_all_logprobs" in fail:
                print(f"  BS=1 logprobs for all {len(fail['bs1_all_logprobs'])} steps:")
                for step_idx, logprobs in enumerate(fail["bs1_all_logprobs"]):
                    print(f"    Step {step_idx}: {logprobs}")
                print(f"  BS=N logprobs for all {len(fail['bsN_all_logprobs'])} steps:")
                for step_idx, logprobs in enumerate(fail["bsN_all_logprobs"]):
                    print(f"    Step {step_idx}: {logprobs}")
        print(f"{'=' * 80}\n")

        # Fail the test with summary
        msg = (
            f"Batch invariance violated in {len(failed_prompts)}/"
            f"{len(prompts)} prompts. See output above for details."
        )
        pytest.fail(msg)


@skip_unsupported
@pytest.mark.parametrize(
    "backend",
    BACKENDS,
)
def test_logprobs_bitwise_batch_invariance_ragged_chunked_prefill(backend):
    """Batch invariance must hold when a prefill is split across chunks."""
    random.seed(int(os.getenv("VLLM_TEST_SEED", "12345")))

    prompts = (
        [_random_prompt(10, 50) for _ in range(8)]
        + [_random_prompt(300, 450) for _ in range(4)]
        + [_random_prompt(800, 1200) for _ in range(2)]
    )
    random.shuffle(prompts)

    # _random_prompt takes a word target, not a token count, and the ratio
    # depends on the tokenizer, so derive the budget rather than hardcode it:
    # half the longest prompt splits that prefill whatever TEST_MODEL is, while
    # the shorter prompts are still co-scheduled whole. Floor is max_num_seqs.
    tokenizer = AutoTokenizer.from_pretrained(TEST_MODEL)
    prompt_lens = [len(tokenizer(p).input_ids) for p in prompts]
    max_num_batched_tokens = max(len(prompts), max(prompt_lens) // 2)
    assert max_num_batched_tokens < max(prompt_lens), (
        f"a {max_num_batched_tokens}-token budget does not split the longest "
        f"prompt ({max(prompt_lens)} tokens), so nothing would be chunked"
    )

    sp = SamplingParams(
        temperature=0.6, top_p=1.0, max_tokens=16, seed=1234, logprobs=5
    )
    llm = LLM_with_max_seqs(
        model=TEST_MODEL,
        max_num_seqs=len(prompts),
        gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.5")),
        max_model_len=4096,
        attention_config={"backend": backend},
        max_num_batched_tokens=max_num_batched_tokens,
    )

    try:
        bs1 = []
        for p in prompts:
            out = llm.generate([p], sp, use_tqdm=False)[0]
            bs1.append(_extract_step_logprobs(out))
        if any(logprobs is None for logprobs, _ in bs1):
            pytest.skip("Logprobs are not available on RequestOutput.")

        outs_batched = llm.generate(prompts, sp, use_tqdm=False)
        assert len(outs_batched) == len(prompts)

        mismatches = []
        for i, out in enumerate(outs_batched):
            logprobs, tokens = _extract_step_logprobs(out)
            bs1_logprobs, bs1_tokens = bs1[i]
            n = prompt_lens[i]
            if tokens != bs1_tokens:
                mismatches.append(f"prompt {i} ({n} tokens): tokens differ")
            elif not torch.equal(bs1_logprobs, logprobs):
                delta = torch.max(torch.abs(bs1_logprobs - logprobs)).item()
                mismatches.append(
                    f"prompt {i} ({n} tokens): logprobs differ, max|delta|={delta:.3e}"
                )

        assert not mismatches, (
            "Batch invariance violated under chunked prefill "
            f"(max_num_batched_tokens={max_num_batched_tokens}): "
            + "; ".join(mismatches)
        )
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@skip_unsupported
@pytest.mark.parametrize(
    "backend",
    BACKENDS,
)
def test_simple_generation(backend):
    """Simple test that runs the model with a basic prompt and prints the output.
    Useful for quick smoke testing and debugging.
    """
    model = TEST_MODEL

    llm = LLM(
        model=model,
        max_num_seqs=1,
        tensor_parallel_size=int(os.getenv("VLLM_TP_SIZE", "1")),
        max_model_len=2048,
        dtype="auto",
        enable_prefix_caching=False,
        attention_config={"backend": backend},
    )

    prompt = "the capital of france is"
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=20,
    )

    print(f"\n{'=' * 80}")
    print("Running simple generation test")
    print(f"Prompt: '{prompt}'")
    print(f"{'=' * 80}\n")

    try:
        outputs = llm.generate([prompt], sampling_params)

        assert len(outputs) == 1
        output_text = outputs[0].outputs[0].text

        print(f"Output: '{output_text}'")
        print(f"\n{'=' * 80}")
        print(f"Full completion: '{prompt}{output_text}'")
        print(f"{'=' * 80}\n")

    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@skip_unsupported
@pytest.mark.parametrize(
    "backend",
    BACKENDS,
)
def test_logprobs_without_batch_invariance_should_fail(
    backend, monkeypatch: pytest.MonkeyPatch
):
    """This test is the inverse of test_logprobs_bitwise_batch_invariance_bs1_vs_bsN.
    It DISABLES batch invariance mode and expects to see non-deterministic behavior
    between BS=1 and BS=N runs. This demonstrates that batch invariance is actually
    doing something useful.

    The test will PASS if we detect differences (proving batch invariance matters).
    The test will FAIL if everything matches (suggesting batch invariance isn't needed).
    """
    # CRITICAL: Disable batch invariance for this test
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    seed = int(os.getenv("VLLM_TEST_SEED", "12345"))
    random.seed(seed)
    tp_size = int(os.getenv("VLLM_TEST_TP_SIZE", "1"))

    print(f"\n{'=' * 80}")
    print("BATCH INVARIANCE DISABLED: Expecting non-deterministic behavior")
    print(f"{'=' * 80}\n")

    llm = LLM(
        model=TEST_MODEL,
        tensor_parallel_size=tp_size,
        max_num_seqs=32,
        max_model_len=8192,
        dtype="auto",
        attention_config={"backend": backend},
    )

    # build ragged prompts to change shapes significantly across BS=1 vs BS=N
    long_min = int(os.getenv("VLLM_MIN_PROMPT", "768"))
    long_max = int(os.getenv("VLLM_MAX_PROMPT", "2048"))
    prompts: list[str] = []
    options = [
        (max(long_min, 1536), max(long_max, 3072)),  # very long
        (max(1024, long_min), max(2048, long_max)),  # long
        (256, 512),  # mid
        (10, 20),  # short
    ]

    for _ in range(32):
        lo, hi = random.choice(options)
        prompts.append(_random_prompt(lo, hi))

    sp = SamplingParams(
        temperature=0.6,
        top_p=1.0,
        max_tokens=8,
        seed=1234,
        logprobs=5,
    )

    # BS=1: run prompts individually and collect logprobs per step.
    print("\n" + "=" * 80)
    print("STARTING BS=1 RUNS (each prompt individually)")
    print("=" * 80 + "\n")

    bs1_logprobs_per_prompt = []
    bs1_tokens_per_prompt = []
    for idx, p in enumerate(prompts):
        print(f"\n[BS=1] Running prompt {idx}/{len(prompts)} - Preview: {p[:80]}...")
        outs = llm.generate([p], sp, use_tqdm=False)
        assert len(outs) == 1
        step_logprobs, token_ids = _extract_step_logprobs(outs[0])
        if step_logprobs is None:
            pytest.skip(
                "Logits are not available on RequestOutput; "
                "enable logprobs return to run this test."
            )
        bs1_logprobs_per_prompt.append(step_logprobs)
        bs1_tokens_per_prompt.append(token_ids)
        print(f"[BS=1] Prompt {idx} generated tokens: {token_ids}")

    # BS=N: run prompts in a batch and collect logprobs per step for each prompt.
    print("\n" + "=" * 80)
    print(f"STARTING BS={len(prompts)} RUN (all prompts batched)")
    print("=" * 80 + "\n")

    outs_batched = llm.generate(prompts, sp, use_tqdm=False)
    assert len(outs_batched) == len(prompts)
    bsN_logprobs_per_prompt = []
    bsN_tokens_per_prompt = []

    print(f"\n[BS={len(prompts)}] Processing batched outputs...")
    for idx, o in enumerate(outs_batched):
        tokens = o.outputs[0].token_ids if o.outputs else "N/A"
        print(f"[BS={len(prompts)}] Prompt {idx} generated tokens: {tokens}")
        step_logprobs, token_ids = _extract_step_logprobs(o)
        if step_logprobs is None:
            pytest.skip(
                "Logits are not available on RequestOutput; "
                "enable logprobs return to run this test."
            )
        bsN_logprobs_per_prompt.append(step_logprobs)
        bsN_tokens_per_prompt.append(token_ids)

    # Compare step-by-step logprobs for each prompt between BS=1 and BS=N runs.
    differences_found = []
    for i, (logprobs_bs1, logprobs_bsN, tokens_bs1, tokens_bsN) in enumerate(
        zip(
            bs1_logprobs_per_prompt,
            bsN_logprobs_per_prompt,
            bs1_tokens_per_prompt,
            bsN_tokens_per_prompt,
        )
    ):
        if len(logprobs_bs1) != len(logprobs_bsN):
            reason = (
                f"Different number of steps: {len(logprobs_bs1)} (BS=1) "
                f"vs {len(logprobs_bsN)} (BS=N)"
            )
            differences_found.append(
                {
                    "prompt_idx": i,
                    "step": "all",
                    "reason": reason,
                    "prompt_preview": prompts[i][:100],
                    "bs1_tokens": tokens_bs1,
                    "bsN_tokens": tokens_bsN,
                }
            )
            continue

        # Check if tokens match first
        if tokens_bs1 != tokens_bsN:
            differences_found.append(
                {
                    "prompt_idx": i,
                    "step": "sampling",
                    "reason": "Different tokens sampled",
                    "prompt_preview": prompts[i][:100],
                    "bs1_tokens": tokens_bs1,
                    "bsN_tokens": tokens_bsN,
                }
            )
            continue

        for t, (a, b) in enumerate(zip(logprobs_bs1, logprobs_bsN)):
            if a.shape != b.shape:
                differences_found.append(
                    {
                        "prompt_idx": i,
                        "step": t,
                        "reason": f"Shape mismatch: {a.shape} vs {b.shape}",
                        "prompt_preview": prompts[i][:100],
                        "bs1_tokens": tokens_bs1,
                        "bsN_tokens": tokens_bsN,
                    }
                )
                break

            if not torch.equal(a, b):
                max_diff = torch.abs(a - b).max().item()
                print(
                    f"\n[EXPECTED DIVERGENCE FOUND] Prompt {i}, "
                    f"Token {t}: max_diff={max_diff:.6e}"
                )
                bs1_tok = tokens_bs1[t] if t < len(tokens_bs1) else "N/A"
                bsN_tok = tokens_bsN[t] if t < len(tokens_bsN) else "N/A"
                print(f"  Token IDs: bs1={bs1_tok}, bsN={bsN_tok}")
                print(f"  BS=1 logprob: {a.tolist()}")
                print(f"  BS=N logprob: {b.tolist()}")
                differences_found.append(
                    {
                        "prompt_idx": i,
                        "step": t,
                        "reason": f"Bitwise mismatch (max_diff={max_diff:.6e})",
                        "prompt_preview": prompts[i][:100],
                        "bs1_tokens": tokens_bs1,
                        "bsN_tokens": tokens_bsN,
                    }
                )
                break

    # Print summary
    print(f"\n{'=' * 80}")
    if differences_found:
        success_msg = (
            f"✓ SUCCESS: Batch invariance is doing something! "
            f"Found {len(differences_found)}/{len(prompts)} prompts "
            f"with differences when batch invariance was DISABLED."
        )
        print(success_msg)
        print(f"{'=' * 80}")
        for diff in differences_found:
            print(f"\nPrompt {diff['prompt_idx']} (step {diff['step']}):")
            print(f"  Reason: {diff['reason']}")
            print(f"  Preview: {diff['prompt_preview']}...")
            if "bs1_tokens" in diff:
                print(f"  BS=1 tokens: {diff['bs1_tokens']}")
            if "bsN_tokens" in diff:
                print(f"  BS=N tokens: {diff['bsN_tokens']}")
        print(f"{'=' * 80}\n")
        # Test PASSES because we found differences (batch invariance matters!)
        return
    else:
        # Test FAILS because everything matched even without batch invariance
        fail_msg = (
            f"✗ UNEXPECTED: All {len(prompts)} prompts matched "
            f"between BS=1 and BS=N even with batch invariance DISABLED. "
            f"This suggests batch invariance might not be necessary, "
            f"or the test needs more sensitive prompts."
        )
        print(fail_msg)
        print(f"{'=' * 80}\n")
        pytest.fail(fail_msg)


@skip_unsupported
@pytest.mark.parametrize(
    "backend",
    ["TRITON_ATTN"]
    if current_platform.is_rocm() or current_platform.is_xpu()
    else ["FLASH_ATTN"],
)
def test_decode_logprobs_match_prefill_logprobs(
    backend,
):
    """Test that verifies decode logprobs match prefill logprobs.

    For each decoded token at position i:
    1. Run decode to generate N tokens and collect their logprobs
    2. For each position i in [0, N):
       - Take prefix = prompt + tokens[0:i]
       - Run prefill(prefix + tokens[i]) to get logprob of tokens[i]
       - Verify prefill logprob matches decode logprob bitwise

    This ensures that the logprobs from decode are consistent with what
    we would get if we ran prefill on each prefix.
    """
    seed = int(os.getenv("VLLM_TEST_SEED", "12345"))
    random.seed(seed)
    tp_size = int(os.getenv("VLLM_TEST_TP_SIZE", "1"))

    llm = LLM(
        model=TEST_MODEL,
        tensor_parallel_size=tp_size,
        max_num_seqs=32,
        max_model_len=8192,
        dtype="auto",
        attention_config={"backend": backend},
    )

    # Use a few test prompts
    num_test_prompts = int(os.getenv("VLLM_DECODE_PREFILL_NUM_PROMPTS", "4"))
    prompts = [_random_prompt(10, 50) for _ in range(num_test_prompts)]

    # Generate longer sequences to test multiple decode steps
    max_tokens = int(os.getenv("VLLM_DECODE_PREFILL_MAX_TOKENS", "16"))

    sp = SamplingParams(
        temperature=0.0,  # Greedy for determinism
        max_tokens=max_tokens,
        logprobs=5,
    )

    print("\n" + "=" * 80)
    print("STEP 1: Running decode to generate tokens and collect logprobs")
    print("=" * 80 + "\n")

    # Step 1: Run decode and collect logprobs
    decode_outputs = llm.generate(prompts, sp, use_tqdm=False)

    failed_comparisons = []

    for prompt_idx, (prompt, decode_output) in enumerate(zip(prompts, decode_outputs)):
        print(f"\n[Prompt {prompt_idx}] Testing: {prompt[:80]}...")

        # Extract decode logprobs and tokens
        decode_logprobs, token_ids = _extract_step_logprobs(decode_output)
        if decode_logprobs is None:
            pytest.skip(
                "Logprobs are not available on RequestOutput; "
                "enable logprobs return to run this test."
            )

        print(f"[Prompt {prompt_idx}] Generated {len(token_ids)} tokens: {token_ids}")
        print(f"[Prompt {prompt_idx}] Decode logprobs: {decode_logprobs.tolist()}")

        # Step 2: For each token position, run prefill and compare.
        prompt_token_ids = list(decode_output.prompt_token_ids or [])

        print(f"\n[Prompt {prompt_idx}] Verifying each token via prefill...")

        for token_idx in range(len(token_ids)):
            # Construct the prefix up to (but not including) this token using
            # token ids directly.
            current_token = token_ids[token_idx]
            prefix_token_ids = prompt_token_ids + list(token_ids[:token_idx])

            # Now run prefill with max_tokens=1 to get the logprob of the next token
            prefill_sp = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=5,
            )

            print(
                f"  [Token {token_idx}] Running prefill for prefix "
                f"(num_tokens={len(prefix_token_ids)})..."
            )
            prefill_output = llm.generate(
                [TokensPrompt(prompt_token_ids=prefix_token_ids)],
                prefill_sp,
                use_tqdm=False,
            )[0]
            prefill_logprobs, prefill_token_ids_out = _extract_step_logprobs(
                prefill_output
            )

            if prefill_logprobs is None:
                print(f"  [Token {token_idx}] Warning: No prefill logprobs available")
                continue

            # The first token from prefill should match the current token
            prefill_token = prefill_token_ids_out[0]
            prefill_logprob = prefill_logprobs[0].item()
            decode_logprob = decode_logprobs[token_idx].item()

            print(
                f"  [Token {token_idx}] Decode token: {current_token}, "
                f"logprob: {decode_logprob:.8f}"
            )
            print(
                f"  [Token {token_idx}] Prefill token: {prefill_token}, "
                f"logprob: {prefill_logprob:.8f}"
            )

            # Check if tokens match
            if current_token != prefill_token:
                failed_comparisons.append(
                    {
                        "prompt_idx": prompt_idx,
                        "token_idx": token_idx,
                        "reason": "Token mismatch",
                        "decode_token": current_token,
                        "prefill_token": prefill_token,
                        "decode_logprob": decode_logprob,
                        "prefill_logprob": prefill_logprob,
                        "prompt_text": prompt[:100],
                        "prefix_token_ids": prefix_token_ids[:50],
                    }
                )
                print(f"  [Token {token_idx}] ✗ TOKEN MISMATCH!")
                continue

            # Check if logprobs match bitwise
            if decode_logprob != prefill_logprob:
                diff = abs(decode_logprob - prefill_logprob)
                failed_comparisons.append(
                    {
                        "prompt_idx": prompt_idx,
                        "token_idx": token_idx,
                        "reason": "Logprob mismatch",
                        "decode_token": current_token,
                        "prefill_token": prefill_token,
                        "decode_logprob": decode_logprob,
                        "prefill_logprob": prefill_logprob,
                        "diff": diff,
                        "prompt_text": prompt[:100],
                        "prefix_token_ids": prefix_token_ids[:50],
                        "decode_all_tokens": token_ids,
                        "decode_all_logprobs": decode_logprobs.tolist(),
                    }
                )
                print(f"  [Token {token_idx}] ✗ LOGPROB MISMATCH! diff={diff:.8e}")
            else:
                print(f"  [Token {token_idx}] ✓ Match (bitwise equal)")

    # Print summary
    print(f"\n{'=' * 80}")
    if failed_comparisons:
        print(f"DECODE-PREFILL MISMATCH: {len(failed_comparisons)} failures detected")
        print(f"{'=' * 80}")

        # Group failures by prompt for better readability
        failures_by_prompt: dict[int, list[dict]] = {}
        for fail in failed_comparisons:
            pid = fail["prompt_idx"]
            if pid not in failures_by_prompt:
                failures_by_prompt[pid] = []
            failures_by_prompt[pid].append(fail)

        for prompt_idx, failures in failures_by_prompt.items():
            print(f"\n{'=' * 80}")
            print(f"PROMPT {prompt_idx}: {failures[0]['prompt_text']}...")
            print(f"{'=' * 80}")
            print(f"Total failures for this prompt: {len(failures)}")

            # Show where mismatches occur (which token positions)
            mismatch_positions = [f["token_idx"] for f in failures]
            print(f"Mismatch at token positions: {mismatch_positions}")

            # Show first few failures in detail
            for i, fail in enumerate(failures[:5]):  # Show first 5 failures per prompt
                print(f"\n  [Failure {i + 1}] Token position {fail['token_idx']}:")
                print(f"    Reason: {fail['reason']}")
                print(f"    Prefix token ids: {fail['prefix_token_ids']}...")
                print(
                    f"    Decode:  token={fail['decode_token']}, "
                    f"logprob={fail['decode_logprob']:.10f}"
                )
                print(
                    f"    Prefill: token={fail['prefill_token']}, "
                    f"logprob={fail['prefill_logprob']:.10f}"
                )
                if "diff" in fail:
                    print(f"    Difference: {fail['diff']:.10e}")
                    # Show in hex to see bitwise difference
                    import struct

                    decode_hex = struct.pack("f", fail["decode_logprob"]).hex()
                    prefill_hex = struct.pack("f", fail["prefill_logprob"]).hex()
                    print(f"    Decode logprob (hex):  0x{decode_hex}")
                    print(f"    Prefill logprob (hex): 0x{prefill_hex}")

                # If we have all tokens/logprobs, show the context
                if "decode_all_tokens" in fail and "decode_all_logprobs" in fail:
                    token_idx = fail["token_idx"]
                    all_tokens = fail["decode_all_tokens"]
                    all_logprobs = fail["decode_all_logprobs"]

                    # Show context: 2 tokens before and after
                    start = max(0, token_idx - 2)
                    end = min(len(all_tokens), token_idx + 3)

                    print(f"    Context (tokens {start} to {end - 1}):")
                    for j in range(start, end):
                        marker = " <-- MISMATCH" if j == token_idx else ""
                        print(
                            f"      [{j}] token={all_tokens[j]}, "
                            f"logprob={all_logprobs[j]:.8f}{marker}"
                        )

            if len(failures) > 5:
                print(f"\n  ... and {len(failures) - 5} more failures for this prompt")

        print(f"\n{'=' * 80}\n")

        pytest.fail(
            f"Decode logprobs do not match prefill logprobs: "
            f"{len(failed_comparisons)} mismatches found."
        )
    else:
        print("✓ SUCCESS: All decode logprobs match prefill logprobs bitwise!")
        print(f"{'=' * 80}\n")


def _supports_online_fp8() -> bool:
    if current_platform.is_rocm():
        # Imported lazily: this module resolves the GPU arch at import time.
        from vllm.platforms.rocm import on_mi3xx

        return on_mi3xx()
    return current_platform.has_device_capability(89)


@skip_if_not_cuda_alike
@pytest.mark.skipif(
    not _supports_online_fp8(),
    reason="Online FP8 requires compute capability 8.9+ or MI300/MI355",
)
@pytest.mark.timeout(600)
def test_online_fp8_moe_logprobs_bitwise_bs1_vs_bsN():
    """Online (per-tensor weight, dynamic activation) FP8 MoE experts must not
    let a request's output depend on the other requests in its batch.

    Guards against the expert inputs being quantized with a single dynamic
    scale over the whole batch (issue #57016): the scale is then the max over
    every token of every co-batched request, so greedy tokens and logprobs
    change with batch composition even though each batch is deterministic.
    """
    random.seed(int(os.getenv("VLLM_TEST_SEED", "12345")))
    prompts = [_random_prompt(10, 50) for _ in range(8)]
    sp = SamplingParams(temperature=0.0, max_tokens=32, logprobs=1)

    llm = LLM(
        model="ibm-granite/granite-3.1-1b-a400m-instruct",
        quantization="fp8_per_tensor",
        enforce_eager=True,
        max_num_seqs=8,
        max_model_len=2048,
        gpu_memory_utilization=0.4,
        enable_prefix_caching=False,
    )
    try:
        bs1 = [
            _extract_step_logprobs(llm.generate([p], sp, use_tqdm=False)[0])
            for p in prompts
        ]
        bsN = [
            _extract_step_logprobs(o) for o in llm.generate(prompts, sp, use_tqdm=False)
        ]
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()

    for i, ((lp1, tok1), (lpN, tokN)) in enumerate(zip(bs1, bsN)):
        assert lp1 is not None and lpN is not None
        assert tok1 == tokN, (
            f"Prompt {i}: tokens differ between BS=1 and BS={len(prompts)}: "
            f"{tok1} vs {tokN}"
        )
        assert torch.equal(lp1, lpN), (
            f"Prompt {i}: logprobs are not bitwise equal between BS=1 and "
            f"BS={len(prompts)}; max abs diff {(lp1 - lpN).abs().max():.3e}"
        )


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.is_device_capability(90)),
    reason="FA3 drops covered sliding windows only on CUDA Hopper",
)
@pytest.mark.timeout(600)
def test_sliding_window_logprobs_bitwise_alone_vs_mixed_batch():
    """A sliding-window request must decode the same bits alone (FULL CUDA
    graphs) and next to other requests' prefill chunks (eager), see #65587."""
    model = "google/gemma-2-2b-it"
    window = get_config(model, trust_remote_code=False).sliding_window
    max_model_len = 2 * window
    max_tokens = 16
    rng = random.Random(int(os.getenv("VLLM_TEST_SEED", "12345")))

    def prompt(num_tokens: int) -> TokensPrompt:
        ids = [rng.randint(1000, 30000) for _ in range(num_tokens)]
        return TokensPrompt(prompt_token_ids=ids)

    # Every sequence spans several KV tiles but stays inside the window, so
    # mixed steps see max_seqlen_k < window while FULL graphs see max_model_len.
    targets = [prompt(rng.randint(256, 512)) for _ in range(4)]
    fillers = [prompt(rng.randint(window // 2, window - max_tokens)) for _ in range(4)]

    # Random token ids make Gemma emit <end_of_turn> within a few steps.
    sp = SamplingParams(
        temperature=0.0, max_tokens=max_tokens, logprobs=1, ignore_eos=True
    )
    llm = LLM(
        model=model,
        attention_config={"backend": "FLASH_ATTN"},
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
        max_model_len=max_model_len,
        max_num_batched_tokens=256,
        max_num_seqs=len(targets) + len(fillers),
        gpu_memory_utilization=0.4,
        enable_prefix_caching=False,
    )
    try:
        alone = [
            _extract_step_logprobs(llm.generate([p], sp, use_tqdm=False)[0])
            for p in targets
        ]
        outputs = llm.generate(targets + fillers, sp, use_tqdm=False)
        batched = [_extract_step_logprobs(o) for o in outputs[: len(targets)]]
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()

    for i, ((lp1, tok1), (lpN, tokN)) in enumerate(zip(alone, batched)):
        assert len(tok1) == max_tokens and len(tokN) == max_tokens
        assert tok1 == tokN, f"Prompt {i}: tokens differ: {tok1} vs {tokN}"
        assert torch.equal(lp1, lpN), (
            f"Prompt {i}: logprobs differ alone vs batched; "
            f"max abs diff {(lp1 - lpN).abs().max():.3e}"
        )


@skip_unsupported
@pytest.mark.timeout(600)
# "float32" runs the lm_head in FP32, as RL does to match the trainer.
@pytest.mark.parametrize("head_dtype", ["model", "float32"])
def test_processed_logprobs_bitwise_alone_vs_batched_unaligned_vocab(head_dtype):
    """A request sampled alone must return the processed logprobs it gets in a
    batch. GPT-2's vocab (50257) is not a multiple of 16, so the sampler gets a
    view of the padded lm_head output whose rows are wider than the vocab."""
    max_tokens = 32
    rng = random.Random(int(os.getenv("VLLM_TEST_SEED", "12345")))

    def prompt() -> TokensPrompt:
        ids = [rng.randint(1000, 30000) for _ in range(rng.randint(16, 64))]
        return TokensPrompt(prompt_token_ids=ids)

    targets = [prompt() for _ in range(4)]
    fillers = [prompt() for _ in range(4)]
    llm = LLM(
        model="openai-community/gpt2",
        hf_overrides={"head_dtype": head_dtype},
        logprobs_mode="processed_logprobs",
        attention_config={"backend": "TRITON_ATTN"},
        max_model_len=1024,
        max_num_seqs=len(targets) + len(fillers),
        gpu_memory_utilization=0.3,
        enable_prefix_caching=False,
    )
    mismatches = []
    try:
        # Untruncated sampling at T != 1, the truncated sampling RL uses, and
        # greedy requests, whose logits need no processing, next to sampled ones.
        for target, filler in (
            ({"temperature": 0.7},) * 2,
            ({"top_k": 32, "top_p": 0.99},) * 2,
            ({"temperature": 0.0}, {"temperature": 0.7}),
        ):
            sp, filler_sp = (
                SamplingParams(
                    **sampling,
                    seed=1234,
                    max_tokens=max_tokens,
                    logprobs=5,
                    ignore_eos=True,
                )
                for sampling in (target, filler)
            )
            alone = [
                _extract_step_logprobs(llm.generate([p], sp, use_tqdm=False)[0])
                for p in targets
            ]
            outputs = llm.generate(
                targets + fillers,
                [sp] * len(targets) + [filler_sp] * len(fillers),
                use_tqdm=False,
            )
            batched = [_extract_step_logprobs(o) for o in outputs[: len(targets)]]
            for i, ((lp1, tok1), (lpN, tokN)) in enumerate(zip(alone, batched)):
                assert len(tok1) == max_tokens and len(tokN) == max_tokens
                if tok1 != tokN:
                    mismatches.append(f"{target} prompt {i}: tokens differ")
                elif not torch.equal(lp1, lpN):
                    steps = int((lp1 != lpN).sum())
                    mismatches.append(f"{target} prompt {i}: {steps} steps differ")
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()
    assert not mismatches, f"alone vs batched: {mismatches}"


def LLM_with_max_seqs(
    model: str,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    attention_config: dict | None = None,
    kernel_config: dict | None = None,
    max_num_batched_tokens: int | None = None,
) -> LLM:
    """Helper to construct an LLM with a specific max_num_seqs (batch-size limit)
    using the high-level v1 LLM API, while constraining memory usage.
    """
    extra_kwargs: dict = {}
    if kernel_config is not None:
        extra_kwargs["kernel_config"] = kernel_config
    if max_num_batched_tokens is not None:
        extra_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    return LLM(
        model=model,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        dtype="auto",
        tensor_parallel_size=int(os.getenv("VLLM_TP_SIZE", "1")),
        enable_prefix_caching=False,
        attention_config=attention_config,
        # Enable for MOE models
        # enable_expert_parallel=True,
        **extra_kwargs,
    )


# FlashInfer's batch-invariant sampling kernels (SM100 / SM103 / SM107 with
# FlashInfer >= 0.7.6) serve the sampler's token log-probabilities and the
# mode's softmax / log_softmax overrides when VLLM_BATCH_INVARIANT_FLASHINFER_SAMPLING
# is set with the mode.
requires_flashinfer_sampling = pytest.mark.skipif(
    not has_flashinfer_batch_invariant_sampling(),
    reason="requires FlashInfer >= 0.7.6 on SM100 / SM103 / SM107",
)
SAMPLING_VOCAB_SIZES = [32768, 151936]
SAMPLING_DTYPES = [torch.float32, torch.bfloat16]


@pytest.fixture
def flashinfer_sampling_switch(monkeypatch: pytest.MonkeyPatch):
    """Opt the test into FlashInfer's batch-invariant sampling kernels."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT_FLASHINFER_SAMPLING", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT_FLASHINFER_SAMPLING", True)


@pytest.fixture
def batch_invariant_overrides():
    """Install the mode's aten overrides for the test and remove them after:
    they are process-global."""
    enable_batch_invariant_mode()
    yield
    assert bi._batch_invariant_LIB is not None
    bi._batch_invariant_LIB._destroy()
    bi._batch_invariant_MODE = False


def _sampling_logits(
    num_rows: int, vocab_size: int, dtype: torch.dtype
) -> torch.Tensor:
    torch.manual_seed(0)
    return 4 * torch.randn(num_rows, vocab_size, device="cuda", dtype=dtype)


@requires_flashinfer_sampling
@pytest.mark.parametrize("vocab_size", SAMPLING_VOCAB_SIZES)
@pytest.mark.parametrize("dtype", SAMPLING_DTYPES)
def test_flashinfer_token_logprobs_bitwise(
    vocab_size: int, dtype: torch.dtype, flashinfer_sampling_switch
):
    """Under the mode with the switch, compute_token_logprobs is FlashInfer's
    batch-invariant log_probs bit for bit: a row alone equals the row inside a
    batch, and a request for more ids than one kernel bucket (the log-softmax
    row path) returns the same values."""
    import flashinfer.sampling

    logits = _sampling_logits(257, vocab_size, dtype)
    token_ids = torch.randint(0, vocab_size, (257, 21), device="cuda")
    logprobs = compute_token_logprobs(logits, token_ids)
    assert logprobs.dtype == torch.float32
    assert torch.equal(
        logprobs, flashinfer.sampling.log_probs(logits, token_ids, batch_invariant=True)
    )
    assert torch.equal(compute_token_logprobs(logits[:1], token_ids[:1]), logprobs[:1])
    one_id = compute_token_logprobs(logits, token_ids[:, :1])
    assert torch.equal(one_id, logprobs[:, :1])

    wide_ids = torch.randint(0, vocab_size, (257, 40), device="cuda")
    wide_ids[:, :21] = token_ids
    wide = compute_token_logprobs(logits, wide_ids)
    assert torch.equal(wide[:, :21], logprobs)
    row = flashinfer.sampling.log_softmax(logits, batch_invariant=True)
    assert torch.equal(wide, row.gather(1, wide_ids))

    # The sampler's entry: the sampled token and its top-k alternatives.
    sampled = token_ids[:, 0]
    scores = compute_topk_scores(logits, 5, sampled)
    assert torch.equal(
        scores.logprobs,
        flashinfer.sampling.log_probs(
            logits, scores.logprob_token_ids, batch_invariant=True
        ),
    )
    assert scores.selected_token_ranks.shape == (257,)


@requires_flashinfer_sampling
@pytest.mark.parametrize("dtype", SAMPLING_DTYPES)
def test_flashinfer_softmax_overrides_bitwise(
    dtype: torch.dtype, flashinfer_sampling_switch, batch_invariant_overrides
):
    """Under the mode with the switch, torch.softmax / torch.log_softmax (the
    mode's aten overrides) are FlashInfer's batch-invariant kernels bit for bit,
    with the output dtypes aten returns, and autograd uses the stock backward."""
    import flashinfer.sampling as fs

    x = _sampling_logits(64, 32768, dtype)
    out = torch.log_softmax(x, dim=-1)
    assert out.dtype == dtype
    assert torch.equal(out, fs.log_softmax(x, batch_invariant=True, out_dtype=dtype))
    out = torch.log_softmax(x, dim=-1, dtype=torch.float32)
    assert out.dtype == torch.float32
    assert torch.equal(out, fs.log_softmax(x.float(), batch_invariant=True))
    out = torch.softmax(x, dim=-1)
    assert out.dtype == dtype
    assert torch.equal(out, fs.softmax(x, batch_invariant=True))
    out = torch.softmax(x, dim=-1, dtype=torch.float32)
    assert out.dtype == torch.float32
    assert torch.equal(out, fs.softmax(x.float(), batch_invariant=True))
    if dtype != torch.float32:
        # The half_to_float forms of the aten kernels.
        out = torch.ops.aten._log_softmax(x, -1, True)
        assert out.dtype == torch.float32
        assert torch.equal(out, fs.log_softmax(x, batch_invariant=True))
        out = torch.ops.aten._softmax(x, -1, True)
        assert out.dtype == torch.float32
        assert torch.equal(
            out, fs.softmax(x, batch_invariant=True, out_dtype=torch.float32)
        )

    x3 = _sampling_logits(6, 4096, dtype).view(2, 3, 4096).requires_grad_()
    grad = torch.randn(2, 3, 4096, device="cuda", dtype=dtype)
    out = torch.log_softmax(x3, dim=-1)
    assert torch.equal(
        out, fs.log_softmax(x3.detach(), batch_invariant=True, out_dtype=dtype)
    )
    out.backward(grad)
    assert torch.equal(
        x3.grad, torch._log_softmax_backward_data(grad, out.detach(), -1, dtype)
    )
    x3.grad = None
    out = torch.softmax(x3, dim=-1)
    out.backward(grad)
    assert torch.equal(
        x3.grad, torch._softmax_backward_data(grad, out.detach(), -1, dtype)
    )


@requires_flashinfer_sampling
def test_flashinfer_sampling_refuses_outside_its_contract(
    flashinfer_sampling_switch, batch_invariant_overrides
):
    """An input FlashInfer's batch-invariant kernels do not cover raises their
    error through the override instead of falling back: vLLM mirrors none of
    their limits."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    x = torch.randn(2, 2**21 + 1, device="cuda", dtype=torch.float32)
    with pytest.raises(BatchInvariantUnsupportedError):
        torch.log_softmax(x, dim=-1)


@requires_flashinfer_sampling
@pytest.mark.parametrize("mode", [True, False])
def test_flashinfer_sampling_switch_off_keeps_triton_kernels(
    mode: bool, monkeypatch: pytest.MonkeyPatch, batch_invariant_overrides
):
    """Without VLLM_BATCH_INVARIANT_FLASHINFER_SAMPLING (the default) the mode
    keeps its Triton kernels for the token log-probabilities and the override
    bodies, and the switch alone (mode off) changes nothing; the Triton kernels
    are within a few fp32 ulp of the batch-invariant kernels."""
    import flashinfer.sampling as fs

    logits = _sampling_logits(64, 32768, torch.bfloat16)
    token_ids = torch.randint(0, 32768, (64, 21), device="cuda")
    expected = fs.log_probs(logits, token_ids, batch_invariant=True)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if mode else "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", mode)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT_FLASHINFER_SAMPLING", "0" if mode else "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT_FLASHINFER_SAMPLING", not mode)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        logprobs = compute_token_logprobs(logits, token_ids)
        probs = softmax_batch_invariant(logits.float(), -1, False)
        row = torch.log_softmax(logits.float(), dim=-1)
        torch.accelerator.synchronize()
    names = {event.name for event in prof.events()}
    assert any("_topk_log_softmax_kernel" in name for name in names), names
    assert any("_softmax_kernel" in name for name in names), names
    ulp = (logprobs.view(torch.int32) - expected.view(torch.int32)).abs().max()
    assert ulp <= 4, f"{ulp} ulp between the Triton and the FlashInfer kernels"
    assert torch.equal(probs, bi.softmax(logits.float(), dim=-1))
    assert torch.equal(row, bi.log_softmax(logits.float(), dim=-1))


@requires_flashinfer_sampling
def test_flashinfer_sampling_warmup_covers_the_runtime(flashinfer_sampling_switch):
    """The registered compile-only warm-up compiles every kernel the sampler's
    runtime calls select over the row counts (one id, a bucket of ids, the
    wide-id row path on the logits dtype, the fp32 softmax and log-softmax
    rows), so none compiles at serving time."""
    from flashinfer.batch_invariant.sampling.kernel import _compile_bucket

    device_index = torch.accelerator.current_device_index()
    device = torch.device("cuda", device_index)
    vocab_size = 151936
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=TEST_MODEL, max_model_len=2048)
    )
    registry = JitWarmupRegistry(vllm_config)
    with registry.activate():
        register_flashinfer_sampling_warmups(vllm_config, vocab_size, device)
    assert len(registry) == 1
    registry.warmup()

    misses = _compile_bucket.cache_info().misses
    sm_count = current_platform.num_compute_units(device_index)
    for num_rows in [*range(1, sm_count + 2), 1024]:
        logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.bfloat16)
        compute_token_logprobs(
            logits, torch.randint(0, vocab_size, (num_rows, 1), device=device)
        )
        compute_token_logprobs(
            logits, torch.randint(0, vocab_size, (num_rows, 21), device=device)
        )
        compute_token_logprobs(
            logits, torch.randint(0, vocab_size, (num_rows, 40), device=device)
        )
        softmax_batch_invariant(logits.float(), -1, False)
        bi._log_softmax_batch_invariant(logits.float(), -1, False)
    assert _compile_bucket.cache_info().misses == misses
