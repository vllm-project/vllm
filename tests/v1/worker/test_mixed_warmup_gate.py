# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the max_num_reqs gate on the V2 mixed prefill+decode warmup."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker.gpu import warmup
from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup


def _kv_cache_group():
    return new_kv_cache_group(
        ["layer"],
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float16),
    )


def _fail(*args, **kwargs):
    raise AssertionError("worker callback must not run when warmup is skipped")


@pytest.mark.parametrize("max_num_reqs", [1, 0])
def test_mixed_warmup_skipped_for_single_seq(max_num_reqs):
    """A mixed prefill+decode step needs >=2 requests; with max_num_reqs < 2
    the warmup must be skipped without touching the worker callbacks."""
    runner = SimpleNamespace(is_pooling_model=False, max_num_reqs=max_num_reqs)

    assert (
        run_mixed_prefill_decode_warmup(
            runner,
            worker_execute_model=_fail,
            worker_sample_tokens=_fail,
            num_tokens=128,
        )
        is False
    )


def test_mixed_warmup_disables_watermarking():
    outputs: list[SchedulerOutput] = []
    runner = SimpleNamespace(
        is_pooling_model=False,
        max_num_reqs=2,
        max_num_tokens=32,
        speculative_config=None,
        kv_cache_config=KVCacheConfig(
            num_blocks=128, kv_cache_tensors=[], kv_cache_groups=[_kv_cache_group()]
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=0,
            num_scheduled_spec_tokens=0,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        max_model_len=128,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        num_speculative_steps=0,
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
    )

    assert run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=32,
    )

    sampling_params = [
        request.sampling_params
        for output in outputs
        for request in output.scheduled_new_reqs
    ]
    assert len(sampling_params) == 2
    assert all(
        params is not None and params.watermarking is False
        for params in sampling_params
    )


def test_mixed_warmup_reserves_drafting_slots():
    outputs: list[SchedulerOutput] = []
    runner = SimpleNamespace(
        is_pooling_model=False,
        max_num_reqs=2,
        max_num_tokens=32,
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=1),
        kv_cache_config=KVCacheConfig(
            num_blocks=128, kv_cache_tensors=[], kv_cache_groups=[_kv_cache_group()]
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=0,
            num_scheduled_spec_tokens=0,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        max_model_len=128,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        num_speculative_steps=0,
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
    )

    assert run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=runner.max_num_tokens,
    )

    assert outputs[1].total_num_scheduled_tokens == runner.max_num_tokens - 2


def test_mixed_warmup_skips_when_drafting_slots_exhaust_budget():
    runner = SimpleNamespace(
        is_pooling_model=False,
        max_num_reqs=2,
        max_num_tokens=4,
        max_model_len=128,
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=1),
        vllm_config=SimpleNamespace(num_scheduled_spec_tokens=0),
    )

    assert not run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=_fail,
        worker_sample_tokens=_fail,
        num_tokens=runner.max_num_tokens,
    )


@pytest.mark.parametrize("fail_warmup", [False, True])
def test_kernel_warmup_restores_uncalibrated_adaptive_manager(monkeypatch, fail_warmup):
    """Startup must warm fixed drafts before calibration and retain its manager."""
    manager = SimpleNamespace(cost_tables=None)
    rejection_sampler = SimpleNamespace(enable_adaptive_verification=True)
    runner = SimpleNamespace(
        adaptive_verification=manager,
        speculator=None,
        rejection_sampler=rejection_sampler,
        speculative_config=SimpleNamespace(),
    )
    budget_warmups = []
    manager.warmup_budget_kernel = lambda: budget_warmups.append(
        runner.adaptive_verification
    )

    def run_steps(model_runner, execute, sample, greedy=False):
        assert model_runner.adaptive_verification is None
        assert not model_runner.rejection_sampler.enable_adaptive_verification
        if fail_warmup:
            raise RuntimeError("warmup failed")

    monkeypatch.setattr(warmup, "_warmup_kernels", run_steps)
    if fail_warmup:
        with pytest.raises(RuntimeError, match="warmup failed"):
            warmup.warmup_kernels(runner, _fail, _fail)
    else:
        warmup.warmup_kernels(runner, _fail, _fail)
    assert runner.adaptive_verification is manager
    assert manager.cost_tables is None
    assert rejection_sampler.enable_adaptive_verification
    # The budget kernel is warmed once, after the manager is restored.
    assert budget_warmups == ([] if fail_warmup else [manager])


@pytest.mark.parametrize("speculative", [False, True])
def test_kernel_warmup_runs_same_rounds_on_every_pp_stage(monkeypatch, speculative):
    """PP receivers need a matching sender for every speculative warmup round."""
    rounds = []
    monkeypatch.setattr(
        warmup,
        "_warmup_kernels",
        lambda runner, execute, sample, greedy=False: rounds.append(greedy),
    )
    for is_last_pp_rank in (False, True):
        rounds.clear()
        runner = SimpleNamespace(
            adaptive_verification=None,
            speculator=None,
            speculative_config=SimpleNamespace() if speculative else None,
            rejection_sampler=(
                SimpleNamespace(enable_adaptive_verification=False)
                if is_last_pp_rank and speculative
                else None
            ),
        )
        warmup.warmup_kernels(runner, _fail, _fail)
        assert rounds == ([False, True] if speculative else [False])


def _spec_runner(
    max_num_tokens: int,
    max_num_reqs: int,
    max_model_len: int,
    draft_seqs_per_token: int = 16,
):
    """A runner whose draft pass expands every request to
    2048 // draft_seqs_per_token query rows, as DFlash/DSpark do (issue
    #75912). `draft_seqs_per_token` mirrors the speculator's
    `num_query_tokens`: 16 for the fill-in layout, 15 for anchor-first."""
    return SimpleNamespace(
        is_pooling_model=False,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        decode_query_len=16,
        speculative_config=SimpleNamespace(
            max_num_new_slots_for_drafting=0,
            speculator_config=SimpleNamespace(
                max_num_draft_seqs=(
                    (lambda mbt: mbt // draft_seqs_per_token)
                    if draft_seqs_per_token
                    else (lambda mbt: None)
                )
            ),
        ),
        kv_cache_config=KVCacheConfig(
            num_blocks=4096, kv_cache_tensors=[], kv_cache_groups=[_kv_cache_group()]
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=16,
            num_scheduled_spec_tokens=15,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        max_model_len=max_model_len,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        num_speculative_steps=15,
        adaptive_verification=None,
        rejection_sampler=SimpleNamespace(enable_adaptive_verification=False),
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
    )


def _mixed_step_num_reqs(outputs: list[SchedulerOutput]) -> int:
    mixed = outputs[-2]  # [decode-prefill step, mixed step, cleanup step]
    return len(mixed.scheduled_new_reqs) + len(mixed.scheduled_cached_reqs.req_ids)


def test_mixed_warmup_caps_spread_reqs_to_draft_token_budget():
    """The draft pass expands every scheduled request to the speculator's
    num_query_tokens query rows, so a step fits at most
    max_num_draft_seqs(max_num_tokens) requests. Serving bounds this via the
    max_num_active_seqs cap in VllmConfig.__post_init__; synthetic warmup
    batches bypass the scheduler and must apply the same limit (#75912: a
    warmup batch of 171 requests expanded to 2736 query rows against a
    2048-row buffer)."""
    max_num_tokens = 2048
    outputs: list[SchedulerOutput] = []
    # 171 requests fit the KV cache but exceed the 128-request draft budget.
    runner = _spec_runner(max_num_tokens, max_num_reqs=171, max_model_len=262144)

    assert run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=max_num_tokens,
        spread_prefills=True,
    )

    num_reqs = _mixed_step_num_reqs(outputs)
    assert num_reqs == max_num_tokens // 16
    assert num_reqs * 16 <= max_num_tokens


def test_mixed_warmup_caps_rederived_prefills_to_draft_token_budget():
    """When max_model_len < max_num_batched_tokens, the prefill count is
    re-derived after the token trim and can exceed the draft budget."""
    max_num_tokens = 2048
    outputs: list[SchedulerOutput] = []
    # Without the cap, cdiv over the 15-token prompts schedules 137 prefills.
    runner = _spec_runner(max_num_tokens, max_num_reqs=171, max_model_len=16)

    assert run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=max_num_tokens,
    )

    num_reqs = _mixed_step_num_reqs(outputs)
    assert num_reqs == max_num_tokens // 16
    assert num_reqs * 16 <= max_num_tokens


def test_mixed_warmup_uses_anchor_first_draft_budget():
    """Anchor-first layouts (sample_from_anchor=True) need one fewer query
    row per request; max_num_draft_seqs already accounts for it, so the
    warmup covers the same request count serving admits (136 at 2,048
    tokens with K=15)."""
    max_num_tokens = 2048
    outputs: list[SchedulerOutput] = []
    runner = _spec_runner(
        max_num_tokens,
        max_num_reqs=171,
        max_model_len=262144,
        draft_seqs_per_token=15,
    )

    assert run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=max_num_tokens,
        spread_prefills=True,
    )

    num_reqs = _mixed_step_num_reqs(outputs)
    assert num_reqs == max_num_tokens // 15


def test_mixed_warmup_falls_back_when_no_draft_seq_cap():
    """Speculators without a max_num_draft_seqs override (e.g. XPress)
    still expand 1 + num_speculative_steps rows per request; the cap must
    survive via the decode_query_len bound."""
    max_num_tokens = 2048
    outputs: list[SchedulerOutput] = []
    runner = _spec_runner(
        max_num_tokens,
        max_num_reqs=171,
        max_model_len=262144,
        draft_seqs_per_token=0,
    )

    assert run_mixed_prefill_decode_warmup(
        runner,
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=max_num_tokens,
        spread_prefills=True,
    )

    num_reqs = _mixed_step_num_reqs(outputs)
    assert num_reqs == max_num_tokens // runner.decode_query_len
    assert num_reqs * runner.decode_query_len <= max_num_tokens
