# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import replace

import pytest
from transformers import LlamaConfig, Qwen3MoeConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.dynamic.realized_tau import (
    RealizedTauController,
    RealizedTauState,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def eagle3_config(tmp_path, request):
    hf_config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        vocab_size=1000,
        max_position_embeddings=128,
    )
    if getattr(request, "param", False):
        target_config = Qwen3MoeConfig(
            architectures=["Qwen3MoeForCausalLM"],
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_experts=4,
            num_experts_per_tok=2,
            vocab_size=1000,
            max_position_embeddings=128,
        )
    else:
        target_config = hf_config
    target_config.save_pretrained(tmp_path)
    draft_path = tmp_path / "eagle3"
    draft_path.mkdir()
    draft_config = hf_config.to_dict() | {
        "architectures": ["Eagle3LlamaForCausalLM"],
        "num_hidden_layers": 1,
        "draft_vocab_size": 1000,
        "target_hidden_size": 64,
        "eagle_config": {
            "use_aux_hidden_state": True,
            "eagle_aux_hidden_state_layer_ids": [1, 2, 3],
        },
    }
    (draft_path / "config.json").write_text(json.dumps(draft_config))
    target = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)

    def make_config(**kwargs):
        return SpeculativeConfig(
            method="eagle3",
            num_speculative_tokens=4,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
            **kwargs,
        )

    return make_config


def _make_scheduler(eagle3_config, *, window=1, interval=1, table=None, **kwargs):
    spec = eagle3_config(
        enable_realized_tau_fallback=True,
        realized_tau_min_sample_steps=window,
        realized_tau_probe_interval=interval,
        num_speculative_tokens_per_batch_size=table,
    )
    return create_scheduler(
        model=spec.target_model_config.model,
        max_model_len=128,
        max_num_batched_tokens=2048,
        skip_tokenizer_init=True,
        speculative_config=spec,
        **kwargs,
    )


def _return_output(scheduler, output, *, accepted=0, report_drafts=True):
    req_ids = list(output.num_scheduled_tokens)
    draft_counts = [
        len(output.scheduled_spec_decode_tokens.get(req_id, ())) if report_drafts else 0
        for req_id in req_ids
    ]
    accepted_counts = (
        [accepted.get(req_id, 0) for req_id in req_ids]
        if isinstance(accepted, dict)
        else [accepted] * len(req_ids)
    )
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[100] * (1 + count) for count in accepted_counts],
            num_drafted_tokens_per_req=draft_counts,
            num_verified_tokens_per_req=draft_counts,
        ),
    )
    if not isinstance(scheduler, AsyncScheduler):
        k = 0 if output.skip_drafts else output.num_spec_tokens_to_schedule
        draft_tokens = [[100] * k for _ in req_ids]
        scheduler.update_draft_token_ids(DraftTokenIds(req_ids, draft_tokens))


@pytest.mark.parametrize("accepted,expected_k", [(4, 4), (0, 0)])
def test_realized_tau_steady_state(accepted, expected_k):
    controller = RealizedTauController(
        trip_threshold=1.30,
        recovery_threshold=1.35,
        min_sample_steps=8,
        probe_interval=32,
    )
    for _ in range(7):
        controller.observe(1, accepted)
        assert controller.select_k(4, drafts_needed=True) == 4
    controller.observe(1, accepted)
    assert controller.select_k(4, drafts_needed=True) == expected_k


def test_probe_times_out_after_verification_opportunities():
    controller = RealizedTauController(
        trip_threshold=1.30,
        recovery_threshold=1.35,
        min_sample_steps=1,
        probe_interval=1,
    )
    controller.observe(1, 0)
    assert controller.select_k(4, drafts_needed=False) == 0
    assert controller.select_k(4, drafts_needed=True) == 0
    assert controller.select_k(4, drafts_needed=True) == 1
    assert controller.select_k(0, drafts_needed=True) == 0
    controller.observe(0, 0)
    assert controller.state == RealizedTauState.PROBING
    controller.observe(0, 0)
    assert controller.state == RealizedTauState.TRIPPED


def test_large_probe_batch_rejects_early_and_cannot_resume_on_a_short_burst():
    controller = RealizedTauController(
        trip_threshold=1.30,
        recovery_threshold=1.35,
        min_sample_steps=8,
        probe_interval=1,
    )
    for _ in range(8):
        controller.observe(32, 0)
    assert controller.select_k(4, drafts_needed=True) == 0
    assert controller.select_k(4, drafts_needed=True) == 1
    controller.observe(32, 8)
    assert controller.state == RealizedTauState.TRIPPED

    assert controller.select_k(4, drafts_needed=True) == 0
    assert controller.select_k(4, drafts_needed=True) == 0
    for _ in range(4):
        assert controller.select_k(4, drafts_needed=True) == 1
        controller.observe(32, 32)
        assert controller.state == RealizedTauState.PROBING
    for _ in range(4):
        controller.observe(32, 0)
    assert controller.state == RealizedTauState.TRIPPED


@pytest.mark.parametrize("recovery, recovered", [(1.35, True), (1.50, False)])
def test_base_k_confirmation_uses_recovery_threshold(recovery, recovered):
    controller = RealizedTauController(
        trip_threshold=1.30,
        recovery_threshold=recovery,
        min_sample_steps=2,
        probe_interval=1,
    )
    controller.observe(20, 0)
    controller.observe(20, 0)
    assert controller.select_k(4, drafts_needed=True) == 0
    assert controller.select_k(4, drafts_needed=True) == 1
    controller.observe(20, 12)
    assert controller.select_k(2, drafts_needed=True) == 1
    controller.observe(20, 12)
    assert controller.select_k(0, drafts_needed=False) == 0
    assert controller.select_k(2, drafts_needed=True) == 2
    controller.observe(20, 8)
    assert controller.select_k(4, drafts_needed=True) == (4 if recovered else 0)
    if recovered:
        controller.observe(20, 8)
        assert controller.state == RealizedTauState.ACTIVE
    else:
        assert controller.state == RealizedTauState.TRIPPED


def test_ambiguous_first_token_acceptance_gets_base_k_verification():
    controller = RealizedTauController(
        trip_threshold=1.30,
        recovery_threshold=1.35,
        min_sample_steps=2,
        probe_interval=1,
    )
    for _ in range(2):
        controller.observe(20, 0)
    for cooldown in (1, 2):
        for _ in range(cooldown):
            assert controller.select_k(4, drafts_needed=True) == 0
        assert controller.select_k(4, drafts_needed=True) == 1
        controller.observe(20, 4)
    assert controller.select_k(4, drafts_needed=True) == 0
    assert controller.select_k(4, drafts_needed=True) == 0
    assert controller.select_k(4, drafts_needed=True) == 4
    controller.observe(20, 14)
    controller.observe(20, 14)
    assert controller.state == RealizedTauState.ACTIVE


def test_trip_hysteresis_retains_active_state_between_thresholds():
    controller = RealizedTauController(
        trip_threshold=1.30,
        recovery_threshold=1.35,
        min_sample_steps=4,
        probe_interval=2,
    )
    for _ in range(8):
        controller.observe(100, 40)
    for _ in range(12):
        controller.observe(100, 29)
        controller.observe(100, 36)
        assert controller.state == RealizedTauState.ACTIVE


def test_verification_epochs_follow_output_when_original_is_discarded(eagle3_config):
    scheduler = _make_scheduler(eagle3_config, async_scheduling=True)
    (req,) = create_requests(1, max_tokens=64)
    scheduler.add_request(req)
    _return_output(scheduler, scheduler.schedule())
    output = replace(scheduler.schedule())
    _return_output(scheduler, output)
    assert scheduler.realized_tau_controller.state == RealizedTauState.TRIPPED


def test_c2_high_acceptance_request_keeps_batch_active(eagle3_config):
    scheduler = _make_scheduler(eagle3_config, window=2)
    long, ticket = create_requests(2, max_tokens=64)
    scheduler.add_request(long)
    scheduler.add_request(ticket)
    _return_output(scheduler, scheduler.schedule())
    for _ in range(4):
        output = scheduler.schedule()
        assert output.num_spec_tokens_to_schedule == 4
        assert set(output.scheduled_spec_decode_tokens) == {
            long.request_id,
            ticket.request_id,
        }
        _return_output(scheduler, output, accepted={long.request_id: 3})
    assert scheduler.realized_tau_controller.state == RealizedTauState.ACTIVE


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_probe_recovers_after_high_low_high(eagle3_config, async_scheduling):
    scheduler = _make_scheduler(
        eagle3_config, interval=2, async_scheduling=async_scheduling
    )
    (req,) = create_requests(1, max_tokens=64)
    scheduler.add_request(req)
    _return_output(scheduler, scheduler.schedule())
    for accept in (3, 0):
        _return_output(scheduler, scheduler.schedule(), accepted=accept)
    assert scheduler.realized_tau_controller.state == RealizedTauState.TRIPPED
    zero_one = scheduler.schedule()
    assert zero_one.num_spec_tokens_to_schedule == 0
    assert zero_one.scheduled_spec_decode_tokens[req.request_id]
    _return_output(scheduler, zero_one, accepted=4)
    zero_two = scheduler.schedule()
    assert zero_two.num_spec_tokens_to_schedule == 0
    assert not zero_two.scheduled_spec_decode_tokens
    _return_output(scheduler, zero_two)

    probe_warmup = scheduler.schedule()
    assert probe_warmup.num_spec_tokens_to_schedule == 1
    assert not probe_warmup.scheduled_spec_decode_tokens
    _return_output(scheduler, probe_warmup)
    _return_output(scheduler, scheduler.schedule(), report_drafts=False)
    assert scheduler.realized_tau_controller.state == RealizedTauState.PROBING
    _return_output(scheduler, scheduler.schedule(), accepted=1)
    confirmation = scheduler.schedule()
    assert confirmation.num_spec_tokens_to_schedule == 4
    _return_output(scheduler, confirmation)
    _return_output(scheduler, scheduler.schedule(), accepted=2)
    assert scheduler.realized_tau_controller.state == RealizedTauState.ACTIVE


def test_verification_after_preemption_does_not_trip(eagle3_config):
    scheduler = _make_scheduler(eagle3_config, async_scheduling=True, num_blocks=3)
    (req,) = create_requests(1, num_tokens=23, max_tokens=64)
    scheduler.add_request(req)
    _return_output(scheduler, scheduler.schedule())
    verification = scheduler.schedule()
    assert verification.scheduled_spec_decode_tokens[req.request_id]
    preempting = scheduler.schedule()
    assert req.request_id in preempting.preempted_req_ids
    _return_output(scheduler, verification)
    assert req.num_stale_output_tokens == 0
    assert scheduler.realized_tau_controller.state == RealizedTauState.ACTIVE


def test_async_inflight_verification_does_not_join_probe(eagle3_config):
    scheduler = _make_scheduler(eagle3_config, async_scheduling=True)
    (req,) = create_requests(1, max_tokens=64)
    scheduler.add_request(req)
    _return_output(scheduler, scheduler.schedule())
    low = scheduler.schedule()
    old = scheduler.schedule()
    _return_output(scheduler, low)
    cooldown = scheduler.schedule()
    assert cooldown.num_spec_tokens_to_schedule == 0
    warmup = scheduler.schedule()
    assert warmup.num_spec_tokens_to_schedule == 1
    assert not warmup.scheduled_spec_decode_tokens
    _return_output(scheduler, old, accepted=4)
    _return_output(scheduler, cooldown, accepted=4)
    _return_output(scheduler, warmup)
    assert scheduler.realized_tau_controller.state == RealizedTauState.PROBING
    good_probe = scheduler.schedule()
    pending_probe = scheduler.schedule()
    _return_output(scheduler, good_probe, accepted=1)
    _return_output(scheduler, pending_probe, accepted=0)
    assert scheduler.realized_tau_controller.state == RealizedTauState.PROBING
    _return_output(scheduler, scheduler.schedule())
    confirm = scheduler.schedule()
    pending_confirm = scheduler.schedule()
    _return_output(scheduler, confirm, accepted=2)
    _return_output(scheduler, pending_confirm, accepted=0)
    assert scheduler.realized_tau_controller.state == RealizedTauState.ACTIVE


def test_static_zero_does_not_discard_preceding_draft_verification(eagle3_config):
    scheduler = _make_scheduler(eagle3_config, table=[(1, 1, 4), (2, 16, 0)])
    first, second = create_requests(2, max_tokens=64)
    scheduler.add_request(first)
    _return_output(scheduler, scheduler.schedule())
    scheduler.add_request(second)
    output = scheduler.schedule()
    assert output.num_spec_tokens_to_schedule == 0
    assert output.scheduled_spec_decode_tokens[first.request_id] == [100] * 4
    _return_output(scheduler, output)
    assert scheduler.realized_tau_controller.state == RealizedTauState.TRIPPED
    for _ in range(2):
        _return_output(scheduler, scheduler.schedule())
    scheduler.finish_requests(second.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().num_spec_tokens_to_schedule == 0


@pytest.mark.parametrize("tripped", [True, False])
def test_prefix_cache_hit_is_padded_only_at_full_k(eagle3_config, tripped):
    scheduler = _make_scheduler(eagle3_config, interval=3, enable_prefix_caching=True)
    first, second = create_requests(2, num_tokens=33, same_prompt=True, max_tokens=32)
    scheduler.add_request(first)
    _return_output(scheduler, scheduler.schedule())
    accepted = 0 if tripped else 4
    _return_output(scheduler, scheduler.schedule(), accepted=accepted)
    _return_output(scheduler, scheduler.schedule(), accepted=accepted)
    scheduler.add_request(second)
    output = scheduler.schedule()
    assert output.num_spec_tokens_to_schedule == (0 if tripped else 4)
    width = 1 if tripped else 5
    assert output.num_scheduled_tokens == {
        first.request_id: width,
        second.request_id: width,
    }


@pytest.mark.parametrize(
    "table,expected",
    [
        (None, {5: 16, 1: 16, 2: 16}),
        ([(1, 2, 0), (3, 8, 4), (9, 16, 2)], {1: 16, 5: 8, 3: 16, 2: 16}),
        ([(1, 8, 4), (9, 16, 0)], {1: 16, 5: 8, 2: 8}),
    ],
)
def test_fallback_capture_covers_k_zero_and_one(eagle3_config, table, expected):
    scheduler = _make_scheduler(eagle3_config, table=table)
    assert scheduler.vllm_config.get_decode_cudagraph_query_lens(5) == expected


def test_dense_dp_retains_skip_drafts(eagle3_config):
    scheduler = _make_scheduler(eagle3_config, data_parallel_size=2)
    (request,) = create_requests(1, max_tokens=1)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_spec_tokens_to_schedule == 4
    assert output.skip_drafts


@pytest.mark.parametrize("eagle3_config", [True], indirect=True)
def test_realized_tau_rejects_moe_data_parallel(eagle3_config):
    with pytest.raises(ValueError, match="not supported with MoE data parallelism"):
        _make_scheduler(eagle3_config, data_parallel_size=2)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"prefill_context_kv_only": True}, "prefill_context_kv_only"),
        (
            {"prefill_skip_draft_verification": True},
            "prefill_skip_draft_verification",
        ),
        ({"enable_adaptive_verification": True}, "mutually exclusive"),
        ({"realized_tau_probe_interval": 0}, "realized_tau_probe_interval"),
        ({"realized_tau_min_sample_steps": -1}, "realized_tau_min_sample_steps"),
        ({"realized_tau_trip_threshold": float("nan")}, "realized_tau_trip_threshold"),
        ({"realized_tau_recovery_threshold": 1.25}, "smallest positive K"),
        (
            {
                "realized_tau_recovery_threshold": 2.1,
                "num_speculative_tokens_per_batch_size": [(1, 16, 1)],
            },
            "smallest positive K",
        ),
    ],
)
def test_realized_tau_rejects_invalid_config(eagle3_config, kwargs, match):
    with pytest.raises(ValueError, match=match):
        eagle3_config(enable_realized_tau_fallback=True, **kwargs)


def test_realized_tau_requires_eagle3():
    with pytest.raises(ValueError, match="requires method='eagle3'"):
        SpeculativeConfig(
            method="ngram", num_speculative_tokens=4, enable_realized_tau_fallback=True
        )


def test_realized_tau_fields_do_not_change_compile_factors(eagle3_config):
    enabled = eagle3_config(
        enable_realized_tau_fallback=True,
        realized_tau_trip_threshold=1.2,
        realized_tau_recovery_threshold=1.4,
        realized_tau_min_sample_steps=2,
        realized_tau_probe_interval=4,
    )
    assert enabled.compile_factors() == eagle3_config().compile_factors()
