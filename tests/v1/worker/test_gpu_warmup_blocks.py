# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The V2 warmup must reserve the KV blocks the scheduler would reserve.

`KVCacheManager.allocate_slots` sizes every allocation for
`num_computed + num_scheduled + num_lookahead_tokens`, because the speculator
writes KV past the token range the target model was scheduled for. The warmup
hand-builds its `SchedulerOutput`s, so it has to reserve the same blocks.
"""

import contextlib
import weakref
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager
from tests.v1.core.utils import create_requests, new_kv_cache_group
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import VllmConfig
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.worker.gpu import warmup
from vllm.v1.worker.gpu.warmup import (
    _reserved_block_count,
    run_context_prefill_warmup,
    run_mixed_prefill_decode_warmup,
    warmup_kernels,
)

BLOCK_SIZE = 16
MAX_MODEL_LEN = 1024
NUM_SPEC_STEPS = 3

# `warmup_kernels` ends on `torch.accelerator.synchronize()`.
pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="warmup synchronizes on the accelerator",
)


def _attention_group() -> KVCacheGroup:
    return new_kv_cache_group(
        ["layer"],
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )


def _circular_group() -> KVCacheGroup:
    return new_kv_cache_group(
        ["circular"],
        CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
            )
        ),
    )


def _mamba_group(enable_prefix_caching: bool) -> KVCacheGroup:
    # Name carries the flag so several groups can coexist in one config.
    return new_kv_cache_group(
        [f"mamba_prefix_caching_{enable_prefix_caching}"],
        MambaManager.layer_config(
            MambaSpec(block_size=BLOCK_SIZE, shapes=((1,),), dtypes=(torch.float32,)),
            enable_prefix_caching=enable_prefix_caching,
            num_speculative_blocks=NUM_SPEC_STEPS,
        ),
    )


def _make_runner(
    kv_cache_groups: list[KVCacheGroup],
    num_lookahead_tokens: int,
    num_spec_steps: int = NUM_SPEC_STEPS,
) -> SimpleNamespace:
    """Stub model runner exposing only what the warmup entry points read."""
    return SimpleNamespace(
        num_speculative_steps=num_spec_steps,
        speculative_config=(
            SimpleNamespace(max_num_new_slots_for_drafting=0)
            if num_spec_steps
            else None
        ),
        adaptive_verification=None,
        speculator=None,
        rejection_sampler=None,
        decode_query_len=num_spec_steps + 1,
        is_pooling_model=False,
        is_encoder_decoder=False,
        is_last_pp_rank=True,
        max_num_reqs=4,
        max_num_tokens=2048,
        max_model_len=MAX_MODEL_LEN,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        model_state=SimpleNamespace(max_encoder_len=0),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4, max_num_active_seqs=None, max_num_batched_tokens=2048
        ),
        kv_cache_config=KVCacheConfig(
            num_blocks=1024, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=num_lookahead_tokens,
            num_scheduled_spec_tokens=num_spec_steps,
            is_mm_encoder_only=False,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            parallel_config=SimpleNamespace(max_dcp_size=1),
        ),
        kv_block_zeroer=None,
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        extensible_kv_cache=None,
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
    )


class _StepRecorder:
    """Rebuilds each request's per-group block holdings from the warmup steps."""

    def __init__(self) -> None:
        # (blocks held per group, num_computed_tokens, num_scheduled_tokens)
        self.steps: list[tuple[list[int], int, int]] = []
        self.num_spec_tokens_to_schedule: list[int] = []
        self._held: dict[str, list[int]] = {}

    def execute_model(self, scheduler_output) -> None:
        if scheduler_output.total_num_scheduled_tokens:
            self.num_spec_tokens_to_schedule.append(
                scheduler_output.num_spec_tokens_to_schedule
            )
        for new_req in scheduler_output.scheduled_new_reqs:
            self._held[new_req.req_id] = [len(ids) for ids in new_req.block_ids]
            self._record(new_req.req_id, new_req.num_computed_tokens, scheduler_output)
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            new_block_ids = cached.new_block_ids[i]
            if new_block_ids is not None:
                self._held[req_id] = [
                    held + len(ids)
                    for held, ids in zip(self._held[req_id], new_block_ids)
                ]
            self._record(req_id, cached.num_computed_tokens[i], scheduler_output)

    def _record(self, req_id: str, num_computed: int, scheduler_output) -> None:
        self.steps.append(
            (
                list(self._held[req_id]),
                num_computed,
                scheduler_output.num_scheduled_tokens[req_id],
            )
        )

    def sample_tokens(self, grammar_output=None) -> None:
        return None


def _stub_warmup_sync(
    monkeypatch,
    *,
    on_stream_sync: Callable[[], None] | None = None,
    on_device_sync: Callable[[], None] | None = None,
) -> None:
    stream = SimpleNamespace(synchronize=on_stream_sync or (lambda: None))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    monkeypatch.setattr(
        torch.accelerator, "synchronize", on_device_sync or (lambda: None)
    )


def _assert_covers_lookahead(
    steps: list[tuple[list[int], int, int]], num_lookahead_tokens: int
) -> None:
    assert steps, "warmup ran no steps"
    for num_blocks, num_computed, num_scheduled in steps:
        num_tokens = min(
            num_computed + num_scheduled + num_lookahead_tokens, MAX_MODEL_LEN
        )
        assert num_blocks[0] >= cdiv(num_tokens, BLOCK_SIZE), (
            f"{num_blocks[0]} blocks for {num_computed}+{num_scheduled} tokens "
            f"and {num_lookahead_tokens} lookahead tokens"
        )


# 0 covers eagle / MTP / draft models, 1 covers DFlash's extra in-fill query.
@pytest.mark.parametrize("extra_lookahead", [0, 1])
@pytest.mark.parametrize("num_spec_steps", [1, 2, 3, 5, 7])
def test_warmup_kernels_reserves_lookahead_blocks(num_spec_steps, extra_lookahead):
    num_lookahead_tokens = num_spec_steps + extra_lookahead
    recorder = _StepRecorder()

    warmup_kernels(
        _make_runner([_attention_group()], num_lookahead_tokens, num_spec_steps),
        recorder.execute_model,
        recorder.sample_tokens,
    )

    _assert_covers_lookahead(recorder.steps, num_lookahead_tokens)
    assert set(recorder.num_spec_tokens_to_schedule) == {num_spec_steps}


def test_mixed_warmup_reserves_lookahead_blocks():
    num_lookahead_tokens = NUM_SPEC_STEPS + 1
    recorder = _StepRecorder()

    assert run_mixed_prefill_decode_warmup(
        _make_runner([_attention_group()], num_lookahead_tokens),
        worker_execute_model=recorder.execute_model,
        worker_sample_tokens=recorder.sample_tokens,
        num_tokens=128,
    )

    _assert_covers_lookahead(recorder.steps, num_lookahead_tokens)
    assert set(recorder.num_spec_tokens_to_schedule) == {NUM_SPEC_STEPS}


def test_mixed_warmup_decode_verifies_drafts():
    """Some decode backends allocate their largest workspace only to verify
    drafts, so the measured step must verify a full set of them."""
    outputs: list[SchedulerOutput] = []

    assert run_mixed_prefill_decode_warmup(
        _make_runner([_attention_group()], NUM_SPEC_STEPS),
        worker_execute_model=outputs.append,
        worker_sample_tokens=lambda grammar_output: None,
        num_tokens=128,
    )

    mixed_output = outputs[1]
    (decode_req_id,) = mixed_output.scheduled_cached_reqs.req_ids
    assert mixed_output.num_scheduled_tokens[decode_req_id] == NUM_SPEC_STEPS + 1
    assert mixed_output.scheduled_spec_decode_tokens == {
        decode_req_id: [0] * NUM_SPEC_STEPS
    }


def test_warmup_kernels_reserves_drafting_slots(monkeypatch):
    runner = _make_runner([_attention_group()], NUM_SPEC_STEPS)
    runner.speculative_config.max_num_new_slots_for_drafting = 1
    runner.scheduler_config.max_num_seqs = 1000
    runner.kv_cache_config.num_blocks = 100_000
    outputs: list[SchedulerOutput] = []
    _stub_warmup_sync(monkeypatch)

    warmup._warmup_kernels(runner, outputs.append, lambda grammar_output: None)

    prefill_output = outputs[0]
    num_reqs = len(prefill_output.scheduled_new_reqs)
    assert num_reqs == 2048 // (runner.decode_query_len + 1 + 1)
    assert prefill_output.total_num_scheduled_tokens + num_reqs <= runner.max_num_tokens


class _StubExtensibleCache:
    def __init__(self, warmup_committable_blocks: int) -> None:
        self.warmup_committable_blocks = warmup_committable_blocks
        self.commits: list[int] = []

    def commit(self, num_blocks: int) -> None:
        self.commits.append(num_blocks)


def test_warmup_sizes_batches_by_the_rank_agreed_committable_count():
    """Each rank measures its own free memory; the warmup batch and what it
    commits must follow the smallest count across ranks, or ranks run
    different shapes and can skip steps the others wait on."""
    runner = _make_runner(
        [_attention_group()], num_lookahead_tokens=0, num_spec_steps=0
    )
    # The engine agreed on 3 blocks, whatever this rank alone could commit.
    cache = _StubExtensibleCache(3)
    runner.extensible_kv_cache = cache
    recorder = _StepRecorder()

    warmup_kernels(runner, recorder.execute_model, recorder.sample_tokens)

    # One block per request at this length: 3 blocks less the null block fit
    # two requests, not the four `max_num_seqs` allows.
    assert len(recorder._held) == 2
    assert cache.commits[0] == 3


def test_mixed_warmup_skips_when_ranks_agree_too_few_blocks():
    runner = _make_runner([_attention_group()], num_lookahead_tokens=0)
    cache = _StubExtensibleCache(9)
    runner.extensible_kv_cache = cache
    recorder = _StepRecorder()

    # 128 tokens need 9 blocks (8 prefill + 1 decode) beyond the null block.
    assert not run_mixed_prefill_decode_warmup(
        runner, recorder.execute_model, recorder.sample_tokens, num_tokens=128
    )
    assert cache.commits == []
    assert recorder.steps == []


def test_context_prefill_warmup_attends_to_the_requested_context():
    """Full-length requests resume from a prefix hit until their cached
    context covers the requested tokens, holding what the scheduler would."""
    num_lookahead_tokens = NUM_SPEC_STEPS + 1
    runner = _make_runner([_attention_group()], num_lookahead_tokens)
    runner.extensible_kv_cache = cache = _StubExtensibleCache(1024)
    recorder = _StepRecorder()

    assert run_context_prefill_warmup(
        runner,
        recorder.execute_model,
        recorder.sample_tokens,
        num_context_tokens=2 * MAX_MODEL_LEN,
    )

    _assert_covers_lookahead(recorder.steps, num_lookahead_tokens)
    # Each request fills the model length, so three cover twice the context.
    assert len(recorder.steps) == 3
    assert sum(num_computed for _, num_computed, _ in recorder.steps) >= (
        2 * MAX_MODEL_LEN
    )
    for _, num_computed, num_scheduled in recorder.steps:
        assert num_computed + num_scheduled < MAX_MODEL_LEN
        assert num_scheduled == runner.decode_query_len + 1
    assert cache.commits == [1 + 3 * cdiv(MAX_MODEL_LEN, BLOCK_SIZE)]


def test_context_prefill_warmup_stays_within_the_context_and_vocabulary():
    """A long model length must not inflate the context past what the step
    needs, nor its prompt ids past the vocabulary they embed from."""
    runner = _make_runner([_attention_group()], num_lookahead_tokens=0)
    runner.extensible_kv_cache = _StubExtensibleCache(1024)
    outputs: list[SchedulerOutput] = []

    assert run_context_prefill_warmup(
        runner, outputs.append, lambda grammar_output: None, num_context_tokens=100
    )

    (request,) = outputs[0].scheduled_new_reqs
    assert request.num_computed_tokens == 100
    vocab_size = runner.model_config.get_vocab_size()
    assert max(request.prompt_token_ids) < vocab_size < len(request.prompt_token_ids)


def test_context_prefill_warmup_reserves_drafting_slots():
    runner = _make_runner([_attention_group()], NUM_SPEC_STEPS)
    runner.speculative_config.max_num_new_slots_for_drafting = 1
    runner.max_num_reqs = 1000
    runner.max_model_len = 16
    runner.kv_cache_config.num_blocks = 1024
    outputs: list[SchedulerOutput] = []

    assert run_context_prefill_warmup(
        runner, outputs.append, lambda grammar_output: None, num_context_tokens=10_000
    )

    prefill_output = outputs[0]
    num_reqs = len(prefill_output.scheduled_new_reqs)
    assert num_reqs == runner.max_num_tokens // (runner.decode_query_len + 2)
    assert prefill_output.total_num_scheduled_tokens + num_reqs <= runner.max_num_tokens


def test_context_prefill_warmup_is_capped_by_the_committable_blocks():
    runner = _make_runner([_attention_group()], num_lookahead_tokens=0)
    blocks_per_req = cdiv(MAX_MODEL_LEN, BLOCK_SIZE)
    runner.extensible_kv_cache = _StubExtensibleCache(blocks_per_req)
    recorder = _StepRecorder()

    # The null block leaves one block short of a single full-length request.
    assert not run_context_prefill_warmup(
        runner, recorder.execute_model, recorder.sample_tokens, MAX_MODEL_LEN
    )
    assert recorder.steps == []


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_warmup_reserves_mamba_speculative_blocks(enable_prefix_caching):
    """Mamba groups hold the running-state block plus the speculative tail.

    `MambaManager` reserves `num_speculative_blocks` blocks past the token
    range with or without prefix caching, and the mamba kernels read all
    `1 + num_speculative_blocks` of those block-table columns (see
    `mamba_get_block_table_tensor`).
    """
    recorder = _StepRecorder()

    warmup_kernels(
        _make_runner(
            [_attention_group(), _mamba_group(enable_prefix_caching)], NUM_SPEC_STEPS
        ),
        recorder.execute_model,
        recorder.sample_tokens,
    )

    assert recorder.steps, "warmup ran no steps"
    for num_blocks, num_computed, num_scheduled in recorder.steps:
        # `MambaManager` drops the lookahead tokens with prefix caching to keep
        # the allocation block-aligned, and keeps them otherwise. Pin the token
        # range and the speculative tail separately, so an implementation that
        # returned a flat `1 + num_speculative_blocks` would fail.
        if enable_prefix_caching:
            # Prefix caching sizes from the uncapped main-model range.
            lookahead, num_tokens = 0, num_computed + num_scheduled
        else:
            lookahead = NUM_SPEC_STEPS
            num_tokens = min(num_computed + num_scheduled + lookahead, MAX_MODEL_LEN)
        assert num_blocks[1] == cdiv(num_tokens, BLOCK_SIZE) + NUM_SPEC_STEPS, (
            f"prefix_caching={enable_prefix_caching}: {num_blocks[1]} mamba "
            f"blocks for {num_computed}+{num_scheduled} tokens and {lookahead} "
            "lookahead"
        )


def _hybrid_kv_cache_config(num_blocks: int) -> KVCacheConfig:
    """Attention, circular, and Mamba groups exercise every reservation branch."""
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _attention_group(),
            _circular_group(),
            _mamba_group(False),
            _mamba_group(True),
        ],
    )


def _row_length_config(dcp_world_size: int = 1) -> SimpleNamespace:
    """What `max_num_blocks_per_req` reads; align-mode Mamba specs return
    before the row clamp."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(max_dcp_size=dcp_world_size),
    )


def test_reserved_block_count_matches_real_kv_cache_manager():
    """`_reserved_block_count` must predict exactly what the real
    `KVCacheManager.allocate_slots` consumes, for every group, at every step
    of a warmup-realistic trajectory: a prefill followed by decode steps that
    mix spec and non-spec shapes, all at the fixed `num_lookahead_tokens`
    `_warmup_block_counter` binds once per model runner.

    The existing tests above pin this arithmetic against a hand-built
    `_StepRecorder` fake, which only proves the fake and the production
    function agree with each other. Driving `allocate_slots` itself is the
    only way to catch a real divergence from the allocator warmup has to
    match.

    Since `num_computed_tokens` only grows and `num_lookahead_tokens` is held
    fixed across the trajectory, the real manager's held-block count is
    non-decreasing in lockstep with the prediction, so equality (not just
    the reservation lower bound) holds at every step -- exactly the shape of
    trajectory `warmup_kernels` itself drives the allocator through.
    """
    num_lookahead_tokens = NUM_SPEC_STEPS + 1
    decode_query_len = NUM_SPEC_STEPS + 1

    kv_cache_config = _hybrid_kv_cache_config(num_blocks=256)
    groups = kv_cache_config.kv_cache_groups
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=MAX_MODEL_LEN,
        hash_block_size=BLOCK_SIZE,
        enable_caching=False,
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=decode_query_len + 1, block_size=BLOCK_SIZE
    )

    def _step(num_new_tokens: int) -> None:
        computed_blocks, num_new_computed, _ = manager.get_computed_blocks(request)
        blocks = manager.allocate_slots(
            request,
            num_new_tokens,
            num_new_computed,
            computed_blocks,
            num_lookahead_tokens=num_lookahead_tokens,
        )
        assert blocks is not None, "block pool exhausted"
        held = manager.get_block_ids(request.request_id)
        num_tokens = request.num_computed_tokens + num_new_tokens
        for group, group_held in zip(groups, held):
            expected = _reserved_block_count(
                num_tokens,
                group,
                vllm_config=_row_length_config(),
                num_lookahead_tokens=num_lookahead_tokens,
                max_model_len=MAX_MODEL_LEN,
                max_encoder_len=0,
            )
            params = group.manager_config.params
            prefix_caching = getattr(params, "enable_prefix_caching", None)
            assert len(group_held) == expected, (
                f"{group.manager_cls.__name__} prefix_caching={prefix_caching}: "
                "real manager "
                f"holds {len(group_held)} blocks for {num_tokens} tokens, "
                f"_reserved_block_count predicts {expected}"
            )
        request.num_computed_tokens = num_tokens

    # Prefill, a spec decode step, a no-draft decode step, and another spec
    # decode step: the same shapes `warmup_kernels` drives its decode steps
    # through (see `decode_steps` in `warmup.py`).
    _step(decode_query_len + 1)
    _step(decode_query_len)
    _step(1)
    _step(decode_query_len)

    manager.free(request)


def test_reserved_block_count_scales_dcp_sharded_blocks():
    """Under DCP the scheduler's block of a sharded group spans every rank, so
    a long prompt holds `dcp_world_size` times fewer blocks than locally."""
    dcp_world_size = 4
    kv_cache_config = KVCacheConfig(
        num_blocks=256, kv_cache_tensors=[], kv_cache_groups=[_attention_group()]
    )
    (group,) = kv_cache_config.kv_cache_groups
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=MAX_MODEL_LEN,
        hash_block_size=BLOCK_SIZE,
        enable_caching=False,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=BLOCK_SIZE * dcp_world_size,
    )
    num_tokens = MAX_MODEL_LEN - 1
    (request,) = create_requests(
        num_requests=1, num_tokens=num_tokens, block_size=BLOCK_SIZE
    )
    computed_blocks, num_new_computed, _ = manager.get_computed_blocks(request)
    assert manager.allocate_slots(
        request, num_tokens, num_new_computed, computed_blocks
    )
    (held,) = manager.get_block_ids(request.request_id)

    assert len(held) == _reserved_block_count(
        num_tokens,
        group,
        vllm_config=_row_length_config(dcp_world_size),
        num_lookahead_tokens=0,
        max_model_len=MAX_MODEL_LEN,
        max_encoder_len=0,
        dcp_world_size=dcp_world_size,
    )
    assert len(held) == cdiv(num_tokens, BLOCK_SIZE * dcp_world_size)
    manager.free(request)


def _config_without_post_init(
    speculative_config: SpeculativeConfig | None,
) -> VllmConfig:
    """A real `VllmConfig` built without `__post_init__`, which would otherwise
    require a resolvable draft model. The lookahead properties only read
    `speculative_config` and `diffusion_config`."""
    config = object.__new__(VllmConfig)
    object.__setattr__(config, "speculative_config", speculative_config)
    object.__setattr__(config, "diffusion_config", None)
    return config


@pytest.mark.parametrize(
    ("method", "draft_hf_config", "expected"),
    [
        ("eagle", None, NUM_SPEC_STEPS),
        ("eagle3", None, NUM_SPEC_STEPS),
        ("mtp", None, NUM_SPEC_STEPS),
        ("dspark", None, NUM_SPEC_STEPS),
        ("dspark", {"sample_from_anchor": True}, NUM_SPEC_STEPS),
        ("dspark", {"sample_from_anchor": False}, NUM_SPEC_STEPS + 1),
        ("draft_model", None, NUM_SPEC_STEPS),
        # DFlash's in-fill decoding adds a query for the last sampled token.
        ("dflash", None, NUM_SPEC_STEPS + 1),
        (
            "dflash",
            {"dflash_config": {"sample_from_anchor": False}},
            NUM_SPEC_STEPS + 1,
        ),
        # Anchor-first DFlash drafts have no separate bonus query.
        ("dflash", {"dflash_config": {"sample_from_anchor": True}}, NUM_SPEC_STEPS),
        # Some checkpoints set the flag at the top level, as DSpark does.
        ("dflash", {"sample_from_anchor": True}, NUM_SPEC_STEPS),
        ("ngram", None, 0),
        ("ngram_gpu", None, 0),
        ("suffix", None, 0),
        ("extract_hidden_states", None, 0),
    ],
)
def test_num_lookahead_tokens_per_method(
    method: str, draft_hf_config: dict | None, expected: int
):
    """`VllmConfig.num_lookahead_tokens` is the single source of the reservation.

    Both the scheduler and the warmup read it, so a wrong answer here silently
    changes how many blocks every request holds. Exercises the real property
    and the real `SpeculativeConfig` predicates; the config is built without
    `__post_init__` because the speculative methods otherwise require a draft
    model to be resolvable.
    """
    speculative_config = object.__new__(SpeculativeConfig)
    object.__setattr__(speculative_config, "method", method)
    object.__setattr__(speculative_config, "num_speculative_tokens", NUM_SPEC_STEPS)
    hf_config = SimpleNamespace(**(draft_hf_config or {}))
    object.__setattr__(
        speculative_config,
        "draft_model_config",
        SimpleNamespace(hf_config=hf_config, architectures=[]),
    )

    config = _config_without_post_init(speculative_config)

    assert config.num_lookahead_tokens == expected


def test_num_lookahead_tokens_without_speculation():
    config = _config_without_post_init(None)

    assert config.num_lookahead_tokens == 0


@pytest.mark.parametrize("max_num_reqs", [4, 2, 1])
@pytest.mark.parametrize("max_logprobs", [0, 5, -1])
def test_sizing_warmup_requests_prompt_logprobs_on_its_prefill(
    max_logprobs, max_num_reqs
):
    """Prompt logprobs materialize full-vocab logits a chunk at a time, which
    no other step reaches. The sizing step requests them on its real prefill,
    so the runtime path computes them from the model's own hidden states.

    They are computed for every token of a step that requests them, so with a
    budget beyond max_model_len they are measured on a single-prompt step and
    the full-budget step runs without them. A runner without room for a second
    prefill request runs one step."""
    runner = _make_runner([_attention_group()], num_lookahead_tokens=0)
    runner.model_config = SimpleNamespace(
        get_vocab_size=lambda: 64, max_logprobs=max_logprobs, use_mla=False
    )
    runner.max_num_reqs = max_num_reqs
    recorder = _StepRecorder()
    # (scheduled tokens, prompt_logprobs of each prefill request) per step
    steps: list[tuple[int, list[int | None]]] = []

    def execute_model(scheduler_output) -> None:
        prefill = [
            r.sampling_params.prompt_logprobs
            for r in scheduler_output.scheduled_new_reqs
            if "_prefill_" in r.req_id
        ]
        if prefill:
            steps.append((scheduler_output.total_num_scheduled_tokens, prefill))
        recorder.execute_model(scheduler_output)

    warmup.run_kv_cache_sizing_warmup(runner, execute_model, recorder.sample_tokens)

    expected = None if max_logprobs == 0 else max_logprobs
    if max_num_reqs == 1:
        assert steps == [(MAX_MODEL_LEN - 1, [expected])]
        return
    logprob_steps = [step for step in steps if step[1] != [None] * len(step[1])]
    if expected is None:
        assert logprob_steps == []
    else:
        assert logprob_steps == [(MAX_MODEL_LEN, [expected])]
    budget = runner.scheduler_config.max_num_batched_tokens
    assert max(n for n, _ in steps) == min(budget, max_num_reqs * (MAX_MODEL_LEN - 1))


class _AsyncStepOutput:
    """Minimal weakref-able stand-in for AsyncOutput / AsyncPoolingOutput."""


class _WarmupSyncRecorder:
    """Tracks step/sync ordering and enforces output liveness across syncs."""

    def __init__(self, *, allow_final_device_sync: bool) -> None:
        self.events: list[str] = []
        self.all_refs: list[weakref.ReferenceType] = []
        self._pending_refs: list[weakref.ReferenceType] = []
        self._expect_output = False
        self._allow_final_device_sync = allow_final_device_sync

    def track_output(self) -> _AsyncStepOutput:
        assert all(ref() is None for ref in self.all_refs), (
            "previous step outputs were not released before the next step"
        )
        out = _AsyncStepOutput()
        ref = weakref.ref(out)
        self._pending_refs.append(ref)
        self.all_refs.append(ref)
        self._expect_output = True
        return out

    def on_stream_sync(self) -> None:
        if self._expect_output:
            assert self._pending_refs, "expected live output before stream sync"
            assert all(ref() is not None for ref in self._pending_refs), (
                "step output freed before current_stream().synchronize()"
            )
        self.events.append("stream_sync")

    def on_copy_sync(self) -> None:
        if self._expect_output:
            assert self._pending_refs, "expected live output before copy sync"
            assert all(ref() is not None for ref in self._pending_refs), (
                "step output freed before output_copy_stream.synchronize()"
            )
        self._pending_refs.clear()
        self._expect_output = False
        self.events.append("copy_sync")

    def on_device_sync(self) -> None:
        assert self._allow_final_device_sync, (
            "per-step warmup must not call full device sync"
        )
        assert self.events and self.events[-1] == "cleanup", (
            "full device sync must not run between prefill/decode warmup steps"
        )
        assert self._pending_refs and all(
            ref() is not None for ref in self._pending_refs
        ), "cleanup_result freed before final synchronize()"
        self._pending_refs.clear()
        self._expect_output = False
        self.events.append("device_sync")


def test_sizing_warmup_waits_for_each_step(monkeypatch):
    """Warmup must retire main-stream readers and output_copy_stream D2H copies
    while each step's async output stays alive, without full-device sync."""
    runner = _make_runner([_attention_group()], num_lookahead_tokens=0)
    runner.model_config = SimpleNamespace(
        get_vocab_size=lambda: 64, max_logprobs=0, use_mla=False
    )
    rec = _WarmupSyncRecorder(allow_final_device_sync=False)
    sample_count = 0

    def _exec(_scheduler_output):
        rec.events.append("step")
        return None

    def _sample(_grammar_output):
        nonlocal sample_count
        sample_count += 1
        return rec.track_output()

    runner.output_copy_stream = SimpleNamespace(synchronize=rec.on_copy_sync)
    _stub_warmup_sync(
        monkeypatch,
        on_stream_sync=rec.on_stream_sync,
        on_device_sync=rec.on_device_sync,
    )

    warmup.run_kv_cache_sizing_warmup(runner, _exec, _sample)

    assert sample_count > 0
    assert rec.events == ["step", "stream_sync", "copy_sync"] * (len(rec.events) // 3)
    assert all(ref() is None for ref in rec.all_refs)


@pytest.mark.parametrize("is_pooling_model", [False, True])
def test_kernel_warmup_synchronizes_async_outputs_each_step(
    monkeypatch, is_pooling_model
):
    """warmup_kernels must synchronize current_stream and output_copy_stream
    on every prefill and decode step while outputs stay alive, forward
    grammar_output on prefill only, and avoid mid-warmup full device sync."""
    runner = _make_runner(
        [_attention_group()], num_lookahead_tokens=0, num_spec_steps=0
    )
    runner.is_pooling_model = is_pooling_model
    if is_pooling_model:
        runner.model_config.get_pooling_task = lambda _tasks: "embed"
        runner.get_supported_tasks = lambda: ("embed",)
        runner.model_config.pooler_config = None
        runner.model_config.verify_pooling_params = lambda _params: None

    rec = _WarmupSyncRecorder(allow_final_device_sync=True)
    seen_grammar_outputs: list[GrammarOutput | None] = []

    def _exec(scheduler_output):
        if scheduler_output.finished_req_ids:
            rec.events.append("cleanup")
            return rec.track_output()
        rec.events.append("exec")
        return rec.track_output() if is_pooling_model else None

    def _sample(grammar_output):
        assert not is_pooling_model, "pooling warmup must not sample tokens"
        seen_grammar_outputs.append(grammar_output)
        rec.events.append("sample")
        return rec.track_output()

    runner.output_copy_stream = SimpleNamespace(synchronize=rec.on_copy_sync)
    _stub_warmup_sync(
        monkeypatch,
        on_stream_sync=rec.on_stream_sync,
        on_device_sync=rec.on_device_sync,
    )

    warmup_kernels(runner, _exec, _sample)

    if is_pooling_model:
        assert rec.events[:3] == ["exec", "stream_sync", "copy_sync"]
        assert "cleanup" in rec.events
        assert seen_grammar_outputs == []
    else:
        per_step = ["exec", "sample", "stream_sync", "copy_sync"]
        assert rec.events[: len(per_step) * 4] == per_step * 4
        assert "cleanup" in rec.events
        assert isinstance(seen_grammar_outputs[0], GrammarOutput)
        assert seen_grammar_outputs[1:] == [None, None, None]
    assert all(ref() is None for ref in rec.all_refs)


@pytest.mark.parametrize(
    "max_num_reqs, committable_blocks, expected_prefill_lens",
    [
        # Two full-length prompts plus the remainder fill the 2048-token budget.
        (4, None, [MAX_MODEL_LEN - 1, MAX_MODEL_LEN - 1, 1]),
        # Two request slots go to prefills rather than to a decode request.
        (2, None, [MAX_MODEL_LEN - 1, MAX_MODEL_LEN - 1]),
        # 1 decode + 64 prefill blocks fit; a second 64-block prompt does not.
        (4, 100, [MAX_MODEL_LEN - 1]),
        # A single-request runner measures the prefill alone.
        (1, None, [MAX_MODEL_LEN - 1]),
    ],
)
def test_sizing_warmup_fills_token_budget_beyond_max_model_len(
    monkeypatch, max_num_reqs, committable_blocks, expected_prefill_lens
):
    """max_num_batched_tokens can exceed max_model_len, so the scheduler can
    pack several prompts into one step. The sizing step must reach that
    budget, splitting it across requests the runner and KV cache can hold."""
    runner = _make_runner(
        [_attention_group()], num_lookahead_tokens=0, num_spec_steps=0
    )
    runner.model_config = SimpleNamespace(
        get_vocab_size=lambda: 64, max_logprobs=0, use_mla=False
    )
    runner.max_num_reqs = max_num_reqs
    if committable_blocks is not None:
        runner.extensible_kv_cache = _StubExtensibleCache(committable_blocks)
        monkeypatch.setattr(
            warmup, "_measure_sizing_step", lambda runner: contextlib.nullcontext()
        )
    outputs: list[SchedulerOutput] = []

    warmup.run_kv_cache_sizing_warmup(
        runner, outputs.append, lambda grammar_output: None
    )

    # The step whose prompts run up to max_model_len - 1.
    step = max(
        outputs,
        key=lambda o: max(
            (len(r.prompt_token_ids) for r in o.scheduled_new_reqs), default=0
        ),
    )
    prefill_lens = [len(r.prompt_token_ids) for r in step.scheduled_new_reqs]
    assert prefill_lens == expected_prefill_lens
    num_decode_reqs = len(step.scheduled_cached_reqs.req_ids)
    assert num_decode_reqs == (1 if max_num_reqs > 2 else 0)
    assert step.total_num_scheduled_tokens == num_decode_reqs + sum(prefill_lens)
    assert step.total_num_scheduled_tokens == sum(step.num_scheduled_tokens.values())


@pytest.mark.parametrize(
    "max_num_reqs, max_num_active_seqs, max_model_len, num_draft_slots, expected_step",
    [
        # A prompt in each of the 4 slots, the rest of the 2048-token budget
        # on the first ones, up to max_model_len - 1 each.
        (4, None, MAX_MODEL_LEN, 0, ([1023, 1023, 1, 1], 0)),
        # Each request also takes its draft slots from the budget.
        (4, None, MAX_MODEL_LEN, 3, ([1023, 1011, 1, 1], 0)),
        # Draft slots leave room for 510 one-token prompts next to the decode
        # request, as the scheduler would admit; the last token goes first.
        (1024, None, MAX_MODEL_LEN, 3, ([2] + [1] * 509, 1)),
        # A DFlash/DSpark draft pass of 4 rows per request admits 512 of the
        # 1024 slots, which the step must not exceed.
        (1024, 512, MAX_MODEL_LEN, 0, ([1023, 515] + [1] * 510, 0)),
        # Nor an explicit --max-num-active-seqs below what the draft pass fits.
        (1024, 300, MAX_MODEL_LEN, 0, ([1023, 727] + [1] * 298, 0)),
        # The full-budget step already holds a prompt in every slot.
        (4, None, 514, 0, None),
    ],
)
def test_sizing_warmup_spreads_token_budget_over_every_request_slot(
    monkeypatch,
    max_num_reqs,
    max_num_active_seqs,
    max_model_len,
    num_draft_slots,
    expected_step,
):
    """Per-sequence or per-chunk state peaks with a prompt in every request
    slot, so the sizing warmup also measures a step of as many prompts
    as the scheduler could admit, the rest of the budget on the first ones,
    unless the full-budget step holds as many already."""
    runner = _make_runner([_attention_group()], num_lookahead_tokens=0)
    runner.model_config = SimpleNamespace(
        get_vocab_size=lambda: 64, max_logprobs=0, use_mla=False
    )
    runner.max_num_reqs = max_num_reqs
    runner.scheduler_config.max_num_active_seqs = max_num_active_seqs
    runner.max_model_len = max_model_len
    runner.speculative_config.max_num_new_slots_for_drafting = num_draft_slots
    measuring = False

    @contextlib.contextmanager
    def measure_sizing_step(runner):
        nonlocal measuring
        measuring = True
        yield
        measuring = False

    monkeypatch.setattr(warmup, "_measure_sizing_step", measure_sizing_step)
    measured_steps: list[SchedulerOutput] = []

    def execute_model(scheduler_output) -> None:
        if measuring:
            measured_steps.append(scheduler_output)

    warmup.run_kv_cache_sizing_warmup(
        runner,
        execute_model,
        lambda grammar_output: None,
    )

    if expected_step is None:
        assert len(measured_steps) == 1
        return
    assert len(measured_steps) == 2
    step = measured_steps[-1]
    prefill_lens, num_decodes = expected_step
    assert [len(r.prompt_token_ids) for r in step.scheduled_new_reqs] == prefill_lens
    assert len(step.scheduled_cached_reqs.req_ids) == num_decodes


def test_pack_prefill_lens_fewest_prompts_matches_full_length_split():
    """With the fewest prompts that hold the tokens, packing gives the
    full-length prompts and then the remainder, as the mixed warmup always
    split them."""
    for max_len in range(1, 40):
        for num_tokens in range(1, 300):
            expected = [
                min(max_len, num_tokens - i) for i in range(0, num_tokens, max_len)
            ]
            assert (
                warmup._pack_prefill_lens(
                    num_tokens, cdiv(num_tokens, max_len), max_len
                )
                == expected
            )


def _host_group(block_size: int = BLOCK_SIZE) -> KVCacheGroup:
    return new_kv_cache_group(
        ["host_layer"],
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        host_resident=True,
    )


def _block_ids_per_group(outputs: list[SchedulerOutput], num_groups: int):
    block_ids: list[list[int]] = [[] for _ in range(num_groups)]
    for output in outputs:
        new_block_ids = [req.block_ids for req in output.scheduled_new_reqs]
        new_block_ids += [
            ids for ids in output.scheduled_cached_reqs.new_block_ids if ids is not None
        ]
        for req_block_ids in new_block_ids:
            for group_ids, ids in zip(block_ids, req_block_ids):
                group_ids.extend(ids)
    return block_ids


@pytest.mark.parametrize(
    ("entry_point", "num_pool1_blocks"),
    [
        (
            lambda runner, execute: warmup._warmup_kernels(
                runner, execute, lambda grammar_output: None
            ),
            8,
        ),
        (
            lambda runner, execute: run_mixed_prefill_decode_warmup(
                runner, execute, lambda grammar_output: None, num_tokens=128
            ),
            12,
        ),
        (
            lambda runner, execute: run_context_prefill_warmup(
                runner, execute, lambda grammar_output: None, 4 * MAX_MODEL_LEN
            ),
            200,
        ),
    ],
    ids=["kernels", "mixed", "context"],
)
def test_warmup_block_ids_stay_in_their_pool(
    entry_point, num_pool1_blocks, monkeypatch
):
    runner = _make_runner([_attention_group(), _host_group()], num_lookahead_tokens=0)
    runner.kv_cache_config.hisparse_host_num_blocks = num_pool1_blocks
    outputs: list[SchedulerOutput] = []
    _stub_warmup_sync(monkeypatch)

    entry_point(runner, outputs.append)

    pool0_ids, pool1_ids = _block_ids_per_group(outputs, num_groups=2)
    assert pool1_ids, "warmup allocated no pool-1 blocks"
    assert len(set(pool1_ids)) == len(pool1_ids)
    assert min(pool1_ids) > 0 and max(pool1_ids) < num_pool1_blocks
    assert len(set(pool0_ids)) == len(pool0_ids)
    assert min(pool0_ids) > 0 and max(pool0_ids) < 1024


# 2 blocks fit no kernel warmup request; 9 fit one.
@pytest.mark.parametrize("num_committable_blocks", [2, 9])
def test_kernel_warmup_never_shares_a_block_between_groups_of_a_pool(
    num_committable_blocks, monkeypatch
):
    """Groups in one pool share KV tensors, so must not share a block."""
    runner = _make_runner(
        [_attention_group(), _mamba_group(enable_prefix_caching=False)],
        NUM_SPEC_STEPS,
    )
    runner.extensible_kv_cache = _StubExtensibleCache(num_committable_blocks)
    outputs: list[SchedulerOutput] = []
    _stub_warmup_sync(monkeypatch)

    warmup._warmup_kernels(runner, outputs.append, lambda grammar_output: None)

    block_ids = sum(_block_ids_per_group(outputs, num_groups=2), [])
    assert len(set(block_ids)) == len(block_ids)
    assert all(0 < i < num_committable_blocks for i in block_ids)
    assert bool(block_ids) == (num_committable_blocks == 9)


def test_kernel_warmup_uses_the_null_block_while_writes_go_there(monkeypatch):
    """With writes on the null block, kernel warmup runs max_num_seqs requests
    there and commits nothing, however few blocks each pool holds."""
    runner = _make_runner([_attention_group(), _host_group()], num_lookahead_tokens=0)
    runner.kv_cache_config.hisparse_host_num_blocks = 2
    runner.block_tables.redirect_writes_to_null_block = True
    cache = _StubExtensibleCache(2)
    runner.extensible_kv_cache = cache
    outputs: list[SchedulerOutput] = []
    _stub_warmup_sync(monkeypatch)

    warmup._warmup_kernels(runner, outputs.append, lambda grammar_output: None)

    assert len(outputs[0].scheduled_new_reqs) == runner.scheduler_config.max_num_seqs
    device_ids, host_ids = _block_ids_per_group(outputs, num_groups=2)
    assert device_ids and host_ids and set(device_ids + host_ids) == {0}
    assert cache.commits == []
