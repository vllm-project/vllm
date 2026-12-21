# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The V2 warmup must reserve the KV blocks the scheduler would reserve.

`KVCacheManager.allocate_slots` sizes every allocation for
`num_computed + num_scheduled + num_lookahead_tokens`, because the speculator
writes KV past the token range the target model was scheduled for. The warmup
hand-builds its `SchedulerOutput`s, so it has to reserve the same blocks.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager
from tests.v1.core.utils import create_requests
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import VllmConfig
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.worker.gpu.warmup import (
    _reserved_block_count,
    run_mixed_prefill_decode_warmup,
    warmup_kernels,
)

BLOCK_SIZE = 16
MAX_MODEL_LEN = 1024
NUM_SPEC_STEPS = 3

# `warmup_kernels` ends on `torch.accelerator.synchronize()`.
pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="warmup synchronizes on the accelerator"
)


def _attention_group() -> KVCacheGroupSpec:
    return KVCacheGroupSpec(
        ["layer"],
        FullAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )


def _circular_group() -> KVCacheGroupSpec:
    return KVCacheGroupSpec(
        ["circular"],
        CircularBufferSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )


def _mamba_group(mamba_cache_mode: str) -> KVCacheGroupSpec:
    # Name carries the mode so several groups can coexist in one config.
    return KVCacheGroupSpec(
        [f"mamba_{mamba_cache_mode}"],
        MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=((1,),),
            dtypes=(torch.float32,),
            mamba_cache_mode=mamba_cache_mode,
            num_speculative_blocks=NUM_SPEC_STEPS,
        ),
    )


def _make_runner(
    kv_cache_groups: list[KVCacheGroupSpec],
    num_lookahead_tokens: int,
    num_spec_steps: int = NUM_SPEC_STEPS,
) -> SimpleNamespace:
    """Stub model runner exposing only what the warmup entry points read."""
    return SimpleNamespace(
        num_speculative_steps=num_spec_steps,
        speculative_config=SimpleNamespace() if num_spec_steps else None,
        adaptive_verification=None,
        speculator=None,
        rejection_sampler=None,
        sampler=None,
        decode_query_len=num_spec_steps + 1,
        is_pooling_model=False,
        is_encoder_decoder=False,
        is_last_pp_rank=True,
        max_num_reqs=4,
        max_model_len=MAX_MODEL_LEN,
        dcp_size=1,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        model_state=SimpleNamespace(max_encoder_len=0),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=2048),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=kv_cache_groups, num_blocks=1024
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=num_lookahead_tokens, is_mm_encoder_only=False
        ),
        kv_block_zeroer=None,
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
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


@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
def test_warmup_reserves_mamba_speculative_blocks(mamba_cache_mode):
    """Mamba groups hold the running-state block plus the speculative tail.

    `MambaManager` reserves `num_speculative_blocks` blocks past the token
    range in every cache mode, and the mamba kernels read all
    `1 + num_speculative_blocks` of those block-table columns (see
    `mamba_get_block_table_tensor`).
    """
    recorder = _StepRecorder()

    warmup_kernels(
        _make_runner(
            [_attention_group(), _mamba_group(mamba_cache_mode)], NUM_SPEC_STEPS
        ),
        recorder.execute_model,
        recorder.sample_tokens,
    )

    assert recorder.steps, "warmup ran no steps"
    for num_blocks, num_computed, num_scheduled in recorder.steps:
        # `MambaManager` drops the lookahead tokens in align mode to keep the
        # allocation block-aligned, and keeps them otherwise. Pin the token
        # range and the speculative tail separately, so an implementation that
        # returned a flat `1 + num_speculative_blocks` would fail.
        if mamba_cache_mode == "align":
            # Align mode sizes from the uncapped main-model range.
            lookahead, num_tokens = 0, num_computed + num_scheduled
        else:
            lookahead = NUM_SPEC_STEPS
            num_tokens = min(num_computed + num_scheduled + lookahead, MAX_MODEL_LEN)
        assert num_blocks[1] == cdiv(num_tokens, BLOCK_SIZE) + NUM_SPEC_STEPS, (
            f"{mamba_cache_mode}: {num_blocks[1]} mamba blocks for "
            f"{num_computed}+{num_scheduled} tokens and {lookahead} lookahead"
        )


class _ZeroRecorder:
    def __init__(self) -> None:
        self.zeroed: set[int] = set()

    def zero_block_ids(self, block_ids: list[int]) -> None:
        self.zeroed.update(block_ids)

    def warmup(self, num_kv_blocks: int) -> None:
        pass


def _written_block_ids(recorder: "_BlockIdRecorder") -> set[int]:
    return {0} | recorder.block_ids


class _BlockIdRecorder(_StepRecorder):
    """Also collects every block id the warmup steps hand to the model."""

    def __init__(self) -> None:
        super().__init__()
        self.block_ids: set[int] = set()

    def execute_model(self, scheduler_output) -> None:
        for new_req in scheduler_output.scheduled_new_reqs:
            for ids in new_req.block_ids:
                self.block_ids.update(ids)
        for new_block_ids in scheduler_output.scheduled_cached_reqs.new_block_ids:
            for ids in new_block_ids or ():
                self.block_ids.update(ids)
        super().execute_model(scheduler_output)


@pytest.mark.parametrize("mixed", [False, True])
def test_warmup_rezeroes_every_block_it_wrote(mixed):
    """Warmup fills blocks behind the scheduler's back, so it must zero them all.

    A block reallocated for an async KV load skips alloc-time zeroing, and the
    pages the load does not write would keep the dummy KV or Mamba states.
    """
    recorder = _BlockIdRecorder()
    runner = _make_runner([_attention_group(), _mamba_group("none")], NUM_SPEC_STEPS)
    runner.kv_block_zeroer = _ZeroRecorder()
    if mixed:
        assert run_mixed_prefill_decode_warmup(
            runner,
            worker_execute_model=recorder.execute_model,
            worker_sample_tokens=recorder.sample_tokens,
            num_tokens=128,
        )
    else:
        warmup_kernels(runner, recorder.execute_model, recorder.sample_tokens)
    assert len(recorder.block_ids) > 1
    assert _written_block_ids(recorder) <= runner.kv_block_zeroer.zeroed


def _hybrid_kv_cache_config(num_blocks: int) -> KVCacheConfig:
    """Attention, circular, and Mamba groups exercise every reservation branch."""
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _attention_group(),
            _circular_group(),
            _mamba_group("none"),
            _mamba_group("align"),
        ],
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
    specs = [g.kv_cache_spec for g in kv_cache_config.kv_cache_groups]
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
        for spec, group_held in zip(specs, held):
            expected = _reserved_block_count(
                num_tokens,
                spec,
                num_lookahead_tokens=num_lookahead_tokens,
                max_model_len=MAX_MODEL_LEN,
                max_encoder_len=0,
            )
            assert len(group_held) == expected, (
                f"{type(spec).__name__} "
                f"mode={getattr(spec, 'mamba_cache_mode', None)}: real manager "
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


@pytest.mark.parametrize("dcp_world_size", [1, 4])
def test_reserved_block_count_matches_real_kv_cache_manager_dcp(dcp_world_size):
    """Under DCP the scheduler's managers allocate a
    DCP-sharded group in ``block_size * dcp_world_size``-token blocks (each
    rank keeps its ``block_size`` share). `_reserved_block_count` must count
    the same blocks, or warmup over-reserves up to ``dcp_world_size`` times
    and overflows the worker's block-table row (``cdiv(max_model_len,
    block_size * dcp)`` wide). A sharded attention group plus an unsharded
    Mamba group, like the K3.1 DCP decode; the max_model_len gives the
    sharded rows ``MAX_MODEL_LEN // (BLOCK_SIZE * 4)`` blocks."""
    num_lookahead_tokens = NUM_SPEC_STEPS + 1
    sharded = KVCacheGroupSpec(
        ["sharded"],
        FullAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            dcp_sharded=True,
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[sharded, _mamba_group("none")],
    )
    specs = [g.kv_cache_spec for g in kv_cache_config.kv_cache_groups]
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=MAX_MODEL_LEN,
        hash_block_size=BLOCK_SIZE,
        enable_caching=False,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=BLOCK_SIZE * dcp_world_size,
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=MAX_MODEL_LEN, block_size=BLOCK_SIZE
    )
    row_capacity = cdiv(MAX_MODEL_LEN, BLOCK_SIZE * dcp_world_size)
    # Prompt chunks, then spec-decode steps up to max_model_len.
    for num_new_tokens in (333, 4, 1, 4, 300, MAX_MODEL_LEN - 642 - 4, 4):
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
        for spec, group_held in zip(specs, held):
            expected = _reserved_block_count(
                num_tokens,
                spec,
                num_lookahead_tokens=num_lookahead_tokens,
                max_model_len=MAX_MODEL_LEN,
                max_encoder_len=0,
                dcp_world_size=dcp_world_size,
            )
            assert len(group_held) == expected, (
                f"{type(spec).__name__}: real manager holds {len(group_held)} "
                f"blocks for {num_tokens} tokens at DCP{dcp_world_size}, "
                f"_reserved_block_count predicts {expected}"
            )
        assert len(held[0]) <= row_capacity
        request.num_computed_tokens = num_tokens
    assert len(held[0]) == row_capacity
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
        SimpleNamespace(hf_config=hf_config),
    )

    config = _config_without_post_init(speculative_config)

    assert config.num_lookahead_tokens == expected


def test_num_lookahead_tokens_without_speculation():
    config = _config_without_post_init(None)

    assert config.num_lookahead_tokens == 0
