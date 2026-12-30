# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `retain_prompt_ends_only`: which window chunks are demoted, and when."""

from collections.abc import Callable
from typing import NamedTuple

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    RequestRunner,
    generate_store_output,
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import OffloadKey, get_offload_group_idx
from vllm.v1.request import RequestStatus

BLOCK_SIZE = 4
WINDOW_BLOCKS = 2
ATTENTION = dict(
    block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
)
WINDOW_LAYERS = {
    "mamba": lambda: mamba_layer(
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    ),
    "sliding_window": lambda: sliding_window_layer(
        **ATTENTION, sliding_window=WINDOW_BLOCKS * BLOCK_SIZE
    ),
}


class Turn(NamedTuple):
    # Window chunks offered to the manager.
    stored: set[OffloadKey]
    demoted: set[OffloadKey]


@pytest.fixture
def make_runner(request_runner) -> Callable[..., RequestRunner]:
    def make_runner(layer: str, enabled: bool = True, **kwargs) -> RequestRunner:
        runner = request_runner(
            block_size=BLOCK_SIZE,
            num_gpu_blocks=200,
            async_scheduling=False,
            kv_cache_groups=[
                make_kv_cache_group(["full"], AttentionSpec(**ATTENTION)),
                make_kv_cache_group(["window"], WINDOW_LAYERS[layer]()),
            ],
            retention_interval=0,
            extra_config_overrides={
                "offload_prompt_only": True,
                "retain_prompt_ends_only": enabled,
            },
            **kwargs,
        )
        runner.manager.prepare_store.side_effect = lambda keys, *args, **kwargs: (
            generate_store_output(keys)
        )
        return runner

    return make_runner


@pytest.fixture(params=WINDOW_LAYERS)
def runner(request, make_runner) -> RequestRunner:
    return make_runner(request.param)


def _serve(
    runner: RequestRunner, token_ids: list[int], output: tuple[int, ...] = (0,)
) -> Turn:
    """Run a request to its end."""
    runner.manager.reset_mock()
    runner.new_request(token_ids=token_ids)
    runner._run(decoded_tokens=[*output, EOS_TOKEN_ID], complete_transfers=True)
    return _get_turn(runner)


def _get_turn(runner: RequestRunner) -> Turn:
    stores = runner.manager.prepare_store.call_args_list
    demotions = runner.manager.demote.call_args_list
    return Turn(
        {key for c in stores for key in c.args[0] if get_offload_group_idx(key) == 1},
        {key for c in demotions for key in c.args[0]},
    )


def _tokens(start: int, num_blocks: int) -> list[int]:
    """Whole blocks of distinct tokens."""
    return list(range(1000 * start, 1000 * start + num_blocks * BLOCK_SIZE))


def test_older_ends_are_demoted_two_turns_later(runner):
    """The last two ends of a conversation stay, for its next turn and a retry."""
    prompt = _tokens(1, 4) + [1]
    turns = []
    for turn in range(2, 6):
        turns.append(_serve(runner, prompt))
        prompt += _tokens(turn, 4)
    first, second, third, fourth = turns

    assert first.stored and second.stored and third.stored
    assert not first.demoted and not second.demoted
    assert third.demoted == first.stored
    # A turn also offers the chunks of its hit again.
    assert fourth.demoted == second.stored - first.stored


def test_next_turn_resumes_after_the_stored_end(runner):
    """The device cache also holds the output of a turn, which the tier skips."""
    prompt, output = _tokens(1, 4) + [1], _tokens(2, 3)[1:]
    first = _serve(runner, prompt, output=tuple(output))
    prompt += [*output, *_tokens(3, 4), 1]
    second = _serve(runner, prompt)
    third = _serve(runner, prompt + _tokens(4, 4))

    assert first.stored and not second.demoted
    assert third.demoted == first.stored


def test_window_moves_by_less_than_its_size(make_runner):
    """Chunks that a kept end still needs stay with it."""
    runner = make_runner("sliding_window")
    prompt = _tokens(1, 4) + [1]
    turns = []
    for turn in range(2, 7):
        turns.append(_serve(runner, prompt))
        prompt += _tokens(turn, 1)

    demoted = [turn.demoted for turn in turns]
    assert demoted[0] == demoted[1] == set()
    # From the third turn on, one more chunk drops out of the last two windows.
    assert [len(keys) for keys in demoted[2:]] == [1, 1, 1]
    assert demoted[2] | demoted[3] == turns[0].stored


def test_resending_a_prompt_demotes_nothing(runner):
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt)
    prompt += _tokens(2, 4)
    _serve(runner, prompt)

    assert not _serve(runner, prompt).demoted
    assert _serve(runner, prompt + _tokens(3, 4)).demoted == first.stored


def test_an_end_with_two_continuations_is_not_demoted(runner):
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt)
    a, b = prompt + _tokens(2, 4), prompt + _tokens(3, 4)
    turns = [
        _serve(runner, tokens)
        for tokens in (a, b, a + _tokens(4, 4), b + _tokens(5, 4))
    ]

    assert first.stored
    assert not any(turn.demoted for turn in turns)


def test_branch_leaves_the_other_end_of_a_turn_alone(runner):
    """A prompt of whole blocks stores two ends, at its last block and before it."""
    prompt = _tokens(1, 4)
    first = _serve(runner, prompt)
    a = _serve(runner, prompt + _tokens(2, 4))
    b = _serve(runner, prompt[:-1] + _tokens(3, 4))

    # Nothing resumed before the last block until `b` did.
    assert a.demoted and a.demoted < first.stored
    assert not b.demoted


def test_shared_prefix_is_not_demoted(runner):
    """The window at the end of a shared system prompt serves other requests."""
    system = _tokens(1, 6)
    _serve(runner, system + _tokens(2, 4) + [1])
    prompt = system + _tokens(3, 4) + [1]
    first = _serve(runner, prompt)
    prompt += _tokens(4, 4)
    _serve(runner, prompt)
    third = _serve(runner, prompt + _tokens(5, 4))

    # The first turn also stored the end of the system prompt.
    assert third.demoted < first.stored
    assert len(first.stored) == 2 * len(third.demoted)


def test_aborted_turn_is_not_tracked(runner):
    prompt = _tokens(1, 4) + [1]
    _serve(runner, prompt)
    prompt += _tokens(2, 4)
    _serve(runner, prompt)

    runner.manager.reset_mock()
    runner.new_request(token_ids=prompt + _tokens(3, 4))
    runner._run(decoded_tokens=[0], complete_transfers=True)
    runner.scheduler.finish_requests(str(runner.req_id), RequestStatus.FINISHED_ABORTED)
    runner._run(decoded_tokens=[], complete_transfers=True)

    aborted = _get_turn(runner)
    assert aborted.stored and not aborted.demoted


def test_disabled_option_demotes_nothing(make_runner):
    runner = make_runner("mamba", enabled=False)
    prompt = _tokens(1, 4) + [1]
    for turn in range(2, 6):
        assert not _serve(runner, prompt).demoted
        prompt += _tokens(turn, 4)
