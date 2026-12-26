# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check PrefixLM scheduling with Mamba and sliding-window cache groups."""

import pytest
import torch

from vllm.multimodal.inputs import PlaceholderRange
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.prefix_lm_scheduler import (
    PREFIX_LM_LEN,
    PREFIX_LM_SET,
    PrefixLMAsyncScheduler,
    PrefixLMMediaAsyncScheduler,
    PrefixLMMediaScheduler,
    PrefixLMScheduler,
    prefix_lm_salt,
    prefix_lm_set,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import (
    EOS_TOKEN_ID,
    create_requests,
    create_scheduler,
    sliding_window_layer,
)

pytestmark = pytest.mark.cpu_test

#: A Mamba backend that saves prefill checkpoints, as FlashInfer GDN does.
MAMBA = MambaManager.layer_config(
    MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
    enable_prefix_caching=True,
    num_prefill_checkpoint_blocks=1,
    prefill_checkpoint_alignment=16,
)


def make_scheduler(
    budget: int = 256,
    cls: type[Scheduler] = PrefixLMScheduler,
    layer: KVCacheLayerConfig = MAMBA,
    retention: int | None = None,
):
    return create_scheduler(
        max_num_batched_tokens=budget,
        enable_chunked_prefill=False,
        max_model_len=budget,
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
        mamba_layer_config=layer,
        scheduler_cls=cls,
        prefix_cache_retention_interval=retention,
    )


def make_request(req_id, prompt, prefix_len, salt="own", resumable=False):
    """A PrefixLM request with the strategy's salt, or causal if prefix_len is None."""
    if salt == "own":
        salt = None if prefix_len is None else prefix_lm_salt(prompt[:prefix_len], None)
    extra_args = None if prefix_len is None else {PREFIX_LM_LEN: prefix_len}
    params = SamplingParams(max_tokens=1, extra_args=extra_args)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    init_none_hash(sha256)
    return Request(
        request_id=req_id,
        prompt_token_ids=prompt,
        sampling_params=params,
        pooling_params=None,
        cache_salt=salt,
        resumable=resumable,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def step(scheduler: Scheduler, *requests: Request) -> dict[str, tuple[int, int]]:
    """Add the requests and run one step. Returns the cached and scheduled
    tokens of each new request."""
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()
    ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(ids, [[0]] * len(ids)),
    )
    return {
        r.req_id: (r.num_computed_tokens, output.num_scheduled_tokens[r.req_id])
        for r in output.scheduled_new_reqs
    }


@pytest.mark.parametrize("cls", [PrefixLMScheduler, PrefixLMAsyncScheduler])
def test_hits_stop_at_the_prefix_and_prompts_prefill_whole(cls):
    """Hits stop at a prefix of the same tokens and length, and the rest of the
    prompt is prefilled in one step, also where Mamba alignment would split it."""
    scheduler = make_scheduler(cls=cls)
    prefix = list(range(100, 140))
    # The questions share their first 24 tokens: blocks [0, 64) match.
    q1, q2, q3 = (prefix + list(range(200, 224)) + [i] * 6 for i in (1, 2, 3))

    assert step(scheduler, make_request("q1", q1, 40)) == {"q1": (0, 70)}
    # q1 left Mamba state only at 64, past the prefix. q2's attention hit at 32
    # is a junction where alignment would stop, inside the prefix.
    assert step(scheduler, make_request("q2", q2, 40)) == {"q2": (0, 70)}
    # The prefix alone leaves its state at 32.
    assert step(scheduler, make_request("prefix", prefix, 40)) == {"prefix": (0, 40)}
    assert step(
        scheduler, make_request("q3", q3, 40), make_request("q1 again", q1, 40)
    ) == {"q3": (32, 38), "q1 again": (32, 38)}
    # Another prefix length, or none, shares no block with these prompts.
    assert step(
        scheduler, make_request("p48", q1, 48), make_request("causal", q1, None)
    ) == {"p48": (0, 70), "causal": (0, 70)}


def test_hits_stop_at_the_prefix_with_sliding_window_layers():
    sliding = sliding_window_layer(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=32,
    )
    scheduler = make_scheduler(layer=sliding, retention=0)
    managers = [
        group.manager_config.manager_cls.__name__
        for group in scheduler.kv_cache_config.kv_cache_groups
    ]
    assert managers == ["FullAttentionManager", "SlidingWindowManager"]
    prefix = list(range(100, 140))
    # The questions share their first 24 tokens: blocks [0, 64) match.
    q1, q2 = (prefix + list(range(200, 224)) + [i] * 6 for i in (1, 2))

    assert step(scheduler, make_request("q1", q1, 40)) == {"q1": (0, 70)}
    # The hit stops at the last full block of the prefix, not at 64.
    assert step(scheduler, make_request("q2", q2, 40)) == {"q2": (32, 38)}


def test_waiting_prompt_holds_the_queue():
    """A PrefixLM prompt one token over the budget left waits, and the causal c
    behind it, which would fit, does not skip it."""
    scheduler = make_scheduler(96)
    a, b, c = list(range(64)), list(range(100, 133)), list(range(200, 216))
    assert step(
        scheduler,
        make_request("a", a, None),
        make_request("b", b, 20),
        make_request("c", c, None),
    ) == {"a": (0, 64)}
    assert step(scheduler) == {"b": (0, 33), "c": (0, 16)}


@pytest.mark.parametrize(
    "prefix_len,salt,hit,expected",
    [
        (40, None, 32, "{own}"),
        (40, "{own}", 32, "{own}"),
        (40, "{own}:user", 0, "{own}:user"),
        (40, "user", 0, "{own}:user"),
        (40, "{p1}", 0, "{own}:{p1}"),
        (None, "{own}", 0, "causal:{own}"),
    ],
)
def test_requests_get_the_salt_of_their_prefix(prefix_len, salt, hit, expected):
    """A request lacking its prefix's salt is moved into it, a forged one misses,
    and a causal request leaves the PrefixLM namespace."""
    scheduler = make_scheduler()
    p1 = list(range(100, 140))
    p2 = p1[:35] + [7] * 5
    step(scheduler, make_request("p1", p1, 40))
    # Same length and first 32 tokens, but another prefix: no hit.
    assert step(scheduler, make_request("p2", p2, 40)) == {"p2": (0, 40)}
    salts = {"own": prefix_lm_salt(p2, None), "p1": prefix_lm_salt(p1, None)}
    salt = salt and salt.format(**salts)
    request = make_request("q", p2 + list(range(200, 230)), prefix_len, salt=salt)
    assert step(scheduler, request) == {"q": (hit, 70 - hit)}
    assert request.cache_salt == expected.format(**salts)


def test_streamed_requests_are_read_causally():
    request = make_request("streamed", list(range(70)), 40, resumable=True)
    step(make_scheduler(), request)
    assert PREFIX_LM_LEN not in (request.sampling_params.extra_args or {})
    assert request.cache_salt.startswith("causal:")


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_async_scheduling_builds_the_async_twin(monkeypatch, async_scheduling):
    # Keep the platform from deciding async scheduling.
    monkeypatch.setattr(
        type(current_platform), "check_and_update_config", classmethod(lambda *_: None)
    )
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
        mamba_layer_config=MAMBA,
        scheduler_cls=PrefixLMScheduler,
        async_scheduling=async_scheduling,
    )
    assert isinstance(scheduler, PrefixLMScheduler)
    assert isinstance(scheduler, AsyncScheduler) == async_scheduling


def image_request(prefix_len: int) -> Request:
    """A 40-token prompt holding a 10-token image, read whole both ways."""
    (request,) = create_requests(
        1,
        num_tokens=40,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=5, length=10)]],
        sampling_params=SamplingParams(
            max_tokens=1, extra_args={PREFIX_LM_LEN: prefix_len}
        ),
    )
    return request


@pytest.mark.parametrize(
    "cls,kept",
    [
        (PrefixLMScheduler, False),
        (PrefixLMMediaScheduler, True),
        (PrefixLMMediaAsyncScheduler, True),
    ],
)
def test_media_requests_keep_their_prefix_only_where_the_model_reads_them(cls, kept):
    """A model that reads image prompts both ways must get their prefix length;
    others read them causally."""
    request = image_request(40)
    make_scheduler(cls=cls).add_request(request)
    assert request.sampling_params is not None
    assert (PREFIX_LM_LEN in (request.sampling_params.extra_args or {})) == kept


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_async_scheduling_builds_the_media_async_twin(monkeypatch, async_scheduling):
    monkeypatch.setattr(
        type(current_platform), "check_and_update_config", classmethod(lambda *_: None)
    )
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
        mamba_layer_config=MAMBA,
        scheduler_cls=PrefixLMMediaScheduler,
        async_scheduling=async_scheduling,
    )
    assert isinstance(scheduler, PrefixLMMediaScheduler)
    assert isinstance(scheduler, AsyncScheduler) == async_scheduling


def test_a_pack_is_dropped_with_its_prefix_length():
    request = image_request(40)
    assert request.sampling_params is not None
    request.sampling_params.extra_args = {
        PREFIX_LM_LEN: 40,
        PREFIX_LM_SET: {"state_len": 20, "questions": [[20, 39]]},
    }
    make_scheduler().add_request(request)
    assert request.sampling_params.extra_args == {}


def test_a_pack_gets_its_own_cache_salt():
    """KV computed under a pack's mask must not serve a request read
    otherwise."""
    prompt = list(range(70))
    lone = make_request("lone", prompt, 70)
    packed = make_request("packed", prompt, 70)
    assert packed.sampling_params is not None
    packed.sampling_params.extra_args = {
        PREFIX_LM_LEN: 70,
        PREFIX_LM_SET: {"state_len": 30, "questions": [[30, 49], [50, 69]]},
    }
    scheduler = make_scheduler(cls=PrefixLMMediaScheduler)
    scheduler.add_request(lone)
    scheduler.add_request(packed)
    assert lone.cache_salt != packed.cache_salt


@pytest.mark.parametrize("count,valid", [(128, True), (129, False)])
def test_a_pack_holds_at_most_128_questions(count, valid):
    questions = [[1 + 2 * i, 2 + 2 * i] for i in range(count)]
    params = SamplingParams(
        extra_args={PREFIX_LM_SET: {"state_len": 1, "questions": questions}}
    )
    assert (prefix_lm_set(params, list(range(1 + 2 * count))) is not None) == valid


def test_a_callers_salt_cannot_reach_a_packs_cache():
    prompt = list(range(70))
    question_set = {"state_len": 30, "questions": [[30, 49], [50, 69]]}
    packed = make_request("packed", prompt, 70, salt=None)
    assert packed.sampling_params is not None
    packed.sampling_params.extra_args = {
        PREFIX_LM_LEN: 70,
        PREFIX_LM_SET: question_set,
    }
    scheduler = make_scheduler(cls=PrefixLMMediaScheduler)
    scheduler.add_request(packed)
    assert packed.cache_salt is not None
    tail = packed.cache_salt.removeprefix(prefix_lm_salt(prompt, None) + ":")
    forged = make_request("forged", prompt, 70, salt=tail)
    scheduler.add_request(forged)
    assert forged.cache_salt != packed.cache_salt
