# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check PrefixLM scheduling with Mamba and sliding-window cache groups."""

import hashlib

import numpy as np
import pytest
import torch

from vllm.config.model import RunnerOption
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.platforms import current_platform
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.prefix_lm_scheduler import (
    PREFIX_LM_LEN,
    PrefixLMAsyncScheduler,
    PrefixLMMediaAsyncScheduler,
    PrefixLMMediaScheduler,
    PrefixLMScheduler,
    prefix_lm_len,
    prefix_lm_salt,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import EOS_TOKEN_ID, create_scheduler, sliding_window_layer

pytestmark = pytest.mark.cpu_test

#: A Mamba backend that saves prefill checkpoints, as FlashInfer GDN does.
MAMBA = MambaManager.layer_config(
    MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
    enable_prefix_caching=True,
    num_prefill_checkpoint_blocks=1,
    prefill_checkpoint_alignment=16,
)

#: A sliding-window group next to the full-attention one, as in Gemma models.
SLIDING_WINDOW = sliding_window_layer(
    AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32),
    sliding_window=32,
)


def make_scheduler(
    budget: int = 256,
    cls: type[Scheduler] = PrefixLMScheduler,
    layer: KVCacheLayerConfig | None = MAMBA,
    retention: int | None = None,
    runner: RunnerOption = "auto",
    images: bool = False,
    **kwargs,
):
    return create_scheduler(
        # A multimodal model, whose processor needs its tokenizer.
        model="llava-hf/llava-1.5-7b-hf" if images else "facebook/opt-125m",
        max_num_batched_tokens=budget,
        enable_chunked_prefill=False,
        max_model_len=budget,
        enable_prefix_caching=True,
        skip_tokenizer_init=not images,
        mamba_layer_config=layer,
        scheduler_cls=cls,
        prefix_cache_retention_interval=retention,
        runner=runner,
        **kwargs,
    )


def image(identifier: str, offset: int, length: int = 16) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem.dummy(),
        mm_position=PlaceholderRange(offset=offset, length=length),
        identifier=identifier,
        modality="image",
    )


def make_request(
    req_id,
    prompt,
    prefix_len,
    salt="own",
    resumable=False,
    pooling=False,
    mm_features=None,
    prompt_embeds=None,
    prompt_is_token_ids=None,
):
    """A PrefixLM request with the strategy's salt, or causal if prefix_len is None.
    A pooling request sends the prefix length in `PoolingParams.extra_kwargs`."""
    if salt == "own":
        salt = (
            None
            if prefix_len is None
            else prefix_lm_salt(prompt[:prefix_len], None, mm_features or ())
        )
    extra = None if prefix_len is None else {PREFIX_LM_LEN: prefix_len}
    sampling_params = pooling_params = None
    if pooling:
        pooling_params = PoolingParams(task="classify", extra_kwargs=extra)
    else:
        sampling_params = SamplingParams(max_tokens=1, extra_args=extra)
        sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    init_none_hash(sha256)
    return Request(
        request_id=req_id,
        prompt_token_ids=prompt,
        sampling_params=sampling_params,
        pooling_params=pooling_params,
        mm_features=mm_features,
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=prompt_is_token_ids,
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
    pooling = [scheduler.requests[i].pooling_params is not None for i in ids]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            ids,
            [[] if p else [0] for p in pooling],
            pooler_output=[torch.zeros(1) if p else None for p in pooling],
        ),
    )
    return {
        r.req_id: (r.num_computed_tokens, output.num_scheduled_tokens[r.req_id])
        for r in output.scheduled_new_reqs
    }


@pytest.mark.parametrize(
    "cls", [PrefixLMScheduler, PrefixLMAsyncScheduler, PrefixLMMediaScheduler]
)
def test_hits_stop_at_the_prefix_and_prompts_prefill_whole(cls):
    """Hits stop at a prefix of the same tokens and length, and the rest of the
    prompt is prefilled in one step, also where Mamba alignment would split it.
    Text prompts are read the same way by models that read media."""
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


@pytest.mark.parametrize("pooling", [False, True])
def test_hits_stop_at_the_prefix_with_sliding_window_layers(pooling):
    """Generate and classify requests without a salt get their prefix's salt,
    and their hits stop at the last full block of the prefix."""
    runner = "pooling" if pooling else "auto"
    scheduler = make_scheduler(layer=SLIDING_WINDOW, retention=0, runner=runner)
    managers = [
        group.manager_config.manager_cls.__name__
        for group in scheduler.kv_cache_config.kv_cache_groups
    ]
    assert managers == ["FullAttentionManager", "SlidingWindowManager"]
    prefix = list(range(100, 140))
    # The questions share their first 24 tokens: blocks [0, 64) match.
    q1, q2 = (prefix + list(range(200, 224)) + [i] * 6 for i in (1, 2))

    r1 = make_request("q1", q1, 40, salt=None, pooling=pooling)
    assert step(scheduler, r1) == {"q1": (0, 70)}
    assert r1.cache_salt == prefix_lm_salt(prefix, None)
    # The hit stops at the last full block of the prefix, not at 64.
    r2 = make_request("q2", q2, 40, salt=None, pooling=pooling)
    assert step(scheduler, r2) == {"q2": (32, 38)}


@pytest.mark.parametrize("pooling", [False, True])
@pytest.mark.parametrize(
    "value,expected",
    [(40, 40), (70, 70), (0, None), (71, None), (40.0, None), (True, None)],
)
def test_prefix_lm_len_reads_both_kinds_of_params(pooling, value, expected):
    extra = {PREFIX_LM_LEN: value}
    params = (
        PoolingParams(task="classify", extra_kwargs=extra)
        if pooling
        else SamplingParams(extra_args=extra)
    )
    assert prefix_lm_len(params, list(range(70))) == expected


@pytest.mark.parametrize("pooling", [False, True])
def test_requests_with_prompt_embeds_read_no_cached_blocks(pooling):
    """The prefix digest covers token ids, and an embedding's hash covers only
    its own block, so two prefixes that differ in one embedding would share the
    blocks before it although under the mask those blocks depend on it."""
    runner = "pooling" if pooling else "auto"
    scheduler = make_scheduler(layer=SLIDING_WINDOW, retention=0, runner=runner)
    prompt = list(range(100, 170))
    is_token_ids = [i != 36 for i in range(70)]

    def read(req_id, value):
        embeds = torch.zeros(70, 4)
        embeds[36] = value
        request = make_request(
            req_id,
            prompt,
            40,
            pooling=pooling,
            prompt_embeds=embeds,
            prompt_is_token_ids=is_token_ids,
        )
        return step(scheduler, request)

    assert read("approved", 1.0) == {"approved": (0, 70)}
    # Without the limit, this read hits blocks [0, 32) of the first.
    assert read("denied", -1.0) == {"denied": (0, 70)}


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


@pytest.mark.parametrize("cls", [PrefixLMScheduler, PrefixLMMediaScheduler])
def test_streamed_requests_are_read_causally(cls):
    request = make_request("streamed", list(range(70)), 40, resumable=True)
    step(make_scheduler(cls=cls), request)
    assert PREFIX_LM_LEN not in (request.sampling_params.extra_args or {})
    assert request.cache_salt.startswith("causal:")


@pytest.mark.parametrize("pooling", [False, True])
def test_multimodal_requests_are_read_causally(pooling):
    """A model that does not opt in to media reads prompts with media causally,
    so the scheduler drops the prefix length from both kinds of params."""
    prompt = list(range(70))
    request = make_request(
        "image", prompt, 40, pooling=pooling, mm_features=[image("a", 8)]
    )
    sent = request.sampling_params or request.pooling_params
    make_scheduler().add_request(request)
    assert (
        prefix_lm_len(request.sampling_params or request.pooling_params, prompt) is None
    )
    assert request.cache_salt.startswith("causal:")
    # The caller's params are copied, not changed.
    assert prefix_lm_len(sent, prompt) == 40


@pytest.mark.parametrize("cls", [PrefixLMMediaScheduler, PrefixLMMediaAsyncScheduler])
@pytest.mark.parametrize("pooling", [False, True])
def test_media_schedulers_keep_the_prefix_of_requests_with_media(cls, pooling):
    prompt = list(range(70))
    items = [image("a", 8)]
    request = make_request(
        "image", prompt, 40, salt=None, pooling=pooling, mm_features=items
    )
    make_scheduler(cls=cls).add_request(request)
    assert (
        prefix_lm_len(request.sampling_params or request.pooling_params, prompt) == 40
    )
    assert request.cache_salt == prefix_lm_salt(prompt[:40], None, items)


def test_the_salt_covers_the_items_that_start_in_the_prefix():
    """An image's placeholder ids are the same for any image of its size, so the
    salt digests each item's identifier, offset and length. A text prefix keeps
    the digest of its token ids, and items after the prefix leave it unchanged."""
    prefix = list(range(100, 140))
    text = prefix_lm_salt(prefix, None)
    digest = hashlib.sha256(np.asarray(prefix, dtype="<i8").tobytes()).hexdigest()
    assert text == f"prefix-lm:{digest}"
    assert prefix_lm_salt(prefix, None, [image("a", 40)]) == text
    salts = [
        prefix_lm_salt(prefix, None, items)
        for items in (
            [image("a", 8)],
            [image("b", 8)],
            [image("a", 9)],
            [image("a", 8, length=17)],
            # An item that crosses the prefix end also changes its KV.
            [image("a", 32)],
            [image("a", 8), image("b", 24)],
            [image("b", 8), image("a", 24)],
        )
    ]
    assert len({text, *salts}) == 1 + len(salts)


@pytest.mark.parametrize(
    "state,other",
    [(["a"], ["b"]), (["a", "b"], ["a", "c"]), (["a", "b"], ["b", "a"])],
)
def test_states_that_differ_only_in_an_image_share_no_blocks(state, other):
    """The block hash covers an image from its first block on, but under the mask
    every prefix block depends on it, including the block before the images."""
    scheduler = make_scheduler(cls=PrefixLMMediaScheduler, layer=None, images=True)
    prompt = list(range(100, 170))

    def read(req_id: str, identifiers: list[str]) -> Request:
        items = [image(i, offset) for i, offset in zip(identifiers, (24, 40))]
        return make_request(req_id, prompt, 60, salt=None, mm_features=items)

    first, second = read("first", state), read("second", other)
    assert step(scheduler, first) == {"first": (0, 70)}
    assert step(scheduler, second) == {"second": (0, 70)}
    assert not set(first.block_hashes) & set(second.block_hashes)
    assert step(scheduler, read("first again", state)) == {"first again": (48, 22)}


def test_a_hit_that_ends_inside_an_image_prefills_the_rest_whole():
    """A later question hits the state's blocks up to 48, inside the image at
    [40, 56), and the step runs the rest of the prompt, the image's last tokens
    included."""
    scheduler = make_scheduler(cls=PrefixLMMediaScheduler, layer=None, images=True)
    state = list(range(100, 160))
    q1, q2 = (state + [i] * 10 for i in (1, 2))
    items = [image("a", 40)]

    assert step(scheduler, make_request("q1", q1, 60, mm_features=items)) == {
        "q1": (0, 70)
    }
    assert step(scheduler, make_request("q2", q2, 60, mm_features=items)) == {
        "q2": (48, 22)
    }


def test_a_request_the_encoder_defers_is_later_prefilled_whole():
    """Without chunked prefill, a prompt whose image the encoder cache cannot
    take this step waits instead of running up to the image, and is prefilled
    in one step later, as its blocks require."""
    scheduler = make_scheduler(
        2048,
        cls=PrefixLMMediaScheduler,
        layer=None,
        images=True,
        encoder_cache_size=1024,
    )
    busy = make_request(
        "busy", list(range(700)), None, mm_features=[image("busy", 50, 600)]
    )
    held = make_request(
        "held", list(range(1000, 1700)), 680, mm_features=[image("new", 50, 600)]
    )
    # The second image needs 600 of the 424 encoder cache slots left.
    assert step(scheduler, busy, held) == {"busy": (0, 700)}
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(held)
    assert step(scheduler) == {"held": (0, 700)}


@pytest.mark.parametrize(
    "cls,twin",
    [
        (PrefixLMScheduler, PrefixLMAsyncScheduler),
        (PrefixLMMediaScheduler, PrefixLMMediaAsyncScheduler),
    ],
)
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_async_scheduling_builds_the_async_twin(
    monkeypatch, cls, twin, async_scheduling
):
    # Keep the platform from deciding async scheduling.
    monkeypatch.setattr(
        type(current_platform), "check_and_update_config", classmethod(lambda *_: None)
    )
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
        mamba_layer_config=MAMBA,
        scheduler_cls=cls,
        async_scheduling=async_scheduling,
    )
    assert type(scheduler) is (twin if async_scheduling else cls)
